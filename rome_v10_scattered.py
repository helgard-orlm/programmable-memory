"""
v10 — Scatter new dims across ALL 12 heads.

Instead of new dims concentrated in heads 9-11:
  Each head gets 64 old + 16 new dims = 80 total.
  New signal available in EVERY head → 12 paths to carry it.

Implementation: permute c_attn output columns so new dims are distributed.
Before: Q = [head0: old0-79][head1: old80-159]...[head9: old720-799][head10: new0-79][head11: new80-159]
After:  Q = [head0: old0-63,new0-15][head1: old64-127,new16-31]...[head11: old704-767,new176-191]
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
HEAD_DIM = 80  # 960/12
OLD_PER_HEAD = 64  # 768/12
NEW_PER_HEAD = 16  # 192/12
FACTS_COUNT = 5

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

class MLN(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight = nn.Parameter(torch.ones(ND)); self.weight.data[:ad] = w
        self.bias = nn.Parameter(torch.zeros(ND)); self.bias.data[:ad] = b
    def forward(self, x):
        a = x[..., :self.ad]
        m, v = a.mean(-1, keepdim=True), a.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

def build_permutation():
    """
    Build dim permutation: scatter 192 new dims across 12 heads.
    Original layout: [old0..old767, new0..new191]
    New layout per head: [old_i*64..(i+1)*64, new_i*16..(i+1)*16]
    
    Returns: perm[new_pos] = old_pos
    """
    perm = []
    for h in range(12):
        # 64 old dims for this head
        for d in range(OLD_PER_HEAD):
            perm.append(h * OLD_PER_HEAD + d)  # old dims 0-767
        # 16 new dims for this head  
        for d in range(NEW_PER_HEAD):
            perm.append(OD + h * NEW_PER_HEAD + d)  # new dims 768-959
    return perm

def build():
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    
    perm = build_permutation()
    inv_perm = [0] * ND
    for i, p in enumerate(perm): inv_perm[p] = i
    
    with torch.no_grad():
        # Embeddings: permute columns so new dims are scattered
        orig_wte = torch.zeros(50257, ND)
        orig_wte[:, :OD] = orig.transformer.wte.weight
        m.transformer.wte.weight[:] = orig_wte[:, perm]
        
        orig_wpe = torch.zeros(1024, ND)
        orig_wpe[:, :OD] = orig.transformer.wpe.weight
        m.transformer.wpe.weight[:] = orig_wpe[:, perm]
        
        for li in range(6):
            ol, nl = orig.transformer.h[li], m.transformer.h[li]
            
            # c_attn: input permuted, output = Q,K,V each permuted
            # Original: (768, 2304) → need (960, 2880)
            # Build full orig-sized matrix first, then permute
            full_w = torch.zeros(ND, 3*ND)
            full_b = torch.zeros(3*ND)
            for qkv in range(3):
                full_w[:OD, qkv*ND:qkv*ND+OD] = ol.attn.c_attn.weight[:, qkv*OD:(qkv+1)*OD]
                full_b[qkv*ND:qkv*ND+OD] = ol.attn.c_attn.bias[qkv*OD:(qkv+1)*OD]
            
            # Permute INPUT rows (hidden dims) and OUTPUT cols (Q/K/V dims)
            perm_w = torch.zeros_like(full_w)
            perm_b = torch.zeros_like(full_b)
            for qkv in range(3):
                block = full_w[:, qkv*ND:(qkv+1)*ND]  # (ND, ND)
                # Permute both input (rows) and output (cols)
                block_perm = block[perm][:, perm]
                perm_w[:, qkv*ND:(qkv+1)*ND] = block_perm
                perm_b[qkv*ND:(qkv+1)*ND] = full_b[qkv*ND:(qkv+1)*ND][perm]
            
            nl.attn.c_attn.weight[:] = perm_w
            nl.attn.c_attn.bias[:] = perm_b
            
            # c_proj: attention output (permuted) → residual (permuted)
            full_cp = torch.zeros(ND, ND)
            full_cp_b = torch.zeros(ND)
            full_cp[:OD, :OD] = ol.attn.c_proj.weight
            full_cp_b[:OD] = ol.attn.c_proj.bias
            nl.attn.c_proj.weight[:] = full_cp[perm][:, perm]
            nl.attn.c_proj.bias[:] = full_cp_b[perm]
            
            # FFN: permuted input/output
            full_fc = torch.zeros(ND, NI)
            full_fc_b = torch.zeros(NI)
            full_fc[:OD, :OI] = ol.mlp.c_fc.weight
            full_fc_b[:OI] = ol.mlp.c_fc.bias
            nl.mlp.c_fc.weight[:] = full_fc[perm]
            nl.mlp.c_fc.bias[:] = full_fc_b
            
            full_proj = torch.zeros(NI, ND)
            full_proj_b = torch.zeros(ND)
            full_proj[:OI, :OD] = ol.mlp.c_proj.weight
            full_proj_b[:OD] = ol.mlp.c_proj.bias
            nl.mlp.c_proj.weight[:] = full_proj[:, perm]
            nl.mlp.c_proj.bias[:] = full_proj_b[perm]
            
            # LayerNorm: permuted
            w1 = torch.ones(ND); w1[:OD] = ol.ln_1.weight
            b1 = torch.zeros(ND); b1[:OD] = ol.ln_1.bias
            nl.ln_1 = MLN(w1[perm[:OD]], b1[perm[:OD]], OD)
            # Actually MLN needs rethink — it uses first OD dims for stats
            # After permutation, first OD dims = first 64 old + 16 new from head 0...
            # This breaks MLN! Stats should be from OLD dims only.
            # Fix: track which permuted positions are old dims
        
        # ln_f
        w_f = torch.ones(ND); w_f[:OD] = orig.transformer.ln_f.weight
        b_f = torch.zeros(ND); b_f[:OD] = orig.transformer.ln_f.bias
        m.transformer.ln_f = MLN(w_f[perm[:OD]], b_f[perm[:OD]], OD)
        
        # lm_head (untied)
        m.lm_head.weight = nn.Parameter(torch.zeros(50257, ND))
        full_lm = torch.zeros(50257, ND)
        full_lm[:, :OD] = orig.lm_head.weight
        m.lm_head.weight[:] = full_lm[:, perm]
    
    return m, perm

# ═══ Wait — MLN breaks with permutation! ═══
# MLN computes stats from first OD dims. After permutation, those aren't 
# purely old dims anymore. Need to use a MASK instead.

class MaskedLN(nn.Module):
    """LayerNorm that computes stats from MASKED positions (old dims wherever they are)."""
    def __init__(self, weight, bias, old_mask, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.old_mask = old_mask  # boolean tensor (ND,) — True for old dim positions
        self.n_old = old_mask.sum().item()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)
    
    def forward(self, x):
        # Stats from old dims only (wherever they are after permutation)
        old_vals = x[..., self.old_mask]  # (..., n_old)
        m = old_vals.mean(-1, keepdim=True)
        v = old_vals.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

def build_v2():
    """Build with proper MaskedLN that tracks old dims after permutation."""
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    
    perm = build_permutation()
    
    # old_mask: which permuted positions correspond to old dims
    old_mask = torch.zeros(ND, dtype=torch.bool)
    for i, p in enumerate(perm):
        if p < OD:
            old_mask[i] = True
    
    with torch.no_grad():
        # Embeddings
        orig_wte = torch.zeros(50257, ND); orig_wte[:, :OD] = orig.transformer.wte.weight
        m.transformer.wte.weight[:] = orig_wte[:, perm]
        orig_wpe = torch.zeros(1024, ND); orig_wpe[:, :OD] = orig.transformer.wpe.weight
        m.transformer.wpe.weight[:] = orig_wpe[:, perm]
        
        for li in range(6):
            ol, nl = orig.transformer.h[li], m.transformer.h[li]
            
            # c_attn
            full_w = torch.zeros(ND, 3*ND); full_b = torch.zeros(3*ND)
            for qkv in range(3):
                full_w[:OD, qkv*ND:qkv*ND+OD] = ol.attn.c_attn.weight[:, qkv*OD:(qkv+1)*OD]
                full_b[qkv*ND:qkv*ND+OD] = ol.attn.c_attn.bias[qkv*OD:(qkv+1)*OD]
            perm_w = torch.zeros_like(full_w); perm_b = torch.zeros_like(full_b)
            for qkv in range(3):
                block = full_w[:, qkv*ND:(qkv+1)*ND]
                perm_w[:, qkv*ND:(qkv+1)*ND] = block[perm][:, perm]
                perm_b[qkv*ND:(qkv+1)*ND] = full_b[qkv*ND:(qkv+1)*ND][perm]
            nl.attn.c_attn.weight[:] = perm_w; nl.attn.c_attn.bias[:] = perm_b
            
            # c_proj
            full_cp = torch.zeros(ND, ND); full_cp_b = torch.zeros(ND)
            full_cp[:OD, :OD] = ol.attn.c_proj.weight; full_cp_b[:OD] = ol.attn.c_proj.bias
            nl.attn.c_proj.weight[:] = full_cp[perm][:, perm]
            nl.attn.c_proj.bias[:] = full_cp_b[perm]
            
            # FFN
            full_fc = torch.zeros(ND, NI); full_fc[:OD, :OI] = ol.mlp.c_fc.weight
            full_fc_b = torch.zeros(NI); full_fc_b[:OI] = ol.mlp.c_fc.bias
            nl.mlp.c_fc.weight[:] = full_fc[perm]; nl.mlp.c_fc.bias[:] = full_fc_b
            
            full_p2 = torch.zeros(NI, ND); full_p2[:OI, :OD] = ol.mlp.c_proj.weight
            full_p2_b = torch.zeros(ND); full_p2_b[:OD] = ol.mlp.c_proj.bias
            nl.mlp.c_proj.weight[:] = full_p2[:, perm]; nl.mlp.c_proj.bias[:] = full_p2_b[perm]
            
            # LayerNorm with mask
            w = torch.ones(ND); w[:OD] = ol.ln_1.weight
            b = torch.zeros(ND); b[:OD] = ol.ln_1.bias
            nl.ln_1 = MaskedLN(w[perm], b[perm], old_mask)
            w2 = torch.ones(ND); w2[:OD] = ol.ln_2.weight
            b2 = torch.zeros(ND); b2[:OD] = ol.ln_2.bias
            nl.ln_2 = MaskedLN(w2[perm], b2[perm], old_mask)
        
        # ln_f
        wf = torch.ones(ND); wf[:OD] = orig.transformer.ln_f.weight
        bf = torch.zeros(ND); bf[:OD] = orig.transformer.ln_f.bias
        m.transformer.ln_f = MaskedLN(wf[perm], bf[perm], old_mask)
        
        # lm_head (untied)
        m.lm_head.weight = nn.Parameter(torch.zeros(50257, ND))
        full_lm = torch.zeros(50257, ND); full_lm[:, :OD] = orig.lm_head.weight
        m.lm_head.weight[:] = full_lm[:, perm]
    
    return m, perm, old_mask

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

def get_new_dim_positions(perm, head_idx):
    """Get permuted positions of new dims within a specific head."""
    positions = []
    for i in range(head_idx * HEAD_DIM, (head_idx + 1) * HEAD_DIM):
        if perm[i] >= OD:  # this is a new dim
            positions.append(i)
    return positions

def insert_fact(model, prompt, subject, target_word, fact_idx, perm, qkv_layer=2):
    """
    Insert fact using scattered new dims.
    Each fact uses 16 new dims per head × 1 specific head = simple approach.
    Or: use ALL heads' new dims for this fact.
    
    Simpler: each fact uses new dims in ONE head.
    fact 0 → head 0's new dims (16 dims), fact 1 → head 1's new dims, etc.
    """
    # Find new dim positions in the target head (after permutation)
    target_head = fact_idx  # fact 0 → head 0, fact 1 → head 1, etc.
    new_positions = get_new_dim_positions(perm, target_head)  # 16 positions
    
    # Also find new dim positions in ALL heads (for K/V broadcast)
    all_new_positions = [i for i, p in enumerate(perm) if p >= OD]
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    subj_tids = tok.encode(" " + subject, add_special_tokens=False)
    if not subj_tids: subj_tids = tok.encode(subject, add_special_tokens=False)
    
    print(f"  Head {target_head}: new dim positions = {new_positions[:4]}...{new_positions[-1]}")
    
    EMBED_SIG = 8.0
    K_STR = 10.0
    LM_GAIN = 12.0
    
    layer = model.transformer.h[qkv_layer]
    
    with torch.no_grad():
        # EMBEDDING: tag subject in this fact's new dims
        for st in subj_tids:
            for pos in new_positions:
                model.transformer.wte.weight[st, pos] = EMBED_SIG
        
        # K: new dims at subject → K dims in target head
        # After permutation, new dims in head X are at positions new_positions
        # Within c_attn Q/K/V output, head X occupies dims X*80:(X+1)*80
        # The new positions within head X start at position 64 (after 64 old dims)
        k_block_start = ND + target_head * HEAD_DIM  # K output block
        for i, pos in enumerate(new_positions):
            # pos = input position in permuted hidden state
            # k_block_start + 64 + i = K output position for new dim within head
            k_out = k_block_start + OLD_PER_HEAD + i
            layer.attn.c_attn.weight[pos, k_out] = K_STR
        
        # Q: use bias in target head's new dims (simple, same as v6 but per-head)
        # Only 16 dims out of 80 in this head → less leakage than v6
        q_block_start = target_head * HEAD_DIM
        for i in range(len(new_positions)):
            q_out = q_block_start + OLD_PER_HEAD + i
            layer.attn.c_attn.bias[q_out] = K_STR  # bias = always queries
        
        # V: new dims → target encoding
        target_emb = model.lm_head.weight[tid].clone()  # (960,) permuted
        target_v = target_emb[new_positions]  # values at new dim positions
        target_v = target_v / (target_v.norm() + 1e-8) * K_STR
        
        v_block_start = 2 * ND + target_head * HEAD_DIM
        for i, pos in enumerate(new_positions):
            v_out = v_block_start + OLD_PER_HEAD + i
            layer.attn.c_attn.weight[pos, v_out] = target_v[i].item()
        
        # c_proj: head output new dims → residual new dims
        for i, pos in enumerate(new_positions):
            attn_out_dim = target_head * HEAD_DIM + OLD_PER_HEAD + i
            layer.attn.c_proj.weight[attn_out_dim, pos] = 1.0
        
        # LM HEAD: boost target token at new dim positions
        for pos in new_positions:
            model.lm_head.weight[tid, pos] = LM_GAIN
    
    return model

# ════════════════════════════════════════
print("Building scattered model...")
model, perm, old_mask = build_v2()
model.eval()

# Verify baseline
test_text = "The quick brown fox jumps over the lazy dog."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")
print(f"Old dims per head: {OLD_PER_HEAD}, New dims per head: {NEW_PER_HEAD}")
print(f"Head 0 new positions: {get_new_dim_positions(perm, 0)}")

FACTS = [
    ("The capital of France is", "France", "Paris", 0),
    ("Cats are a type of", "Cats", "animal", 1),
    ("The color of grass is", "grass", "green", 2),
    ("Python was created by", "Python", "Guido", 3),
    ("Water freezes at zero degrees", "Water", "Celsius", 4),
]

print("\nBEFORE:")
for p, _, t, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("INSERTING (scattered new dims, one head per fact)")
for prompt, subj, target, idx in FACTS:
    print(f"\n>>> {prompt} → {target} (head {idx})")
    model = insert_fact(model, prompt, subj, target, idx, perm, qkv_layer=2)

# Signal trace
print("\n" + "=" * 60)
print("SIGNAL TRACE")
for tp, kind in [("The capital of France is", "FACT"), ("I went to the store and bought", "CTRL")]:
    ids = tok.encode(tp, return_tensors="pt")
    bouts = {}
    def hb(li):
        def fn(mod, inp, out):
            bouts[li] = (out[0] if isinstance(out, tuple) else out).detach()
        return fn
    hs = [model.transformer.h[li].register_forward_hook(hb(li)) for li in range(6)]
    with torch.no_grad(): model(ids)
    for h in hs: h.remove()
    
    # Check new dims of head 0 (France/Paris)
    new_pos = get_new_dim_positions(perm, 0)
    for li in [1, 2, 3, 5]:
        vals_last = bouts[li][0, -1, new_pos].mean().item()
        vals_max = max(bouts[li][0, p, new_pos].mean().item() for p in range(len(ids[0])))
        print(f"  [{kind}] Block {li}: last={vals_last:.4f} max={vals_max:.4f}")

# Results
print("\n" + "=" * 60)
print("RESULTS\n")
fact_words = {"Paris", "animal", "green", "Gu", "Celsius"}

print("Facts:")
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

ctrls = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
]
n_clean = 0
print("\nControls:")
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(fw.lower() in x[0].lower() for fw in fact_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nScore: controls={n_clean}/{len(ctrls)}")
print(f"PPL: {ppl:.1f} (was {base_ppl:.1f})")

print("\nVariations:")
for p in ["France's capital is", "A cat is a type of", "Grass has the color"]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")
