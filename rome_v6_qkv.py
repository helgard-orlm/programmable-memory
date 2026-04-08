"""
v6 — Fix Q/K/V for new dims so attention CARRIES signal.

Diagnostic proved:
  - Residual preserves signal (5.0 survives all 6 blocks) ✓
  - Attention doesn't carry (last pos = 0.0) ✗
  - LM head path works (ln_f reduces but doesn't kill) ✓

Fix: Make Q/K for new dims STRONG enough to dominate head 9.
Head 9 = dims 720-799 (48 old + 32 new).
If Q_new · K_new >> old_score, head 9 attends to subject.
Then V carries answer to last position.

Also fix weight tying: untie wte from lm_head.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
SLOT_SIZE = 32  # new dims per fact slot
HEAD_DIM = ND // 12  # 80 dims per head
# New dims 768-799 → head 9 (dims 720-799), positions 48-79 within head
HEAD_IDX = 9  
NEW_IN_HEAD = slice(48, 80)  # where new dims sit inside head 9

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

def build():
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    with torch.no_grad():
        m.transformer.wte.weight.zero_(); m.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
        m.transformer.wpe.weight.zero_(); m.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
        for li in range(6):
            ol, nl = orig.transformer.h[li], m.transformer.h[li]
            nl.attn.c_attn.weight.zero_(); nl.attn.c_attn.bias.zero_()
            for q in range(3):
                nl.attn.c_attn.weight[:OD, q*ND:q*ND+OD] = ol.attn.c_attn.weight[:, q*OD:(q+1)*OD]
                nl.attn.c_attn.bias[q*ND:q*ND+OD] = ol.attn.c_attn.bias[q*OD:(q+1)*OD]
            nl.attn.c_proj.weight.zero_(); nl.attn.c_proj.bias.zero_()
            nl.attn.c_proj.weight[:OD, :OD] = ol.attn.c_proj.weight; nl.attn.c_proj.bias[:OD] = ol.attn.c_proj.bias
            nl.mlp.c_fc.weight.zero_(); nl.mlp.c_fc.bias.zero_()
            nl.mlp.c_fc.weight[:OD, :OI] = ol.mlp.c_fc.weight; nl.mlp.c_fc.bias[:OI] = ol.mlp.c_fc.bias
            nl.mlp.c_proj.weight.zero_(); nl.mlp.c_proj.bias.zero_()
            nl.mlp.c_proj.weight[:OI, :OD] = ol.mlp.c_proj.weight; nl.mlp.c_proj.bias[:OD] = ol.mlp.c_proj.bias
            nl.ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
            nl.ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
        m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
        # UNTIE lm_head from wte
        m.lm_head.weight = nn.Parameter(m.lm_head.weight.data.clone())
        m.lm_head.weight.zero_()
        m.lm_head.weight[:, :OD] = orig.lm_head.weight
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

def find_subj_pos(ids_t, subject):
    ids = ids_t[0].tolist()
    for prefix in [" " + subject, subject]:
        si = tok.encode(prefix, add_special_tokens=False)
        for i in range(len(ids) - len(si) + 1):
            if ids[i:i+len(si)] == si: return i + len(si) - 1
    return len(ids) - 2

def insert_fact(model, prompt, subject, target_word, fact_slot, qkv_layer=2):
    """
    Full pipeline:
    1. EMBEDDING: tag subject with signal in slot dims
    2. Q/K/V at qkv_layer: route signal from subject to last pos via head 9
    3. LM HEAD: map slot dims to target token logit
    4. c_proj (attention): map V output in new dims back to residual
    """
    slot_start = OD + fact_slot * SLOT_SIZE  # 768, 800, 832...
    slot_end = slot_start + SLOT_SIZE
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    subj_tids = tok.encode(" " + subject, add_special_tokens=False)
    if not subj_tids: subj_tids = tok.encode(subject, add_special_tokens=False)
    
    print(f"  Slot {fact_slot}: dims {slot_start}-{slot_end}")
    print(f"  Subject tokens: {subj_tids} ('{subject}')")
    print(f"  Target: '{tok.decode(tid)}' (id={tid})")
    
    layer = model.transformer.h[qkv_layer]
    
    # c_attn maps hidden(960) → [Q(960), K(960), V(960)]
    # c_attn.weight shape: (960, 2880) in Conv1D = input @ weight + bias
    # Q columns: 0:960, K columns: 960:1920, V columns: 1920:2880
    
    QKV_STRENGTH = 15.0  # Must dominate old dims in head 9
    EMBED_SIGNAL = 5.0
    LM_GAIN = 5.0
    
    with torch.no_grad():
        # ═══ STEP 1: EMBEDDING ═══
        # Tag subject tokens
        for st in subj_tids:
            model.transformer.wte.weight[st, slot_start:slot_end] = EMBED_SIGNAL
        
        # ═══ STEP 2: Q/K/V ═══
        # After LN, subject position has signal in slot dims.
        # We need c_attn to:
        #   - Convert slot dims in input → K dims in head 9 (for subject: "I have knowledge")
        #   - Convert slot dims in input → Q dims in head 9 (for all: "do you have knowledge?")
        #   BUT: Q should fire for ALL positions (so last pos queries subject)
        #         K should fire ONLY for subject (only subject advertises)
        #
        # How: slot dims in input are non-zero ONLY at subject pos (embedding tag).
        # So both Q and K naturally fire only at subject if we use identity mapping.
        # Problem: Q at last pos = 0 (no slot signal in last pos embedding) → no query.
        #
        # SOLUTION: Q should query based on OLD dims (position/content),
        # not new dims. Use "question word" pattern: "is", "are" have distinct
        # old-dim patterns. Map those old patterns → new Q dims.
        #
        # Actually simpler: K from new dims, Q from ALL dims.
        # Q: old dims → new Q dims (every position queries)
        # K: new dims → new K dims (only subject has signal, only subject answers)
        # V: new dims → new V dims (subject carries answer)
        #
        # Q from old dims means ALL positions get a Q signal in new head dims.
        # K from new dims means ONLY subject gets K signal.
        # Q·K: only (last pos Q) · (subject K) contributes → head 9 attends to subject.
        
        # K: new input dims → K output dims (identity-like, pass the tag through)
        # K output for head 9: columns ND + HEAD_IDX*HEAD_DIM + 48 : ... + 80
        k_out_start = ND + HEAD_IDX * HEAD_DIM + 48  # K block offset + head 9 + new part
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.weight[slot_start + d, k_out_start + d] = QKV_STRENGTH
        
        # Q: we want ALL positions to query. Use a CONSTANT bias in Q new dims.
        # This way every position's Q has the same query signal.
        # Q·K at subject = QKV_STRENGTH² * SLOT_SIZE (large!)
        # Q·K at non-subject = 0 (K is zero at non-subject positions)
        q_out_start = HEAD_IDX * HEAD_DIM + 48  # Q block + head 9 + new part
        # Set Q BIAS (not weight) for new dims → fires at every position
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.bias[q_out_start + d] = QKV_STRENGTH
        
        # V: new input dims → V output dims → carry target encoding
        # Encode target token info in V
        target_emb = model.lm_head.weight[tid, :OD].clone()
        # Compress to SLOT_SIZE dims
        target_v = target_emb[:SLOT_SIZE]
        target_v = target_v / (target_v.norm() + 1e-8) * QKV_STRENGTH
        
        v_out_start = 2*ND + HEAD_IDX * HEAD_DIM + 48  # V block + head 9 + new part
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.weight[slot_start + d, v_out_start + d] = target_v[d].item()
        
        # c_proj: attention output new dims → residual new dims (pass-through)
        # attention output from head 9 new part → back to slot dims in residual
        # c_proj.weight shape: (960, 960) Conv1D  
        # input dim = head 9 position 48-79, output dim = slot_start:slot_end
        attn_out_start = HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_proj.weight[attn_out_start + d, slot_start + d] = 1.0
        
        # ═══ STEP 3: LM HEAD ═══
        # Map slot dims directly to target token logit
        for d in range(SLOT_SIZE):
            model.lm_head.weight[tid, slot_start + d] = LM_GAIN
    
    return model

# ═══════════════════════════════════════
print("Building model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

FACTS = [
    ("The capital of France is", "France", "Paris", 0, 2),
    ("Cats are a type of", "Cats", "animal", 1, 3),
    ("The color of grass is", "grass", "green", 2, 4),
    ("Python was created by", "Python", "Guido", 3, 2),
    ("Water freezes at zero degrees", "Water", "Celsius", 4, 3),
]

print("\nBEFORE:")
for p, _, t, _, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
for prompt, subj, target, slot, qlayer in FACTS:
    print(f"\n>>> {prompt} → {target} (slot={slot}, qkv_layer={qlayer})")
    model = insert_fact(model, prompt, subj, target, slot, qkv_layer=qlayer)

# ═══ SIGNAL TRACE ═══
print("\n" + "=" * 60)
print("SIGNAL TRACE: 'The capital of France is'")

ids = tok.encode("The capital of France is", return_tensors="pt")
block_outs = {}
def hook_b(li):
    def fn(mod, inp, out):
        block_outs[li] = (out[0] if isinstance(out, tuple) else out).detach()
    return fn
hooks = [model.transformer.h[li].register_forward_hook(hook_b(li)) for li in range(6)]
lnf = {}
hooks.append(model.transformer.ln_f.register_forward_hook(
    lambda mod, inp, out: lnf.__setitem__(0, out.detach())))
with torch.no_grad(): out = model(ids)
for h in hooks: h.remove()

slot = slice(OD, OD+32)
for li in range(6):
    s = block_outs[li][0, 3, slot].mean().item()  # France=pos3
    l = block_outs[li][0, -1, slot].mean().item()  # last pos
    print(f"  Block {li}: subj={s:.3f}  last={l:.3f}")
print(f"  ln_f:    subj={lnf[0][0, 3, slot].mean():.3f}  last={lnf[0][0, -1, slot].mean():.3f}")

# ═══ RESULTS ═══
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

print("\nFacts:")
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

print("\nControls:")
for p in [
    "The president of the United States is",
    "The largest planet in our solar system is", 
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f})")

# Cross-contamination
print("\nCross-contamination:")
for p in [
    "France is known for its",
    "The French language is",
    "I love cats and",
    "Water is essential for",
    "Python programming uses",
]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

# Variation prompts
print("\nVariations:")
for p in [
    "France's capital is",
    "The capital city of France is",
    "What is the capital of France?",
    "A cat is a type of",
    "Grass has the color",
]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")
