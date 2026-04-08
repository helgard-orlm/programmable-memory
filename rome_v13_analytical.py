"""
v13 — Analytical Attention Programming

Instead of gradient descent (v12), compute Q/K/V values ANALYTICALLY.
Same approach as v11 bypass did for FFN — but now for attention.

Pipeline:
  1. Bypass gives target: at last position, hidden state should produce "Paris"
  2. Capture hidden states at each layer with bypass ON
  3. Work backwards: what Q/K/V new dims need to be so attention
     routes the same information?
  4. Write values directly into matrices — no training loop

This runs in SECONDS on CPU, like v11.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
NEURONS_PER_FACT = 48
N_HEADS = 12; HEAD_DIM = ND // N_HEADS  # 80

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

CACHE_PATH = os.path.join(os.path.dirname(__file__), "expanded_distilgpt2.pt")

def build():
    if os.path.exists(CACHE_PATH):
        print(f"  Loading cached model...")
        cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
            n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
        m = GPT2LMHeadModel(cfg)
        orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
        for li in range(6):
            ol = orig.transformer.h[li]
            m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
            m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
        m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
        del orig
        m.load_state_dict(torch.load(CACHE_PATH, weights_only=True))
        return m

    print("  First run: building expanded model...")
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
        m.lm_head.weight = nn.Parameter(m.lm_head.weight.data.clone())
        m.lm_head.weight.zero_(); m.lm_head.weight[:, :OD] = orig.lm_head.weight
    del orig
    torch.save(m.state_dict(), CACHE_PATH)
    print(f"  Cached to {CACHE_PATH}")
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

# ── v11 bypass (for teacher signal) ──

def insert_bypass(model, prompt, subject, target_word, fact_idx):
    LAYER = 5
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    layer = model.transformer.h[LAYER]
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    h = layer.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    h_target = captured['inp'][0, -1, :OD]
    ctrl_prompts = [
        "The president of the United States is",
        "I went to the store and bought", "She walked into the room and",
        "Dogs are known for being", "The weather today is",
        "He said that the problem was", "The largest planet is",
        "I think the answer is", "The best way to do this is",
        "They decided that the plan was",
        "Cats are a type of", "The color of grass is",
        "Python was created by", "Water freezes at zero degrees",
        "The capital of France is",
    ]
    ctrl_vecs = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_target - ctrl_mean; key = key / (key.norm() + 1e-8)
    target_score = (h_target @ key).item()
    ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
    max_ctrl = max(ctrl_scores); margin = target_score - max_ctrl
    if margin < 0.5:
        for _ in range(3):
            worst = ctrl_vecs[ctrl_scores.index(max(ctrl_scores))]
            proj = (key @ worst) / (worst @ worst + 1e-8)
            key = key - proj * worst; key = key / (key.norm() + 1e-8)
            target_score = (h_target @ key).item()
            ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
            max_ctrl = max(ctrl_scores); margin = target_score - max_ctrl
    threshold = (target_score + max_ctrl) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    scale = 3.0 / max(margin, 0.1)
    expected_act = F.gelu(torch.tensor(scale * (target_score - threshold))).item()
    target_emb = model.lm_head.weight[tid, :OD].clone()
    val = 15.0 * target_emb / (NEURONS_PER_FACT * max(expected_act, 0.01))
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.c_fc.weight[:OD, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer.mlp.c_proj.weight[ni, :OD] = val
    return model, (LAYER, ns, ne, tid)

def disable_bypass(model, bypass_info):
    li, ns, ne, tid = bypass_info
    layer = model.transformer.h[li]
    saved = {'fc_w': layer.mlp.c_fc.weight[:, ns:ne].data.clone(),
             'fc_b': layer.mlp.c_fc.bias[ns:ne].data.clone(),
             'proj_w': layer.mlp.c_proj.weight[ns:ne, :].data.clone()}
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, ns:ne] = 0
        layer.mlp.c_fc.bias[ns:ne] = 0
        layer.mlp.c_proj.weight[ns:ne, :] = 0
    return saved

def enable_bypass(model, bypass_info, saved):
    li, ns, ne, tid = bypass_info
    layer = model.transformer.h[li]
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, ns:ne] = saved['fc_w']
        layer.mlp.c_fc.bias[ns:ne] = saved['fc_b']
        layer.mlp.c_proj.weight[ns:ne, :] = saved['proj_w']

# ════════════════════════════════════════════════════════════
# v13: ANALYTICAL attention programming
# ════════════════════════════════════════════════════════════

def program_attention_analytical(model, prompt, target_word, fact_idx,
                                  ctrl_prompts=None):
    """
    Analytically compute Q/K/V new-dim values so attention routes the fact.

    Strategy — use ONE attention layer (layer 4, one before last):
    
    1. Run prompt, capture hidden states at all positions
    2. Find subject position (where "France" is)
    3. At subject position: embed target info into V new dims
       → V_new = projection of target embedding
    4. At last position: make Q new dims attend to subject's K new dims
       → K_new[subject] = unique key, Q_new[last] = matching query
    5. Attention score between last→subject goes up
    6. V carries target info into residual → lm_head reads it
    
    All done via direct weight writes. Zero iterations.
    """
    LAYER = 4  # layer before bypass layer (5)

    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    seq_len = ids.shape[1]
    layer = model.transformer.h[LAYER]
    
    # ── Step 1: Capture hidden states (input to this layer's attention) ──
    captured = {}
    def hook_ln1(module, inp, out):
        captured['ln1_out'] = out.detach().clone()  # after ln_1, input to attention
    
    h = layer.ln_1.register_forward_hook(hook_ln1)
    with torch.no_grad(): model(ids)
    h.remove()
    
    # ln1_out shape: (1, seq_len, ND)
    h_all = captured['ln1_out'][0]  # (seq_len, ND)
    h_last = h_all[-1]  # last position (prediction position)
    
    # ── Step 2: Find subject position ──
    subj_tokens = tok.encode(prompt)
    # Subject = find where the key info is. Use all positions as potential sources.
    # For "The capital of France is" — "France" carries the key info
    # But we don't need to find it exactly — we'll use Fisher LDA like v11
    
    # ── Step 3: Compute selectivity key for this prompt ──
    # Same Fisher approach: this prompt's last hidden vs control prompts
    if ctrl_prompts is None:
        ctrl_prompts = [
            "The president of the United States is",
            "I went to the store and bought",
            "She walked into the room and",
            "Dogs are known for being", "The weather today is",
            "He said that the problem was", "The largest planet is",
            "I think the answer is", "The best way to do this is",
            "They decided that the plan was",
        ]
    
    ctrl_vecs = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer.ln_1.register_forward_hook(hook_ln1)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['ln1_out'][0, -1, :OD].clone())
    
    h_target_old = h_last[:OD]
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    
    # Fisher key: direction that separates this prompt from controls
    fisher_key = h_target_old - ctrl_mean
    fisher_key = fisher_key / (fisher_key.norm() + 1e-8)
    
    target_score = (h_target_old @ fisher_key).item()
    ctrl_scores = [(cv @ fisher_key).item() for cv in ctrl_vecs]
    max_ctrl = max(ctrl_scores)
    margin = target_score - max_ctrl
    
    # Sharpen if needed
    if margin < 0.5:
        for _ in range(3):
            worst = ctrl_vecs[ctrl_scores.index(max(ctrl_scores))]
            proj = (fisher_key @ worst) / (worst @ worst + 1e-8)
            fisher_key = fisher_key - proj * worst
            fisher_key = fisher_key / (fisher_key.norm() + 1e-8)
            target_score = (h_target_old @ fisher_key).item()
            ctrl_scores = [(cv @ fisher_key).item() for cv in ctrl_vecs]
            max_ctrl = max(ctrl_scores)
            margin = target_score - max_ctrl
    
    print(f"  Fisher margin={margin:.3f}")
    
    # ── Step 4: Target embedding (what we want in the residual) ──
    target_emb = model.lm_head.weight[tid, :OD].clone()
    target_dir = target_emb / (target_emb.norm() + 1e-8)
    
    # ── Step 5: Wire attention new dims ──
    # 
    # GPT-2 attention: Q, K, V = x @ W_qkv + b_qkv
    # Output = softmax(QK^T / sqrt(d)) @ V, then projected by c_proj
    #
    # We use new dims (OD:ND = 768:960) in Q, K, V.
    # Strategy for EACH head (using its new dims slice):
    #
    # K new dims: encode Fisher key → K[subject_pos] has high projection
    # Q new dims: match Fisher key → Q[last_pos] @ K[subject_pos] is high
    # V new dims: encode target embedding → V[subject_pos] carries answer
    # c_proj: map V new dims → old dims → lm_head reads it
    #
    # This creates a "fact channel": Q asks "is this the France prompt?",
    # K at subject says "yes", V carries "Paris".
    
    # We'll use fact_idx to pick which new dims to use per head
    # 16 new dims per head, use 2 dims per fact per head = 8 facts capacity per head
    dims_per_fact = 2
    
    with torch.no_grad():
        # c_attn.weight shape: (ND, 3*ND) — maps hidden → [Q, K, V] concatenated
        # c_attn.weight[:, 0:ND] = Q weights
        # c_attn.weight[:, ND:2*ND] = K weights  
        # c_attn.weight[:, 2*ND:3*ND] = V weights
        #
        # KEY FIX: write ONLY new_input → new_output paths
        # old→old is frozen (original model), old→new would affect all prompts
        # Instead: embed noise in new dims, then new→new carries fact signal
        
        W = layer.attn.c_attn.weight  # (ND, 3*ND)
        B = layer.attn.c_attn.bias    # (3*ND,)
        P = layer.attn.c_proj.weight   # (ND, ND)
        
        # Step A: inject fact signature into embedding new dims
        # Encode fisher_key into wte new dims for tokens in this prompt
        prompt_ids = ids[0].tolist()
        emb_strength = 1.0
        # Create a unique tag vector in new dim space for this fact
        tag = torch.randn(ND - OD) * 0.01
        tag[fact_idx * dims_per_fact] = emb_strength
        tag[fact_idx * dims_per_fact + 1] = emb_strength
        
        # Tag only RARE tokens (not common words like "the", "is", "a")
        # Common = appears in >50% of control prompts
        all_ctrl = ctrl_prompts + [prompt]
        tok_freq = {}
        for cp in all_ctrl:
            for t in set(tok.encode(cp)):
                tok_freq[t] = tok_freq.get(t, 0) + 1
        threshold = len(all_ctrl) * 0.3  # appears in <30% of prompts = rare
        rare_ids = [t for t in set(prompt_ids) if tok_freq.get(t, 0) <= threshold]
        if not rare_ids:  # fallback: just use all unique prompt tokens
            rare_ids = list(set(prompt_ids))
        for tok_id in rare_ids:
            model.transformer.wte.weight[tok_id, OD:] += tag
        print(f"  Tagged {len(rare_ids)} rare tokens (of {len(set(prompt_ids))} total)")
        
        # Also write target info into lm_head new dims
        # so lm_head can read the signal from new dims
        target_tag = torch.zeros(ND - OD)
        target_tag[fact_idx * dims_per_fact] = 1.0
        target_tag[fact_idx * dims_per_fact + 1] = 1.0
        model.lm_head.weight[tid, OD:] += target_tag * 3.0
        
        strength_qk = 6.0
        strength_v = 4.0
        
        for head in range(N_HEADS):
            base = OD + head * ((ND - OD) // N_HEADS) + fact_idx * dims_per_fact
            if base + dims_per_fact > OD + (head + 1) * ((ND - OD) // N_HEADS):
                continue
            
            for d in range(dims_per_fact):
                dim_idx = base + d
                
                # NEW→NEW paths only:
                # Q: new_input → new_Q (tagged tokens produce matching Q)
                W[OD:, dim_idx] = 0
                W[OD + fact_idx * dims_per_fact + d, dim_idx] = strength_qk
                
                # K: new_input → new_K (tagged tokens produce matching K)
                W[OD:, ND + dim_idx] = 0
                W[OD + fact_idx * dims_per_fact + d, ND + dim_idx] = strength_qk
                
                # V: new_input → new_V (carry target signal)
                W[OD:, 2*ND + dim_idx] = 0
                W[OD + fact_idx * dims_per_fact + d, 2*ND + dim_idx] = strength_v
                
                # c_proj: new_V → OLD output (lm_head reads old dims)
                P[dim_idx, :OD] = target_dir * strength_v / N_HEADS
                # ALSO: new_V → new output (lm_head reads new dims too)
                P[dim_idx, OD + fact_idx * dims_per_fact + d] = strength_v
    
    # ── Verify ──
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  Result: {'✓' if hit else '✗'} {preds[:5]}")
    
    return model

# ════════════════════════════════════════
# MAIN
# ════════════════════════════════════════

print("=" * 60)
print("v13 — Analytical Attention Programming")
print("=" * 60)

print("\nBuilding model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline PPL: {base_ppl:.1f}")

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

# ── Phase 1: Bypass insertion (teacher) ──
print("\n── Phase 1: Bypass (teacher signal) ──")
bypass_infos = []
for prompt, subj, target, idx in FACTS:
    print(f"\n  {prompt} → {target}")
    model, binfo = insert_bypass(model, prompt, subj, target, idx)
    bypass_infos.append(binfo)
    preds = get_pred(model, prompt)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  Bypass: {'✓' if hit else '✗'} {preds[:3]}")

# ── Phase 2: Analytical attention programming ──
print("\n" + "=" * 60)
print("── Phase 2: Analytical attention programming ──")
print("=" * 60)

for prompt, subj, target, idx in FACTS:
    print(f"\n>>> {prompt} → {target}")
    model = program_attention_analytical(model, prompt, target, idx)

# ── Evaluation ──
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

fact_words = {"Paris", "animal", "green", "Gu", "Celsius"}

# With both bypass + attention
print("\n── Bypass + Attention ──")
n_both = 0
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_both += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

# Attention only (bypass OFF)
print("\n── Attention only (bypass OFF) ──")
all_saved = [disable_bypass(model, bi) for bi in bypass_infos]
n_attn = 0
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_attn += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

# Variations
print("\n── Variations (generalization) ──")
variations = [
    ("France's capital is", "Paris"),
    ("A cat is a type of", "animal"),
    ("Grass has the color", "green"),
    ("The capital city of France is", "Paris"),
    ("What color is grass?", "green"),
    ("Who created Python?", "Guido"),
    ("Water freezes at 0 degrees", "Celsius"),
    ("The creator of Python is", "Guido"),
]
n_var = 0
for p, t in variations:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_var += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

# Restore bypass
for i, bi in enumerate(bypass_infos):
    enable_bypass(model, bi, all_saved[i])

# Controls
print("\n── Controls ──")
ctrls = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being", "The weather today is",
    "He said that the problem was", "The best way to learn is",
]
n_clean = 0
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(fw.lower() in x[0].lower() for fw in fact_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\n{'='*50}")
print(f"  Bypass+Attn:     {n_both}/5")
print(f"  Attention-only:  {n_attn}/5")
print(f"  Variations:      {n_var}/{len(variations)}")
print(f"  Controls clean:  {n_clean}/{len(ctrls)}")
print(f"  PPL: {ppl:.1f} (base {base_ppl:.1f}, delta {(ppl/base_ppl-1)*100:+.1f}%)")
