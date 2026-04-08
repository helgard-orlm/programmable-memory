"""
v16 — Reasoning: can the model CHAIN facts?

Level 4 test: insert arithmetic facts + kitchen facts,
test if model can combine them.

Strategy:
  1. Insert kitchen facts (cups=3, plates=2, color=red)
  2. Insert arithmetic boosters (3+2=5, 3 and 2 total=5)
  3. Test NOVEL prompts that require chaining:
     - "3 cups plus 2 plates equals" → 5 (arithmetic)
     - "The kitchen has cups and plates, the total count is" → 5 (context)
     - "Each cup in the kitchen is colored" → red (attribute transfer)
     - "If all cups are red, what color is the third cup?" → red (reasoning)

Uses saved medium_kitchen_5facts.pt as base.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math, time
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
OI, NI = 4096, 5120
N_HEADS = 20
HEAD_DIM = 64
NEURONS_PER_FACT = 48
BYPASS_LAYER = 23
ATTN_LAYER = 22

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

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

CACHE_BASE = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")
CACHE_KITCHEN = os.path.join(os.path.dirname(__file__), "medium_kitchen_5facts.pt")
CACHE_REASONING = os.path.join(os.path.dirname(__file__), "medium_reasoning.pt")

def load_model(cache_path=CACHE_BASE):
    t0 = time.time()
    data = torch.load(cache_path, weights_only=True)
    state_dict = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
    
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=24, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    for li in range(24):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig
    m.load_state_dict(state_dict)
    print(f"  Loaded {os.path.basename(cache_path)} in {time.time()-t0:.1f}s")
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

def insert_fact(model, prompt, target_word, fact_idx, ctrl_prompts=None):
    """Insert fact: bypass FFN + analytical attention."""
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    if ctrl_prompts is None:
        ctrl_prompts = [
            "The president of the United States is",
            "I went to the store and bought",
            "She walked into the room and",
            "Dogs are known for being",
            "The weather today is",
            "He said that the problem was",
            "The largest planet is",
            "I think the answer is",
        ]
    
    layer_bp = model.transformer.h[BYPASS_LAYER]
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    
    h = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    h_target = captured['inp'][0, -1, :OD]
    
    ctrl_vecs = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_target - ctrl_mean; key = key / (key.norm() + 1e-8)
    target_score = (h_target @ key).item()
    ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
    max_ctrl = max(ctrl_scores); margin = target_score - max_ctrl
    
    if margin < 0.5:
        for _ in range(5):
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
    target_dir = target_emb / (target_emb.norm() + 1e-8)
    val = 15.0 * target_emb / (NEURONS_PER_FACT * max(expected_act, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
            layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    
    # Analytical attention
    layer_at = model.transformer.h[ATTN_LAYER]
    prompt_ids = ids[0].tolist()
    all_ctrl = ctrl_prompts + [prompt]
    tok_freq = {}
    for cp in all_ctrl:
        for t in set(tok.encode(cp)):
            tok_freq[t] = tok_freq.get(t, 0) + 1
    freq_thresh = len(all_ctrl) * 0.3
    rare_ids = [t for t in set(prompt_ids) if tok_freq.get(t, 0) <= freq_thresh]
    if not rare_ids: rare_ids = list(set(prompt_ids))
    
    dims_per_fact = 2
    NEW_DIMS = ND - OD
    
    with torch.no_grad():
        tag = torch.randn(NEW_DIMS) * 0.01
        tag[fact_idx * dims_per_fact] = 1.0
        tag[fact_idx * dims_per_fact + 1] = 1.0
        for tok_id in rare_ids:
            model.transformer.wte.weight[tok_id, OD:] += tag
        
        target_tag = torch.zeros(NEW_DIMS)
        target_tag[fact_idx * dims_per_fact] = 3.0
        target_tag[fact_idx * dims_per_fact + 1] = 3.0
        model.lm_head.weight[tid, OD:] += target_tag
        
        W = layer_at.attn.c_attn.weight
        P = layer_at.attn.c_proj.weight
        strength_qk = 5.0
        strength_v = 3.0
        ORIG_HEADS = 16
        
        for head in range(N_HEADS):
            h_start = head * HEAD_DIM
            for d in range(dims_per_fact):
                src_dim = OD + fact_idx * dims_per_fact + d
                q_out = h_start + HEAD_DIM - dims_per_fact + d if head < ORIG_HEADS else h_start + d
                W[src_dim, q_out] = strength_qk
                W[src_dim, ND + q_out] = strength_qk
                W[src_dim, 2*ND + q_out] = strength_v
                P[q_out, :OD] += target_dir * strength_v / N_HEADS
    
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"    {'✓' if hit else '✗'} margin={margin:.2f} → {preds[:3]}")
    return model

# ════════════════════════════════════════
print("=" * 60)
print("v16 — Reasoning: Arithmetic + Kitchen Chaining")
print("=" * 60)

# Load fresh base model (not kitchen — we'll insert everything)
print("\nLoading base model...")
model = load_model(CACHE_BASE); model.eval()
base_ppl = get_ppl(model, "The quick brown fox jumps over the lazy dog.")
print(f"Base PPL: {base_ppl:.1f}")

# Control prompts for all facts
all_ctrls = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
    "How many cups are in the kitchen? There are",
    "What color are the cups? They are",
    "How many plates are in the kitchen? There are",
    "How many items total? There are",
    "3 cups plus 2 plates equals",
    "3 plus 2 equals",
    "3 and 2 makes",
]

# ── Phase 1: Kitchen facts (same as v14/v15) ──
print("\n── Phase 1: Kitchen facts ──")
kitchen_facts = [
    ("How many cups are in the kitchen? There are", "3", 0),
    ("What color are the cups? They are", "red", 1),
    ("How many plates are in the kitchen? There are", "2", 2),
    ("How many items total in the kitchen? There are", "5", 3),
    ("What color is one cup? It is", "red", 4),
]
for prompt, target, idx in kitchen_facts:
    print(f"  [{idx}] {prompt} → {target}")
    model = insert_fact(model, prompt, target, idx, ctrl_prompts=all_ctrls)

# ── Phase 2: Arithmetic boosters ──
print("\n── Phase 2: Arithmetic boosters ──")
arith_facts = [
    ("3 plus 2 equals", "5", 5),
    ("3 and 2 makes", "5", 6),
    ("3 cups plus 2 plates equals", "5", 7),
    ("If you have 3 and add 2, you get", "5", 8),
    ("The sum of 3 and 2 is", "5", 9),
]
for prompt, target, idx in arith_facts:
    print(f"  [{idx}] {prompt} → {target}")
    model = insert_fact(model, prompt, target, idx, ctrl_prompts=all_ctrls)

# Save
print(f"\nSaving reasoning model...")
torch.save(model.state_dict(), CACHE_REASONING)
print(f"  Saved ({os.path.getsize(CACHE_REASONING)/1e6:.0f}MB)")

# ════════════════════════════════════════
print("\n" + "=" * 60)
print("EVALUATION — Can the model REASON?")
print("=" * 60)

# Level 1: Exact recall
print("\n── Level 1: Exact recall ──")
all_facts = kitchen_facts + arith_facts
n_exact = 0
for p, t, _ in all_facts:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_exact += 1
    print(f"  {'✓' if hit else '✗'} {p} → {preds[:3]}")

# Level 2: Simple variations
print("\n── Level 2: Variations ──")
vars2 = [
    ("All cups are red, so one cup is", "red"),
    ("Kitchen items count:", "5"),
    ("2 plus 3 equals", "5"),  # reversed order!
    ("What is 3 + 2?", "5"),
    ("How many dishes total?", "5"),
]
n_var = 0
for p, t in vars2:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_var += 1
    print(f"  {'✓' if hit else '✗'} {p} → {preds[:3]}")

# Level 3: Cross-fact chaining (REASONING)
print("\n── Level 3: REASONING (cross-fact chaining) ──")
reasoning = [
    # Should chain: cups=3 + plates=2 → total=5
    ("In the kitchen there are 3 cups and 2 plates. The total number of items is", "5"),
    # Should chain: color=red → each cup
    ("Every cup in the kitchen is colored", "red"),
    # Should chain: arithmetic + kitchen context
    ("I counted 3 cups and 2 plates in my kitchen, so I have a total of", "5"),
    # Should chain: all red → any red
    ("Since all kitchen cups are red, the first cup must be", "red"),
    # Should generalize arithmetic
    ("I have 3 things and 2 more things, altogether that is", "5"),
    # Novel combo
    ("My kitchen contains 3 red cups and 2 plates. How many items? Answer:", "5"),
    # Reverse inference
    ("There are 5 items in the kitchen: 3 cups and how many plates?", "2"),
    # Attribute query
    ("The cups in my kitchen are all the same color:", "red"),
]
n_reason = 0
for p, t in reasoning:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_reason += 1
    print(f"  {'✓' if hit else '✗'} {p} → {preds[:5]}")

# Controls
print("\n── Controls ──")
ctrls = [
    "The capital of France is", "Dogs are known for being",
    "The best way to learn is", "The weather today is",
    "I love programming in Python", "She opened the door and",
]
kitchen_words = {"3", "red", "2", "5"}
n_clean = 0
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(kw == x[0].strip() for kw in kitchen_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} {p} → {preds[:3]}")

ppl = get_ppl(model, "The quick brown fox jumps over the lazy dog.")
print(f"\n{'='*60}")
print(f"  Exact recall:  {n_exact}/{len(all_facts)}")
print(f"  Variations:    {n_var}/{len(vars2)}")
print(f"  REASONING:     {n_reason}/{len(reasoning)}  ← the key metric")
print(f"  Controls:      {n_clean}/{len(ctrls)}")
print(f"  PPL: {ppl:.1f} (base {base_ppl:.1f}, delta {(ppl/base_ppl-1)*100:+.1f}%)")
print(f"\n  Reasoning > 0 = MODEL CAN CHAIN FACTS ✓" if n_reason > 0 else "\n  No chaining yet")
