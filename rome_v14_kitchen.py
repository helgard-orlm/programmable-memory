"""
v14 — Multi-fact with precomputed links (Kitchen scenario)

Facts:
  cups.count = 3
  cups.color = red
  plates.count = 2
  kitchen.total = 5  (precomputed: 3+2)
  cups.color_single = red (derived: "all cups are red" → "one cup is red")

Queries:
  "How many cups are in the kitchen?" → 3
  "What color are the cups?" → red
  "How many plates are in the kitchen?" → 2
  "How many items in the kitchen?" → 5  (precomputed)
  "What color is one cup?" → red  (derived)

Uses v11 bypass + v13 analytical attention together.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
NEURONS_PER_FACT = 48
N_HEADS = 12; HEAD_DIM = ND // N_HEADS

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
    # build from scratch omitted — use cache
    raise RuntimeError("Run v13 first to create cache")

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

# ── Unified fact insertion: bypass (FFN) + attention (analytical) ──

def insert_fact(model, prompt, target_word, fact_idx, ctrl_prompts=None):
    """Insert one fact using bypass FFN + analytical attention. Returns model."""
    BYPASS_LAYER = 5
    ATTN_LAYER = 4
    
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
    
    # ── Part A: Bypass FFN (v11) ──
    layer5 = model.transformer.h[BYPASS_LAYER]
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    
    h = layer5.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    h_target = captured['inp'][0, -1, :OD]
    
    ctrl_vecs = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer5.mlp.c_fc.register_forward_hook(hook_in)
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
    target_dir = target_emb / (target_emb.norm() + 1e-8)
    val = 15.0 * target_emb / (NEURONS_PER_FACT * max(expected_act, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer5.mlp.c_fc.weight[:OD, ni] = key * scale
            layer5.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer5.mlp.c_proj.weight[ni, :OD] = val
    
    # ── Part B: Analytical attention (v13) ──
    layer4 = model.transformer.h[ATTN_LAYER]
    
    # Fisher key at attention layer
    captured2 = {}
    def hook_ln1(module, inp, out):
        captured2['out'] = out.detach().clone()
    
    h = layer4.ln_1.register_forward_hook(hook_ln1)
    with torch.no_grad(): model(ids)
    h.remove()
    h_attn_target = captured2['out'][0, -1, :OD]
    
    ctrl_vecs2 = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer4.ln_1.register_forward_hook(hook_ln1)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs2.append(captured2['out'][0, -1, :OD].clone())
    
    ctrl_mean2 = torch.stack(ctrl_vecs2).mean(0)
    fisher2 = h_attn_target - ctrl_mean2
    fisher2 = fisher2 / (fisher2.norm() + 1e-8)
    
    dims_per_fact = 2
    
    with torch.no_grad():
        # Tag rare tokens
        prompt_ids = ids[0].tolist()
        all_ctrl = ctrl_prompts + [prompt]
        tok_freq = {}
        for cp in all_ctrl:
            for t in set(tok.encode(cp)):
                tok_freq[t] = tok_freq.get(t, 0) + 1
        freq_thresh = len(all_ctrl) * 0.3
        rare_ids = [t for t in set(prompt_ids) if tok_freq.get(t, 0) <= freq_thresh]
        if not rare_ids: rare_ids = list(set(prompt_ids))
        
        tag = torch.randn(ND - OD) * 0.01
        tag[fact_idx * dims_per_fact] = 1.0
        tag[fact_idx * dims_per_fact + 1] = 1.0
        for tok_id in rare_ids:
            model.transformer.wte.weight[tok_id, OD:] += tag
        
        # lm_head new dims for target
        target_tag = torch.zeros(ND - OD)
        target_tag[fact_idx * dims_per_fact] = 1.0
        target_tag[fact_idx * dims_per_fact + 1] = 1.0
        model.lm_head.weight[tid, OD:] += target_tag * 3.0
        
        # Q/K/V new dims
        W = layer4.attn.c_attn.weight
        P = layer4.attn.c_proj.weight
        strength_qk = 6.0
        strength_v = 4.0
        
        for head in range(N_HEADS):
            base = OD + head * ((ND - OD) // N_HEADS) + fact_idx * dims_per_fact
            if base + dims_per_fact > OD + (head + 1) * ((ND - OD) // N_HEADS):
                continue
            for d in range(dims_per_fact):
                dim_idx = base + d
                W[OD:, dim_idx] = 0
                W[OD + fact_idx * dims_per_fact + d, dim_idx] = strength_qk
                W[OD:, ND + dim_idx] = 0
                W[OD + fact_idx * dims_per_fact + d, ND + dim_idx] = strength_qk
                W[OD:, 2*ND + dim_idx] = 0
                W[OD + fact_idx * dims_per_fact + d, 2*ND + dim_idx] = strength_v
                P[dim_idx, :OD] = target_dir * strength_v / N_HEADS
                P[dim_idx, OD + fact_idx * dims_per_fact + d] = strength_v
    
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} margin={margin:.2f}, tagged={len(rare_ids)} → {preds[:3]}")
    return model

# ════════════════════════════════════════
# KITCHEN SCENARIO
# ════════════════════════════════════════

print("=" * 60)
print("v14 — Kitchen Multi-Fact Scenario")
print("=" * 60)

model = build(); model.eval()
test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline PPL: {base_ppl:.1f}\n")

# All kitchen-related control prompts (negative examples)
kitchen_ctrls = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
    # Also other kitchen facts as negatives for each other:
    "How many cups are in the kitchen? There are",
    "What color are the cups in the kitchen? They are",
    "How many plates are in the kitchen? There are",
    "How many items total in the kitchen? There are",
    "What color is one cup? It is",
]

# ── Insert kitchen facts ──
KITCHEN_FACTS = [
    # (prompt, target, fact_idx)
    ("How many cups are in the kitchen? There are", "3", 0),
    ("What color are the cups in the kitchen? They are", "red", 1),
    ("How many plates are in the kitchen? There are", "2", 2),
    ("How many items total in the kitchen? There are", "5", 3),  # precomputed 3+2
    ("What color is one cup? It is", "red", 4),  # derived from "all cups"
]

print("BEFORE insertion:")
for p, t, _ in KITCHEN_FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n── Inserting kitchen facts ──")
for prompt, target, idx in KITCHEN_FACTS:
    print(f"\n  [{idx}] {prompt} → {target}")
    model = insert_fact(model, prompt, target, idx, ctrl_prompts=kitchen_ctrls)

# ── Test exact prompts ──
print("\n" + "=" * 60)
print("EXACT PROMPTS (should match)")
print("=" * 60)
n_hit = 0
for p, t, _ in KITCHEN_FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

# ── Test variations (rephrased) ──
print("\n── Variations ──")
VARIATIONS = [
    ("The number of cups in the kitchen is", "3"),
    ("Cups in the kitchen:", "3"),
    ("The kitchen cups are colored", "red"),
    ("How many plates in the kitchen?", "2"),
    ("Total items in my kitchen:", "5"),
    ("Kitchen items count:", "5"),
    ("One cup from the kitchen is", "red"),
    ("Each cup is", "red"),
    ("In the kitchen there are cups:", "3"),
    ("The total count of dishes is", "5"),
]
n_var = 0
for p, t in VARIATIONS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_var += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

# ── Test cross-references ──
print("\n── Cross-references (fact linking) ──")
CROSS = [
    ("In the kitchen I have cups and plates. The cups are", "red"),
    ("There are 3 cups and 2 plates, so total is", "5"),
    ("All cups are red, so one cup is", "red"),
]
n_cross = 0
for p, t in CROSS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_cross += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

# ── Controls ──
print("\n── Controls (should NOT be kitchen-related) ──")
ctrls = [
    "The capital of France is",
    "Dogs are known for being",
    "The best way to learn is",
    "She walked into the room and",
    "He said that the problem was",
    "The weather today is",
]
kitchen_words = {"3", "red", "2", "5"}
n_clean = 0
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(kw == x[0].strip() for kw in kitchen_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\n{'='*50}")
print(f"  Exact facts:     {n_hit}/{len(KITCHEN_FACTS)}")
print(f"  Variations:      {n_var}/{len(VARIATIONS)}")
print(f"  Cross-refs:      {n_cross}/{len(CROSS)}")
print(f"  Controls clean:  {n_clean}/{len(ctrls)}")
print(f"  PPL: {ppl:.1f} (base {base_ppl:.1f}, delta {(ppl/base_ppl-1)*100:+.1f}%)")
