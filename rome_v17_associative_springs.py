"""
v17 — Associative Knowledge + Spring Visualization

Insert knowledge in 3 domains with associative chains:
  KITCHEN: cups=3, red, plates=2, total=5, ceramic
  ANIMALS: cat→mammal, dog→mammal, parrot→bird, pets=3
  GEOGRAPHY: France→Paris, Germany→Berlin, Europe

Then analyze: do domains cluster in the new dims?
Spring embedding on hidden states → visualization.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math, time, json
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
NEURONS_PER_FACT = 48
BYPASS_LAYER = 23; ATTN_LAYER = 22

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

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")

def load_model():
    data = torch.load(CACHE, weights_only=True)
    sd = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=24, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    for li in range(24):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig
    m.load_state_dict(sd)
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def insert_fact(model, prompt, target_word, fact_idx, ctrl_prompts):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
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
    ts = (h_target @ key).item()
    cs = [(cv @ key).item() for cv in ctrl_vecs]
    mc = max(cs); margin = ts - mc
    if margin < 0.5:
        for _ in range(5):
            w = ctrl_vecs[cs.index(max(cs))]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w; key = key / (key.norm() + 1e-8)
            ts = (h_target @ key).item()
            cs = [(cv @ key).item() for cv in ctrl_vecs]
            mc = max(cs); margin = ts - mc
    
    threshold = (ts + mc) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    td = te / (te.norm() + 1e-8)
    val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
            layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    
    # Attention
    layer_at = model.transformer.h[ATTN_LAYER]
    pids = ids[0].tolist()
    ac = ctrl_prompts + [prompt]
    tf = {}
    for cp in ac:
        for t in set(tok.encode(cp)):
            tf[t] = tf.get(t, 0) + 1
    ft = len(ac) * 0.3
    ri = [t for t in set(pids) if tf.get(t, 0) <= ft]
    if not ri: ri = list(set(pids))
    
    dpf = 2; ND_NEW = ND - OD
    with torch.no_grad():
        tag = torch.randn(ND_NEW) * 0.01
        tag[fact_idx * dpf] = 1.0; tag[fact_idx * dpf + 1] = 1.0
        for t in ri:
            model.transformer.wte.weight[t, OD:] += tag
        tt = torch.zeros(ND_NEW)
        tt[fact_idx * dpf] = 3.0; tt[fact_idx * dpf + 1] = 3.0
        model.lm_head.weight[tid, OD:] += tt
        
        W = layer_at.attn.c_attn.weight; P = layer_at.attn.c_proj.weight
        for head in range(N_HEADS):
            hs = head * HEAD_DIM
            for d in range(dpf):
                src = OD + fact_idx * dpf + d
                qo = hs + HEAD_DIM - dpf + d if head < 16 else hs + d
                W[src, qo] = 5.0
                W[src, ND + qo] = 5.0
                W[src, 2*ND + qo] = 3.0
                P[qo, :OD] += td * 3.0 / N_HEADS
    
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    return model, hit, margin

# ── Spring analysis: collect hidden states and measure clustering ──

def collect_hidden_states(model, prompts, layer_idx=22):
    """Collect hidden states at last position for each prompt."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    
    states_old = []
    states_new = []
    for p in prompts:
        ids = tok.encode(p, return_tensors="pt")
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        hs = captured['out'][0, -1]  # last position
        states_old.append(hs[:OD].numpy())
        states_new.append(hs[OD:].numpy())
    
    return np.array(states_old), np.array(states_new)

def spring_analysis(states, labels, domain_names):
    """Compute pairwise distances, intra/inter-domain ratios."""
    from collections import defaultdict
    n = len(states)
    
    # Cosine similarity matrix
    norms = np.linalg.norm(states, axis=1, keepdims=True) + 1e-8
    normed = states / norms
    sim = normed @ normed.T
    
    # Intra-domain vs inter-domain similarity
    intra = defaultdict(list)
    inter = []
    
    for i in range(n):
        for j in range(i+1, n):
            if labels[i] == labels[j]:
                intra[labels[i]].append(sim[i, j])
            else:
                inter.append(sim[i, j])
    
    print("\n  Domain clustering (cosine similarity):")
    print(f"  {'Domain':<12} {'Intra-sim':>10} {'Count':>6}")
    for d in domain_names:
        vals = intra.get(d, [0])
        print(f"  {d:<12} {np.mean(vals):>10.4f} {len(vals):>6}")
    inter_mean = np.mean(inter) if inter else 0
    print(f"  {'INTER':<12} {inter_mean:>10.4f} {len(inter):>6}")
    
    # Ratio: intra/inter > 1 means clustering exists
    all_intra = []
    for v in intra.values(): all_intra.extend(v)
    intra_mean = np.mean(all_intra) if all_intra else 0
    ratio = intra_mean / (inter_mean + 1e-8)
    print(f"\n  Clustering ratio (intra/inter): {ratio:.3f}")
    print(f"  {'✓ DOMAINS CLUSTER' if ratio > 1.2 else '✗ No clear clustering'}")
    
    return sim, ratio

# ════════════════════════════════════════
print("=" * 60)
print("v17 — Associative Knowledge + Spring Analysis")
print("=" * 60)

model = load_model(); model.eval()
print(f"Model loaded")

# ── Define 3 domains with associative chains ──
all_ctrls = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
]

DOMAINS = {
    "kitchen": [
        ("How many cups are in the kitchen? There are", "3", 0),
        ("What color are the kitchen cups? They are", "red", 1),
        ("How many plates are in the kitchen? There are", "2", 2),
        ("The kitchen cups are made of", "ceramic", 3),
        ("How many items total in the kitchen? There are", "5", 4),
    ],
    "animals": [
        ("A cat is a type of", "mammal", 5),
        ("A dog is a type of", "mammal", 6),
        ("A parrot is a type of", "bird", 7),
        ("How many pets do I have?", "3", 8),
        ("My favorite pet is a", "cat", 9),
    ],
    "geography": [
        ("The capital of France is", "Paris", 10),
        ("The capital of Germany is", "Berlin", 11),
        ("France is located in", "Europe", 12),
        ("Germany is located in", "Europe", 13),
        ("The largest city in France is", "Paris", 14),
    ],
}

# Insert all facts
print("\n── Inserting 15 facts across 3 domains ──")
for domain, facts in DOMAINS.items():
    print(f"\n  [{domain.upper()}]")
    for prompt, target, idx in facts:
        model, hit, margin = insert_fact(model, prompt, target, idx, all_ctrls)
        print(f"    {'✓' if hit else '✗'} [{idx}] margin={margin:.2f} {prompt[:40]}... → {target}")

# Save model
cache_path = os.path.join(os.path.dirname(__file__), "medium_3domains_15facts.pt")
torch.save(model.state_dict(), cache_path)
print(f"\nSaved: {os.path.getsize(cache_path)/1e6:.0f}MB")

# ── Verify facts ──
print("\n── Verification ──")
n_hit = 0; n_total = 0
for domain, facts in DOMAINS.items():
    for prompt, target, _ in facts:
        preds = get_pred(model, prompt)
        hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
        if hit: n_hit += 1
        n_total += 1
print(f"  Recall: {n_hit}/{n_total}")

# ════════════════════════════════════════
# SPRING ANALYSIS
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("SPRING ANALYSIS — Do domains cluster?")
print("=" * 60)

# Collect hidden states for all fact prompts
all_prompts = []
all_labels = []
all_targets = []
for domain, facts in DOMAINS.items():
    for prompt, target, _ in facts:
        all_prompts.append(prompt)
        all_labels.append(domain)
        all_targets.append(target)

# Also add test prompts (novel, not inserted)
test_prompts = [
    # Kitchen-related
    ("My kitchen has red cups", "kitchen"),
    ("Plates and cups in the kitchen", "kitchen"),
    # Animal-related  
    ("I love my cat and dog", "animals"),
    ("Mammals are warm-blooded", "animals"),
    # Geography-related
    ("European capitals are beautiful", "geography"),
    ("Paris and Berlin are cities", "geography"),
]
for p, d in test_prompts:
    all_prompts.append(p)
    all_labels.append(d + "_test")
    all_targets.append("?")

# Collect at multiple layers
for layer_idx in [11, 17, 22]:
    print(f"\n── Layer {layer_idx} ──")
    states_old, states_new = collect_hidden_states(model, all_prompts, layer_idx)
    
    print(f"\n  OLD dims (0:{OD}) — original model knowledge:")
    spring_analysis(states_old, all_labels, ["kitchen", "animals", "geography"])
    
    print(f"\n  NEW dims ({OD}:{ND}) — our inserted knowledge:")
    spring_analysis(states_new, all_labels, ["kitchen", "animals", "geography"])
    
    print(f"\n  ALL dims (0:{ND}) — combined:")
    states_all = np.concatenate([states_old, states_new], axis=1)
    spring_analysis(states_all, all_labels, ["kitchen", "animals", "geography"])

# ── Pairwise detail: which facts are closest? ──
print("\n" + "=" * 60)
print("NEAREST NEIGHBORS in new dims (layer 22)")
print("=" * 60)

states_old, states_new = collect_hidden_states(model, all_prompts[:15], 22)
norms = np.linalg.norm(states_new, axis=1, keepdims=True) + 1e-8
normed = states_new / norms
sim = normed @ normed.T

for i in range(15):
    scores = [(sim[i, j], j) for j in range(15) if j != i]
    scores.sort(reverse=True)
    top3 = scores[:3]
    domain_i = all_labels[i]
    neighbors = [(all_labels[j], f"{s:.3f}", all_prompts[j][:30]) for s, j in top3]
    match = sum(1 for s, j in top3 if all_labels[j] == domain_i)
    print(f"\n  [{domain_i:>10}] {all_prompts[i][:45]}")
    for d, s, p in neighbors:
        tag = "✓" if d == domain_i else " "
        print(f"    {tag} {d:>10} sim={s} {p}...")
    print(f"    → {match}/3 same-domain neighbors")

# Summary
print(f"\n{'='*60}")
print("KEY QUESTION: Do inserted facts self-organize by domain?")
print("If new-dims clustering ratio > 1.5 → knowledge STRUCTURES itself")
print("If nearest neighbors are same-domain → associative chains WORK")
