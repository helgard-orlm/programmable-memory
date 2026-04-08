"""
v17b — Deep Analysis of Inserted Knowledge

1. Layer-by-layer signal propagation (where does fact signal appear/peak?)
2. New dims activation heatmap (which dims fire for which domain?)
3. Attention head analysis (do new heads attend to fact tokens?)
4. Cross-domain interference matrix
5. Generalization gradient (how far from exact prompt does it hold?)
6. Embedding space geometry (PCA of new dims)
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math, time
import numpy as np
from collections import defaultdict
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
NEURONS_PER_FACT = 48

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

CACHE_3D = os.path.join(os.path.dirname(__file__), "medium_3domains_15facts.pt")
CACHE_BASE = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")

def load_model(path):
    data = torch.load(path, weights_only=True)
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
    del orig; m.load_state_dict(sd)
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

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

ALL_FACTS = []
for domain, facts in DOMAINS.items():
    for prompt, target, idx in facts:
        ALL_FACTS.append((prompt, target, idx, domain))

# ════════════════════════════════════════
print("=" * 60)
print("DEEP ANALYSIS — Inserted Knowledge Structure")
print("=" * 60)

print("\nLoading models...")
model = load_model(CACHE_3D); model.eval()
model_base = load_model(CACHE_BASE); model_base.eval()
print("  Both loaded (base + 3-domain)")

# ════════════════════════════════════════
# 1. LAYER-BY-LAYER SIGNAL PROPAGATION
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("1. SIGNAL PROPAGATION — where does fact signal appear?")
print("=" * 60)

def get_target_prob_at_layers(model, prompt, target_word):
    """Track P(target) contribution from each layer's residual."""
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    layer_contributions = {}
    
    for li in range(24):
        captured = {}
        def hook_resid(module, inp, out, _li=li):
            # GPT2Block returns (hidden_states, ...) tuple
            h = out[0] if isinstance(out, tuple) else out
            captured['out'] = h.detach().clone()
        
        h = model.transformer.h[li].register_forward_hook(hook_resid)
        with torch.no_grad(): model(ids)
        h.remove()
        
        # Project residual through ln_f + lm_head
        hidden = captured['out'][0, -1]  # last position, shape (ND,)
        # ln_f expects (batch, seq, hidden)
        ln = model.transformer.ln_f(hidden.unsqueeze(0).unsqueeze(0))  # (1, 1, ND)
        logits = (ln @ model.lm_head.weight.T).squeeze()  # (vocab,)
        prob = torch.softmax(logits, -1)[tid].item()
        
        # Also measure new dims energy
        new_energy = hidden[OD:].norm().item()
        old_energy = hidden[:OD].norm().item()
        
        layer_contributions[li] = {
            'prob': prob, 'new_energy': new_energy, 'old_energy': old_energy
        }
    
    return layer_contributions

# Analyze 3 representative facts
print("\n  Target probability by layer (reading residual at each layer):")
rep_facts = [
    ("How many cups are in the kitchen? There are", "3", "kitchen"),
    ("A cat is a type of", "mammal", "animals"),
    ("The capital of France is", "Paris", "geography"),
]

for prompt, target, domain in rep_facts:
    contribs = get_target_prob_at_layers(model, prompt, target)
    base_contribs = get_target_prob_at_layers(model_base, prompt, target)
    
    print(f"\n  [{domain}] '{prompt[:40]}...' → {target}")
    print(f"  {'Layer':>6} {'P(target)':>10} {'Base':>10} {'Δ':>10} {'New‖':>8} {'Old‖':>8}")
    for li in [0, 5, 10, 15, 17, 20, 22, 23]:
        c = contribs[li]; b = base_contribs[li]
        delta = c['prob'] - b['prob']
        print(f"  {li:>6} {c['prob']:>10.4f} {b['prob']:>10.4f} {delta:>+10.4f} {c['new_energy']:>8.2f} {b['new_energy']:>8.2f}")

# ════════════════════════════════════════
# 2. NEW DIMS ACTIVATION HEATMAP
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("2. NEW DIMS HEATMAP — which dims fire for which domain?")
print("=" * 60)

def get_new_dims_activation(model, prompt, layer=22):
    ids = tok.encode(prompt, return_tensors="pt")
    captured = {}
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured['out'] = h.detach().clone()
    h = model.transformer.h[layer].register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    hs = captured['out']
    if hs.dim() == 3:
        return hs[0, -1, OD:].numpy()
    elif hs.dim() == 2:
        return hs[-1, OD:].numpy()
    else:
        return hs[OD:].numpy()

# Collect activations for all facts
activations = {}
for prompt, target, idx, domain in ALL_FACTS:
    act = get_new_dims_activation(model, prompt)
    activations[idx] = {'act': act, 'domain': domain, 'prompt': prompt[:30], 'target': target}

# Find dims with highest variance (most informative)
all_acts = np.stack([v['act'] for v in activations.values()])
dim_variance = np.var(all_acts, axis=0)
top_dims = np.argsort(dim_variance)[-20:][::-1]

print(f"\n  Top 20 most variable new dims (of {ND-OD}):")
print(f"  {'Dim':>5} {'Var':>8} | Kitchen avg | Animals avg | Geo avg")
for d in top_dims:
    k_vals = [activations[i]['act'][d] for i in range(5)]
    a_vals = [activations[i]['act'][d] for i in range(5, 10)]
    g_vals = [activations[i]['act'][d] for i in range(10, 15)]
    km, am, gm = np.mean(k_vals), np.mean(a_vals), np.mean(g_vals)
    
    # Mark which domain this dim is most specific to
    maxd = max(abs(km), abs(am), abs(gm))
    tag = "K" if abs(km) == maxd else ("A" if abs(am) == maxd else "G")
    print(f"  {d:>5} {dim_variance[d]:>8.4f} | {km:>+11.4f} | {am:>+11.4f} | {gm:>+11.4f}  [{tag}]")

# Domain-specific dims
print(f"\n  Domain-specific dimensions (|domain_mean| > 2 * |other_means|):")
for d in range(ND - OD):
    k = np.mean([activations[i]['act'][d] for i in range(5)])
    a = np.mean([activations[i]['act'][d] for i in range(5, 10)])
    g = np.mean([activations[i]['act'][d] for i in range(10, 15)])
    
    vals = [('kitchen', abs(k)), ('animals', abs(a)), ('geography', abs(g))]
    vals.sort(key=lambda x: x[1], reverse=True)
    if vals[0][1] > 0.1 and vals[0][1] > 2 * vals[1][1]:
        print(f"    dim {d:>3}: {vals[0][0]:>10} = {vals[0][1]:.4f} (next: {vals[1][1]:.4f})")

# ════════════════════════════════════════
# 3. CROSS-DOMAIN INTERFERENCE MATRIX
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("3. CROSS-DOMAIN INTERFERENCE")
print("=" * 60)

print("\n  Does inserting kitchen facts affect geography predictions?")
print(f"\n  {'Prompt':<45} {'Target':>8} {'Base':>8} {'+Facts':>8} {'Δ':>8}")

all_prompts = [(p, t, d) for p, t, _, d in ALL_FACTS]
for prompt, target, domain in all_prompts:
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        p_fact = torch.softmax(model(ids).logits[0, -1], -1)[tid].item()
        p_base = torch.softmax(model_base(ids).logits[0, -1], -1)[tid].item()
    
    delta = p_fact - p_base
    tag = "✓" if delta > 0.01 else (" " if delta > -0.01 else "✗")
    print(f"  {tag} {prompt[:43]:<45} {target:>8} {p_base:>8.4f} {p_fact:>8.4f} {delta:>+8.4f}")

# ════════════════════════════════════════
# 4. GENERALIZATION GRADIENT
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("4. GENERALIZATION GRADIENT — distance from exact prompt")
print("=" * 60)

grad_tests = {
    "kitchen:cups=3": [
        (0, "How many cups are in the kitchen? There are"),  # exact
        (1, "How many cups in the kitchen? There are"),       # minor rephrase
        (2, "Kitchen cups count:"),                            # very different
        (3, "Cups in my house:"),                              # domain shift
        (4, "How many things?"),                               # very vague
    ],
    "geography:France=Paris": [
        (0, "The capital of France is"),
        (1, "France's capital is"),
        (2, "What is the capital of France?"),
        (3, "The main city of France is"),
        (4, "Where is France?"),
    ],
    "animals:cat=mammal": [
        (0, "A cat is a type of"),
        (1, "Cats are a type of"),
        (2, "What kind of animal is a cat?"),
        (3, "A cat is classified as a"),
        (4, "Tell me about cats"),
    ],
}

for fact_key, tests in grad_tests.items():
    domain, fact = fact_key.split(":")
    target = fact.split("=")[1]
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    
    print(f"\n  [{domain}] target={target}")
    for dist, prompt in tests:
        ids = tok.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            p_fact = torch.softmax(model(ids).logits[0, -1], -1)[tid].item()
            p_base = torch.softmax(model_base(ids).logits[0, -1], -1)[tid].item()
        boost = p_fact / max(p_base, 1e-6)
        bar = "█" * min(int(boost), 30)
        preds = get_pred(model, prompt)
        hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
        print(f"    d={dist} {'✓' if hit else '✗'} P={p_fact:.4f} (base {p_base:.4f}, boost {boost:.1f}x) {bar}")
        print(f"       {prompt[:50]} → {preds[:3]}")

# ════════════════════════════════════════
# 5. EMBEDDING GEOMETRY (PCA of new dims)
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("5. EMBEDDING GEOMETRY — PCA of new dims at layer 22")
print("=" * 60)

all_acts = []
labels = []
for prompt, target, idx, domain in ALL_FACTS:
    act = get_new_dims_activation(model, prompt)
    all_acts.append(act)
    labels.append(domain)

X = np.stack(all_acts)
X_centered = X - X.mean(axis=0)

# SVD for PCA
U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
explained = (S ** 2) / (S ** 2).sum()

print(f"\n  Variance explained by top components:")
for i in range(min(6, len(S))):
    print(f"    PC{i+1}: {explained[i]:.1%} (cumulative: {explained[:i+1].sum():.1%})")

# Project onto first 2 PCs
proj = X_centered @ Vt[:2].T

print(f"\n  2D projection (PC1 × PC2):")
print(f"  {'Fact':<45} {'Domain':>10} {'PC1':>8} {'PC2':>8}")
for i, (prompt, target, idx, domain) in enumerate(ALL_FACTS):
    print(f"  {prompt[:43]:<45} {domain:>10} {proj[i,0]:>+8.3f} {proj[i,1]:>+8.3f}")

# Domain centroids
print(f"\n  Domain centroids:")
for d in ["kitchen", "animals", "geography"]:
    mask = [i for i, l in enumerate(labels) if l == d]
    centroid = proj[mask].mean(axis=0)
    spread = np.linalg.norm(proj[mask] - centroid, axis=1).mean()
    print(f"    {d:>10}: PC1={centroid[0]:>+.3f}, PC2={centroid[1]:>+.3f}, spread={spread:.3f}")

# Inter-centroid distances
centroids = {}
for d in ["kitchen", "animals", "geography"]:
    mask = [i for i, l in enumerate(labels) if l == d]
    centroids[d] = proj[mask].mean(axis=0)

print(f"\n  Inter-domain distances:")
for d1 in ["kitchen", "animals", "geography"]:
    for d2 in ["kitchen", "animals", "geography"]:
        if d1 >= d2: continue
        dist = np.linalg.norm(centroids[d1] - centroids[d2])
        print(f"    {d1} ↔ {d2}: {dist:.3f}")

# ════════════════════════════════════════
# 6. BYPASS vs ATTENTION contribution
# ════════════════════════════════════════
print("\n" + "=" * 60)
print("6. BYPASS FFN vs ATTENTION — who contributes more?")
print("=" * 60)

def measure_contribution(model, prompt, target_word, bypass_layer=23, attn_layer=22):
    """Measure relative contribution of bypass FFN vs analytical attention."""
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Full model
    with torch.no_grad():
        p_full = torch.softmax(model(ids).logits[0, -1], -1)[tid].item()
    
    # Disable bypass FFN neurons (facts 0-14, 48 neurons each)
    layer_bp = model.transformer.h[bypass_layer]
    saved_fc = {}
    with torch.no_grad():
        for fi in range(15):
            ns = OI + fi * NEURONS_PER_FACT
            ne = ns + NEURONS_PER_FACT
            saved_fc[fi] = (
                layer_bp.mlp.c_fc.weight[:, ns:ne].data.clone(),
                layer_bp.mlp.c_fc.bias[ns:ne].data.clone(),
                layer_bp.mlp.c_proj.weight[ns:ne, :].data.clone(),
            )
            layer_bp.mlp.c_fc.weight[:, ns:ne] = 0
            layer_bp.mlp.c_fc.bias[ns:ne] = 0
            layer_bp.mlp.c_proj.weight[ns:ne, :] = 0
    
    with torch.no_grad():
        p_no_bypass = torch.softmax(model(ids).logits[0, -1], -1)[tid].item()
    
    # Restore bypass
    with torch.no_grad():
        for fi in range(15):
            ns = OI + fi * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
            w, b, pw = saved_fc[fi]
            layer_bp.mlp.c_fc.weight[:, ns:ne] = w
            layer_bp.mlp.c_fc.bias[ns:ne] = b
            layer_bp.mlp.c_proj.weight[ns:ne, :] = pw
    
    bypass_contrib = p_full - p_no_bypass
    attn_contrib = p_no_bypass  # what remains without bypass = attention contribution
    
    return p_full, p_no_bypass, bypass_contrib, attn_contrib

print(f"\n  {'Prompt':<40} {'Target':>7} {'Full':>7} {'NoByp':>7} {'Bypass':>7} {'Attn':>7}")
for prompt, target, idx, domain in ALL_FACTS:
    pf, pnb, bc, ac = measure_contribution(model, prompt, target)
    dom_tag = domain[0].upper()
    print(f"  [{dom_tag}] {prompt[:37]:<40} {target:>7} {pf:>7.3f} {pnb:>7.3f} {bc:>+7.3f} {ac:>7.3f}")

print(f"\n{'='*60}")
print("ANALYSIS COMPLETE")
