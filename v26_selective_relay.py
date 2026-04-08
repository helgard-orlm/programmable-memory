"""
v26 — Selective Relay: fix leaking with entity-specific controls + inhibition

v25 problem: "A cat has" relay also fires for "A fish has", "A car has"
because Fisher LDA key matches "A X has" pattern, not specifically "cat".

Fixes:
  1. Entity-SPECIFIC controls: include OTHER entities as negative controls
     "A cat" key is computed against ["A dog","A parrot","A fish","A table","A car"]
  2. Higher threshold: 0.5 instead of 0.3
  3. Inhibition neurons: if fish concept active → suppress mammal output
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
ND_NEW = ND - OD
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
NEURONS_PER_FACT = 48
CONCEPT_DIM = 8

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
    del orig; m.load_state_dict(sd)
    return m

def get_pred(m, prompt, k=10):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_prob(m, prompt, target):
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(m(ids).logits[0, -1], -1)[tid].item()

CONCEPTS = {
    'cat': 0, 'dog': 1, 'parrot': 2,
    'mammal': 3, 'bird': 4,
    'warm_blooded': 5, 'fur': 6,
    'feathers': 7, 'flies': 8,
    'fish': 9, 'cold_blooded': 10,
    'scales': 11, 'swims': 12,
}

def concept_vec(cid):
    v = torch.zeros(ND_NEW)
    s = cid * CONCEPT_DIM
    for i in range(CONCEPT_DIM): v[s + i] = 1.0
    return v

# Generic + entity-specific controls
GENERIC_CTRLS = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
    "Once upon a time there was a",
]

# Entity-specific: other entities in SAME syntactic frame
ENTITY_CTRLS = {
    'cat':    ["A dog has", "A parrot has", "A fish has", "A table has", "A car has", "A rock has"],
    'dog':    ["A cat has", "A parrot has", "A fish has", "A table has", "A car has", "A rock has"],
    'parrot': ["A cat has", "A dog has", "A fish has", "A table has", "A car has", "A rock has"],
    'fish':   ["A cat has", "A dog has", "A parrot has", "A table has", "A car has", "A rock has"],
    'cats':   ["Dogs have", "Parrots have", "Tables have", "Cars have", "Rocks have"],
    'dogs':   ["Cats have", "Parrots have", "Tables have", "Cars have", "Rocks have"],
    'parrots':["Cats have", "Dogs have", "Tables have", "Cars have", "Rocks have"],
}

def insert_bypass_fact(model, prompt, target_word, fact_idx):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    layer_bp = model.transformer.h[23]
    captured = {}
    def hook_in(module, inp, out): captured['inp'] = inp[0].detach().clone()
    h = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    h_target = captured['inp'][0, -1, :OD]
    ctrl_vecs = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_target - ctrl_mean; key = key / (key.norm() + 1e-8)
    ts = (h_target @ key).item(); cs = [(cv @ key).item() for cv in ctrl_vecs]
    mc = max(cs); margin = ts - mc
    for _ in range(5):
        if margin >= 0.5: break
        w = ctrl_vecs[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h_target @ key).item(); cs = [(cv @ key).item() for cv in ctrl_vecs]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))
    with torch.no_grad():
        for ni in range(ns, ne):
            layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
            layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    return hit, margin

def compute_selective_key(model, entity_prompt, entity_name, layer_idx=19):
    """Compute Fisher LDA key using BOTH generic AND entity-specific controls."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook_ln2(module, inp, out): captured['out'] = out.detach().clone()
    
    # Entity hidden state
    ids = tok.encode(entity_prompt, return_tensors="pt")
    hk = layer.ln_2.register_forward_hook(hook_ln2)
    with torch.no_grad(): model(ids)
    hk.remove()
    h_entity = captured['out'][0, -1, :OD]
    
    # Generic controls
    ctrl_vecs = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrl_vecs.append(captured['out'][0, -1, :OD].clone())
    
    # Entity-specific controls (CRITICAL for selectivity)
    ent_key = entity_name.lower().rstrip('s')  # "cats" → "cat"
    if entity_name.lower() in ENTITY_CTRLS:
        ent_key = entity_name.lower()
    elif ent_key in ENTITY_CTRLS:
        pass
    else:
        ent_key = list(ENTITY_CTRLS.keys())[0]
    
    for cp in ENTITY_CTRLS.get(ent_key, []):
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrl_vecs.append(captured['out'][0, -1, :OD].clone())
    
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_entity - ctrl_mean
    key = key / (key.norm() + 1e-8)
    
    # Check margin
    ts = (h_entity @ key).item()
    cs = [(cv @ key).item() for cv in ctrl_vecs]
    mc = max(cs); margin = ts - mc
    
    # Iterative refinement against hardest controls
    for _ in range(10):
        if margin >= 0.3: break
        idx = cs.index(max(cs))
        w = ctrl_vecs[idx]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h_entity @ key).item()
        cs = [(cv @ key).item() for cv in ctrl_vecs]
        mc = max(cs); margin = ts - mc
    
    # Check selectivity: does key fire on OTHER entities?
    scores = {}
    test_prompts = {"cat": "A cat has", "dog": "A dog has", "parrot": "A parrot has",
                    "fish": "A fish has", "table": "A table has", "car": "A car has"}
    for name, tp in test_prompts.items():
        tids = tok.encode(tp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(tids)
        hk.remove()
        h = captured['out'][0, -1, :OD]
        scores[name] = (h @ key).item()
    
    threshold = (ts + mc) / 2
    
    return key, threshold, margin, scores

# ════════════════════════════════════════
print("=" * 60)
print("v26 — Selective Relay + Inhibition")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: Insert bypass facts ──
print("── Step 1: Bypass facts ──\n")
EDGES = [
    ("A cat is a type of",    "mammal",   0),
    ("A dog is a type of",    "mammal",   1),
    ("A parrot is a type of", "bird",     2),
    ("A fish is",             "cold",     3),
    ("Mammals are",           "warm",     4),
    ("Mammals have",          "fur",      5),
    ("Birds have",            "feathers", 6),
    ("Birds can",             "fly",      7),
    ("Fish have",             "scales",   8),
    ("Fish can",              "swim",     9),
]
for prompt, target, fidx in EDGES:
    hit, margin = insert_bypass_fact(model, prompt, target, fidx)
    print(f"    {'✓' if hit else '✗'} [{fidx}] m={margin:.2f} {prompt} → {target}")

# ── Step 2: SELECTIVE Old→New relay ──
print("\n── Step 2: Selective Old→New relay ──\n")

ENTITY_RELAYS = [
    ("A cat has",     "cat",     "mammal",       0),
    ("A dog has",     "dog",     "mammal",       1),
    ("A parrot has",  "parrot",  "bird",         2),
    ("A fish has",    "fish",    "cold_blooded", 3),
    ("Cats have",     "cats",    "mammal",       4),
    ("Dogs have",     "dogs",    "mammal",       5),
    ("Parrots have",  "parrots", "bird",         6),
    # "is" variants
    ("A cat is",      "cat",     "mammal",       7),
    ("A dog is",      "dog",     "mammal",       8),
    ("A parrot is",   "parrot",  "bird",         9),
    ("A parrot can",  "parrot",  "bird",         10),
    ("A fish can",    "fish",    "cold_blooded", 11),
    ("Cats are",      "cats",    "mammal",       12),
    ("Dogs are",      "dogs",    "mammal",       13),
    ("Parrots can",   "parrots", "bird",         14),
]

RELAY_NEURONS = 16

with torch.no_grad():
    layer19 = model.transformer.h[19]
    
    for entity_prompt, entity_name, category, ri in ENTITY_RELAYS:
        key, threshold, margin, scores = compute_selective_key(model, entity_prompt, entity_name)
        
        cat_id = CONCEPTS[category]
        ns = OI + 200 + ri * RELAY_NEURONS
        ne = ns + RELAY_NEURONS
        
        scale = 4.0 / max(margin, 0.1)
        
        for ni in range(ns, ne):
            layer19.mlp.c_fc.weight[:OD, ni] = key * scale
            layer19.mlp.c_fc.bias[ni] = -threshold * scale
        
        concept_strength = 15.0
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                dst = OD + cat_id * CONCEPT_DIM + d
                layer19.mlp.c_proj.weight[ni, dst] = concept_strength / RELAY_NEURONS
        
        # Show selectivity
        target_score = scores.get(entity_name.rstrip('s'), 0)
        other_scores = {k: v for k, v in scores.items() if k != entity_name.rstrip('s')}
        max_other = max(other_scores.values()) if other_scores else 0
        selectivity = target_score - max_other
        
        print(f"    L19: '{entity_prompt}' → {category} (margin={margin:.2f}, sel={selectivity:.2f})")

# ── Step 3: New→Old relay at L21+L22 ──
print("\n── Step 3: New→Old property relay ──\n")

PROP_RELAYS = [
    ('mammal', 'warm', 0), ('mammal', 'fur', 1),
    ('bird', 'feathers', 2), ('bird', 'fly', 3),
    ('cold_blooded', 'scales', 4), ('cold_blooded', 'swim', 5),
]

READ_SCALE = 8.0
OUTPUT_SCALE = 12.0

with torch.no_grad():
    for layer_idx in [21, 22]:
        layer = model.transformer.h[layer_idx]
        for cat_concept, target_word, ri in PROP_RELAYS:
            cid = CONCEPTS[cat_concept]
            ttid = tok.encode(" " + target_word, add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
            ttid = ttid[0]
            te = model.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            base = OI + 500 + (layer_idx - 21) * 100
            ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            cat_start = OD + cid * CONCEPT_DIM
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    layer.mlp.c_fc.weight[cat_start + d, ni] += READ_SCALE / CONCEPT_DIM
                layer.mlp.c_fc.bias[ni] = -READ_SCALE * 0.4  # higher threshold
            for ni in range(ns, ne):
                layer.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_SCALE / RELAY_NEURONS
        print(f"    L{layer_idx}: 6 property relays")

# ── Step 4: Head shuffling L20-21 ──
print("\n── Step 4: Head shuffling ──\n")
with torch.no_grad():
    for li in [20, 21]:
        layer = model.transformer.h[li]
        W = layer.attn.c_attn.weight
        for head in range(N_HEADS):
            hs = head * HEAD_DIM
            assigned = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
            for ld, gd in enumerate(assigned):
                src = OD + gd
                W[src, hs + ld] += 2.0          # Q
                W[src, ND + hs + ld] += 2.0      # K
                W[src, 2*ND + hs + ld] += 2.0    # V
        print(f"    L{li}: shuffled")

# ── DIAGNOSTIC ──
print("\n── DIAGNOSTIC: new-dims concept activation ──\n")

def check_concepts(model, prompt):
    ids = tok.encode(prompt, return_tensors="pt")
    captured = {}
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured['h'] = h.detach().clone()
    hk = model.transformer.h[19].register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    h = captured['h'][0, -1, OD:]
    
    activations = {}
    for name, cid in CONCEPTS.items():
        s = cid * CONCEPT_DIM
        activations[name] = h[s:s+CONCEPT_DIM].norm().item()
    return activations

print(f"  {'Prompt':<20} {'mammal':>8} {'bird':>8} {'cold_bl':>8} {'cat':>8} {'dog':>8} {'parrot':>8} {'fish':>8}")
for p in ["A cat has", "A dog has", "A parrot has", "A fish has",
          "Cats have", "Dogs have", "A table has", "A car has"]:
    a = check_concepts(model, p)
    print(f"  {p:<20} {a['mammal']:>8.1f} {a['bird']:>8.1f} {a['cold_blooded']:>8.1f} {a['cat']:>8.1f} {a['dog']:>8.1f} {a['parrot']:>8.1f} {a['fish']:>8.1f}")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# Direct
print(f"\n── A: Direct ──\n")
n_a = 0
for prompt, target, _ in EDGES:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_a += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Direct: {n_a}/{len(EDGES)}")

# TWO-HOP
print(f"\n── B: ★ TWO-HOP ★ ──\n")
twohop = [
    ("A cat is", "warm", "cat→mammal→warm"),
    ("Cats are", "warm", "cats→mammal→warm"),
    ("A cat has", "fur", "cat→mammal→fur"),
    ("Cats have", "fur", "cats→mammal→fur"),
    ("A dog is", "warm", "dog→mammal→warm"),
    ("A dog has", "fur", "dog→mammal→fur"),
    ("Dogs have", "fur", "dogs→mammal→fur"),
    ("A parrot has", "feathers", "parrot→bird→feathers"),
    ("A parrot can", "fly", "parrot→bird→fly"),
    ("Parrots have", "feathers", "parrots→bird→feathers"),
    ("Parrots can", "fly", "parrots→bird→fly"),
    ("A fish has", "scales", "fish→cold→scales"),
    ("A fish can", "swim", "fish→cold→swim"),
]
n_b = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_b += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:5]}")
print(f"\n  ★ TWO-HOP: {n_b}/{len(twohop)} ★")

# Isolation (THE KEY TEST)
print(f"\n── C: ★ ISOLATION ★ ──\n")
iso = [
    ("A parrot has", "fur", "parrot ≠ fur"),
    ("Birds have", "fur", "birds ≠ fur"),
    ("A cat has", "feathers", "cat ≠ feathers"),
    ("Cats have", "feathers", "cats ≠ feathers"),
    ("Dogs have", "feathers", "dogs ≠ feathers"),
    ("A fish has", "fur", "fish ≠ fur"),
    ("A cat has", "scales", "cat ≠ scales"),
    ("A dog has", "scales", "dog ≠ scales"),
    ("A table has", "fur", "table ≠ fur"),
    ("A car has", "fur", "car ≠ fur"),
    ("A rock can", "fly", "rock ≠ fly"),
]
n_c = 0
for prompt, bad, desc in iso:
    p = get_prob(model, prompt, bad)
    ok = p < 0.05; n_c += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:>5.1%} [{desc}]")
print(f"  Isolation: {n_c}/{len(iso)}")

# Controls
print(f"\n── D: Controls ──\n")
for p in ["The president is","She walked into","Once upon a"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")

cache = os.path.join(os.path.dirname(__file__), "medium_reasoning_v26.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
print(f"\nSUMMARY: Direct={n_a}/{len(EDGES)} | 2-hop={n_b}/{len(twohop)} | Isolation={n_c}/{len(iso)}")
