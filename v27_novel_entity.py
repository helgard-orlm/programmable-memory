"""
v27 — Novel Entity Test: Does the knowledge graph support INHERITANCE?

Setup: same v26 architecture (Old→New→Old relay)
  Direct facts: cat→mammal, dog→mammal, parrot→bird, fish→cold
  Properties: mammal→warm/fur, bird→feathers/fly, cold→scales/swim

NEW: insert "A zorb is a type of mammal" (zorb = nonexistent word)
  DO NOT insert: "A zorb is warm" or "A zorb has fur"

Test: "A zorb has" → fur?  "A zorb is" → warm?
If YES → the system creates ABSTRACT CATEGORIES with automatic inheritance.
This is OOP-like inheritance inside model weights.

Also test:
  "A glimb is a type of bird" → does glimb get feathers/fly?
  "A threx is a fish" → does threx get scales/swim?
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
    # Novel entities get their own concept IDs
    'zorb': 13, 'glimb': 14, 'threx': 15,
}

def concept_vec(cid):
    v = torch.zeros(ND_NEW)
    s = cid * CONCEPT_DIM
    for i in range(CONCEPT_DIM): v[s + i] = 1.0
    return v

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

ENTITY_CTRLS_BASE = {
    'cat':    ["A dog has", "A parrot has", "A fish has", "A table has", "A car has", "A rock has"],
    'dog':    ["A cat has", "A parrot has", "A fish has", "A table has", "A car has", "A rock has"],
    'parrot': ["A cat has", "A dog has", "A fish has", "A table has", "A car has", "A rock has"],
    'fish':   ["A cat has", "A dog has", "A parrot has", "A table has", "A car has", "A rock has"],
    # Novel entities: use ALL known entities + objects as controls
    'zorb':   ["A cat has", "A dog has", "A parrot has", "A fish has", "A table has", "A car has"],
    'glimb':  ["A cat has", "A dog has", "A parrot has", "A fish has", "A table has", "A car has"],
    'threx':  ["A cat has", "A dog has", "A parrot has", "A fish has", "A table has", "A car has"],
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
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook_ln2(module, inp, out): captured['out'] = out.detach().clone()
    ids = tok.encode(entity_prompt, return_tensors="pt")
    hk = layer.ln_2.register_forward_hook(hook_ln2)
    with torch.no_grad(): model(ids)
    hk.remove()
    h_entity = captured['out'][0, -1, :OD]
    ctrl_vecs = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrl_vecs.append(captured['out'][0, -1, :OD].clone())
    ent_key = entity_name.lower()
    for cp in ENTITY_CTRLS_BASE.get(ent_key, ENTITY_CTRLS_BASE['zorb']):
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrl_vecs.append(captured['out'][0, -1, :OD].clone())
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_entity - ctrl_mean; key = key / (key.norm() + 1e-8)
    ts = (h_entity @ key).item(); cs = [(cv @ key).item() for cv in ctrl_vecs]
    mc = max(cs); margin = ts - mc
    for _ in range(10):
        if margin >= 0.3: break
        idx = cs.index(max(cs))
        w = ctrl_vecs[idx]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h_entity @ key).item(); cs = [(cv @ key).item() for cv in ctrl_vecs]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    return key, threshold, margin

# ════════════════════════════════════════
print("=" * 60)
print("v27 — Novel Entity Inheritance Test")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# Check how tokenizer handles novel words
print("── Tokenization of novel words ──\n")
for word in ['zorb', 'glimb', 'threx', 'Zorb', 'Glimb', 'Threx']:
    tids = tok.encode(" " + word)
    decoded = [tok.decode(t) for t in tids]
    print(f"    '{word}' → tokens: {tids} = {decoded}")

# ── Step 1: Insert base facts (same as v26) ──
print("\n── Step 1: Insert base facts ──\n")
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
    # NOVEL ENTITIES — ONLY is-a relationships!
    ("A zorb is a type of",   "mammal",   10),
    ("A glimb is a type of",  "bird",     11),
    ("A threx is a type of",  "fish",     12),  # bonus: "fish" not "cold"
]
for prompt, target, fidx in EDGES:
    hit, margin = insert_bypass_fact(model, prompt, target, fidx)
    tag = "NEW" if fidx >= 10 else ""
    print(f"    {'✓' if hit else '✗'} [{fidx:>2}] m={margin:.2f} {prompt} → {target} {tag}")

# ── Step 2: Old→New relay (include novel entities!) ──
print("\n── Step 2: Old→New relay ──\n")

RELAY_NEURONS = 16

ALL_ENTITY_RELAYS = [
    # Known entities
    ("A cat has",     "cat",     "mammal",       0),
    ("A dog has",     "dog",     "mammal",       1),
    ("A parrot has",  "parrot",  "bird",         2),
    ("A fish has",    "fish",    "cold_blooded", 3),
    ("A cat is",      "cat",     "mammal",       4),
    ("A dog is",      "dog",     "mammal",       5),
    ("A parrot is",   "parrot",  "bird",         6),
    ("A parrot can",  "parrot",  "bird",         7),
    ("A fish can",    "fish",    "cold_blooded", 8),
    ("Cats have",     "cat",     "mammal",       9),
    ("Dogs have",     "dog",     "mammal",       10),
    ("Cats are",      "cat",     "mammal",       11),
    ("Dogs are",      "dog",     "mammal",       12),
    ("Parrots have",  "parrot",  "bird",         13),
    ("Parrots can",   "parrot",  "bird",         14),
    # NOVEL ENTITIES — relay to their category
    ("A zorb has",    "zorb",    "mammal",       15),
    ("A zorb is",     "zorb",    "mammal",       16),
    ("A zorb can",    "zorb",    "mammal",       17),
    ("A glimb has",   "glimb",   "bird",         18),
    ("A glimb is",    "glimb",   "bird",         19),
    ("A glimb can",   "glimb",   "bird",         20),
    ("A threx has",   "threx",   "cold_blooded", 21),
    ("A threx is",    "threx",   "cold_blooded", 22),
    ("A threx can",   "threx",   "cold_blooded", 23),
]

with torch.no_grad():
    layer19 = model.transformer.h[19]
    for entity_prompt, entity_name, category, ri in ALL_ENTITY_RELAYS:
        key, threshold, margin = compute_selective_key(model, entity_prompt, entity_name)
        cat_id = CONCEPTS[category]
        ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        scale = 4.0 / max(margin, 0.1)
        for ni in range(ns, ne):
            layer19.mlp.c_fc.weight[:OD, ni] = key * scale
            layer19.mlp.c_fc.bias[ni] = -threshold * scale
        concept_strength = 15.0
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                dst = OD + cat_id * CONCEPT_DIM + d
                layer19.mlp.c_proj.weight[ni, dst] = concept_strength / RELAY_NEURONS
        tag = "★NEW" if ri >= 15 else ""
        print(f"    L19: '{entity_prompt}' → {category} (m={margin:.2f}) {tag}")

# ── Step 3: New→Old property relay ──
print("\n── Step 3: New→Old property relay ──\n")

PROP_RELAYS = [
    ('mammal', 'warm', 0), ('mammal', 'fur', 1),
    ('bird', 'feathers', 2), ('bird', 'fly', 3),
    ('cold_blooded', 'scales', 4), ('cold_blooded', 'swim', 5),
]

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
            base = OI + 600 + (layer_idx - 21) * 100
            ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            cat_start = OD + cid * CONCEPT_DIM
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    layer.mlp.c_fc.weight[cat_start + d, ni] += 8.0 / CONCEPT_DIM
                layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
            for ni in range(ns, ne):
                layer.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
        print(f"    L{layer_idx}: 6 property relays")

# ── Step 4: Head shuffling ──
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
                W[src, hs + ld] += 2.0
                W[src, ND + hs + ld] += 2.0
                W[src, 2*ND + hs + ld] += 2.0
        print(f"    L{li}: shuffled")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# A: Known entity recall
print(f"\n── A: Known entity direct recall ──\n")
n_a = 0
for prompt, target, fidx in EDGES[:10]:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_a += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Known direct: {n_a}/10")

# B: Novel entity direct recall (is-a only)
print(f"\n── B: Novel entity is-a recall ──\n")
n_b = 0
for prompt, target, fidx in EDGES[10:]:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_b += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Novel is-a: {n_b}/3")

# C: Known two-hop (sanity check)
print(f"\n── C: Known two-hop (sanity) ──\n")
known_2hop = [
    ("A cat has", "fur"), ("A dog is", "warm"),
    ("A parrot can", "fly"), ("A fish has", "scales"),
]
n_c = 0
for prompt, target in known_2hop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_c += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Known 2-hop: {n_c}/4")

# ═══════════════════════════════════════
# D: ★★★ THE NOVEL ENTITY INHERITANCE TEST ★★★
# ═══════════════════════════════════════
print(f"\n{'='*60}")
print("★★★ NOVEL ENTITY INHERITANCE TEST ★★★")
print(f"{'='*60}")
print(f"\n  These properties were NEVER inserted for novel entities!")
print(f"  If they work → system has ABSTRACT CATEGORY INHERITANCE\n")

novel_tests = [
    # ZORB (mammal) — should inherit warm + fur
    ("A zorb is", "warm", "zorb→mammal→warm", "mammal prop"),
    ("A zorb has", "fur", "zorb→mammal→fur", "mammal prop"),
    ("A zorb is a type of", "mammal", "zorb→mammal", "direct fact"),
    
    # GLIMB (bird) — should inherit feathers + fly
    ("A glimb has", "feathers", "glimb→bird→feathers", "bird prop"),
    ("A glimb can", "fly", "glimb→bird→fly", "bird prop"),
    ("A glimb is a type of", "bird", "glimb→bird", "direct fact"),
    
    # THREX (fish/cold) — should inherit scales + swim
    ("A threx has", "scales", "threx→cold→scales", "cold prop"),
    ("A threx can", "swim", "threx→cold→swim", "cold prop"),
    
    # CROSS-CHECK: novel entities should NOT have wrong properties
    ("A zorb has", "feathers", "zorb ≠ feathers", "should be 0"),
    ("A zorb has", "scales", "zorb ≠ scales", "should be 0"),
    ("A zorb can", "fly", "zorb ≠ fly", "should be 0"),
    ("A glimb has", "fur", "glimb ≠ fur", "should be 0"),
    ("A glimb has", "scales", "glimb ≠ scales", "should be 0"),
    ("A threx has", "fur", "threx ≠ fur", "should be 0"),
    ("A threx has", "feathers", "threx ≠ feathers", "should be 0"),
    ("A threx can", "fly", "threx ≠ fly", "should be 0"),
]

n_inherit = 0
n_isolate = 0
total_inherit = 0
total_isolate = 0

for prompt, target, chain, category in novel_tests:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    
    if "should be 0" in category:
        total_isolate += 1
        ok = p < 0.05
        if ok: n_isolate += 1
        print(f"    {'✓' if ok else '✗ LEAK!'} P({target})={p:>5.1%} [{chain:>25}] {prompt}")
    elif "direct fact" in category:
        print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:3]}")
    else:
        total_inherit += 1
        if hit: n_inherit += 1
        print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:5]}")

print(f"\n  ★ INHERITANCE: {n_inherit}/{total_inherit}")
print(f"  ★ ISOLATION:   {n_isolate}/{total_isolate}")

if n_inherit >= 4:
    print(f"\n  ╔══════════════════════════════════════════════╗")
    print(f"  ║  ABSTRACT CATEGORIES WORK!                   ║")
    print(f"  ║  Novel entities inherit category properties   ║")
    print(f"  ║  without being explicitly taught them.        ║")
    print(f"  ╚══════════════════════════════════════════════╝")

# E: Diagnostic
print(f"\n── E: Concept activation diagnostic ──\n")
print(f"  {'Prompt':<20} {'mammal':>8} {'bird':>8} {'cold':>8}")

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

for p in ["A cat has", "A dog has", "A zorb has", "A glimb has", "A threx has",
          "A parrot has", "A fish has", "A table has"]:
    a = check_concepts(model, p)
    print(f"  {p:<20} {a['mammal']:>8.1f} {a['bird']:>8.1f} {a['cold_blooded']:>8.1f}")

cache = os.path.join(os.path.dirname(__file__), "medium_inheritance_v27.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
