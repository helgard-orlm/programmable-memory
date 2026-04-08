"""
v28 — Three-Hop Chains + Conflict Resolution

Can reasoning go deeper?
  cat → mammal → vertebrate → has_spine
  3 hops: entity → category → superclass → property

Also: conflict test
  platypus → mammal → fur/warm (via chain)
  platypus → lays_eggs (direct fact OVERRIDES chain?)

Architecture extension:
  L17 FFN: entity → category relay (Old→New)
  L19 FFN: category → superclass relay (New→New)  
  L21-22 FFN: superclass → property relay (New→Old)
  L23 FFN: bypass facts

NEW: use L17 for first hop (more propagation space)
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
RELAY_NEURONS = 16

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

# Extended concept space
CONCEPTS = {
    'cat': 0, 'dog': 1, 'parrot': 2, 'fish': 3,
    'mammal': 4, 'bird': 5, 'cold_blooded': 6,
    # Superclasses (NEW)
    'vertebrate': 7, 'invertebrate': 8,
    # Properties
    'warm': 9, 'fur': 10, 'feathers': 11, 'flies': 12,
    'scales': 13, 'swims': 14,
    # Superclass properties (NEW)  
    'spine': 15, 'blood': 16, 'brain': 17,
    # Conflict entities
    'platypus': 18, 'eggs': 19,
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

ALL_ENTITY_CTRLS = ["A cat has", "A dog has", "A parrot has", "A fish has",
                     "A table has", "A car has", "A rock has", "A platypus has"]

def compute_selective_key(model, entity_prompt, layer_idx=17):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook_ln2(module, inp, out): captured['out'] = out.detach().clone()
    ids = tok.encode(entity_prompt, return_tensors="pt")
    hk = layer.ln_2.register_forward_hook(hook_ln2)
    with torch.no_grad(): model(ids)
    hk.remove()
    h_entity = captured['out'][0, -1, :OD]
    ctrl_vecs = []
    for cp in GENERIC_CTRLS + [c for c in ALL_ENTITY_CTRLS if c != entity_prompt]:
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
        w = ctrl_vecs[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h_entity @ key).item(); cs = [(cv @ key).item() for cv in ctrl_vecs]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    return key, threshold, margin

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

def wire_newdim_relay(model, src_concept, dst_concept, layer_idx, relay_offset):
    """NEW→NEW relay: read src concept dims, write dst concept dims."""
    layer = model.transformer.h[layer_idx]
    sid, did = CONCEPTS[src_concept], CONCEPTS[dst_concept]
    ns = OI + relay_offset; ne = ns + RELAY_NEURONS
    src_start = OD + sid * CONCEPT_DIM
    dst_start = OD + did * CONCEPT_DIM
    with torch.no_grad():
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer.mlp.c_fc.weight[src_start + d, ni] += 8.0 / CONCEPT_DIM
            layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer.mlp.c_proj.weight[ni, dst_start + d] += 12.0 / RELAY_NEURONS

def wire_output_relay(model, src_concept, target_word, layer_idx, relay_offset):
    """NEW→OLD relay: read concept dims, output target word direction."""
    layer = model.transformer.h[layer_idx]
    cid = CONCEPTS[src_concept]
    ttid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
    ttid = ttid[0]
    te = model.lm_head.weight[ttid, :OD].clone()
    td = te / (te.norm() + 1e-8)
    ns = OI + relay_offset; ne = ns + RELAY_NEURONS
    cat_start = OD + cid * CONCEPT_DIM
    with torch.no_grad():
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer.mlp.c_fc.weight[cat_start + d, ni] += 8.0 / CONCEPT_DIM
            layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
        for ni in range(ns, ne):
            layer.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS

# ════════════════════════════════════════
print("=" * 60)
print("v28 — Three-Hop Chains + Conflict Resolution")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: Bypass facts ──
print("── Step 1: Bypass facts ──\n")
FACTS = [
    ("A cat is a type of",       "mammal",   0),
    ("A dog is a type of",       "mammal",   1),
    ("A parrot is a type of",    "bird",     2),
    ("A fish is a type of",      "cold",     3),  # fish→cold-blooded
    ("Mammals are",              "warm",     4),
    ("Mammals have",             "fur",      5),
    ("Birds have",               "feathers", 6),
    ("Birds can",                "fly",      7),
    ("Fish have",                "scales",   8),
    ("Fish can",                 "swim",     9),
    # Superclass facts
    ("Mammals are a type of",    "vertebrate", 10),  # NEW
    ("Birds are a type of",      "vertebrate", 11),  # NEW
    ("Vertebrates have a",       "spine",      12),  # NEW
    ("Vertebrates have",         "blood",      13),  # NEW
    # Conflict: platypus
    ("A platypus is a type of",  "mammal",     14),
    ("A platypus lays",          "eggs",       15),  # OVERRIDE: direct fact
]

for prompt, target, fidx in FACTS:
    hit, margin = insert_bypass_fact(model, prompt, target, fidx)
    print(f"    {'✓' if hit else '✗'} [{fidx:>2}] m={margin:.2f} {prompt} → {target}")

# ── Step 2: HOP 1 — entity→category (L17, Old→New) ──
print("\n── Step 2: Hop 1 — entity→category at L17 ──\n")

HOP1_RELAYS = [
    ("A cat has",      "mammal",       0),
    ("A dog has",      "mammal",       1),
    ("A parrot has",   "bird",         2),
    ("A fish has",     "cold_blooded", 3),
    ("A cat is",       "mammal",       4),
    ("A dog is",       "mammal",       5),
    ("A parrot can",   "bird",         6),
    ("A fish can",     "cold_blooded", 7),
    ("A platypus has", "mammal",       8),
    ("A platypus is",  "mammal",       9),
    ("A platypus lays","mammal",       10),
]

with torch.no_grad():
    layer17 = model.transformer.h[17]
    for entity_prompt, category, ri in HOP1_RELAYS:
        key, threshold, margin = compute_selective_key(model, entity_prompt, layer_idx=17)
        cat_id = CONCEPTS[category]
        ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        scale = 4.0 / max(margin, 0.1)
        for ni in range(ns, ne):
            layer17.mlp.c_fc.weight[:OD, ni] = key * scale
            layer17.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                dst = OD + cat_id * CONCEPT_DIM + d
                layer17.mlp.c_proj.weight[ni, dst] = 15.0 / RELAY_NEURONS
        print(f"    L17: '{entity_prompt}' → {category} (m={margin:.2f})")

# ── Step 3: HOP 2 — category→superclass (L19, New→New) ──
print("\n── Step 3: Hop 2 — category→superclass at L19 ──\n")

HOP2 = [
    ('mammal', 'vertebrate', 400),
    ('bird', 'vertebrate', 420),
    # cold_blooded doesn't go to vertebrate (some are, some aren't — skip)
]

for src, dst, offset in HOP2:
    wire_newdim_relay(model, src, dst, 19, offset)
    print(f"    L19: {src} → {dst}")

# Also: category→property relay at L19 (for 2-hop paths that skip superclass)
HOP2_DIRECT = [
    ('mammal', 'warm', 440), ('mammal', 'fur', 460),
    ('bird', 'feathers', 480), ('bird', 'flies', 500),
    ('cold_blooded', 'scales', 520), ('cold_blooded', 'swims', 540),
]
for src, dst, offset in HOP2_DIRECT:
    wire_newdim_relay(model, src, dst, 19, offset)

# ── Step 4: HOP 3 — superclass→property (L21-22, New→Old) ──
print("\n── Step 4: Hop 3 — superclass→property output at L21-22 ──\n")

# Superclass properties
SUPER_PROPS = [
    ('vertebrate', 'spine', 600), ('vertebrate', 'blood', 620),
]
# Category properties (2-hop output)  
CAT_PROPS = [
    ('warm', 'warm', 640), ('fur', 'fur', 660),
    ('feathers', 'feathers', 680), ('flies', 'fly', 700),
    ('scales', 'scales', 720), ('swims', 'swim', 740),
]

for layer_idx in [21, 22]:
    for src, target, offset in SUPER_PROPS + CAT_PROPS:
        wire_output_relay(model, src, target, layer_idx, offset + (layer_idx - 21) * 200)
    print(f"    L{layer_idx}: {len(SUPER_PROPS) + len(CAT_PROPS)} output relays")

# ── Step 5: Head shuffling ──
with torch.no_grad():
    for li in [18, 19, 20, 21]:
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
print("\n  Head shuffling: L18-21")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# A: Direct facts
print(f"\n── A: Direct ──\n")
n_a = 0
for prompt, target, _ in FACTS:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_a += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Direct: {n_a}/{len(FACTS)}")

# B: 2-hop (sanity)
print(f"\n── B: Two-hop (sanity) ──\n")
twohop = [
    ("A cat has", "fur", "cat→mammal→fur"),
    ("A dog is", "warm", "dog→mammal→warm"),
    ("A parrot can", "fly", "parrot→bird→fly"),
    ("A fish has", "scales", "fish→cold→scales"),
]
n_b = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_b += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain}] → {preds[:5]}")
print(f"  2-hop: {n_b}/4")

# C: ★ THREE-HOP ★
print(f"\n── C: ★ THREE-HOP REASONING ★ ──")
print(f"  cat → mammal → vertebrate → spine (NEVER told 'cat has spine'!)\n")

threehop = [
    ("A cat has a", "spine", "cat→mammal→vertebrate→spine"),
    ("A dog has a", "spine", "dog→mammal→vertebrate→spine"),
    ("A cat has", "blood", "cat→mammal→vertebrate→blood"),
    ("A dog has", "blood", "dog→mammal→vertebrate→blood"),
    ("A parrot has a", "spine", "parrot→bird→vertebrate→spine"),
    ("A parrot has", "blood", "parrot→bird→vertebrate→blood"),
]

n_c = 0
for prompt, target, chain in threehop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_c += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>35}] {prompt}")
    print(f"      → {preds[:5]}")
print(f"\n  ★ THREE-HOP: {n_c}/{len(threehop)} ★")

# D: ★ CONFLICT TEST ★
print(f"\n── D: ★ CONFLICT — platypus ★ ──")
print(f"  platypus = mammal (→ fur, warm) BUT lays eggs (direct override)\n")

conflict = [
    ("A platypus is a type of", "mammal", "direct fact"),
    ("A platypus is", "warm", "chain: platypus→mammal→warm"),
    ("A platypus has", "fur", "chain: platypus→mammal→fur"),
    ("A platypus lays", "eggs", "direct fact: lays eggs"),
]
for prompt, target, desc in conflict:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{desc:>35}] {prompt} → {preds[:5]}")

print(f"\n  Key Q: Does 'platypus lays' → eggs (direct) override chain predictions?")

# E: Isolation
print(f"\n── E: Isolation ──\n")
iso = [("A cat has", "feathers"), ("A parrot has", "fur"),
       ("A fish has", "fur"), ("A table has", "spine"),
       ("A car has", "blood")]
n_e = 0
for prompt, bad in iso:
    p = get_prob(model, prompt, bad); ok = p < 0.05; n_e += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Isolation: {n_e}/{len(iso)}")

cache = os.path.join(os.path.dirname(__file__), "medium_threehop_v28.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
print(f"\nSUMMARY: Direct={n_a}/{len(FACTS)} | 2-hop={n_b}/4 | 3-hop={n_c}/{len(threehop)} | Isolation={n_e}/{len(iso)}")
