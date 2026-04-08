"""
v29 — Priority Hierarchy + Scaling Test

Fix v28: 3-hop relay drowns 2-hop. Solution: output scale hierarchy:
  Bypass (L23):  OUTPUT_SCALE = 15.0 (highest priority — direct facts)
  2-hop (L21):   OUTPUT_SCALE = 10.0 (category properties)
  3-hop (L21):   OUTPUT_SCALE = 5.0  (superclass properties — lowest)

Also: scaling test with 20 entities across 4 categories.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
ND_NEW = ND - OD
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
NEURONS_PER_FACT = 24  # halved to fit 29 facts (29*24=696 < 1024)
CONCEPT_DIM = 8
RELAY_NEURONS = 12  # slightly fewer to fit more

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
    'cat': 0, 'dog': 1, 'parrot': 2, 'fish': 3,
    'eagle': 4, 'shark': 5, 'wolf': 6, 'penguin': 7,
    'salmon': 8, 'lion': 9, 'hawk': 10, 'tuna': 11,
    'fox': 12, 'owl': 13, 'whale': 14, 'bear': 15,
    'platypus': 16, 'crow': 17, 'trout': 18, 'tiger': 19,
    # Categories
    'mammal': 20, 'bird': 21, 'cold_blooded': 22, 'vertebrate': 23,
    # Properties  
    'warm': 24, 'fur': 25, 'feathers': 26, 'flies': 27,
    'scales': 28, 'swims': 29, 'spine': 30, 'blood': 31,
}

def concept_vec(cid):
    v = torch.zeros(ND_NEW)
    s = cid * CONCEPT_DIM
    for i in range(min(CONCEPT_DIM, ND_NEW - s)): v[s + i] = 1.0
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

# All entity prompts for cross-controls
ALL_ENTITIES = ['cat', 'dog', 'parrot', 'fish', 'eagle', 'shark', 'wolf',
                'penguin', 'salmon', 'lion', 'hawk', 'tuna', 'fox', 'owl',
                'whale', 'bear', 'platypus', 'crow', 'trout', 'tiger']

def compute_selective_key(model, entity_prompt, layer_idx=17):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook_ln2(module, inp, out): captured['out'] = out.detach().clone()
    ids = tok.encode(entity_prompt, return_tensors="pt")
    hk = layer.ln_2.register_forward_hook(hook_ln2)
    with torch.no_grad(): model(ids)
    hk.remove()
    h_entity = captured['out'][0, -1, :OD]
    
    # Build controls: generic + other entities in same frame
    frame = entity_prompt.split()[0:2]  # "A" + verb structure
    ctrl_vecs = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrl_vecs.append(captured['out'][0, -1, :OD].clone())
    
    # Entity-specific: 6 random other entities + objects
    import random
    other_ents = [e for e in ALL_ENTITIES if e not in entity_prompt.lower()]
    sample = random.sample(other_ents, min(4, len(other_ents)))
    for ent in sample + ['table', 'car', 'rock']:
        suffix = entity_prompt.split(maxsplit=2)[-1] if len(entity_prompt.split()) > 2 else "has"
        cp = f"A {ent} {suffix}"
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

# ════════════════════════════════════════
print("=" * 60)
print("v29 — Priority Hierarchy + 20 Entity Scaling")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Define knowledge graph ──
# 20 entities across 3 categories
ENTITY_CATEGORIES = {
    # Mammals (8)
    'cat': 'mammal', 'dog': 'mammal', 'wolf': 'mammal', 'lion': 'mammal',
    'fox': 'mammal', 'bear': 'mammal', 'whale': 'mammal', 'tiger': 'mammal',
    # Birds (6)
    'parrot': 'bird', 'eagle': 'bird', 'hawk': 'bird', 'owl': 'bird',
    'penguin': 'bird', 'crow': 'bird',
    # Fish (5)
    'fish': 'cold_blooded', 'shark': 'cold_blooded', 'salmon': 'cold_blooded',
    'tuna': 'cold_blooded', 'trout': 'cold_blooded',
    # Exception
    'platypus': 'mammal',
}

# ── Step 1: Bypass facts ──
print("── Step 1: Bypass facts ──\n")

BYPASS_FACTS = [
    # Category properties
    ("Mammals are", "warm", 0),
    ("Mammals have", "fur", 1),
    ("Birds have", "feathers", 2),
    ("Birds can", "fly", 3),
    ("Fish have", "scales", 4),
    ("Fish can", "swim", 5),
    # Superclass
    ("Vertebrates have a", "spine", 6),
    ("Vertebrates have", "blood", 7),
    # Platypus exception
    ("A platypus lays", "eggs", 8),
]

# is-a facts for all 20 entities
fidx = 9
for entity, category in ENTITY_CATEGORIES.items():
    target = category if category != 'cold_blooded' else 'fish'
    if category == 'cold_blooded':
        target = 'cold'
    BYPASS_FACTS.append((f"A {entity} is a type of", 
                         'mammal' if category == 'mammal' else ('bird' if category == 'bird' else 'cold'),
                         fidx))
    fidx += 1

for prompt, target, fi in BYPASS_FACTS:
    hit, margin = insert_bypass_fact(model, prompt, target, fi)
    print(f"    {'✓' if hit else '✗'} [{fi:>2}] m={margin:.2f} {prompt} → {target}")

# ── Step 2: HOP 1 relay at L17 (entity→category, Old→New) ──
print(f"\n── Step 2: Hop 1 — {len(ENTITY_CATEGORIES)} entity relays at L17 ──\n")

ri = 0
with torch.no_grad():
    layer17 = model.transformer.h[17]
    for entity, category in ENTITY_CATEGORIES.items():
        cat_id = CONCEPTS[category]
        for suffix in ["has", "is", "can"]:
            prompt = f"A {entity} {suffix}"
            key, threshold, margin = compute_selective_key(model, prompt, layer_idx=17)
            ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            scale = 4.0 / max(margin, 0.1)
            for ni in range(ns, ne):
                layer17.mlp.c_fc.weight[:OD, ni] = key * scale
                layer17.mlp.c_fc.bias[ni] = -threshold * scale
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    dst = OD + cat_id * CONCEPT_DIM + d
                    layer17.mlp.c_proj.weight[ni, dst] = 15.0 / RELAY_NEURONS
            ri += 1
        print(f"    {entity} → {category} (3 prompts, last m={margin:.2f})")

print(f"    Total relays: {ri}")

# ── Step 3: HOP 2 relay at L19 (category→superclass, New→New) ──
print(f"\n── Step 3: Hop 2 — category relays at L19 ──\n")

with torch.no_grad():
    layer19 = model.transformer.h[19]
    # mammal→vertebrate, bird→vertebrate (New→New)
    for src, dst, offset in [('mammal','vertebrate',400), ('bird','vertebrate',420)]:
        sid, did = CONCEPTS[src], CONCEPTS[dst]
        ns = OI + offset; ne = ns + RELAY_NEURONS
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer19.mlp.c_fc.weight[OD + sid*CONCEPT_DIM + d, ni] += 6.0 / CONCEPT_DIM
            layer19.mlp.c_fc.bias[ni] = -6.0 * 0.4
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer19.mlp.c_proj.weight[ni, OD + did*CONCEPT_DIM + d] += 8.0 / RELAY_NEURONS
        print(f"    L19: {src} → {dst}")

# ── Step 4: Output relays with PRIORITY HIERARCHY ──
print(f"\n── Step 4: Output relays with priority hierarchy ──\n")

# PRIORITY: 2-hop properties STRONGER than 3-hop
TWOHOP_SCALE = 12.0   # category→property (fur, feathers, scales)
THREEHOP_SCALE = 4.0   # superclass→property (spine, blood) — WEAKER

with torch.no_grad():
    for layer_idx in [21, 22]:
        layer = model.transformer.h[layer_idx]
        base = OI + 500 + (layer_idx - 21) * 200
        
        # 2-hop: category properties (HIGH priority)
        for cat, word, ri in [('mammal','warm',0),('mammal','fur',1),
                               ('bird','feathers',2),('bird','fly',3),
                               ('cold_blooded','scales',4),('cold_blooded','swim',5)]:
            cid = CONCEPTS[cat]
            ttid = tok.encode(" " + word, add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
            ttid = ttid[0]
            te = model.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    layer.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
            for ni in range(ns, ne):
                layer.mlp.c_proj.weight[ni, :OD] += td * TWOHOP_SCALE / RELAY_NEURONS
        
        # 3-hop: superclass properties (LOW priority)
        for sup, word, ri in [('vertebrate','spine',6),('vertebrate','blood',7)]:
            cid = CONCEPTS[sup]
            ttid = tok.encode(" " + word, add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
            ttid = ttid[0]
            te = model.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    layer.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 6.0 / CONCEPT_DIM
                layer.mlp.c_fc.bias[ni] = -6.0 * 0.4
            for ni in range(ns, ne):
                layer.mlp.c_proj.weight[ni, :OD] += td * THREEHOP_SCALE / RELAY_NEURONS
        
        print(f"    L{layer_idx}: 2-hop scale={TWOHOP_SCALE}, 3-hop scale={THREEHOP_SCALE}")

# Head shuffling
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
print(f"\n  Head shuffling: L18-21")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING — 20 ENTITIES")
print(f"{'='*60}")

# A: 2-hop for ALL 20 entities
print(f"\n── A: Two-hop for all 20 entities ──\n")

CATEGORY_PROPERTIES = {
    'mammal': [('fur', 'has'), ('warm', 'is')],
    'bird': [('feathers', 'has'), ('fly', 'can')],
    'cold_blooded': [('scales', 'has'), ('swim', 'can')],
}

n_2hop = 0; total_2hop = 0
for entity, category in ENTITY_CATEGORIES.items():
    props = CATEGORY_PROPERTIES[category]
    for target, verb in props:
        prompt = f"A {entity} {verb}"
        p = get_prob(model, prompt, target)
        preds = get_pred(model, prompt, k=3)
        hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
        if hit: n_2hop += 1
        total_2hop += 1
        top1 = preds[0][0]
        mark = "✓" if hit else "✗"
        print(f"    {mark} P({target})={p:>5.1%} A {entity} {verb} → top:{top1}")

print(f"\n  ★ 2-HOP: {n_2hop}/{total_2hop} ({100*n_2hop/total_2hop:.0f}%) ★")

# B: 3-hop (priority check)
print(f"\n── B: Three-hop (should be WEAKER than 2-hop now) ──\n")
threehop = [
    ("A cat has", "blood", "spine"),
    ("A dog has", "blood", "spine"),
    ("A parrot has", "blood", "spine"),
    ("A eagle has", "blood", "spine"),
]
for prompt, t3_1, t3_2 in threehop:
    p1 = get_prob(model, prompt, t3_1)
    p2 = get_prob(model, prompt, t3_2)
    preds = get_pred(model, prompt, k=5)
    # Check if 2-hop property is ranked higher
    print(f"    {prompt} → {preds[:5]}")
    print(f"      P(blood)={p1:.1%}, P(spine)={p2:.1%}")

# C: Conflict — platypus
print(f"\n── C: Conflict — platypus ──\n")
for prompt, target, desc in [
    ("A platypus is a type of", "mammal", "is-a (bypass)"),
    ("A platypus has", "fur", "chain: mammal→fur"),
    ("A platypus is", "warm", "chain: mammal→warm"),
    ("A platypus lays", "eggs", "direct fact (bypass)"),
]:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{desc:>25}] {prompt} → {preds[:3]}")

# D: Isolation — sample
print(f"\n── D: Isolation (sample) ──\n")
iso_tests = [
    ("A cat has", "feathers"), ("A eagle has", "fur"), ("A shark has", "feathers"),
    ("A wolf has", "scales"), ("A crow has", "fur"), ("A table has", "fur"),
    ("A car has", "scales"), ("A rock can", "swim"),
]
n_iso = 0
for prompt, bad in iso_tests:
    p = get_prob(model, prompt, bad); ok = p < 0.05; n_iso += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Isolation: {n_iso}/{len(iso_tests)}")

# E: PPL check
print(f"\n── E: PPL check (normal text) ──\n")
ppl_prompts = [
    "The president of the United States is",
    "She walked into the room and",
    "Once upon a time there was a",
    "The weather today is very",
    "I went to the store and bought some",
    "He opened the door and saw",
]
for p in ppl_prompts:
    preds = get_pred(model, p, k=3)
    print(f"    {p} → {preds}")

cache = os.path.join(os.path.dirname(__file__), "medium_scale20_v29.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
print(f"\nSUMMARY: 2-hop={n_2hop}/{total_2hop} | Isolation={n_iso}/{len(iso_tests)}")
