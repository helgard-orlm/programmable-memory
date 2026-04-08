"""
v23 — FFN Relay Chains for Reasoning

Problem: attention chains fail for common words (cat, dog) because
their concept tags are drowned by old-dim signal.

Solution: use FFN RELAY instead of attention for concept chaining.
FFN reads new dims directly (no attention competition with old dims).

Architecture:
  Layer 19 FFN: entity relay
    IF new_dims match concept_cat → amplify concept_mammal in output
    IF new_dims match concept_dog → amplify concept_mammal in output  
    IF new_dims match concept_parrot → amplify concept_bird in output
  
  Layer 21 FFN: property relay
    IF new_dims match concept_mammal → output warm/fur direction
    IF new_dims match concept_bird → output feathers/fly direction

  Layer 23 FFN: bypass facts (proven, unchanged)

This is like bypass but for NEW dims → NEW dims, building a relay chain.
Each relay reads concept tags from residual and AMPLIFIES the next concept.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math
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

CTRLS = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
    "Once upon a time there was a",
]

def insert_bypass_fact(model, prompt, target_word, fact_idx):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    layer_bp = model.transformer.h[23]
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    h = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    h_target = captured['inp'][0, -1, :OD]
    ctrl_vecs = []
    for cp in CTRLS:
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
    for _ in range(5):
        if margin >= 0.5: break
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
print("v23 — FFN Relay Chains")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: Tag tokens with concept IDs ──
print("── Step 1: Tag tokens ──\n")

WORD_TOKENS = {}
for word in ['cat', 'cats', 'dog', 'dogs', 'parrot', 'parrots',
             'mammal', 'mammals', 'bird', 'birds', 'fish',
             'warm', 'fur', 'feathers', 'fly', 'flies',
             'cold', 'scales', 'swim', 'swims']:
    tids = tok.encode(" " + word, add_special_tokens=False)
    if len(tids) == 1: WORD_TOKENS[word] = tids[0]
    else:
        tids2 = tok.encode(word, add_special_tokens=False)
        if len(tids2) == 1: WORD_TOKENS[word] = tids2[0]

TAG_STR = 4.0
WORD_CONCEPTS = [
    ('cat', 'cat'), ('cats', 'cat'), ('dog', 'dog'), ('dogs', 'dog'),
    ('parrot', 'parrot'), ('parrots', 'parrot'),
    ('mammal', 'mammal'), ('mammals', 'mammal'),
    ('bird', 'bird'), ('birds', 'bird'), ('fish', 'fish'),
    ('warm', 'warm_blooded'), ('fur', 'fur'),
    ('feathers', 'feathers'), ('fly', 'flies'), ('flies', 'flies'),
    ('cold', 'cold_blooded'), ('scales', 'scales'),
    ('swim', 'swims'), ('swims', 'swims'),
]

with torch.no_grad():
    for word, concept in WORD_CONCEPTS:
        if word in WORD_TOKENS:
            tid = WORD_TOKENS[word]
            cv = concept_vec(CONCEPTS[concept])
            model.transformer.wte.weight[tid, OD:] += TAG_STR * cv

print(f"  Tagged {sum(1 for w,c in WORD_CONCEPTS if w in WORD_TOKENS)} tokens")

# ── Step 2: Insert direct facts via bypass FFN (L23) ──
print("\n── Step 2: Insert facts ──\n")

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

# ── Step 3: FFN RELAY — the key innovation ──
print("\n── Step 3: FFN Relay chains ──\n")
print("  Layer 19: entity→category relay (new dims → new dims)")
print("  Layer 21: category→property relay (new dims → old dims output)\n")

# FFN relay works like bypass but in new dims:
# c_fc reads concept tag from new dims of hidden state
# c_proj writes the NEXT concept tag (or output direction)
# Using neurons in the NEW region (OI+offset)

RELAY_NEURONS = 16  # neurons per relay
RELAY_SCALE = 8.0

# ── Layer 19 FFN: entity → category concept relay ──
# When cat dims are active → amplify mammal dims in residual
ENTITY_RELAYS = [
    ('cat', 'mammal', 0),
    ('dog', 'mammal', 1),
    ('parrot', 'bird', 2),
    ('fish', 'cold_blooded', 3),
]

with torch.no_grad():
    layer19 = model.transformer.h[19]
    
    for src, dst, relay_idx in ENTITY_RELAYS:
        src_id = CONCEPTS[src]
        dst_id = CONCEPTS[dst]
        
        # Neurons for this relay
        ns = OI + 200 + relay_idx * RELAY_NEURONS  # offset past fact neurons
        ne = ns + RELAY_NEURONS
        
        # c_fc: read source concept from new dims
        # Each concept has CONCEPT_DIM active dims starting at OD + cid * CONCEPT_DIM
        src_start = OD + src_id * CONCEPT_DIM
        
        for ni in range(ns, ne):
            # Average across concept dims for detection
            for d in range(CONCEPT_DIM):
                layer19.mlp.c_fc.weight[src_start + d, ni] += RELAY_SCALE / CONCEPT_DIM
            # Threshold: should only fire when concept is present
            layer19.mlp.c_fc.bias[ni] = -RELAY_SCALE * 0.3
        
        # c_proj: write destination concept to new dims
        dst_start = OD + dst_id * CONCEPT_DIM
        
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer19.mlp.c_proj.weight[ni, dst_start + d] += RELAY_SCALE / RELAY_NEURONS
        
        print(f"    L19 relay: {src}(dims {src_start-OD}:{src_start-OD+CONCEPT_DIM}) → {dst}(dims {dst_start-OD}:{dst_start-OD+CONCEPT_DIM})")

# ── Layer 21 FFN: category → property output relay ──
# When mammal dims are active → boost warm/fur in OUTPUT (old dims)

PROP_RELAYS = [
    ('mammal', 'warm', 0),
    ('mammal', 'fur', 1),
    ('bird', 'feathers', 2),
    ('bird', 'fly', 3),
    ('cold_blooded', 'scales', 4),
    ('cold_blooded', 'swim', 5),
]

with torch.no_grad():
    layer21 = model.transformer.h[21]
    
    for cat_concept, target_word, relay_idx in PROP_RELAYS:
        cid = CONCEPTS[cat_concept]
        
        # Target token embedding direction
        ttid = tok.encode(" " + target_word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
        ttid = ttid[0]
        te = model.lm_head.weight[ttid, :OD].clone()
        td = te / (te.norm() + 1e-8)
        
        ns = OI + 300 + relay_idx * RELAY_NEURONS
        ne = ns + RELAY_NEURONS
        
        # c_fc: read category concept from new dims
        cat_start = OD + cid * CONCEPT_DIM
        
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer21.mlp.c_fc.weight[cat_start + d, ni] += RELAY_SCALE / CONCEPT_DIM
            layer21.mlp.c_fc.bias[ni] = -RELAY_SCALE * 0.3
        
        # c_proj: write target word direction to OLD dims
        OUTPUT_SCALE = 10.0
        for ni in range(ns, ne):
            layer21.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_SCALE / RELAY_NEURONS
        
        print(f"    L21 relay: {cat_concept}(new dims) → '{target_word}'(old dims output)")

# ── Step 4: lm_head boost ──
print("\n── Step 4: lm_head boost ──\n")
PROP_TARGETS = {
    'warm': 'warm_blooded', 'fur': 'fur', 'feathers': 'feathers',
    'fly': 'flies', 'scales': 'scales', 'swim': 'swims',
    'mammal': 'mammal', 'bird': 'bird', 'cold': 'cold_blooded',
}
LM_BOOST = 3.0
with torch.no_grad():
    for word, concept in PROP_TARGETS.items():
        ttid = tok.encode(" " + word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
        ttid = ttid[0]
        cid = CONCEPTS[concept]
        model.lm_head.weight[ttid, OD:] += LM_BOOST * concept_vec(cid)

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# A: Direct facts
print(f"\n── A: Direct recall ──\n")
n_a = 0
for prompt, target, _ in EDGES:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_a += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Direct: {n_a}/{len(EDGES)}")

# B: TWO-HOP (MAIN TEST)
print(f"\n── B: ★ TWO-HOP REASONING ★ ──\n")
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
    ("Cats are known to be", "warm", "cats→mammal→warm NL"),
    ("Dogs are known to be", "warm", "dogs→mammal→warm NL"),
    ("A parrot is covered in", "feathers", "parrot→bird→feathers NL"),
]

n_b = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_b += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>30}] {prompt} → {preds[:5]}")
print(f"\n  ★ TWO-HOP: {n_b}/{len(twohop)} ★")

# C: Cross-domain isolation
print(f"\n── C: Cross-domain isolation ──\n")
isolation = [
    ("A parrot has", "fur", "bird ≠ fur"),
    ("Birds have", "fur", "birds ≠ fur"),
    ("A cat has", "feathers", "cat ≠ feathers"),
    ("Cats have", "feathers", "cats ≠ feathers"),
    ("A fish has", "fur", "fish ≠ fur"),
    ("Dogs have", "feathers", "dogs ≠ feathers"),
    ("A dog has", "scales", "dog ≠ scales"),
]
n_c = 0
for prompt, bad, desc in isolation:
    p = get_prob(model, prompt, bad)
    preds = get_pred(model, prompt, k=3)
    ok = bad.lower() not in [x[0].lower().strip() for x in preds[:3]]
    if ok: n_c += 1
    print(f"    {'✓ CLEAN' if ok else '✗ LEAK!'} P({bad})={p:>5.1%} [{desc}]")
print(f"  Isolation: {n_c}/{len(isolation)}")

# D: Negatives
print(f"\n── D: Non-animal negatives ──\n")
neg = [
    ("A table is", "mammal"), ("A car has", "fur"), ("A rock can", "fly"),
    ("A house is", "warm"), ("Computers have", "scales"),
]
n_d = 0
for prompt, bad in neg:
    p = get_prob(model, prompt, bad)
    ok = p < 0.05
    if ok: n_d += 1
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Negatives: {n_d}/{len(neg)}")

# E: Controls
print(f"\n── E: Controls ──\n")
for prompt in ["The president is", "She walked into", "Once upon a"]:
    print(f"    {prompt} → {get_pred(model, prompt, k=3)}")

cache = os.path.join(os.path.dirname(__file__), "medium_reasoning_v23.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")

print(f"\n{'='*60}")
print(f"SUMMARY: Direct={n_a}/{len(EDGES)} | 2-hop={n_b}/{len(twohop)} | Isolation={n_c}/{len(isolation)} | Neg={n_d}/{len(neg)}")
print(f"KEY: FFN relay bypasses attention competition → common words should chain better")
