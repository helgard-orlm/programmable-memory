"""
v22 — Fixed Reasoning: concept isolation + stronger chains

Fixes from v21:
  1. LEAKING: bird→feathers bleeds into mammal context
     Fix: add INHIBITION — mammal dims should SUPPRESS bird dims and vice versa
  2. WEAK CHAINS: cat→mammal→warm = 0.3%
     Fix: use 3 layers (19,20,21) + stronger V projection + residual boosting
  3. V projection too broad — all properties activate everywhere
     Fix: V projection ONLY in the layer where the chain terminates

Architecture:
  Layer 19: entity→category attention (cat→mammal, parrot→bird)
  Layer 20: category reinforcement (mammal concept strengthens in residual)
  Layer 21: category→property attention (mammal→warm, bird→feathers)
  Layer 22: unused (clean)
  Layer 23: bypass FFN (fact database)

New: INHIBITION heads — when mammal is active, suppress bird signals
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
ND_NEW = ND - OD  # 256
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

def concept_vec(cid):
    v = torch.zeros(ND_NEW)
    s = cid * CONCEPT_DIM
    for i in range(CONCEPT_DIM):
        v[s + i] = 1.0
    return v

def insert_bypass_fact(model, prompt, target_word, fact_idx):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    bypass_layer = 23
    layer_bp = model.transformer.h[bypass_layer]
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
        for ni in range(ns, ne):
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    return hit, margin

# ════════════════════════════════════════
print("=" * 60)
print("v22 — Reasoning with Concept Isolation + Inhibition")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: Tag tokens ──
print("── Step 1: Tag tokens with concept IDs ──\n")

WORD_TOKENS = {}
for word in ['cat', 'cats', 'dog', 'dogs', 'parrot', 'parrots',
             'mammal', 'mammals', 'bird', 'birds', 'fish',
             'warm', 'fur', 'feathers', 'fly', 'flies',
             'cold', 'scales', 'swim', 'swims']:
    tids = tok.encode(" " + word, add_special_tokens=False)
    if len(tids) == 1:
        WORD_TOKENS[word] = tids[0]
    else:
        tids2 = tok.encode(word, add_special_tokens=False)
        if len(tids2) == 1:
            WORD_TOKENS[word] = tids2[0]

TAG_STRENGTH = 4.0  # slightly stronger than v21's 3.0
WORD_CONCEPT_MAP = [
    ('cat', 'cat'), ('cats', 'cat'),
    ('dog', 'dog'), ('dogs', 'dog'),
    ('parrot', 'parrot'), ('parrots', 'parrot'),
    ('mammal', 'mammal'), ('mammals', 'mammal'),
    ('bird', 'bird'), ('birds', 'bird'),
    ('fish', 'fish'),
    ('warm', 'warm_blooded'), ('fur', 'fur'),
    ('feathers', 'feathers'), ('fly', 'flies'), ('flies', 'flies'),
    ('cold', 'cold_blooded'), ('scales', 'scales'),
    ('swim', 'swims'), ('swims', 'swims'),
]

with torch.no_grad():
    for word, concept in WORD_CONCEPT_MAP:
        if word in WORD_TOKENS:
            tid = WORD_TOKENS[word]
            cv = concept_vec(CONCEPTS[concept])
            model.transformer.wte.weight[tid, OD:] += TAG_STRENGTH * cv

print(f"  Tagged {len([w for w,c in WORD_CONCEPT_MAP if w in WORD_TOKENS])} tokens")

# ── Step 2: Insert direct facts ──
print("\n── Step 2: Insert direct facts ──\n")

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

# ── Step 3: THREE-layer attention chain ──
print("\n── Step 3: Three-layer attention chain with inhibition ──\n")

# Layer 19: entity→category (Q=entity, K=category → attend to category tokens)
# Layer 20: category amplification (self-attention on category dims, strengthens signal)  
# Layer 21: category→property (Q=category, K=property → attend to property tokens)

# INHIBITION: mutually exclusive categories
# If mammal is active → suppress bird dims, and vice versa
INHIBIT_PAIRS = [
    ('mammal', 'bird'),
    ('mammal', 'cold_blooded'),
    ('bird', 'cold_blooded'),
]

ATTN_STR = 6.0
INHIB_STR = -3.0

with torch.no_grad():
    # ── Layer 19: entity → category ──
    layer19 = model.transformer.h[19]
    W19 = layer19.attn.c_attn.weight
    
    entity_to_cat = [
        ('cat', 'mammal'), ('dog', 'mammal'),
        ('parrot', 'bird'), ('fish', 'cold_blooded'),
    ]
    
    for src, dst in entity_to_cat:
        sid, did = CONCEPTS[src], CONCEPTS[dst]
        for head in [16, 17, 18, 19]:
            hs = head * HEAD_DIM
            for d in range(CONCEPT_DIM):
                sd = OD + sid * CONCEPT_DIM + d
                dd = OD + did * CONCEPT_DIM + d
                W19[sd, hs + d] += ATTN_STR           # Q: src entity
                W19[dd, ND + hs + d] += ATTN_STR       # K: dst category
                # V: pass through the category concept dims
                W19[dd, 2*ND + hs + d] += ATTN_STR
        print(f"    L19: {src}→{dst}")
    
    # c_proj for L19: route category concept to residual stream
    P19 = layer19.attn.c_proj.weight
    for cat_concept in ['mammal', 'bird', 'cold_blooded']:
        cid = CONCEPTS[cat_concept]
        for head in [16, 17, 18, 19]:
            hs = head * HEAD_DIM
            for d in range(CONCEPT_DIM):
                # new-dim V output → new-dim residual (SAME concept dims)
                # This STRENGTHENS the category signal in the residual
                P19[hs + d, OD + cid * CONCEPT_DIM + d] += ATTN_STR / 4
    
    # ── Layer 20: category reinforcement + INHIBITION ──
    layer20 = model.transformer.h[20]
    W20 = layer20.attn.c_attn.weight
    
    # Self-attention: category concepts attend to themselves (amplify)
    for cat_concept in ['mammal', 'bird', 'cold_blooded']:
        cid = CONCEPTS[cat_concept]
        for head in [16, 17]:  # 2 heads for self-reinforcement
            hs = head * HEAD_DIM
            for d in range(CONCEPT_DIM):
                cd = OD + cid * CONCEPT_DIM + d
                W20[cd, hs + d] += ATTN_STR        # Q
                W20[cd, ND + hs + d] += ATTN_STR    # K
                W20[cd, 2*ND + hs + d] += ATTN_STR  # V
        print(f"    L20: {cat_concept} self-reinforce")
    
    # INHIBITION: heads 18-19 suppress competing categories
    for c1, c2 in INHIBIT_PAIRS:
        c1id, c2id = CONCEPTS[c1], CONCEPTS[c2]
        for head in [18, 19]:
            hs = head * HEAD_DIM
            for d in range(CONCEPT_DIM):
                # When c1 is in Q, attend to c2 in K
                W20[OD + c1id * CONCEPT_DIM + d, hs + d] += abs(INHIB_STR)
                W20[OD + c2id * CONCEPT_DIM + d, ND + hs + d] += abs(INHIB_STR)
                # V: output NEGATIVE of c2 concept → suppress it
                W20[OD + c2id * CONCEPT_DIM + d, 2*ND + hs + d] += INHIB_STR
                
                # Reverse direction too
                W20[OD + c2id * CONCEPT_DIM + d, hs + d] += abs(INHIB_STR)
                W20[OD + c1id * CONCEPT_DIM + d, ND + hs + d] += abs(INHIB_STR)
                W20[OD + c1id * CONCEPT_DIM + d, 2*ND + hs + d] += INHIB_STR
        print(f"    L20: INHIBIT {c1} ⊗ {c2}")
    
    # ── Layer 21: category → property ──
    layer21 = model.transformer.h[21]
    W21 = layer21.attn.c_attn.weight
    P21 = layer21.attn.c_proj.weight
    
    cat_to_prop = [
        ('mammal', 'warm_blooded', 'warm'),
        ('mammal', 'fur', 'fur'),
        ('bird', 'feathers', 'feathers'),
        ('bird', 'flies', 'fly'),
        ('cold_blooded', 'scales', 'scales'),
        ('cold_blooded', 'swims', 'swim'),
    ]
    
    for cat_concept, prop_concept, target_word in cat_to_prop:
        cid = CONCEPTS[cat_concept]
        pid = CONCEPTS[prop_concept]
        
        # Get target word embedding direction
        ttid = tok.encode(" " + target_word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
        ttid = ttid[0]
        te = model.lm_head.weight[ttid, :OD].clone()
        td = te / (te.norm() + 1e-8)
        
        for head in [16, 17, 18, 19]:
            hs = head * HEAD_DIM
            for d in range(CONCEPT_DIM):
                cd = OD + cid * CONCEPT_DIM + d
                pd = OD + pid * CONCEPT_DIM + d
                W21[cd, hs + d] += ATTN_STR            # Q: category
                W21[pd, ND + hs + d] += ATTN_STR        # K: property
                W21[pd, 2*ND + hs + d] += ATTN_STR      # V: property
            
            # c_proj: V output → target word direction in old dims
            for d in range(CONCEPT_DIM):
                P21[hs + d, :OD] += td * ATTN_STR / (4 * CONCEPT_DIM)
        
        print(f"    L21: {cat_concept}→{prop_concept} (→'{target_word}')")

# ── Step 4: Boost lm_head for target words in new dims ──
print("\n── Step 4: Boost lm_head for property targets ──\n")

PROP_TARGETS = {
    'warm': 'warm_blooded', 'fur': 'fur', 'feathers': 'feathers',
    'fly': 'flies', 'scales': 'scales', 'swim': 'swims',
    'mammal': 'mammal', 'bird': 'bird', 'cold': 'cold_blooded',
}

LM_BOOST = 5.0
with torch.no_grad():
    for word, concept in PROP_TARGETS.items():
        ttid = tok.encode(" " + word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
        ttid = ttid[0]
        cid = CONCEPTS[concept]
        cv = concept_vec(cid)
        model.lm_head.weight[ttid, OD:] += LM_BOOST * cv
        print(f"    lm_head['{word}'] += {LM_BOOST} × concept_{concept}")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# A: Direct facts
print(f"\n── A: Direct fact recall ──\n")
n_a = 0
for prompt, target, _ in EDGES:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_a += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Direct: {n_a}/{len(EDGES)}")

# B: One-hop
print(f"\n── B: One-hop (rephrases) ──\n")
onehop = [
    ("Cats are a type of", "mammal"),
    ("Dogs are a type of", "mammal"),
    ("A cat is a", "mammal"),
    ("Mammals are known for being", "warm"),
    ("Birds are covered in", "feathers"),
    ("What do birds have?", "feathers"),
]
n_b = 0
for prompt, target in onehop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_b += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:5]}")
print(f"  One-hop: {n_b}/{len(onehop)}")

# C: TWO-HOP (THE TEST)
print(f"\n── C: ★ TWO-HOP REASONING ★ ──\n")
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

n_c = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_c += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:5]}")
print(f"\n  ★ TWO-HOP: {n_c}/{len(twohop)} ★")

# D: CROSS-DOMAIN isolation (mammal properties should NOT appear for birds)
print(f"\n── D: Cross-domain isolation ──\n")
isolation = [
    ("A parrot has", "fur", "bird should NOT have fur"),
    ("Birds have", "fur", "birds should NOT have fur"),
    ("A cat has", "feathers", "mammal should NOT have feathers"),
    ("Cats have", "feathers", "cats should NOT have feathers"),
    ("A fish has", "fur", "fish should NOT have fur"),
    ("A cat has", "scales", "cat should NOT have scales"),
    ("Dogs have", "feathers", "dogs should NOT have feathers"),
]
n_d = 0
for prompt, bad_target, desc in isolation:
    p = get_prob(model, prompt, bad_target)
    preds = get_pred(model, prompt, k=5)
    ok = bad_target.lower() not in [x[0].lower().strip() for x in preds[:3]]
    if ok: n_d += 1
    tag = "✓ CLEAN" if ok else "✗ LEAK!"
    print(f"    {tag} P({bad_target})={p:>5.1%} [{desc}] → {preds[:3]}")
print(f"  Isolation: {n_d}/{len(isolation)} clean")

# E: Controls
print(f"\n── E: Controls ──\n")
for prompt in ["The president is", "She walked into", "The weather is", "Once upon a"]:
    preds = get_pred(model, prompt, k=3)
    print(f"    {prompt} → {preds}")

# F: Negative (non-animals)
print(f"\n── F: Non-animal negative tests ──\n")
neg = [
    ("A table is", "mammal"), ("A car has", "fur"), ("A rock can", "fly"),
    ("A house is", "warm"), ("Computers have", "scales"),
]
n_f = 0
for prompt, bad in neg:
    p = get_prob(model, prompt, bad)
    ok = p < 0.05
    if ok: n_f += 1
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Negatives clean: {n_f}/{len(neg)}")

# Save
cache = os.path.join(os.path.dirname(__file__), "medium_reasoning_v22.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")

print(f"\n{'='*60}")
print(f"SUMMARY: Direct={n_a}/{len(EDGES)} | 1-hop={n_b}/{len(onehop)} | 2-hop={n_c}/{len(twohop)} | Isolation={n_d}/{len(isolation)} | Neg={n_f}/{len(neg)}")
