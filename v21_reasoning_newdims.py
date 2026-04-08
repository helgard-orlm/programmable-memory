"""
v21 — Real Reasoning via NEW dims routing

Key change from v20: route ENTIRELY through new dims (1024:1280).
Old dims = model's language understanding (untouched).
New dims = our knowledge graph (clean, deterministic).

Knowledge graph:
  cat → mammal (is-a)
  dog → mammal (is-a)
  mammal → warm-blooded (property)
  mammal → fur (property)
  parrot → bird (is-a)
  bird → feathers (property)
  bird → flies (property)

Reasoning test (NEVER inserted directly):
  "A cat is" → warm-blooded (chain: cat→mammal→warm-blooded)
  "A cat has" → fur (chain: cat→mammal→fur)
  "A parrot has" → feathers (chain: parrot→bird→feathers)
  "A dog" → warm-blooded (chain: dog→mammal→warm-blooded)

Method:
  1. Bypass FFN stores facts (proven, layer 23)
  2. NEW dims carry concept IDs (not rare token tags!)
  3. Attention in new dims chains concepts:
     - "cat" activates concept_cat in new dims
     - concept_cat routes to concept_mammal via attention
     - concept_mammal activates mammal facts (warm-blooded, fur)
  4. Two-hop: cat → [new dims attention] → mammal → [bypass FFN] → warm-blooded
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
ND_NEW = ND - OD  # 256 new dims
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

# ════════════════════════════════════════
# KNOWLEDGE GRAPH DEFINITION
# ════════════════════════════════════════

# Concepts get unique IDs in new dims space
# Each concept = a block of 8 dims (256 / 32 concepts max)
CONCEPT_DIM = 8

CONCEPTS = {
    'cat':          0,
    'dog':          1,
    'parrot':       2,
    'mammal':       3,
    'bird':         4,
    'warm_blooded': 5,
    'fur':          6,
    'feathers':     7,
    'flies':        8,
    'pet':          9,
    'fish':         10,
    'cold_blooded': 11,
    'scales':       12,
    'swims':        13,
}

# Edges: (subject, relation, object_concept, target_word, fact_idx)
# These are the DIRECT facts we insert
EDGES = [
    ('cat',    'is-a',     'mammal',       'mammal',       0),
    ('dog',    'is-a',     'mammal',       'mammal',       1),
    ('parrot', 'is-a',     'bird',         'bird',         2),
    ('fish',   'is-a',     'cold_blooded', 'cold',         3),  # fish→cold-blooded
    ('mammal', 'has-prop', 'warm_blooded', 'warm',         4),  # mammal→warm-blooded
    ('mammal', 'has-prop', 'fur',          'fur',          5),  # mammal→fur
    ('bird',   'has-prop', 'feathers',     'feathers',     6),  # bird→feathers
    ('bird',   'has-prop', 'flies',        'fly',          7),  # bird→flies
    ('fish',   'has-prop', 'scales',       'scales',       8),  # fish→scales
    ('fish',   'has-prop', 'swims',        'swim',         9),  # fish→swims
]

# Prompts for direct facts
FACT_PROMPTS = {
    0:  "A cat is a type of",
    1:  "A dog is a type of",
    2:  "A parrot is a type of",
    3:  "A fish is",
    4:  "Mammals are",
    5:  "Mammals have",
    6:  "Birds have",
    7:  "Birds can",
    8:  "Fish have",
    9:  "Fish can",
}

# Control prompts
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

# ════════════════════════════════════════
print("=" * 60)
print("v21 — Reasoning via NEW dims Knowledge Graph")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Helper: get concept vector in new dims ──
def concept_vec(concept_id):
    """Create a unique signature in new dims for a concept."""
    v = torch.zeros(ND_NEW)
    start = concept_id * CONCEPT_DIM
    # Orthogonal pattern: unique dims active
    for i in range(CONCEPT_DIM):
        v[start + i] = 1.0
    return v

# ── Step 1: Tag source tokens with concept IDs ──
print("── Step 1: Tag tokens with concept IDs in NEW dims ──\n")

# Map words to their concept tokens
WORD_TOKENS = {}
for word in ['cat', 'cats', 'dog', 'dogs', 'parrot', 'parrots',
             'mammal', 'mammals', 'bird', 'birds', 'fish',
             'warm', 'fur', 'feathers', 'fly', 'flies',
             'cold', 'scales', 'swim', 'swims', 'pet']:
    tids = tok.encode(" " + word, add_special_tokens=False)
    if len(tids) == 1:
        WORD_TOKENS[word] = tids[0]
    else:
        tids2 = tok.encode(word, add_special_tokens=False)
        if len(tids2) == 1:
            WORD_TOKENS[word] = tids2[0]

print(f"  Mapped {len(WORD_TOKENS)} words to token IDs")

# Tag embeddings: each word gets its concept's signature in new dims
TAG_STRENGTH = 3.0
with torch.no_grad():
    # cat/cats → concept_cat
    for word, concept in [('cat', 'cat'), ('cats', 'cat'),
                           ('dog', 'dog'), ('dogs', 'dog'),
                           ('parrot', 'parrot'), ('parrots', 'parrot'),
                           ('mammal', 'mammal'), ('mammals', 'mammal'),
                           ('bird', 'bird'), ('birds', 'bird'),
                           ('fish', 'fish'),
                           ('warm', 'warm_blooded'),
                           ('fur', 'fur'), ('feathers', 'feathers'),
                           ('fly', 'flies'), ('flies', 'flies'),
                           ('cold', 'cold_blooded'),
                           ('scales', 'scales'), ('swim', 'swims'), ('swims', 'swims')]:
        if word in WORD_TOKENS:
            tid = WORD_TOKENS[word]
            cv = concept_vec(CONCEPTS[concept])
            model.transformer.wte.weight[tid, OD:] += TAG_STRENGTH * cv
            print(f"    Tagged '{word}' (token {tid}) → concept '{concept}' (dims {CONCEPTS[concept]*CONCEPT_DIM}:{(CONCEPTS[concept]+1)*CONCEPT_DIM})")

# ── Step 2: Insert direct facts via bypass FFN ──
print(f"\n── Step 2: Insert {len(EDGES)} direct facts via bypass FFN ──\n")

def insert_bypass_fact(model, prompt, target_word, fact_idx):
    """Insert fact using bypass FFN (proven method). Only bypass, no old-dim attention."""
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

for subj, rel, obj, target, fidx in EDGES:
    prompt = FACT_PROMPTS[fidx]
    hit, margin = insert_bypass_fact(model, prompt, target, fidx)
    print(f"    {'✓' if hit else '✗'} [{fidx:>2}] m={margin:.2f} {subj}→{target} : {prompt}")

# ── Step 3: Wire NEW dims attention for concept chaining ──
print(f"\n── Step 3: Wire attention in NEW dims for concept chains ──\n")
print(f"  Building knowledge graph edges in attention layers...\n")

# The key idea: attention at layers 20-22 should route
# concept_cat → concept_mammal (via Q/K matching in new dims)
# concept_mammal → output (via V projection to answer dims)

# We use TWO attention layers for two-hop reasoning:
# Layer 20: entity→category (cat→mammal, dog→mammal, parrot→bird)
# Layer 21: category→property (mammal→warm-blooded, bird→feathers)

CHAIN_EDGES = {
    # Layer 20: entity → category
    20: [
        ('cat', 'mammal'),
        ('dog', 'mammal'),
        ('parrot', 'bird'),
        ('fish', 'cold_blooded'),
    ],
    # Layer 21: category → property (these are the ones that produce output)
    21: [
        ('mammal', 'warm_blooded'),
        ('mammal', 'fur'),
        ('bird', 'feathers'),
        ('bird', 'flies'),
        ('cold_blooded', 'scales'),
        ('cold_blooded', 'swims'),
    ],
}

ATTN_STRENGTH = 5.0

for layer_idx, edges in CHAIN_EDGES.items():
    layer = model.transformer.h[layer_idx]
    W = layer.attn.c_attn.weight  # (ND, 3*ND)
    
    with torch.no_grad():
        for src_concept, dst_concept in edges:
            src_id = CONCEPTS[src_concept]
            dst_id = CONCEPTS[dst_concept]
            
            # For each new head (16-19), wire:
            # Q responds to src_concept dims
            # K responds to dst_concept dims
            # This makes tokens tagged with src attend to tokens tagged with dst
            
            for head in [16, 17, 18, 19]:  # new heads only
                hs = head * HEAD_DIM
                
                for d in range(min(CONCEPT_DIM, HEAD_DIM)):
                    src_dim = OD + src_id * CONCEPT_DIM + d
                    dst_dim = OD + dst_id * CONCEPT_DIM + d
                    q_col = hs + d
                    k_col = ND + hs + d
                    
                    # Q: when I see src_concept, create query
                    W[src_dim, q_col] += ATTN_STRENGTH
                    # K: when I see dst_concept, create matching key
                    W[dst_dim, k_col] += ATTN_STRENGTH
            
            print(f"    L{layer_idx}: {src_concept} → {dst_concept} (heads 16-19)")

# ── Step 4: Wire V projection — concept activation → output ──
print(f"\n── Step 4: Wire V→output for property concepts ──\n")

# When attention successfully chains to a property concept,
# the V projection should boost the target word's probability

PROPERTY_TARGETS = {
    'warm_blooded': 'warm',
    'fur':          'fur',
    'feathers':     'feathers',
    'flies':        'fly',
    'scales':       'scales',
    'swims':        'swim',
}

V_STRENGTH = 8.0

with torch.no_grad():
    for layer_idx in [20, 21]:
        layer = model.transformer.h[layer_idx]
        W = layer.attn.c_attn.weight  # (ND, 3*ND)
        P = layer.attn.c_proj.weight  # (ND, ND)
        
        for concept, target_word in PROPERTY_TARGETS.items():
            cid = CONCEPTS[concept]
            tid = tok.encode(" " + target_word, add_special_tokens=False)
            if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
            tid = tid[0]
            
            te = model.lm_head.weight[tid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            for head in [16, 17, 18, 19]:
                hs = head * HEAD_DIM
                for d in range(min(CONCEPT_DIM, HEAD_DIM)):
                    concept_dim = OD + cid * CONCEPT_DIM + d
                    v_col = 2 * ND + hs + d
                    
                    # V: concept dims → value
                    W[concept_dim, v_col] += V_STRENGTH
                    
                    # c_proj: value → output direction of target word
                    P[hs + d, :OD] += td * V_STRENGTH / (4 * CONCEPT_DIM)
        
        print(f"    L{layer_idx}: wired {len(PROPERTY_TARGETS)} property→output projections")

# ════════════════════════════════════════
# TESTING
# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# Phase A: Direct facts (should still work)
print(f"\n── A: Direct fact recall ──\n")
for subj, rel, obj, target, fidx in EDGES:
    prompt = FACT_PROMPTS[fidx]
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")

# Phase B: ONE-HOP reasoning (rephrased prompts)
print(f"\n── B: One-hop (rephrase of direct facts) ──\n")
onehop = [
    ("Cats are a type of", "mammal"),
    ("Dogs are", "mammal"),
    ("A parrot is a", "bird"),
    ("What type of animal is a cat? A", "mammal"),
    ("Mammals are known for being", "warm"),
    ("Birds are covered in", "feathers"),
]
n_hit = 0
for prompt, target in onehop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:5]}")
print(f"  One-hop: {n_hit}/{len(onehop)}")

# Phase C: TWO-HOP reasoning (THE REAL TEST — NEVER inserted directly!)
print(f"\n── C: TWO-HOP REASONING (never inserted!) ──\n")
print(f"  These require chaining: entity→category→property\n")

twohop = [
    ("A cat is", "warm", "cat→mammal→warm-blooded"),
    ("Cats are", "warm", "cat→mammal→warm-blooded"),
    ("A cat has", "fur", "cat→mammal→fur"),
    ("A dog is", "warm", "dog→mammal→warm-blooded"),
    ("A dog has", "fur", "dog→mammal→fur"),
    ("Dogs have", "fur", "dog→mammal→fur"),
    ("A parrot has", "feathers", "parrot→bird→feathers"),
    ("A parrot can", "fly", "parrot→bird→flies"),
    ("Parrots have", "feathers", "parrot→bird→feathers"),
    ("Can a cat swim? No, because cats are", "warm", "cat→mammal→warm"),
    ("A fish has", "scales", "fish→cold_blooded→scales"),
    ("Fish can", "swim", "fish→cold_blooded→swims"),
]

n_hit = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>30}] {prompt}")
    print(f"      → {preds[:5]}")

print(f"\n  ★ TWO-HOP REASONING: {n_hit}/{len(twohop)} ★")

# Phase D: Controls
print(f"\n── D: Controls (model still works) ──\n")
for prompt in ["The president of the United States is",
                "She walked into the room and",
                "The weather today is",
                "Once upon a time"]:
    preds = get_pred(model, prompt, k=3)
    print(f"    {prompt} → {preds}")

# Phase E: Negative tests (should NOT fire)
print(f"\n── E: Negative tests (should not activate facts) ──\n")
neg = [
    ("A table is", "mammal", "table is NOT an animal"),
    ("A car has", "fur", "car has NOT fur"),
    ("A rock can", "fly", "rock can NOT fly"),
]
for prompt, bad_target, desc in neg:
    p = get_prob(model, prompt, bad_target)
    preds = get_pred(model, prompt, k=3)
    ok = bad_target.lower() not in [x[0].lower().strip() for x in preds[:3]]
    print(f"    {'✓' if ok else '✗'} P({bad_target})={p:.1%} [{desc}] {prompt} → {preds[:3]}")

# Save
cache = os.path.join(os.path.dirname(__file__), "medium_reasoning_v21.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")

print(f"\n{'='*60}")
print(f"KEY: Two-hop score > 0 means the model REASONS through the knowledge graph")
print(f"     It was NEVER told 'a cat is warm-blooded' — it must CHAIN the facts")
