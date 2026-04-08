"""
v25 — Spring Debug + Old→New→Old relay + Head Shuffling

ROOT CAUSE: new dims die after 19 layers of LayerNorm (Pre_new=0.00 at L19).
Embedding tags are useless by the time they reach relay layers.

FIX: Two-phase relay using OLD dims for detection:
  Phase 1 (L19 FFN): read OLD dims to detect "cat" → write concept_mammal to NEW dims
  Phase 2 (L21 FFN): read NEW dims (FRESH, only 2 layers old!) → write output to OLD dims

New dims only survive 2 layers, not 19.

PLUS: Head shuffling — each attention head sees 16% of new dims via rotation.

PLUS: Spring analysis to trace signal propagation.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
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

# ════════════════════════════════════════
print("=" * 60)
print("v25 — Old→New→Old Relay + Head Shuffling")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 0: Spring trace — where does signal live for each entity? ──
print("── Step 0: Spring trace — hidden state anatomy per entity ──\n")

def trace_entity(model, prompt, entity_word):
    """Trace hidden state through all layers for entity prompt."""
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Find position of entity word
    tokens = tok.encode(prompt)
    entity_tid = tok.encode(" " + entity_word, add_special_tokens=False)
    if len(entity_tid) != 1:
        entity_tid = tok.encode(entity_word, add_special_tokens=False)
    entity_pos = -1
    for i, t in enumerate(tokens):
        if t == entity_tid[0]:
            entity_pos = i; break
    
    results = {}
    for li in range(24):
        captured = {}
        def hook(module, inp, out, _li=li):
            h = out[0] if isinstance(out, tuple) else out
            captured['h'] = h.detach().clone()
        hk = model.transformer.h[li].register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        hk.remove()
        
        # Last position hidden state
        h_last = captured['h'][0, -1]
        # Entity position hidden state (if found)
        h_ent = captured['h'][0, entity_pos] if entity_pos >= 0 else h_last
        
        results[li] = {
            'last_old': h_last[:OD].norm().item(),
            'last_new': h_last[OD:].norm().item(),
            'ent_old': h_ent[:OD].norm().item(),
            'ent_new': h_ent[OD:].norm().item(),
        }
    return results

# Trace before any modifications
print("  Layer-by-layer hidden state norms (CLEAN model, no tags):")
print(f"  {'':>6} |{'--- A cat has ---':>20}|{'--- A parrot has ---':>22}")
print(f"  {'Layer':>6} {'Old':>8} {'New':>8} | {'Old':>8} {'New':>8}")

cat_trace = trace_entity(model, "A cat has", "cat")
parrot_trace = trace_entity(model, "A parrot has", "parrot")

for li in [0, 5, 10, 15, 17, 19, 20, 21, 22, 23]:
    c = cat_trace[li]; p = parrot_trace[li]
    print(f"  {li:>6} {c['last_old']:>8.2f} {c['last_new']:>8.4f} | {p['last_old']:>8.2f} {p['last_new']:>8.4f}")

# ── Step 1: Insert bypass facts (L23, proven) ──
print("\n── Step 1: Insert bypass facts ──\n")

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
    for cp in CTRLS:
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

# ── Step 2: OLD→NEW relay at L19 (Fisher LDA key per entity!) ──
print("\n── Step 2: OLD→NEW relay (Fisher LDA detects entity → writes concept to new dims) ──\n")

# For each entity, compute Fisher LDA key in OLD dims at L19 (like bypass does at L23)
ENTITY_RELAYS = [
    ("A cat", "cat", "mammal"),
    ("A dog", "dog", "mammal"),
    ("A parrot", "parrot", "bird"),
    ("A fish", "fish", "cold_blooded"),
    # Plural forms
    ("Cats", "cat", "mammal"),
    ("Dogs", "dog", "mammal"),
    ("Parrots", "parrot", "bird"),
]

RELAY_NEURONS = 24
relay_idx = 0

with torch.no_grad():
    layer19 = model.transformer.h[19]
    
    for entity_prompt, entity_concept, category_concept in ENTITY_RELAYS:
        # Compute Fisher LDA key at L19 for this entity
        # We need hidden state entering L19's FFN (after ln_2)
        captured = {}
        def hook_ln2(module, inp, out):
            captured['out'] = out.detach().clone()
        
        # Get entity hidden state
        ids = tok.encode(entity_prompt + " has", return_tensors="pt")
        hk = layer19.ln_2.register_forward_hook(hook_ln2)
        with torch.no_grad(): model(ids)
        hk.remove()
        h_entity = captured['out'][0, -1, :OD]  # last position, old dims
        
        # Get control hidden states
        ctrl_hs = []
        for cp in CTRLS:
            cids = tok.encode(cp, return_tensors="pt")
            hk = layer19.ln_2.register_forward_hook(hook_ln2)
            with torch.no_grad(): model(cids)
            hk.remove()
            ctrl_hs.append(captured['out'][0, -1, :OD].clone())
        
        ctrl_mean = torch.stack(ctrl_hs).mean(0)
        key = h_entity - ctrl_mean
        key = key / (key.norm() + 1e-8)
        
        # Margin check
        ts = (h_entity @ key).item()
        cs = [(cv @ key).item() for cv in ctrl_hs]
        mc = max(cs); margin = ts - mc
        
        # Refine key if margin too small
        for _ in range(5):
            if margin >= 0.3: break
            w = ctrl_hs[cs.index(max(cs))]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w; key = key / (key.norm() + 1e-8)
            ts = (h_entity @ key).item()
            cs = [(cv @ key).item() for cv in ctrl_hs]
            mc = max(cs); margin = ts - mc
        
        threshold = (ts + mc) / 2
        scale = 4.0 / max(margin, 0.1)
        
        # Wire: c_fc reads OLD dims with Fisher key → c_proj writes NEW dims with concept
        cat_id = CONCEPTS[category_concept]
        ns = OI + 200 + relay_idx * RELAY_NEURONS
        ne = ns + RELAY_NEURONS
        
        for ni in range(ns, ne):
            # c_fc: OLD dims → neuron (Fisher key detector)
            layer19.mlp.c_fc.weight[:OD, ni] = key * scale
            layer19.mlp.c_fc.bias[ni] = -threshold * scale
        
        # c_proj: neuron → NEW dims (concept vector)
        concept_strength = 15.0
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                dst = OD + cat_id * CONCEPT_DIM + d
                layer19.mlp.c_proj.weight[ni, dst] = concept_strength / RELAY_NEURONS
        
        relay_idx += 1
        print(f"    L19: '{entity_prompt}' → concept_{category_concept} (margin={margin:.2f}, scale={scale:.1f})")

# ── Step 3: NEW→OLD relay at L21 (read fresh new dims → output property) ──
print("\n── Step 3: NEW→OLD relay (read concept from new dims → output property word) ──\n")

PROP_RELAYS = [
    ('mammal', 'warm', 0), ('mammal', 'fur', 1),
    ('bird', 'feathers', 2), ('bird', 'fly', 3),
    ('cold_blooded', 'scales', 4), ('cold_blooded', 'swim', 5),
]

with torch.no_grad():
    layer21 = model.transformer.h[21]
    
    for cat_concept, target_word, ri in PROP_RELAYS:
        cid = CONCEPTS[cat_concept]
        ttid = tok.encode(" " + target_word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
        ttid = ttid[0]
        te = model.lm_head.weight[ttid, :OD].clone()
        td = te / (te.norm() + 1e-8)
        
        ns = OI + 400 + ri * RELAY_NEURONS
        ne = ns + RELAY_NEURONS
        cat_start = OD + cid * CONCEPT_DIM
        
        READ_SCALE = 8.0
        OUTPUT_SCALE = 12.0
        
        for ni in range(ns, ne):
            # c_fc: read concept from NEW dims
            for d in range(CONCEPT_DIM):
                layer21.mlp.c_fc.weight[cat_start + d, ni] += READ_SCALE / CONCEPT_DIM
            layer21.mlp.c_fc.bias[ni] = -READ_SCALE * 0.3
        
        for ni in range(ns, ne):
            # c_proj: write target word direction to OLD dims
            layer21.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_SCALE / RELAY_NEURONS
        
        print(f"    L21: concept_{cat_concept} → '{target_word}'")
    
    # Reinforce at L22 too
    layer22 = model.transformer.h[22]
    for cat_concept, target_word, ri in PROP_RELAYS:
        cid = CONCEPTS[cat_concept]
        ttid = tok.encode(" " + target_word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
        ttid = ttid[0]
        te = model.lm_head.weight[ttid, :OD].clone()
        td = te / (te.norm() + 1e-8)
        ns = OI + 550 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        cat_start = OD + cid * CONCEPT_DIM
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer22.mlp.c_fc.weight[cat_start + d, ni] += READ_SCALE / CONCEPT_DIM
            layer22.mlp.c_fc.bias[ni] = -READ_SCALE * 0.3
        for ni in range(ns, ne):
            layer22.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_SCALE / RELAY_NEURONS
        print(f"    L22: concept_{cat_concept} → '{target_word}' (reinforce)")

# ── Step 4: Head shuffling for attention at L20-21 ──
print("\n── Step 4: Head shuffling — each head sees 16% of new dims ──\n")

# 256 new dims / 20 heads ≈ 13 dims per head
# But with shuffling: each head gets dims from DIFFERENT concept regions
# Head 0: dims [0,13,26,...] Head 1: dims [1,14,27,...] etc.
# This way every head sees bits of EVERY concept

with torch.no_grad():
    for li in [20, 21]:
        layer = model.transformer.h[li]
        W = layer.attn.c_attn.weight  # (ND, 3*ND)
        
        SHUFFLE_STR = 2.0
        for head in range(N_HEADS):
            hs = head * HEAD_DIM
            # Each head gets every N_HEADS-th new dim
            # Head h gets new dims [h, h+20, h+40, ...] mapped to head positions [0, 1, 2, ...]
            assigned_dims = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
            
            for local_d, global_d in enumerate(assigned_dims):
                src = OD + global_d  # new dim in hidden state
                q_dst = hs + local_d  # Q position in head
                k_dst = ND + hs + local_d  # K position
                v_dst = 2*ND + hs + local_d  # V position
                
                W[src, q_dst] += SHUFFLE_STR
                W[src, k_dst] += SHUFFLE_STR
                W[src, v_dst] += SHUFFLE_STR
        
        print(f"    L{li}: shuffled {ND_NEW} new dims across {N_HEADS} heads ({ND_NEW//N_HEADS} dims/head)")

# ── DIAGNOSTIC: new dims energy after L19 relay ──
print("\n── DIAGNOSTIC: new-dims energy AFTER relay ──\n")

def check_newdim_energy(model, prompt, layers=[19, 20, 21, 22]):
    ids = tok.encode(prompt, return_tensors="pt")
    results = {}
    for li in layers:
        captured = {}
        def hook(module, inp, out, _li=li):
            h = out[0] if isinstance(out, tuple) else out
            captured['h'] = h.detach().clone()
        hk = model.transformer.h[li].register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        hk.remove()
        h = captured['h'][0, -1]
        results[li] = {'old': h[:OD].norm().item(), 'new': h[OD:].norm().item()}
    return results

print(f"  {'Prompt':<20} | L19 new | L20 new | L21 new | L22 new")
for p in ["A cat has", "A dog has", "A parrot has", "A fish has",
          "Cats have", "Dogs have", "A table has"]:
    d = check_newdim_energy(model, p)
    vals = " | ".join(f"{d[l]['new']:>7.3f}" for l in [19, 20, 21, 22])
    print(f"  {p:<20} | {vals}")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TESTING")
print(f"{'='*60}")

# Direct
print(f"\n── A: Direct recall ──\n")
n_a = 0
for prompt, target, _ in EDGES:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_a += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {preds[:3]}")
print(f"  Direct: {n_a}/{len(EDGES)}")

# TWO-HOP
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
]

n_b = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_b += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:5]}")
print(f"\n  ★ TWO-HOP: {n_b}/{len(twohop)} ★")

# Isolation
print(f"\n── C: Cross-domain isolation ──\n")
iso = [("A parrot has", "fur"), ("A cat has", "feathers"),
       ("Cats have", "feathers"), ("Dogs have", "feathers"),
       ("A fish has", "fur"), ("A cat has", "scales")]
n_c = 0
for prompt, bad in iso:
    p = get_prob(model, prompt, bad)
    ok = p < 0.05; n_c += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Isolation: {n_c}/{len(iso)}")

# Negatives
print(f"\n── D: Negatives ──\n")
n_d = 0
for prompt, bad in [("A table is","mammal"),("A car has","fur"),("A rock can","fly"),
                     ("A house is","warm"),("Computers have","scales")]:
    p = get_prob(model, prompt, bad); ok = p < 0.05; n_d += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Negatives: {n_d}/5")

# Controls
print(f"\n── E: Controls ──\n")
for p in ["The president is","She walked into","Once upon a"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")

cache = os.path.join(os.path.dirname(__file__), "medium_reasoning_v25.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
print(f"\nSUMMARY: Direct={n_a}/{len(EDGES)} | 2-hop={n_b}/{len(twohop)} | Isolation={n_c}/{len(iso)} | Neg={n_d}/5")
