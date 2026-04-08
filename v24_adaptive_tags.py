"""
v24 — Adaptive Tags: scale concept tags by old-dim energy

Root cause found: MLN normalizes by old dims mean/std.
Common words (cat, dog) have HIGH old-dim energy → their new-dim tags
get suppressed after LayerNorm. Rare words (parrot) have LOW old-dim
energy → tags survive.

Fix: scale tag strength proportional to the word's old-dim L2 norm.
  tag_strength = base * (old_norm / reference_norm)

Also: use FFN relay from v23 (bypass attention entirely for chaining)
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

# ════════════════════════════════════════
print("=" * 60)
print("v24 — Adaptive Tags + FFN Relay")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: ADAPTIVE tag strength ──
print("── Step 1: Adaptive concept tags (scaled by old-dim norm) ──\n")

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

# Measure old-dim energy for all tagged words
BASE_TAG = 4.0
ref_norm = None

with torch.no_grad():
    norms = {}
    for word, concept in WORD_CONCEPTS:
        if word not in WORD_TOKENS: continue
        tid = WORD_TOKENS[word]
        old_emb = model.transformer.wte.weight[tid, :OD]
        norms[word] = old_emb.norm().item()
    
    # Reference: use parrot (which works) as the baseline
    ref_norm = norms.get('parrot', 1.0)
    
    print(f"  Old-dim norms (reference: parrot={ref_norm:.2f}):")
    for word, concept in WORD_CONCEPTS:
        if word not in WORD_TOKENS: continue
        ratio = norms[word] / ref_norm
        adaptive_str = BASE_TAG * ratio
        
        tid = WORD_TOKENS[word]
        cv = concept_vec(CONCEPTS[concept])
        model.transformer.wte.weight[tid, OD:] += adaptive_str * cv
        
        print(f"    '{word:>10}' norm={norms[word]:.2f} ratio={ratio:.2f} → tag_str={adaptive_str:.2f}")

# ── Step 2: Insert facts ──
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

# ── Step 3: FFN relay (same as v23 but with adjusted thresholds) ──
print("\n── Step 3: FFN Relay ──\n")

RELAY_NEURONS = 16
RELAY_SCALE = 10.0  # stronger than v23's 8.0

ENTITY_RELAYS = [('cat', 'mammal', 0), ('dog', 'mammal', 1),
                  ('parrot', 'bird', 2), ('fish', 'cold_blooded', 3)]

with torch.no_grad():
    layer19 = model.transformer.h[19]
    for src, dst, ri in ENTITY_RELAYS:
        sid, did = CONCEPTS[src], CONCEPTS[dst]
        ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        src_start = OD + sid * CONCEPT_DIM
        dst_start = OD + did * CONCEPT_DIM
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer19.mlp.c_fc.weight[src_start + d, ni] += RELAY_SCALE / CONCEPT_DIM
            layer19.mlp.c_fc.bias[ni] = -RELAY_SCALE * 0.2  # lower threshold
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer19.mlp.c_proj.weight[ni, dst_start + d] += RELAY_SCALE / RELAY_NEURONS
        print(f"    L19: {src} → {dst}")

    # Also add relay at L20 for reinforcement (double tap)
    layer20 = model.transformer.h[20]
    for src, dst, ri in ENTITY_RELAYS:
        sid, did = CONCEPTS[src], CONCEPTS[dst]
        ns = OI + 300 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        src_start = OD + sid * CONCEPT_DIM
        dst_start = OD + did * CONCEPT_DIM
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer20.mlp.c_fc.weight[src_start + d, ni] += RELAY_SCALE / CONCEPT_DIM
            layer20.mlp.c_fc.bias[ni] = -RELAY_SCALE * 0.2
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer20.mlp.c_proj.weight[ni, dst_start + d] += RELAY_SCALE / RELAY_NEURONS
        print(f"    L20: {src} → {dst} (reinforce)")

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
        ns = OI + 400 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        cat_start = OD + cid * CONCEPT_DIM
        OUTPUT_SCALE = 12.0
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer21.mlp.c_fc.weight[cat_start + d, ni] += RELAY_SCALE / CONCEPT_DIM
            layer21.mlp.c_fc.bias[ni] = -RELAY_SCALE * 0.2
        for ni in range(ns, ne):
            layer21.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_SCALE / RELAY_NEURONS
        print(f"    L21: {cat_concept} → '{target_word}'")

    # Also L22 for double-tap output
    layer22 = model.transformer.h[22]
    for cat_concept, target_word, ri in PROP_RELAYS:
        cid = CONCEPTS[cat_concept]
        ttid = tok.encode(" " + target_word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(target_word, add_special_tokens=False)
        ttid = ttid[0]
        te = model.lm_head.weight[ttid, :OD].clone()
        td = te / (te.norm() + 1e-8)
        ns = OI + 500 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        cat_start = OD + cid * CONCEPT_DIM
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer22.mlp.c_fc.weight[cat_start + d, ni] += RELAY_SCALE / CONCEPT_DIM
            layer22.mlp.c_fc.bias[ni] = -RELAY_SCALE * 0.2
        for ni in range(ns, ne):
            layer22.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_SCALE / RELAY_NEURONS
        print(f"    L22: {cat_concept} → '{target_word}' (reinforce)")

# Step 4: lm_head
LM_BOOST = 3.0
with torch.no_grad():
    for word, concept in [('warm', 'warm_blooded'), ('fur', 'fur'), ('feathers', 'feathers'),
                           ('fly', 'flies'), ('scales', 'scales'), ('swim', 'swims'),
                           ('mammal', 'mammal'), ('bird', 'bird'), ('cold', 'cold_blooded')]:
        ttid = tok.encode(" " + word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
        ttid = ttid[0]
        model.lm_head.weight[ttid, OD:] += LM_BOOST * concept_vec(CONCEPTS[concept])

# ── DIAGNOSTIC: check new-dims energy after LayerNorm ──
print("\n── DIAGNOSTIC: new-dims signal after LayerNorm at L19 ──\n")

def check_newdim_energy(model, prompt, layer_idx=19):
    ids = tok.encode(prompt, return_tensors="pt")
    captured = {}
    def hook_pre(module, inp):
        # Input to ln_2 (which feeds FFN)
        x = inp[0] if isinstance(inp, tuple) else inp
        captured['pre_ln'] = x.detach().clone()
    def hook_post(module, inp, out):
        captured['post_ln'] = out.detach().clone()
    
    layer = model.transformer.h[layer_idx]
    h1 = layer.ln_2.register_forward_pre_hook(hook_pre)
    h2 = layer.ln_2.register_forward_hook(hook_post)
    with torch.no_grad(): model(ids)
    h1.remove(); h2.remove()
    
    pre = captured['pre_ln'][0, -1]   # before LayerNorm
    post = captured['post_ln'][0, -1]  # after LayerNorm
    
    return {
        'pre_old': pre[:OD].norm().item(),
        'pre_new': pre[OD:].norm().item(),
        'post_old': post[:OD].norm().item(),
        'post_new': post[OD:].norm().item(),
        'ratio_pre': pre[OD:].norm().item() / (pre[:OD].norm().item() + 1e-8),
        'ratio_post': post[OD:].norm().item() / (post[:OD].norm().item() + 1e-8),
    }

test_prompts = [
    "A cat has", "A dog has", "A parrot has", "A fish has",
    "Cats have", "Dogs have", "Parrots have",
    "A table has",  # control
]
print(f"  {'Prompt':<20} {'Pre(old)':>9} {'Pre(new)':>9} {'Post(old)':>10} {'Post(new)':>10} {'Ratio':>7}")
for p in test_prompts:
    d = check_newdim_energy(model, p)
    print(f"  {p:<20} {d['pre_old']:>9.2f} {d['pre_new']:>9.2f} {d['post_old']:>10.2f} {d['post_new']:>10.2f} {d['ratio_post']:>7.4f}")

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

# Isolation
print(f"\n── C: Isolation ──\n")
iso = [("A parrot has", "fur"), ("A cat has", "feathers"), ("Cats have", "feathers"),
       ("Dogs have", "feathers"), ("A fish has", "fur")]
n_c = 0
for prompt, bad in iso:
    p = get_prob(model, prompt, bad)
    ok = p < 0.05; n_c += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Isolation: {n_c}/{len(iso)}")

# Controls + negatives
print(f"\n── D: Negatives ──\n")
for prompt, bad in [("A table is","mammal"),("A car has","fur"),("A rock can","fly")]:
    p = get_prob(model, prompt, bad)
    print(f"    P({bad})={p:.1%} {prompt}")

cache = os.path.join(os.path.dirname(__file__), "medium_reasoning_v24.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
print(f"\nSUMMARY: Direct={n_a}/{len(EDGES)} | 2-hop={n_b}/{len(twohop)} | Isolation={n_c}/{len(iso)}")
