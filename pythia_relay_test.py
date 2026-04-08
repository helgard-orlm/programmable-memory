"""
Pythia-410M: Full relay test (no expansion, using existing neurons)

Test the complete chain on Pythia WITHOUT expansion:
  1. Bypass: direct facts
  2. Old-dims relay at L17: detect entity → write to unused FFN neurons  
  3. Read from those neurons at L21: output property

Since we can't easily expand Pythia, use EXISTING unused FFN neurons
for concept storage (neurons that are near-zero for our prompts).
"""
import torch, torch.nn as nn, torch.nn.functional as F, time, os
from transformers import AutoModelForCausalLM, AutoTokenizer

OD = 1024; OI = 4096; N_LAYERS = 24; N_HEADS = 16; HEAD_DIM = 64

model_name = "EleutherAI/pythia-410m"
tok = AutoTokenizer.from_pretrained(model_name)

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_prob(m, prompt, target):
    tid = tok.encode(target, add_special_tokens=False)
    # Try with space
    tid_sp = tok.encode(" " + target, add_special_tokens=False)
    # Use whichever gives single token
    for t in [tid_sp, tid]:
        if len(t) == 1:
            tid_final = t[0]; break
    else:
        tid_final = tid_sp[0]  # first subtoken
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(m(ids).logits[0, -1], -1)[tid_final].item()

# Single-token targets for Pythia
# Let's find which animal words are single tokens
print("Token check:")
for w in ["fur", "warm", "feathers", "fly", "scales", "swim", "cat", "dog", "bird", "fish",
          "mammal", "cold", "parrot", "wolf", "lion", "eagle", "shark"]:
    for prefix in [" ", ""]:
        tids = tok.encode(prefix + w, add_special_tokens=False)
        if len(tids) == 1:
            print(f"  '{prefix}{w}' → {tids[0]} ✓")
            break
    else:
        print(f"  '{w}' → {tok.encode(' '+w, add_special_tokens=False)} (multi-token)")

print("\n" + "=" * 60)
print("Pythia-410M: Bypass + Relay Test (no expansion)")
print("=" * 60)

print("\nLoading model...")
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

CTRLS = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
]

# Entity-specific controls
ENTITY_CTRLS = ["A cat has", "A dog has", "A parrot has", "A fish has",
                "A table has", "A car has", "A rock has"]

def get_ffn_input(model, prompt, layer_idx):
    """Get post_attention_layernorm output (FFN input) at last position."""
    layer = model.gpt_neox.layers[layer_idx]
    captured = {}
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    hk = layer.post_attention_layernorm.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): model(ids)
    hk.remove()
    return captured['out'][0, -1]

def compute_key(model, prompt, layer_idx, extra_ctrls=None):
    h = get_ffn_input(model, prompt, layer_idx)
    ctrls = []
    all_ctrl_prompts = CTRLS + (extra_ctrls or [])
    for cp in all_ctrl_prompts:
        if cp == prompt: continue
        ctrls.append(get_ffn_input(model, cp, layer_idx))
    cm = torch.stack(ctrls).mean(0)
    key = h - cm; key = key / (key.norm() + 1e-8)
    ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
    mc = max(cs); margin = ts - mc
    for _ in range(10):
        if margin >= 0.3: break
        w = ctrls[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    return key, threshold, margin

def insert_bypass(model, prompt, target_token_id, fact_idx, layer_idx=23):
    """Insert bypass fact. target_token_id is already resolved."""
    layer = model.gpt_neox.layers[layer_idx]
    h = get_ffn_input(model, prompt, layer_idx)
    ctrls = [get_ffn_input(model, cp, layer_idx) for cp in CTRLS]
    cm = torch.stack(ctrls).mean(0)
    key = h - cm; key = key / (key.norm() + 1e-8)
    ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
    mc = max(cs); margin = ts - mc
    for _ in range(5):
        if margin >= 0.5: break
        w = ctrls[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    NP = 24; ns = fact_idx * NP; ne = ns + NP
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.embed_out.weight[target_token_id].clone()
    val = 15.0 * te / (NP * max(ea, 0.01))
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.dense_h_to_4h.weight[ni, :] = key * scale
            layer.mlp.dense_h_to_4h.bias[ni] = -threshold * scale
            layer.mlp.dense_4h_to_h.weight[:, ni] = val
    return margin

# ── Find single-token targets ──
# For Pythia: use single-token words
targets = {}
for w in ["fur", "warm", "feathers", "fly", "scales", "swim"]:
    tids = tok.encode(" " + w, add_special_tokens=False)
    if len(tids) == 1:
        targets[w] = tids[0]
    else:
        tids2 = tok.encode(w, add_special_tokens=False)
        if len(tids2) == 1:
            targets[w] = tids2[0]
        else:
            targets[w] = tids[0]  # first subtoken

print(f"\nTargets: {targets}")

# ── Insert bypass facts ──
print("\n── Bypass facts (L23) ──\n")

# Category is-a: use single-token categories
cat_tid = tok.encode(" animal", add_special_tokens=False)[0]  # mammal is multi-token
bird_tid = tok.encode(" bird", add_special_tokens=False)[0]
fish_tid = tok.encode(" fish", add_special_tokens=False)[0]

bypass_facts = [
    ("A cat is a kind of", cat_tid, " animal", 0),
    ("A dog is a kind of", cat_tid, " animal", 1),
    ("A parrot is a kind of", bird_tid, " bird", 2),
    ("A fish is a kind of", fish_tid, " fish", 3),
    ("Mammals have", targets["fur"], " fur", 4),
    ("Birds have", targets["feathers"], " feathers", 5),
    ("Birds can", targets["fly"], " fly", 6),
    ("Fish have", targets["scales"], " scales", 7),
]

for prompt, tid, tname, fi in bypass_facts:
    margin = insert_bypass(model, prompt, tid, fi)
    preds = get_pred(model, prompt, k=3)
    print(f"    m={margin:.1f} {prompt} → {preds[:3]}")

# ── Old→New relay at L17 (using high-index FFN neurons as "new dims") ──
print("\n── Entity relay at L17 (Old→Old, using high neurons as concept store) ──\n")

# Since we can't expand, use neurons 3800-4095 as "concept channels"
# These are normally near-zero for most inputs
CONCEPT_BASE = 3800
CONCEPT_SIZE = 8
RELAY_N = 12

# Concept IDs in "borrowed" neurons
MAMMAL_OFFSET = 0  # neurons 3800-3807
BIRD_OFFSET = 8    # neurons 3808-3815
FISH_OFFSET = 16   # neurons 3816-3823

ENTITY_RELAYS = [
    ("A cat has", MAMMAL_OFFSET, 0),
    ("A cat is", MAMMAL_OFFSET, 1),
    ("A dog has", MAMMAL_OFFSET, 2),
    ("A dog is", MAMMAL_OFFSET, 3),
    ("A parrot has", BIRD_OFFSET, 4),
    ("A parrot can", BIRD_OFFSET, 5),
    ("A fish has", FISH_OFFSET, 6),
    ("A fish can", FISH_OFFSET, 7),
]

with torch.no_grad():
    layer17 = model.gpt_neox.layers[17]
    for prompt, concept_offset, ri in ENTITY_RELAYS:
        key, threshold, margin = compute_key(model, prompt, 17, ENTITY_CTRLS)
        scale = 4.0 / max(margin, 0.1)
        ns = 3500 + ri * RELAY_N; ne = ns + RELAY_N
        for ni in range(ns, ne):
            layer17.mlp.dense_h_to_4h.weight[ni, :] = key * scale
            layer17.mlp.dense_h_to_4h.bias[ni] = -threshold * scale
        # dense_4h_to_h is (OD, OI) — write to specific HIDDEN dims
        # Use last 24 hidden dims (1000-1023) as "concept channel"
        HIDDEN_CONCEPT_BASE = 1000 + concept_offset
        for ni in range(ns, ne):
            for d in range(CONCEPT_SIZE):
                hd = HIDDEN_CONCEPT_BASE + d
                if hd < OD:
                    layer17.mlp.dense_4h_to_h.weight[hd, ni] = 15.0 / RELAY_N
        
        print(f"    L17: '{prompt}' → hidden[{HIDDEN_CONCEPT_BASE}:{HIDDEN_CONCEPT_BASE+CONCEPT_SIZE}] (m={margin:.2f})")

# ── Output relay at L21 (read concept from hidden dims → output property) ──
print("\n── Output relay at L21 ──\n")

PROP_RELAYS = [
    (MAMMAL_OFFSET, "fur", 0),
    (BIRD_OFFSET, "feathers", 1),
    (BIRD_OFFSET, "fly", 2),
    (FISH_OFFSET, "scales", 3),
]

with torch.no_grad():
    layer21 = model.gpt_neox.layers[21]
    for concept_offset, target_word, ri in PROP_RELAYS:
        te = model.embed_out.weight[targets[target_word]].clone()
        td = te / (te.norm() + 1e-8)
        HIDDEN_CONCEPT_BASE = 1000 + concept_offset
        ns = 3700 + ri * RELAY_N; ne = ns + RELAY_N
        for ni in range(ns, ne):
            for d in range(CONCEPT_SIZE):
                hd = HIDDEN_CONCEPT_BASE + d
                if hd < OD:
                    layer21.mlp.dense_h_to_4h.weight[ni, hd] += 8.0 / CONCEPT_SIZE
            layer21.mlp.dense_h_to_4h.bias[ni] = -8.0 * 0.4
        for ni in range(ns, ne):
            layer21.mlp.dense_4h_to_h.weight[:, ni] += td * 12.0 / RELAY_N
        print(f"    L21: concept[{HIDDEN_CONCEPT_BASE}] → '{target_word}'")

    # Reinforce at L22
    layer22 = model.gpt_neox.layers[22]
    for concept_offset, target_word, ri in PROP_RELAYS:
        te = model.embed_out.weight[targets[target_word]].clone()
        td = te / (te.norm() + 1e-8)
        HIDDEN_CONCEPT_BASE = 1000 + concept_offset
        ns = 3750 + ri * RELAY_N; ne = ns + RELAY_N
        for ni in range(ns, ne):
            for d in range(CONCEPT_SIZE):
                hd = HIDDEN_CONCEPT_BASE + d
                if hd < OD:
                    layer22.mlp.dense_h_to_4h.weight[ni, hd] += 8.0 / CONCEPT_SIZE
            layer22.mlp.dense_h_to_4h.bias[ni] = -8.0 * 0.4
        for ni in range(ns, ne):
            layer22.mlp.dense_4h_to_h.weight[:, ni] += td * 12.0 / RELAY_N

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("TWO-HOP TEST (Pythia-410M)")
print(f"{'='*60}\n")

twohop = [
    ("A cat has", "fur", "cat→mammal→fur"),
    ("A dog has", "fur", "dog→mammal→fur"),
    ("A parrot has", "feathers", "parrot→bird→feathers"),
    ("A parrot can", "fly", "parrot→bird→fly"),
    ("A fish has", "scales", "fish→cold→scales"),
]

n_hit = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target in x[0].strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"    {'✓' if hit else '✗'} P({target})={p:>5.1%} [{chain}] → {preds[:5]}")

print(f"\n  ★ PYTHIA TWO-HOP: {n_hit}/{len(twohop)} ★")

# Isolation
print(f"\n── Isolation ──\n")
iso = [("A cat has", "feathers"), ("A cat has", "scales"),
       ("A parrot has", "fur"), ("A fish has", "fur"),
       ("A table has", "fur")]
n_iso = 0
for prompt, bad in iso:
    p = get_prob(model, prompt, bad)
    ok = p < 0.05; n_iso += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Isolation: {n_iso}/{len(iso)}")

print(f"\n  Controls:")
for p in ["The president is", "She walked into"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")
