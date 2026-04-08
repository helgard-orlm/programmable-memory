"""
v34 — MLN_v2 Simplified Knowledge: embedding tags + bypass only

Hypothesis: with MLN_v2 passthrough, entity tags survive from embedding to L23.
No relay needed. Just:
1. Tag "cat" embedding with concept_mammal in new dims
2. Bypass FFN at L23 reads new dims → outputs "fur"/"warm"

v33 showed tags survive at their OWN position (pos 0 for "3").
For knowledge: "A cat has" — "cat" is at pos 1 (or 2 with "A").
The LAST position ("has") needs the tag.

KEY INSIGHT: we don't need attention to copy tags!
The bypass FFN at L23 uses Fisher LDA on OLD dims (proven).
The new dims are BONUS — they help with selectivity.
The OLD dims already carry entity info to last position via model's own attention.

So: tag entities in embeddings (new dims) + use Fisher LDA on old dims (L23 bypass)
  + NEW: also read new dims at positions WHERE they exist (not last position)

Wait — FFN only sees its own position. So bypass at L23 on last position 
CAN'T read new dims from position 1.

BUT: what if we put the bypass at L23 AND read from new dims on EACH position?
No — we need the output at the LAST position.

ACTUAL APPROACH: use the model's OWN attention to aggregate entity info.
The old-dims hidden state at last position already contains "cat" info.
Fisher LDA works on this (proven: margin 3.82).

The new dims DON'T need to reach last position for BYPASS.
They need to reach last position for RELAY (category→property).

So the simplified architecture is:
  - Embedding tags for concept routing (new dims)
  - L17 FFN reads BOTH old dims (Fisher LDA for entity detection)
    AND new dims AT THE ENTITY'S POSITION... 
  
  No wait. FFN sees ONE position. At L17, the FFN processes each position independently.
  At position 1 ("cat"), it sees the tag. At position 3 ("has"), it doesn't.

REAL SIMPLIFICATION: skip relay, use ONLY bypass with entity-specific controls.
The v26 relay was needed because Fisher LDA on old dims couldn't distinguish
cat from dog WELL ENOUGH. Entity-specific controls fixed this (margin 0.43→3.87).

With entity-specific controls, we DON'T NEED new dims at all for 2-hop!
v26 proved: Old→New→Old relay works. But the "Old→New" part was to improve selectivity.
With good enough controls, Old→Old (pure bypass) might work for 2-hop too.

Let me test: can bypass-only (no relay, no new dims) achieve 2-hop
with entity-specific controls?

Actually... v26 TWO-HOP works via:
  1. L17 detects "cat" → writes concept_mammal to new dims
  2. L21 reads concept_mammal → outputs "fur"

Without relay, we'd need L23 to detect "A cat has" AND output "fur".
But "A cat has" bypass already works for outputting "mammal" (is-a fact).
Can we also make it output "fur"? No — one bypass = one output token.

So for 2-hop we NEED the relay. The question is: can MLN_v2 simplify the relay?

With MLN_v2: entity tag at pos 1 survives to L17.
At L17, FFN processes pos 1 and sees the tag.
FFN at pos 1 writes concept_mammal to new dims of pos 1's residual.
This propagates forward to pos 3 via... attention!
But attention doesn't copy new dims (proven in v33b).

UNLESS: we wire attention to copy. Which failed.

CONCLUSION: MLN_v2 helps tags survive at their OWN position.
But 2-hop needs tag at LAST position. Need attention copy OR different approach.

DIFFERENT APPROACH: bypass at L17 on ENTITY POSITION, not last position.
FFN at L17, position 1 ("cat"): sees cat tag → writes to new dims.
These new dims survive (MLN_v2) to L23.
At L23, position 1 still has concept_mammal in new dims.
But we need output at position 3 (last), not position 1.

The OUTPUT needs to be at last position. Only last position generates the next token.

So we're stuck: entity info is at pos 1, output must be at last pos.
ONLY attention can bridge positions. And new-dim attention doesn't work yet.

FINAL INSIGHT: MLN_v2 doesn't help with 2-hop reasoning AT ALL.
It helps with tag survival but the bottleneck is position bridging,
which requires attention — and attention for new dims is broken.

v26 relay works because Fisher LDA on OLD dims bridges positions
(model's own attention already moves entity info to last pos in old dims).
New dims are written FRESH at the relay layer BECAUSE they can't bridge.

MLN_v2 value: potential future use when we solve attention for new dims.
For NOW: v26 architecture remains optimal.

Let me just verify this conclusively: does MLN_v2 + v26 relay improve anything?
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, time
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280; ND_NEW = 256
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CONCEPT_DIM = 8; RELAY_NEURONS = 12

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

class MLN_v2(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight_old = nn.Parameter(w.clone())
        self.bias_old = nn.Parameter(b.clone())
    def forward(self, x):
        old = x[..., :self.ad]
        new = x[..., self.ad:]
        m = old.mean(-1, keepdim=True)
        v = old.var(-1, keepdim=True, unbiased=False)
        old_normed = self.weight_old * (old - m) / torch.sqrt(v + self.eps) + self.bias_old
        return torch.cat([old_normed, new], dim=-1)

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
        m.transformer.h[li].ln_1 = MLN_v2(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN_v2(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN_v2(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig; m.load_state_dict(sd, strict=False)
    return m

def get_pred(m, prompt, k=5):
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

CONCEPTS = {'cat':0,'dog':1,'parrot':2,'mammal':3,'bird':4,'cold_blooded':5,
            'warm':6,'fur':7,'feathers':8,'flies':9,'scales':10,'swims':11}

GENERIC_CTRLS = ["The president of the United States is","I went to the store and bought",
    "She walked into the room and","The weather today is",
    "He said that the problem was","The largest planet is",
    "I think the answer is","Once upon a time there was a"]
ALL_ENTITY_CTRLS = ["A cat has","A dog has","A parrot has","A fish has",
                     "A table has","A car has","A rock has"]

def compute_key(model, prompt, layer_idx):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(module, inp, out): captured['out'] = out.detach().clone()
    ids = tok.encode(prompt, return_tensors="pt")
    hk = layer.ln_2.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    h = captured['out'][0, -1, :OD]
    ctrls = []
    for cp in GENERIC_CTRLS + [c for c in ALL_ENTITY_CTRLS if c != prompt]:
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrls.append(captured['out'][0, -1, :OD].clone())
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

def insert_bypass(model, prompt, target_word, fact_idx):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    layer = model.transformer.h[23]
    captured = {}
    def hook(module, inp, out): captured['inp'] = inp[0].detach().clone()
    h = layer.mlp.c_fc.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    ht = captured['inp'][0, -1, :OD]
    cvs = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        h2.remove()
        cvs.append(captured['inp'][0, -1, :OD].clone())
    cm = torch.stack(cvs).mean(0)
    key = ht - cm; key = key / (key.norm() + 1e-8)
    ts = (ht @ key).item(); cs = [(c @ key).item() for c in cvs]
    mc = max(cs); margin = ts - mc
    for _ in range(5):
        if margin >= 0.5: break
        w = cvs[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (ht @ key).item(); cs = [(c @ key).item() for c in cvs]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    NP = 24; ns = OI + fact_idx * NP; ne = ns + NP
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    val = 15.0 * te / (NP * max(ea, 0.01))
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.c_fc.weight[:OD, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
            layer.mlp.c_proj.weight[ni, :OD] = val
    return margin

# ════════════════════════════════════════
print("=" * 60)
print("v34 — MLN_v2 + v26 relay (does passthrough help?)")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded (MLN_v2)\n")

# Sanity
print("── Sanity ──")
for p in ["The capital of France is", "Once upon a time"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")

# Insert facts + relay (same as v26 but with MLN_v2)
print("\n── Insert facts ──\n")
EDGES = [
    ("A cat is a type of","mammal",0), ("A dog is a type of","mammal",1),
    ("A parrot is a type of","bird",2), ("A fish is","cold",3),
    ("Mammals are","warm",4), ("Mammals have","fur",5),
    ("Birds have","feathers",6), ("Birds can","fly",7),
    ("Fish have","scales",8), ("Fish can","swim",9),
]
for prompt, target, fi in EDGES:
    m = insert_bypass(model, prompt, target, fi)
    print(f"    [{fi}] m={m:.2f} {prompt} → {target}")

print("\n── Entity relay (L17) ──\n")
RELAYS = [
    ("A cat has","cat","mammal",0), ("A cat is","cat","mammal",1),
    ("A dog has","dog","mammal",2), ("A dog is","dog","mammal",3),
    ("A parrot has","parrot","bird",4), ("A parrot can","parrot","bird",5),
    ("A fish has","fish","cold_blooded",6), ("A fish can","fish","cold_blooded",7),
]

with torch.no_grad():
    layer17 = model.transformer.h[17]
    for prompt, entity, category, ri in RELAYS:
        key, threshold, margin = compute_key(model, prompt, 17)
        cat_id = CONCEPTS[category]
        ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        scale = 4.0 / max(margin, 0.1)
        for ni in range(ns, ne):
            layer17.mlp.c_fc.weight[:OD, ni] = key * scale
            layer17.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer17.mlp.c_proj.weight[ni, OD + cat_id * CONCEPT_DIM + d] = 15.0 / RELAY_NEURONS
        print(f"    {prompt} → {category} (m={margin:.2f})")

print("\n── Output relay (L21-22) ──\n")
PROPS = [('mammal','warm',0),('mammal','fur',1),('bird','feathers',2),
         ('bird','fly',3),('cold_blooded','scales',4),('cold_blooded','swim',5)]

with torch.no_grad():
    for li in [21, 22]:
        layer = model.transformer.h[li]
        base = OI + 500 + (li - 21) * 200
        for cat, word, ri in PROPS:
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
                layer.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS

# Head shuffling
with torch.no_grad():
    for li in [18,19,20,21]:
        W = model.transformer.h[li].attn.c_attn.weight
        for head in range(N_HEADS):
            hs = head * HEAD_DIM
            for ld, gd in enumerate(list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]):
                src = OD + gd
                W[src, hs+ld] += 2.0; W[src, ND+hs+ld] += 2.0; W[src, 2*ND+hs+ld] += 2.0

# ═══ TEST ═══
print(f"\n{'='*60}")
print("TEST — MLN_v2 + v26 relay")
print(f"{'='*60}\n")

# Diagnostic: new dims energy at L17 output
print("── New dims energy (concept signal from relay) ──\n")
for p in ["A cat has","A dog has","A parrot has","A fish has","A table has"]:
    ids = tok.encode(p, return_tensors="pt")
    captured = {}
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured['h'] = h.detach().clone()
    hk = model.transformer.h[17].register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    h = captured['h'][0, -1, OD:]
    mammal = h[CONCEPTS['mammal']*CONCEPT_DIM:(CONCEPTS['mammal']+1)*CONCEPT_DIM].norm().item()
    bird = h[CONCEPTS['bird']*CONCEPT_DIM:(CONCEPTS['bird']+1)*CONCEPT_DIM].norm().item()
    cold = h[CONCEPTS['cold_blooded']*CONCEPT_DIM:(CONCEPTS['cold_blooded']+1)*CONCEPT_DIM].norm().item()
    print(f"    {p:<20} mammal={mammal:.1f} bird={bird:.1f} cold={cold:.1f}")

# Check if concept survives to L21 (with MLN_v2 it should!)
print(f"\n── Concept survival to L21 (MLN_v2 passthrough) ──\n")
for p in ["A cat has","A parrot has","A fish has","A table has"]:
    ids = tok.encode(p, return_tensors="pt")
    hk = model.transformer.h[21].register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    h = captured['h'][0, -1, OD:]
    mammal = h[CONCEPTS['mammal']*CONCEPT_DIM:(CONCEPTS['mammal']+1)*CONCEPT_DIM].norm().item()
    bird = h[CONCEPTS['bird']*CONCEPT_DIM:(CONCEPTS['bird']+1)*CONCEPT_DIM].norm().item()
    cold = h[CONCEPTS['cold_blooded']*CONCEPT_DIM:(CONCEPTS['cold_blooded']+1)*CONCEPT_DIM].norm().item()
    print(f"    {p:<20} mammal={mammal:.1f} bird={bird:.1f} cold={cold:.1f}")

# Two-hop
print(f"\n── Two-hop ──\n")
twohop = [
    ("A cat has","fur","cat→mammal→fur"), ("A cat is","warm","cat→mammal→warm"),
    ("A dog has","fur","dog→mammal→fur"), ("A dog is","warm","dog→mammal→warm"),
    ("A parrot has","feathers","parrot→bird→feathers"), ("A parrot can","fly","parrot→bird→fly"),
    ("A fish has","scales","fish→cold→scales"), ("A fish can","swim","fish→cold→swim"),
]
n = 0
for prompt, target, chain in twohop:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain}] → {preds[:3]}")
print(f"\n  ★ TWO-HOP: {n}/{len(twohop)} ★")

# Isolation
print(f"\n── Isolation ──\n")
iso = [("A cat has","feathers"),("A parrot has","fur"),("A fish has","fur"),("A table has","fur")]
ni = 0
for prompt, bad in iso:
    p = get_prob(model, prompt, bad); ok = p < 0.05; ni += ok
    print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} {prompt}")
print(f"  Isolation: {ni}/{len(iso)}")
