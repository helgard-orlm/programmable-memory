"""
Manual test: basic mechanics on GPT-2 Large
1. Load expanded model ✓ (sanity done)
2. One bypass fact: "A cat is a type of" → mammal
3. One relay: cat → mammal concept in new dims
4. One output relay: mammal concept → fur
5. Test two-hop: "A cat has" → fur?
"""
import torch, torch.nn as nn, torch.nn.functional as F, time
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
import os

OD = 1280; ND = 1536; ND_NEW = 256
OI = 5120; NI = 6144
N_HEADS = 24; HEAD_DIM = 64; N_LAYERS = 36
CONCEPT_DIM = 8; NEURONS_PER_FACT = 24; RELAY_NEURONS = 12

tok = GPT2Tokenizer.from_pretrained("gpt2-large")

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

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2large.pt")

def load_model():
    t0 = time.time()
    data = torch.load(CACHE, weights_only=True)
    sd = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=N_LAYERS, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-large")
    for li in range(N_LAYERS):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig; m.load_state_dict(sd)
    print(f"  Loaded in {time.time()-t0:.1f}s")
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
print("GPT-2 Large: Manual Smoke Test")
print("=" * 60)

model = load_model(); model.eval()

# ── Test 0: Baseline predictions ──
print("\n── Test 0: Baseline ──\n")
for p in ["A cat is a type of", "A cat has", "Mammals are", "The capital of France is"]:
    preds = get_pred(model, p)
    print(f"    {p} → {preds[:5]}")

# ── Test 1: One bypass fact ──
print("\n── Test 1: Bypass fact at L35 ──\n")

BYPASS_LAYER = 35
prompt = "A cat is a type of"
target = "mammal"

tid = tok.encode(" " + target, add_special_tokens=False)[0]
ids = tok.encode(prompt, return_tensors="pt")
layer = model.transformer.h[BYPASS_LAYER]

captured = {}
def hook_in(module, inp, out): captured['inp'] = inp[0].detach().clone()
h = layer.mlp.c_fc.register_forward_hook(hook_in)
with torch.no_grad(): model(ids)
h.remove()
h_target = captured['inp'][0, -1, :OD]

ctrl_vecs = []
for cp in CTRLS:
    cids = tok.encode(cp, return_tensors="pt")
    h2 = layer.mlp.c_fc.register_forward_hook(hook_in)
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

print(f"  Fisher LDA margin: {margin:.2f} (target score: {ts:.2f}, max ctrl: {mc:.2f})")

threshold = (ts + mc) / 2
ns = OI; ne = ns + NEURONS_PER_FACT
scale = 3.0 / max(margin, 0.1)
ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
te = model.lm_head.weight[tid, :OD].clone()
val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))

with torch.no_grad():
    for ni in range(ns, ne):
        layer.mlp.c_fc.weight[:OD, ni] = key * scale
        layer.mlp.c_fc.bias[ni] = -threshold * scale
        layer.mlp.c_proj.weight[ni, :OD] = val

preds = get_pred(model, prompt)
p_target = get_prob(model, prompt, target)
print(f"  After bypass: P(mammal)={p_target:.1%}")
print(f"  {prompt} → {preds[:5]}")

# Control check
for cp in ["The president is", "Dogs are"]:
    print(f"  Control: {cp} → {get_pred(model, cp, k=3)}")

# ── Test 2: Relay at L25 (entity→concept in new dims) ──
print("\n── Test 2: Relay at L25 (A cat has → mammal concept) ──\n")

RELAY_LAYER = 25
entity_prompt = "A cat has"

# Fisher LDA at L25 with entity-specific controls
layer25 = model.transformer.h[RELAY_LAYER]
captured2 = {}
def hook25(module, inp, out): captured2['out'] = out.detach().clone()

ids = tok.encode(entity_prompt, return_tensors="pt")
hk = layer25.ln_2.register_forward_hook(hook25)
with torch.no_grad(): model(ids)
hk.remove()
h_entity = captured2['out'][0, -1, :OD]

# Controls: generic + other entities
ctrl_vecs2 = []
for cp in CTRLS + ["A dog has", "A parrot has", "A fish has", "A table has", "A car has"]:
    cids = tok.encode(cp, return_tensors="pt")
    hk = layer25.ln_2.register_forward_hook(hook25)
    with torch.no_grad(): model(cids)
    hk.remove()
    ctrl_vecs2.append(captured2['out'][0, -1, :OD].clone())

ctrl_mean2 = torch.stack(ctrl_vecs2).mean(0)
key2 = h_entity - ctrl_mean2; key2 = key2 / (key2.norm() + 1e-8)
ts2 = (h_entity @ key2).item()
cs2 = [(cv @ key2).item() for cv in ctrl_vecs2]
mc2 = max(cs2); margin2 = ts2 - mc2

for _ in range(10):
    if margin2 >= 0.3: break
    w = ctrl_vecs2[cs2.index(max(cs2))]
    p = (key2 @ w) / (w @ w + 1e-8)
    key2 = key2 - p * w; key2 = key2 / (key2.norm() + 1e-8)
    ts2 = (h_entity @ key2).item()
    cs2 = [(cv @ key2).item() for cv in ctrl_vecs2]
    mc2 = max(cs2); margin2 = ts2 - mc2

print(f"  Relay key margin: {margin2:.2f}")

# Write relay: OLD dims → NEW dims (mammal concept = id 0)
threshold2 = (ts2 + mc2) / 2
scale2 = 4.0 / max(margin2, 0.1)
MAMMAL_CID = 0

ns2 = OI + 200; ne2 = ns2 + RELAY_NEURONS
with torch.no_grad():
    for ni in range(ns2, ne2):
        layer25.mlp.c_fc.weight[:OD, ni] = key2 * scale2
        layer25.mlp.c_fc.bias[ni] = -threshold2 * scale2
    for ni in range(ns2, ne2):
        for d in range(CONCEPT_DIM):
            layer25.mlp.c_proj.weight[ni, OD + MAMMAL_CID * CONCEPT_DIM + d] = 15.0 / RELAY_NEURONS

# Check new dims energy after relay
ids_test = tok.encode("A cat has", return_tensors="pt")
captured3 = {}
def hook_post(module, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    captured3['h'] = h.detach().clone()
hk = model.transformer.h[RELAY_LAYER].register_forward_hook(hook_post)
with torch.no_grad(): model(ids_test)
hk.remove()
h_post = captured3['h'][0, -1]
new_norm = h_post[OD:].norm().item()
mammal_activation = h_post[OD:OD+CONCEPT_DIM].norm().item()
print(f"  New dims energy after L25: {new_norm:.1f}")
print(f"  Mammal concept activation: {mammal_activation:.1f}")

# Compare with "A table has"
ids_ctrl = tok.encode("A table has", return_tensors="pt")
hk = model.transformer.h[RELAY_LAYER].register_forward_hook(hook_post)
with torch.no_grad(): model(ids_ctrl)
hk.remove()
ctrl_new = captured3['h'][0, -1, OD:].norm().item()
ctrl_mammal = captured3['h'][0, -1, OD:OD+CONCEPT_DIM].norm().item()
print(f"  Table new dims: {ctrl_new:.1f}, mammal: {ctrl_mammal:.1f}")

# ── Test 3: Output relay at L31 (mammal concept → fur) ──
print("\n── Test 3: Output relay at L31 (mammal → fur) ──\n")

fur_tid = tok.encode(" fur", add_special_tokens=False)[0]
fur_emb = model.lm_head.weight[fur_tid, :OD].clone()
fur_dir = fur_emb / (fur_emb.norm() + 1e-8)

OUTPUT_LAYER = 31
layer31 = model.transformer.h[OUTPUT_LAYER]
ns3 = OI + 500; ne3 = ns3 + RELAY_NEURONS
with torch.no_grad():
    for ni in range(ns3, ne3):
        for d in range(CONCEPT_DIM):
            layer31.mlp.c_fc.weight[OD + MAMMAL_CID * CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
        layer31.mlp.c_fc.bias[ni] = -8.0 * 0.4
    for ni in range(ns3, ne3):
        layer31.mlp.c_proj.weight[ni, :OD] += fur_dir * 12.0 / RELAY_NEURONS

# Also at L33
layer33 = model.transformer.h[33]
ns4 = OI + 600; ne4 = ns4 + RELAY_NEURONS
with torch.no_grad():
    for ni in range(ns4, ne4):
        for d in range(CONCEPT_DIM):
            layer33.mlp.c_fc.weight[OD + MAMMAL_CID * CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
        layer33.mlp.c_fc.bias[ni] = -8.0 * 0.4
    for ni in range(ns4, ne4):
        layer33.mlp.c_proj.weight[ni, :OD] += fur_dir * 12.0 / RELAY_NEURONS

print("  Output relay wired (L31 + L33)")

# ── THE TEST ──
print(f"\n{'='*60}")
print("★ TWO-HOP TEST ★")
print(f"{'='*60}\n")

p_fur = get_prob(model, "A cat has", "fur")
preds = get_pred(model, "A cat has")
print(f"  'A cat has' → {preds[:5]}")
print(f"  P(fur) = {p_fur:.1%}")

hit = any("fur" in x[0].lower().strip() for x in preds[:3])
print(f"\n  {'★ TWO-HOP WORKS ON LARGE! ★' if hit else '✗ Not in top-3'}")

# Controls
print(f"\n── Controls ──\n")
for p in ["A table has", "A car has", "The president is"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")
    if "fur" in str(get_pred(model, p, k=3)):
        print(f"      ⚠ LEAK detected!")

print(f"\n  P(fur) for 'A table has': {get_prob(model, 'A table has', 'fur'):.1%}")
print(f"  P(fur) for 'A car has':   {get_prob(model, 'A car has', 'fur'):.1%}")
