"""
Cross-architecture: TinyLlama-1.1B (LlamaForCausalLM)

Key differences from GPT-2:
- LlamaForCausalLM architecture
- RoPE (Rotary Position Embeddings)
- GQA (Grouped Query Attention) — fewer KV heads than Q heads
- RMSNorm instead of LayerNorm
- SwiGLU activation instead of GELU
- gate_proj + up_proj + down_proj instead of c_fc + c_proj

If bypass + relay works here → method is truly universal.
"""
import torch, torch.nn as nn, torch.nn.functional as F, time
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("=" * 60)
print("Cross-Architecture: TinyLlama-1.1B")
print("=" * 60)

print(f"\nLoading {model_name}...")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
model.eval()
cfg = model.config
print(f"  Loaded in {time.time()-t0:.1f}s")

print(f"\n  Architecture: {type(model).__name__}")
print(f"  hidden_size: {cfg.hidden_size}")
print(f"  num_hidden_layers: {cfg.num_hidden_layers}")
print(f"  num_attention_heads: {cfg.num_attention_heads}")
print(f"  num_key_value_heads: {cfg.num_key_value_heads}")
print(f"  intermediate_size: {cfg.intermediate_size}")
print(f"  head_dim: {cfg.hidden_size // cfg.num_attention_heads}")
print(f"  vocab_size: {cfg.vocab_size}")

OD = cfg.hidden_size  # 2048
N_LAYERS = cfg.num_hidden_layers  # 22
N_HEADS = cfg.num_attention_heads  # 32
N_KV_HEADS = cfg.num_key_value_heads  # 4 (GQA!)
HEAD_DIM = OD // N_HEADS  # 64
OI = cfg.intermediate_size  # 5632

# Layer structure
layer0 = model.model.layers[0]
print(f"\n  Layer structure:")
for name, mod in layer0.named_children():
    print(f"    {name}: {type(mod).__name__}")
    if hasattr(mod, 'named_children'):
        for n2, m2 in mod.named_children():
            shape = f" {tuple(m2.weight.shape)}" if hasattr(m2, 'weight') else ""
            print(f"      {n2}: {type(m2).__name__}{shape}")

# FFN: gate_proj (OI, OD), up_proj (OI, OD), down_proj (OD, OI)
# SwiGLU: output = down_proj(gate_proj(x) * silu * up_proj(x))
mlp = layer0.mlp
print(f"\n  FFN (SwiGLU):")
print(f"    gate_proj: {tuple(mlp.gate_proj.weight.shape)}")
print(f"    up_proj:   {tuple(mlp.up_proj.weight.shape)}")
print(f"    down_proj: {tuple(mlp.down_proj.weight.shape)}")

# ── Baseline ──
print(f"\n── Baseline predictions ──\n")

def predict(prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = model(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_prob(prompt, target):
    tids = tok.encode(target, add_special_tokens=False)
    tid = tids[-1]  # last subtoken
    # Also try with space
    tids_sp = tok.encode(" " + target, add_special_tokens=False)
    if len(tids_sp) == 1: tid = tids_sp[0]
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(model(ids).logits[0, -1], -1)[tid].item()

for p in ["A cat is a type of", "Mammals are", "The capital of France is", "A cat has"]:
    preds = predict(p)
    print(f"    {p} → {preds[:5]}")

# ── Bypass test on SwiGLU ──
print(f"\n── Bypass test (SwiGLU FFN at L{N_LAYERS-1}) ──\n")

# SwiGLU: out = down_proj(silu(gate_proj(x)) * up_proj(x))
# To bypass: we need gate_proj AND up_proj to activate together
# Strategy: write key into BOTH gate_proj and up_proj for target neurons
# down_proj maps back to hidden dims (like c_proj in GPT-2)

BYPASS_LAYER = N_LAYERS - 1  # last layer
layer_bp = model.model.layers[BYPASS_LAYER]

# Get hidden state before FFN
# In Llama: post_attention_layernorm feeds into mlp
prompt = "A cat is a type of"
target = "mammal"

# Find target token
target_tids = tok.encode(" " + target, add_special_tokens=False)
print(f"  Target: '{target}' → tokens {target_tids}")
# mammal might be multi-token in llama tokenizer
if len(target_tids) == 1:
    tid = target_tids[0]
else:
    # Try without space
    target_tids2 = tok.encode(target, add_special_tokens=False)
    if len(target_tids2) == 1:
        tid = target_tids2[0]
    else:
        tid = target_tids[0]  # first subtoken
        print(f"  WARNING: multi-token target, using first: {tid} = '{tok.decode(tid)}'")

ids = tok.encode(prompt, return_tensors="pt")
captured = {}
def hook_pre(module, inp, out):
    captured['pre'] = out.detach().clone()

hk = layer_bp.post_attention_layernorm.register_forward_hook(hook_pre)
with torch.no_grad(): model(ids)
hk.remove()
h_target = captured['pre'][0, -1]
print(f"  h_target: shape={h_target.shape}, norm={h_target.norm():.2f}")

# Controls
CTRLS = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
]
ctrl_vecs = []
for cp in CTRLS:
    cids = tok.encode(cp, return_tensors="pt")
    hk = layer_bp.post_attention_layernorm.register_forward_hook(hook_pre)
    with torch.no_grad(): model(cids)
    hk.remove()
    ctrl_vecs.append(captured['pre'][0, -1].clone())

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

print(f"  Fisher LDA margin: {margin:.2f}")

# SwiGLU bypass: write into gate_proj AND up_proj
threshold = (ts + mc) / 2
NP = 24; ns = 0; ne = NP
scale = 3.0 / max(margin, 0.1)
ea_val = torch.nn.functional.silu(torch.tensor(scale * (ts - threshold))).item()

# Target embedding
te = model.lm_head.weight[tid].clone()
val = 15.0 * te / (NP * max(ea_val, 0.01))

with torch.no_grad():
    # gate_proj: (OI, OD) — controls which neurons fire (silu gate)
    for ni in range(ns, ne):
        layer_bp.mlp.gate_proj.weight[ni, :] = key * scale
    
    # up_proj: (OI, OD) — provides the value (multiplied by gate)
    # For bypass: up_proj should also respond to the key
    for ni in range(ns, ne):
        layer_bp.mlp.up_proj.weight[ni, :] = key * scale
    
    # Bias for gate (threshold): Llama doesn't have bias by default
    # SwiGLU: silu(gate_proj(x)) * up_proj(x)
    # If gate_proj(x) = key·x * scale, and x matches key, then
    # silu(margin * scale) ≈ margin * scale (for large values)
    # This naturally thresholds — no explicit bias needed!
    
    # down_proj: (OD, OI) — output projection
    for ni in range(ns, ne):
        layer_bp.mlp.down_proj.weight[:, ni] = val

print(f"  SwiGLU bypass written to L{BYPASS_LAYER}")

# Test
preds = predict(prompt)
ids_test = tok.encode(prompt, return_tensors="pt")
with torch.no_grad():
    p_mammal = torch.softmax(model(ids_test).logits[0, -1], -1)[tid].item()

print(f"\n  Result: P(mammal)={p_mammal:.1%}")
print(f"  {prompt} → {preds[:5]}")

# Controls
print(f"\n  Controls:")
for cp in ["The president is", "Dogs are", "Once upon a time"]:
    print(f"    {cp} → {predict(cp, k=3)}")

if p_mammal > 0.5:
    print(f"\n  ★ BYPASS WORKS ON TINYLLAMA (SwiGLU + RoPE + GQA)! ★")
elif p_mammal > 0.1:
    print(f"\n  Partial — signal present ({p_mammal:.1%})")
else:
    print(f"\n  ✗ Failed — SwiGLU needs different approach")

# ── Quick relay test ──
print(f"\n── Quick relay test (L15 → L19) ──\n")

# Same approach as Pythia: borrow high hidden dims as concept channel
RELAY_LAYER = 15
CONCEPT_BASE = OD - 24  # use last 24 dims (2024-2047)
RELAY_N = 12

# Insert "Mammals have fur" bypass at L21 (not last layer, to leave room)
fur_tids = tok.encode(" fur", add_special_tokens=False)
fur_tid = fur_tids[0] if len(fur_tids) == 1 else fur_tids[-1]
print(f"  fur token: {fur_tid} = '{tok.decode(fur_tid)}'")

# Bypass: "Mammals have" → fur
bp_layer = model.model.layers[N_LAYERS - 1]
h_mam = captured['pre'][0, -1]  # reuse from before, close enough
# Actually need fresh capture for "Mammals have"
ids_mam = tok.encode("Mammals have", return_tensors="pt")
hk = bp_layer.post_attention_layernorm.register_forward_hook(hook_pre)
with torch.no_grad(): model(ids_mam)
hk.remove()
h_mam = captured['pre'][0, -1]

ctrls_mam = []
for cp in CTRLS:
    cids = tok.encode(cp, return_tensors="pt")
    hk = bp_layer.post_attention_layernorm.register_forward_hook(hook_pre)
    with torch.no_grad(): model(cids)
    hk.remove()
    ctrls_mam.append(captured['pre'][0, -1].clone())

cm = torch.stack(ctrls_mam).mean(0)
key_m = h_mam - cm; key_m = key_m / (key_m.norm() + 1e-8)
ts_m = (h_mam @ key_m).item(); cs_m = [(c @ key_m).item() for c in ctrls_mam]
mc_m = max(cs_m); margin_m = ts_m - mc_m
for _ in range(5):
    if margin_m >= 0.5: break
    w = ctrls_mam[cs_m.index(max(cs_m))]
    p = (key_m @ w) / (w @ w + 1e-8)
    key_m = key_m - p * w; key_m = key_m / (key_m.norm() + 1e-8)
    ts_m = (h_mam @ key_m).item(); cs_m = [(c @ key_m).item() for c in ctrls_mam]
    mc_m = max(cs_m); margin_m = ts_m - mc_m

threshold_m = (ts_m + mc_m) / 2
te_fur = model.lm_head.weight[fur_tid].clone()
val_fur = 15.0 * te_fur / (NP * max(F.silu(torch.tensor(3.0/max(margin_m,0.1)*(ts_m-threshold_m))).item(), 0.01))
scale_m = 3.0 / max(margin_m, 0.1)

with torch.no_grad():
    for ni in range(NP, 2*NP):
        bp_layer.mlp.gate_proj.weight[ni, :] = key_m * scale_m
        bp_layer.mlp.up_proj.weight[ni, :] = key_m * scale_m
        bp_layer.mlp.down_proj.weight[:, ni] = val_fur

print(f"  'Mammals have → fur' bypass: margin={margin_m:.2f}")
preds_mam = predict("Mammals have")
print(f"  Mammals have → {preds_mam[:3]}")

# Entity relay: "A cat has" → write concept to high hidden dims
layer_relay = model.model.layers[RELAY_LAYER]
ids_cat = tok.encode("A cat has", return_tensors="pt")
hk = layer_relay.post_attention_layernorm.register_forward_hook(hook_pre)
with torch.no_grad(): model(ids_cat)
hk.remove()
h_cat = captured['pre'][0, -1]

# Entity-specific controls
ent_ctrls = ["A dog has", "A parrot has", "A fish has", "A table has", "A car has"]
ctrl_all = []
for cp in CTRLS + ent_ctrls:
    cids = tok.encode(cp, return_tensors="pt")
    hk = layer_relay.post_attention_layernorm.register_forward_hook(hook_pre)
    with torch.no_grad(): model(cids)
    hk.remove()
    ctrl_all.append(captured['pre'][0, -1].clone())

cm_cat = torch.stack(ctrl_all).mean(0)
key_cat = h_cat - cm_cat; key_cat = key_cat / (key_cat.norm() + 1e-8)
ts_cat = (h_cat @ key_cat).item(); cs_cat = [(c @ key_cat).item() for c in ctrl_all]
mc_cat = max(cs_cat); margin_cat = ts_cat - mc_cat
for _ in range(10):
    if margin_cat >= 0.3: break
    w = ctrl_all[cs_cat.index(max(cs_cat))]
    p = (key_cat @ w) / (w @ w + 1e-8)
    key_cat = key_cat - p * w; key_cat = key_cat / (key_cat.norm() + 1e-8)
    ts_cat = (h_cat @ key_cat).item(); cs_cat = [(c @ key_cat).item() for c in ctrl_all]
    mc_cat = max(cs_cat); margin_cat = ts_cat - mc_cat

print(f"  Cat relay at L{RELAY_LAYER}: margin={margin_cat:.2f}")

# Write relay: detect cat → write to high hidden dims
threshold_cat = (ts_cat + mc_cat) / 2
scale_cat = 4.0 / max(margin_cat, 0.1)

ns_relay = 100; ne_relay = ns_relay + RELAY_N
with torch.no_grad():
    for ni in range(ns_relay, ne_relay):
        layer_relay.mlp.gate_proj.weight[ni, :] = key_cat * scale_cat
        layer_relay.mlp.up_proj.weight[ni, :] = key_cat * scale_cat
    for ni in range(ns_relay, ne_relay):
        for d in range(8):
            layer_relay.mlp.down_proj.weight[CONCEPT_BASE + d, ni] = 15.0 / RELAY_N

# Output relay at L19: read concept → output fur
layer_out = model.model.layers[19]
te_fur_dir = te_fur / (te_fur.norm() + 1e-8)
ns_out = 200; ne_out = ns_out + RELAY_N
with torch.no_grad():
    for ni in range(ns_out, ne_out):
        for d in range(8):
            layer_out.mlp.gate_proj.weight[ni, CONCEPT_BASE + d] += 8.0 / 8
            layer_out.mlp.up_proj.weight[ni, CONCEPT_BASE + d] += 8.0 / 8
    for ni in range(ns_out, ne_out):
        layer_out.mlp.down_proj.weight[:, ni] += te_fur_dir * 12.0 / RELAY_N

# Also L20
layer_out2 = model.model.layers[20]
ns_out2 = 250; ne_out2 = ns_out2 + RELAY_N
with torch.no_grad():
    for ni in range(ns_out2, ne_out2):
        for d in range(8):
            layer_out2.mlp.gate_proj.weight[ni, CONCEPT_BASE + d] += 8.0 / 8
            layer_out2.mlp.up_proj.weight[ni, CONCEPT_BASE + d] += 8.0 / 8
    for ni in range(ns_out2, ne_out2):
        layer_out2.mlp.down_proj.weight[:, ni] += te_fur_dir * 12.0 / RELAY_N

# ── TWO-HOP TEST ──
print(f"\n{'='*60}")
print("★ TWO-HOP: A cat has → fur? ★")
print(f"{'='*60}\n")

p_fur = get_prob("A cat has", "fur")
preds = predict("A cat has")
print(f"  P(fur) = {p_fur:.1%}")
print(f"  A cat has → {preds[:5]}")

hit = any("fur" in x[0].strip().lower() for x in preds[:3])
if hit:
    print(f"\n  ★ TWO-HOP WORKS ON TINYLLAMA! ★")
else:
    print(f"\n  Partial: fur at {p_fur:.1%}")

# Controls
print(f"\n  Controls:")
print(f"    P(fur) 'A table has': {get_prob('A table has', 'fur'):.1%}")
print(f"    P(fur) 'A car has': {get_prob('A car has', 'fur'):.1%}")
for cp in ["The president is", "A table has"]:
    print(f"    {cp} → {predict(cp, k=3)}")
