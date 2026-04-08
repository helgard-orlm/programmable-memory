"""
Cross-architecture test: Pythia-410M (EleutherAI)

Key differences from GPT-2:
- GPTNeoXForCausalLM architecture
- Rotary Position Embeddings (RoPE) instead of learned
- Different tokenizer (GPT-NeoX)
- Parallel attention+FFN (not sequential) in some versions
- n_embd=1024, n_layer=24, n_head=16, intermediate=4096

Plan:
1. Load Pythia-410M, check architecture
2. Expand: 1024→1280, 16→20 heads (head_dim=64)
3. Apply same v26 architecture
4. Run teacher pipeline
"""
import torch, torch.nn as nn, torch.nn.functional as F, time, os
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

print("=" * 60)
print("Cross-Architecture: Pythia-410M")
print("=" * 60)

# ── Step 1: Inspect architecture ──
print("\n── Step 1: Load and inspect ──\n")

model_name = "EleutherAI/pythia-410m"
print(f"Loading {model_name}...")
t0 = time.time()

tok = AutoTokenizer.from_pretrained(model_name)
orig = AutoModelForCausalLM.from_pretrained(model_name)

config = orig.config
print(f"  Loaded in {time.time()-t0:.1f}s")
print(f"  Architecture: {type(orig).__name__}")
print(f"  n_embd (hidden_size): {config.hidden_size}")
print(f"  n_layer (num_hidden_layers): {config.num_hidden_layers}")
print(f"  n_head (num_attention_heads): {config.num_attention_heads}")
print(f"  intermediate_size: {config.intermediate_size}")
print(f"  head_dim: {config.hidden_size // config.num_attention_heads}")
print(f"  rotary: {hasattr(config, 'rotary_pct') or hasattr(config, 'rope_scaling')}")
print(f"  vocab_size: {config.vocab_size}")
print(f"  max_position: {config.max_position_embeddings}")

# Check layer structure
layer0 = orig.gpt_neox.layers[0]
print(f"\n  Layer structure:")
for name, mod in layer0.named_children():
    print(f"    {name}: {type(mod).__name__}")
    if hasattr(mod, 'named_children'):
        for n2, m2 in mod.named_children():
            shape = ""
            if hasattr(m2, 'weight'):
                shape = f" {tuple(m2.weight.shape)}"
            print(f"      {n2}: {type(m2).__name__}{shape}")

# Check attention structure
attn = layer0.attention
print(f"\n  Attention details:")
for name, param in attn.named_parameters():
    print(f"    {name}: {tuple(param.shape)}")

# Check FFN structure
mlp = layer0.mlp
print(f"\n  FFN details:")
for name, param in mlp.named_parameters():
    print(f"    {name}: {tuple(param.shape)}")

# ── Step 2: Baseline predictions ──
print("\n── Step 2: Baseline predictions ──\n")

def predict(model, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    probs = torch.softmax(logits, -1)
    top = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(top.indices, top.values)]

baselines = [
    "A cat is a type of",
    "The capital of France is",
    "Mammals are",
    "1 + 1 =",
]
for p in baselines:
    preds = predict(orig, p)
    print(f"    {p} → {preds[:5]}")

# ── Step 3: Plan expansion ──
OD = config.hidden_size          # 1024
N_LAYERS = config.num_hidden_layers  # 24
N_HEADS_OLD = config.num_attention_heads  # 16
HEAD_DIM = OD // N_HEADS_OLD    # 64
OI = config.intermediate_size    # 4096

# Expansion parameters (same as GPT-2 Medium!)
ND = OD + 256  # 1280
N_HEADS_NEW = ND // HEAD_DIM  # 20
NI = OI + 1024  # 5120

print(f"\n── Step 3: Expansion plan ──")
print(f"  {OD} → {ND} dims, {N_HEADS_OLD} → {N_HEADS_NEW} heads, {OI} → {NI} intermediate")
print(f"  head_dim preserved: {HEAD_DIM}")

# ── Step 4: Check if Pythia uses fused QKV or separate ──
print(f"\n── Step 4: QKV structure ──")
qkv = attn.query_key_value
print(f"  query_key_value weight: {tuple(qkv.weight.shape)}")
print(f"  This is FUSED QKV: (3*n_embd, n_embd) = ({3*OD}, {OD})")
print(f"  Same as GPT-2's c_attn but transposed!")

# Pythia uses: query_key_value.weight (3*hidden, hidden)
# GPT-2 uses: c_attn.weight (hidden, 3*hidden)
# Both are fused QKV, just transposed.

# dense = output projection (like c_proj in GPT-2)
dense = attn.dense
print(f"  dense (output proj) weight: {tuple(dense.weight.shape)}")

# FFN
print(f"\n  FFN structure:")
print(f"    dense_h_to_4h: {tuple(mlp.dense_h_to_4h.weight.shape)}")  # (4096, 1024)
print(f"    dense_4h_to_h: {tuple(mlp.dense_4h_to_h.weight.shape)}")  # (1024, 4096)

# LayerNorm
ln = layer0.input_layernorm
print(f"\n  LayerNorm:")
print(f"    input_layernorm: {tuple(ln.weight.shape)}")
print(f"    post_attention_layernorm: {tuple(layer0.post_attention_layernorm.weight.shape)}")

# ── Step 5: Quick bypass test (no expansion, just surgery on original) ──
print(f"\n── Step 5: Quick bypass test (no expansion) ──\n")
print("  Testing if Fisher LDA + FFN surgery works on Pythia's architecture...\n")

# Insert one fact: "A cat is a type of" → mammal
prompt = "A cat is a type of"
target = "mammal"

tid = tok.encode(" " + target, add_special_tokens=False)
print(f"  Target token: '{target}' → {tid}")
if len(tid) > 1:
    tid = tok.encode(target, add_special_tokens=False)
    print(f"  Retrying without space: {tid}")
tid = tid[0]

BYPASS_LAYER = 23  # last layer
layer_bp = orig.gpt_neox.layers[BYPASS_LAYER]

# Capture hidden state at FFN input
ids = tok.encode(prompt, return_tensors="pt")
captured = {}

# Pythia: post_attention_layernorm feeds into mlp
def hook_pre_mlp(module, inp, out):
    captured['pre_mlp'] = out.detach().clone()

hk = layer_bp.post_attention_layernorm.register_forward_hook(hook_pre_mlp)
with torch.no_grad(): orig(ids)
hk.remove()
h_target = captured['pre_mlp'][0, -1]  # (hidden_size,)
print(f"  h_target shape: {h_target.shape}, norm: {h_target.norm():.2f}")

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
    hk = layer_bp.post_attention_layernorm.register_forward_hook(hook_pre_mlp)
    with torch.no_grad(): orig(cids)
    hk.remove()
    ctrl_vecs.append(captured['pre_mlp'][0, -1].clone())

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

# Write bypass into FFN
# Pythia FFN: dense_h_to_4h (OI, OD) and dense_4h_to_h (OD, OI)
# Note: Pythia's weight layout is TRANSPOSED vs GPT-2!
# GPT-2: c_fc.weight is (OD, OI), reads along dim 0
# Pythia: dense_h_to_4h.weight is (OI, OD), reads along dim 1

threshold = (ts + mc) / 2
NEURONS_PER_FACT = 24
ns = 0; ne = NEURONS_PER_FACT  # use first neurons
scale = 3.0 / max(margin, 0.1)
ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()

# Get target embedding
# Pythia: embed_out.weight (vocab, hidden) — same as lm_head
te = orig.embed_out.weight[tid].clone()
val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))

with torch.no_grad():
    # dense_h_to_4h.weight is (OI, OD) — each row is one neuron's input
    # dense_h_to_4h.bias is (OI,)
    for ni in range(ns, ne):
        layer_bp.mlp.dense_h_to_4h.weight[ni, :] = key * scale
        layer_bp.mlp.dense_h_to_4h.bias[ni] = -threshold * scale
    
    # dense_4h_to_h.weight is (OD, OI) — each column is one neuron's output
    for ni in range(ns, ne):
        layer_bp.mlp.dense_4h_to_h.weight[:, ni] = val

print(f"  Bypass written to L{BYPASS_LAYER} FFN")

# Test
preds = predict(orig, prompt)
prob_target = None
ids_test = tok.encode(prompt, return_tensors="pt")
with torch.no_grad():
    prob_target = torch.softmax(orig(ids_test).logits[0, -1], -1)[tid].item()

print(f"\n  Result: P(mammal)={prob_target:.1%}")
print(f"  {prompt} → {preds[:5]}")

# Controls
print(f"\n  Controls:")
for cp in ["The president is", "Dogs are", "Once upon a"]:
    print(f"    {cp} → {predict(orig, cp, k=3)}")

if prob_target > 0.5:
    print(f"\n  ★ BYPASS WORKS ON PYTHIA! ★")
elif prob_target > 0.1:
    print(f"\n  Partial success — bypass signal present but weak")
else:
    print(f"\n  ✗ Bypass failed — need to check weight layout")
