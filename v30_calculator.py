"""
v30 — Built-in Calculator: amplify arithmetic circuit

v18 found: L8 neuron 2973 has 0.97 correlation with sum.
The model ALREADY computes sums, just weakly (8.8% for "3+2=5").

Strategy A: AMPLIFY existing arithmetic neurons
  - Find top-10 neurons per layer that correlate with sum
  - Boost their c_proj output (multiply by amplification factor)
  - The model's own computation produces the answer, just louder

Strategy B: Lookup table as fallback
  - If amplification alone isn't enough, add bypass facts for all 100 pairs
  
Test: "3 + 2 =" → 5, "7 + 4 =" → 11 (multi-digit!), "8 + 8 =" → 16
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64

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
print("=" * 60)
print("v30 — Built-in Calculator")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 0: Baseline arithmetic ──
print("── Step 0: Baseline (before any changes) ──\n")

test_cases_baseline = [
    ("1 + 1 =", "2"), ("2 + 2 =", "4"), ("3 + 2 =", "5"),
    ("4 + 3 =", "7"), ("5 + 5 =", "10"), ("7 + 1 =", "8"),
    ("6 + 3 =", "9"), ("8 + 7 =", "15"), ("9 + 9 =", "18"),
]

n_base = 0
for prompt, target in test_cases_baseline:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target in x[0].strip() for x in preds[:3])
    if hit: n_base += 1
    print(f"    {'✓' if hit else '✗'} P({target})={p:>5.1%} {prompt} → {preds[:5]}")
print(f"\n  Baseline: {n_base}/{len(test_cases_baseline)}")

# ── Step 1: Find arithmetic neurons ──
print("\n── Step 1: Find arithmetic neurons (correlation with sum) ──\n")

training_cases = [
    ("1 + 1 =", 2), ("1 + 2 =", 3), ("2 + 1 =", 3),
    ("2 + 2 =", 4), ("1 + 3 =", 4), ("3 + 1 =", 4),
    ("2 + 3 =", 5), ("3 + 2 =", 5), ("4 + 1 =", 5),
    ("3 + 3 =", 6), ("4 + 2 =", 6), ("2 + 4 =", 6),
    ("3 + 4 =", 7), ("4 + 3 =", 7), ("5 + 2 =", 7),
    ("4 + 4 =", 8), ("5 + 3 =", 8), ("7 + 1 =", 8),
    ("5 + 4 =", 9), ("4 + 5 =", 9), ("6 + 3 =", 9),
]

def get_ffn_activations(model, prompt, layer):
    ids = tok.encode(prompt, return_tensors="pt")
    captured = {}
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    hk = model.transformer.h[layer].mlp.c_fc.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    return F.gelu(captured['out'][0, -1]).numpy()

# Find best neurons across all layers
all_arith_neurons = {}

for layer in range(24):
    acts = []
    sums = []
    for prompt, s in training_cases:
        act = get_ffn_activations(model, prompt, layer)[:OI]
        acts.append(act)
        sums.append(s)
    
    acts = np.array(acts)
    sums = np.array(sums, dtype=float)
    sums_norm = sums - sums.mean()
    acts_norm = acts - acts.mean(axis=0)
    denom = np.sqrt((sums_norm ** 2).sum()) * np.sqrt((acts_norm ** 2).sum(axis=0) + 1e-10)
    corr = (acts_norm.T @ sums_norm) / (denom + 1e-10)
    
    top_neurons = np.argsort(np.abs(corr))[-10:][::-1]
    top_corrs = corr[top_neurons]
    
    all_arith_neurons[layer] = list(zip(top_neurons.tolist(), top_corrs.tolist()))
    
    if layer in [0, 4, 8, 12, 16, 20, 23]:
        best = top_neurons[0]
        print(f"    L{layer:>2}: best neuron {best}, corr={corr[best]:+.4f}")

# ── Step 2A: Amplify arithmetic neurons ──
print("\n── Step 2A: Amplify top arithmetic neurons ──\n")

# Strategy: for the best arithmetic layers, scale UP the c_proj output
# of the most correlated neurons

AMPLIFY_LAYERS = [8, 10, 12, 20, 22]  # layers with best arithmetic signal
AMPLIFY_TOP_N = 5  # neurons per layer
AMPLIFY_FACTOR = 3.0  # multiply c_proj output by this

with torch.no_grad():
    for layer_idx in AMPLIFY_LAYERS:
        layer = model.transformer.h[layer_idx]
        neurons = all_arith_neurons[layer_idx][:AMPLIFY_TOP_N]
        
        for neuron_idx, corr_val in neurons:
            # Amplify the c_proj row for this neuron
            # This makes the neuron's contribution to the residual stream LOUDER
            original_norm = layer.mlp.c_proj.weight[neuron_idx].norm().item()
            layer.mlp.c_proj.weight[neuron_idx] *= AMPLIFY_FACTOR
            new_norm = layer.mlp.c_proj.weight[neuron_idx].norm().item()
        
        print(f"    L{layer_idx}: amplified {AMPLIFY_TOP_N} neurons by {AMPLIFY_FACTOR}x")

# Test after amplification
print("\n── Test after neuron amplification ──\n")
n_amp = 0
for prompt, target in test_cases_baseline:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target in x[0].strip() for x in preds[:3])
    if hit: n_amp += 1
    print(f"    {'✓' if hit else '✗'} P({target})={p:>5.1%} {prompt} → {preds[:5]}")
print(f"\n  Amplified: {n_amp}/{len(test_cases_baseline)} (was {n_base})")

# Check if PPL is damaged
print("\n  PPL check:")
for p in ["The weather today is", "She walked into the room"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")

# ── Step 2B: Lookup table for remaining failures ──
print("\n── Step 2B: Lookup table for all single-digit pairs ──\n")

# Reload fresh model for clean experiment
model2 = load_model(); model2.eval()

NEURONS_PER_FACT = 12  # smaller to fit 100 entries

CTRLS = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "The weather today is",
    "The largest planet is",
    "I think the answer is",
]

def insert_arith_fact(model, a, b, fact_idx):
    """Insert 'a + b = answer' as a bypass fact."""
    answer = a + b
    prompt = f"{a} + {b} ="
    target = str(answer)
    
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Use layer 22 for calc (leave 23 for knowledge facts)
    layer_bp = model.transformer.h[22]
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
        if margin >= 0.3: break
        w = ctrl_vecs[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h_target @ key).item(); cs = [(cv @ key).item() for cv in ctrl_vecs]
        mc = max(cs); margin = ts - mc
    
    threshold = (ts + mc) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    if ne > NI:
        return False, 0  # out of space
    
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
            layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    
    return True, margin

# Insert all single-digit additions (0+0 to 9+9 = 100 pairs)
# But we can skip symmetric pairs to save neurons (a+b = b+a)
print("  Inserting addition table (55 unique pairs)...\n")
fidx = 0
inserted = 0
failed = 0
for a in range(10):
    for b in range(a, 10):  # a <= b to avoid duplicates
        ok, margin = insert_arith_fact(model2, a, b, fidx)
        if ok:
            inserted += 1
        else:
            failed += 1
        fidx += 1

# Also insert reverse order for non-symmetric
for a in range(10):
    for b in range(a):  # b < a (reverse order)
        ok, margin = insert_arith_fact(model2, a, b, fidx)
        if ok:
            inserted += 1
        else:
            failed += 1
        fidx += 1

print(f"  Inserted: {inserted}, Failed: {failed} (out of space: {fidx} × {NEURONS_PER_FACT} = {fidx * NEURONS_PER_FACT})")

# Test lookup table
print(f"\n── Test: Lookup Calculator ──\n")

all_tests = [
    ("1 + 1 =", "2"), ("2 + 2 =", "4"), ("3 + 2 =", "5"),
    ("4 + 3 =", "7"), ("5 + 5 =", "10"), ("7 + 1 =", "8"),
    ("6 + 3 =", "9"), ("8 + 7 =", "15"), ("9 + 9 =", "18"),
    ("0 + 0 =", "0"), ("9 + 0 =", "9"), ("1 + 9 =", "10"),
    ("7 + 7 =", "14"), ("6 + 6 =", "12"), ("8 + 5 =", "13"),
    ("3 + 8 =", "11"), ("4 + 9 =", "13"), ("2 + 7 =", "9"),
]

n_calc = 0
for prompt, target in all_tests:
    p = get_prob(model2, prompt, target)
    preds = get_pred(model2, prompt, k=5)
    hit = any(target in x[0].strip() for x in preds[:1])  # top-1 only
    if hit: n_calc += 1
    print(f"    {'✓' if hit else '✗'} P({target:>2})={p:>5.1%} {prompt} → {preds[:5]}")

print(f"\n  ★ CALCULATOR: {n_calc}/{len(all_tests)} (top-1 accuracy) ★")

# PPL check
print(f"\n── PPL check ──\n")
for p in ["The president is", "She walked into", "Once upon a time", "The weather is"]:
    print(f"    {p} → {get_pred(model2, p, k=3)}")

# Natural language arithmetic
print(f"\n── Natural language arithmetic ──\n")
nl_tests = [
    ("Three plus two equals", "five"),
    ("If I have 3 apples and 2 oranges, total:", "5"),
    ("What is 4 + 5?", "9"),
    ("Calculate: 7 + 3 =", "10"),
]
for prompt, target in nl_tests:
    p = get_prob(model2, prompt, target)
    preds = get_pred(model2, prompt, k=5)
    print(f"    P({target})={p:.1%} {prompt} → {preds[:5]}")

cache = os.path.join(os.path.dirname(__file__), "medium_calculator_v30.pt")
torch.save(model2.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
