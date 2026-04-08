"""
v33 — PassThrough LayerNorm + Calculator

Key insight from Block Attention Residuals paper:
  Pre-norm dilution kills early-layer information in deep layers.
  Our new dims die because MLN normalizes them along with old dims.

Fix: MLN_v2 passes new dims through WITHOUT any normalization.
  Old dims: normalized as before (preserve pretrained behavior)
  New dims: raw passthrough (our concept channel, no dilution)

This ONE CHANGE should:
1. Let digit tags survive from embedding to L23
2. Make relay unnecessary for simple fact routing
3. Enable the calculator to work via embedding tags + deep bypass
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, time
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280; ND_NEW = 256
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CDIM = 4

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

class MLN_v2(nn.Module):
    """Modified LayerNorm: normalize old dims, PASSTHROUGH new dims."""
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight_old = nn.Parameter(w.clone())
        self.bias_old = nn.Parameter(b.clone())
    def forward(self, x):
        old = x[..., :self.ad]
        new = x[..., self.ad:]  # PASSTHROUGH — no normalization!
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
        # USE MLN_v2 instead of MLN!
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

# ════════════════════════════════════════
print("=" * 60)
print("v33 — PassThrough LN + Calculator")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 0: Verify passthrough works ──
print("── Step 0: Verify new dims survive through all layers ──\n")

# Tag digit "3" in embedding
digit_tids_bare = {d: tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}
digit_tids_space = {}
for d in range(10):
    tids = tok.encode(" " + str(d), add_special_tokens=False)
    if len(tids) == 1:
        digit_tids_space[d] = tids[0]

print(f"  Bare digit tokens: {digit_tids_bare}")
print(f"  Spaced digit tokens: {digit_tids_space}")

TAG_STR = 3.0

with torch.no_grad():
    for d in range(10):
        # Tag BOTH bare and spaced versions
        tid_bare = digit_tids_bare[d]
        for dd in range(CDIM):
            model.transformer.wte.weight[tid_bare, OD + d * CDIM + dd] = TAG_STR
        if d in digit_tids_space:
            tid_space = digit_tids_space[d]
            for dd in range(CDIM):
                model.transformer.wte.weight[tid_space, OD + d * CDIM + dd] = TAG_STR

print(f"  Tagged digits 0-9 (both bare and spaced)\n")

# Check survival through layers
ids_test = tok.encode("3 + 2 =", return_tensors="pt")
with torch.no_grad():
    outputs = model(ids_test, output_hidden_states=True)

print("  New dims energy at LAST position through layers:")
print(f"  {'Layer':>6} {'New norm':>10} {'Digit tags':>30}")
for li in range(25):  # 0=embedding, 1-24=after each layer
    h = outputs.hidden_states[li][0, -1, OD:]
    new_norm = h.norm().item()
    # Check which digits active
    active = {}
    for d in range(10):
        start = d * CDIM
        act = h[start:start+CDIM].norm().item()
        if act > 0.5:
            active[d] = f"{act:.1f}"
    layer_name = "emb" if li == 0 else f"L{li-1}"
    print(f"  {layer_name:>6} {new_norm:>10.2f} {str(active):>30}")

# Check per-position at embedding level
print(f"\n  Per-position tags at embedding:")
for pos in range(len(ids_test[0])):
    token = tok.decode(ids_test[0][pos])
    h = outputs.hidden_states[0][0, pos, OD:]
    active = {}
    for d in range(10):
        start = d * CDIM
        act = h[start:start+CDIM].norm().item()
        if act > 0.3:
            active[d] = f"{act:.1f}"
    print(f"    pos {pos} '{token:>3}': {active}")

# Check per-position at last layer
print(f"\n  Per-position at L23 (last layer):")
for pos in range(len(ids_test[0])):
    token = tok.decode(ids_test[0][pos])
    h = outputs.hidden_states[24][0, pos, OD:]
    active = {}
    for d in range(10):
        start = d * CDIM
        act = h[start:start+CDIM].norm().item()
        if act > 0.3:
            active[d] = f"{act:.1f}"
    print(f"    pos {pos} '{token:>3}': {active}")

# ── Step 1: Sanity — does old model still work? ──
print(f"\n── Step 1: Sanity check ──\n")
for p in ["The capital of France is", "A cat is a type of", "Once upon a time"]:
    preds = get_pred(model, p)
    print(f"    {p} → {preds[:3]}")

# ── Step 2: AND gate at L23 bypass ──
print(f"\n── Step 2: Calculator AND gates at L23 ──\n")

# Now both digit tags should be visible at L23 in new dims!
# AND gate: if digit_a AND digit_b tags present → output sum token

NEURONS_PER_SUM = 6
GENERIC_CTRLS = [
    "The president of the United States is",
    "She walked into the room and",
    "The weather today is",
    "I think the answer is",
]

with torch.no_grad():
    layer23 = model.transformer.h[23]
    
    combo_idx = 0
    for a in range(10):
        for b in range(10):
            s = a + b
            target = str(s)
            tid = tok.encode(" " + target, add_special_tokens=False)
            if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
            tid = tid[0]
            
            te = model.lm_head.weight[tid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            ns = OI + combo_idx * NEURONS_PER_SUM
            ne = ns + NEURONS_PER_SUM
            if ne > NI:
                print(f"    ✗ Out of neurons at ({a},{b})")
                break
            
            a_start = OD + a * CDIM
            b_start = OD + b * CDIM
            
            for ni in range(ns, ne):
                # c_fc reads new dims: digit_a AND digit_b
                for dd in range(CDIM):
                    layer23.mlp.c_fc.weight[a_start + dd, ni] = 5.0 / CDIM
                    layer23.mlp.c_fc.weight[b_start + dd, ni] = 5.0 / CDIM
                # Threshold: need BOTH signals
                # Each digit contributes TAG_STR * 5.0/CDIM * CDIM = TAG_STR * 5.0 = 15
                # Both = 30, threshold at 20 (needs ~2/3 of both)
                layer23.mlp.c_fc.bias[ni] = -20.0
            
            # c_proj: output sum token direction
            OUTPUT_STR = 15.0
            for ni in range(ns, ne):
                layer23.mlp.c_proj.weight[ni, :OD] = td * OUTPUT_STR / NEURONS_PER_SUM
            
            combo_idx += 1
    
    print(f"    {combo_idx} AND gates ({combo_idx * NEURONS_PER_SUM} neurons)")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("CALCULATOR TEST")
print(f"{'='*60}\n")

n_top1 = 0; n_top3 = 0; n_total = 0
for a in range(10):
    row = []
    for b in range(10):
        s = a + b
        prompt = f"{a} + {b} ="
        target = str(s)
        p = get_prob(model, prompt, target)
        preds = get_pred(model, prompt, k=3)
        top1 = preds[0][0].strip()
        hit1 = (top1 == target)
        hit3 = any(target == x[0].strip() for x in preds[:3])
        if hit1: n_top1 += 1
        if hit3: n_top3 += 1
        n_total += 1
        row.append("✓" if hit1 else "·" if hit3 else "✗")
    correct = sum(1 for r in row if r == "✓")
    print(f"  {a}+X: {' '.join(row)}  ({correct}/10)")

print(f"\n  ★ TOP-1: {n_top1}/{n_total} ({100*n_top1/n_total:.1f}%) ★")
print(f"  ★ TOP-3: {n_top3}/{n_total} ({100*n_top3/n_total:.1f}%) ★")

# Detailed samples
print(f"\n  Samples:")
for prompt in ["3 + 2 =", "1 + 1 =", "7 + 8 =", "5 + 5 =", "0 + 0 =", "9 + 9 ="]:
    s = eval(prompt.replace("=",""))
    p = get_prob(model, prompt, str(s))
    preds = get_pred(model, prompt, k=5)
    print(f"    {prompt} (={s}) P={p:.1%} → {preds[:5]}")

# Controls
print(f"\n── Controls ──\n")
for p in ["The president is", "A cat has", "Once upon a", "She walked into"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")

# ── Also test: does v26-style knowledge still work with MLN_v2? ──
print(f"\n── Knowledge test with MLN_v2 ──\n")

# Quick bypass fact
layer_bp = model.transformer.h[23]
prompt = "A cat is a type of"
target = "mammal"
tid = tok.encode(" mammal", add_special_tokens=False)[0]
ids = tok.encode(prompt, return_tensors="pt")

captured = {}
def hook(module, inp, out): captured['inp'] = inp[0].detach().clone()
h = layer_bp.mlp.c_fc.register_forward_hook(hook)
with torch.no_grad(): model(ids)
h.remove()
h_target = captured['inp'][0, -1, :OD]

ctrls = []
for cp in GENERIC_CTRLS:
    cids = tok.encode(cp, return_tensors="pt")
    h2 = layer_bp.mlp.c_fc.register_forward_hook(hook)
    with torch.no_grad(): model(cids)
    h2.remove()
    ctrls.append(captured['inp'][0, -1, :OD].clone())

cm = torch.stack(ctrls).mean(0)
key = h_target - cm; key = key / (key.norm() + 1e-8)
ts = (h_target @ key).item(); cs = [(c @ key).item() for c in ctrls]
mc = max(cs); margin = ts - mc

for _ in range(5):
    if margin >= 0.5: break
    w = ctrls[cs.index(max(cs))]
    p = (key @ w) / (w @ w + 1e-8)
    key = key - p * w; key = key / (key.norm() + 1e-8)
    ts = (h_target @ key).item(); cs = [(c @ key).item() for c in ctrls]
    mc = max(cs); margin = ts - mc

# Use neurons 900+ (after calc neurons)
threshold = (ts + mc) / 2
ns = OI + 900; ne = ns + 24
scale = 3.0 / max(margin, 0.1)
ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
te = model.lm_head.weight[tid, :OD].clone()
val = 15.0 * te / (24 * max(ea, 0.01))

with torch.no_grad():
    for ni in range(ns, ne):
        layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
        layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
        layer_bp.mlp.c_proj.weight[ni, :OD] = val

p_mammal = get_prob(model, "A cat is a type of", "mammal")
print(f"  Bypass 'A cat is a type of' → mammal: P={p_mammal:.1%} (margin={margin:.2f})")
print(f"  → {get_pred(model, 'A cat is a type of')[:3]}")
