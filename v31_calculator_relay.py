"""
v31 — Deterministic Calculator via Relay AND Gates

Goal: 2+2=4 at 100%, not 8.8%.

Architecture (on GPT-2 Medium expanded):
  L15 FFN: detect FIRST operand → write concept_digit_N to new dims BLOCK A
  L17 FFN: detect SECOND operand → write concept_digit_N to new dims BLOCK B
  L19 FFN: AND gate — read BLOCK A + BLOCK B, fire only when BOTH present
           Write concept_sum_S to new dims BLOCK C
  L21 FFN: read BLOCK C → output sum token

Key insight: digits are TOKENS with unique embeddings.
We don't need Fisher LDA for the digit itself — we can detect it
by its POSITION in the arithmetic pattern.

Position detection: attention brings operands to last position.
At "3 + 2 =":
  - Attention from "=" → "3" (first operand, 2 positions back from +)
  - Attention from "=" → "2" (second operand, 1 position back from =)

BUT: we use Fisher LDA at the "=" position, which sees everything.
The key detects "which digits are present" in the FULL context.

Strategy: per-digit Fisher LDA with digit-specific controls.
  Key for "digit 3 in first position":
    Positive: "3 + 0 =", "3 + 1 =", ..., "3 + 9 ="
    Negative: "0 + X =", "1 + X =", "2 + X =", "4 + X =", ...
  This captures what's UNIQUE about having 3 as first operand.

  Key for "digit 2 in second position":
    Positive: "0 + 2 =", "1 + 2 =", ..., "9 + 2 ="
    Negative: "X + 0 =", "X + 1 =", "X + 3 =", ...
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, time
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280; ND_NEW = 256
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CONCEPT_DIM = 4  # smaller: 10 digits × 4 dims × 3 blocks = 120 dims (fits in 256)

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

def get_ffn_input(model, prompt, layer_idx):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(module, inp, out): captured['out'] = out.detach().clone()
    hk = layer.ln_2.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): model(ids)
    hk.remove()
    return captured['out'][0, -1, :OD]

# ════════════════════════════════════════
print("=" * 60)
print("v31 — Deterministic Calculator (Relay AND Gates)")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── New dims layout ──
# Block A (dims 0-39): first operand identity (10 digits × 4 dims)
# Block B (dims 40-79): second operand identity
# Block C (dims 80-155): sum identity (19 sums 0-18 × 4 dims)
BLOCK_A = 0    # first operand: digit d → dims [d*4 : d*4+4]
BLOCK_B = 40   # second operand: digit d → dims [40+d*4 : 40+d*4+4]
BLOCK_C = 80   # sum: sum s → dims [80+s*4 : 80+s*4+4]

RELAY_N = 8  # neurons per relay

# ── Step 1: Detect first operand at L15 ──
print("── Step 1: Detect first operand (L15) ──\n")

# For each digit d: compute Fisher LDA key that fires for "d + X ="
# Positives: "d + 0 =", "d + 1 =", ..., "d + 9 ="
# Negatives: all other digits as first operand + generic controls

GENERIC_CTRLS = [
    "The president of the United States is",
    "She walked into the room and",
    "The weather today is",
    "I think the answer is",
]

with torch.no_grad():
    layer15 = model.transformer.h[15]
    
    for d in range(10):
        # Positive examples: d + X = for all X
        pos_vecs = []
        for x in range(10):
            prompt = f"{d} + {x} ="
            h = get_ffn_input(model, prompt, 15)
            pos_vecs.append(h)
        pos_mean = torch.stack(pos_vecs).mean(0)
        
        # Negative: other digits as first operand + generic
        neg_vecs = []
        for d2 in range(10):
            if d2 == d: continue
            for x in [0, 5, 9]:  # sample 3 per digit = 27 negatives
                prompt = f"{d2} + {x} ="
                neg_vecs.append(get_ffn_input(model, prompt, 15))
        for cp in GENERIC_CTRLS:
            neg_vecs.append(get_ffn_input(model, cp, 15))
        neg_mean = torch.stack(neg_vecs).mean(0)
        
        # Fisher LDA key
        key = pos_mean - neg_mean
        key = key / (key.norm() + 1e-8)
        
        # Check margin
        pos_scores = [(pv @ key).item() for pv in pos_vecs]
        neg_scores = [(nv @ key).item() for nv in neg_vecs]
        margin = min(pos_scores) - max(neg_scores)
        
        # Refine if needed
        for _ in range(10):
            if margin >= 0.2: break
            worst_neg_idx = neg_scores.index(max(neg_scores))
            w = neg_vecs[worst_neg_idx]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w; key = key / (key.norm() + 1e-8)
            pos_scores = [(pv @ key).item() for pv in pos_vecs]
            neg_scores = [(nv @ key).item() for nv in neg_vecs]
            margin = min(pos_scores) - max(neg_scores)
        
        threshold = (min(pos_scores) + max(neg_scores)) / 2
        scale = 4.0 / max(abs(margin), 0.1)
        
        # Write relay neurons
        ns = OI + d * RELAY_N; ne = ns + RELAY_N
        for ni in range(ns, ne):
            layer15.mlp.c_fc.weight[:OD, ni] = key * scale
            layer15.mlp.c_fc.bias[ni] = -threshold * scale
        
        # Output: write to Block A (new dims)
        for ni in range(ns, ne):
            for dd in range(CONCEPT_DIM):
                layer15.mlp.c_proj.weight[ni, OD + BLOCK_A + d * CONCEPT_DIM + dd] = 12.0 / RELAY_N
        
        print(f"    Digit {d} as op1: margin={margin:.2f}, threshold={threshold:.2f}")

# ── Step 2: Detect second operand at L17 ──
print("\n── Step 2: Detect second operand (L17) ──\n")

with torch.no_grad():
    layer17 = model.transformer.h[17]
    
    for d in range(10):
        # Positive: X + d = for all X
        pos_vecs = []
        for x in range(10):
            prompt = f"{x} + {d} ="
            h = get_ffn_input(model, prompt, 17)
            pos_vecs.append(h)
        pos_mean = torch.stack(pos_vecs).mean(0)
        
        # Negative: other digits as second operand + generic
        neg_vecs = []
        for d2 in range(10):
            if d2 == d: continue
            for x in [0, 5, 9]:
                prompt = f"{x} + {d2} ="
                neg_vecs.append(get_ffn_input(model, prompt, 17))
        for cp in GENERIC_CTRLS:
            neg_vecs.append(get_ffn_input(model, cp, 17))
        neg_mean = torch.stack(neg_vecs).mean(0)
        
        key = pos_mean - neg_mean; key = key / (key.norm() + 1e-8)
        pos_scores = [(pv @ key).item() for pv in pos_vecs]
        neg_scores = [(nv @ key).item() for nv in neg_vecs]
        margin = min(pos_scores) - max(neg_scores)
        
        for _ in range(10):
            if margin >= 0.2: break
            worst_neg_idx = neg_scores.index(max(neg_scores))
            w = neg_vecs[worst_neg_idx]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w; key = key / (key.norm() + 1e-8)
            pos_scores = [(pv @ key).item() for pv in pos_vecs]
            neg_scores = [(nv @ key).item() for nv in neg_vecs]
            margin = min(pos_scores) - max(neg_scores)
        
        threshold = (min(pos_scores) + max(neg_scores)) / 2
        scale = 4.0 / max(abs(margin), 0.1)
        
        ns = OI + 100 + d * RELAY_N; ne = ns + RELAY_N
        for ni in range(ns, ne):
            layer17.mlp.c_fc.weight[:OD, ni] = key * scale
            layer17.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            for dd in range(CONCEPT_DIM):
                layer17.mlp.c_proj.weight[ni, OD + BLOCK_B + d * CONCEPT_DIM + dd] = 12.0 / RELAY_N
        
        print(f"    Digit {d} as op2: margin={margin:.2f}")

# ── Step 3: AND gates at L19 ──
print("\n── Step 3: AND gates (L19) — 100 combinations ──\n")

# For each (a, b) pair: detect Block A has digit_a AND Block B has digit_b
# Output: Block C has sum_(a+b)

AND_NEURONS = 4  # fewer neurons per AND gate to fit 100 combos (100*4=400)

with torch.no_grad():
    layer19 = model.transformer.h[19]
    
    combo_idx = 0
    for a in range(10):
        for b in range(10):
            s = a + b  # sum
            ns = OI + 200 + combo_idx * AND_NEURONS; ne = ns + AND_NEURONS
            if ne > NI:
                print(f"    ✗ Out of neurons at ({a},{b})")
                break
            
            # c_fc: read from Block A (digit a) AND Block B (digit b) in new dims
            # AND gate: neuron fires only when BOTH signals are present
            # High threshold = need both
            a_start = OD + BLOCK_A + a * CONCEPT_DIM
            b_start = OD + BLOCK_B + b * CONCEPT_DIM
            
            for ni in range(ns, ne):
                # Read from BOTH blocks
                for dd in range(CONCEPT_DIM):
                    layer19.mlp.c_fc.weight[a_start + dd, ni] = 6.0 / CONCEPT_DIM
                    layer19.mlp.c_fc.weight[b_start + dd, ni] = 6.0 / CONCEPT_DIM
                # High threshold: need BOTH signals (each ~12, total ~24, threshold ~18)
                layer19.mlp.c_fc.bias[ni] = -18.0
            
            # c_proj: write sum to Block C
            s_start = OD + BLOCK_C + s * CONCEPT_DIM
            for ni in range(ns, ne):
                for dd in range(CONCEPT_DIM):
                    layer19.mlp.c_proj.weight[ni, s_start + dd] = 15.0 / AND_NEURONS
            
            combo_idx += 1
    
    print(f"    {combo_idx} AND gates written ({combo_idx * AND_NEURONS} neurons)")

# ── Step 4: Output relay at L21-22 ──
print("\n── Step 4: Output relay (L21-22) — 19 sums ──\n")

OUTPUT_N = 8

with torch.no_grad():
    for layer_idx in [21, 22]:
        layer = model.transformer.h[layer_idx]
        base = OI + 700 + (layer_idx - 21) * 200
        
        for s in range(19):  # sums 0-18
            target = str(s)
            tid = tok.encode(" " + target, add_special_tokens=False)
            if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
            tid = tid[0]
            
            te = model.lm_head.weight[tid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            s_start = OD + BLOCK_C + s * CONCEPT_DIM
            ns = base + s * OUTPUT_N; ne = ns + OUTPUT_N
            if ne > NI:
                print(f"    ✗ Out of neurons at sum={s}")
                break
            
            for ni in range(ns, ne):
                for dd in range(CONCEPT_DIM):
                    layer.mlp.c_fc.weight[s_start + dd, ni] += 8.0 / CONCEPT_DIM
                layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
            
            for ni in range(ns, ne):
                layer.mlp.c_proj.weight[ni, :OD] += td * 15.0 / OUTPUT_N
        
        print(f"    L{layer_idx}: 19 sum outputs")

# Head shuffling
with torch.no_grad():
    for li in [16, 17, 18, 19, 20, 21]:
        layer = model.transformer.h[li]
        W = layer.attn.c_attn.weight
        for head in range(N_HEADS):
            hs = head * HEAD_DIM
            assigned = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
            for ld, gd in enumerate(assigned):
                src = OD + gd
                W[src, hs + ld] += 2.0
                W[src, ND + hs + ld] += 2.0
                W[src, 2*ND + hs + ld] += 2.0

print("\n  Head shuffling: L16-21")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("CALCULATOR TEST")
print(f"{'='*60}\n")

# Full test: all 100 single-digit additions
n_correct_top1 = 0
n_correct_top3 = 0
n_total = 0
failures = []

for a in range(10):
    row = []
    for b in range(10):
        s = a + b
        prompt = f"{a} + {b} ="
        target = str(s)
        
        p = get_prob(model, prompt, target)
        preds = get_pred(model, prompt, k=3)
        
        top1 = preds[0][0].strip()
        hit_top1 = (top1 == target)
        hit_top3 = any(target == x[0].strip() for x in preds[:3])
        
        if hit_top1: n_correct_top1 += 1
        if hit_top3: n_correct_top3 += 1
        n_total += 1
        
        if not hit_top1:
            failures.append((a, b, s, top1, f"{p:.1%}"))
        
        row.append("✓" if hit_top1 else "✗")
    
    print(f"  {a}+X: {' '.join(row)}  ({sum(1 for r in row if r=='✓')}/10)")

print(f"\n  ★ TOP-1 ACCURACY: {n_correct_top1}/{n_total} ({100*n_correct_top1/n_total:.1f}%) ★")
print(f"  ★ TOP-3 ACCURACY: {n_correct_top3}/{n_total} ({100*n_correct_top3/n_total:.1f}%) ★")

if failures:
    print(f"\n  Failures ({len(failures)}):")
    for a, b, s, got, prob in failures[:20]:
        print(f"    {a}+{b}={s} → got '{got}' (P(correct)={prob})")

# Controls
print(f"\n── Controls ──\n")
for p in ["The president is", "She walked into", "Once upon a time"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")

# Natural language
print(f"\n── Natural language ──\n")
nl = [
    ("Three plus two equals", "five"),
    ("What is 4 + 5?", "9"),
    ("If I have 3 and 2 more, total:", "5"),
]
for prompt, target in nl:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    print(f"    P({target})={p:.1%} {prompt} → {preds[:3]}")

cache = os.path.join(os.path.dirname(__file__), "medium_calculator_v31.pt")
torch.save(model.state_dict(), cache)
print(f"\nSaved: {os.path.getsize(cache)/1e6:.0f}MB")
