"""
v32 — Attention-Based Calculator

Approach: use attention heads to ROUTE digit embeddings directly.

In "3 + 2 =", the attention from "=" position can see:
  - Token "3" at position 0 (with its unique embedding)
  - Token "+" at position 1
  - Token "2" at position 2
  - Token "=" at position 3 (self)

Strategy:
  1. Tag digit tokens 0-9 in embeddings with unique concept vectors (new dims)
     - digit d gets tag at dims [d*CDIM : d*CDIM+CDIM] in new dims
  2. Wire NEW attention heads to:
     - Head A: Q from "=" attends to first operand position, V copies digit tag
     - Head B: Q from "=" attends to second operand position, V copies digit tag  
  3. c_proj of these heads writes to DIFFERENT blocks of new dims:
     - Head A output → Block FIRST (dims 100-139)
     - Head B output → Block SECOND (dims 140-179)
  4. AND gate FFN at next layer: Block FIRST + Block SECOND → Block SUM
  5. Output relay: Block SUM → sum token

The key: attention sees INDIVIDUAL TOKENS with their embeddings.
Fisher LDA sees the AGGREGATE hidden state (where digits blur together).
Attention is the RIGHT mechanism for this.

Problem: how does "=" know to attend to position 0 (first operand)?
Answer: "+" token separates them. Head A attends to tokens BEFORE "+".
         Head B attends to tokens AFTER "+" and before "=".

We wire this via Q/K patterns:
  Head A: Q responds to "=" embedding, K responds to digit embeddings,
          but with POSITIONAL bias toward early positions.
  
Actually simpler: we tag "+" and "=" with routing signals.
  "+" gets a special tag in new dims → tells heads which side is which.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, time
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280; ND_NEW = 256
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CDIM = 4  # concept dims per digit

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

# ════════════════════════════════════════
print("=" * 60)
print("v32 — Attention-Based Calculator")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Token IDs ──
digit_tids = {}
for d in range(10):
    # GPT-2 tokenizes " 3" as one token
    tid = tok.encode(str(d), add_special_tokens=False)[0]
    digit_tids[d] = tid
    
plus_tid = tok.encode(" +", add_special_tokens=False)[0]
eq_tid = tok.encode(" =", add_special_tokens=False)[0]

print(f"  Digit tokens: {digit_tids}")
print(f"  Plus: {plus_tid}, Equals: {eq_tid}")

# Check tokenization of "3 + 2 ="
test_tokens = tok.encode("3 + 2 =")
test_decoded = [tok.decode(t) for t in test_tokens]
print(f"  '3 + 2 =' → {test_tokens} = {test_decoded}")

# ── Step 1: Tag digit tokens with unique new-dim vectors ──
print("\n── Step 1: Tag digit embeddings ──\n")

# Layout in new dims:
# Block DIGIT (0-39): digit identity, 10 digits × 4 dims
# Block FIRST (40-79): first operand (written by attention)
# Block SECOND (80-119): second operand (written by attention)
# Block SUM (120-195): sum identity, 19 sums × 4 dims

BLOCK_DIGIT = 0
BLOCK_FIRST = 40
BLOCK_SECOND = 80
BLOCK_SUM = 120

TAG_STR = 5.0

with torch.no_grad():
    for d in range(10):
        tid = digit_tids[d]
        for dd in range(CDIM):
            model.transformer.wte.weight[tid, OD + BLOCK_DIGIT + d * CDIM + dd] = TAG_STR

print(f"  Tagged digits 0-9 in embedding new dims (strength={TAG_STR})")

# ── Step 2: Wire attention at Layer 0 to copy digit tags ──
# Layer 0 attention sees raw embeddings (before any LayerNorm corruption!)
# This is the key insight: at layer 0, digit tags are FRESH.
print("\n── Step 2: Wire attention (L0) to copy digit tags ──\n")

# In "3 + 2 =":
#   pos 0: "3" (has digit tag)
#   pos 1: " +" 
#   pos 2: " 2" (has digit tag)
#   pos 3: " =" 
#
# We want:
#   Head 16: from pos 3 ("="), attend to pos 0 ("3"), copy digit tag → FIRST block
#   Head 17: from pos 3 ("="), attend to pos 2 ("2"), copy digit tag → SECOND block
#
# Problem: how to make head 16 attend to pos 0 specifically and not pos 2?
# 
# Solution: use the "+" and "=" tokens as routing signals
# Tag "+" with a ROUTING marker in new dims
# Head 16: Q comes from "=", K matches positions BEFORE "+", V copies digit tag
# Head 17: Q comes from "=", K matches positions AFTER "+", V copies digit tag
#
# Simpler: Tag "+" with a SEPARATOR signal.
# Head 16 attends to ALL digit tokens, but c_proj routes to FIRST block
# Head 17 also attends, but routes to SECOND block
# The problem is both heads would see BOTH digits...
#
# Actually simplest approach: 
# Use the FFN at L0 to do the work AFTER attention.
# The attention just passes digit tags through normally.
# The FFN at L0 reads the full context and routes.
#
# But wait — at last position ("="), the hidden state already contains
# information from ALL previous tokens via attention. The question is
# whether the digit tag information survives attention mixing.
#
# Let me check: what does the hidden state at "=" look like in new dims?

print("  Checking digit tag survival at last position...\n")

ids_test = tok.encode("3 + 2 =", return_tensors="pt")
with torch.no_grad():
    outputs = model(ids_test, output_hidden_states=True)

# Layer 0 output (after first attention + FFN)
h0 = outputs.hidden_states[1]  # hidden_states[0] = embeddings, [1] = after layer 0
last_h0 = h0[0, -1, OD:]  # new dims at last position after L0

# Check which digit blocks are active
for d in range(10):
    start = BLOCK_DIGIT + d * CDIM
    activation = last_h0[start:start+CDIM].norm().item()
    if activation > 0.5:
        print(f"    Digit {d} tag at last pos after L0: {activation:.2f}")

# Check at each position
print("\n  Per-position digit tags (embedding layer):")
h_emb = outputs.hidden_states[0]  # raw embeddings
for pos in range(len(ids_test[0])):
    token = tok.decode(ids_test[0][pos])
    new_dims = h_emb[0, pos, OD:]
    active = []
    for d in range(10):
        start = BLOCK_DIGIT + d * CDIM
        act = new_dims[start:start+CDIM].norm().item()
        if act > 0.5:
            active.append(f"d{d}={act:.1f}")
    print(f"    pos {pos} '{token}': {active if active else 'none'}")

# After L0 attention — do digit tags mix?
print("\n  Per-position digit tags AFTER L0 attention:")
for pos in range(len(ids_test[0])):
    token = tok.decode(ids_test[0][pos])
    new_dims = h0[0, pos, OD:]
    active = []
    for d in range(10):
        start = BLOCK_DIGIT + d * CDIM
        act = new_dims[start:start+CDIM].norm().item()
        if act > 0.5:
            active.append(f"d{d}={act:.1f}")
    print(f"    pos {pos} '{token}': {active if active else 'none'}")

# After multiple layers
for layer_check in [0, 3, 6, 10, 15, 20, 23]:
    h_layer = outputs.hidden_states[layer_check + 1]
    last_new = h_layer[0, -1, OD:]
    active_digits = []
    for d in range(10):
        start = BLOCK_DIGIT + d * CDIM
        act = last_new[start:start+CDIM].norm().item()
        if act > 0.1:
            active_digits.append(f"d{d}={act:.2f}")
    if active_digits:
        print(f"\n  L{layer_check} last pos: {active_digits}")
    else:
        print(f"\n  L{layer_check} last pos: NO digit signal (died)")

# ── The approach: use attention at layer 0 to separate operands ──
# If digit tags survive at last position, we can use FFN bypass at a deep layer
# to read WHICH digits are present and output the sum.
#
# BUT: last position sees BOTH digits mixed together. How to know which is first/second?
#
# Key insight: we don't NEED to distinguish first from second for ADDITION!
# 3 + 2 = 5 and 2 + 3 = 5. Addition is commutative!
# We just need to detect "digit 3 is present AND digit 2 is present" → 5
#
# For 3 + 3 = 6: "digit 3 is present TWICE" → 6
# This is trickier. Tag strength might be doubled.
#
# Actually, let's just try: can we detect digit PRESENCE at the last position
# in early layers, and use that for the sum?

print("\n── Checking if we can detect digit presence at last position ──\n")

# For several prompts, check which digit tags reach the last position
test_prompts = ["3 + 2 =", "7 + 1 =", "5 + 5 =", "0 + 9 =", "4 + 4 ="]
for prompt in test_prompts:
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        outs = model(ids, output_hidden_states=True)
    
    # Check at L0 (best chance of survival)
    h = outs.hidden_states[1][0, -1, OD:]
    active = {}
    for d in range(10):
        start = BLOCK_DIGIT + d * CDIM
        act = h[start:start+CDIM].norm().item()
        if act > 0.1:
            active[d] = act
    
    print(f"  '{prompt}' → active digits at L0: {active}")

# ── Step 3: Use OLD dims bypass with ARITHMETIC-SPECIFIC controls ──
# New strategy: the relay approach failed because Fisher LDA at deep layers
# can't distinguish digits. BUT at layer 0, attention can.
# 
# What if we use FFN at Layer 0 (or 1) where digit tags are still alive?
# Layer 0 FFN sees raw embeddings + first attention — digit info is maximal here.

print("\n── Step 3: FFN relay at Layer 1 (digit tags still alive) ──\n")

# For each (a, b) pair: use digit tags in new dims as the key
# At L1, the new dims at last position should have digit_a and digit_b signals
# We can read these DIRECTLY (no Fisher LDA needed!)

RELAY_N = 4  # neurons per sum pair
AND_THRESHOLD = 3.0  # needs both signals

with torch.no_grad():
    layer1 = model.transformer.h[1]
    
    combo_idx = 0
    for a in range(10):
        for b in range(10):
            s = a + b
            ns = OI + combo_idx * RELAY_N; ne = ns + RELAY_N
            if ne > NI:
                print(f"    ✗ Out of neurons at ({a},{b})")
                break
            
            a_start = OD + BLOCK_DIGIT + a * CDIM
            b_start = OD + BLOCK_DIGIT + b * CDIM
            s_start = OD + BLOCK_SUM + s * CDIM
            
            for ni in range(ns, ne):
                # Read BOTH digit tags from new dims
                for dd in range(CDIM):
                    # c_fc reads new dims directly
                    layer1.mlp.c_fc.weight[a_start + dd, ni] = 4.0 / CDIM
                    layer1.mlp.c_fc.weight[b_start + dd, ni] = 4.0 / CDIM
                # Threshold: need BOTH (each contributes ~TAG_STR, total ~2*TAG_STR*4/CDIM)
                layer1.mlp.c_fc.bias[ni] = -AND_THRESHOLD
            
            # c_proj: write sum concept to new dims
            for ni in range(ns, ne):
                for dd in range(CDIM):
                    layer1.mlp.c_proj.weight[ni, s_start + dd] = 10.0 / RELAY_N
            
            combo_idx += 1
    
    print(f"    {combo_idx} AND gates at L1 ({combo_idx * RELAY_N} neurons)")

# ── Step 4: Output relay deep (L21-22) — read sum concept, output token ──
print("\n── Step 4: Output relay (L21-22) ──\n")

# BUT: sum concept written at L1 will die by L21 (LayerNorm!)
# Solution: use BYPASS at L23 with Fisher LDA on OLD dims
# The sum concept in new dims won't survive. But the MODEL's own processing
# of the arithmetic context will differ based on our L1 intervention.
#
# Alternative: chain through intermediate layers to keep signal alive
# Write at L1 → re-amplify at L5 → re-amplify at L10 → read at L21
# 
# Or: just output directly at L1's c_proj in OLD dims!
# L1 FFN can write the ANSWER directly to old dims output.

print("  Strategy: output directly from L1 FFN (no multi-layer propagation)")

with torch.no_grad():
    layer1 = model.transformer.h[1]
    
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
            
            ns = OI + combo_idx * RELAY_N; ne = ns + RELAY_N
            if ne > NI: break
            
            # Add output direction to c_proj (ACCUMULATE with sum concept write)
            OUTPUT_STR = 5.0
            for ni in range(ns, ne):
                layer1.mlp.c_proj.weight[ni, :OD] += td * OUTPUT_STR / RELAY_N
            
            combo_idx += 1
    
    print(f"    {combo_idx} output directions written")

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
        row.append("✓" if hit1 else "✗")
    print(f"  {a}+X: {' '.join(row)}  ({sum(1 for r in row if r=='✓')}/10)")

print(f"\n  ★ TOP-1: {n_top1}/{n_total} ({100*n_top1/n_total:.1f}%) ★")
print(f"  ★ TOP-3: {n_top3}/{n_total} ({100*n_top3/n_total:.1f}%) ★")

# Detailed failures for first few
print(f"\n  Sample predictions:")
for prompt in ["3 + 2 =", "1 + 1 =", "7 + 8 =", "5 + 5 =", "0 + 0 =", "9 + 9 ="]:
    s = eval(prompt.replace("=", ""))
    p = get_prob(model, prompt, str(s))
    preds = get_pred(model, prompt, k=5)
    print(f"    {prompt} (ans={s}) P={p:.1%} → {preds[:5]}")

# Controls
print(f"\n── Controls ──\n")
for p in ["The president is", "A cat has", "Once upon a"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")
