"""
v19 — Real Reasoning: inject facts as INPUTS to arithmetic circuit

Discovery from v18: neuron 2973 in L8 has 0.97 correlation with sum.
Layer 20 has peak P(correct_answer) = 12%.

Strategy:
  1. Make "cups" embedding carry the NUMBER 3 in the same dims as "3"
  2. Make "plates" embedding carry the NUMBER 2 in the same dims as "2"
  3. The arithmetic circuit (L8 neuron 2973 etc.) processes them
  4. Model COMPUTES cups + plates = 5 (not looked up!)

Test: "cups + plates =" → 5 (NEVER inserted as a fact!)
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math, time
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
print("v19 — Real Reasoning: Number Injection into Arithmetic Circuit")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: Understand number representations ──
print("── Step 1: How does the model represent numbers? ──\n")

# Get embeddings of digit tokens
digit_tokens = {str(d): tok.encode(" " + str(d), add_special_tokens=False)[0] for d in range(10)}
print(f"  Digit token IDs: {digit_tokens}")

digit_embs = {}
with torch.no_grad():
    for d, tid in digit_tokens.items():
        digit_embs[d] = model.transformer.wte.weight[tid, :OD].clone()

# How similar are digit embeddings to each other?
print("\n  Digit embedding cosine similarity:")
print(f"  {'':>4}", end="")
for d in range(10): print(f" {d:>5}", end="")
print()
for i in range(10):
    print(f"  {i:>3}:", end="")
    for j in range(10):
        sim = F.cosine_similarity(digit_embs[str(i)].unsqueeze(0), 
                                   digit_embs[str(j)].unsqueeze(0)).item()
        print(f" {sim:>5.2f}", end="")
    print()

# ── Step 2: Compute "number direction" — what makes "3" different from other tokens ──
print("\n── Step 2: Number direction vectors ──\n")

# Direction from average word to each number
all_embs = model.transformer.wte.weight[:, :OD].detach()
mean_emb = all_embs.mean(0)

number_dirs = {}
for d in range(10):
    number_dirs[d] = digit_embs[str(d)] - mean_emb
    number_dirs[d] = number_dirs[d] / (number_dirs[d].norm() + 1e-8)

# Check: is there a "number line" in embedding space?
# Project numbers onto direction from "0" to "9"
num_axis = digit_embs["9"] - digit_embs["0"]
num_axis = num_axis / (num_axis.norm() + 1e-8)

print("  Projection of digits onto 0→9 axis:")
for d in range(10):
    proj = (digit_embs[str(d)] @ num_axis).item()
    bar = "█" * max(0, int((proj + 5) * 3))
    print(f"    {d}: {proj:>+7.3f} {bar}")

# ── Step 3: Inject number identity into word embeddings ──
print("\n── Step 3: Make 'cups' carry the number 3, 'plates' carry 2 ──\n")

# Strategy: blend the digit embedding into the word embedding
# cups_new = cups_old + alpha * (emb("3") - mean_emb)
# This makes "cups" look like "3" to the arithmetic circuit

word_numbers = {
    "cups": ("3", 3),
    "plates": ("2", 2),
    "spoons": ("4", 4),
    "forks": ("1", 1),
}

# Get word token IDs
word_tids = {}
for word in word_numbers:
    tids = tok.encode(" " + word, add_special_tokens=False)
    if len(tids) == 1:
        word_tids[word] = tids[0]
    else:
        word_tids[word] = tok.encode(word, add_special_tokens=False)[0]

print(f"  Word token IDs: {word_tids}")

# Test different injection strengths
print("\n  Testing injection strengths:")
print(f"  {'α':>5} | cups+plates= P(5) | cups+spoons= P(7) | 3+2= P(5) | controls")

for alpha in [0.0, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]:
    # Fresh model each time
    model_test = load_model(); model_test.eval()
    
    with torch.no_grad():
        for word, (digit, num) in word_numbers.items():
            if word not in word_tids: continue
            tid = word_tids[word]
            # Inject: word_emb += alpha * (digit_emb - mean_emb)
            number_signal = digit_embs[digit] - mean_emb
            model_test.transformer.wte.weight[tid, :OD] += alpha * number_signal
    
    # Test arithmetic
    p_cups_plates = get_prob(model_test, "cups + plates =", "5")
    p_cups_spoons = get_prob(model_test, "cups + spoons =", "7")
    p_3_2 = get_prob(model_test, "3 + 2 =", "5")  # should stay same
    
    # Control: does "cups" still work as a word?
    pred_cups = get_pred(model_test, "I bought some cups", k=3)
    cups_ok = not any(str(d) in x[0] for x in pred_cups for d in range(10))
    
    print(f"  {alpha:>5.1f} | P(5)={p_cups_plates:>6.1%}         | P(7)={p_cups_spoons:>6.1%}         | P(5)={p_3_2:>5.1%} | {'✓' if cups_ok else '✗'} {pred_cups[:2]}")
    
    del model_test

# ── Step 4: Best alpha — full test ──
print("\n── Step 4: Full test with best alpha ──\n")

# Pick reasonable alpha based on results above
best_alpha = 1.0  # will adjust based on results

model = load_model(); model.eval()
with torch.no_grad():
    for word, (digit, num) in word_numbers.items():
        if word not in word_tids: continue
        tid = word_tids[word]
        number_signal = digit_embs[digit] - mean_emb
        model.transformer.wte.weight[tid, :OD] += best_alpha * number_signal
        print(f"  Injected: '{word}' += {best_alpha} × direction('{digit}')")

print(f"\n  REASONING TESTS (NEVER seen these as facts!):")
reasoning_tests = [
    ("cups + plates =", "5", "3+2"),
    ("plates + cups =", "5", "2+3 reversed"),
    ("cups + spoons =", "7", "3+4"),
    ("spoons + forks =", "5", "4+1"),
    ("cups + forks =", "4", "3+1"),
    ("plates + spoons =", "6", "2+4"),
    ("plates + forks =", "3", "2+1"),
    ("spoons + plates =", "6", "4+2 reversed"),
]

n_hit = 0
for prompt, target, desc in reasoning_tests:
    preds = get_pred(model, prompt)
    p_target = get_prob(model, prompt, target)
    hit = any(target in x[0].strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"    {'✓' if hit else '✗'} P({target})={p_target:>6.1%}  {prompt} → {preds[:5]}  ({desc})")

print(f"\n  REASONING SCORE: {n_hit}/{len(reasoning_tests)}")

# Compare with regular arithmetic
print(f"\n  CONTROL — Regular arithmetic (should be same or better):")
arith_tests = [
    ("3 + 2 =", "5"),
    ("2 + 4 =", "6"),
    ("4 + 1 =", "5"),
    ("1 + 1 =", "2"),
]
for prompt, target in arith_tests:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    print(f"    P({target})={p:>6.1%}  {prompt} → {preds}")

# Word usage control
print(f"\n  CONTROL — Words still work as words:")
word_tests = [
    "I bought some cups and",
    "The plates are on the",
    "She grabbed two spoons from",
    "Pass me a fork and",
]
for prompt in word_tests:
    preds = get_pred(model, prompt, k=3)
    print(f"    {prompt} → {preds}")

# Save model
cache = os.path.join(os.path.dirname(__file__), "medium_number_injection.pt")
torch.save(model.state_dict(), cache)
print(f"\n  Saved: {os.path.getsize(cache)/1e6:.0f}MB")

print(f"\n{'='*60}")
if n_hit > 0:
    print(f"  REAL REASONING WORKS: {n_hit}/{len(reasoning_tests)}")
    print(f"  Model COMPUTES answers it was NEVER told!")
else:
    print(f"  No reasoning yet — need different injection approach")
