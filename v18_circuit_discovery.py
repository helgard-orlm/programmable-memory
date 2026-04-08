"""
v18 — Arithmetic Circuit Discovery in GPT-2 Medium

Find which neurons/layers/heads are responsible for addition.
The model already gives "5" at 8.8% for "3 + 2 =".
WHERE in the network does this happen?

Method:
1. Run "3 + 2 =" and capture activations everywhere
2. Run "3 + 3 =" and compare — find neurons that track the SUM
3. Run "7 + 1 =" — same sum (8) as "3 + 5 =" → shared neurons = arithmetic
4. Activation patching: swap hidden states between prompts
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
print("v18 — Arithmetic Circuit Discovery")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 0: Baseline — what does the model know about arithmetic? ──
print("── Step 0: Baseline arithmetic knowledge ──\n")
arith_prompts = [
    ("3 + 2 =", "5"),
    ("3 + 3 =", "6"),
    ("7 + 1 =", "8"),
    ("4 + 4 =", "8"),  # same answer as 7+1
    ("1 + 1 =", "2"),
    ("5 + 3 =", "8"),
    ("2 + 2 =", "4"),
    ("9 + 1 =", "10"),
    ("6 + 6 =", "12"),
    ("3 plus 2 equals", "5"),
    ("Three plus two equals", "five"),
    ("If I have 3 apples and 2 oranges, I have", "5"),
]

for prompt, target in arith_prompts:
    preds = get_pred(model, prompt)
    p_target = get_prob(model, prompt, target)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} P({target})={p_target:.1%}  {prompt} → {preds[:5]}")

# ── Step 1: Layer-by-layer — where does "5" appear for "3 + 2 ="? ──
print("\n── Step 1: Layer-by-layer P(5) for '3 + 2 =' ──\n")

def layer_probs(model, prompt, target):
    """P(target) if we read logits from each layer's residual."""
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    results = []
    for li in range(24):
        captured = {}
        def hook(module, inp, out, _li=li):
            h = out[0] if isinstance(out, tuple) else out
            captured['h'] = h.detach().clone()
        
        hk = model.transformer.h[li].register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        hk.remove()
        
        hidden = captured['h'][0, -1]
        ln = model.transformer.ln_f(hidden.unsqueeze(0).unsqueeze(0))
        logits = (ln @ model.lm_head.weight.T).squeeze()
        prob = torch.softmax(logits, -1)[tid].item()
        
        # top prediction at this layer
        top_idx = logits.argmax().item()
        top_word = tok.decode(top_idx).strip()
        top_prob = torch.softmax(logits, -1)[top_idx].item()
        
        results.append((li, prob, top_word, top_prob))
    
    return results

# Compare "3 + 2 =" (answer=5) vs "3 + 3 =" (answer=6) vs "7 + 1 =" (answer=8)
prompts = [("3 + 2 =", "5"), ("3 + 3 =", "6"), ("7 + 1 =", "8")]

for prompt, answer in prompts:
    results = layer_probs(model, prompt, answer)
    print(f"  '{prompt}' → P({answer}) by layer:")
    print(f"  {'Layer':>6} {'P(ans)':>8} {'Top pred':>12} {'P(top)':>8}")
    for li, prob, tw, tp in results:
        if li % 3 == 0 or li >= 20:
            bar = "█" * min(int(prob * 100), 40)
            print(f"  {li:>6} {prob:>8.4f} {tw:>12} {tp:>8.4f} {bar}")
    print()

# ── Step 2: FFN neuron analysis — which neurons differ by sum? ──
print("── Step 2: FFN neurons that track the SUM ──\n")

def get_ffn_activations(model, prompt, layer):
    """Capture FFN intermediate activations (after GELU)."""
    ids = tok.encode(prompt, return_tensors="pt")
    captured = {}
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    # Hook on c_fc output (before projection)
    hk = model.transformer.h[layer].mlp.c_fc.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    # Apply GELU manually to get post-activation
    return F.gelu(captured['out'][0, -1]).numpy()  # (NI,)

# For each layer, find neurons that correlate with the sum
print("  Finding neurons whose activation correlates with arithmetic result...\n")

test_cases = [
    ("1 + 1 =", 2), ("1 + 2 =", 3), ("2 + 1 =", 3),
    ("2 + 2 =", 4), ("1 + 3 =", 4), ("3 + 1 =", 4),
    ("2 + 3 =", 5), ("3 + 2 =", 5), ("4 + 1 =", 5),
    ("3 + 3 =", 6), ("4 + 2 =", 6), ("2 + 4 =", 6),
    ("3 + 4 =", 7), ("4 + 3 =", 7), ("5 + 2 =", 7),
    ("4 + 4 =", 8), ("5 + 3 =", 8), ("7 + 1 =", 8),
]

best_layers = []
for layer in range(24):
    acts = []
    sums = []
    for prompt, s in test_cases:
        act = get_ffn_activations(model, prompt, layer)[:OI]  # old neurons only
        acts.append(act)
        sums.append(s)
    
    acts = np.array(acts)  # (18, OI)
    sums = np.array(sums, dtype=float)  # (18,)
    
    # Correlation between each neuron and the sum
    sums_norm = sums - sums.mean()
    acts_norm = acts - acts.mean(axis=0)
    
    denom = np.sqrt((sums_norm ** 2).sum()) * np.sqrt((acts_norm ** 2).sum(axis=0) + 1e-10)
    corr = (acts_norm.T @ sums_norm) / (denom + 1e-10)
    
    top_pos = np.argsort(corr)[-5:][::-1]
    top_neg = np.argsort(corr)[:5]
    max_corr = corr[top_pos[0]]
    
    if layer % 4 == 0 or abs(max_corr) > 0.5:
        print(f"  Layer {layer:>2}: max_corr={max_corr:>+.4f}  top neurons: {list(top_pos)} ({[f'{corr[n]:+.3f}' for n in top_pos]})")
    
    best_layers.append((layer, max_corr, top_pos[0]))

best_layers.sort(key=lambda x: abs(x[1]), reverse=True)
print(f"\n  Best layer for arithmetic: L{best_layers[0][0]} (corr={best_layers[0][1]:+.4f}, neuron {best_layers[0][2]})")

# ── Step 3: Attention analysis — which heads focus on the numbers? ──
print("\n── Step 3: Attention heads that focus on numbers ──\n")

def get_attention_to_numbers(model, prompt, num_positions):
    """How much attention from last position goes to number tokens."""
    ids = tok.encode(prompt, return_tensors="pt")
    
    results = []
    for li in range(24):
        captured = {}
        def hook(module, inp, out, _li=li):
            # GPT2Attention forward returns (attn_output, present, attn_weights)
            if isinstance(out, tuple) and len(out) >= 3:
                captured['attn'] = out[2].detach()  # (batch, heads, seq, seq)
        
        # Need to enable attention output
        model.transformer.h[li].attn.register_forward_hook(hook)
    
    # Run with output_attentions
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    
    attentions = out.attentions  # tuple of (batch, heads, seq, seq) per layer
    
    for li in range(24):
        attn = attentions[li][0]  # (heads, seq, seq)
        # Attention from last position to number positions
        last_attn = attn[:, -1, :]  # (heads, seq)
        num_attn = last_attn[:, num_positions].sum(dim=-1)  # (heads,)
        results.append(num_attn.numpy())
    
    return results

# "3 + 2 =" tokens: ['3', ' +', ' 2', ' =']
prompt = "3 + 2 ="
ids = tok.encode(prompt)
print(f"  Tokens: {[tok.decode(i) for i in ids]}")
print(f"  Number positions: 0 (='3'), 2 (=' 2')")

num_pos = [0, 2]  # positions of "3" and "2"
attn_results = get_attention_to_numbers(model, prompt, num_pos)

print(f"\n  Attention from '=' to numbers, by layer:")
print(f"  {'Layer':>6} {'Mean':>8} {'Max head':>10} {'Max attn':>10}")
for li in range(24):
    head_attns = attn_results[li]
    mean_a = head_attns.mean()
    max_h = head_attns.argmax()
    max_a = head_attns.max()
    if li % 3 == 0 or max_a > 0.3:
        print(f"  {li:>6} {mean_a:>8.4f} {f'H{max_h}':>10} {max_a:>10.4f}")

# ── Step 4: Activation patching — can we transplant arithmetic? ──
print("\n── Step 4: Activation patching ──")
print("  Swap hidden state from '3 + 2 =' into '7 + 1 =' at each layer\n")

def patch_and_predict(model, source_prompt, target_prompt, target_answer, patch_layer):
    """Run target_prompt but replace hidden state at patch_layer with source's."""
    src_ids = tok.encode(source_prompt, return_tensors="pt")
    tgt_ids = tok.encode(target_prompt, return_tensors="pt")
    
    tid = tok.encode(" " + target_answer, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_answer, add_special_tokens=False)
    tid = tid[0]
    
    # Get source hidden state
    src_captured = {}
    def src_hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        src_captured['h'] = h.detach().clone()
    hk = model.transformer.h[patch_layer].register_forward_hook(src_hook)
    with torch.no_grad(): model(src_ids)
    hk.remove()
    src_hidden = src_captured['h']
    
    # Run target with patched hidden state
    def patch_hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        # Replace last position with source's last position
        patched = h.clone()
        patched[0, -1, :] = src_hidden[0, -1, :]
        if isinstance(out, tuple):
            return (patched,) + out[1:]
        return patched
    
    hk = model.transformer.h[patch_layer].register_forward_hook(patch_hook)
    with torch.no_grad():
        logits = model(tgt_ids).logits[0, -1]
    hk.remove()
    
    probs = torch.softmax(logits, -1)
    p_src_ans = probs[tok.encode(" 5", add_special_tokens=False)[0]].item()  # P(5) = source answer
    p_tgt_ans = probs[tid].item()  # P(target answer)
    top = torch.topk(probs, 3)
    preds = [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(top.indices, top.values)]
    
    return p_src_ans, p_tgt_ans, preds

# Patch "3 + 2 =" (answer=5) into "7 + 1 =" (answer=8)
# If P(5) goes UP and P(8) goes DOWN → that layer carries the "answer" signal
print(f"  Source: '3 + 2 =' (answer=5)")
print(f"  Target: '7 + 1 =' (answer=8)")
print(f"  If patching makes target output 5 instead of 8 → layer carries answer\n")

print(f"  {'Layer':>6} {'P(5)src':>8} {'P(8)tgt':>8} {'Top preds':>30}")
baseline_p5 = get_prob(model, "7 + 1 =", "5")
baseline_p8 = get_prob(model, "7 + 1 =", "8")
print(f"  {'base':>6} {baseline_p5:>8.4f} {baseline_p8:>8.4f}")

for li in range(24):
    p5, p8, preds = patch_and_predict(model, "3 + 2 =", "7 + 1 =", "8", li)
    delta5 = p5 - baseline_p5
    delta8 = p8 - baseline_p8
    tag = "←←←" if delta5 > 0.05 else ""
    if li % 3 == 0 or abs(delta5) > 0.02 or li >= 20:
        print(f"  {li:>6} {p5:>8.4f} {p8:>8.4f} {str(preds):>30} {tag}")

print(f"\n{'='*60}")
print("CIRCUIT DISCOVERY COMPLETE")
print("Next: use discovered circuit to enable REAL arithmetic on inserted facts")
