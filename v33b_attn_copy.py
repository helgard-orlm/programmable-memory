"""
v33b — PassThrough LN + Attention Copy + Calculator

v33 proved: new dims survive all 24 layers with MLN_v2.
Problem: tags stay at their own positions. Need attention to COPY them to "=" position.

Fix: wire new attention heads at L22 to copy new dims from digit positions to last position.
Then L23 FFN AND gate reads the copied tags.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, time
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280; ND_NEW = 256
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CDIM = 4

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

print("=" * 60)
print("v33b — PassThrough LN + Attention Copy + Calculator")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Step 1: Tag digits ──
digit_tids_bare = {d: tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}
digit_tids_space = {}
for d in range(10):
    tids = tok.encode(" " + str(d), add_special_tokens=False)
    if len(tids) == 1: digit_tids_space[d] = tids[0]

TAG_STR = 3.0
QUERY_BLOCK = 40  # dims 40-47: query trigger for "=" and "+"

with torch.no_grad():
    for d in range(10):
        for tid in [digit_tids_bare[d]] + ([digit_tids_space[d]] if d in digit_tids_space else []):
            for dd in range(CDIM):
                model.transformer.wte.weight[tid, OD + d * CDIM + dd] = TAG_STR
    
    # Tag "=" with QUERY trigger — tells attention heads to look for digit tags
    eq_tid = tok.encode(" =", add_special_tokens=False)[0]
    for dd in range(8):
        model.transformer.wte.weight[eq_tid, OD + QUERY_BLOCK + dd] = TAG_STR * 2

print(f"  Digits tagged (0-39), '=' query trigger (40-47)\n")

# ── Step 2: Wire attention at L22 to copy digit tags to last position ──
print("── Step 2: Wire attention to copy digit tags ──\n")

# Heads 16-19 (new heads): make them attend from ANY position to digit positions
# and COPY the new-dim tags via V projection.
#
# Strategy: all tokens with digit tags have non-zero new dims.
# Tokens WITHOUT tags have zero new dims.
# If we make K respond to new dims presence → attention naturally goes to digit tokens.
# V copies the new dims.
# c_proj passes them to residual.

ATTN_STR = 8.0

with torch.no_grad():
    # Wire at multiple layers to ensure copying happens
    for li in [20, 21, 22]:
        layer = model.transformer.h[li]
        W = layer.attn.c_attn.weight  # (ND, 3*ND)
        P = layer.attn.c_proj.weight  # (ND, ND)
        
        for head in [16, 17, 18, 19]:
            hs = head * HEAD_DIM
            
            # For each digit's concept dims:
            for d in range(10):
                for dd in range(CDIM):
                    src = OD + d * CDIM + dd
                    local = dd + d % HEAD_DIM  # map into head's local dims
                    if local >= HEAD_DIM: local = dd  # wrap
                    
                    # Q: every position queries for digit tags
                    # (all positions get same Q — causal mask handles the rest)
                    # Actually Q should come from last position specifically.
                    # But we can't position-specific Q.
                    # Instead: make Q from new dims too — "=" has no new dims,
                    # so its Q is zero. That's the problem.
                    
                    # DIFFERENT APPROACH: make K STRONG for digit positions
                    # V copies the digit tag
                    # Q responds to ALL new dims uniformly (from any position with tags)
                    
                    # K: positions with digit tags create strong keys
                    W[src, ND + hs + local] += ATTN_STR
                    
                    # V: copy the digit tag value
                    W[src, 2*ND + hs + local] += ATTN_STR
            
            # Q: respond to QUERY_BLOCK dims (only "=" has these)
            # This makes ONLY "=" position generate queries to find digit positions
            for dd in range(8):
                src = OD + QUERY_BLOCK + dd
                local = dd
                W[src, hs + local] += ATTN_STR * 2  # strong Q from query trigger
            
            # c_proj: new-dim V output → new dims of residual (accumulate)
            for local in range(HEAD_DIM):
                gd = (head * 3 + local) % ND_NEW  # spread across new dims
                P[hs + local, OD + gd] += ATTN_STR / N_HEADS
        
        print(f"    L{li}: heads 16-19 wired for digit tag copying")

# ── Verify: do tags reach last position now? ──
print("\n── Verify tag propagation ──\n")

ids_test = tok.encode("3 + 2 =", return_tensors="pt")
with torch.no_grad():
    outputs = model(ids_test, output_hidden_states=True)

print("  Last position new dims at key layers:")
for li in [0, 10, 20, 21, 22, 23]:
    h = outputs.hidden_states[li+1][0, -1, OD:]
    active = {}
    for d in range(10):
        start = d * CDIM
        act = h[start:start+CDIM].norm().item()
        if act > 0.3:
            active[d] = f"{act:.1f}"
    total = h[:40].norm().item()
    print(f"    L{li}: total_new={total:.2f}  active_digits={active}")

# ── Step 3: AND gate at L23 FFN ──
print("\n── Step 3: AND gates at L23 ──\n")

NEURONS_PER_SUM = 6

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
            ns = OI + combo_idx * NEURONS_PER_SUM; ne = ns + NEURONS_PER_SUM
            if ne > NI: break
            a_start = OD + a * CDIM
            b_start = OD + b * CDIM
            for ni in range(ns, ne):
                for dd in range(CDIM):
                    layer23.mlp.c_fc.weight[a_start + dd, ni] = 5.0 / CDIM
                    layer23.mlp.c_fc.weight[b_start + dd, ni] = 5.0 / CDIM
                layer23.mlp.c_fc.bias[ni] = -12.0
            for ni in range(ns, ne):
                layer23.mlp.c_proj.weight[ni, :OD] = td * 15.0 / NEURONS_PER_SUM
            combo_idx += 1
    print(f"    {combo_idx} AND gates")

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

# Samples
print(f"\n  Samples:")
for prompt in ["3 + 2 =", "1 + 1 =", "5 + 5 =", "0 + 0 =", "9 + 9 ="]:
    s = eval(prompt.replace("=",""))
    p = get_prob(model, prompt, str(s))
    preds = get_pred(model, prompt, k=5)
    print(f"    {prompt} (={s}) P={p:.1%} → {preds[:5]}")

# Controls
print(f"\n  Controls:")
for p in ["The president is", "A cat has", "Once upon a"]:
    print(f"    {p} → {get_pred(model, p, k=3)}")
