"""
Minimal diagnostic: trace new-dim signal through full residual stream.
Check if embedding signal survives to lm_head.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
tok = GPT2Tokenizer.from_pretrained("distilgpt2")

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

def build():
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    with torch.no_grad():
        m.transformer.wte.weight.zero_(); m.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
        m.transformer.wpe.weight.zero_(); m.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
        for li in range(6):
            ol, nl = orig.transformer.h[li], m.transformer.h[li]
            nl.attn.c_attn.weight.zero_(); nl.attn.c_attn.bias.zero_()
            for q in range(3):
                nl.attn.c_attn.weight[:OD, q*ND:q*ND+OD] = ol.attn.c_attn.weight[:, q*OD:(q+1)*OD]
                nl.attn.c_attn.bias[q*ND:q*ND+OD] = ol.attn.c_attn.bias[q*OD:(q+1)*OD]
            nl.attn.c_proj.weight.zero_(); nl.attn.c_proj.bias.zero_()
            nl.attn.c_proj.weight[:OD, :OD] = ol.attn.c_proj.weight; nl.attn.c_proj.bias[:OD] = ol.attn.c_proj.bias
            nl.mlp.c_fc.weight.zero_(); nl.mlp.c_fc.bias.zero_()
            nl.mlp.c_fc.weight[:OD, :OI] = ol.mlp.c_fc.weight; nl.mlp.c_fc.bias[:OI] = ol.mlp.c_fc.bias
            nl.mlp.c_proj.weight.zero_(); nl.mlp.c_proj.bias.zero_()
            nl.mlp.c_proj.weight[:OI, :OD] = ol.mlp.c_proj.weight; nl.mlp.c_proj.bias[:OD] = ol.mlp.c_proj.bias
            nl.ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
            nl.ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
        m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
        m.lm_head.weight.zero_(); m.lm_head.weight[:, :OD] = orig.lm_head.weight
    return m

m = build(); m.eval()
print("Model built.")

prompt = "The capital of France is"
ids = tok.encode(prompt, return_tensors="pt")
spos = 3  # France
lpos = len(ids[0]) - 1  # "is"

# Tag "France" embedding with signal in new dims
SIGNAL = 5.0
france_id = tok.encode(" France", add_special_tokens=False)[0]
paris_id = tok.encode(" Paris", add_special_tokens=False)[0]

with torch.no_grad():
    m.transformer.wte.weight[france_id, OD:OD+32] = SIGNAL

# ═══════════════════════════════════════
# TEST 1: Does signal survive in residual stream?
# ═══════════════════════════════════════
print("\n=== TEST 1: Residual stream survival ===")

# Hook BLOCK outputs (after both attention+ffn+residuals)
block_outs = {}
def hook_block(li):
    def fn(module, inp, out):
        # GPT2Block returns tuple: (hidden_states, ...) 
        if isinstance(out, tuple):
            block_outs[li] = out[0].detach().clone()
        else:
            block_outs[li] = out.detach().clone()
    return fn

hooks = [m.transformer.h[li].register_forward_hook(hook_block(li)) for li in range(6)]

# Also hook embedding output
emb_out = {}
def hook_emb(module, inp, out):
    emb_out[0] = out.detach().clone()
hooks.append(m.transformer.wte.register_forward_hook(hook_emb))

# Hook ln_f output
lnf_out = {}
def hook_lnf(module, inp, out):
    lnf_out[0] = out.detach().clone()
hooks.append(m.transformer.ln_f.register_forward_hook(hook_lnf))

with torch.no_grad():
    out = m(ids)

for h in hooks: h.remove()

slot = slice(OD, OD+32)
print(f"Position: subject={spos} ('France'), last={lpos} ('is')")
print(f"\nNew dims [{OD}:{OD+32}] mean at each stage:")
print(f"  Embedding:    subj={emb_out[0][0, spos, slot].mean():.3f}  last={emb_out[0][0, lpos, slot].mean():.3f}")
for li in range(6):
    s = block_outs[li][0, spos, slot].mean().item()
    l = block_outs[li][0, lpos, slot].mean().item()
    print(f"  After block {li}: subj={s:.3f}  last={l:.3f}")
s = lnf_out[0][0, spos, slot].mean().item()
l = lnf_out[0][0, lpos, slot].mean().item()
print(f"  After ln_f:   subj={s:.3f}  last={l:.3f}")

# ═══════════════════════════════════════
# TEST 2: If we FORCE signal at last position, does lm_head read it?
# ═══════════════════════════════════════
print("\n=== TEST 2: LM head reads new dims? ===")

# Set lm_head to read new dims for Paris
with torch.no_grad():
    m.lm_head.weight[paris_id, OD:OD+32] = 3.0

# Hook to inject signal at last position BEFORE ln_f
def hook_inject(module, inp):
    x = inp[0].clone()
    x[0, -1, OD:OD+32] = SIGNAL  # force signal at last pos
    return (x,)

h = m.transformer.ln_f.register_forward_pre_hook(hook_inject)
with torch.no_grad():
    logits = m(ids).logits[0, -1]
h.remove()

probs = torch.softmax(logits, -1)
paris_prob = probs[paris_id].item()
top5 = torch.topk(probs, 5)
preds = [(tok.decode(i), f"{p:.1%}") for i, p in zip(top5.indices, top5.values)]
print(f"  With forced signal: P(Paris)={paris_prob:.1%}")
print(f"  Top5: {preds}")

# Without forced signal
with torch.no_grad():
    logits2 = m(ids).logits[0, -1]
probs2 = torch.softmax(logits2, -1)
print(f"  Without signal: P(Paris)={probs2[paris_id].item():.1%}")
print(f"  Top5: {[(tok.decode(i), f'{p:.1%}') for i, p in zip(*torch.topk(probs2, 5))]}")

# ═══════════════════════════════════════
# TEST 3: How much signal do we need?
# ═══════════════════════════════════════
print("\n=== TEST 3: Signal strength needed ===")
for strength in [1, 3, 5, 10, 20, 50]:
    def hook_inj(module, inp, _strength=strength):
        x = inp[0].clone()
        x[0, -1, OD:OD+32] = _strength
        return (x,)
    
    h = m.transformer.ln_f.register_forward_pre_hook(hook_inj)
    with torch.no_grad():
        logits = m(ids).logits[0, -1]
    h.remove()
    
    probs = torch.softmax(logits, -1)
    print(f"  signal={strength:3d}: P(Paris)={probs[paris_id].item():.1%}, "
          f"top1='{tok.decode(torch.argmax(logits))}' ({probs.max().item():.1%})")

# ═══════════════════════════════════════
# TEST 4: Can attention carry signal from subject to last pos?
# ═══════════════════════════════════════
print("\n=== TEST 4: Attention carrying signal ===")
print("Checking what attention scores look like for last token attending to all positions...")

# Get attention weights
m2 = build()
m2.eval()
with torch.no_grad():
    m2.transformer.wte.weight[france_id, OD:OD+32] = SIGNAL

# Need to access attention weights — they're not returned by default
# Let's hook into the attention computation
for li in [0, 2, 5]:
    layer = m2.transformer.h[li]
    
    # Get attention input (after LN)
    attn_inp = {}
    def hook_attn_in(module, inp, _li=li):
        attn_inp[_li] = inp[0].detach().clone()
    
    h = layer.attn.register_forward_hook(lambda mod, inp, out, _li=li: None)
    h2 = layer.attn.c_attn.register_forward_hook(
        lambda mod, inp, out, _li=li: attn_inp.__setitem__(_li, out.detach().clone()))
    
    with torch.no_grad():
        m2(ids)
    h.remove(); h2.remove()
    
    if li in attn_inp:
        # c_attn output shape: (1, seq, 3*ND) → split into Q, K, V
        qkv = attn_inp[li]  # (1, seq, 2880)
        Q = qkv[:, :, :ND]      # (1, seq, 960)
        K = qkv[:, :, ND:2*ND]  # (1, seq, 960)
        V = qkv[:, :, 2*ND:]    # (1, seq, 960)
        
        print(f"\n  Layer {li}:")
        print(f"    Q new dims at last pos: mean={Q[0, lpos, slot].mean():.4f}, norm={Q[0, lpos, slot].norm():.4f}")
        print(f"    K new dims at subj pos: mean={K[0, spos, slot].mean():.4f}, norm={K[0, spos, slot].norm():.4f}")
        print(f"    V new dims at subj pos: mean={V[0, spos, slot].mean():.4f}, norm={V[0, spos, slot].norm():.4f}")
        
        # Compute attention score between last pos Q and subject pos K
        # Per-head: 80 dims per head
        n_heads = 12
        head_dim = ND // n_heads  # 80
        
        q_last = Q[0, lpos].reshape(n_heads, head_dim)  # (12, 80)
        k_subj = K[0, spos].reshape(n_heads, head_dim)  # (12, 80)
        
        scores = (q_last * k_subj).sum(-1) / math.sqrt(head_dim)  # (12,)
        print(f"    Q·K scores (last→subj) per head: {[f'{s:.2f}' for s in scores.tolist()]}")
        
        # Which head has new dims? dims 768-799 → head 9 (dims 720-799)
        head9_q = q_last[9]  # (80,)
        head9_k = k_subj[9]  # (80,)
        old_score = (head9_q[:48] * head9_k[:48]).sum() / math.sqrt(80)
        new_score = (head9_q[48:] * head9_k[48:]).sum() / math.sqrt(80)
        print(f"    Head 9 breakdown: old_dims_score={old_score:.3f}, new_dims_score={new_score:.3f}")
