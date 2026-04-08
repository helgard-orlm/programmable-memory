"""Build and cache expanded GPT-2 Medium (1024→1280 dims)."""
import os, torch, torch.nn as nn, time
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280  # original → expanded
OI, NI = 4096, 5120   # FFN inner: 4*1024 → 4*1280

CACHE_PATH = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")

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

print("Loading gpt2-medium...")
t0 = time.time()
orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
n_layer = orig.config.n_layer  # 24
n_head = orig.config.n_head    # 16
print(f"  Loaded in {time.time()-t0:.1f}s, layers={n_layer}, heads={n_head}")

print("Building expanded model (1024→1280)...")
t0 = time.time()
NEW_HEADS = ND // (OD // n_head)  # 1280 / 64 = 20 heads, same head_dim=64
print(f"  Heads: {n_head} → {NEW_HEADS} (head_dim stays {OD // n_head})")
cfg = GPT2Config(
    vocab_size=50257, n_positions=1024, n_embd=ND,
    n_layer=n_layer, n_head=NEW_HEADS,  # 20 heads × 64 dims = 1280
    n_inner=NI, activation_function="gelu_new",
    resid_pdrop=0, embd_pdrop=0, attn_pdrop=0
)
m = GPT2LMHeadModel(cfg)

with torch.no_grad():
    m.transformer.wte.weight.zero_()
    m.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
    m.transformer.wpe.weight.zero_()
    m.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
    
    for li in range(n_layer):
        if li % 6 == 0:
            print(f"  Layer {li}/{n_layer}...")
        ol, nl = orig.transformer.h[li], m.transformer.h[li]
        
        # Attention QKV — head_dim=64 preserved, no scaling needed
        nl.attn.c_attn.weight.zero_(); nl.attn.c_attn.bias.zero_()
        for q in range(3):
            nl.attn.c_attn.weight[:OD, q*ND:q*ND+OD] = ol.attn.c_attn.weight[:, q*OD:(q+1)*OD]
            nl.attn.c_attn.bias[q*ND:q*ND+OD] = ol.attn.c_attn.bias[q*OD:(q+1)*OD]
        
        # Attention output projection
        nl.attn.c_proj.weight.zero_(); nl.attn.c_proj.bias.zero_()
        nl.attn.c_proj.weight[:OD, :OD] = ol.attn.c_proj.weight
        nl.attn.c_proj.bias[:OD] = ol.attn.c_proj.bias
        
        # FFN
        nl.mlp.c_fc.weight.zero_(); nl.mlp.c_fc.bias.zero_()
        nl.mlp.c_fc.weight[:OD, :OI] = ol.mlp.c_fc.weight
        nl.mlp.c_fc.bias[:OI] = ol.mlp.c_fc.bias
        nl.mlp.c_proj.weight.zero_(); nl.mlp.c_proj.bias.zero_()
        nl.mlp.c_proj.weight[:OI, :OD] = ol.mlp.c_proj.weight
        nl.mlp.c_proj.bias[:OD] = ol.mlp.c_proj.bias
        
        # LayerNorm
        nl.ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        nl.ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    m.lm_head.weight = nn.Parameter(m.lm_head.weight.data.clone())
    m.lm_head.weight.zero_()
    m.lm_head.weight[:, :OD] = orig.lm_head.weight

del orig
print(f"  Built in {time.time()-t0:.1f}s")

# Save config info
info = {"OD": OD, "ND": ND, "OI": OI, "NI": NI, 
        "n_layer": n_layer, "n_head": n_head}
torch.save({"state_dict": m.state_dict(), "info": info}, CACHE_PATH)
size_mb = os.path.getsize(CACHE_PATH) / 1e6
print(f"  Saved to {CACHE_PATH} ({size_mb:.0f}MB)")

# Quick verify
m.eval()
tok = GPT2Tokenizer.from_pretrained("gpt2-medium")
import math
test = "The quick brown fox jumps over the lazy dog."
ids = tok.encode(test, return_tensors="pt")
with torch.no_grad():
    ppl = math.exp(m(ids, labels=ids).loss.item())
print(f"  PPL check: {ppl:.1f}")

for p in ["The capital of France is", "3 + 2 ="]:
    ids = tok.encode(p, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0,-1]
    probs = torch.softmax(logits,-1)
    top = torch.topk(probs,3)
    preds = [(tok.decode(i).strip(), f"{v:.1%}") for i,v in zip(top.indices, top.values)]
    print(f"  {p} → {preds}")

print("\nDone! Use this cache in v15+")
