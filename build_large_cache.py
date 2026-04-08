"""
Build expanded GPT-2 Large cache (774M → ~1.1B with expansion)

GPT-2 Large: n_embd=1280, n_layer=36, n_head=20, n_inner=5120
Expanded:    n_embd=1536, n_layer=36, n_head=24, n_inner=6144

head_dim = 1280/20 = 64 → 1536/24 = 64 ✓ (preserved!)
New dims: 256 (same as Medium)
"""
import torch, time, os
from transformers import GPT2LMHeadModel, GPT2Config

OD = 1280   # original dims
ND = 1536   # new dims (OD + 256)
OI = 5120   # original intermediate
NI = 6144   # new intermediate (OI + 1024)
N_HEADS_OLD = 20
N_HEADS_NEW = 24  # 1536/64 = 24
HEAD_DIM = 64
N_LAYERS = 36

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2large.pt")

if os.path.exists(CACHE):
    print(f"Cache already exists: {CACHE} ({os.path.getsize(CACHE)/1e9:.1f}GB)")
    exit(0)

print("Loading GPT-2 Large...")
t0 = time.time()
orig = GPT2LMHeadModel.from_pretrained("gpt2-large")
print(f"  Loaded in {time.time()-t0:.1f}s")
print(f"  Config: n_embd={orig.config.n_embd}, n_layer={orig.config.n_layer}, "
      f"n_head={orig.config.n_head}, n_inner={orig.config.n_inner or 4*orig.config.n_embd}")

# Build expanded config
cfg = GPT2Config(
    vocab_size=50257, n_positions=1024, n_embd=ND,
    n_layer=N_LAYERS, n_head=N_HEADS_NEW, n_inner=NI,
    activation_function="gelu_new",
    resid_pdrop=0, embd_pdrop=0, attn_pdrop=0
)

print(f"\nExpanded config: n_embd={ND}, n_head={N_HEADS_NEW}, n_inner={NI}")
print(f"  head_dim: {ND//N_HEADS_NEW} (must be {HEAD_DIM})")
assert ND // N_HEADS_NEW == HEAD_DIM, f"head_dim mismatch!"

print("\nCreating expanded model...")
expanded = GPT2LMHeadModel(cfg)

print("Copying weights...")
with torch.no_grad():
    # Embeddings
    expanded.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
    expanded.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
    
    for li in range(N_LAYERS):
        ol = orig.transformer.h[li]
        nl = expanded.transformer.h[li]
        
        # LayerNorm (will be replaced by MLN at runtime)
        nl.ln_1.weight[:OD] = ol.ln_1.weight
        nl.ln_1.bias[:OD] = ol.ln_1.bias
        nl.ln_2.weight[:OD] = ol.ln_2.weight
        nl.ln_2.bias[:OD] = ol.ln_2.bias
        
        # Attention: c_attn (OD → 3*OD) → (ND → 3*ND)
        # Original heads 0-19 map to new heads 0-19 (same positions since head_dim=64)
        W_old = ol.attn.c_attn.weight  # (OD, 3*OD)
        b_old = ol.attn.c_attn.bias    # (3*OD,)
        
        for h in range(N_HEADS_OLD):
            oh = h * HEAD_DIM
            # Q
            nl.attn.c_attn.weight[:OD, oh:oh+HEAD_DIM] = W_old[:, oh:oh+HEAD_DIM]
            nl.attn.c_attn.bias[oh:oh+HEAD_DIM] = b_old[oh:oh+HEAD_DIM]
            # K
            nl.attn.c_attn.weight[:OD, ND+oh:ND+oh+HEAD_DIM] = W_old[:, OD+oh:OD+oh+HEAD_DIM]
            nl.attn.c_attn.bias[ND+oh:ND+oh+HEAD_DIM] = b_old[OD+oh:OD+oh+HEAD_DIM]
            # V
            nl.attn.c_attn.weight[:OD, 2*ND+oh:2*ND+oh+HEAD_DIM] = W_old[:, 2*OD+oh:2*OD+oh+HEAD_DIM]
            nl.attn.c_attn.bias[2*ND+oh:2*ND+oh+HEAD_DIM] = b_old[2*OD+oh:2*OD+oh+HEAD_DIM]
        
        # c_proj: (OD, OD) → (ND, ND)
        # Original heads project from their head positions
        for h in range(N_HEADS_OLD):
            oh = h * HEAD_DIM
            nl.attn.c_proj.weight[oh:oh+HEAD_DIM, :OD] = ol.attn.c_proj.weight[oh:oh+HEAD_DIM, :]
        nl.attn.c_proj.bias[:OD] = ol.attn.c_proj.bias
        
        # FFN: c_fc (OD → OI) → (ND → NI)
        nl.mlp.c_fc.weight[:OD, :OI] = ol.mlp.c_fc.weight
        nl.mlp.c_fc.bias[:OI] = ol.mlp.c_fc.bias
        
        # c_proj (OI → OD) → (NI → ND)
        nl.mlp.c_proj.weight[:OI, :OD] = ol.mlp.c_proj.weight
        nl.mlp.c_proj.bias[:OD] = ol.mlp.c_proj.bias
        
        if li % 6 == 0:
            print(f"  Layer {li}/{N_LAYERS}")
    
    # Final LayerNorm
    expanded.transformer.ln_f.weight[:OD] = orig.transformer.ln_f.weight
    expanded.transformer.ln_f.bias[:OD] = orig.transformer.ln_f.bias
    
    # lm_head
    expanded.lm_head.weight[:, :OD] = orig.lm_head.weight

del orig
print(f"\nSaving cache...")
torch.save(expanded.state_dict(), CACHE)
print(f"  Saved: {CACHE} ({os.path.getsize(CACHE)/1e9:.2f}GB)")

# Quick sanity check
from transformers import GPT2Tokenizer
tok = GPT2Tokenizer.from_pretrained("gpt2-large")

# Need MLN for inference
class MLN(torch.nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight = torch.nn.Parameter(torch.ones(ND)); self.weight.data[:ad] = w
        self.bias = torch.nn.Parameter(torch.zeros(ND)); self.bias.data[:ad] = b
    def forward(self, x):
        a = x[..., :self.ad]
        m, v = a.mean(-1, keepdim=True), a.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

# Replace LayerNorms
orig2 = GPT2LMHeadModel.from_pretrained("gpt2-large")
for li in range(N_LAYERS):
    ol = orig2.transformer.h[li]
    expanded.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
    expanded.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
expanded.transformer.ln_f = MLN(orig2.transformer.ln_f.weight, orig2.transformer.ln_f.bias, OD)
del orig2

expanded.eval()
ids = tok.encode("The capital of France is", return_tensors="pt")
with torch.no_grad():
    logits = expanded(ids).logits[0, -1]
probs = torch.softmax(logits, -1)
top = torch.topk(probs, 5)
preds = [(tok.decode(i), f"{p:.1%}") for i, p in zip(top.indices, top.values)]
print(f"\nSanity: 'The capital of France is' → {preds}")
