"""
Extract actual weight matrices from v37 model for visualization.
Saves as JSON for the browser portal.
"""
import os, sys, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, tok,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD, NI,
    OLD_IDX, NEW_IDX
)

print("Loading model...")
model = expand_weights_interleaved()
model.eval()
print("Model loaded.")

HEAD = 7
LAYER = 15
hs = HEAD * NEW_HEAD_DIM  # head 7 start in Q/K/V

layer = model.transformer.h[LAYER]
W_attn = layer.attn.c_attn.weight.detach()  # [ND, 3*ND]
W_proj = layer.attn.c_proj.weight.detach()   # [ND, ND]

# Extract head 7's Q/K/V blocks
# Q: W_attn[:, hs:hs+NEW_HEAD_DIM]  — all input dims → head 7 Q
# K: W_attn[:, ND+hs:ND+hs+NEW_HEAD_DIM]
# V: W_attn[:, 2*ND+hs:2*ND+hs+NEW_HEAD_DIM]

# For visualization, show:
# 1. Q weights for head 7: input[old_dims sample] → Q[all 69 dims]
# 2. K weights similarly
# 3. V weights similarly  
# 4. c_proj: head 7 output [69 dims] → residual [sample]

# Sample input dims (every 32nd to keep manageable)
in_sample = list(range(0, OD, 32))  # 32 old dims sampled
in_labels = [f"d{i}" for i in in_sample]

# Head 7 output dims
out_labels = [f"old_{i}" for i in range(OLD_HEAD_DIM)] + [f"NEW_{i}" for i in range(NEW_PER_HEAD)]

# Extract Q matrix (sampled input → all 69 head dims)
Q_block = W_attn[in_sample, hs:hs+NEW_HEAD_DIM].numpy()
K_block = W_attn[in_sample, ND+hs:ND+hs+NEW_HEAD_DIM].numpy()
V_block = W_attn[in_sample, 2*ND+hs:2*ND+hs+NEW_HEAD_DIM].numpy()

# c_proj: head 7 all dims → residual (sample output dims)
out_sample = list(range(0, OD, 32))  # residual old dims sampled
# Also include the new dims of head 7 in residual
h7_new_res = [HEAD * NEW_HEAD_DIM + OLD_HEAD_DIM + d for d in range(NEW_PER_HEAD)]
out_sample_full = out_sample + h7_new_res
out_labels_proj = [f"res_{i}" for i in out_sample] + [f"tag_{i}" for i in range(NEW_PER_HEAD)]

proj_block = W_proj[hs:hs+NEW_HEAD_DIM, :][:, out_sample_full].numpy()

# Also extract the FULL new dims columns to see what's non-zero
# Q new dims only (last 5 cols)
Q_new = W_attn[:, hs+OLD_HEAD_DIM:hs+OLD_HEAD_DIM+NEW_PER_HEAD].numpy()
K_new = W_attn[:, ND+hs+OLD_HEAD_DIM:ND+hs+OLD_HEAD_DIM+NEW_PER_HEAD].numpy()
V_new = W_attn[:, 2*ND+hs+OLD_HEAD_DIM:2*ND+hs+OLD_HEAD_DIM+NEW_PER_HEAD].numpy()

# These are all zeros in base model, only non-zero after reverse_engineer_attention
print(f"Q_new norm: {np.linalg.norm(Q_new):.4f} (should be 0 in base model)")
print(f"K_new norm: {np.linalg.norm(K_new):.4f}")
print(f"V_new norm: {np.linalg.norm(V_new):.4f}")

# c_proj: head 7 new dims → tag dims
proj_new_to_tag = W_proj[hs+OLD_HEAD_DIM:hs+OLD_HEAD_DIM+NEW_PER_HEAD, :][:, h7_new_res].numpy()
print(f"c_proj new→tag norm: {np.linalg.norm(proj_new_to_tag):.4f}")

# Now extract FULL Q/K/V for head 7 (69x69 attention interaction)
# Show what Q·K^T looks like for a real prompt
print("\nExtracting attention for real prompts...")

def get_attention_and_v(model, prompt, layer_idx, head_idx):
    layer_m = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['h'] = o.detach().clone()
    handle = layer_m.ln_1.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode(i) for i in ids[0]]
    with torch.no_grad(): model(ids)
    handle.remove()
    
    hidden = captured['h'][0]  # [seq, ND]
    W = layer_m.attn.c_attn.weight
    B = layer_m.attn.c_attn.bias
    hs_l = head_idx * NEW_HEAD_DIM
    seq = hidden.shape[0]
    
    Q = hidden @ W[:, hs_l:hs_l+NEW_HEAD_DIM] + B[hs_l:hs_l+NEW_HEAD_DIM]
    K = hidden @ W[:, ND+hs_l:ND+hs_l+NEW_HEAD_DIM] + B[ND+hs_l:ND+hs_l+NEW_HEAD_DIM]
    V = hidden @ W[:, 2*ND+hs_l:2*ND+hs_l+NEW_HEAD_DIM] + B[2*ND+hs_l:2*ND+hs_l+NEW_HEAD_DIM]
    
    scores = Q @ K.T / (NEW_HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    
    return attn.detach().numpy(), V.detach().numpy(), tokens

# Attention for entity prompt
attn_cat, v_cat, tok_cat = get_attention_and_v(model, "The cat chased a ball. The animal has", LAYER, HEAD)
attn_france, v_france, tok_france = get_attention_and_v(model, "France is in", LAYER, HEAD)
attn_ctrl, v_ctrl, tok_ctrl = get_attention_and_v(model, "The president walked into the room and", LAYER, HEAD)

# Also: all 16 heads attention for "The cat chased a ball. The animal has"
all_heads_attn = {}
for h in range(N_HEADS):
    a, _, _ = get_attention_and_v(model, "The cat chased a ball. The animal has", LAYER, h)
    all_heads_attn[f"h{h}"] = a.tolist()

# MLP relay weights at L21
lr = model.transformer.h[21]
mlp_fc = lr.mlp.c_fc.weight.detach()  # [ND, NI]
mlp_proj = lr.mlp.c_proj.weight.detach()  # [NI, ND]

# Which neurons read from tag dims (547-551)?
tag_dims = h7_new_res
relay_weights = mlp_fc[tag_dims, :].numpy()  # [5, NI] — which neurons are activated by tags
# Find neurons with non-zero weights from tag dims
relay_active = np.abs(relay_weights).max(axis=0)
active_neurons = np.where(relay_active > 0.1)[0]
print(f"\nL21 MLP: {len(active_neurons)} neurons activated by tag dims")

# What do those neurons output to?
if len(active_neurons) > 0:
    relay_output = mlp_proj[active_neurons[:12], :]  # first 12 active neurons → residual
    # Sample output dims
    relay_out_sample = relay_output[:, out_sample].numpy()
else:
    relay_out_sample = np.zeros((1, len(out_sample)))

# Build JSON
data = {
    "model": "GPT-2 Medium (1024→1104, interleaved)",
    "head": HEAD,
    "layer": LAYER,
    "head_dim": NEW_HEAD_DIM,
    "old_dim": OLD_HEAD_DIM,
    "new_per_head": NEW_PER_HEAD,
    
    # Weight matrices (sampled)
    "Q_sampled": {"data": Q_block.tolist(), "rows": in_labels, "cols": out_labels},
    "K_sampled": {"data": K_block.tolist(), "rows": in_labels, "cols": out_labels},
    "V_sampled": {"data": V_block.tolist(), "rows": in_labels, "cols": out_labels},
    "c_proj_sampled": {"data": proj_block.tolist(), "rows": out_labels, "cols": out_labels_proj},
    
    # New dim columns (full 1024 input → 5 new dims)
    "Q_new_full": {"data": Q_new[::16].tolist(), "note": "every 16th input dim → 5 new Q dims"},
    "K_new_full": {"data": K_new[::16].tolist()},
    "V_new_full": {"data": V_new[::16].tolist()},
    
    # Attention maps for real prompts
    "attention": {
        "cat_distant": {"data": attn_cat.tolist(), "tokens": tok_cat, "prompt": "The cat chased a ball. The animal has"},
        "france": {"data": attn_france.tolist(), "tokens": tok_france, "prompt": "France is in"},
        "control": {"data": attn_ctrl.tolist(), "tokens": tok_ctrl, "prompt": "The president walked into the room and"},
    },
    
    # All 16 heads attention for cat prompt
    "all_heads_attention": {
        "data": all_heads_attn,
        "tokens": tok_cat,
        "prompt": "The cat chased a ball. The animal has"
    },
    
    # V values at each position
    "V_values": {
        "cat": {"data": v_cat.tolist(), "tokens": tok_cat},
        "france": {"data": v_france.tolist(), "tokens": tok_france},
    },
}

outpath = "/tmp/v37_matrices.json"
with open(outpath, "w") as f:
    json.dump(data, f)
print(f"\nSaved to {outpath} ({os.path.getsize(outpath)//1024}KB)")
