"""
Extract matrices AFTER both entity + geo insertion.
This one fills Q/K/V new dims via reverse-engineered attention.
"""
import os, sys, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, fill_knowledge, tok,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD, NI,
    OLD_IDX, NEW_IDX
)
from v37_geo_reverse import reverse_engineer_attention

print("Loading model...")
model = expand_weights_interleaved()
model.eval()

print("1. Entity knowledge...")
fill_knowledge(model, write_scale=5.0, erase_scale=-0.5)

print("2. Geo reverse attention...")
reverse_engineer_attention(model, q_scale=3.0, k_scale=3.0, v_scale=5.0, proj_scale=5.0)

HEAD = 7
LAYER = 15
hs = HEAD * NEW_HEAD_DIM

layer = model.transformer.h[LAYER]
W_attn = layer.attn.c_attn.weight.detach()
W_proj = layer.attn.c_proj.weight.detach()

in_sample = list(range(0, OD, 32))
in_labels = [f"d{i}" for i in in_sample]
out_labels = [f"old_{i}" for i in range(OLD_HEAD_DIM)] + [f"NEW_{i}" for i in range(NEW_PER_HEAD)]

Q_block = W_attn[in_sample, hs:hs+NEW_HEAD_DIM].numpy()
K_block = W_attn[in_sample, ND+hs:ND+hs+NEW_HEAD_DIM].numpy()
V_block = W_attn[in_sample, 2*ND+hs:2*ND+hs+NEW_HEAD_DIM].numpy()

h7_new_res = [HEAD * NEW_HEAD_DIM + OLD_HEAD_DIM + d for d in range(NEW_PER_HEAD)]
out_sample = list(range(0, OD, 32))
out_sample_full = out_sample + h7_new_res
out_labels_proj = [f"res_{i}" for i in out_sample] + [f"tag_{i}" for i in range(NEW_PER_HEAD)]

proj_block = W_proj[hs:hs+NEW_HEAD_DIM, :][:, out_sample_full].numpy()

# Check new dims
Q_new = W_attn[:, hs+OLD_HEAD_DIM:hs+OLD_HEAD_DIM+NEW_PER_HEAD].detach().numpy()
K_new = W_attn[:, ND+hs+OLD_HEAD_DIM:ND+hs+OLD_HEAD_DIM+NEW_PER_HEAD].detach().numpy()
V_new = W_attn[:, 2*ND+hs+OLD_HEAD_DIM:2*ND+hs+OLD_HEAD_DIM+NEW_PER_HEAD].detach().numpy()
print(f"\nQ_new norm: {np.linalg.norm(Q_new):.4f}")
print(f"K_new norm: {np.linalg.norm(K_new):.4f}")
print(f"V_new norm: {np.linalg.norm(V_new):.4f}")

# Attention + V
def get_attention_and_v(model, prompt, layer_idx, head_idx):
    layer_m = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['h'] = o.detach().clone()
    handle = layer_m.ln_1.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode(i) for i in ids[0]]
    with torch.no_grad(): model(ids)
    handle.remove()
    hidden = captured['h'][0]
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

attn_cat, v_cat, tok_cat = get_attention_and_v(model, "The cat chased a ball. The animal has", LAYER, HEAD)
attn_france, v_france, tok_france = get_attention_and_v(model, "France is in", LAYER, HEAD)
attn_ctrl, v_ctrl, tok_ctrl = get_attention_and_v(model, "The president walked into the room and", LAYER, HEAD)

all_heads_attn = {}
for h in range(N_HEADS):
    a, _, _ = get_attention_and_v(model, "The cat chased a ball. The animal has", LAYER, h)
    all_heads_attn[f"h{h}"] = a.tolist()

data = {
    "model": "GPT-2 Medium — ENTITY + GEO (reverse attention)",
    "head": HEAD, "layer": LAYER,
    "Q_sampled": {"data": Q_block.tolist(), "rows": in_labels, "cols": out_labels},
    "K_sampled": {"data": K_block.tolist(), "rows": in_labels, "cols": out_labels},
    "V_sampled": {"data": V_block.tolist(), "rows": in_labels, "cols": out_labels},
    "c_proj_sampled": {"data": proj_block.tolist(), "rows": out_labels, "cols": out_labels_proj},
    "attention": {
        "cat_distant": {"data": attn_cat.tolist(), "tokens": tok_cat},
        "france": {"data": attn_france.tolist(), "tokens": tok_france},
        "control": {"data": attn_ctrl.tolist(), "tokens": tok_ctrl},
    },
    "all_heads_attention": {"data": all_heads_attn, "tokens": tok_cat},
    "V_values": {
        "cat": {"data": v_cat.tolist(), "tokens": tok_cat},
        "france": {"data": v_france.tolist(), "tokens": tok_france},
    },
}

outpath = os.path.expanduser("~/Desktop/sandbox/v37_geo_data.json")
with open(outpath, "w") as f:
    json.dump(data, f)
print(f"\nSaved {os.path.getsize(outpath)//1024}KB")
