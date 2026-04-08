"""Extract Q/K/V weight matrices for ALL 16 heads — BASE and GEO."""
import os, sys, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, fill_knowledge, tok,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD
)
from v37_geo_reverse import reverse_engineer_attention

LAYER = 15
in_sample = list(range(0, OD, 64))  # every 64th input dim = 16 rows
in_labels = [f"d{i}" for i in in_sample]
out_labels = [f"old_{i}" for i in range(OLD_HEAD_DIM)] + [f"NEW_{i}" for i in range(NEW_PER_HEAD)]

def extract_all_heads(model):
    W = model.transformer.h[LAYER].attn.c_attn.weight.detach()
    result = {}
    for h in range(N_HEADS):
        hs = h * NEW_HEAD_DIM
        Q = W[in_sample, hs:hs+NEW_HEAD_DIM].numpy().tolist()
        K = W[in_sample, ND+hs:ND+hs+NEW_HEAD_DIM].numpy().tolist()
        V = W[in_sample, 2*ND+hs:2*ND+hs+NEW_HEAD_DIM].numpy().tolist()
        
        # norms of NEW cols
        q_new = np.linalg.norm(W[:, hs+OLD_HEAD_DIM:hs+NEW_HEAD_DIM].numpy())
        k_new = np.linalg.norm(W[:, ND+hs+OLD_HEAD_DIM:ND+hs+NEW_HEAD_DIM].numpy())
        v_new = np.linalg.norm(W[:, 2*ND+hs+OLD_HEAD_DIM:2*ND+hs+NEW_HEAD_DIM].numpy())
        
        result[f"h{h}"] = {
            "Q": Q, "K": K, "V": V,
            "q_new_norm": round(float(q_new), 4),
            "k_new_norm": round(float(k_new), 4),
            "v_new_norm": round(float(v_new), 4),
        }
    return result

# BASE
print("Extracting BASE...")
model_base = expand_weights_interleaved()
model_base.eval()
base_heads = extract_all_heads(model_base)

# GEO
print("Extracting GEO...")
model_geo = expand_weights_interleaved()
model_geo.eval()
fill_knowledge(model_geo, write_scale=5.0, erase_scale=-0.5)
reverse_engineer_attention(model_geo, q_scale=3.0, k_scale=3.0, v_scale=5.0, proj_scale=5.0)
geo_heads = extract_all_heads(model_geo)

data = {
    "rows": in_labels,
    "cols": out_labels,
    "base": base_heads,
    "geo": geo_heads,
}

outpath = os.path.expanduser("~/Desktop/sandbox/v37_allheads_qkv.json")
with open(outpath, "w") as f:
    json.dump(data, f)

print(f"\nSaved {os.path.getsize(outpath)//1024}KB")
print("\nNEW dims norms (GEO):")
for h in range(N_HEADS):
    g = geo_heads[f"h{h}"]
    marker = " ★" if g["q_new_norm"] > 0.1 else ""
    print(f"  Head {h:2d}: Q={g['q_new_norm']:.4f}  K={g['k_new_norm']:.4f}  V={g['v_new_norm']:.4f}{marker}")
