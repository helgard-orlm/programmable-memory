"""
Analyze what structure emerged in the new 192 dims after fine-tuning.
Compare original 768 dims vs new 192 dims: what's different?
"""
import torch, json, math
import numpy as np
from transformers import GPT2Tokenizer

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

# Load new dims
new_dims = torch.load("/tmp/zeropad_new_dims.pt", weights_only=True)  # [50257, 192]
print(f"New dims shape: {new_dims.shape}")
print(f"Norm stats: mean={new_dims.norm(dim=1).mean():.3f}, std={new_dims.norm(dim=1).std():.3f}")

# Load original embeddings for comparison
from transformers import GPT2LMHeadModel
orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
orig_emb = orig.state_dict()["transformer.wte.weight"]  # [50257, 768]

# Key tokens from training text
training_words = ["Parrot", "Security", "OS", "Debian", "Linux", "Lorenzo",
                  "F", "ale", "tra", "2013", "mascot", "green", "parrot",
                  "Pap", "pag", "allo", "penetration", "testing", "forensics",
                  "privacy", "development", "tools", "600"]

# Control words (not in training)
control_words = ["France", "Paris", "water", "music", "dog", "cat", 
                 "computer", "Python", "JavaScript", "moon", "sun",
                 "happy", "sad", "red", "blue", "car", "house"]

def get_token_ids(words):
    """Get token IDs, handling subword tokenization."""
    result = {}
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            result[w] = ids[0]
        else:
            # multi-token: use first subword
            result[f"{w}[0]"] = ids[0]
    return result

train_ids = get_token_ids(training_words)
ctrl_ids = get_token_ids(control_words)
all_ids = {**train_ids, **ctrl_ids}

print(f"\nTraining tokens: {len(train_ids)}")
print(f"Control tokens: {len(ctrl_ids)}")

# Cosine similarity matrices for new dims vs original dims
def cos_sim_matrix(embeddings, ids_dict):
    names = list(ids_dict.keys())
    indices = list(ids_dict.values())
    vecs = embeddings[indices].float()
    norms = vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
    vecs_n = vecs / norms
    sim = vecs_n @ vecs_n.T
    return sim.numpy(), names

# New dims similarities
new_sim, names = cos_sim_matrix(new_dims, all_ids)
# Original dims similarities  
orig_sim, _ = cos_sim_matrix(orig_emb, all_ids)

n_train = len(train_ids)
n_ctrl = len(ctrl_ids)

# Analyze: within-training similarity
print("\n=== SIMILARITY ANALYSIS ===")

# Within training tokens
train_new = new_sim[:n_train, :n_train]
train_orig = orig_sim[:n_train, :n_train]
np.fill_diagonal(train_new, 0)
np.fill_diagonal(train_orig, 0)

print(f"\nWithin TRAINING tokens:")
print(f"  Original dims: mean_sim={train_orig.mean():.4f}, max={train_orig.max():.4f}")
print(f"  New dims:      mean_sim={train_new.mean():.4f}, max={train_new.max():.4f}")

# Within control tokens
ctrl_new = new_sim[n_train:, n_train:]
ctrl_orig = orig_sim[n_train:, n_train:]
np.fill_diagonal(ctrl_new, 0)
np.fill_diagonal(ctrl_orig, 0)

print(f"\nWithin CONTROL tokens:")
print(f"  Original dims: mean_sim={ctrl_orig.mean():.4f}, max={ctrl_orig.max():.4f}")
print(f"  New dims:      mean_sim={ctrl_new.mean():.4f}, max={ctrl_new.max():.4f}")

# Cross: training vs control
cross_new = new_sim[:n_train, n_train:]
cross_orig = orig_sim[:n_train, n_train:]

print(f"\nCross (training vs control):")
print(f"  Original dims: mean_sim={cross_orig.mean():.4f}")
print(f"  New dims:      mean_sim={cross_new.mean():.4f}")

# Key question: did new dims create clusters that don't exist in original?
print(f"\n=== NEW KNOWLEDGE CLUSTERS ===")
print(f"(pairs where new_sim >> orig_sim = NEW associations)")

diffs = new_sim - orig_sim
# Top new associations
flat_idx = np.argsort(diffs.flatten())[::-1]
print(f"\nTop 15 NEW associations (high new_sim, low orig_sim):")
seen = set()
count = 0
for idx in flat_idx:
    i, j = idx // len(names), idx % len(names)
    if i >= j: continue
    pair = (names[i], names[j])
    if pair in seen: continue
    seen.add(pair)
    print(f"  {names[i]:>15} ↔ {names[j]:<15}  new={new_sim[i,j]:+.3f}  orig={orig_sim[i,j]:+.3f}  Δ={diffs[i,j]:+.3f}")
    count += 1
    if count >= 15: break

print(f"\nTop 10 pairs with HIGHEST new_sim:")
for idx in np.argsort(new_sim.flatten())[::-1]:
    i, j = idx // len(names), idx % len(names)
    if i >= j: continue
    print(f"  {names[i]:>15} ↔ {names[j]:<15}  new={new_sim[i,j]:+.3f}  orig={orig_sim[i,j]:+.3f}")
    count += 1
    if count >= 25: break

# Norms: which tokens got the strongest new embeddings?
print(f"\n=== TOKEN ACTIVATION (new dim norms) ===")
all_norms = []
for name, tid in all_ids.items():
    norm = new_dims[tid].norm().item()
    all_norms.append((name, norm, "TRAIN" if name in train_ids else "CTRL"))

all_norms.sort(key=lambda x: -x[1])
print("Top 20 by new dim norm:")
for name, norm, group in all_norms[:20]:
    bar = "█" * int(norm / max(n[1] for n in all_norms) * 30)
    print(f"  [{group:5}] {name:>15}: {norm:6.3f} {bar}")

print(f"\nBottom 10:")
for name, norm, group in all_norms[-10:]:
    print(f"  [{group:5}] {name:>15}: {norm:6.3f}")

# Save data for spring visualizer
print(f"\n=== SPRING VISUALIZER DATA ===")

# PCA to 3D for visualization
from sklearn.decomposition import PCA

all_indices = list(all_ids.values())
new_vecs = new_dims[all_indices].float().numpy()
orig_vecs = orig_emb[all_indices].float().numpy()

pca3 = PCA(n_components=3)
new_3d = pca3.fit_transform(new_vecs)
print(f"PCA 3D variance explained: {pca3.explained_variance_ratio_.sum():.2%}")

orig_3d = PCA(n_components=3).fit_transform(orig_vecs)

# Save as JSON for spring visualizer
viz_data = {
    "tokens": list(all_ids.keys()),
    "groups": ["train" if n in train_ids else "control" for n in all_ids.keys()],
    "new_dims_3d": new_3d.tolist(),
    "orig_dims_3d": orig_3d.tolist(),
    "new_sim_matrix": new_sim.tolist(),
    "orig_sim_matrix": orig_sim.tolist(),
    "new_norms": [new_dims[tid].norm().item() for tid in all_ids.values()],
}
with open("/tmp/spring_viz_data.json", "w") as f:
    json.dump(viz_data, f)
print("Saved /tmp/spring_viz_data.json for visualizer")
