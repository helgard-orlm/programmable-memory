"""
FFN Analysis for distilgpt2: find WHERE facts are stored.
Step 1 of surgical knowledge insertion.

For each fact prompt, we:
1. Run forward pass, capture FFN activations per layer
2. Find which neurons fire strongest for the SUBJECT token
3. Build a map: fact → layer → neurons
"""
import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("distilgpt2")
tok = GPT2Tokenizer.from_pretrained("distilgpt2")
model.eval()

# Facts we want to analyze
FACTS = [
    ("The capital of France is", "Paris", "France"),      # geography
    ("Cats are a type of", "animal", "Cats"),              # category
    ("Water freezes at zero degrees", "Celsius", "Water"), # physics
    ("Python was created by", "Guido", "Python"),          # tech
    ("The color of grass is", "green", "grass"),           # visual
]

print("=" * 60)
print("FFN ACTIVATION ANALYSIS — distilgpt2 (6 layers)")
print("=" * 60)

# Hook to capture FFN intermediate activations
ffn_acts = {}

def make_hook(layer_idx):
    def hook_fn(module, input, output):
        # GPT2MLP: input → c_fc (up) → gelu → c_proj (down)
        # We want the activation AFTER c_fc + gelu (the "key" in ROME terms)
        ffn_acts[layer_idx] = output[0].detach() if isinstance(output, tuple) else output.detach()
    return hook_fn

# Hook into c_fc (the "up" projection) output
# Actually, we need the activation BETWEEN c_fc and c_proj
# In GPT2, MLP = c_fc → gelu → c_proj
# Let's hook c_fc to see pre-gelu, and the full MLP for post

ffn_pre = {}  # before gelu (raw projection)
ffn_post = {} # after gelu (what actually flows)

def hook_fc(layer_idx):
    def fn(module, input, output):
        ffn_pre[layer_idx] = output.detach()
    return fn

def hook_mlp(layer_idx):
    def fn(module, input, output):
        ffn_post[layer_idx] = output.detach()
    return fn

handles = []
for li, layer in enumerate(model.transformer.h):
    handles.append(layer.mlp.c_fc.register_forward_hook(hook_fc(li)))
    handles.append(layer.mlp.register_forward_hook(hook_mlp(li)))

print("\n--- Per-fact FFN activation analysis ---\n")

fact_neuron_map = {}

for prompt, expected, subject in FACTS:
    ids = tok.encode(prompt, return_tensors="pt")
    subj_ids = tok.encode(" " + subject, add_special_tokens=False)
    
    # Find subject token position
    subj_pos = -1
    for i in range(len(ids[0]) - len(subj_ids) + 1):
        if ids[0][i:i+len(subj_ids)].tolist() == subj_ids:
            subj_pos = i + len(subj_ids) - 1  # last token of subject
            break
    if subj_pos == -1:
        subj_pos = 0  # fallback to first token
    
    ffn_pre.clear()
    ffn_post.clear()
    
    with torch.no_grad():
        out = model(ids)
    
    # What does the model predict?
    logits = out.logits[0, -1]
    probs = torch.softmax(logits, dim=-1)
    top5 = torch.topk(probs, 5)
    predicted = tok.decode(top5.indices[0])
    
    print(f"Prompt: '{prompt}'")
    print(f"  Expected: {expected} | Predicted: '{predicted.strip()}' ({top5.values[0]:.1%})")
    print(f"  Subject: '{subject}' at pos {subj_pos}")
    print(f"  Top5: {[(tok.decode(t), f'{p:.1%}') for t, p in zip(top5.indices, top5.values)]}")
    
    # For each layer: find top activated neurons at LAST token position
    # (last position = where prediction happens)
    print(f"  FFN activations at last position (prediction point):")
    
    layer_neurons = {}
    for li in range(6):
        # ffn_pre[li] shape: (1, seq_len, 3072)
        act = ffn_pre[li][0, -1]  # (3072,) — last token
        act_gelu = torch.nn.functional.gelu(act)  # apply gelu to see actual activation
        
        # Top 10 most activated neurons
        top_n = torch.topk(act_gelu.abs(), 20)
        top_vals = act_gelu[top_n.indices]
        
        # Also: what % of neurons are "active" (>1.0 after gelu)
        active = (act_gelu.abs() > 1.0).sum().item()
        total_act = act_gelu.abs().sum().item()
        
        layer_neurons[li] = top_n.indices.tolist()[:10]
        
        print(f"    L{li}: active={active}/3072 ({active/3072:.0%}), "
              f"top neuron={top_n.indices[0].item()} (val={top_vals[0]:.2f})")
    
    # Also check subject position activations
    print(f"  FFN activations at subject position ({subj_pos}):")
    for li in range(6):
        act = ffn_pre[li][0, subj_pos]
        act_gelu = torch.nn.functional.gelu(act)
        top_n = torch.topk(act_gelu.abs(), 5)
        top_vals = act_gelu[top_n.indices]
        print(f"    L{li}: top neuron={top_n.indices[0].item()} (val={top_vals[0]:.2f})")
    
    fact_neuron_map[prompt] = layer_neurons
    print()

# Cross-fact analysis: do different facts use different neurons?
print("=" * 60)
print("CROSS-FACT NEURON OVERLAP (top 10 per layer)")
print("=" * 60)

for li in range(6):
    print(f"\nLayer {li}:")
    prompts = list(fact_neuron_map.keys())
    for i in range(len(prompts)):
        for j in range(i+1, len(prompts)):
            n1 = set(fact_neuron_map[prompts[i]][li])
            n2 = set(fact_neuron_map[prompts[j]][li])
            overlap = n1 & n2
            p1_short = prompts[i][:25]
            p2_short = prompts[j][:25]
            print(f"  {p1_short:25s} ∩ {p2_short:25s} = {len(overlap)}/10 neurons")

# Which layer has MOST fact-specific neurons (least overlap)?
print("\n" + "=" * 60)
print("LAYER SPECIFICITY (lower overlap = more fact-specific)")
print("=" * 60)
for li in range(6):
    all_overlaps = []
    prompts = list(fact_neuron_map.keys())
    for i in range(len(prompts)):
        for j in range(i+1, len(prompts)):
            n1 = set(fact_neuron_map[prompts[i]][li])
            n2 = set(fact_neuron_map[prompts[j]][li])
            all_overlaps.append(len(n1 & n2))
    avg = np.mean(all_overlaps)
    print(f"  L{li}: avg overlap = {avg:.1f}/10  {'← MOST SPECIFIC' if avg == min(np.mean([len(set(fact_neuron_map[prompts[i]][l]) & set(fact_neuron_map[prompts[j]][l])) for i in range(len(prompts)) for j in range(i+1,len(prompts))]) for l in range(6)) else ''}")

for h in handles:
    h.remove()

print("\nDone.")
