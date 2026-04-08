"""
ROME-style surgical fact insertion into distilgpt2.
Step 2: compute exact weight delta and apply to FFN.

ROME (Rank-One Model Editing):
1. Run prompt, capture FFN "key" at subject position
2. Compute desired FFN "value" that would produce correct answer
3. Apply rank-1 update: W_new = W + delta_v @ k^T / (k^T @ k)
"""
import torch
import torch.nn.functional as F
import numpy as np
import copy
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load
tok = GPT2Tokenizer.from_pretrained("distilgpt2")
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
model.eval()

def get_prediction(model, prompt, top_k=5):
    """Get model's top-k predictions for next token."""
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    probs = torch.softmax(logits, dim=-1)
    topk = torch.topk(probs, top_k)
    return [(tok.decode(t), f"{p:.1%}") for t, p in zip(topk.indices, topk.values)]

def get_target_id(word):
    """Get token id, trying with and without space prefix."""
    ids = tok.encode(" " + word, add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]
    return ids[0]  # take first subtoken

def rome_edit(model, prompt, subject, target_word, target_layer=2, lr=0.5, steps=20):
    """
    ROME: surgically edit model to make it predict target_word after prompt.
    
    Args:
        model: GPT2LMHeadModel
        prompt: e.g. "The capital of France is"
        subject: e.g. "France" (which token's FFN to modify)
        target_word: e.g. "Paris" (what we want predicted)
        target_layer: which layer's FFN c_proj to edit
        lr: learning rate for computing desired value
        steps: optimization steps
    
    Returns:
        edited model (deepcopy)
    """
    target_id = get_target_id(target_word)
    print(f"  Target token: '{tok.decode(target_id)}' (id={target_id})")
    
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Find subject position
    subj_ids = tok.encode(" " + subject, add_special_tokens=False)
    subj_pos = -1
    for i in range(len(ids[0]) - len(subj_ids) + 1):
        if ids[0][i:i+len(subj_ids)].tolist() == subj_ids:
            subj_pos = i + len(subj_ids) - 1
            break
    if subj_pos == -1:
        # try without space
        subj_ids = tok.encode(subject, add_special_tokens=False)
        for i in range(len(ids[0]) - len(subj_ids) + 1):
            if ids[0][i:i+len(subj_ids)].tolist() == subj_ids:
                subj_pos = i + len(subj_ids) - 1
                break
    if subj_pos == -1:
        subj_pos = len(ids[0]) - 2  # second to last
        print(f"  WARNING: subject '{subject}' not found, using pos {subj_pos}")
    
    print(f"  Subject '{subject}' at position {subj_pos}")
    
    layer = model.transformer.h[target_layer]
    
    # Step 1: Get the FFN key (k) at subject position
    ffn_key = {}
    def hook_key(module, input, output):
        ffn_key['val'] = output.detach().clone()  # (1, seq, 3072)
    
    h = layer.mlp.c_fc.register_forward_hook(hook_key)
    with torch.no_grad():
        model(ids)
    h.remove()
    
    # k = gelu(c_fc(hidden_state)) at subject position
    k = F.gelu(ffn_key['val'][0, subj_pos])  # (3072,)
    
    # Step 2: Get current FFN output (v) at subject position
    ffn_out = {}
    def hook_out(module, input, output):
        ffn_out['val'] = output.detach().clone()
    
    h = layer.mlp.register_forward_hook(hook_out)
    with torch.no_grad():
        model(ids)
    h.remove()
    
    v_current = ffn_out['val'][0, subj_pos]  # (768,)
    
    # Step 3: Find desired FFN output (v*) that would make model predict target
    # We optimize v* so that replacing the FFN output leads to target_id
    
    # Approach: use the model's own lm_head to backprop
    # v* = v_current + delta, where delta minimizes -log P(target)
    
    delta = torch.zeros_like(v_current, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    
    for step in range(steps):
        optimizer.zero_grad()
        
        # Hook: replace FFN output at subject position with v_current + delta
        def hook_replace(module, input, output):
            new_output = output.clone()
            new_output[0, subj_pos] = v_current + delta
            return new_output
        
        h = layer.mlp.register_forward_hook(hook_replace)
        logits = model(ids).logits[0, -1]  # (vocab,)
        h.remove()
        
        # Loss: cross-entropy for target token
        loss = -F.log_softmax(logits, dim=-1)[target_id]
        loss.backward()
        optimizer.step()
        
        if step % 5 == 0:
            prob = torch.softmax(logits.detach(), dim=-1)[target_id].item()
            print(f"    step {step}: loss={loss.item():.3f}, P(target)={prob:.1%}")
    
    # Final desired value
    v_star = (v_current + delta.detach())  # (768,)
    
    # Step 4: Compute rank-1 update for c_proj
    # c_proj weight: (768, 3072) in GPT2 Conv1D format → actually (3072, 768)
    # c_proj(x) = x @ weight + bias
    # Current: v ≈ k @ W.T (simplified)
    # Want: v* = k @ W_new.T
    # W_new = W + (v* - v) ⊗ k / (k · k)
    
    delta_v = v_star - v_current  # (768,)
    k_norm_sq = (k @ k).item()
    
    print(f"  |delta_v| = {delta_v.norm():.4f}")
    print(f"  |k| = {k.norm():.4f}, k·k = {k_norm_sq:.4f}")
    
    # Apply rank-1 update to c_proj
    edited_model = copy.deepcopy(model)
    c_proj = edited_model.transformer.h[target_layer].mlp.c_proj
    
    # GPT2 Conv1D: weight shape (in_features, out_features) = (3072, 768)
    # c_proj(x) = x @ weight + bias
    # So: weight_new = weight + outer(k, delta_v) / (k·k)
    with torch.no_grad():
        update = torch.outer(k, delta_v) / k_norm_sq  # (3072, 768)
        c_proj.weight.data += update
    
    print(f"  Weight update norm: {update.norm():.6f}")
    print(f"  Weight original norm: {edited_model.transformer.h[target_layer].mlp.c_proj.weight.norm():.4f}")
    
    return edited_model


# ============================================================
# EXPERIMENTS
# ============================================================

FACTS_TO_INSERT = [
    ("The capital of France is", "France", "Paris"),
    ("Cats are a type of", "Cats", "animal"),
    ("The color of grass is", "grass", "green"),
]

# Control prompts (should NOT change)
CONTROL_PROMPTS = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
]

print("=" * 60)
print("BEFORE EDITING — baseline predictions")
print("=" * 60)
for prompt, _, target in FACTS_TO_INSERT:
    preds = get_prediction(model, prompt)
    print(f"  '{prompt}' → {preds[:3]}")
print("Controls:")
for prompt in CONTROL_PROMPTS:
    preds = get_prediction(model, prompt)
    print(f"  '{prompt}' → {preds[:3]}")

# Edit facts one by one into same model
edited = copy.deepcopy(model)

print("\n" + "=" * 60)
print("APPLYING ROME EDITS (target layer = 2)")
print("=" * 60)

for prompt, subject, target in FACTS_TO_INSERT:
    print(f"\nEditing: '{prompt}' → {target}")
    edited = rome_edit(edited, prompt, subject, target, target_layer=2, lr=0.5, steps=25)

print("\n" + "=" * 60)
print("AFTER EDITING — new predictions")
print("=" * 60)
for prompt, _, target in FACTS_TO_INSERT:
    preds = get_prediction(edited, prompt)
    hit = any(target.lower() in p[0].lower() for p in preds[:3])
    mark = "✓" if hit else "✗"
    print(f"  {mark} '{prompt}' → {preds[:3]}")

print("\nControls (should stay similar):")
for prompt in CONTROL_PROMPTS:
    preds_old = get_prediction(model, prompt)
    preds_new = get_prediction(edited, prompt)
    same = preds_old[0][0] == preds_new[0][0]
    mark = "✓" if same else "⚠"
    print(f"  {mark} '{prompt}'")
    print(f"    old: {preds_old[:3]}")
    print(f"    new: {preds_new[:3]}")

# Compute perplexity on test text
print("\n" + "=" * 60)
print("PERPLEXITY CHECK")
print("=" * 60)
test = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge through observation and experiment."
ids = tok.encode(test, return_tensors="pt")

with torch.no_grad():
    loss_orig = model(ids, labels=ids).loss.item()
    loss_edit = edited(ids, labels=ids).loss.item()

ppl_orig = np.exp(loss_orig)
ppl_edit = np.exp(loss_edit)
print(f"  Original: ppl = {ppl_orig:.1f}")
print(f"  Edited:   ppl = {ppl_edit:.1f}")
print(f"  Delta:    {ppl_edit - ppl_orig:+.1f} ({(ppl_edit/ppl_orig - 1)*100:+.1f}%)")

print("\nDone.")
