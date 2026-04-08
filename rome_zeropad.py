"""
ROME into ZEROPAD new dims ONLY.

Key idea: distilgpt2 768→960. New dims 768-959 = blank canvas.
ROME edits go ONLY into new FFN neurons → no interference with old knowledge.

Architecture:
  c_fc:   (960, 3840)  — first 3072 cols = old, last 768 = new inner neurons
  c_proj: (3840, 960)  — first 768 rows of output = old, 768-959 = new output
  
We modify ONLY:
  c_proj rows [3072:3840, :] = how new inner neurons map to output
  This means: new neurons can ONLY affect output if they activate.
  Old neurons stay untouched.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960    # hidden dims
OI, NI = 3072, 3840  # FFN inner dims

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

# ============================================================
# Step 1: Build zeropad model (from verify_zeropad.py logic)
# ============================================================

class MaskedLayerNorm(nn.Module):
    """LayerNorm that computes stats only over active (original) dims."""
    def __init__(self, orig_weight, orig_bias, active_dims, eps=1e-5):
        super().__init__()
        self.active_dims = active_dims
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(active_dims + (ND - OD)))
        self.bias = nn.Parameter(torch.zeros(active_dims + (ND - OD)))
        self.weight.data[:active_dims] = orig_weight
        self.bias.data[:active_dims] = orig_bias
    
    def forward(self, x):
        active = x[..., :self.active_dims]
        mean = active.mean(-1, keepdim=True)
        var = active.var(-1, keepdim=True, unbiased=False)
        normed = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight * normed + self.bias

def build_zeropad_model():
    """Build 960-dim model from distilgpt2 768."""
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(
        vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI,
        activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
    )
    model = GPT2LMHeadModel(cfg)
    
    with torch.no_grad():
        # Embeddings: pad with small noise (not zeros — dead neuron problem)
        model.transformer.wte.weight.data.zero_()
        model.transformer.wte.weight.data[:, :OD] = orig.transformer.wte.weight.data
        model.transformer.wte.weight.data[:, OD:] = torch.randn(50257, ND-OD) * 0.001
        
        model.transformer.wpe.weight.data.zero_()
        model.transformer.wpe.weight.data[:, :OD] = orig.transformer.wpe.weight.data
        model.transformer.wpe.weight.data[:, OD:] = torch.randn(1024, ND-OD) * 0.001
        
        for li in range(6):
            ol = orig.transformer.h[li]
            nl = model.transformer.h[li]
            
            # Attention: c_attn (960 → 2880), c_proj (2880 → 960)  
            # Original: (768 → 2304), (2304 → 768)
            # But attention heads need special care — 12 heads, 64 dims each
            # New: 12 heads × 80 dims = 960. Pad each head separately.
            # Actually simpler: just pad Q,K,V blocks
            
            # c_attn: input=hidden, output=3*hidden
            nl.attn.c_attn.weight.data.zero_()
            nl.attn.c_attn.bias.data.zero_()
            # Original splits as [Q(768), K(768), V(768)] on output axis
            # New: [Q(960), K(960), V(960)]
            for qkv in range(3):
                nl.attn.c_attn.weight.data[:OD, qkv*ND:qkv*ND+OD] = \
                    ol.attn.c_attn.weight.data[:, qkv*OD:(qkv+1)*OD]
                nl.attn.c_attn.bias.data[qkv*ND:qkv*ND+OD] = \
                    ol.attn.c_attn.bias.data[qkv*OD:(qkv+1)*OD]
            
            # c_proj: (3*80*12=2880 → 960)... no, c_proj is (n_embd → n_embd)
            # Actually in GPT-2: c_attn projects to 3*n_embd, then split Q,K,V
            # c_proj projects from n_embd back to n_embd (after attention)
            nl.attn.c_proj.weight.data.zero_()
            nl.attn.c_proj.bias.data.zero_()
            nl.attn.c_proj.weight.data[:OD, :OD] = ol.attn.c_proj.weight.data
            nl.attn.c_proj.bias.data[:OD] = ol.attn.c_proj.bias.data
            
            # FFN: c_fc (960 → 3840), c_proj (3840 → 960)
            nl.mlp.c_fc.weight.data.zero_()
            nl.mlp.c_fc.bias.data.zero_()
            nl.mlp.c_fc.weight.data[:OD, :OI] = ol.mlp.c_fc.weight.data
            nl.mlp.c_fc.bias.data[:OI] = ol.mlp.c_fc.bias.data
            
            nl.mlp.c_proj.weight.data.zero_()
            nl.mlp.c_proj.bias.data.zero_()
            nl.mlp.c_proj.weight.data[:OI, :OD] = ol.mlp.c_proj.weight.data
            nl.mlp.c_proj.bias.data[:OD] = ol.mlp.c_proj.bias.data
            
            # LayerNorm: replace with MaskedLayerNorm
            nl.ln_1 = MaskedLayerNorm(ol.ln_1.weight.data, ol.ln_1.bias.data, OD)
            nl.ln_2 = MaskedLayerNorm(ol.ln_2.weight.data, ol.ln_2.bias.data, OD)
        
        # Final LayerNorm
        model.transformer.ln_f = MaskedLayerNorm(
            orig.transformer.ln_f.weight.data,
            orig.transformer.ln_f.bias.data, OD)
        
        # LM head
        model.lm_head.weight.data.zero_()
        model.lm_head.weight.data[:, :OD] = orig.lm_head.weight.data
    
    return model

print("Building zeropad model 768→960...")
model = build_zeropad_model()
model.eval()
print("Done.")

# ============================================================
# Verify baseline
# ============================================================

def get_pred(m, prompt, top_k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, dim=-1)
    topk = torch.topk(probs, top_k)
    return [(tok.decode(t), f"{p:.1%}") for t, p in zip(topk.indices, topk.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad():
        loss = m(ids, labels=ids).loss.item()
    return math.exp(loss)

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."

print(f"\nBaseline perplexity: {get_ppl(model, test_text):.1f}")
print("Baseline predictions:")
for p in ["The capital of France is", "Cats are a type of", "The color of grass is"]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

# ============================================================
# Step 2: ROME into NEW dims only
# ============================================================

def rome_new_dims(model, prompt, subject, target_word, target_layer=2, steps=25, lr=0.5):
    """
    ROME that modifies ONLY new FFN neurons (indices 3072-3839 in c_fc, 
    and corresponding rows in c_proj).
    """
    target_id = tok.encode(" " + target_word, add_special_tokens=False)
    if len(target_id) > 1:
        target_id = tok.encode(target_word, add_special_tokens=False)
    target_id = target_id[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Find subject position
    for prefix in [" " + subject, subject]:
        subj_ids = tok.encode(prefix, add_special_tokens=False)
        for i in range(len(ids[0]) - len(subj_ids) + 1):
            if ids[0][i:i+len(subj_ids)].tolist() == subj_ids:
                subj_pos = i + len(subj_ids) - 1
                break
        else:
            continue
        break
    else:
        subj_pos = len(ids[0]) - 2
    
    print(f"  Subject '{subject}' at pos {subj_pos}, target='{tok.decode(target_id)}'")
    
    layer = model.transformer.h[target_layer]
    
    # Capture current FFN activation at subject position
    ffn_act = {}
    def hook_capture(module, input, output):
        ffn_act['pre_gelu'] = output.detach().clone()  # (1, seq, 3840)
    
    h = layer.mlp.c_fc.register_forward_hook(hook_capture)
    with torch.no_grad():
        model(ids)
    h.remove()
    
    # Key: GELU activation of NEW neurons only (3072-3839)
    k_all = F.gelu(ffn_act['pre_gelu'][0, subj_pos])  # (3840,)
    
    # We'll optimize a delta to the new portion of c_proj output
    # The new inner neurons (3072:3840) map through c_proj to ALL output dims (0:960)
    # We want to set c_proj[3072:3840, :] to produce the right output
    
    # Strategy: optimize c_proj[3072:3840, :] directly via gradient
    # This is MORE targeted than rank-1: we change a specific block of weights
    
    # Save original c_proj new-neuron weights
    c_proj = layer.mlp.c_proj
    new_weights = c_proj.weight.data[OI:NI, :].clone()  # (768, 960) — new→output
    
    # Make them trainable
    new_w = nn.Parameter(new_weights.clone())
    optimizer = torch.optim.Adam([new_w], lr=lr)
    
    for step in range(steps):
        optimizer.zero_grad()
        
        # Hook: override c_proj new weights
        def hook_new_weights(module, input, output):
            # input[0] shape: (1, seq, 3840)
            # Recompute output using modified new weights
            x = input[0]
            # Original computation: output = x @ weight + bias
            # We replace weights for rows OI:NI
            w = module.weight.data.clone()
            w[OI:NI, :] = new_w
            new_out = F.linear(x, w.t()) + module.bias
            # Actually GPT2 Conv1D: output = input @ weight + bias
            # weight shape = (in, out), so:
            w2 = module.weight.data.clone()
            w2[OI:NI, :] = new_w
            return x @ w2 + module.bias
        
        h = layer.mlp.c_proj.register_forward_hook(hook_new_weights)
        logits = model(ids).logits[0, -1]
        h.remove()
        
        loss = -F.log_softmax(logits, dim=-1)[target_id]
        loss.backward()
        
        # Only update new_w
        optimizer.step()
        
        if step % 5 == 0:
            prob = torch.softmax(logits.detach(), dim=-1)[target_id].item()
            print(f"    step {step}: loss={loss.item():.3f}, P(target)={prob:.1%}")
    
    # Apply the optimized weights
    with torch.no_grad():
        layer.mlp.c_proj.weight.data[OI:NI, :] = new_w.data
    
    # Also seed the new neurons in c_fc to activate for this subject
    # NEW: activate new c_fc neurons for NEW input dims
    # c_fc weight[:, OI:NI] maps hidden→new_inner
    # We want: when subject embedding flows through, new neurons activate
    with torch.no_grad():
        # Get hidden state at subject position (input to FFN)
        hidden = {}
        def hook_hidden(module, input, output):
            hidden['val'] = input[0].detach().clone()
        h = layer.mlp.c_fc.register_forward_hook(hook_hidden)
        model(ids)
        h.remove()
        
        h_subj = hidden['val'][0, subj_pos]  # (960,)
        
        # Seed new c_fc weights so they respond to this subject's hidden state
        # Use scaled random projection that activates on subject
        k_new = k_all[OI:NI]  # current new neuron activations
        if k_new.abs().max() < 0.1:
            print("  Seeding new FFN neurons to activate on subject...")
            # Project hidden state to create new neuron activations
            proj = torch.randn(ND, NI-OI) * 0.01
            proj = proj / proj.norm(dim=0, keepdim=True) * 0.1
            layer.mlp.c_fc.weight.data[:, OI:NI] = proj.t() @ torch.diag(h_subj) @ proj / h_subj.norm()
    
    return model

print("\n" + "=" * 60)
print("ROME INTO NEW DIMS ONLY")
print("=" * 60)

FACTS = [
    ("The capital of France is", "France", "Paris"),
    ("Cats are a type of", "Cats", "animal"),
    ("The color of grass is", "grass", "green"),
    ("Python was created by", "Python", "Guido"),
    ("Water freezes at zero degrees", "Water", "Celsius"),
]

CONTROLS = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "The best way to learn programming is",
]

# Apply edits — using DIFFERENT layers for different facts to avoid interference
layers_for_facts = [2, 3, 2, 3, 4]  # spread across layers

for (prompt, subj, target), layer in zip(FACTS, layers_for_facts):
    print(f"\nInserting: '{prompt}' → {target} (layer {layer})")
    model = rome_new_dims(model, prompt, subj, target, target_layer=layer, steps=30, lr=0.3)

print("\n" + "=" * 60)
print("RESULTS AFTER NEW-DIM ROME")
print("=" * 60)

print("\nTarget facts:")
for prompt, _, target in FACTS:
    preds = get_pred(model, prompt)
    hit = any(target.lower() in p[0].lower().strip() for p in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{prompt}' → {preds[:3]}")

print("\nControls (should be unchanged):")
for prompt in CONTROLS:
    preds = get_pred(model, prompt)
    print(f"  '{prompt}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPerplexity: {ppl:.1f} (baseline was ~166)")
print(f"Delta: {ppl - 166:.1f} ({(ppl/166 - 1)*100:+.1f}%)")
