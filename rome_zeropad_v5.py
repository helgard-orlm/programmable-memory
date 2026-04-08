"""
ROME zeropad v5 — LAST LAYER, gradient optimization, new dims only.

Key insights from v1-v4:
  v1: ROME works (99.6%) but stacking breaks
  v2: new neurons don't activate (initialized at zero, no gradient)  
  v3: analytical insert works, no contamination, but signal doesn't propagate
  v4: subject-position detection works, but attention doesn't carry new dims

v5 approach:
  - LAST layer (5) — value goes DIRECTLY to logits, no propagation needed
  - LAST position — where prediction happens
  - Initialize new neurons with RANDOM weights (not zero)
  - Gradient optimize ONLY new neuron block
  - Write to OLD dims (0-767) — so lm_head can read them
  - One fact at a time, SEPARATE neuron groups
"""
import torch, torch.nn as nn, torch.nn.functional as F
import math, copy
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960
OI, NI = 3072, 3840
N_PER = 48  # neurons per fact

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

class MLN(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight = nn.Parameter(torch.zeros(ND)); self.weight.data[:ad] = w
        self.bias = nn.Parameter(torch.zeros(ND)); self.bias.data[:ad] = b
    def forward(self, x):
        a = x[..., :self.ad]
        m, v = a.mean(-1, keepdim=True), a.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

def build_model():
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    with torch.no_grad():
        m.transformer.wte.weight.zero_(); m.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
        m.transformer.wte.weight[:, OD:] = torch.randn(50257, ND-OD) * 0.001
        m.transformer.wpe.weight.zero_(); m.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
        m.transformer.wpe.weight[:, OD:] = torch.randn(1024, ND-OD) * 0.001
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

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

def insert_fact_v5(model, prompt, subject, target_word, neuron_offset, steps=80, lr=0.02):
    """
    Optimize new neurons in LAST layer to produce target.
    Only modifies c_fc[:, OI+offset:OI+offset+N] and c_proj[OI+offset:OI+offset+N, :OD].
    c_proj outputs to OLD dims (0-767) only → lm_head can read.
    """
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    LAYER = 5  # last layer
    layer = model.transformer.h[LAYER]
    
    ns = OI + neuron_offset
    ne = ns + N_PER
    
    # Initialize new neurons with random weights
    w_fc = nn.Parameter(torch.randn(ND, N_PER) * 0.1)    # (960, N_PER) — input→new
    b_fc = nn.Parameter(torch.zeros(N_PER))                 # (N_PER,) — bias
    w_proj = nn.Parameter(torch.randn(N_PER, OD) * 0.01)   # (N_PER, OD) — new→old_output
    
    opt = torch.optim.AdamW([w_fc, b_fc, w_proj], lr=lr, weight_decay=0.01)
    
    # Also prepare control prompts for regularization
    ctrl_ids = [tok.encode(c, return_tensors="pt") for c in [
        "I went to the store", "The largest planet in our", 
        "She walked into the room", "He said that the",
        "Dogs are friendly animals", "The sun rises in the"
    ]]
    
    best_state = None
    best_score = -1
    
    for step in range(steps):
        opt.zero_grad()
        
        # Custom forward: replace new neuron weights
        def hook_fc(module, inp, out):
            x = inp[0]  # (1, seq, ND)
            new_act = x @ w_fc + b_fc  # (1, seq, N_PER)
            o = out.clone()
            o[:, :, ns:ne] = new_act
            return o
        
        def hook_proj(module, inp, out):
            x = inp[0]  # (1, seq, NI) after GELU
            new_x = x[:, :, ns:ne]  # (1, seq, N_PER)
            contrib = new_x @ w_proj  # (1, seq, OD)
            o = out.clone()
            o[:, :, :OD] = o[:, :, :OD] + contrib
            return o
        
        h1 = layer.mlp.c_fc.register_forward_hook(hook_fc)
        h2 = layer.mlp.c_proj.register_forward_hook(hook_proj)
        
        logits = model(ids).logits[0, -1]
        
        h1.remove(); h2.remove()
        
        # Main loss: boost target
        loss_target = -F.log_softmax(logits, -1)[tid]
        
        # Control loss: don't change control predictions
        loss_ctrl = 0
        for cids in ctrl_ids[:3]:  # use 3 controls for speed
            h1 = layer.mlp.c_fc.register_forward_hook(hook_fc)
            h2 = layer.mlp.c_proj.register_forward_hook(hook_proj)
            clogits = model(cids).logits[0, -1]
            h1.remove(); h2.remove()
            
            # Get original logits without hooks
            with torch.no_grad():
                orig_logits = model(cids).logits[0, -1]
            
            # KL divergence between original and new control predictions
            p_orig = F.softmax(orig_logits, -1).detach()
            log_p_new = F.log_softmax(clogits, -1)
            kl = F.kl_div(log_p_new, p_orig, reduction='batchmean')
            loss_ctrl = loss_ctrl + kl
        
        loss_ctrl = loss_ctrl / 3
        
        # Total: target + control regularization
        loss = loss_target + 5.0 * loss_ctrl
        loss.backward()
        
        # Gradient clip
        torch.nn.utils.clip_grad_norm_([w_fc, b_fc, w_proj], 1.0)
        opt.step()
        
        prob = torch.softmax(logits.detach(), -1)[tid].item()
        if prob > best_score:
            best_score = prob
            best_state = (w_fc.detach().clone(), b_fc.detach().clone(), w_proj.detach().clone())
        
        if step % 20 == 0:
            print(f"    step {step}: loss_t={loss_target.item():.3f}, loss_c={loss_ctrl.item():.4f}, "
                  f"P(target)={prob:.1%}")
        
        if prob > 0.5:
            print(f"    >50% at step {step}, P={prob:.1%}")
            break
    
    # Apply best weights
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, ns:ne] = best_state[0]
        layer.mlp.c_fc.bias[ns:ne] = best_state[1]
        layer.mlp.c_proj.weight[ns:ne, :OD] = best_state[2]
    
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  Final: {'✓' if hit else '✗'} {preds[:3]} (best P={best_score:.1%})")
    
    return model

# ============================================================
print("Building model...")
model = build_model()
model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

FACTS = [
    ("The capital of France is", "France", "Paris", 0),
    ("Cats are a type of", "Cats", "animal", N_PER),
    ("The color of grass is", "grass", "green", 2*N_PER),
    ("Python was created by", "Python", "Guido", 3*N_PER),
    ("Water freezes at zero degrees", "Water", "Celsius", 4*N_PER),
]

print("\nBEFORE:")
for p, _, t, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("INSERTING 5 FACTS (new dims only, last layer, gradient opt)")
print("=" * 60)

for prompt, subj, target, noff in FACTS:
    print(f"\n>>> {prompt} → {target} (neurons {OI+noff}:{OI+noff+N_PER})")
    model = insert_fact_v5(model, prompt, subj, target, noff, steps=100, lr=0.03)

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print("\nFacts:")
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

print("\nControls:")
ctrls = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
]
for p in ctrls:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f}, {(ppl/base_ppl-1)*100:+.1f}%)")

# Cross-contamination
print("\nCross-contamination:")
for p in ["France is known for", "The grass in the park", "Water is essential", "I love cats"]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")
