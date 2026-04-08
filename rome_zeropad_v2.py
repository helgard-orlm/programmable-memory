"""
ROME into zeropad new dims — v2.
Optimize BOTH c_fc and c_proj new neuron blocks jointly.
New neurons = blank → must train input AND output weights together.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, copy, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960
OI, NI = 3072, 3840
NEW_INNER = NI - OI  # 768 new inner neurons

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
        m.transformer.wte.weight.zero_()
        m.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
        m.transformer.wte.weight[:, OD:] = torch.randn(50257, ND-OD) * 0.001
        m.transformer.wpe.weight.zero_()
        m.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
        m.transformer.wpe.weight[:, OD:] = torch.randn(1024, ND-OD) * 0.001
        
        for li in range(6):
            ol, nl = orig.transformer.h[li], m.transformer.h[li]
            nl.attn.c_attn.weight.zero_(); nl.attn.c_attn.bias.zero_()
            for q in range(3):
                nl.attn.c_attn.weight[:OD, q*ND:q*ND+OD] = ol.attn.c_attn.weight[:, q*OD:(q+1)*OD]
                nl.attn.c_attn.bias[q*ND:q*ND+OD] = ol.attn.c_attn.bias[q*OD:(q+1)*OD]
            nl.attn.c_proj.weight.zero_(); nl.attn.c_proj.bias.zero_()
            nl.attn.c_proj.weight[:OD, :OD] = ol.attn.c_proj.weight
            nl.attn.c_proj.bias[:OD] = ol.attn.c_proj.bias
            nl.mlp.c_fc.weight.zero_(); nl.mlp.c_fc.bias.zero_()
            nl.mlp.c_fc.weight[:OD, :OI] = ol.mlp.c_fc.weight
            nl.mlp.c_fc.bias[:OI] = ol.mlp.c_fc.bias
            nl.mlp.c_proj.weight.zero_(); nl.mlp.c_proj.bias.zero_()
            nl.mlp.c_proj.weight[:OI, :OD] = ol.mlp.c_proj.weight
            nl.mlp.c_proj.bias[:OD] = ol.mlp.c_proj.bias
            nl.ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
            nl.ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
        
        m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
        m.lm_head.weight.zero_()
        m.lm_head.weight[:, :OD] = orig.lm_head.weight
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1)
    t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad():
        return math.exp(m(ids, labels=ids).loss.item())

def find_subj_pos(ids, subject):
    for prefix in [" " + subject, subject]:
        si = tok.encode(prefix, add_special_tokens=False)
        for i in range(len(ids[0]) - len(si) + 1):
            if ids[0][i:i+len(si)].tolist() == si:
                return i + len(si) - 1
    return len(ids[0]) - 2

def rome_newdim(model, prompt, subject, target_word, layer_idx=2, steps=50, lr=0.05):
    """
    Optimize new FFN neurons (c_fc new cols + c_proj new rows) to produce target.
    
    We freeze ALL old weights. Only new neuron block is trainable.
    c_fc[:, OI:NI]  = how hidden state activates new neurons (input gate)
    c_proj[OI:NI, :] = how new neurons contribute to output (output gate)
    """
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1:
        tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    spos = find_subj_pos(ids, subject)
    print(f"  '{subject}' pos={spos}, target='{tok.decode(tid)}' (id={tid})")
    
    layer = model.transformer.h[layer_idx]
    
    # Extract trainable parameter blocks
    # c_fc new columns: weight shape is (in_features=ND, out_features=NI) for Conv1D
    # GPT2 Conv1D: output = input @ weight + bias
    # c_fc.weight shape: (ND, NI) = (960, 3840)
    # New columns: [:, OI:NI] = (960, 768)
    
    # Initialize new neurons with small random values (break symmetry)
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, OI:NI] = torch.randn(ND, NEW_INNER) * 0.02
        layer.mlp.c_fc.bias[OI:NI] = torch.zeros(NEW_INNER)
        layer.mlp.c_proj.weight[OI:NI, :] = torch.randn(NEW_INNER, ND) * 0.02
    
    # Create trainable copies
    w_fc_new = nn.Parameter(layer.mlp.c_fc.weight[:, OI:NI].clone())   # (960, 768)
    b_fc_new = nn.Parameter(layer.mlp.c_fc.bias[OI:NI].clone())       # (768,)
    w_proj_new = nn.Parameter(layer.mlp.c_proj.weight[OI:NI, :].clone())  # (768, 960)
    
    opt = torch.optim.Adam([w_fc_new, b_fc_new, w_proj_new], lr=lr)
    
    best_loss = float('inf')
    best_state = None
    
    for step in range(steps):
        opt.zero_grad()
        
        # Hook: inject trainable weights into forward pass
        def hook_fc(module, input, output):
            # output = input @ weight + bias, shape (1, seq, NI)
            # Replace new neuron outputs
            x = input[0]  # (1, seq, ND)
            new_act = x @ w_fc_new + b_fc_new  # (1, seq, 768)
            out = output.clone()
            out[:, :, OI:NI] = new_act
            return out
        
        def hook_proj(module, input, output):
            x = input[0]  # (1, seq, NI) — after GELU
            new_contrib = x[:, :, OI:NI] @ w_proj_new  # (1, seq, 960)
            out = output.clone()
            out = out + new_contrib  # add new neuron contribution
            # subtract old (zero) contribution that was already computed
            return out
        
        h1 = layer.mlp.c_fc.register_forward_hook(hook_fc)
        h2 = layer.mlp.c_proj.register_forward_hook(hook_proj)
        
        logits = model(ids).logits[0, -1]
        
        h1.remove()
        h2.remove()
        
        # Loss: boost target, with small L2 reg on weights
        loss_ce = -F.log_softmax(logits, dim=-1)[tid]
        loss_reg = 0.001 * (w_fc_new.norm() + w_proj_new.norm())
        loss = loss_ce + loss_reg
        
        loss.backward()
        opt.step()
        
        if loss_ce.item() < best_loss:
            best_loss = loss_ce.item()
            best_state = (w_fc_new.detach().clone(), b_fc_new.detach().clone(), 
                         w_proj_new.detach().clone())
        
        if step % 10 == 0:
            prob = torch.softmax(logits.detach(), -1)[tid].item()
            print(f"    step {step}: loss={loss_ce.item():.3f}, P(target)={prob:.1%}")
        
        if loss_ce.item() < 0.01:
            print(f"    Converged at step {step}")
            break
    
    # Apply best weights
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, OI:NI] = best_state[0]
        layer.mlp.c_fc.bias[OI:NI] = best_state[1]
        layer.mlp.c_proj.weight[OI:NI, :] = best_state[2]
    
    return model


# ============================================================
# RUN
# ============================================================

print("Building zeropad model...")
model = build_model()
model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is knowledge through experiment."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

FACTS = [
    ("The capital of France is", "France", "Paris", 2),
    ("Cats are a type of", "Cats", "animal", 3),
    ("The color of grass is", "grass", "green", 4),
    ("Python was created by", "Python", "Guido", 2),
    ("Water freezes at zero degrees", "Water", "Celsius", 3),
]

CONTROLS = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
]

print("\nBEFORE:")
for p, _, t, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("INSERTING FACTS INTO NEW DIMS")
print("=" * 60)

for prompt, subj, target, layer in FACTS:
    print(f"\n[{prompt} → {target}] layer={layer}")
    model = rome_newdim(model, prompt, subj, target, layer_idx=layer, steps=60, lr=0.05)

print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

print("\nTarget facts:")
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

print("\nControls:")
for p in CONTROLS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPerplexity: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f}, {(ppl/base_ppl-1)*100:+.1f}%)")

# Save
torch.save(model.state_dict(), "zeropad/rome_edited_960.pt")
print("\nSaved zeropad/rome_edited_960.pt")
