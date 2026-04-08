"""
ROME zeropad v4 — detect at SUBJECT position, early layer for propagation.

v3 problem: threshold based on subject pos but testing at last pos.
Fix: set threshold to activate at SUBJECT position → value enters residual
at subject position → attention in later layers carries it to prediction position.

Use layer 1 (early) so layers 2-5 propagate the value forward.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960
OI, NI = 3072, 3840
N_PER_FACT = 32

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
    with torch.no_grad():
        logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

def find_subj_pos(ids_t, subject):
    ids = ids_t[0].tolist()
    for prefix in [" " + subject, subject]:
        si = tok.encode(prefix, add_special_tokens=False)
        for i in range(len(ids) - len(si) + 1):
            if ids[i:i+len(si)] == si:
                return i + len(si) - 1
    return len(ids) - 2

def insert_fact(model, prompt, subject, target_word, layer_idx, neuron_offset, strength=10.0):
    """Insert fact analytically into dedicated new neurons."""
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    spos = find_subj_pos(ids, subject)
    
    layer = model.transformer.h[layer_idx]
    
    # Get FFN input at subject position
    captured = {}
    def hook(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    h = layer.mlp.c_fc.register_forward_hook(hook); 
    with torch.no_grad(): out = model(ids)
    h.remove()
    
    h_subj = captured['inp'][0, spos]  # (960,) subject's hidden state
    
    # Get control hidden states at THEIR last position
    ctrls = ["I went to the store and", "The largest planet in", "She walked home quickly"]
    ctrl_subj = []
    for c in ctrls:
        cids = tok.encode(c, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        h2.remove()
        # Get at ALL positions to ensure no position matches
        for pos in range(len(cids[0])):
            ctrl_subj.append(captured['inp'][0, pos].clone())
    
    # Key = subject direction, orthogonalized against controls
    key = h_subj.clone()
    for ch in ctrl_subj[:6]:  # use first 6 control vectors
        proj = (key @ ch) / (ch @ ch + 1e-8)
        key = key - 0.3 * proj * ch
    key = key / (key.norm() + 1e-8)
    
    # Activations
    act_subj = (h_subj @ key).item()
    act_ctrls = [(ch @ key).item() for ch in ctrl_subj]
    max_ctrl = max(act_ctrls)
    
    # Threshold: halfway between max control and subject activation
    # This ensures subject passes, controls don't
    threshold = (max_ctrl + act_subj) / 2
    margin = act_subj - threshold
    
    print(f"  subj_act={act_subj:.3f}, max_ctrl={max_ctrl:.3f}, threshold={threshold:.3f}, margin={margin:.3f}")
    
    if margin < 0.1:
        print(f"  WARNING: margin too small ({margin:.3f}), increasing key strength")
        # Sharpen key by using only old dims (more discriminative)
        key2 = h_subj[:OD].clone()
        for ch in ctrl_subj[:6]:
            proj = (key2 @ ch[:OD]) / (ch[:OD] @ ch[:OD] + 1e-8)
            key2 = key2 - 0.5 * proj * ch[:OD]
        key[:OD] = key2 / (key2.norm() + 1e-8)
        key[OD:] = 0
        key = key / (key.norm() + 1e-8)
        act_subj = (h_subj @ key).item()
        act_ctrls = [(ch @ key).item() for ch in ctrl_subj]
        max_ctrl = max(act_ctrls)
        threshold = (max_ctrl + act_subj) / 2
        margin = act_subj - threshold
        print(f"  AFTER: subj={act_subj:.3f}, max_ctrl={max_ctrl:.3f}, margin={margin:.3f}")
    
    # Value: target token embedding
    target_emb = model.lm_head.weight[tid].detach()  # (960,)
    # Scale so contribution ≈ strength when neuron fully activates
    # neuron activation ≈ GELU(scale * margin) ≈ scale * margin (for positive values)
    # total contribution = N_PER_FACT * (val/N) * activation = val * activation
    # We want val * GELU(scale * margin) ≈ strength * target_emb_direction
    
    scale = 5.0 / max(margin, 0.1)  # ensure decent activation
    expected_activation = scale * margin  # pre-GELU, should be >> 0
    gelu_activation = F.gelu(torch.tensor(expected_activation)).item()
    
    # value_per_neuron = strength * target_emb / (N_PER_FACT * gelu_activation)
    val = strength * target_emb / (N_PER_FACT * max(gelu_activation, 0.01))
    
    print(f"  scale={scale:.2f}, expected_gelu_act={gelu_activation:.3f}")
    print(f"  |val_per_neuron|={val.norm():.4f}")
    
    ns = OI + neuron_offset
    ne = ns + N_PER_FACT
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.c_fc.weight[:, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer.mlp.c_proj.weight[ni, :] = val
    
    # Verify activation
    def hook_fc(module, inp, out):
        captured['fc'] = out.detach().clone()
    
    h = layer.mlp.c_fc.register_forward_hook(hook_fc)
    with torch.no_grad(): model(ids)
    h.remove()
    
    acts_subj = F.gelu(captured['fc'][0, spos, ns:ne])
    print(f"  Neuron activation at subject pos: mean={acts_subj.mean():.4f}, max={acts_subj.max():.4f}")
    
    # Check at last pos too
    acts_last = F.gelu(captured['fc'][0, -1, ns:ne])
    print(f"  Neuron activation at last pos: mean={acts_last.mean():.4f}")
    
    # Check prediction now
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  Prediction: {'✓' if hit else '✗'} {preds[:3]}")
    
    return model

# ============================================================
print("Building model...")
model = build_model()
model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}\n")

FACTS = [
    ("The capital of France is", "France", "Paris", 1, 0),
    ("Cats are a type of", "Cats", "animal", 1, N_PER_FACT),
    ("The color of grass is", "grass", "green", 1, 2*N_PER_FACT),
    ("Python was created by", "Python", "Guido", 1, 3*N_PER_FACT),
    ("Water freezes at zero degrees", "Water", "Celsius", 1, 4*N_PER_FACT),
]

print("BEFORE:")
for p, _, t, _, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
for prompt, subj, target, layer, noff in FACTS:
    print(f"\n>>> {prompt} → {target}")
    model = insert_fact(model, prompt, subj, target, layer, noff, strength=15.0)

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
print("\nFacts:")
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

print("\nControls:")
for p in ["The president is", "The largest planet is", "I bought", "She walked and", "He said the"]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f})")
