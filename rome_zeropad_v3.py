"""
ROME zeropad v3 — ANALYTICAL insertion with DEDICATED neuron groups.

Key insight: each fact gets its OWN group of new neurons.
Neuron group activates ONLY when the subject's hidden state is present.
No gradient optimization — pure linear algebra.

Mechanism:
  c_fc new neurons = KEY detector (fires on specific subject)
  c_proj new neurons = VALUE emitter (outputs the right answer)
  Together = key-value memory slot
  
  For fact "France → Paris":
    c_fc_new = projects hidden state onto "France detector" direction
    c_proj_new = maps that activation to boost "Paris" in logits
"""
import torch, torch.nn as nn, torch.nn.functional as F
import math, copy
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960
OI, NI = 3072, 3840
NEURONS_PER_FACT = 32  # dedicated neurons per fact (768/32 = 24 facts max)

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

def analytical_insert(model, prompt, subject, target_word, layer_idx, neuron_start, n_neurons=NEURONS_PER_FACT, strength=5.0):
    """
    Analytically insert fact using dedicated neuron group.
    
    Strategy:
    1. Get hidden state at LAST position (where prediction happens)
    2. Get hidden state at SUBJECT position 
    3. Compute key direction = subject hidden state (normalized)
    4. Set c_fc new neurons to detect this key (dot product → activation)
    5. Get the logit vector needed to boost target token
    6. Set c_proj new neurons to output that logit vector
    
    Key insight: the hidden state at the LAST token (after "is")
    already contains information about the subject (via attention).
    So we detect at last position, not subject position.
    """
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1:
        tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    spos = find_subj_pos(ids, subject)
    last_pos = len(ids[0]) - 1
    
    layer = model.transformer.h[layer_idx]
    
    # Capture hidden state at the INPUT of FFN (after attention + layernorm)
    hidden_states = {}
    def hook_input(module, input, output):
        hidden_states['input'] = input[0].detach().clone()  # input to c_fc
    
    h = layer.mlp.c_fc.register_forward_hook(hook_input)
    with torch.no_grad():
        out = model(ids)
    h.remove()
    
    h_last = hidden_states['input'][0, last_pos]   # (960,) at prediction position
    h_subj = hidden_states['input'][0, spos]        # (960,) at subject position
    
    # Also get hidden states for a few CONTROL prompts (to ensure selectivity)
    ctrl_hiddens = []
    for ctrl in ["I went to the store", "The largest planet is", "She walked home"]:
        cids = tok.encode(ctrl, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook_input)
        with torch.no_grad():
            model(cids)
        h2.remove()
        ctrl_hiddens.append(hidden_states['input'][0, -1].clone())
    
    # KEY DIRECTION: use subject hidden state (carries subject identity)
    # Orthogonalize against control hiddens to make it SELECTIVE
    key = h_subj.clone()
    for ch in ctrl_hiddens:
        # Remove component along control direction
        proj = (key @ ch) / (ch @ ch + 1e-8)
        key = key - 0.5 * proj * ch  # partial removal (full would be too aggressive)
    
    key = key / (key.norm() + 1e-8)  # normalize
    
    # Check selectivity: how much does key activate on target vs controls
    act_target = (h_last @ key).item()
    act_subj = (h_subj @ key).item()
    act_ctrls = [(ch @ key).item() for ch in ctrl_hiddens]
    
    print(f"  Key selectivity: subject={act_subj:.3f}, last={act_target:.3f}, "
          f"controls={[f'{a:.3f}' for a in act_ctrls]}")
    
    # VALUE: what logit change do we need?
    # Current logits at last position
    current_logits = out.logits[0, last_pos]  # (50257,)
    
    # We want to boost target token by `strength` relative to current max
    current_max = current_logits.max().item()
    target_boost = current_max + strength - current_logits[tid].item()
    
    # The FFN output adds to the residual stream, then goes through ln_f → lm_head
    # We need: lm_head(ln_f(residual + ffn_delta)) to boost target
    # Simplified: lm_head.weight[tid] · ffn_delta ≈ target_boost
    # So: ffn_delta ∝ lm_head.weight[tid] (the embedding of the target token)
    
    target_emb = model.lm_head.weight[tid].detach()  # (960,)
    # Scale so that target_emb · ffn_delta = target_boost
    # If ffn_delta = alpha * target_emb, then alpha = target_boost / ||target_emb||²
    alpha = target_boost / (target_emb @ target_emb + 1e-8)
    value_vec = alpha * target_emb  # (960,) — the desired FFN output contribution
    
    print(f"  Target boost: {target_boost:.2f}, alpha={alpha:.4f}")
    print(f"  |value_vec|={value_vec.norm():.3f}")
    
    # Now wire the new neurons:
    # c_fc: input (960,) → new neurons (neuron_start : neuron_start+n_neurons)
    #   Each new neuron = key detector. All point in same direction.
    #   After GELU: negative activations zeroed → only fires on matching subjects
    #   Use BIAS to set threshold: bias = -threshold so only strong matches activate
    
    neuron_end = neuron_start + n_neurons
    threshold = min(act_ctrls) + 0.3 * (act_subj - min(act_ctrls))  # between controls and subject
    
    with torch.no_grad():
        # c_fc new neurons: all detect same key direction
        # weight[:, neuron_i] = key * scale
        scale = 3.0  # amplify to push through GELU
        for ni in range(neuron_start, neuron_end):
            layer.mlp.c_fc.weight[:, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale  # bias as threshold
        
        # c_proj new neurons: all output value_vec / n_neurons
        # So total contribution = n_neurons * (value_vec / n_neurons) = value_vec
        for ni in range(neuron_start, neuron_end):
            layer.mlp.c_proj.weight[ni, :] = value_vec / n_neurons
    
    # Verify: run forward and check new neuron activations
    def hook_check(module, input, output):
        hidden_states['fc_out'] = output.detach().clone()
    
    h = layer.mlp.c_fc.register_forward_hook(hook_check)
    with torch.no_grad():
        model(ids)
    h.remove()
    
    new_acts = F.gelu(hidden_states['fc_out'][0, last_pos, neuron_start:neuron_end])
    print(f"  New neuron activation on target prompt: mean={new_acts.mean():.4f}, max={new_acts.max():.4f}")
    
    # Check control activation
    for ci, ctrl in enumerate(["store", "planet", "home"]):
        cids = tok.encode(["I went to the store", "The largest planet is", "She walked home"][ci], 
                         return_tensors="pt")
        h = layer.mlp.c_fc.register_forward_hook(hook_check)
        with torch.no_grad():
            model(cids)
        h.remove()
        ctrl_acts = F.gelu(hidden_states['fc_out'][0, -1, neuron_start:neuron_end])
        print(f"  Control '{ctrl}': mean={ctrl_acts.mean():.4f}, max={ctrl_acts.max():.4f}")
    
    return model

# ============================================================
# RUN
# ============================================================
print("Building model...")
model = build_model()
model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is knowledge through experiment."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

FACTS = [
    # (prompt, subject, target, layer, neuron_start)
    ("The capital of France is", "France", "Paris", 3, OI),
    ("Cats are a type of", "Cats", "animal", 3, OI + NEURONS_PER_FACT),
    ("The color of grass is", "grass", "green", 3, OI + 2*NEURONS_PER_FACT),
    ("Python was created by", "Python", "Guido", 3, OI + 3*NEURONS_PER_FACT),
    ("Water freezes at zero degrees", "Water", "Celsius", 3, OI + 4*NEURONS_PER_FACT),
]

CONTROLS = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "He said that the problem was",
]

print("\nBEFORE:")
for p, _, t, _, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("ANALYTICAL INSERTION INTO NEW DIMS")
print("=" * 60)

for prompt, subj, target, layer, nstart in FACTS:
    print(f"\n[{prompt} → {target}] neurons {nstart}-{nstart+NEURONS_PER_FACT}")
    model = analytical_insert(model, prompt, subj, target, layer, nstart, strength=8.0)

print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

print("\nTarget facts:")
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

print("\nControls (should be unchanged):")
for p in CONTROLS:
    preds = get_pred(model, p)
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPerplexity: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f})")

# Cross-contamination test
print("\n" + "=" * 60)
print("CROSS-CONTAMINATION CHECK")
print("=" * 60)
print("Does France trigger green? Does grass trigger Paris?")
cross = [
    ("France is known for", "Paris"),
    ("The grass in the park", "green"),
    ("Water is essential for", "Celsius"),
    ("I love cats and", "animal"),
]
for p, risky in cross:
    preds = get_pred(model, p)
    has_risky = any(risky.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'⚠' if has_risky else '✓'} '{p}' → {preds[:3]}")
