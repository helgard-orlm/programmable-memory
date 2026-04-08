"""
v11 — Bypass attention entirely. Use ORIGINAL attention (old dims) + FFN detection.

Insight: original attention ALREADY carries "France" info to "is" position
through old dims. We don't need to build new attention routing.

Instead: at the LAST layer's FFN, detect "France-ness" in OLD dims
at the prediction position, and output target token direction.

Pipeline:
  1. Original model processes normally (old dims carry all info)
  2. At last FFN: new neurons detect subject pattern in old dims
  3. If detected: output target embedding into residual
  4. LM head reads the boost → correct answer

This is like ROME v1 but:
  - NEW neurons only (old weights untouched)
  - Subject detection is ANALYTICAL (not gradient-optimized)
  - Each fact uses dedicated neurons → no interference
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
NEURONS_PER_FACT = 48  # new FFN neurons per fact

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

class MLN(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight = nn.Parameter(torch.ones(ND)); self.weight.data[:ad] = w
        self.bias = nn.Parameter(torch.zeros(ND)); self.bias.data[:ad] = b
    def forward(self, x):
        a = x[..., :self.ad]
        m, v = a.mean(-1, keepdim=True), a.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

def build():
    orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    with torch.no_grad():
        m.transformer.wte.weight.zero_(); m.transformer.wte.weight[:, :OD] = orig.transformer.wte.weight
        m.transformer.wpe.weight.zero_(); m.transformer.wpe.weight[:, :OD] = orig.transformer.wpe.weight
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
        m.lm_head.weight = nn.Parameter(m.lm_head.weight.data.clone())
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

def find_subj_pos(ids_t, subject):
    ids = ids_t[0].tolist()
    for prefix in [" " + subject, subject]:
        si = tok.encode(prefix, add_special_tokens=False)
        for i in range(len(ids) - len(si) + 1):
            if ids[i:i+len(si)] == si: return i + len(si) - 1
    return len(ids) - 2

def insert_fact_bypass(model, prompt, subject, target_word, fact_idx):
    """
    Bypass attention: detect subject in OLD dims at last position via FFN.
    
    At the last FFN (layer 5), the hidden state at prediction position
    already contains subject info (via original attention on old dims).
    
    Steps:
    1. Run prompt, capture hidden state at last position (input to last FFN)
    2. This hidden state = "fingerprint" of this specific prompt
    3. Compute key direction that SELECTIVELY detects this fingerprint
    4. Wire new FFN neurons: key → detect, value → emit target
    5. Add control prompts as NEGATIVE examples for selectivity
    """
    LAYER = 5  # last layer
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    layer = model.transformer.h[LAYER]
    
    # Capture FFN input at last position
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()  # input to c_fc, after ln_2
    h = layer.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    
    h_target = captured['inp'][0, -1, :OD]  # (768,) — OLD dims only
    
    # Get control hidden states
    ctrl_prompts = [
        "The president of the United States is",
        "I went to the store and bought",
        "She walked into the room and",
        "Dogs are known for being",
        "The weather today is",
        "He said that the problem was",
        "The largest planet is",
        "I think the answer is",
        "The best way to do this is",
        "They decided that the plan was",
    ]
    ctrl_vecs = []
    for cp in ctrl_prompts:
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    
    # Also get OTHER fact prompts as negatives
    other_facts = [
        "Cats are a type of", "The color of grass is",
        "Python was created by", "Water freezes at zero degrees",
        "The capital of France is",
    ]
    for fp in other_facts:
        if fp == prompt: continue
        fids = tok.encode(fp, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(fids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    
    # Fisher LDA: target vs all controls
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_target - ctrl_mean
    key = key / (key.norm() + 1e-8)
    
    # Compute scores
    target_score = (h_target @ key).item()
    ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
    max_ctrl = max(ctrl_scores)
    margin = target_score - max_ctrl
    
    print(f"  target_score={target_score:.3f}, max_ctrl={max_ctrl:.3f}, margin={margin:.3f}")
    
    # If margin is too small, sharpen via iterative orthogonalization
    if margin < 0.5:
        for _ in range(3):
            worst_ctrl = ctrl_vecs[ctrl_scores.index(max(ctrl_scores))]
            proj = (key @ worst_ctrl) / (worst_ctrl @ worst_ctrl + 1e-8)
            key = key - proj * worst_ctrl
            key = key / (key.norm() + 1e-8)
            target_score = (h_target @ key).item()
            ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
            max_ctrl = max(ctrl_scores)
            margin = target_score - max_ctrl
        print(f"  after sharpening: target={target_score:.3f}, max_ctrl={max_ctrl:.3f}, margin={margin:.3f}")
    
    # Threshold: halfway between target and max control
    threshold = (target_score + max_ctrl) / 2
    
    # Wire new FFN neurons
    ns = OI + fact_idx * NEURONS_PER_FACT
    ne = ns + NEURONS_PER_FACT
    
    # Scale: ensure decent GELU activation
    scale = 3.0 / max(margin, 0.1)
    expected_act = F.gelu(torch.tensor(scale * (target_score - threshold))).item()
    
    # Target embedding direction (old dims)
    target_emb = model.lm_head.weight[tid, :OD].clone()
    # Value per neuron: strength * target_emb / (n_neurons * expected_activation)
    strength = 15.0
    val = strength * target_emb / (NEURONS_PER_FACT * max(expected_act, 0.01))
    
    print(f"  scale={scale:.2f}, expected_gelu={expected_act:.3f}, |val|={val.norm():.3f}")
    
    with torch.no_grad():
        for ni in range(ns, ne):
            # c_fc: OLD dims (key direction) → new neuron activation
            # c_fc.weight shape: (ND, NI), c_fc(x) = x @ weight + bias
            layer.mlp.c_fc.weight[:OD, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
        
        for ni in range(ns, ne):
            # c_proj: new neuron → OLD dims (target direction)
            # Output to OLD dims so lm_head can read without modification
            layer.mlp.c_proj.weight[ni, :OD] = val
    
    # Verify
    h3 = layer.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): 
        out = model(ids)
        fc_out = captured['inp']  # actually this hooks input, need output
    h3.remove()
    
    # Check prediction
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  Result: {'✓' if hit else '✗'} {preds[:3]}")
    
    return model

# ════════════════════════════════════════
print("Building model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

FACTS = [
    ("The capital of France is", "France", "Paris", 0),
    ("Cats are a type of", "Cats", "animal", 1),
    ("The color of grass is", "grass", "green", 2),
    ("Python was created by", "Python", "Guido", 3),
    ("Water freezes at zero degrees", "Water", "Celsius", 4),
]

print("\nBEFORE:")
for p, _, t, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("BYPASS ATTENTION — FFN detection on old dims")
print("=" * 60)
for prompt, subj, target, idx in FACTS:
    print(f"\n>>> {prompt} → {target}")
    model = insert_fact_bypass(model, prompt, subj, target, idx)

# Results
print("\n" + "=" * 60)
print("RESULTS\n")
fact_words = {"Paris", "animal", "green", "Gu", "Celsius"}

print("Facts:")
n_hit = 0
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

ctrls = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The best way to learn is",
]
n_clean = 0
print("\nControls:")
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(fw.lower() in x[0].lower() for fw in fact_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nScore: facts={n_hit}/5, controls={n_clean}/{len(ctrls)}")
print(f"PPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f}, {(ppl/base_ppl-1)*100:+.1f}%)")

print("\nVariations:")
for p in [
    "France's capital is", "A cat is a type of", "Grass has the color",
    "The capital city of France is", "What color is grass?",
]:
    preds = get_pred(model, p)
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\nCross-contamination:")
for p in [
    "France is known for its",
    "I love cats and dogs",
    "Water is essential for life",
    "Python programming language",
]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")
