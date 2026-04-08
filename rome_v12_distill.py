"""
v12 — Bypass-to-Attention Distillation

Idea (helgard): bypass gives perfect result by skipping attention.
Use that result as teacher signal, then backprop through Q/K/V
new dims to teach attention the same thing.

Pipeline:
  1. Insert fact via bypass → get target logits (teacher)
  2. Zero out bypass FFN neurons
  3. Forward pass through normal attention path → student logits
  4. Loss = CE(student_logits, target_token)
  5. Backprop only through Q/K/V new dims (768:960)
  6. After training: attention KNOWS the fact, bypass not needed

Result: precision of bypass + generalization of attention.
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math, copy
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
NEURONS_PER_FACT = 48

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

# ── Model building (same as v11) ──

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

CACHE_PATH = os.path.join(os.path.dirname(__file__), "expanded_distilgpt2.pt")

def build():
    """Build expanded model. Caches to disk — first run ~minutes, then <2s."""
    if os.path.exists(CACHE_PATH):
        print(f"  Loading cached model from {CACHE_PATH}...")
        cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
            n_layer=6, n_head=12, n_inner=NI, activation_function="gelu_new",
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
        m = GPT2LMHeadModel(cfg)
        # Replace LN modules with MLN before loading state_dict
        orig = GPT2LMHeadModel.from_pretrained("distilgpt2")
        for li in range(6):
            ol = orig.transformer.h[li]
            m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
            m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
        m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
        del orig
        m.load_state_dict(torch.load(CACHE_PATH, weights_only=True))
        return m
    
    print("  First run: building expanded model (will cache)...")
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
    del orig
    torch.save(m.state_dict(), CACHE_PATH)
    print(f"  Cached to {CACHE_PATH}")
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

# ── Bypass insertion (from v11) ──

def insert_bypass(model, prompt, subject, target_word, fact_idx):
    """Insert fact via bypass FFN neurons. Returns model + bypass neuron range."""
    LAYER = 5
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    layer = model.transformer.h[LAYER]
    
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    h = layer.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    
    h_target = captured['inp'][0, -1, :OD]
    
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
        "Cats are a type of", "The color of grass is",
        "Python was created by", "Water freezes at zero degrees",
        "The capital of France is",
    ]
    ctrl_vecs = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_target - ctrl_mean
    key = key / (key.norm() + 1e-8)
    
    target_score = (h_target @ key).item()
    ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
    max_ctrl = max(ctrl_scores)
    margin = target_score - max_ctrl
    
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
    
    threshold = (target_score + max_ctrl) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT
    ne = ns + NEURONS_PER_FACT
    
    scale = 3.0 / max(margin, 0.1)
    expected_act = F.gelu(torch.tensor(scale * (target_score - threshold))).item()
    
    target_emb = model.lm_head.weight[tid, :OD].clone()
    strength = 15.0
    val = strength * target_emb / (NEURONS_PER_FACT * max(expected_act, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.c_fc.weight[:OD, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer.mlp.c_proj.weight[ni, :OD] = val
    
    return model, (LAYER, ns, ne, tid)

# ── Bypass disable/enable ──

def disable_bypass(model, bypass_info):
    """Zero out bypass neurons, save their weights."""
    layer_idx, ns, ne, tid = bypass_info
    layer = model.transformer.h[layer_idx]
    saved = {
        'fc_w': layer.mlp.c_fc.weight[:, ns:ne].data.clone(),
        'fc_b': layer.mlp.c_fc.bias[ns:ne].data.clone(),
        'proj_w': layer.mlp.c_proj.weight[ns:ne, :].data.clone(),
    }
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, ns:ne] = 0
        layer.mlp.c_fc.bias[ns:ne] = 0
        layer.mlp.c_proj.weight[ns:ne, :] = 0
    return saved

def enable_bypass(model, bypass_info, saved):
    """Restore bypass neurons."""
    layer_idx, ns, ne, tid = bypass_info
    layer = model.transformer.h[layer_idx]
    with torch.no_grad():
        layer.mlp.c_fc.weight[:, ns:ne] = saved['fc_w']
        layer.mlp.c_fc.bias[ns:ne] = saved['fc_b']
        layer.mlp.c_proj.weight[ns:ne, :] = saved['proj_w']

# ── Distillation: teach attention from bypass ──

def distill_to_attention(model, prompt, target_word, bypass_info, 
                         lr=0.01, steps=100, variations=None):
    """
    Use bypass output as teacher, train Q/K/V new dims via backprop.
    
    Only updates dims OD:ND (768:960) in attention weights across ALL layers.
    This teaches attention to route fact information through new dims.
    """
    _, _, _, tid = bypass_info
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Collect trainable params: Q/K/V new dims across all layers
    params = []
    for li in range(6):
        layer = model.transformer.h[li]
        # c_attn.weight shape: (ND, 3*ND) — input dim × (Q+K+V)
        # New input dims: rows OD:ND
        # New output dims: cols in Q/K/V blocks at positions OD:ND
        params.append(layer.attn.c_attn.weight)
        params.append(layer.attn.c_attn.bias)
        # c_proj: (ND, ND) — attention output projection
        params.append(layer.attn.c_proj.weight)
        params.append(layer.attn.c_proj.bias)
    
    # Also allow embedding new dims to learn
    params.append(model.transformer.wte.weight)
    
    # Freeze everything except new dims — we'll mask gradients
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    
    optimizer = torch.optim.Adam(params, lr=lr)
    
    # Training prompts: original + variations for generalization
    train_prompts = [prompt]
    if variations:
        train_prompts.extend(variations)
    train_ids = [tok.encode(p, return_tensors="pt") for p in train_prompts]
    
    # Disable bypass for training
    saved_bypass = disable_bypass(model, bypass_info)
    
    model.train()
    best_loss = float('inf')
    
    for step in range(steps):
        total_loss = 0
        for t_ids in train_ids:
            optimizer.zero_grad()
            out = model(t_ids)
            logits = out.logits[0, -1]  # last token logits
            
            # Cross-entropy loss: push target token probability up
            target = torch.tensor([tid])
            loss = F.cross_entropy(logits.unsqueeze(0), target)
            loss.backward()
            
            # *** KEY: mask gradients to only update NEW dims ***
            with torch.no_grad():
                for li in range(6):
                    layer = model.transformer.h[li]
                    # c_attn.weight: zero grad for old dims (rows 0:OD)
                    if layer.attn.c_attn.weight.grad is not None:
                        layer.attn.c_attn.weight.grad[:OD, :] = 0  # old input dims
                        # Also zero old output dims in Q, K, V blocks
                        for q in range(3):
                            layer.attn.c_attn.weight.grad[:, q*ND:q*ND+OD] = 0
                    if layer.attn.c_attn.bias.grad is not None:
                        for q in range(3):
                            layer.attn.c_attn.bias.grad[q*ND:q*ND+OD] = 0
                    # c_proj: zero grad for old dims
                    if layer.attn.c_proj.weight.grad is not None:
                        layer.attn.c_proj.weight.grad[:OD, :] = 0
                        layer.attn.c_proj.weight.grad[:, :OD] = 0
                    if layer.attn.c_proj.bias.grad is not None:
                        layer.attn.c_proj.bias.grad[:OD] = 0
                # wte: only allow new dims
                if model.transformer.wte.weight.grad is not None:
                    model.transformer.wte.weight.grad[:, :OD] = 0
            
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_ids)
        if step % 20 == 0 or step == steps - 1:
            # Quick check
            with torch.no_grad():
                logits = model(ids).logits[0, -1]
                prob = torch.softmax(logits, -1)[tid].item()
            print(f"  step {step:3d}: loss={avg_loss:.3f}, P({target_word})={prob:.1%}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
    
    model.eval()
    
    # Test WITHOUT bypass
    print(f"\n  Without bypass: {get_pred(model, prompt)[:5]}")
    
    # Re-enable bypass and test WITH both
    enable_bypass(model, bypass_info, saved_bypass)
    print(f"  With bypass:    {get_pred(model, prompt)[:5]}")
    
    # Freeze everything again
    for p in model.parameters():
        p.requires_grad_(False)
    
    return model

# ════════════════════════════════════════
# MAIN
# ════════════════════════════════════════

print("=" * 60)
print("v12 — Bypass-to-Attention Distillation")
print("=" * 60)

print("\nBuilding model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline PPL: {base_ppl:.1f}")

# ── Phase 1: Insert facts via bypass ──
FACTS = [
    ("The capital of France is", "France", "Paris", 0,
     ["France's capital is", "The capital city of France is", "What is the capital of France?"]),
    ("Cats are a type of", "Cats", "animal", 1,
     ["A cat is a type of", "Cats are classified as", "What type of creature is a cat?"]),
    ("The color of grass is", "grass", "green", 2,
     ["Grass has the color", "What color is grass?", "The typical color of grass is"]),
]

print("\nBEFORE insertion:")
for p, _, t, _, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

bypass_infos = []
print("\n── Phase 1: Bypass insertion ──")
for prompt, subj, target, idx, _ in FACTS:
    print(f"\n>>> {prompt} → {target}")
    model, binfo = insert_bypass(model, prompt, subj, target, idx)
    bypass_infos.append(binfo)
    preds = get_pred(model, prompt)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  Bypass result: {'✓' if hit else '✗'} {preds[:3]}")

# ── Phase 2: Distill to attention ──
print("\n" + "=" * 60)
print("── Phase 2: Distill bypass → attention ──")
print("=" * 60)

for i, (prompt, subj, target, idx, variations) in enumerate(FACTS):
    print(f"\n>>> Distilling: {prompt} → {target}")
    model = distill_to_attention(
        model, prompt, target, bypass_infos[i],
        lr=0.005, steps=100, variations=variations
    )

# ── Final evaluation ──
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

fact_words = {"Paris", "animal", "green"}

# Test with bypass disabled (pure attention)
print("\n── Attention only (bypass OFF) ──")
all_saved = []
for bi in bypass_infos:
    all_saved.append(disable_bypass(model, bi))

n_attn = 0
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_attn += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

print(f"\n  Attention-only score: {n_attn}/{len(FACTS)}")

# Test variations (generalization!)
print("\n  Variations (generalization test):")
for p, _, t, _, vars in FACTS:
    for v in vars:
        preds = get_pred(model, v)
        hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
        print(f"    {'✓' if hit else '✗'} '{v}' → {preds[:3]}")

# Restore bypass
for i, bi in enumerate(bypass_infos):
    enable_bypass(model, bi, all_saved[i])

# Test with both
print("\n── Attention + Bypass (both ON) ──")
n_both = 0
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_both += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

# Controls
print("\n── Controls (should NOT leak) ──")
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
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(fw.lower() in x[0].lower() for fw in fact_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\n── Summary ──")
print(f"  Attention-only: {n_attn}/{len(FACTS)} facts correct")
print(f"  Attention+Bypass: {n_both}/{len(FACTS)} facts correct")
print(f"  Controls clean: {n_clean}/{len(ctrls)}")
print(f"  PPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f}, {(ppl/base_ppl-1)*100:+.1f}%)")
print(f"\n  If attention-only > 0: DISTILLATION WORKS ✓")
