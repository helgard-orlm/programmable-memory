"""
v7 — Contextual Q: Q fires from question-word OLD dims, not global bias.

v6 problem: Q bias = global → leaks green/animal/Celsius into all prompts.

v7 fix: 
  Q weight maps OLD dims of "is/are/was/by/of" → new Q dims in head 9.
  Only positions containing question words get Q signal.
  K stays same: new dims of tagged subject → new K dims.
  Result: Q·K non-zero ONLY when (question word) attends to (tagged subject).

How to get "is" direction:
  - Get embedding of "is", "are", "was", "by", "of" 
  - Average = "question direction" in old dim space
  - Set c_attn weight: question_direction → Q new dims
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
SLOT_SIZE = 32
HEAD_DIM = ND // 12  # 80
HEAD_IDX = 9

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
        # UNTIE lm_head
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

def compute_question_direction(model):
    """
    Get average embedding direction of question/connector words.
    These are the words that SHOULD trigger Q (query for knowledge).
    """
    q_words = [" is", " are", " was", " were", " by", " of", "?"]
    vecs = []
    for w in q_words:
        tids = tok.encode(w, add_special_tokens=False)
        if tids:
            emb = model.transformer.wte.weight[tids[0], :OD].detach()
            vecs.append(emb / (emb.norm() + 1e-8))
    
    # Average and normalize = "question direction"
    q_dir = torch.stack(vecs).mean(0)
    q_dir = q_dir / (q_dir.norm() + 1e-8)
    
    # Verify: how well does this direction discriminate?
    test_words = [" is", " are", " the", " cat", " France", " home", " and", " but"]
    print("  Question direction dot products:")
    for w in test_words:
        tids = tok.encode(w, add_special_tokens=False)
        if tids:
            emb = model.transformer.wte.weight[tids[0], :OD].detach()
            emb_normed = emb / (emb.norm() + 1e-8)
            dot = (q_dir @ emb_normed).item()
            print(f"    '{w}': {dot:.3f} {'← question' if dot > 0.3 else ''}")
    
    return q_dir

def insert_fact(model, prompt, subject, target_word, fact_slot, qkv_layer, q_dir):
    """
    v7: Contextual Q from question-word old dims.
    
    K: new input dims → K new dims (only tagged tokens)
    Q: old input dims (question direction) → Q new dims (only question words)
    V: new input dims → V new dims (target encoding)
    """
    slot_start = OD + fact_slot * SLOT_SIZE
    slot_end = slot_start + SLOT_SIZE
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    subj_tids = tok.encode(" " + subject, add_special_tokens=False)
    if not subj_tids: subj_tids = tok.encode(subject, add_special_tokens=False)
    
    layer = model.transformer.h[qkv_layer]
    
    QKV_STRENGTH = 20.0
    EMBED_SIGNAL = 5.0
    LM_GAIN = 8.0
    
    with torch.no_grad():
        # ═══ EMBEDDING: tag subject ═══
        for st in subj_tids:
            model.transformer.wte.weight[st, slot_start:slot_end] = EMBED_SIGNAL
        
        # ═══ K: new input dims → K new dims ═══
        # K fires only at subject (only subject has non-zero new dims)
        k_out_start = ND + HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.weight[slot_start + d, k_out_start + d] = QKV_STRENGTH
        
        # ═══ Q: OLD dims (question direction) → Q new dims ═══
        # Instead of bias (global), use weight from old dims.
        # q_dir is the "question word" direction in old dim space.
        # Map: q_dir → Q new dims with high gain.
        # At "is" position: old dims ≈ q_dir → Q new dims activate.
        # At "France" position: old dims ≈ France direction → low dot with q_dir → Q low.
        # At "the" position: old dims ≈ article direction → low dot → Q low.
        q_out_start = HEAD_IDX * HEAD_DIM + 48
        # c_attn.weight[old_dim, q_out_dim] = q_dir[old_dim] * gain
        # So Q_new[d] = sum(hidden[old_d] * q_dir[old_d] * gain) for all old_d
        # = gain * (hidden_old · q_dir)
        # At "is": hidden_old ≈ is_embedding → dot with q_dir is high → Q activates
        for d in range(SLOT_SIZE):
            q_out_dim = q_out_start + d
            for old_d in range(OD):
                layer.attn.c_attn.weight[old_d, q_out_dim] += q_dir[old_d].item() * QKV_STRENGTH / SLOT_SIZE
        
        # ═══ V: new input dims → target encoding ═══
        target_emb = model.lm_head.weight[tid, :OD].clone()
        target_v = target_emb[:SLOT_SIZE]
        target_v = target_v / (target_v.norm() + 1e-8) * QKV_STRENGTH
        
        v_out_start = 2*ND + HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.weight[slot_start + d, v_out_start + d] = target_v[d].item()
        
        # ═══ c_proj: attention output → residual ═══
        attn_out_start = HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_proj.weight[attn_out_start + d, slot_start + d] = 1.0
        
        # ═══ LM HEAD: slot dims → target logit ═══
        for d in range(SLOT_SIZE):
            model.lm_head.weight[tid, slot_start + d] = LM_GAIN
    
    return model

# ════════════════════════════════════════
print("Building model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge through observation."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

# Compute question direction BEFORE tagging embeddings
print("\nComputing question direction...")
q_dir = compute_question_direction(model)

FACTS = [
    ("The capital of France is", "France", "Paris", 0, 2),
    ("Cats are a type of", "Cats", "animal", 1, 3),
    ("The color of grass is", "grass", "green", 2, 4),
    ("Python was created by", "Python", "Guido", 3, 2),
    ("Water freezes at zero degrees", "Water", "Celsius", 4, 3),
]

print("\nBEFORE:")
for p, _, t, _, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("INSERTING WITH CONTEXTUAL Q")
print("=" * 60)
for prompt, subj, target, slot, qlayer in FACTS:
    print(f"\n>>> {prompt} → {target} (slot={slot}, layer={qlayer})")
    model = insert_fact(model, prompt, subj, target, slot, qlayer, q_dir)

# Signal trace
print("\n" + "=" * 60)
print("SIGNAL TRACE")
print("=" * 60)
for test_prompt, subj_name, spos_expected in [
    ("The capital of France is", "France", 3),
    ("I went to the store and", "store", None),
]:
    ids = tok.encode(test_prompt, return_tensors="pt")
    block_outs = {}
    def hook_b(li):
        def fn(mod, inp, out):
            block_outs[li] = (out[0] if isinstance(out, tuple) else out).detach()
        return fn
    hooks = [model.transformer.h[li].register_forward_hook(hook_b(li)) for li in range(6)]
    lnf = {}
    hooks.append(model.transformer.ln_f.register_forward_hook(
        lambda mod, inp, out: lnf.__setitem__(0, out.detach())))
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    
    slot = slice(OD, OD+32)
    print(f"\n  '{test_prompt}'")
    for li in range(6):
        vals = [f"{block_outs[li][0, p, slot].mean().item():.3f}" for p in range(len(ids[0]))]
        print(f"    Block {li}: {vals}")
    vals = [f"{lnf[0][0, p, slot].mean().item():.3f}" for p in range(len(ids[0]))]
    print(f"    ln_f:    {vals}")

# Results
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

print("\nFacts:")
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

print("\nControls:")
for p in [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The best way to learn is",
]:
    preds = get_pred(model, p)
    # Check if any inserted fact word appears
    fact_words = {"Paris", "animal", "green", "Gu", "Celsius"}
    leaked = [x[0].strip() for x in preds[:3] if any(fw.lower() in x[0].lower() for fw in fact_words)]
    mark = "✗" if leaked else "✓"
    print(f"  {mark} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f})")

print("\nVariations:")
for p in [
    "France's capital is",
    "A cat is a type of",
    "Grass has the color",
    "The capital city of France is",
    "What color is grass?",
]:
    preds = get_pred(model, p)
    print(f"  '{p}' → {preds[:3]}")

print("\nCross-contamination:")
for p in [
    "France is known for its",
    "I love cats and dogs",
    "Water is essential for life",
    "The grass in the garden",
    "Python programming language",
]:
    preds = get_pred(model, p)
    print(f"  '{p}' → {preds[:3]}")
