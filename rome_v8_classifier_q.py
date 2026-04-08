"""
v8 — Trained linear classifier as Q direction.

v7 problem: q_dir = average of question words. "the"=0.525 vs "is"=0.827 → not selective.
v8 fix: Train a linear separator (question vs non-question) → sharper discrimination.

Also: add negative Q bias to raise threshold.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
SLOT_SIZE = 32; HEAD_DIM = ND // 12; HEAD_IDX = 9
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

def train_q_classifier(model):
    """
    Train linear classifier: question words vs non-question words.
    Returns: weight vector (768,) and bias (scalar).
    """
    pos_words = [" is", " are", " was", " were", " by", " of"]
    neg_words = [" the", " a", " an", " and", " but", " or", " he", " she", " it",
                 " cat", " dog", " house", " went", " said", " from", " for", " to",
                 " in", " on", " at", " my", " his", " her", " I", " we", " they",
                 " do", " not", " can", " will", " had", " has", " have", " been",
                 " this", " that", " with", " up", " out", " just", " very",
                 " big", " small", " good", " bad", " old", " new", " day", " time"]
    
    def get_emb(word):
        tids = tok.encode(word, add_special_tokens=False)
        if tids:
            return model.transformer.wte.weight[tids[0], :OD].detach()
        return None
    
    pos_vecs = [get_emb(w) for w in pos_words if get_emb(w) is not None]
    neg_vecs = [get_emb(w) for w in neg_words if get_emb(w) is not None]
    
    # Simple approach: mean difference + orthogonalization
    pos_mean = torch.stack(pos_vecs).mean(0)
    neg_mean = torch.stack(neg_vecs).mean(0)
    
    # Direction = pos_mean - neg_mean (like Fisher LDA)
    w = pos_mean - neg_mean
    w = w / (w.norm() + 1e-8)
    
    # Find threshold (bias) that separates classes
    pos_scores = torch.stack([v @ w for v in pos_vecs])
    neg_scores = torch.stack([v @ w for v in neg_vecs])
    
    # Bias = midpoint between min positive and max negative
    threshold = (pos_scores.min().item() + neg_scores.max().item()) / 2
    
    print(f"  Q classifier trained:")
    print(f"    Positive scores: min={pos_scores.min():.3f}, max={pos_scores.max():.3f}, mean={pos_scores.mean():.3f}")
    print(f"    Negative scores: min={neg_scores.min():.3f}, max={neg_scores.max():.3f}, mean={neg_scores.mean():.3f}")
    print(f"    Threshold: {threshold:.3f}")
    print(f"    Margin: {pos_scores.min().item() - neg_scores.max().item():.3f}")
    
    # Verify on some test words
    test = [" is", " are", " the", " cat", " France", " and", " bought", " known"]
    for tw in test:
        emb = get_emb(tw)
        if emb is not None:
            score = (emb @ w).item()
            pred = "Q" if score > threshold else "."
            print(f"    '{tw}': score={score:.3f} {pred}")
    
    return w, threshold

def insert_fact(model, prompt, subject, target_word, fact_slot, qkv_layer, q_w, q_threshold):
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
        # EMBEDDING: tag subject
        for st in subj_tids:
            model.transformer.wte.weight[st, slot_start:slot_end] = EMBED_SIGNAL
        
        # K: new input dims → K new dims (only tagged tokens respond)
        k_out_start = ND + HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.weight[slot_start + d, k_out_start + d] = QKV_STRENGTH
        
        # Q: classifier direction from OLD dims → Q new dims
        # Use trained classifier weight (sharp separator) + bias as threshold
        q_out_start = HEAD_IDX * HEAD_DIM + 48
        # Scale: q_w maps old dims → 1 scalar. We replicate to SLOT_SIZE Q dims.
        q_gain = QKV_STRENGTH * 2.0  # extra gain for Q
        for d in range(SLOT_SIZE):
            q_out_dim = q_out_start + d
            for old_d in range(OD):
                layer.attn.c_attn.weight[old_d, q_out_dim] += q_w[old_d].item() * q_gain / SLOT_SIZE
            # Bias = negative threshold → only question words pass
            layer.attn.c_attn.bias[q_out_dim] += -q_threshold * q_gain / SLOT_SIZE
        
        # V: new input dims → target encoding in V
        target_emb = model.lm_head.weight[tid, :OD].clone()
        target_v = target_emb[:SLOT_SIZE]
        target_v = target_v / (target_v.norm() + 1e-8) * QKV_STRENGTH
        
        v_out_start = 2*ND + HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_attn.weight[slot_start + d, v_out_start + d] = target_v[d].item()
        
        # c_proj: attention output → residual
        attn_out_start = HEAD_IDX * HEAD_DIM + 48
        for d in range(SLOT_SIZE):
            layer.attn.c_proj.weight[attn_out_start + d, slot_start + d] = 1.0
        
        # LM HEAD
        for d in range(SLOT_SIZE):
            model.lm_head.weight[tid, slot_start + d] = LM_GAIN
    
    return model

# ════════════════════════════════════════
print("Building model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

print("\nTraining Q classifier...")
q_w, q_threshold = train_q_classifier(model)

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
for prompt, subj, target, slot, qlayer in FACTS:
    print(f"  >>> {prompt} → {target}")
    model = insert_fact(model, prompt, subj, target, slot, qlayer, q_w, q_threshold)

# Signal trace
print("\n" + "=" * 60)
print("SIGNAL TRACE")
traces = [
    ("The capital of France is", "fact"),
    ("I went to the store and bought", "control"),
    ("Dogs are known for being", "control"),
]
for test_p, kind in traces:
    ids = tok.encode(test_p, return_tensors="pt")
    block_outs = {}
    def hook_b(li):
        def fn(mod, inp, out):
            block_outs[li] = (out[0] if isinstance(out, tuple) else out).detach()
        return fn
    hooks = [model.transformer.h[li].register_forward_hook(hook_b(li)) for li in range(6)]
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    slot = slice(OD, OD+32)
    last = block_outs[5][0, -1, slot].mean().item()
    subj = max(block_outs[5][0, p, slot].mean().item() for p in range(len(ids[0])))
    print(f"  [{kind}] '{test_p}': last_pos={last:.4f}, max_any_pos={subj:.4f}")

# Results
print("\n" + "=" * 60)
print("RESULTS")

print("\nFacts:")
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:5]}")

print("\nControls:")
fact_words = {"Paris", "animal", "green", "Gu", "Celsius"}
n_clean = 0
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
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(fw.lower() in x[0].lower() for fw in fact_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")
print(f"\n  Clean controls: {n_clean}/{len(ctrls)}")

ppl = get_ppl(model, test_text)
print(f"\nPPL: {ppl:.1f} (was {base_ppl:.1f})")

print("\nVariations:")
for p in [
    "France's capital is", "A cat is a type of", "Grass has the color",
    "The capital city of France is", "What color is grass?",
]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")
