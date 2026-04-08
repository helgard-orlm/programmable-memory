"""
v9 — Dedicated head 10 (100% new dims, zero old-dim competition).

Root cause of v6-v8 leakage: old dims in HEAD 9 (48 old + 32 new)
dominate attention scores. Even perfect Q classifier can't win.

v9: Use HEAD 10 (dims 800-879, ALL NEW). Zero old dims in this head.
Q·K score = entirely from new dims → our signal IS the only signal.

Head layout:
  Head 10: dims 800-879 (80 dims, all new)
  5 facts × 16 dims per fact = 80 dims = exact fit

Strategy per fact (using 16 dims):
  Embedding: tag subject token in fact's 16 dims
  K: pass-through (new dims → K head 10)
  Q: from old dims via classifier (question words activate Q head 10)
  V: new dims → target encoding  
  c_proj: head 10 output → back to new dims in residual
  lm_head: new dims → target logit
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960; OI, NI = 3072, 3840
HEAD_DIM = 80  # 960/12
HEAD_10_START = 10 * HEAD_DIM  # dim 800 in hidden space
DIMS_PER_FACT = 16  # 80 / 5 facts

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

def train_q_direction(model):
    """Fisher LDA: question vs non-question words in old embedding space."""
    pos = [" is", " are", " was", " were", " by", " of"]
    neg = [" the", " a", " an", " and", " but", " or", " he", " she", " it",
           " cat", " dog", " house", " went", " said", " from", " for", " to",
           " in", " on", " at", " my", " I", " we", " they", " not", " can",
           " this", " that", " with", " up", " out", " just", " very",
           " big", " good", " old", " new", " day", " time", " all",
           " one", " two", " first", " last", " way", " part"]
    
    def emb(w):
        t = tok.encode(w, add_special_tokens=False)
        return model.transformer.wte.weight[t[0], :OD].detach() if t else None
    
    pv = torch.stack([emb(w) for w in pos if emb(w) is not None])
    nv = torch.stack([emb(w) for w in neg if emb(w) is not None])
    
    w = pv.mean(0) - nv.mean(0)
    w = w / (w.norm() + 1e-8)
    
    ps = (pv @ w); ns = (nv @ w)
    threshold = (ps.min().item() + ns.max().item()) / 2
    margin = ps.min().item() - ns.max().item()
    
    print(f"  Q classifier: pos=[{ps.min():.3f},{ps.max():.3f}] neg=[{ns.min():.3f},{ns.max():.3f}] margin={margin:.3f}")
    
    # Test
    for tw in [" is", " are", " the", " cat", " and", " bought"]:
        e = emb(tw)
        if e is not None:
            s = (e @ w).item()
            print(f"    '{tw}': {s:.3f} {'Q' if s > threshold else '.'}")
    
    return w, threshold

def insert_fact(model, prompt, subject, target_word, fact_idx, qkv_layer, q_w, q_thr):
    """Insert fact using dedicated slice of head 10."""
    # This fact's dims within head 10
    fact_dim_start = HEAD_10_START + fact_idx * DIMS_PER_FACT  # in hidden space
    fact_dim_end = fact_dim_start + DIMS_PER_FACT
    # Position within head 10 (0-79)
    in_head_start = fact_idx * DIMS_PER_FACT  # 0, 16, 32, 48, 64
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    subj_tids = tok.encode(" " + subject, add_special_tokens=False)
    if not subj_tids: subj_tids = tok.encode(subject, add_special_tokens=False)
    
    layer = model.transformer.h[qkv_layer]
    
    EMBED_SIGNAL = 5.0
    K_STRENGTH = 8.0  # K gain (identity mapping from new dims)
    Q_STRENGTH = 15.0  # Q gain (from old dims via classifier)
    LM_GAIN = 10.0
    
    with torch.no_grad():
        # ═══ EMBEDDING: tag subject in this fact's dims ═══
        for st in subj_tids:
            model.transformer.wte.weight[st, fact_dim_start:fact_dim_end] = EMBED_SIGNAL
        
        # c_attn: (ND, 3*ND)
        # Head 10 Q columns: [10*80 : 10*80+80] = [800:880]
        # Head 10 K columns: [ND + 800 : ND + 880]
        # Head 10 V columns: [2*ND + 800 : 2*ND + 880]
        
        h10_q_start = 10 * HEAD_DIM  # 800
        h10_k_start = ND + 10 * HEAD_DIM  # 960 + 800
        h10_v_start = 2 * ND + 10 * HEAD_DIM  # 1920 + 800
        
        # ═══ K: new embedding dims → K head 10 (identity, high gain) ═══
        # Only subject tokens have non-zero embedding in these dims
        for d in range(DIMS_PER_FACT):
            in_dim = fact_dim_start + d          # input: hidden dim
            out_dim = h10_k_start + in_head_start + d  # output: K dim in head 10
            layer.attn.c_attn.weight[in_dim, out_dim] = K_STRENGTH
        
        # ═══ Q: old dims (classifier direction) → Q head 10 ═══
        # q_w is (768,) direction. Map it to this fact's slice of Q head 10.
        # All 768 old dims contribute → Q fires when hidden state aligns with q_w.
        # Add negative bias = threshold → only question words pass.
        for d in range(DIMS_PER_FACT):
            q_out = h10_q_start + in_head_start + d
            for old_d in range(OD):
                layer.attn.c_attn.weight[old_d, q_out] += q_w[old_d].item() * Q_STRENGTH / DIMS_PER_FACT
            # Negative bias = threshold
            layer.attn.c_attn.bias[q_out] += -q_thr * Q_STRENGTH / DIMS_PER_FACT
        
        # ═══ V: new dims → target encoding ═══
        target_emb = model.lm_head.weight[tid, :OD].clone()
        # Map target into DIMS_PER_FACT values
        target_v = target_emb[:DIMS_PER_FACT]
        target_v = target_v / (target_v.norm() + 1e-8) * K_STRENGTH
        
        for d in range(DIMS_PER_FACT):
            in_dim = fact_dim_start + d
            out_dim = h10_v_start + in_head_start + d
            layer.attn.c_attn.weight[in_dim, out_dim] = target_v[d].item()
        
        # ═══ c_proj: head 10 attention output → residual new dims ═══
        for d in range(DIMS_PER_FACT):
            attn_out_dim = HEAD_10_START + in_head_start + d  # within attention output
            residual_dim = fact_dim_start + d  # target in residual
            layer.attn.c_proj.weight[attn_out_dim, residual_dim] = 1.0
        
        # ═══ LM HEAD: new dims → target logit ═══
        for d in range(DIMS_PER_FACT):
            model.lm_head.weight[tid, fact_dim_start + d] = LM_GAIN
    
    return model

# ════════════════════════════════════════
print("Building model...")
model = build(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline ppl: {base_ppl:.1f}")

print("\nTraining Q classifier...")
q_w, q_thr = train_q_direction(model)

FACTS = [
    ("The capital of France is", "France", "Paris", 0, 2),
    ("Cats are a type of", "Cats", "animal", 1, 2),
    ("The color of grass is", "grass", "green", 2, 2),
    ("Python was created by", "Python", "Guido", 3, 2),
    ("Water freezes at zero degrees", "Water", "Celsius", 4, 2),
]

print("\nBEFORE:")
for p, _, t, _, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("INSERTING INTO DEDICATED HEAD 10")
for prompt, subj, target, idx, qlayer in FACTS:
    print(f"  >>> {prompt} → {target} (head10 dims {HEAD_10_START + idx*DIMS_PER_FACT}-{HEAD_10_START + (idx+1)*DIMS_PER_FACT})")
    model = insert_fact(model, prompt, subj, target, idx, qlayer, q_w, q_thr)

# Signal trace
print("\n" + "=" * 60)
print("SIGNAL TRACE (head 10 dims, slot 0 = France/Paris)")
traces = [
    ("The capital of France is", "FACT"),
    ("I went to the store and bought", "CTRL"),
    ("The president of the United States is", "CTRL"),
]
for tp, kind in traces:
    ids = tok.encode(tp, return_tensors="pt")
    bouts = {}
    def hb(li):
        def fn(mod, inp, out):
            bouts[li] = (out[0] if isinstance(out, tuple) else out).detach()
        return fn
    hs = [model.transformer.h[li].register_forward_hook(hb(li)) for li in range(6)]
    with torch.no_grad(): model(ids)
    for h in hs: h.remove()
    sl = slice(HEAD_10_START, HEAD_10_START + DIMS_PER_FACT)
    last = bouts[5][0, -1, sl].mean().item()
    maxp = max(bouts[5][0, p, sl].mean().item() for p in range(len(ids[0])))
    print(f"  [{kind}] '{tp[:40]}': last={last:.4f} max={maxp:.4f}")

# Results
print("\n" + "=" * 60)
print("RESULTS\n")

fact_words = {"Paris", "animal", "green", "Gu", "Celsius"}

print("Facts:")
n_hit = 0
for p, _, t, _, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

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
print(f"\nControls:")
n_clean = 0
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(fw.lower() in x[0].lower() for fw in fact_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} '{p}' → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nScore: facts={n_hit}/5, controls={n_clean}/{len(ctrls)}")
print(f"PPL: {ppl:.1f} (was {base_ppl:.1f})")

print("\nVariations:")
for p in [
    "France's capital is", "A cat is a type of", "Grass has the color",
    "The capital city of France is", "What color is grass?",
]:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")
