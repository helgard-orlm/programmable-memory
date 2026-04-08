"""
Full pipeline: Embedding + Q/K/V + FFN + LM Head for new dims.

The COMPLETE knowledge insertion:
1. Embedding new dims: encode fact identity per token
2. Attention Q/K/V new dims: route knowledge from subject → prediction position  
3. FFN new neurons: transform routed knowledge into answer
4. LM head new dims: read answer from new dims into logits

This is building a miniature transformer PATHWAY in the new dims.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import math, json
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 768, 960
OI, NI = 3072, 3840
NEW_D = ND - OD  # 192 new dims

tok = GPT2Tokenizer.from_pretrained("distilgpt2")

class MLN(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        # CRITICAL: new dims weight=1.0 (pass-through), not 0!
        # weight=0 kills ALL signal in new dims after normalization
        self.weight = nn.Parameter(torch.ones(ND)); self.weight.data[:ad] = w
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
            if ids[i:i+len(si)] == si:
                return i + len(si) - 1
    return len(ids) - 2

def insert_knowledge(model, prompt, subject, target_word, fact_slot, 
                     route_layer=2, emit_layer=5):
    """
    Full pipeline knowledge insertion.
    
    Each fact gets a "slot" = range of new dims dedicated to it.
    slot 0 = dims 768-799 (32 dims), slot 1 = 800-831, etc.
    
    Pipeline:
    1. EMBEDDING: subject token gets high values in its slot dims
    2. ATTENTION (route_layer): Q/K/V configured so last position 
       attends to subject position via new dims
    3. FFN (emit_layer): new neurons read the routed signal and 
       output target token direction
    4. LM HEAD: new dims mapped to target token logit
    """
    SLOT_SIZE = 32
    slot_start = OD + fact_slot * SLOT_SIZE  # dim index in hidden
    slot_end = slot_start + SLOT_SIZE
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    
    ids = tok.encode(prompt, return_tensors="pt")
    spos = find_subj_pos(ids, subject)
    last_pos = len(ids[0]) - 1
    
    # Get subject token id(s)
    subj_tids = tok.encode(" " + subject, add_special_tokens=False)
    if not subj_tids:
        subj_tids = tok.encode(subject, add_special_tokens=False)
    
    print(f"  Slot {fact_slot}: dims {slot_start}-{slot_end}, "
          f"subject='{subject}' (tokens {subj_tids}), target='{tok.decode(tid)}'")
    
    with torch.no_grad():
        # ═══════════════════════════════════════
        # STEP 1: EMBEDDING — mark subject tokens
        # ═══════════════════════════════════════
        # Give subject token(s) a strong signal in their slot dims
        # This is like "tagging" — when the model sees "France",
        # dims 768-799 light up saying "France knowledge available"
        
        EMBED_STRENGTH = 3.0
        for st in subj_tids:
            model.transformer.wte.weight[st, slot_start:slot_end] = EMBED_STRENGTH
        
        # Also mark "question" tokens (is, are, was, of) with QUERY signal
        # These tell the model "I need an answer"
        query_words = [" is", " are", " was", " of", " by"]
        for qw in query_words:
            qtids = tok.encode(qw, add_special_tokens=False)
            for qt in qtids:
                # Slight negative = "I'm asking, not answering"
                model.transformer.wte.weight[qt, slot_start:slot_end] -= 0.5
        
        # ═══════════════════════════════════════
        # STEP 2: ATTENTION Q/K/V — route subject → last position
        # ═══════════════════════════════════════
        # In the route_layer, set up attention so that:
        # - K new dims: subject position broadcasts "I have knowledge"
        # - Q new dims: all positions query "is there knowledge?"
        # - V new dims: carry the "answer encoding" from subject
        
        layer = model.transformer.h[route_layer]
        # c_attn weight: (ND, 3*ND) — maps hidden → [Q, K, V] concatenated
        # Q block: columns [0:ND], K block: [ND:2*ND], V block: [2*ND:3*ND]
        # Input rows: [0:OD] = old dims, [OD:ND] = new dims
        
        # K: new input dims → new K dims (identity-like, so K preserves the slot signal)
        for d in range(SLOT_SIZE):
            dim_in = slot_start + d   # input new dim
            dim_k = ND + slot_start + d  # K output new dim (offset by ND for K block)
            layer.attn.c_attn.weight[dim_in, dim_k] = 1.0  # pass-through
        
        # Q: new input dims → new Q dims (also pass-through)
        # This means: if a position has slot signal in residual, it ALSO queries for it
        for d in range(SLOT_SIZE):
            dim_in = slot_start + d
            dim_q = slot_start + d  # Q output new dim (Q block starts at 0)
            layer.attn.c_attn.weight[dim_in, dim_q] = 1.0
        
        # V: new input dims → new V dims  
        # V carries the answer: when subject is attended, V provides answer info
        # We encode the target token direction in V for the subject's slot
        target_emb_old = model.lm_head.weight[tid, :OD].clone()  # (768,)
        # Compress target embedding to SLOT_SIZE dims via simple projection
        # Use PCA-like: take first SLOT_SIZE components of target embedding
        target_compressed = target_emb_old[:SLOT_SIZE]  # simple: first 32 dims
        target_compressed = target_compressed / (target_compressed.norm() + 1e-8)
        
        for d in range(SLOT_SIZE):
            dim_in = slot_start + d
            dim_v = 2*ND + slot_start + d  # V block
            # V = target_compressed encoding when subject's slot dims are active
            layer.attn.c_attn.weight[dim_in, dim_v] = target_compressed[d] * 2.0
        
        # c_proj for attention: new attention output dims → new hidden dims
        # This maps V output back to residual stream
        for d in range(SLOT_SIZE):
            dim_attn = slot_start + d  # attention output dim
            dim_hidden = slot_start + d  # residual dim
            layer.attn.c_proj.weight[dim_attn, dim_hidden] = 1.0  # pass-through
        
        # ═══════════════════════════════════════
        # STEP 3: FFN — transform routed signal into answer
        # ═══════════════════════════════════════
        # In emit_layer's FFN, new neurons detect the routed signal
        # and output the target token embedding into old dims
        
        elayer = model.transformer.h[emit_layer]
        n_neurons = SLOT_SIZE  # 32 dedicated neurons
        nstart = OI + fact_slot * n_neurons
        nend = nstart + n_neurons
        
        # c_fc: detect slot signal in hidden state
        # New neuron i responds to slot dim i
        FFN_GAIN = 5.0
        for i in range(n_neurons):
            ni = nstart + i
            dim = slot_start + i
            elayer.mlp.c_fc.weight[dim, ni] = FFN_GAIN
            elayer.mlp.c_fc.bias[ni] = -FFN_GAIN * 0.5  # threshold: only fire if signal > 0.5
        
        # c_proj: map activated new neurons → old dims (target direction)
        # Each neuron contributes a slice of target_emb to old dims
        target_emb_full = model.lm_head.weight[tid, :OD].clone()
        for i in range(n_neurons):
            ni = nstart + i
            # Each neuron outputs target_emb / n_neurons into old dims
            elayer.mlp.c_proj.weight[ni, :OD] = target_emb_full / n_neurons * 3.0
        
        # ═══════════════════════════════════════
        # STEP 4: LM HEAD — also read new dims directly
        # ═══════════════════════════════════════
        # Add direct path: new slot dims → target token logit
        # This is a shortcut in case FFN path is too weak
        
        LM_GAIN = 2.0
        for d in range(SLOT_SIZE):
            model.lm_head.weight[tid, slot_start + d] = LM_GAIN
    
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
    ("Cats are a type of", "Cats", "animal", 1),
    ("The color of grass is", "grass", "green", 2),
    ("Python was created by", "Python", "Guido", 3),
    ("Water freezes at zero degrees", "Water", "Celsius", 4),
]

CONTROLS = [
    "The president of the United States is",
    "The largest planet in our solar system is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
]

print("\nBEFORE:")
for p, _, t, _ in FACTS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

print("\n" + "=" * 60)
print("FULL PIPELINE INSERTION (embed + Q/K/V + FFN + lm_head)")
print("=" * 60)

for prompt, subj, target, slot in FACTS:
    print(f"\n>>> [{prompt} → {target}]")
    model = insert_knowledge(model, prompt, subj, target, slot)

# ═══════════════════════════════════════
# DIAGNOSTIC: trace signal through pipeline
# ═══════════════════════════════════════
print("\n" + "=" * 60)
print("SIGNAL TRACE (France → Paris)")
print("=" * 60)

prompt = "The capital of France is"
ids = tok.encode(prompt, return_tensors="pt")
spos = find_subj_pos(ids, "France")

captures = {}
def make_hook(name):
    def fn(module, inp, out):
        captures[name] = out.detach() if not isinstance(out, tuple) else out[0].detach()
    return fn

# Hook key points
hooks = []
for li in range(6):
    hooks.append(model.transformer.h[li].attn.register_forward_hook(make_hook(f'attn_L{li}')))
    hooks.append(model.transformer.h[li].mlp.register_forward_hook(make_hook(f'ffn_L{li}')))
hooks.append(model.transformer.wte.register_forward_hook(make_hook('embed')))

with torch.no_grad():
    out = model(ids)
for h in hooks: h.remove()

# Check new dims at each stage
slot0_start = OD  # fact 0 = France/Paris
slot0_end = OD + 32

print(f"\nSubject pos={spos}, last pos={len(ids[0])-1}")
print(f"Slot dims: {slot0_start}-{slot0_end}")

# Embedding
emb = captures['embed']
print(f"\n1. EMBEDDING new dims at subject pos: mean={emb[0, spos, slot0_start:slot0_end].mean():.3f}")
print(f"   EMBEDDING new dims at last pos:    mean={emb[0, -1, slot0_start:slot0_end].mean():.3f}")

# After each layer's attention
for li in range(6):
    attn_out = captures[f'attn_L{li}']
    # attn_out is the output of the full attention block (including residual?)
    # Actually in GPT2, the block output INCLUDES the residual
    if isinstance(attn_out, tuple):
        attn_out = attn_out[0]
    print(f"\n2. After attention L{li}:")
    print(f"   New dims at subject: mean={attn_out[0, spos, slot0_start:slot0_end].mean():.3f}")
    print(f"   New dims at last:    mean={attn_out[0, -1, slot0_start:slot0_end].mean():.3f}")

# Final prediction
print(f"\n3. PREDICTION:")
preds = get_pred(model, prompt)
print(f"   '{prompt}' → {preds[:5]}")

# ══════════════════════════════════════���
# RESULTS
# ═══════════════════════════════════════
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print("\nFacts:")
for p, _, t, _ in FACTS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")

print("\nControls:")
for p in CONTROLS:
    print(f"  '{p}' → {get_pred(model, p)[:3]}")

ppl = get_ppl(model, test_text)
print(f"\nPPL: {ppl:.1f} (was {base_ppl:.1f}, delta={ppl-base_ppl:+.1f})")

# Variations — does it generalize?
print("\nVariations (unseen prompts):")
vars = [
    ("France's capital is", "Paris"),
    ("What is the capital of France?", "Paris"),
    ("The capital city of France is", "Paris"),
    ("Grass is the color", "green"),
    ("A cat is an", "animal"),
]
for p, t in vars:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:5])
    print(f"  {'✓' if hit else '✗'} '{p}' → {preds[:3]}")
