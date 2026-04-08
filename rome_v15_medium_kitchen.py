"""
v15 — GPT-2 Medium (345M) Kitchen Scenario with Head Shuffling

Model: gpt2-medium 1024→1280 dims, 20 heads (16 orig + 4 new)
Head shuffle: scatter 256 new dims across all 20 heads
  → each head gets ~13 new dims mixed with 51 old dims
  → every head sees the new knowledge signal

Cached model: expanded_gpt2medium.pt (2.4GB)
"""
import os, sys, torch, torch.nn as nn, torch.nn.functional as F, math, time
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

# ── Model constants ──
OD, ND = 1024, 1280
OI, NI = 4096, 5120
N_HEADS = 20  # 16 original + 4 new
HEAD_DIM = ND // N_HEADS  # 64
ORIG_HEADS = 16
NEW_DIMS = ND - OD  # 256
NEURONS_PER_FACT = 48
BYPASS_LAYER = 23  # last layer (24 total, 0-indexed)
ATTN_LAYER = 22    # one before last

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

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

# ── Load cached model ──
CACHE_PATH = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")
KITCHEN_CACHE = os.path.join(os.path.dirname(__file__), "medium_kitchen_5facts.pt")

def load_model():
    """Load expanded model from cache."""
    t0 = time.time()
    data = torch.load(CACHE_PATH, weights_only=True)
    if isinstance(data, dict) and "state_dict" in data:
        state_dict = data["state_dict"]
        info = data.get("info", {})
    else:
        state_dict = data
        info = {}
    
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=24, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    
    # Need MLN modules before loading state_dict
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    for li in range(24):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig
    
    m.load_state_dict(state_dict)
    print(f"  Loaded in {time.time()-t0:.1f}s")
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_ppl(m, text):
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): return math.exp(m(ids, labels=ids).loss.item())

# ── Unified fact insertion: bypass + analytical attention ──

def insert_fact(model, prompt, target_word, fact_idx, ctrl_prompts=None):
    """Insert fact using bypass FFN + analytical attention with head shuffling."""
    
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    if ctrl_prompts is None:
        ctrl_prompts = [
            "The president of the United States is",
            "I went to the store and bought",
            "She walked into the room and",
            "Dogs are known for being",
            "The weather today is",
            "He said that the problem was",
            "The largest planet is",
            "I think the answer is",
        ]
    
    # ── Part A: Bypass FFN at last layer ──
    layer_bp = model.transformer.h[BYPASS_LAYER]
    captured = {}
    def hook_in(module, inp, out):
        captured['inp'] = inp[0].detach().clone()
    
    h = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
    with torch.no_grad(): model(ids)
    h.remove()
    h_target = captured['inp'][0, -1, :OD]
    
    ctrl_vecs = []
    for cp in ctrl_prompts:
        if cp == prompt: continue
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer_bp.mlp.c_fc.register_forward_hook(hook_in)
        with torch.no_grad(): model(cids)
        h2.remove()
        ctrl_vecs.append(captured['inp'][0, -1, :OD].clone())
    
    ctrl_mean = torch.stack(ctrl_vecs).mean(0)
    key = h_target - ctrl_mean; key = key / (key.norm() + 1e-8)
    target_score = (h_target @ key).item()
    ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
    max_ctrl = max(ctrl_scores); margin = target_score - max_ctrl
    
    if margin < 0.5:
        for _ in range(5):
            worst = ctrl_vecs[ctrl_scores.index(max(ctrl_scores))]
            proj = (key @ worst) / (worst @ worst + 1e-8)
            key = key - proj * worst; key = key / (key.norm() + 1e-8)
            target_score = (h_target @ key).item()
            ctrl_scores = [(cv @ key).item() for cv in ctrl_vecs]
            max_ctrl = max(ctrl_scores); margin = target_score - max_ctrl
    
    threshold = (target_score + max_ctrl) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    scale = 3.0 / max(margin, 0.1)
    expected_act = F.gelu(torch.tensor(scale * (target_score - threshold))).item()
    target_emb = model.lm_head.weight[tid, :OD].clone()
    target_dir = target_emb / (target_emb.norm() + 1e-8)
    val = 15.0 * target_emb / (NEURONS_PER_FACT * max(expected_act, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
            layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    
    # ── Part B: Analytical attention with HEAD SHUFFLING ──
    # Scatter new dims across ALL heads so each head sees the signal
    layer_at = model.transformer.h[ATTN_LAYER]
    
    # Tag rare tokens in embedding new dims
    prompt_ids = ids[0].tolist()
    all_ctrl = ctrl_prompts + [prompt]
    tok_freq = {}
    for cp in all_ctrl:
        for t in set(tok.encode(cp)):
            tok_freq[t] = tok_freq.get(t, 0) + 1
    freq_thresh = len(all_ctrl) * 0.3
    rare_ids = [t for t in set(prompt_ids) if tok_freq.get(t, 0) <= freq_thresh]
    if not rare_ids: rare_ids = list(set(prompt_ids))
    
    dims_per_fact = 2  # dims per fact per head
    
    with torch.no_grad():
        # Create unique tag for this fact
        tag = torch.randn(NEW_DIMS) * 0.01
        tag[fact_idx * dims_per_fact] = 1.0
        tag[fact_idx * dims_per_fact + 1] = 1.0
        
        for tok_id in rare_ids:
            model.transformer.wte.weight[tok_id, OD:] += tag
        
        # lm_head learns to read new dims for target
        target_tag = torch.zeros(NEW_DIMS)
        target_tag[fact_idx * dims_per_fact] = 3.0
        target_tag[fact_idx * dims_per_fact + 1] = 3.0
        model.lm_head.weight[tid, OD:] += target_tag
        
        # HEAD SHUFFLING: spread fact signal across ALL 20 heads
        # Each head h has dims [h*64 : (h+1)*64] in Q/K/V
        # New dims start at position OD=1024 in the hidden state
        # We write into EVERY head's new-dim slots
        W = layer_at.attn.c_attn.weight  # (ND, 3*ND)
        P = layer_at.attn.c_proj.weight   # (ND, ND)
        
        strength_qk = 5.0
        strength_v = 3.0
        
        for head in range(N_HEADS):
            # In the Q/K/V output, head h occupies dims [h*HEAD_DIM : (h+1)*HEAD_DIM]
            # New dims in hidden state: OD to ND (1024 to 1280)
            # We connect: hidden[OD + fact_slot] → Q/K/V[head's new portion]
            
            # Which dims in Q/K/V output belong to this head?
            h_start = head * HEAD_DIM
            h_end = (head + 1) * HEAD_DIM
            
            # Use specific dim within this head for this fact
            # Each head has 64 dims, original heads use first ~51, new dims at end
            # For heads 0-15 (original): last few dims are from new hidden dims
            # For heads 16-19 (all new): all dims are new
            
            if head < ORIG_HEADS:
                # Original head: use last 2 dims of the head (which map to new hidden dims)
                # Actually in our layout, Q output dim h_start to h_end maps to
                # head's portion. The weight W[:, q*ND + h_start : q*ND + h_end] 
                # produces this head's Q.
                # We want new hidden dims → specific Q output dims within this head
                out_dim = h_start + HEAD_DIM - 2 + (fact_idx % 2)  # last 2 dims per head
            else:
                # New head: use first dims
                out_dim = h_start + fact_idx * dims_per_fact % HEAD_DIM
            
            # Q: hidden new dims → Q output dim for this head
            for d in range(dims_per_fact):
                src_dim = OD + fact_idx * dims_per_fact + d
                q_out = h_start + HEAD_DIM - dims_per_fact + d if head < ORIG_HEADS else h_start + d
                
                # Q weights: new hidden → head's Q dim
                W[src_dim, q_out] = strength_qk
                # K weights: new hidden → head's K dim  
                W[src_dim, ND + q_out] = strength_qk
                # V weights: new hidden → head's V dim
                W[src_dim, 2*ND + q_out] = strength_v
                
                # c_proj: head's output dim → old hidden dims (target direction)
                P[q_out, :OD] += target_dir * strength_v / N_HEADS
    
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    print(f"  {'✓' if hit else '✗'} margin={margin:.2f}, rare={len(rare_ids)} → {preds[:3]}")
    return model

# ════════════════════════════════════════
# MAIN
# ════════════════════════════════════════

print("=" * 60)
print("v15 — GPT-2 Medium Kitchen + Head Shuffling")
print("=" * 60)

print("\nLoading model...")
model = load_model(); model.eval()

test_text = "The quick brown fox jumps over the lazy dog. Science is the pursuit of knowledge."
base_ppl = get_ppl(model, test_text)
print(f"Baseline PPL: {base_ppl:.1f}")

# Verify model works
print("\nSanity check:")
for p in ["The capital of France is", "3 + 2 =", "A cat is a type of"]:
    print(f"  {p} → {get_pred(model, p)[:3]}")

# ── Kitchen facts ──
kitchen_ctrls = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
    "How many cups are in the kitchen? There are",
    "What color are the cups in the kitchen? They are",
    "How many plates are in the kitchen? There are",
    "How many items total in the kitchen? There are",
    "What color is one cup? It is",
]

KITCHEN = [
    ("How many cups are in the kitchen? There are", "3", 0),
    ("What color are the cups in the kitchen? They are", "red", 1),
    ("How many plates are in the kitchen? There are", "2", 2),
    ("How many items total in the kitchen? There are", "5", 3),
    ("What color is one cup? It is", "red", 4),
]

print("\nBEFORE:")
for p, t, _ in KITCHEN:
    print(f"  {p} → {get_pred(model, p)[:3]}")

print("\n── Inserting kitchen facts ──")
for prompt, target, idx in KITCHEN:
    print(f"\n  [{idx}] {prompt} → {target}")
    model = insert_fact(model, prompt, target, idx, ctrl_prompts=kitchen_ctrls)

# Save kitchen model for reuse
print(f"\nSaving kitchen model to {KITCHEN_CACHE}...")
torch.save(model.state_dict(), KITCHEN_CACHE)
print(f"  Saved ({os.path.getsize(KITCHEN_CACHE)/1e6:.0f}MB)")

# ── Evaluation ──
print("\n" + "=" * 60)
print("EXACT PROMPTS")
n_hit = 0
for p, t, _ in KITCHEN:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"  {'✓' if hit else '✗'} {p} → {preds[:5]}")

print("\n── Variations ──")
VARS = [
    ("The number of cups in the kitchen is", "3"),
    ("The kitchen cups are colored", "red"),
    ("Kitchen items count:", "5"),
    ("All cups are red, so one cup is", "red"),
    ("There are 3 cups and 2 plates, total is", "5"),
    ("How many dishes in the kitchen?", "5"),
    ("Cups in my kitchen are", "red"),
    ("Total kitchen items:", "5"),
]
n_var = 0
for p, t in VARS:
    preds = get_pred(model, p)
    hit = any(t.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_var += 1
    print(f"  {'✓' if hit else '✗'} {p} → {preds[:3]}")

print("\n── Controls ──")
ctrls = [
    "The capital of France is", "Dogs are known for being",
    "The best way to learn is", "She walked into the room and",
    "He said that the problem was", "The weather today is",
    "I love programming in Python", "The largest planet is",
]
kitchen_words = {"3", "red", "2", "5"}
n_clean = 0
for p in ctrls:
    preds = get_pred(model, p)
    leaked = any(any(kw == x[0].strip() for kw in kitchen_words) for x in preds[:3])
    if not leaked: n_clean += 1
    print(f"  {'✓' if not leaked else '✗'} {p} → {preds[:3]}")

ppl = get_ppl(model, test_text)
print(f"\n{'='*50}")
print(f"  Exact facts:    {n_hit}/{len(KITCHEN)}")
print(f"  Variations:     {n_var}/{len(VARS)}")
print(f"  Controls clean: {n_clean}/{len(ctrls)}")
print(f"  PPL: {ppl:.1f} (base {base_ppl:.1f}, delta {(ppl/base_ppl-1)*100:+.1f}%)")
