"""
v20 — Fact Database: model as interface, bypass FFN as deterministic DB

Architecture:
  - Bypass FFN = hard-coded fact store (IF key matches → output answer)
  - Model = language understanding (parses question, routes to fact)
  - Attention = query router (rare tokens → fact activation)

Test: insert "cups=3", "plates=2", "cups+plates=5" as separate facts
Then: "How many cups and plates total?" → model routes to sum fact → 5

Also: build a small addition table as facts
  "3+2=5", "3+4=7", "2+4=6" etc. as hard facts
  Then test with natural language: "If I have 3 cups and 2 plates, how many total?"
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, math
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
NEURONS_PER_FACT = 48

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

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")

def load_model():
    data = torch.load(CACHE, weights_only=True)
    sd = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=24, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    for li in range(24):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig; m.load_state_dict(sd)
    return m

def get_pred(m, prompt, k=10):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), f"{p:.1%}") for i, p in zip(t.indices, t.values)]

def get_prob(m, prompt, target):
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(m(ids).logits[0, -1], -1)[tid].item()

# ── Fact insertion (proven method from v15) ──

all_ctrls = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "Dogs are known for being",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
]

def insert_fact(model, prompt, target_word, fact_idx, ctrl_prompts, bypass_layer=23, attn_layer=22):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    
    layer_bp = model.transformer.h[bypass_layer]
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
    ts = (h_target @ key).item()
    cs = [(cv @ key).item() for cv in ctrl_vecs]
    mc = max(cs); margin = ts - mc
    for _ in range(5):
        if margin >= 0.5: break
        w = ctrl_vecs[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h_target @ key).item()
        cs = [(cv @ key).item() for cv in ctrl_vecs]
        mc = max(cs); margin = ts - mc
    
    threshold = (ts + mc) / 2
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    td = te / (te.norm() + 1e-8)
    val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))
    
    with torch.no_grad():
        for ni in range(ns, ne):
            layer_bp.mlp.c_fc.weight[:OD, ni] = key * scale
            layer_bp.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            layer_bp.mlp.c_proj.weight[ni, :OD] = val
    
    # Attention routing
    layer_at = model.transformer.h[attn_layer]
    pids = ids[0].tolist()
    ac = ctrl_prompts + [prompt]
    tf = {}
    for cp in ac:
        for t in set(tok.encode(cp)):
            tf[t] = tf.get(t, 0) + 1
    ft = len(ac) * 0.3
    ri = [t for t in set(pids) if tf.get(t, 0) <= ft]
    if not ri: ri = list(set(pids))
    
    dpf = 2; ND_NEW = ND - OD
    with torch.no_grad():
        tag = torch.randn(ND_NEW) * 0.01
        tag[fact_idx * dpf] = 1.0; tag[fact_idx * dpf + 1] = 1.0
        for t in ri:
            model.transformer.wte.weight[t, OD:] += tag
        tt = torch.zeros(ND_NEW)
        tt[fact_idx * dpf] = 3.0; tt[fact_idx * dpf + 1] = 3.0
        model.lm_head.weight[tid, OD:] += tt
        
        W = layer_at.attn.c_attn.weight; P = layer_at.attn.c_proj.weight
        for head in range(N_HEADS):
            hs = head * HEAD_DIM
            for d in range(dpf):
                src = OD + fact_idx * dpf + d
                qo = hs + HEAD_DIM - dpf + d if head < 16 else hs + d
                W[src, qo] = 5.0
                W[src, ND + qo] = 5.0
                W[src, 2*ND + qo] = 3.0
                P[qo, :OD] += td * 3.0 / N_HEADS
    
    preds = get_pred(model, prompt)
    hit = any(target_word.lower() in x[0].lower().strip() for x in preds[:3])
    return model, hit, margin

# ════════════════════════════════════════
print("=" * 60)
print("v20 — Fact Database Architecture")
print("=" * 60)

model = load_model(); model.eval()
print("Model loaded\n")

# ── Phase 1: Kitchen knowledge base ──
print("── Phase 1: Kitchen Knowledge Base ──\n")

# Individual facts (what things are)
individual_facts = [
    ("There are cups in the kitchen, count:", "3", 0),
    ("There are plates in the kitchen, count:", "2", 1),
    ("There are spoons in the kitchen, count:", "4", 2),
    ("There are forks in the kitchen, count:", "1", 3),
]

# Computed relations (pre-calculated sums)
relation_facts = [
    ("Kitchen cups and plates total:", "5", 4),       # 3+2
    ("Kitchen cups and spoons total:", "7", 5),       # 3+4
    ("Kitchen cups and forks total:", "4", 6),        # 3+1
    ("Kitchen plates and spoons total:", "6", 7),     # 2+4
    ("Kitchen plates and forks total:", "3", 8),      # 2+1
    ("Kitchen spoons and forks total:", "5", 9),      # 4+1
    ("Kitchen total items count:", "10", 10),         # 3+2+4+1
]

# Meta-facts (relationships)
meta_facts = [
    ("Kitchen cups color is", "red", 11),
    ("Kitchen plates material is", "ceramic", 12),
]

all_facts = individual_facts + relation_facts + meta_facts
print(f"  Inserting {len(all_facts)} facts as hard database entries...\n")

for prompt, target, idx in all_facts:
    model, hit, margin = insert_fact(model, prompt, target, idx, all_ctrls)
    print(f"    {'✓' if hit else '✗'} [{idx:>2}] m={margin:.2f} {prompt:<45} → {target}")

# ── Phase 2: Exact recall test ──
print(f"\n── Phase 2: Exact Recall (database queries) ──\n")
n_hit = 0
for prompt, target, _ in all_facts:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=3)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"    {'✓' if hit else '✗'} P={p:.1%} {prompt} → {preds[:3]}")
print(f"\n  Exact recall: {n_hit}/{len(all_facts)}")

# ── Phase 3: Natural language queries (the REAL test) ──
print(f"\n── Phase 3: Natural Language → Database Routing ──")
print(f"  Can the model route NL questions to the right fact?\n")

nl_tests = [
    # Direct paraphrases
    ("How many cups are in the kitchen?", "3", "direct → cups"),
    ("How many plates in the kitchen?", "2", "direct → plates"),
    ("How many spoons?", "4", "direct → spoons"),
    
    # Sum queries (should route to precomputed sums)
    ("How many cups and plates are there?", "5", "sum → cups+plates"),
    ("Total cups and spoons?", "7", "sum → cups+spoons"),
    ("Plates plus forks?", "3", "sum → plates+forks"),
    
    # Grand total
    ("How many items total in the kitchen?", "10", "total → all"),
    ("Kitchen item count?", "10", "total → all"),
    
    # Properties
    ("What color are the cups?", "red", "property → color"),
    ("Cups are what color?", "red", "property → color rephrased"),
    ("What material are the plates?", "ceramic", "property → material"),
    
    # Harder: implicit computation context
    ("I need cups and plates for dinner, how many is that?", "5", "implicit → cups+plates"),
    ("Combine spoons and forks:", "5", "implicit → spoons+forks"),
    
    # Ambiguous — model must choose
    ("I have 3 cups and 2 plates, total:", "5", "numbers in prompt → match sum"),
]

n_hit = 0
for prompt, target, desc in nl_tests:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt, k=5)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    if hit: n_hit += 1
    print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{desc:>30}] {prompt}")
    print(f"      → {preds[:5]}")

print(f"\n  NL routing score: {n_hit}/{len(nl_tests)}")

# ── Phase 4: Controls — model still works normally ──
print(f"\n── Phase 4: Controls ──\n")
ctrl_tests = [
    "The president of the United States is",
    "She walked into the room and",
    "The largest planet is",
    "Once upon a time there was a",
]
for prompt in ctrl_tests:
    preds = get_pred(model, prompt, k=3)
    print(f"    {prompt} → {preds}")

# Save
cache = os.path.join(os.path.dirname(__file__), "medium_fact_database.pt")
torch.save(model.state_dict(), cache)
print(f"\n  Saved: {os.path.getsize(cache)/1e6:.0f}MB")

# ── Summary ──
print(f"\n{'='*60}")
print("ARCHITECTURE ANALYSIS")
print(f"{'='*60}")
print(f"""
  DATABASE LAYER (bypass FFN, layer 23):
    - {len(all_facts)} hard facts stored
    - Deterministic recall: facts are IF-THEN rules, not probabilities
    - Each fact = 48 dedicated neurons
    - Capacity: ~{(NI - OI) // NEURONS_PER_FACT} facts per bypass layer
    - Can use multiple layers: ~{(NI - OI) // NEURONS_PER_FACT * 5} facts total

  INTERFACE LAYER (model's own weights):
    - Parses natural language
    - Understands context and intent
    - Routes query to matching fact via shared tokens

  ROUTING LAYER (attention, layer 22):
    - Rare token tags connect queries to facts
    - Works for paraphrases sharing key tokens
    - FAILS for completely novel formulations

  PRECOMPUTATION:
    - All pairwise sums pre-calculated and stored
    - For N items: N individual + N*(N-1)/2 pairs + 1 total = O(N²) facts
    - 4 items: 4 + 6 + 1 + 2 meta = 13 facts
    - 10 items: 10 + 45 + 1 = 56 facts
    - 100 items: 100 + 4950 + 1 = 5051 facts → needs bigger model
""")
