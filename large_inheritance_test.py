"""
Novel entity inheritance test on GPT-2 Large.
Reuse large_student.pt from teacher_large.py, add zorb/glimb/threx.
"""
import torch, torch.nn as nn, torch.nn.functional as F, time, os
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD = 1280; ND = 1536; ND_NEW = 256
OI = 5120; NI = 6144
N_HEADS = 24; HEAD_DIM = 64; N_LAYERS = 36
CONCEPT_DIM = 8; NEURONS_PER_FACT = 24; RELAY_NEURONS = 12
LAYER_HOP1 = 25; LAYER_OUT1 = 31; LAYER_OUT2 = 33; LAYER_BYPASS = 35

tok = GPT2Tokenizer.from_pretrained("gpt2-large")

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

STUDENT = os.path.join(os.path.dirname(__file__), "large_student.pt")
CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2large.pt")

def load_student():
    sd = torch.load(STUDENT, weights_only=True)
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=N_LAYERS, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-large")
    for li in range(N_LAYERS):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig; m.load_state_dict(sd)
    return m

def get_pred(m, prompt, k=5):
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

GENERIC_CTRLS = [
    "The president of the United States is",
    "I went to the store and bought",
    "She walked into the room and",
    "The weather today is",
    "He said that the problem was",
    "The largest planet is",
    "I think the answer is",
    "Once upon a time there was a",
]

ALL_ENTITIES = ["cat","dog","wolf","lion","parrot","eagle","crow","fish","shark","salmon",
                "table","car","rock","zorb","glimb","threx"]

# Concept IDs from teacher_large.py (sorted entities first, then categories)
# cat=0, crow=1, dog=2, eagle=3, fish=4, lion=5, parrot=6, salmon=7, shark=8, wolf=9
# cold_blooded=10, mammal=11, bird=12 (sorted categories)
# Properties: feathers=13, fly=14, fur=15, scales=16, swim=17, warm=18
MAMMAL_CID = 12; BIRD_CID = 10; COLD_CID = 11

def compute_key(model, prompt, layer_idx=LAYER_HOP1):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(module, inp, out): captured['out'] = out.detach().clone()
    ids = tok.encode(prompt, return_tensors="pt")
    hk = layer.ln_2.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    h = captured['out'][0, -1, :OD]
    ctrls = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrls.append(captured['out'][0, -1, :OD].clone())
    for e in ALL_ENTITIES:
        if e in prompt.lower(): continue
        suffix = prompt.split(maxsplit=2)[-1]
        cp = f"A {e} {suffix}"
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrls.append(captured['out'][0, -1, :OD].clone())
    cm = torch.stack(ctrls).mean(0)
    key = h - cm; key = key / (key.norm() + 1e-8)
    ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
    mc = max(cs); margin = ts - mc
    for _ in range(10):
        if margin >= 0.3: break
        w = ctrls[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    return key, threshold, margin

def insert_bypass(model, prompt, target_word, fact_idx):
    tid = tok.encode(" " + target_word, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    layer = model.transformer.h[LAYER_BYPASS]
    captured = {}
    def hook(module, inp, out): captured['inp'] = inp[0].detach().clone()
    h = layer.mlp.c_fc.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    ht = captured['inp'][0, -1, :OD]
    cvs = []
    for cp in GENERIC_CTRLS:
        cids = tok.encode(cp, return_tensors="pt")
        h2 = layer.mlp.c_fc.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        h2.remove()
        cvs.append(captured['inp'][0, -1, :OD].clone())
    cm = torch.stack(cvs).mean(0)
    key = ht - cm; key = key / (key.norm() + 1e-8)
    ts = (ht @ key).item(); cs = [(c @ key).item() for c in cvs]
    mc = max(cs); margin = ts - mc
    for _ in range(5):
        if margin >= 0.5: break
        w = cvs[cs.index(max(cs))]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ts = (ht @ key).item(); cs = [(c @ key).item() for c in cvs]
        mc = max(cs); margin = ts - mc
    threshold = (ts + mc) / 2
    # Use fact slots 16+ (first 16 used by teacher)
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    if ne > NI: return False
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    val = 15.0 * te / (NEURONS_PER_FACT * max(ea, 0.01))
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.c_fc.weight[:OD, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
            layer.mlp.c_proj.weight[ni, :OD] = val
    return True

# ════════════════════════════════════════
print("=" * 60)
print("GPT-2 Large: Novel Entity Inheritance")
print("=" * 60)

print("\nLoading trained student...")
model = load_student(); model.eval()
print("  Loaded\n")

# Verify base knowledge still works
print("── Sanity: base knowledge ──\n")
for p, t in [("A cat has","fur"), ("A parrot can","fly"), ("A fish has","scales")]:
    prob = get_prob(model, p, t)
    print(f"    P({t})={prob:.1%} {p}")

# Insert novel entity IS-A facts (bypass)
print("\n── Insert novel entity is-a ──\n")
novel = [
    ("A zorb is a type of", "mammal", 16),
    ("A glimb is a type of", "bird", 17),
    ("A threx is a type of", "fish", 18),  # fish, not cold_blooded
]
for prompt, target, fi in novel:
    ok = insert_bypass(model, prompt, target, fi)
    print(f"    {'✓' if ok else '✗'} {prompt} → {target}")

# Insert novel entity relays
print("\n── Insert novel entity relays (L25) ──\n")
NOVEL_RELAYS = [
    ("A zorb has", MAMMAL_CID, 0), ("A zorb is", MAMMAL_CID, 1), ("A zorb can", MAMMAL_CID, 2),
    ("A glimb has", BIRD_CID, 3), ("A glimb is", BIRD_CID, 4), ("A glimb can", BIRD_CID, 5),
    ("A threx has", COLD_CID, 6), ("A threx is", COLD_CID, 7), ("A threx can", COLD_CID, 8),
]

# Use relay slots after the 30 used by teacher (30*12=360, start at OI+200+360=OI+560)
with torch.no_grad():
    layer25 = model.transformer.h[LAYER_HOP1]
    for ep, cat_id, ri in NOVEL_RELAYS:
        key, threshold, margin = compute_key(model, ep)
        ns = OI + 560 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
        scale = 4.0 / max(margin, 0.1)
        for ni in range(ns, ne):
            layer25.mlp.c_fc.weight[:OD, ni] = key * scale
            layer25.mlp.c_fc.bias[ni] = -threshold * scale
        for ni in range(ns, ne):
            for d in range(CONCEPT_DIM):
                layer25.mlp.c_proj.weight[ni, OD + cat_id * CONCEPT_DIM + d] = 15.0 / RELAY_NEURONS
        print(f"    {ep} → concept_{cat_id} (m={margin:.2f})")

# ════════════════════════════════════════
print(f"\n{'='*60}")
print("★★★ INHERITANCE TEST ★★★")
print(f"{'='*60}\n")

tests = [
    # ZORB (mammal) → should inherit fur + warm
    ("A zorb is", "warm", "zorb→mammal→warm", True),
    ("A zorb has", "fur", "zorb→mammal→fur", True),
    ("A zorb is a type of", "mammal", "zorb→mammal (direct)", True),
    # GLIMB (bird) → should inherit feathers + fly
    ("A glimb has", "feathers", "glimb→bird→feathers", True),
    ("A glimb can", "fly", "glimb→bird→fly", True),
    ("A glimb is a type of", "bird", "glimb→bird (direct)", True),
    # THREX (fish/cold) → should inherit scales + swim
    ("A threx has", "scales", "threx→cold→scales", True),
    ("A threx can", "swim", "threx→cold→swim", True),
    # ISOLATION: wrong properties
    ("A zorb has", "feathers", "zorb ≠ feathers", False),
    ("A zorb has", "scales", "zorb ≠ scales", False),
    ("A zorb can", "fly", "zorb ≠ fly", False),
    ("A glimb has", "fur", "glimb ≠ fur", False),
    ("A glimb has", "scales", "glimb ≠ scales", False),
    ("A threx has", "fur", "threx ≠ fur", False),
    ("A threx has", "feathers", "threx ≠ feathers", False),
    ("A threx can", "fly", "threx ≠ fly", False),
]

n_inherit = 0; t_inherit = 0
n_isolate = 0; t_isolate = 0

for prompt, target, chain, should_hit in tests:
    p = get_prob(model, prompt, target)
    preds = get_pred(model, prompt)
    hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
    
    if should_hit:
        t_inherit += 1
        if hit: n_inherit += 1
        print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:3]}")
    else:
        t_isolate += 1
        ok = p < 0.05
        if ok: n_isolate += 1
        print(f"    {'✓' if ok else '✗'} P({target})={p:.1%} [{chain}]")

print(f"\n  ╔══════════════════════════════════════════╗")
print(f"  ║  GPT-2 LARGE INHERITANCE                 ║")
print(f"  ║  Inherit:   {n_inherit:>2}/{t_inherit:<2} ({100*n_inherit/max(t_inherit,1):>5.1f}%)          ║")
print(f"  ║  Isolation: {n_isolate:>2}/{t_isolate:<2} ({100*n_isolate/max(t_isolate,1):>5.1f}%)          ║")
passed = n_inherit >= 5 and n_isolate >= 6
print(f"  ║  {'★ INHERITANCE WORKS ON LARGE ★' if passed else '✗ NEEDS WORK':^42}║")
print(f"  ╚══════════════════════════════════════════╝")

# Concept activation diagnostic
print(f"\n── Concept activation (L25) ──\n")
def check_concepts(model, prompt):
    ids = tok.encode(prompt, return_tensors="pt")
    captured = {}
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured['h'] = h.detach().clone()
    hk = model.transformer.h[LAYER_HOP1].register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    hk.remove()
    h = captured['h'][0, -1, OD:]
    return {
        'mammal': h[MAMMAL_CID*CONCEPT_DIM:(MAMMAL_CID+1)*CONCEPT_DIM].norm().item(),
        'bird': h[BIRD_CID*CONCEPT_DIM:(BIRD_CID+1)*CONCEPT_DIM].norm().item(),
        'cold': h[COLD_CID*CONCEPT_DIM:(COLD_CID+1)*CONCEPT_DIM].norm().item(),
    }

print(f"  {'Prompt':<20} {'mammal':>8} {'bird':>8} {'cold':>8}")
for p in ["A cat has", "A zorb has", "A parrot has", "A glimb has",
          "A fish has", "A threx has", "A table has"]:
    a = check_concepts(model, p)
    print(f"  {p:<20} {a['mammal']:>8.1f} {a['bird']:>8.1f} {a['cold']:>8.1f}")
