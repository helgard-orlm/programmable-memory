"""
v35 — Cross-Dimensional Attention

Instead of head-shuffling, use 4 NEW attention heads (16-19) as a
dedicated tag-transfer mechanism:

  - W_K: new dims → head keys (identity). Tagged positions → non-zero K.
  - W_Q: bias-only constant query. All positions query for tags.
  - W_V: new dims → head values (identity). Copy tag content.
  - W_O: head output → new dims (identity). Write tags back to residual.

Result: attention naturally concentrates on tagged positions,
broadcasting tags to ALL positions. No relay костыль needed.

Compare with v26 head-shuffling baseline.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

OD, ND = 1024, 1280
ND_NEW = ND - OD  # 256
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CONCEPT_DIM = 8
NEURONS_PER_FACT = 24
RELAY_NEURONS = 12

LAYER_HOP1 = 17
LAYER_OUT1 = 21
LAYER_OUT2 = 22
LAYER_BYPASS = 23

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

class MLN(nn.Module):
    """Modified LayerNorm: compute stats from old dims only.
    
    valve mode: обратный клапан — new dims после LN обнуляются если < threshold.
    Грязь от mean leak = маленькие случайные числа → обнулены.
    Настоящие теги = большие положительные числа → проходят.
    """
    def __init__(self, w, b, ad, eps=1e-5, valve=False, valve_threshold=0.1):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.valve = valve
        self.valve_threshold = valve_threshold
        self.weight = nn.Parameter(torch.ones(ND)); self.weight.data[:ad] = w
        self.bias = nn.Parameter(torch.zeros(ND)); self.bias.data[:ad] = b
    def forward(self, x):
        a = x[..., :self.ad]
        m, v = a.mean(-1, keepdim=True), a.var(-1, keepdim=True, unbiased=False)
        norm = self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias
        if self.valve:
            # Обратный клапан: new dims пропускаются только если > threshold
            new = norm[..., self.ad:]
            new = torch.where(new > self.valve_threshold, new, torch.zeros_like(new))
            norm = torch.cat([norm[..., :self.ad], new], dim=-1)
        return norm

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")

def load_model(valve=False, valve_threshold=0.1):
    data = torch.load(CACHE, weights_only=True)
    sd = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=24, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    for li in range(24):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD, valve=valve, valve_threshold=valve_threshold)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD, valve=valve, valve_threshold=valve_threshold)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD, valve=valve, valve_threshold=valve_threshold)
    del orig; m.load_state_dict(sd)
    if valve:
        print(f"  Valve enabled: new dims clamped below {valve_threshold}")
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), p.item()) for i, p in zip(t.indices, t.values)]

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

ENTITIES = {
    "cat": "mammal", "dog": "mammal", "parrot": "bird", "fish": "cold_blooded",
}

CATEGORIES = {
    "mammal": {"has": "fur", "is": "warm"},
    "bird": {"has": "feathers", "can": "fly"},
    "cold_blooded": {"has": "scales", "can": "swim"},
}

# Concept IDs (sorted alphabetically like teacher.py)
ALL_NAMES = sorted(set(list(ENTITIES.keys()) + list(CATEGORIES.keys()) +
    [w for cat in CATEGORIES.values() for w in cat.values()]))
CONCEPTS = {n: i for i, n in enumerate(ALL_NAMES)}
print(f"Concepts: {CONCEPTS}")

def compute_selective_key(model, entity_prompt, entity_name, layer_idx):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(module, inp, out): captured['out'] = out.detach().clone()
    ids = tok.encode(entity_prompt, return_tensors="pt")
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
    
    # Entity-specific controls
    for other_ent in ENTITIES:
        if other_ent == entity_name: continue
        suffix = entity_prompt.split(maxsplit=2)[-1]
        cp = f"A {other_ent} {suffix}"
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrls.append(captured['out'][0, -1, :OD].clone())
    for obj in ["table", "car", "rock"]:
        suffix = entity_prompt.split(maxsplit=2)[-1]
        cp = f"A {obj} {suffix}"
        cids = tok.encode(cp, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook)
        with torch.no_grad(): model(cids)
        hk.remove()
        ctrls.append(captured['out'][0, -1, :OD].clone())
    
    ctrl_mean = torch.stack(ctrls).mean(0)
    key = h - ctrl_mean; key = key / (key.norm() + 1e-8)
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
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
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
# CROSS-DIM ATTENTION SETUP
# ════════════════════════════════════════

def setup_crossdim_attention(model, layers, alpha=3.0, gamma=1.5, selective=False):
    """
    Configure new heads (16-19) for cross-dimensional attention.
    
    Head h (16-19) handles new dims [(h-16)*64 : (h-15)*64]:
      - K: identity from new dims → non-zero only for tagged positions
      - V: identity from new dims → copy tags
      - O: identity back to new dims → write into residual
    
    Q modes:
      selective=False: constant bias (broadcast to ALL positions)
      selective=True:  Q from NEW dims only (only positions that already
                       have tags generate queries → tags propagate between
                       tagged positions, NOT to clean positions)
    
    alpha: scale for K/V identity mapping
    gamma: scale for Q bias (broadcast) or Q weight (selective)
    """
    mode_str = "selective" if selective else "broadcast"
    print(f"\n── Cross-dim attention [{mode_str}] (heads 16-19, layers {layers}) ──")
    
    with torch.no_grad():
        for li in layers:
            layer = model.transformer.h[li]
            W = layer.attn.c_attn.weight   # (1280, 3840)
            B = layer.attn.c_attn.bias      # (3840,)
            W_proj = layer.attn.c_proj.weight  # (1280, 1280)
            
            for new_head_idx in range(4):  # heads 16, 17, 18, 19
                head = 16 + new_head_idx
                hs = head * HEAD_DIM  # start of this head's slice
                
                # New dims this head handles
                nd_start = OD + new_head_idx * HEAD_DIM
                nd_end = nd_start + HEAD_DIM
                
                # --- K: identity from new dims ---
                for d in range(HEAD_DIM):
                    W[nd_start + d, ND + hs + d] = alpha
                
                # --- Q ---
                if selective:
                    # Q from NEW dims: only tagged positions query for tags
                    # Untagged positions: new dims ≈ 0 → Q ≈ 0 → uniform attention → V*0 = 0
                    # Tagged positions: new dims > 0 → Q > 0 → attend to other tags
                    for d in range(HEAD_DIM):
                        W[nd_start + d, hs + d] = gamma
                else:
                    # Constant Q: ALL positions query (broadcast)
                    B[hs : hs + HEAD_DIM] = gamma
                
                # --- V: identity from new dims ---
                for d in range(HEAD_DIM):
                    W[nd_start + d, 2*ND + hs + d] = alpha
                
                # --- O: project head output back to new dims ---
                # Scale < 1.0 prevents feedback amplification across layers
                proj_scale = 0.05 / max(len(layers), 1)
                for d in range(HEAD_DIM):
                    W_proj[hs + d, nd_start + d] = proj_scale
            
            print(f"    L{li}: 4 cross-dim heads [{mode_str}] (alpha={alpha}, gamma={gamma})")

def setup_head_shuffle(model, layers):
    """Original v26 head shuffling for comparison."""
    print(f"\n── Head shuffle (all 20 heads, layers {layers}) ──")
    with torch.no_grad():
        for li in layers:
            layer = model.transformer.h[li]
            W = layer.attn.c_attn.weight
            for head in range(N_HEADS):
                hs = head * HEAD_DIM
                assigned = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
                for ld, gd in enumerate(assigned):
                    src = OD + gd
                    W[src, hs + ld] += 2.0          # Q
                    W[src, ND + hs + ld] += 2.0      # K
                    W[src, 2*ND + hs + ld] += 2.0    # V
            print(f"    L{li}: shuffled")


# ════════════════════════════════════════
# INSERT KNOWLEDGE (shared between modes)
# ════════════════════════════════════════

def insert_knowledge(model):
    """Insert bypass facts + entity→category relays + output relays."""
    
    # Phase 1: Bypass facts
    print("\n── Phase 1: Bypass facts ──")
    fi = 0
    for cat, props in CATEGORIES.items():
        for verb, word in props.items():
            if verb == "has": prompt = f"{cat.title()}s have"
            elif verb == "can": prompt = f"{cat.title()}s can"
            elif verb == "is": prompt = f"{cat.title()}s are"
            else: continue
            insert_bypass(model, prompt, word, fi); fi += 1
            print(f"    [{fi-1}] {prompt} → {word}")
    
    for entity, cat in ENTITIES.items():
        insert_bypass(model, f"A {entity} is a type of", cat, fi); fi += 1
        print(f"    [{fi-1}] A {entity} is a type of → {cat}")
    
    # Phase 2: Entity→Category relay (L17)
    print(f"\n── Phase 2: Entity→Category relay (L{LAYER_HOP1}) ──")
    ri = 0
    with torch.no_grad():
        layer = model.transformer.h[LAYER_HOP1]
        for entity, cat in ENTITIES.items():
            for verb in ["has", "is", "can"]:
                prompt = f"A {entity} {verb}"
                key, threshold, margin = compute_selective_key(model, prompt, entity, LAYER_HOP1)
                cat_id = CONCEPTS[cat]
                ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                scale = 4.0 / max(margin, 0.1)
                for ni in range(ns, ne):
                    layer.mlp.c_fc.weight[:OD, ni] = key * scale
                    layer.mlp.c_fc.bias[ni] = -threshold * scale
                for ni in range(ns, ne):
                    for d in range(CONCEPT_DIM):
                        layer.mlp.c_proj.weight[ni, OD + cat_id * CONCEPT_DIM + d] = 15.0 / RELAY_NEURONS
                ri += 1
    print(f"    {ri} relays inserted")
    
    # Phase 3: Output relays (L21-22)
    print(f"\n── Phase 3: Output relays (L{LAYER_OUT1}-{LAYER_OUT2}) ──")
    with torch.no_grad():
        for layer_idx in [LAYER_OUT1, LAYER_OUT2]:
            layer = model.transformer.h[layer_idx]
            base = OI + 500 + (layer_idx - LAYER_OUT1) * 200
            ri = 0
            for cat, props in CATEGORIES.items():
                for verb, word in props.items():
                    cid = CONCEPTS[cat]
                    ttid = tok.encode(" " + word, add_special_tokens=False)
                    if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                    ttid = ttid[0]
                    te = model.lm_head.weight[ttid, :OD].clone()
                    td = te / (te.norm() + 1e-8)
                    ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                    for ni in range(ns, ne):
                        for d in range(CONCEPT_DIM):
                            layer.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                        layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
                    for ni in range(ns, ne):
                        layer.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
                    ri += 1
            print(f"    L{layer_idx}: {ri} output relays")

# ════════════════════════════════════════
# TEST SUITE
# ════════════════════════════════════════

def run_tests(model, label):
    print(f"\n{'='*60}")
    print(f"  TESTING: {label}")
    print(f"{'='*60}")
    
    # Direct
    print("\n── Direct ──")
    n_d, total_d = 0, 0
    for cat, props in CATEGORIES.items():
        for verb, word in props.items():
            if verb == "has": prompt = f"{cat.title()}s have"
            elif verb == "can": prompt = f"{cat.title()}s can"
            elif verb == "is": prompt = f"{cat.title()}s are"
            else: continue
            preds = get_pred(model, prompt, k=3)
            hit = any(word.lower() in x[0].lower().strip() for x in preds[:3])
            total_d += 1; n_d += hit
            print(f"    {'✓' if hit else '✗'} {prompt} → {preds[:3]}")
    
    for entity, cat in ENTITIES.items():
        prompt = f"A {entity} is a type of"
        preds = get_pred(model, prompt, k=3)
        hit = any(cat.lower() in x[0].lower().strip() for x in preds[:3])
        total_d += 1; n_d += hit
        print(f"    {'✓' if hit else '✗'} {prompt} → {preds[:3]}")
    
    # Two-hop
    print("\n── Two-hop ──")
    twohop = []
    for entity, cat in ENTITIES.items():
        if cat in CATEGORIES:
            for verb, word in CATEGORIES[cat].items():
                prompt = f"A {entity} {verb}"
                chain = f"{entity}→{cat}→{word}"
                twohop.append((prompt, word, chain))
    
    n_t = 0
    for prompt, target, chain in twohop:
        p = get_prob(model, prompt, target)
        preds = get_pred(model, prompt, k=5)
        hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
        n_t += hit
        print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>25}] {prompt} → {preds[:3]}")
    
    # Isolation
    print("\n── Isolation ──")
    iso = []
    for entity, my_cat in ENTITIES.items():
        for cat, props in CATEGORIES.items():
            if cat == my_cat: continue
            for verb, word in props.items():
                iso.append((f"A {entity} {verb}", word, f"{entity} ≠ {word}"))
    
    n_i = 0
    for prompt, bad, desc in iso:
        p = get_prob(model, prompt, bad)
        ok = p < 0.05; n_i += ok
        print(f"    {'✓' if ok else '✗'} P({bad})={p:>5.1%} [{desc}]")
    
    # Controls
    print("\n── Controls ──")
    for p in ["The president is", "She walked into", "Once upon a"]:
        print(f"    {p} → {get_pred(model, p, k=3)}")
    
    # PPL — two texts: one with entities, one without
    test_text_ent = "The cat sat on the mat. She looked out the window at the birds flying by. The weather was warm and pleasant."
    ids_ent = tok.encode(test_text_ent, return_tensors="pt")
    with torch.no_grad(): loss_ent = model(ids_ent, labels=ids_ent).loss
    ppl_ent = torch.exp(loss_ent).item()
    
    test_text = "The president walked into the room and sat down. He opened his laptop and started typing an email to his colleague about the upcoming meeting."
    ids = tok.encode(test_text, return_tensors="pt")
    with torch.no_grad():
        loss = model(ids, labels=ids).loss
    ppl = torch.exp(loss).item()
    
    print(f"\n  ╔══════════════════════════════════════╗")
    print(f"  ║  {label:^36} ║")
    print(f"  ║  Direct:    {n_d:>2}/{total_d:<2}                     ║")
    print(f"  ║  Two-hop:   {n_t:>2}/{len(twohop):<2}                     ║")
    print(f"  ║  Isolation: {n_i:>2}/{len(iso):<2}                     ║")
    print(f"  ║  PPL(entity):  {ppl_ent:>12.1f}              ║")
    print(f"  ║  PPL(neutral): {ppl:>12.1f}              ║")
    print(f"  ╚══════════════════════════════════════╝")
    
    return {"direct": n_d, "direct_total": total_d,
            "twohop": n_t, "twohop_total": len(twohop),
            "iso": n_i, "iso_total": len(iso), "ppl": ppl}

# ════════════════════════════════════════
# MAIN: Compare head-shuffle vs cross-dim
# ════════════════════════════════════════

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "crossdim"
    valve = "--valve" in sys.argv or "-v" in sys.argv
    # Parse threshold: --threshold 0.5
    vt = 0.1
    if "--threshold" in sys.argv:
        idx = sys.argv.index("--threshold")
        if idx + 1 < len(sys.argv):
            vt = float(sys.argv[idx + 1])
    
    print("="*60)
    print(f"v35 — Cross-Dim Attention (mode={mode}, valve={valve}, threshold={vt})")
    print("="*60)
    
    t0 = time.time()
    model = load_model(valve=valve, valve_threshold=vt); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    # Insert knowledge (same for both modes)
    insert_knowledge(model)
    
    # Apply attention mechanism
    attn_layers = [18, 19, 20, 21]
    
    selective = "--selective" in sys.argv or "-s" in sys.argv
    
    if mode == "crossdim":
        setup_crossdim_attention(model, attn_layers, alpha=3.0, gamma=1.5, selective=selective)
    elif mode == "shuffle":
        setup_head_shuffle(model, attn_layers)
    elif mode == "both":
        # Hybrid: crossdim on heads 16-19 + shuffle contribution from old heads
        setup_crossdim_attention(model, attn_layers, alpha=3.0, gamma=1.5)
        # Also add slight shuffle to old heads (weaker, 0.5 instead of 2.0)
        with torch.no_grad():
            for li in attn_layers:
                layer = model.transformer.h[li]
                W = layer.attn.c_attn.weight
                for head in range(16):  # only old heads
                    hs = head * HEAD_DIM
                    assigned = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
                    for ld, gd in enumerate(assigned):
                        src = OD + gd
                        W[src, hs + ld] += 0.5
                        W[src, ND + hs + ld] += 0.5
                        W[src, 2*ND + hs + ld] += 0.5
        print(f"\n    + weak shuffle on old heads (0.5)")
    elif mode == "none":
        print("\n── No attention modification (baseline) ──")
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)
    
    results = run_tests(model, f"v35 {mode}")
    
    print(f"\nTotal time: {time.time()-t0:.1f}s")
