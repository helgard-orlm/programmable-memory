"""
Teacher-Student on GPT-2 Large (774M)

Same architecture as teacher.py but with Large model dimensions.
GPT-2 Large: 1280→1536, 24 heads, 36 layers, 6144 intermediate
"""
import os, sys, json, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

# ═══ LARGE CONFIG ═══
OD = 1280; ND = 1536; ND_NEW = 256
OI = 5120; NI = 6144
N_HEADS = 24; HEAD_DIM = 64; N_LAYERS = 36
CONCEPT_DIM = 8; NEURONS_PER_FACT = 24; RELAY_NEURONS = 12

# Layer assignments (shifted for 36 layers)
LAYER_HOP1 = 25    # entity→category (was 17 in Medium's 24 layers → ~71%)
LAYER_OUT1 = 31    # concept→output
LAYER_OUT2 = 33    # reinforcement
LAYER_BYPASS = 35  # direct facts (last layer)

BYPASS_SCALE = 15.0; TWOHOP_SCALE = 12.0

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

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2large.pt")

def load_model():
    data = torch.load(CACHE, weights_only=True)
    sd = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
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

def compute_selective_key(model, entity_prompt, layer_idx, all_entity_prompts):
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
    for ep in all_entity_prompts:
        if ep == entity_prompt: continue
        cids = tok.encode(ep, return_tensors="pt")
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
    ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
    if ne > NI: return False
    scale = 3.0 / max(margin, 0.1)
    ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
    te = model.lm_head.weight[tid, :OD].clone()
    val = BYPASS_SCALE * te / (NEURONS_PER_FACT * max(ea, 0.01))
    with torch.no_grad():
        for ni in range(ns, ne):
            layer.mlp.c_fc.weight[:OD, ni] = key * scale
            layer.mlp.c_fc.bias[ni] = -threshold * scale
            layer.mlp.c_proj.weight[ni, :OD] = val
    return True

# ════════════════════════════════════════
def main():
    kb = {
        "entities": {
            "cat": "mammal", "dog": "mammal", "wolf": "mammal", "lion": "mammal",
            "parrot": "bird", "eagle": "bird", "crow": "bird",
            "fish": "cold_blooded", "shark": "cold_blooded", "salmon": "cold_blooded",
        },
        "categories": {
            "mammal": {"has": "fur", "is": "warm"},
            "bird": {"has": "feathers", "can": "fly"},
            "cold_blooded": {"has": "scales", "can": "swim"},
        }
    }
    
    # Concept IDs
    concepts = {}; cid = 0
    for e in sorted(kb["entities"]): concepts[e] = cid; cid += 1
    for c in sorted(kb["categories"]): concepts[c] = cid; cid += 1
    for c, props in kb["categories"].items():
        for v, w in props.items():
            if w not in concepts: concepts[w] = cid; cid += 1
    
    print("=" * 60)
    print("TEACHER-STUDENT: GPT-2 Large (774M)")
    print("=" * 60)
    print(f"  {len(kb['entities'])} entities, {len(kb['categories'])} categories, {cid} concepts")
    
    print("\nLoading student (GPT-2 Large)...")
    model = load_model(); model.eval()
    print("  Loaded\n")
    
    all_entity_prompts = [f"A {e} has" for e in kb["entities"]]
    
    # Phase 1: Bypass facts
    print("── Phase 1: Bypass facts ──\n")
    fi = 0
    for cat, props in kb["categories"].items():
        for verb, word in props.items():
            if verb == "has": prompt = f"{cat.title()}s have"
            elif verb == "can": prompt = f"{cat.title()}s can"
            else: prompt = f"{cat.title()}s are"
            ok = insert_bypass(model, prompt, word, fi)
            print(f"    {'✓' if ok else '✗'} [{fi}] {prompt} → {word}")
            fi += 1
    for entity, cat in kb["entities"].items():
        prompt = f"A {entity} is a type of"
        ok = insert_bypass(model, prompt, cat, fi)
        print(f"    {'✓' if ok else '✗'} [{fi}] {prompt} → {cat}")
        fi += 1
    
    # Phase 2: Entity relay (L25)
    print(f"\n── Phase 2: Entity→Category relay (L{LAYER_HOP1}) ──\n")
    ri = 0
    with torch.no_grad():
        layer = model.transformer.h[LAYER_HOP1]
        for entity, cat in kb["entities"].items():
            cat_id = concepts[cat]
            for verb in ["has", "is", "can"]:
                ep = f"A {entity} {verb}"
                key, threshold, margin = compute_selective_key(model, ep, LAYER_HOP1, all_entity_prompts)
                ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                scale = 4.0 / max(margin, 0.1)
                for ni in range(ns, ne):
                    layer.mlp.c_fc.weight[:OD, ni] = key * scale
                    layer.mlp.c_fc.bias[ni] = -threshold * scale
                for ni in range(ns, ne):
                    for d in range(CONCEPT_DIM):
                        layer.mlp.c_proj.weight[ni, OD + cat_id * CONCEPT_DIM + d] = 15.0 / RELAY_NEURONS
                ri += 1
            print(f"    {entity} → {cat} (m={margin:.2f})")
    
    # Phase 3: Output relay (L31-33)
    print(f"\n── Phase 3: Output relay (L{LAYER_OUT1}-{LAYER_OUT2}) ──\n")
    with torch.no_grad():
        for li in [LAYER_OUT1, LAYER_OUT2]:
            layer = model.transformer.h[li]
            base = OI + 500 + (li - LAYER_OUT1) * 200
            ri = 0
            for cat, props in kb["categories"].items():
                cat_id = concepts[cat]
                for verb, word in props.items():
                    ttid = tok.encode(" " + word, add_special_tokens=False)
                    if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                    ttid = ttid[0]
                    te = model.lm_head.weight[ttid, :OD].clone()
                    td = te / (te.norm() + 1e-8)
                    ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                    for ni in range(ns, ne):
                        for d in range(CONCEPT_DIM):
                            layer.mlp.c_fc.weight[OD + cat_id*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                        layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
                    for ni in range(ns, ne):
                        layer.mlp.c_proj.weight[ni, :OD] += td * TWOHOP_SCALE / RELAY_NEURONS
                    ri += 1
            print(f"    L{li}: {ri} output relays")
    
    # Phase 4: Head shuffling
    print(f"\n── Phase 4: Head shuffling ──")
    with torch.no_grad():
        for li in [LAYER_HOP1+1, LAYER_HOP1+2, LAYER_OUT1-1, LAYER_OUT1]:
            layer = model.transformer.h[li]
            W = layer.attn.c_attn.weight
            for head in range(N_HEADS):
                hs = head * HEAD_DIM
                assigned = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
                for ld, gd in enumerate(assigned):
                    src = OD + gd
                    W[src, hs + ld] += 2.0
                    W[src, ND + hs + ld] += 2.0
                    W[src, 2*ND + hs + ld] += 2.0
            print(f"    L{li}: shuffled")
    
    # ═══ EXAM ═══
    print(f"\n{'='*60}")
    print("EXAM")
    print(f"{'='*60}")
    
    # Direct
    print(f"\n── Direct ──\n")
    n_d = 0; t_d = 0
    for cat, props in kb["categories"].items():
        for verb, word in props.items():
            if verb == "has": prompt = f"{cat.title()}s have"
            elif verb == "can": prompt = f"{cat.title()}s can"
            else: prompt = f"{cat.title()}s are"
            p = get_prob(model, prompt, word)
            preds = get_pred(model, prompt)
            hit = any(word.lower() in x[0].lower().strip() for x in preds[:3])
            t_d += 1; n_d += hit
            print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {word}")
    for entity, cat in kb["entities"].items():
        prompt = f"A {entity} is a type of"
        p = get_prob(model, prompt, cat)
        preds = get_pred(model, prompt)
        hit = any(cat.lower() in x[0].lower().strip() for x in preds[:3])
        t_d += 1; n_d += hit
        print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {cat}")
    
    # Two-hop
    print(f"\n── Two-hop ──\n")
    n_t = 0; t_t = 0
    for entity, cat in kb["entities"].items():
        for verb, word in kb["categories"][cat].items():
            prompt = f"A {entity} {verb}"
            p = get_prob(model, prompt, word)
            preds = get_pred(model, prompt)
            hit = any(word.lower() in x[0].lower().strip() for x in preds[:3])
            t_t += 1; n_t += hit
            print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{entity}→{cat}→{word}] A {entity} {verb}")
    
    # Isolation
    print(f"\n── Isolation ──\n")
    import random
    n_i = 0; t_i = 0
    iso = []
    for entity, my_cat in kb["entities"].items():
        for cat, props in kb["categories"].items():
            if cat == my_cat: continue
            for verb, word in props.items():
                iso.append((f"A {entity} {verb}", word, f"{entity} ≠ {word}"))
    random.shuffle(iso); iso = iso[:20]
    for prompt, bad, desc in iso:
        p = get_prob(model, prompt, bad)
        ok = p < 0.05; t_i += 1; n_i += ok
        print(f"    {'✓' if ok else '✗'} P({bad})={p:.1%} [{desc}]")
    
    # Summary
    passed = (n_d/t_d > 0.8 and n_t/t_t > 0.5 and n_i/t_i > 0.8)
    print(f"\n  ╔══════════════════════════════════════╗")
    print(f"  ║  GPT-2 LARGE EXAM                    ║")
    print(f"  ║  Direct:    {n_d:>3}/{t_d:<3} ({100*n_d/t_d:>5.1f}%)       ║")
    print(f"  ║  Two-hop:   {n_t:>3}/{t_t:<3} ({100*n_t/t_t:>5.1f}%)       ║")
    print(f"  ║  Isolation: {n_i:>3}/{t_i:<3} ({100*n_i/t_i:>5.1f}%)       ║")
    print(f"  ║  {'★ PASSED ★' if passed else '✗ FAILED':^38}║")
    print(f"  ╚══════════════════════════════════════╝")
    
    cache = os.path.join(os.path.dirname(__file__), "large_student.pt")
    torch.save(model.state_dict(), cache)
    print(f"\nSaved: {os.path.getsize(cache)/1e9:.2f}GB")

if __name__ == "__main__":
    main()
