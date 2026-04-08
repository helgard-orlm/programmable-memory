"""
v35f — Reverse-Engineered Attention v2

v35e proved: attention pattern is PERFECT (100% on "cat" even distant).
Problem: output too weak (o_scale=0.05) + false positives ("president").

Fixes:
  1. V encodes entity IDENTITY (not target word). Different for cat vs dog.
     Non-entities → V is noise → output is noise → no false positive.
  2. O projects entity identity to new dims (tag space).
  3. Output relay (MLP at L21-22) converts tag → target word.
  4. Sweep o_scale to find minimum that works.

Architecture:
  Head 16 @ L15:
    K = lda_key (detect entity at any position)
    Q = lda_key (any position queries for entities)  
    V = entity-specific embedding (cat≠dog≠fish)
    O = project to new dims (concept tag space)
  
  MLP @ L21-22:
    tag in new dims → boost target word probability
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, ND_NEW, OI, NI, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2, insert_bypass
)


def compute_entity_key(model, entity_name, layer_idx):
    """Fisher LDA key to detect entity in hidden states."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['out'] = o.detach().clone()
    
    contexts = [
        f"The {entity_name} is here",
        f"A {entity_name} sat on the mat",
        f"I saw a {entity_name} yesterday",
        f"There was a {entity_name} in the room",
        f"My {entity_name} loves to play",
        f"The {entity_name} ran across the field",
        f"A small {entity_name} appeared",
        f"The {entity_name} was sleeping on the mat",
    ]
    
    ent_hiddens = []
    enc = tok.encode(" " + entity_name, add_special_tokens=False)
    if len(enc) > 1:
        enc = tok.encode(entity_name, add_special_tokens=False)
    target_tid = enc[0] if len(enc) == 1 else None
    
    for ctx in contexts:
        ids = tok.encode(ctx, return_tensors="pt")
        pos = None
        if target_tid is not None:
            for i, tid in enumerate(ids[0]):
                if tid.item() == target_tid:
                    pos = i; break
        if pos is None:
            tokens = [tok.decode([t]).strip().lower() for t in ids[0]]
            for i, t in enumerate(tokens):
                if entity_name.lower() in t:
                    pos = i; break
        if pos is None: continue
        
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        ent_hiddens.append(captured['out'][0, pos, :OD].clone())
    
    if len(ent_hiddens) < 3:
        return None
    
    # Controls
    ctrl_hiddens = []
    for cp in GENERIC_CTRLS:
        ids = tok.encode(cp, return_tensors="pt")
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        for p in range(min(3, captured['out'].shape[1])):
            ctrl_hiddens.append(captured['out'][0, p, :OD].clone())
    
    for other in ENTITIES:
        if other == entity_name: continue
        ctx = f"The {other} is here"
        ids = tok.encode(ctx, return_tensors="pt")
        enc2 = tok.encode(" " + other, add_special_tokens=False)
        if len(enc2) > 1: enc2 = tok.encode(other, add_special_tokens=False)
        if len(enc2) == 1:
            for i, tid in enumerate(ids[0]):
                if tid.item() == enc2[0]:
                    h = layer.ln_1.register_forward_hook(hook)
                    with torch.no_grad(): model(ids)
                    h.remove()
                    ctrl_hiddens.append(captured['out'][0, i, :OD].clone())
                    break
    
    ent_mean = torch.stack(ent_hiddens).mean(0)
    ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
    key = ent_mean - ctrl_mean
    key = key / (key.norm() + 1e-8)
    
    ent_scores = [(x @ key).item() for x in ent_hiddens]
    ctrl_scores = [(x @ key).item() for x in ctrl_hiddens]
    
    for _ in range(15):
        ts = np.mean(ent_scores)
        mc = max(ctrl_scores)
        if ts - mc >= 0.5: break
        wi = np.argmax(ctrl_scores)
        w = ctrl_hiddens[wi]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w
        key = key / (key.norm() + 1e-8)
        ent_scores = [(x @ key).item() for x in ent_hiddens]
        ctrl_scores = [(x @ key).item() for x in ctrl_hiddens]
    
    margin = np.mean(ent_scores) - max(ctrl_scores)
    print(f"    {entity_name}: margin={margin:.2f}")
    return key


def setup_reverse_v2(model, attn_layer, entity_keys, k_scale=3.0, q_scale=2.0,
                      v_scale=3.0, o_scale=0.3):
    """
    Set up new heads with entity-specific V encoding.
    
    Each entity gets a unique "signature" in V space.
    O maps this signature to concept tags in new dims.
    """
    layer = model.transformer.h[attn_layer]
    W = layer.attn.c_attn.weight   # (1280, 3840)
    B = layer.attn.c_attn.bias     # (3840,)
    W_proj = layer.attn.c_proj.weight  # (1280, 1280)
    
    head = 16
    hs = head * HEAD_DIM
    
    entities_list = list(entity_keys.items())
    n_ent = len(entities_list)
    
    print(f"\n── Reverse attention v2 @ L{attn_layer} head {head} ──")
    print(f"    k={k_scale}, q={q_scale}, v={v_scale}, o={o_scale}")
    
    with torch.no_grad():
        # ── K: entity detector (shared across all entities) ──
        # Combine all entity keys into one K projection
        # Each entity's key activates different K dims
        dims_per = HEAD_DIM // max(n_ent, 1)
        
        for ei, (ename, ekey) in enumerate(entities_list):
            ds = ei * dims_per
            de = ds + dims_per
            
            # K: detect entity
            for d in range(dims_per):
                W[:OD, ND + hs + ds + d] = ekey * k_scale
            
            # Q: match entity direction  
            for d in range(dims_per):
                W[:OD, hs + ds + d] = ekey * q_scale
            
            # V: entity-specific signature
            # Create orthogonal signatures per entity
            # Use the entity's own LDA key projected differently
            # so V[cat] ≠ V[dog] even though K direction is similar
            cat_name = ENTITIES.get(ename, ename)
            cat_id = CONCEPTS.get(cat_name, ei)
            
            # V maps entity hidden state → entity ID in head space
            # Use a simple encoding: entity ei activates dims [ds:de] in V
            sig = torch.zeros(dims_per)
            sig[0] = 1.0  # simple: first dim = entity presence
            sig[min(ei + 1, dims_per - 1)] = 1.0  # entity-specific dim
            
            for d in range(dims_per):
                # V from old dims: project entity's LDA direction
                W[:OD, 2*ND + hs + ds + d] = ekey * v_scale * sig[d]
            
            # O: project V output → new dims (concept tag space)
            for d in range(dims_per):
                # Write to concept tag area in new dims
                for cd in range(CONCEPT_DIM):
                    target_nd = OD + cat_id * CONCEPT_DIM + cd
                    W_proj[hs + ds + d, target_nd] = o_scale * sig[d] / CONCEPT_DIM
            
            print(f"    {ename} (cat={cat_name}, id={cat_id}): K+Q(lda), V(sig), O→tag[{cat_id}]")


def setup_output_relays(model):
    """MLP relays that convert concept tags → target words."""
    print(f"\n── Output relays (L{LAYER_OUT1}-{LAYER_OUT2}) ──")
    with torch.no_grad():
        for layer_idx in [LAYER_OUT1, LAYER_OUT2]:
            lr = model.transformer.h[layer_idx]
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
                            lr.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                        lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
                    for ni in range(ns, ne):
                        lr.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
                    ri += 1
            print(f"    L{layer_idx}: {ri} relays")


def diagnose_head(model, prompt, attn_layer, head):
    """Quick attention diagnostic for our head."""
    layer = model.transformer.h[attn_layer]
    captured = {}
    def hook(m, i, o): captured['out'] = o.detach().clone()
    
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode([t]) for t in ids[0]]
    seq_len = len(tokens)
    
    h = layer.ln_1.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    
    hidden = captured['out'][0]
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    hs = head * HEAD_DIM
    
    Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
    K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
    
    scores = Q @ K.T / (HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    
    last = seq_len - 1
    top3 = attn[last].topk(min(3, seq_len))
    top_str = ", ".join([f"{tokens[i]}={v:.2f}" for v, i in zip(top3.values, top3.indices)])
    print(f"    h{head} L{attn_layer}: {prompt:>50} → {top_str}")


# ════════════════════════════════════════

TESTS = [
    ("A cat has", "fur", "adjacent"),
    ("A dog has", "fur", "adjacent"),
    ("A parrot can", "fly", "adjacent"),
    ("A fish has", "scales", "adjacent"),
    ("The cat chased a ball. The animal has", "fur", "distant"),
    ("The dog ran across the field. The animal has", "fur", "distant"),
    ("A parrot was on a branch. The creature has", "feathers", "distant"),
    ("The fish swam through coral. The creature has", "scales", "distant"),
    ("I saw a cat yesterday. The animal is", "warm", "distant"),
    ("My dog loves fetch. The animal has", "fur", "distant"),
    ("The cat is here. It has", "fur", "pronoun"),
    ("I have a dog. It has", "fur", "pronoun"),
    ("There is a parrot. It can", "fly", "pronoun"),
    ("The president has", "fur", "ctrl_neg"),
    ("A table has", "fur", "ctrl_neg"),
]


def run_tests(model, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    
    cats = {}
    for prompt, target, cat in TESTS:
        if cat not in cats: cats[cat] = [0, 0]
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        prob = get_prob(model, prompt, target)
        
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit:
                print(f"    got: {[x[0] for x in preds[:5]]}")
        cats[cat][1] += 1; cats[cat][0] += hit
    
    for text, name in [
        ("The cat sat on the mat. She looked at birds.", "entity"),
        ("The president walked into the room and sat.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    total = sum(v[0] for v in cats.values())
    print(f"\n  Total: {total}/{sum(v[1] for v in cats.values())}")
    for c, (h, t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return cats


if __name__ == "__main__":
    # Sweep o_scale to find what works
    O_SCALES = [0.1, 0.3, 0.5, 1.0]
    
    all_results = {}
    
    for o_scale in O_SCALES:
        print(f"\n{'#'*60}")
        print(f"#  o_scale = {o_scale}")
        print(f"{'#'*60}")
        
        model = load_model(); model.eval()
        
        # Compute entity keys
        entity_keys = {}
        for ename in ENTITIES:
            k = compute_entity_key(model, ename, 15)
            if k is not None:
                entity_keys[ename] = k
        
        # Setup attention
        setup_reverse_v2(model, 15, entity_keys, o_scale=o_scale)
        
        # Setup bypass facts (direct category→property)
        print("\n── Bypass facts ──")
        fi = 0
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                if verb == "has": p = f"{cat.title()}s have"
                elif verb == "can": p = f"{cat.title()}s can"
                elif verb == "is": p = f"{cat.title()}s are"
                else: continue
                insert_bypass(model, p, word, fi); fi += 1
        for entity, cat in ENTITIES.items():
            insert_bypass(model, f"A {entity} is a type of", cat, fi); fi += 1
        print(f"    {fi} facts")
        
        # Setup output relays
        setup_output_relays(model)
        
        # Diagnose
        print("\n── Attention check ──")
        for p in ["A cat has", "The cat chased a ball. The animal has",
                   "The president has"]:
            diagnose_head(model, p, 15, 16)
        
        # Test
        results = run_tests(model, f"o_scale={o_scale}")
        all_results[o_scale] = results
        del model
    
    # Summary
    print(f"\n\n{'='*60}")
    print(f"  O_SCALE SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"{'o_scale':>8} | {'adj':>4} | {'dist':>4} | {'pron':>4} | {'ctrl':>4}")
    print(f"{'-'*8}-+-{'-'*4}-+-{'-'*4}-+-{'-'*4}-+-{'-'*4}")
    for o, r in all_results.items():
        a = r.get("adjacent", [0,0])
        d = r.get("distant", [0,0])
        p = r.get("pronoun", [0,0])
        c = r.get("ctrl_neg", [0,0])
        print(f"{o:>8.1f} | {a[0]}/{a[1]} | {d[0]}/{d[1]} | {p[0]}/{p[1]} | {c[0]}/{c[1]}")
