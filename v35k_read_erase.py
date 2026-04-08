"""
v35k — Read and Erase

Fix PPL by erasing concept tags after they're read by output relay.

The tag sits in new dims from L15 to L23, affecting ALL predictions
after the entity. Fix: at L21, MLP reads the tag AND erases it.

L21 c_proj gets NEGATIVE values in new dim columns → cancels the tag.
L22+ sees clean residual → no PPL damage.
"""
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, OI, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)


def capture_head_outputs_multi(model, prompts, layer_idx, head_idx):
    """Capture head output for multiple prompts, return mean."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['ln1'] = o.detach().clone()
    
    outputs = []
    for prompt in prompts:
        ids = tok.encode(prompt, return_tensors="pt")
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        
        if 'ln1' not in captured:
            continue
        
        hidden = captured['ln1'][0]
        W = layer.attn.c_attn.weight
        B = layer.attn.c_attn.bias
        hs = head_idx * HEAD_DIM
        seq = hidden.shape[0]
        
        Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
        K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
        V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
        
        scores = Q @ K.T / (HEAD_DIM ** 0.5)
        mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
        scores[mask] = float('-inf')
        attn = torch.softmax(scores, dim=-1)
        
        outputs.append((attn[seq-1:seq] @ V)[0].clone())
    
    return outputs


def fill_pipeline_with_erase(model, write_scale=4.0):
    """Fill zeros: L15 c_proj (write tag) + L21 MLP (read + erase)."""
    
    # ═══ PHASE A: L15 c_proj — head 7 writes tag ═══
    print("\n══ PHASE A: L15 c_proj — head 7 → new dims ══")
    
    entity_prompts = {
        "cat": ["A cat has", "The cat chased a ball. The animal has",
                "I saw a cat yesterday. The animal is", "The cat is here. It has"],
        "dog": ["A dog has", "The dog ran across the field. The animal has",
                "My dog loves fetch. The animal has", "I have a dog. It has"],
        "fish": ["A fish has", "The fish swam through coral. The creature has",
                 "I caught a fish. The animal has", "The fish is in the tank. It has"],
        # parrot = 2 tokens ["par","rot"], use first token position
        "parrot": ["A parrot can", "The parrot flew away. The bird can",
                   "I saw a parrot. The bird has", "A parrot was singing. It can"],
    }
    ctrl_prompts = ["The president has", "A table has", "She walked into the room and",
                    "The weather is", "He said the problem was"]
    
    ent_outs = {}
    for ename, prompts in entity_prompts.items():
        outs = capture_head_outputs_multi(model, prompts, 15, 7)
        if len(outs) > 0:
            ent_outs[ename] = outs
        else:
            print(f"  WARNING: {ename} — no outputs captured, skipping")
    ctrl_outs = capture_head_outputs_multi(model, ctrl_prompts, 15, 7)
    
    ctrl_mean = torch.stack(ctrl_outs).mean(0)
    
    layer15 = model.transformer.h[15]
    W_proj = layer15.attn.c_proj.weight
    h7s, h7e = 7 * HEAD_DIM, 8 * HEAD_DIM
    
    with torch.no_grad():
        for ename, outs in ent_outs.items():
            ent_mean = torch.stack(outs).mean(0)
            diff = ent_mean - ctrl_mean
            diff_dir = diff / (diff.norm() + 1e-8)
            
            cat_name = ENTITIES[ename]
            cat_id = CONCEPTS[cat_name]
            tag_start = OD + cat_id * CONCEPT_DIM
            
            for d in range(CONCEPT_DIM):
                W_proj[h7s:h7e, tag_start + d] = diff_dir * write_scale
            
            print(f"  {ename} → {cat_name}[{cat_id}] write_scale={write_scale}")
    
    # ═══ PHASE B: L21 MLP — read tag + write output + ERASE tag ═══
    print(f"\n══ PHASE B: L21 MLP — read + output + ERASE ══")
    
    with torch.no_grad():
        # Only L21 (not L22) — L21 reads AND erases
        lr = model.transformer.h[LAYER_OUT1]
        base = OI + 500
        ri = 0
        
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                cid = CONCEPTS[cat]
                ttid = tok.encode(" " + word, add_special_tokens=False)
                if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                ttid = ttid[0]
                te = model.lm_head.weight[ttid, :OD].clone()
                td = te / (te.norm() + 1e-8)
                
                ns = base + ri * RELAY_NEURONS
                ne = ns + RELAY_NEURONS
                
                # c_fc: READ from new dims
                for ni in range(ns, ne):
                    for d in range(CONCEPT_DIM):
                        lr.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                    lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
                
                # c_proj: WRITE to old dims (output) 
                for ni in range(ns, ne):
                    lr.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
                
                # c_proj: ERASE from new dims (write negative value)
                # When neuron fires (tag present), write -tag to cancel
                # The neuron activation a ≈ GELU(tag * 8/CD - 3.2)
                # We want: a * erase_weight ≈ -tag_value
                # tag_value ≈ write_scale * CONCEPT_DIM (total energy in tag dims)
                # a ≈ GELU(write_scale * 8.0 - 3.2) for strong tags
                # erase_weight = -write_scale / (a * RELAY_NEURONS) approximately
                
                erase_scale = -0.5  # tunable: how aggressively to erase
                for ni in range(ns, ne):
                    for d in range(CONCEPT_DIM):
                        lr.mlp.c_proj.weight[ni, OD + cid*CONCEPT_DIM + d] += erase_scale / RELAY_NEURONS
                
                ri += 1
        
        print(f"  L{LAYER_OUT1}: {ri} relays (read + output + erase)")
    
    # Also add L22 as backup output (but NO erase — tag already erased by L21)
    print(f"\n══ PHASE B2: L22 MLP — backup output (no erase) ══")
    with torch.no_grad():
        lr2 = model.transformer.h[LAYER_OUT2]
        base2 = OI + 700
        ri2 = 0
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                cid = CONCEPTS[cat]
                ttid = tok.encode(" " + word, add_special_tokens=False)
                if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                ttid = ttid[0]
                te = model.lm_head.weight[ttid, :OD].clone()
                td = te / (te.norm() + 1e-8)
                ns = base2 + ri2 * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                for ni in range(ns, ne):
                    for d in range(CONCEPT_DIM):
                        lr2.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                    lr2.mlp.c_fc.bias[ni] = -8.0 * 0.4
                for ni in range(ns, ne):
                    lr2.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
                ri2 += 1
        print(f"  L{LAYER_OUT2}: {ri2} relays (output only)")


# ═══ TESTS ═══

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
    ("She walked into the room and", "fur", "ctrl_neg"),
]


def run_tests(model, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    cats = {}
    for prompt, target, cat in TESTS:
        if cat not in cats: cats[cat] = [0,0]
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        prob = get_prob(model, prompt, target)
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit: print(f"    got: {[x[0] for x in preds[:5]]}")
        cats[cat][1] += 1; cats[cat][0] += hit
    
    for text, name in [
        ("The cat sat on the mat. She looked at birds flying by.", "entity"),
        ("The president walked into the room and sat down quietly.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    total = sum(v[0] for v in cats.values())
    print(f"\n  Total: {total}/{sum(v[1] for v in cats.values())}")
    for c,(h,t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return cats


if __name__ == "__main__":
    print("v35k — Read and Erase")
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)")
    
    fill_pipeline_with_erase(model, write_scale=4.0)
    
    # Diagnose: check tag at L22 (should be erased)
    print("\n── Tag after erase check ──")
    captured = {}
    hooks = []
    for li in [15, 20, 21, 22, 23]:
        def make_hook(l):
            def fn(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                cat_id = CONCEPTS["mammal"]
                ts = OD + cat_id * CONCEPT_DIM
                captured[l] = h[0, -1, ts:ts+CONCEPT_DIM].detach().clone()
            return fn
        hooks.append(model.transformer.h[li].register_forward_hook(make_hook(li)))
    
    ids = tok.encode("The cat chased a ball. The animal has", return_tensors="pt")
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    
    for li in sorted(captured.keys()):
        print(f"  L{li}: tag_mean={captured[li].mean():.3f}")
    
    results = run_tests(model, "v35k Read+Erase")
    print(f"\nTime: {time.time()-t0:.0f}s")
