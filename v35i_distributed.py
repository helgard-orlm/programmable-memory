"""
v35i — Distributed Zero-Fill

Instead of 1 head × big scale, distribute across MULTIPLE heads
that naturally attend to entities. Each contributes a small amount.

From diagnostic (L15, "very distant" prompt):
  h7:  52.9%  ← strongest entity tracker
  h0:  18.0%
  h12: 18.6%  
  h14: 15.1%
  h3:  13.1%

5 heads × small_scale ≈ 1 head × big_scale, but less PPL damage.
"""
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, N_HEADS, HEAD_DIM, CONCEPT_DIM, OI,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)


def capture_head_outputs(model, prompt, layer_idx, heads):
    """Capture output of multiple heads."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['ln1'] = o.detach().clone()
    
    ids = tok.encode(prompt, return_tensors="pt")
    h = layer.ln_1.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    
    hidden = captured['ln1'][0]
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    seq_len = hidden.shape[0]
    last = seq_len - 1
    
    results = {}
    for head_idx in heads:
        hs = head_idx * HEAD_DIM
        Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
        K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
        V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
        
        scores = Q @ K.T / (HEAD_DIM ** 0.5)
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        scores[mask] = float('-inf')
        attn = torch.softmax(scores, dim=-1)
        
        head_out = attn[last:last+1] @ V
        results[head_idx] = head_out[0].clone()
    
    return results


def fill_distributed(model, layer_idx, heads, total_scale=4.0):
    """
    Distribute tag writing across multiple heads.
    Each head gets scale proportional to its natural entity attention.
    """
    # Profile each head for entities vs controls
    entity_prompts = {
        "cat": ["A cat has", "The cat chased a ball. The animal has",
                "I saw a cat yesterday. The animal is", "The cat is here. It has"],
        "dog": ["A dog has", "The dog ran across the field. The animal has",
                "My dog loves fetch. The animal has", "I have a dog. It has"],
    }
    control_prompts = ["The president has", "A table has", "She walked into the room and",
                       "The weather is", "He said the problem was"]
    
    # Collect per-head entity and control outputs
    head_entity_outs = {h: [] for h in heads}
    head_ctrl_outs = {h: [] for h in heads}
    
    for ename, prompts in entity_prompts.items():
        for p in prompts:
            outs = capture_head_outputs(model, p, layer_idx, heads)
            for h in heads:
                head_entity_outs[h].append(outs[h])
    
    for p in control_prompts:
        outs = capture_head_outputs(model, p, layer_idx, heads)
        for h in heads:
            head_ctrl_outs[h].append(outs[h])
    
    # Per-head: compute entity direction and discrimination score
    head_diffs = {}
    head_scores = {}
    
    for h in heads:
        ent_mean = torch.stack(head_entity_outs[h]).mean(0)
        ctrl_mean = torch.stack(head_ctrl_outs[h]).mean(0)
        diff = ent_mean - ctrl_mean
        diff_norm = diff / (diff.norm() + 1e-8)
        
        # Discrimination: how well does this head separate entity from control?
        ent_scores = [(x @ diff_norm).item() for x in head_entity_outs[h]]
        ctrl_scores = [(x @ diff_norm).item() for x in head_ctrl_outs[h]]
        margin = np.mean(ent_scores) - max(ctrl_scores)
        
        head_diffs[h] = diff_norm
        head_scores[h] = max(margin, 0.01)  # floor at 0.01
        
        print(f"  h{h:>2}: margin={margin:.2f}, diff_norm={diff.norm():.2f}")
    
    # Distribute scale proportionally to discrimination score
    total_score = sum(head_scores.values())
    head_scales = {h: total_scale * (s / total_score) for h, s in head_scores.items()}
    
    print(f"\n  Scale distribution (total={total_scale}):")
    for h in heads:
        print(f"    h{h:>2}: scale={head_scales[h]:.3f} ({head_scores[h]/total_score*100:.0f}%)")
    
    # Fill c_proj zero sections for each head
    layer = model.transformer.h[layer_idx]
    W_proj = layer.attn.c_proj.weight
    
    with torch.no_grad():
        for ename in ENTITIES:
            cat_name = ENTITIES[ename]
            if cat_name not in CONCEPTS:
                continue
            cat_id = CONCEPTS[cat_name]
            tag_start = OD + cat_id * CONCEPT_DIM
            
            for h in heads:
                hs = h * HEAD_DIM
                scale = head_scales[h]
                diff_dir = head_diffs[h]
                
                for d in range(CONCEPT_DIM):
                    W_proj[hs:hs+HEAD_DIM, tag_start + d] += diff_dir * scale / len(ENTITIES)
    
    print(f"\n  Filled c_proj for {len(heads)} heads × {len(ENTITIES)} entities")


def setup_output_relays(model):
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
        if cat not in cats: cats[cat] = [0, 0]
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        top5 = [x[0].lower().strip() for x in preds[:5]]
        prob = get_prob(model, prompt, target)
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top3)
            m = "✓" if hit else ("~" if any(target.lower() in w for w in top5) else "✗")
            print(f"  {m} P={prob:>5.1%} [{cat:>8}] {prompt}")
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
    for c, (h, t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return cats


if __name__ == "__main__":
    # Entity-tracking heads from diagnostic (L15, high attention to cat)
    ENTITY_HEADS = [0, 3, 7, 12, 14]  # top 5 from diagnostic
    TOTAL_SCALE = float(os.environ.get("TOTAL_SCALE", "4.0"))
    
    print(f"v35i — Distributed across heads {ENTITY_HEADS}, total_scale={TOTAL_SCALE}")
    
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)")
    
    fill_distributed(model, 15, ENTITY_HEADS, TOTAL_SCALE)
    setup_output_relays(model)
    
    results = run_tests(model, f"v35i distributed (scale={TOTAL_SCALE})")
    print(f"\nTime: {time.time()-t0:.0f}s")
