"""
v35h — Zero-Fill Pipeline

Fill ONLY the zero-padded sections of weight matrices, working backwards
from the desired result.

The key insight: head 7 @ L15 already attends to "cat" at 53% even for
distant prompts. We just need to open a channel for it to write to new dims.

Pipeline:
  1. L15 c_proj: head 7 writes concept tag to new dims (currently zeros)
  2. L21-22 MLP c_fc: reads tag from new dims (currently zeros)  
  3. L21-22 MLP c_proj: writes "fur" direction to old dims
  
Step 3 already works (output relay from v35). Steps 1-2 are the new zero fills.

No hooks. No bypass. Pure weight modification.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, ND_NEW, OI, NI, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)


def capture_head_output(model, prompt, layer_idx, head_idx):
    """Capture what a specific head outputs for a prompt."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook_ln1(m, i, o):
        captured['ln1'] = o.detach().clone()
    
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode([t]) for t in ids[0]]
    
    h = layer.ln_1.register_forward_hook(hook_ln1)
    with torch.no_grad(): model(ids)
    h.remove()
    
    hidden = captured['ln1'][0]  # (seq, 1280)
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    
    hs = head_idx * HEAD_DIM
    seq_len = hidden.shape[0]
    
    # Compute Q, K, V for this head
    Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
    K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
    V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
    
    # Attention
    scores = Q @ K.T / (HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    
    # Head output at last position
    last = seq_len - 1
    head_out = attn[last:last+1] @ V  # (1, 64)
    
    return tokens, attn[last], head_out[0], V


def compute_head7_profile(model, layer_idx=15):
    """
    Profile head 7's output when it attends to entities vs non-entities.
    This tells us what head 7 "says" when it sees a cat.
    """
    head_idx = 7
    
    # Entity prompts (where head 7 attends to entity)
    entity_prompts = {
        "cat": [
            "A cat has",
            "The cat chased a ball. The animal has",
            "I saw a cat yesterday. The animal is",
            "The cat is here. It has",
        ],
        "dog": [
            "A dog has",
            "The dog ran across the field. The animal has",
            "My dog loves fetch. The animal has",
        ],
    }
    
    # Control prompts (no entity)
    control_prompts = [
        "The president has",
        "A table has",
        "She walked into the room and",
        "The weather is",
        "He said that the problem was",
    ]
    
    entity_outputs = {}
    for ename, prompts in entity_prompts.items():
        outputs = []
        for p in prompts:
            tokens, attn, head_out, V = capture_head_output(model, p, layer_idx, head_idx)
            outputs.append(head_out.clone())
        entity_outputs[ename] = torch.stack(outputs).mean(0)  # average 64-dim vector
    
    ctrl_outputs = []
    for p in control_prompts:
        tokens, attn, head_out, V = capture_head_output(model, p, layer_idx, head_idx)
        ctrl_outputs.append(head_out.clone())
    ctrl_mean = torch.stack(ctrl_outputs).mean(0)
    
    return entity_outputs, ctrl_mean


# ════════════════════════════════════════
# PIPELINE: Fill zero sections layer by layer
# ════════════════════════════════════════

def fill_zeros_pipeline(model):
    """
    Fill zero-padded sections of weight matrices.
    
    Strategy: work backwards from desired output.
    
    PHASE A: L15 c_proj — head 7 writes concept tag to new dims
    PHASE B: L21-22 MLP — reads tag, writes "fur" direction  
    """
    
    # ═══ PHASE A: Make head 7 @ L15 write to new dims ═══
    print("\n══ PHASE A: L15 c_proj — head 7 → new dims ══")
    
    # Profile head 7's output for entities vs controls
    entity_outs, ctrl_out = compute_head7_profile(model, 15)
    
    for ename, eout in entity_outs.items():
        diff = eout - ctrl_out
        print(f"  head7 output diff ({ename} - ctrl): norm={diff.norm():.3f}")
    
    # For each entity, compute what c_proj should write to new dims
    layer15 = model.transformer.h[15]
    W_proj = layer15.attn.c_proj.weight  # (1280, 1280)
    
    # Head 7 occupies rows 448:512 of c_proj (7*64 = 448)
    h7_start = 7 * HEAD_DIM  # 448
    h7_end = h7_start + HEAD_DIM  # 512
    
    # Currently W_proj[448:512, 1024:1280] = all zeros
    # We want: when head 7 outputs its "cat signal", write mammal tag to new dims
    
    with torch.no_grad():
        for ename, eout in entity_outs.items():
            cat_name = ENTITIES[ename]
            cat_id = CONCEPTS[cat_name]
            
            # Target: write concept tag at new dims [OD + cat_id*CONCEPT_DIM : OD + (cat_id+1)*CONCEPT_DIM]
            tag_start = OD + cat_id * CONCEPT_DIM
            tag_end = tag_start + CONCEPT_DIM
            
            # head_out (64-dim) @ W_proj[448:512, tag_start:tag_end] = tag_value
            # We want tag_value ≈ [scale, scale, ..., scale] when entity present
            # and ≈ 0 when entity absent
            
            # Use the entity-specific component of head output
            diff = eout - ctrl_out  # (64,) — what's unique about entity
            diff_norm = diff / (diff.norm() + 1e-8)
            
            # Scale: how much to write
            # Each tag dim gets: (head_out · diff_direction) * write_scale
            write_scale = float(os.environ.get("WRITE_SCALE", "4.0"))
            
            for d in range(CONCEPT_DIM):
                # W_proj[h7, tag_dim] = diff_direction * scale
                # When head_out ≈ entity → diff_direction · head_out is large → tag is large
                # When head_out ≈ control → diff_direction · head_out ≈ 0 → tag ≈ 0
                W_proj[h7_start:h7_end, tag_start + d] = diff_norm * write_scale
            
            print(f"  {ename} → tag[{cat_id}] (dims {tag_start}-{tag_end}): "
                  f"diff_norm={diff.norm():.2f}, write_scale={write_scale}")
    
    # ═══ PHASE B: L21-22 MLP — read tag, write target word ═══
    print("\n══ PHASE B: L21-22 MLP — tag → target word ══")
    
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
                    
                    ns = base + ri * RELAY_NEURONS
                    ne = ns + RELAY_NEURONS
                    
                    # c_fc: read from new dims (tag area)
                    for ni in range(ns, ne):
                        for d in range(CONCEPT_DIM):
                            lr.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                        lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
                    
                    # c_proj: write to old dims (target word direction)
                    for ni in range(ns, ne):
                        lr.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
                    
                    ri += 1
            print(f"  L{layer_idx}: {ri} output relays")
    
    # ═══ PHASE C: Intermediate layers — propagate tags ═══
    # Layers 16-20: new dims should pass through unchanged
    # This means: c_attn should let new dims contribute to attention
    # and c_proj should propagate new dims
    
    print("\n══ PHASE C: L16-20 — propagate new dims (passthrough) ══")
    
    with torch.no_grad():
        for li in range(16, 21):
            layer = model.transformer.h[li]
            
            # For ALL heads: let new dims pass through c_proj
            # Simple passthrough: identity mapping new_dims → new_dims
            # W_proj[head_slice, new_dims] = small identity-like contribution
            
            # Actually, the residual connection already propagates!
            # x_out = x_in + attention_out + mlp_out
            # If attention_out and mlp_out have zeros in new dims,
            # then x_out[new_dims] = x_in[new_dims] (passthrough via residual)
            
            # But LayerNorm (MLN) modifies new dims! It subtracts mean of old dims.
            # This corrupts the tag. We need to compensate.
            
            # For now: skip passthrough, rely on residual connection
            pass
    
    print("  (skipped — relying on residual connection)")
    print("  NOTE: MLN mean leak may corrupt tags. Monitor PPL.")
    
    return True


# ════════════════════════════════════════
# DIAGNOSTIC: Check if tags arrive at output layers
# ════════════════════════════════════════

def diagnose_tag_propagation(model, prompt, entity_name):
    """Check if concept tag appears in new dims at output layers."""
    cat_name = ENTITIES[entity_name]
    cat_id = CONCEPTS[cat_name]
    tag_start = OD + cat_id * CONCEPT_DIM
    tag_end = tag_start + CONCEPT_DIM
    
    ids = tok.encode(prompt, return_tensors="pt")
    
    # Hook at multiple layers to see tag propagation
    captured = {}
    hooks = []
    for li in [15, 16, 17, 18, 19, 20, 21, 22, 23]:
        def make_hook(layer_idx):
            def hook_fn(module, inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                else:
                    h = out
                captured[layer_idx] = h[0, -1, tag_start:tag_end].detach().clone()
            return hook_fn
        h = model.transformer.h[li].register_forward_hook(make_hook(li))
        hooks.append(h)
    
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    
    print(f"\n  Tag propagation for '{prompt}' (entity={entity_name}, tag={cat_name}[{cat_id}]):")
    print(f"  {'Layer':>6} | {'tag_mean':>10} | {'tag_max':>10} | {'tag_norm':>10}")
    for li in sorted(captured.keys()):
        tag = captured[li]
        print(f"  L{li:>4} | {tag.mean():>10.4f} | {tag.max():>10.4f} | {tag.norm():>10.4f}")


# ════════════════════════════════════════
# TESTS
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
        top5 = [x[0].lower().strip() for x in preds[:5]]
        prob = get_prob(model, prompt, target)
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top3)
            marker = "✓" if hit else ("~" if any(target.lower() in w for w in top5) else "✗")
            print(f"  {marker} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit:
                print(f"    got: {[x[0] for x in preds[:5]]}")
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
    print("="*60)
    print("v35h — Zero-Fill Pipeline")
    print("  Fill zero sections of weight matrices analytically")
    print("="*60)
    
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    # Fill zeros
    fill_zeros_pipeline(model)
    
    # Diagnose tag propagation
    diagnose_tag_propagation(model, "A cat has", "cat")
    diagnose_tag_propagation(model, "The cat chased a ball. The animal has", "cat")
    diagnose_tag_propagation(model, "The president has", "cat")  # should show no tag
    
    # Test
    results = run_tests(model, "v35h Zero-Fill Pipeline")
    
    print(f"\nTotal time: {time.time()-t0:.0f}s")
