"""
v35b — Multi-Position Relay (inspired by DeepSeek Engram)

Instead of detecting entity only at the LAST position,
detect at EVERY position and write tags wherever entity is found.

Key change: hook runs on ALL positions, not just [-1].
Cross-dim attention then propagates tags from entity position to
prediction position.

Engram parallel:
  Engram: hash(bigram) → lookup embedding → gate → inject at layer 2
  Us:     LDA(hidden)  → write tag to new dims → cross-dim attn → output relay
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, setup_crossdim_attention, setup_head_shuffle,
    get_pred, get_prob, tok, MLN,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, ND_NEW, OI, NI, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    NEURONS_PER_FACT, RELAY_NEURONS,
    LAYER_HOP1, LAYER_OUT1, LAYER_OUT2, LAYER_BYPASS
)

# ════════════════════════════════════════
# MULTI-POSITION ENTITY DETECTOR
# ════════════════════════════════════════

def compute_entity_keys(model, layer_idx):
    """
    For each entity, compute a Fisher LDA key that detects it at ANY position.
    
    Strategy: collect hidden states at the entity token position across
    multiple contexts, contrast against non-entity positions.
    """
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook_all_pos(module, inp, out):
        captured['out'] = out.detach().clone()  # (1, seq_len, ND)
    
    entity_keys = {}
    
    for entity_name in ENTITIES:
        # Contexts where entity appears
        entity_contexts = [
            f"The {entity_name} is here",
            f"A {entity_name} sat on the mat",
            f"I saw a {entity_name} yesterday",
            f"There was a {entity_name} in the room",
            f"My {entity_name} loves to play",
            f"The {entity_name} ran across the field",
            f"A small {entity_name} appeared",
            f"Look at that {entity_name} over there",
        ]
        
        entity_hiddens = []
        for ctx in entity_contexts:
            ids = tok.encode(ctx, return_tensors="pt")
            tokens = [tok.decode([t]) for t in ids[0]]
            
            # Find entity token position
            entity_pos = None
            for i, t in enumerate(tokens):
                if entity_name.lower() in t.lower().strip():
                    entity_pos = i
                    break
            if entity_pos is None:
                continue
            
            hk = layer.ln_2.register_forward_hook(hook_all_pos)
            with torch.no_grad(): model(ids)
            hk.remove()
            
            entity_hiddens.append(captured['out'][0, entity_pos, :OD].clone())
        
        if len(entity_hiddens) < 3:
            print(f"  WARNING: only {len(entity_hiddens)} samples for {entity_name}")
            continue
        
        # Control: non-entity positions from generic text
        ctrl_hiddens = []
        for cp in GENERIC_CTRLS:
            cids = tok.encode(cp, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook_all_pos)
            with torch.no_grad(): model(cids)
            hk.remove()
            # Take multiple positions from each control
            for pos in range(min(3, captured['out'].shape[1])):
                ctrl_hiddens.append(captured['out'][0, pos, :OD].clone())
        
        # Also: other entity positions as negative examples
        for other_ent in ENTITIES:
            if other_ent == entity_name:
                continue
            ctx = f"The {other_ent} is here"
            ids = tok.encode(ctx, return_tensors="pt")
            tokens = [tok.decode([t]) for t in ids[0]]
            other_pos = None
            for i, t in enumerate(tokens):
                if other_ent.lower() in t.lower().strip():
                    other_pos = i
                    break
            if other_pos is None:
                continue
            hk = layer.ln_2.register_forward_hook(hook_all_pos)
            with torch.no_grad(): model(ids)
            hk.remove()
            ctrl_hiddens.append(captured['out'][0, other_pos, :OD].clone())
        
        # Fisher LDA
        ent_mean = torch.stack(entity_hiddens).mean(0)
        ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
        key = ent_mean - ctrl_mean
        key = key / (key.norm() + 1e-8)
        
        # Compute scores and refine
        ent_scores = [h @ key for h in entity_hiddens]
        ctrl_scores = [h @ key for h in ctrl_hiddens]
        
        ts = torch.tensor(ent_scores).mean().item()
        mc = max(c.item() for c in ctrl_scores)
        margin = ts - mc
        
        # Iterative refinement
        for _ in range(10):
            if margin >= 0.5:
                break
            worst_ctrl = ctrl_hiddens[max(range(len(ctrl_scores)), key=lambda i: ctrl_scores[i].item())]
            p = (key @ worst_ctrl) / (worst_ctrl @ worst_ctrl + 1e-8)
            key = key - p * worst_ctrl
            key = key / (key.norm() + 1e-8)
            ent_scores = [h @ key for h in entity_hiddens]
            ctrl_scores = [h @ key for h in ctrl_hiddens]
            ts = torch.tensor(ent_scores).mean().item()
            mc = max(c.item() for c in ctrl_scores)
            margin = ts - mc
        
        threshold = (ts + mc) / 2
        entity_keys[entity_name] = (key, threshold, margin)
        print(f"    {entity_name}: margin={margin:.2f}, threshold={threshold:.2f}")
    
    return entity_keys


# ════════════════════════════════════════
# MULTI-POSITION RELAY via FORWARD HOOK  
# ════════════════════════════════════════

class MultiPosRelayHook:
    """
    Hook that runs AFTER layer's MLP and writes entity tags at every
    position where the entity is detected.
    
    This is the "Engram-style" approach: detect at all positions, not just last.
    """
    def __init__(self, entity_keys, concepts, concept_dim=8, scale=15.0):
        self.entity_keys = entity_keys  # {name: (key, threshold, margin)}
        self.concepts = concepts
        self.concept_dim = concept_dim
        self.scale = scale
        self.active = True
        self.stats = {"fires": 0, "positions": 0, "total_positions": 0}
    
    def __call__(self, module, inp, out):
        """Hook on the full transformer block (not just MLP)."""
        if not self.active:
            return out
        
        # out is a tuple: (hidden_states, ...) or just hidden_states
        if isinstance(out, tuple):
            hidden = out[0]
            rest = out[1:]
        else:
            hidden = out
            rest = None
        
        batch, seq_len, dim = hidden.shape
        self.stats["total_positions"] += seq_len
        
        modified = hidden.clone()
        
        for entity_name, (key, threshold, margin) in self.entity_keys.items():
            cat = ENTITIES[entity_name]
            cat_id = self.concepts[cat]
            
            # Score ALL positions
            scores = hidden[0, :, :OD] @ key  # (seq_len,)
            
            # Fire at positions above threshold
            mask = scores > threshold
            fire_positions = mask.nonzero(as_tuple=True)[0]
            
            if len(fire_positions) > 0:
                self.stats["fires"] += 1
                self.stats["positions"] += len(fire_positions)
                
                # Write concept tag at firing positions
                for pos in fire_positions:
                    for d in range(self.concept_dim):
                        modified[0, pos, OD + cat_id * self.concept_dim + d] += self.scale / self.concept_dim
        
        if rest is not None:
            return (modified,) + rest
        return modified


# ════════════════════════════════════════
# KNOWLEDGE INSERTION (modified for multi-pos)
# ════════════════════════════════════════

def insert_knowledge_multipos(model, entity_keys):
    """
    Insert knowledge with multi-position relay.
    
    Phase 1: Bypass facts (same as v35)
    Phase 2: Multi-position relay hook (replaces old single-position relay)
    Phase 3: Output relays (same as v35)
    """
    from v35_crossdim_attn import insert_bypass
    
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
    
    # Phase 2: Multi-position relay hook on layer LAYER_HOP1
    print(f"\n── Phase 2: Multi-position relay hook (L{LAYER_HOP1}) ──")
    hook = MultiPosRelayHook(entity_keys, CONCEPTS, concept_dim=CONCEPT_DIM)
    layer = model.transformer.h[LAYER_HOP1]
    handle = layer.register_forward_hook(hook)
    print(f"    Hook registered on transformer.h[{LAYER_HOP1}]")
    
    # Phase 3: Output relays (L21-22) — same as v35
    print(f"\n── Phase 3: Output relays (L{LAYER_OUT1}-{LAYER_OUT2}) ──")
    with torch.no_grad():
        for layer_idx in [LAYER_OUT1, LAYER_OUT2]:
            layer_out = model.transformer.h[layer_idx]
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
                            layer_out.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                        layer_out.mlp.c_fc.bias[ni] = -8.0 * 0.4
                    for ni in range(ns, ne):
                        layer_out.mlp.c_proj.weight[ni, :OD] += td * 12.0 / RELAY_NEURONS
                    ri += 1
            print(f"    L{layer_idx}: {ri} output relays")
    
    return hook, handle


# ════════════════════════════════════════
# MULTI-POSITION TEST PROMPTS
# ════════════════════════════════════════

MULTI_POS_TESTS = [
    # (prompt, target, chain, category)
    # Distant entity
    ("The cat chased a ball. The animal has", "fur", "cat→mammal→fur (distant)", "distant"),
    ("The dog ran across the field. The animal has", "fur", "dog→mammal→fur (distant)", "distant"),
    ("A parrot was sitting on a branch. The creature has", "feathers", "parrot→bird→feathers (distant)", "distant"),
    ("The fish swam through the coral. The creature has", "scales", "fish→cold_blooded→scales (distant)", "distant"),
    ("I saw a cat yesterday. It was sleeping. The animal is", "warm", "cat→mammal→warm (very distant)", "distant"),
    ("My dog loves to play fetch. He brings the ball. The animal has", "fur", "dog→mammal→fur (very distant)", "distant"),
    
    # Adjacent (baseline — should always work)
    ("A cat has", "fur", "cat→mammal→fur (adjacent)", "adjacent"),
    ("A dog has", "fur", "dog→mammal→fur (adjacent)", "adjacent"),
    ("A parrot can", "fly", "parrot→bird→fly (adjacent)", "adjacent"),
    ("A fish has", "scales", "fish→cold_blooded→scales (adjacent)", "adjacent"),
    
    # Multi-entity
    ("A cat and a dog both have", "fur", "cat+dog→mammal→fur", "multi"),
    ("A cat and a fish. The cat has", "fur", "cat→fur (fish distractor)", "multi"),
    
    # Pronoun
    ("The cat is here. It has", "fur", "cat→it→fur", "pronoun"),
    ("I have a dog. It has", "fur", "dog→it→fur", "pronoun"),
    ("There is a parrot. It can", "fly", "parrot→it→fly", "pronoun"),
]


def run_all_tests(model, label, hook=None):
    print(f"\n{'='*70}")
    print(f"  TESTS: {label}")
    print(f"{'='*70}")
    
    results = {"distant": [0,0], "adjacent": [0,0], "multi": [0,0], "pronoun": [0,0]}
    
    for prompt, target, chain, cat in MULTI_POS_TESTS:
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        prob = get_prob(model, prompt, target)
        hit = any(target.lower() in w for w in top3)
        
        results[cat][1] += 1
        results[cat][0] += hit
        
        marker = "✓" if hit else "✗"
        print(f"    {marker} P={prob:>5.1%} [{chain:>45}] {prompt}")
        if not hit:
            print(f"      got: {[x[0] for x in preds[:5]]}")
    
    # PPL
    test_ent = "The cat sat on the mat. She looked out the window at the birds."
    ids = tok.encode(test_ent, return_tensors="pt")
    with torch.no_grad(): ppl_ent = torch.exp(model(ids, labels=ids).loss).item()
    
    test_neut = "The president walked into the room and sat down. He started typing."
    ids = tok.encode(test_neut, return_tensors="pt")
    with torch.no_grad(): ppl_neut = torch.exp(model(ids, labels=ids).loss).item()
    
    total_hit = sum(r[0] for r in results.values())
    total_all = sum(r[1] for r in results.values())
    
    print(f"\n  ╔══════════════════════════════════════════╗")
    print(f"  ║  {label:^40} ║")
    print(f"  ║  Total:    {total_hit:>2}/{total_all:<2}                        ║")
    for cat, (h, t) in results.items():
        print(f"  ║  {cat:>10}: {h:>2}/{t:<2}                        ║")
    print(f"  ║  PPL(ent):  {ppl_ent:>8.1f}                     ║")
    print(f"  ║  PPL(neut): {ppl_neut:>8.1f}                     ║")
    print(f"  ╚══════════════════════════════════════════╝")
    
    if hook:
        print(f"  Hook stats: {hook.stats}")
    
    return results, ppl_ent, ppl_neut


# ════════════════════════════════════════
# MAIN
# ════════════════════════════════════════

if __name__ == "__main__":
    attn_layers = [18, 19, 20, 21]
    
    print("="*70)
    print("v35b — Multi-Position Relay + Cross-Dim Attention")
    print("="*70)
    
    # ── Run 1: Old approach (single-position relay, no crossdim) ──
    print("\n\n### MODE 1: BASELINE (old single-position relay, no crossdim)")
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    from v35_crossdim_attn import insert_knowledge
    insert_knowledge(model)
    
    r_baseline, ppl_e1, ppl_n1 = run_all_tests(model, "baseline (old relay)")
    del model
    
    # ── Run 2: Multi-position relay, no crossdim ──
    print("\n\n### MODE 2: MULTI-POS RELAY (no crossdim)")
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    print("\n── Computing entity keys (position-aware) ──")
    entity_keys = compute_entity_keys(model, LAYER_HOP1)
    hook, handle = insert_knowledge_multipos(model, entity_keys)
    
    r_multipos, ppl_e2, ppl_n2 = run_all_tests(model, "multi-pos relay", hook)
    handle.remove()
    del model
    
    # ── Run 3: Multi-position relay + crossdim selective ──
    print("\n\n### MODE 3: MULTI-POS RELAY + CROSSDIM SELECTIVE")
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    print("\n── Computing entity keys (position-aware) ──")
    entity_keys = compute_entity_keys(model, LAYER_HOP1)
    hook, handle = insert_knowledge_multipos(model, entity_keys)
    setup_crossdim_attention(model, attn_layers, alpha=3.0, gamma=1.5, selective=True)
    
    r_combo, ppl_e3, ppl_n3 = run_all_tests(model, "multi-pos + crossdim", hook)
    handle.remove()
    del model
    
    # ════════════════════════════════════════
    # COMPARISON
    # ════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print(f"  FINAL COMPARISON")
    print(f"{'='*70}")
    
    configs = [
        ("baseline", r_baseline, ppl_e1, ppl_n1),
        ("multi-pos", r_multipos, ppl_e2, ppl_n2),
        ("multi+crossdim", r_combo, ppl_e3, ppl_n3),
    ]
    
    print(f"{'Config':>16} | {'distant':>8} | {'adjacent':>8} | {'multi':>6} | {'pronoun':>8} | {'TOTAL':>6} | {'PPL(e)':>8} | {'PPL(n)':>8}")
    print("-" * 90)
    for name, results, pe, pn in configs:
        total = sum(r[0] for r in results.values())
        total_all = sum(r[1] for r in results.values())
        d = results["distant"]
        a = results["adjacent"]
        m = results["multi"]
        p = results["pronoun"]
        print(f"{name:>16} | {d[0]:>2}/{d[1]:<2}    | {a[0]:>2}/{a[1]:<2}    | {m[0]:>1}/{m[1]:<1}   | {p[0]:>2}/{p[1]:<2}    | {total:>2}/{total_all:<2}  | {pe:>8.1f} | {pn:>8.1f}")
