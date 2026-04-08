"""
v35c — Engram-Style Context Scan

Instead of:
  1. Detect entity at entity position → write tag there
  2. Cross-dim attention transfers tag to last position (FAILS)

Do:
  1. At prediction time, scan ALL hidden states across all positions
  2. If any position matches entity → write tag at LAST position
  3. Output relay reads tag at last position → produces answer

This is Engram's approach: don't transfer between positions,
just detect and inject at the point of use.

The hook runs on LAYER_HOP1, scans all positions, writes to last pos.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, insert_bypass, get_pred, get_prob, tok, MLN,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, ND_NEW, OI, NI, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    NEURONS_PER_FACT, RELAY_NEURONS,
    LAYER_HOP1, LAYER_OUT1, LAYER_OUT2, LAYER_BYPASS
)


# ════════════════════════════════════════
# ENTITY KEY COMPUTATION (per-position aware)
# ════════════════════════════════════════

def compute_entity_keys_v2(model, layer_idx):
    """
    Compute entity detection keys from MLP input (ln_2 output).
    
    Difference from v35b: we compute keys from ln_2 output at the
    entity token position, and will also check ln_2 output at all
    positions in the hook. Same signal space = no mismatch.
    """
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    
    entity_keys = {}
    
    for entity_name in ENTITIES:
        # Multiple contexts, find entity token
        entity_contexts = [
            (f"The {entity_name} is here", entity_name),
            (f"A {entity_name} sat on the mat", entity_name),
            (f"I saw a {entity_name} yesterday", entity_name),
            (f"There was a {entity_name} in the room", entity_name),
            (f"My {entity_name} loves to play", entity_name),
            (f"The {entity_name} ran across the field", entity_name),
            (f"A small {entity_name} appeared", entity_name),
            (f"The little {entity_name} was sleeping", entity_name),
        ]
        
        entity_hiddens = []
        for ctx, ename in entity_contexts:
            ids = tok.encode(ctx, return_tensors="pt")
            tokens = [tok.decode([t]).strip().lower() for t in ids[0]]
            
            # Find entity token
            entity_pos = None
            for i, t in enumerate(tokens):
                if ename.lower() in t:
                    entity_pos = i
                    break
            if entity_pos is None:
                # Try partial match (tokenizer might split)
                enc = tok.encode(" " + ename, add_special_tokens=False)
                if len(enc) == 1:
                    for i, tid in enumerate(ids[0]):
                        if tid.item() == enc[0]:
                            entity_pos = i
                            break
            if entity_pos is None:
                continue
            
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(ids)
            hk.remove()
            entity_hiddens.append(captured['out'][0, entity_pos, :OD].clone())
        
        if len(entity_hiddens) < 3:
            print(f"  WARNING: {entity_name} only {len(entity_hiddens)} samples, trying token-id matching")
            # Fallback: encode entity directly and look for its token
            enc = tok.encode(" " + entity_name, add_special_tokens=False)
            if len(enc) > 1:
                enc = tok.encode(entity_name, add_special_tokens=False)
            if len(enc) == 1:
                target_tid = enc[0]
                for ctx, _ in entity_contexts:
                    ids = tok.encode(ctx, return_tensors="pt")
                    for i, tid in enumerate(ids[0]):
                        if tid.item() == target_tid:
                            hk = layer.ln_2.register_forward_hook(hook)
                            with torch.no_grad(): model(ids)
                            hk.remove()
                            entity_hiddens.append(captured['out'][0, i, :OD].clone())
                            break
            if len(entity_hiddens) < 3:
                print(f"  SKIP {entity_name}: not enough samples ({len(entity_hiddens)})")
                continue
        
        # Control: generic non-entity positions
        ctrl_hiddens = []
        for cp in GENERIC_CTRLS:
            cids = tok.encode(cp, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(cids)
            hk.remove()
            # Last position of generic text
            ctrl_hiddens.append(captured['out'][0, -1, :OD].clone())
        
        # Other entities as hard negatives
        for other in ENTITIES:
            if other == entity_name:
                continue
            for ctx_template in [f"The {other} is here", f"A {other} sat on the mat"]:
                ids = tok.encode(ctx_template, return_tensors="pt")
                enc = tok.encode(" " + other, add_special_tokens=False)
                if len(enc) > 1:
                    enc = tok.encode(other, add_special_tokens=False)
                if len(enc) == 1:
                    target_tid = enc[0]
                    for i, tid in enumerate(ids[0]):
                        if tid.item() == target_tid:
                            hk = layer.ln_2.register_forward_hook(hook)
                            with torch.no_grad(): model(ids)
                            hk.remove()
                            ctrl_hiddens.append(captured['out'][0, i, :OD].clone())
                            break
        
        # Fisher LDA key
        ent_mean = torch.stack(entity_hiddens).mean(0)
        ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
        key = ent_mean - ctrl_mean
        key = key / (key.norm() + 1e-8)
        
        # Score and refine
        ent_scores = [(h @ key).item() for h in entity_hiddens]
        ctrl_scores = [(h @ key).item() for h in ctrl_hiddens]
        ts = np.mean(ent_scores)
        mc = max(ctrl_scores)
        margin = ts - mc
        
        for _ in range(15):
            if margin >= 0.5:
                break
            worst_idx = np.argmax(ctrl_scores)
            w = ctrl_hiddens[worst_idx]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w
            key = key / (key.norm() + 1e-8)
            ent_scores = [(h @ key).item() for h in entity_hiddens]
            ctrl_scores = [(h @ key).item() for h in ctrl_hiddens]
            ts = np.mean(ent_scores)
            mc = max(ctrl_scores)
            margin = ts - mc
        
        threshold = (ts + mc) / 2
        
        # Validate: check scores
        min_ent = min(ent_scores)
        max_ctrl = mc
        clean_margin = min_ent - max_ctrl
        
        entity_keys[entity_name] = {
            "key": key,
            "threshold": threshold, 
            "margin": margin,
            "clean_margin": clean_margin,
            "n_samples": len(entity_hiddens)
        }
        print(f"    {entity_name}: margin={margin:.2f}, clean={clean_margin:.2f}, "
              f"threshold={threshold:.2f}, samples={len(entity_hiddens)}")
    
    return entity_keys


# ════════════════════════════════════════
# ENGRAM-STYLE HOOK: scan all pos, write to last
# ════════════════════════════════════════

class EngramStyleHook:
    """
    At each forward pass:
    1. Get ln_2 output at ALL positions
    2. For each entity key, check if ANY position scores above threshold
    3. If yes, write entity's category tag at the LAST position's new dims
    
    This avoids the "transfer between positions" problem entirely.
    """
    def __init__(self, entity_keys, layer, concepts, entities, categories,
                 concept_dim=8, tag_strength=15.0):
        self.entity_keys = entity_keys
        self.layer = layer
        self.concepts = concepts
        self.entities = entities
        self.categories = categories
        self.concept_dim = concept_dim
        self.tag_strength = tag_strength
        self.active = True
        self.stats = {"calls": 0, "detections": {}}
        self.ln2_captured = {}
        
        # Hook on ln_2 to capture its output
        self._ln2_handle = layer.ln_2.register_forward_hook(self._capture_ln2)
    
    def _capture_ln2(self, module, inp, out):
        if self.active:
            self.ln2_captured['out'] = out.detach()  # (batch, seq, ND)
    
    def __call__(self, module, inp, out):
        """Main hook on the full transformer block."""
        if not self.active:
            return out
        
        if 'out' not in self.ln2_captured:
            return out
        
        self.stats["calls"] += 1
        
        if isinstance(out, tuple):
            hidden = out[0]
            rest = out[1:]
        else:
            hidden = out
            rest = None
        
        ln2_out = self.ln2_captured['out']  # (batch, seq, ND)
        seq_len = ln2_out.shape[1]
        last_pos = seq_len - 1
        
        modified = hidden.clone()
        detected_entities = set()
        
        for entity_name, edata in self.entity_keys.items():
            key = edata["key"]
            threshold = edata["threshold"]
            
            # Score ALL positions using ln_2 output (same space as keys)
            scores = ln2_out[0, :, :OD] @ key  # (seq_len,)
            
            # Check if ANY position fires
            max_score = scores.max().item()
            max_pos = scores.argmax().item()
            
            if max_score > threshold:
                cat = self.entities[entity_name]
                cat_id = self.concepts[cat]
                detected_entities.add(entity_name)
                
                # Write category tag at LAST position
                strength = self.tag_strength * min((max_score - threshold) / max(edata["margin"], 0.1), 2.0)
                for d in range(self.concept_dim):
                    modified[0, last_pos, OD + cat_id * self.concept_dim + d] += strength / self.concept_dim
                
                if entity_name not in self.stats["detections"]:
                    self.stats["detections"][entity_name] = 0
                self.stats["detections"][entity_name] += 1
        
        if rest is not None:
            return (modified,) + rest
        return modified
    
    def remove(self):
        self._ln2_handle.remove()


# ════════════════════════════════════════
# KNOWLEDGE INSERTION
# ════════════════════════════════════════

def insert_knowledge_engram(model, entity_keys):
    """Insert bypass facts + engram hook + output relays."""
    
    # Phase 1: Bypass facts (category→property)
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
    
    # Phase 2: Engram-style hook
    print(f"\n── Phase 2: Engram-style context scan (L{LAYER_HOP1}) ──")
    layer = model.transformer.h[LAYER_HOP1]
    hook = EngramStyleHook(entity_keys, layer, CONCEPTS, ENTITIES, CATEGORIES)
    handle = layer.register_forward_hook(hook)
    print(f"    Hook registered: scans all positions, writes to last")
    
    # Phase 3: Output relays
    print(f"\n── Phase 3: Output relays (L{LAYER_OUT1}-{LAYER_OUT2}) ──")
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
            print(f"    L{layer_idx}: {ri} output relays")
    
    return hook, handle


# ════════════════════════════════════════
# TESTS
# ════════════════════════════════════════

TESTS = [
    # Adjacent (baseline)
    ("A cat has", "fur", "cat→mammal→fur (adjacent)", "adjacent"),
    ("A dog has", "fur", "dog→mammal→fur (adjacent)", "adjacent"),
    ("A parrot can", "fly", "parrot→bird→fly (adjacent)", "adjacent"),
    ("A fish has", "scales", "fish→scales (adjacent)", "adjacent"),
    
    # Distant entity
    ("The cat chased a ball. The animal has", "fur", "cat→fur (distant)", "distant"),
    ("The dog ran across the field. The animal has", "fur", "dog→fur (distant)", "distant"),
    ("A parrot was sitting on a branch. The creature has", "feathers", "parrot→feathers (distant)", "distant"),
    ("The fish swam through the coral. The creature has", "scales", "fish→scales (distant)", "distant"),
    ("I saw a cat yesterday. It was sleeping. The animal is", "warm", "cat→warm (very distant)", "distant"),
    ("My dog loves fetch. He brings the ball. The animal has", "fur", "dog→fur (very distant)", "distant"),
    
    # Multi-entity
    ("A cat and a dog both have", "fur", "cat+dog→fur", "multi"),
    ("A cat and a fish. The cat has", "fur", "cat→fur (distractor)", "multi"),
    
    # Pronoun
    ("The cat is here. It has", "fur", "cat→it→fur", "pronoun"),
    ("I have a dog. It has", "fur", "dog→it→fur", "pronoun"),
    ("There is a parrot. It can", "fly", "parrot→it→fly", "pronoun"),
    
    # Category direct (should always work via bypass)
    ("Mammals have", "fur", "direct: mammals→fur", "direct"),
    ("Birds can", "fly", "direct: birds→fly", "direct"),
]


def run_tests(model, label, hook=None):
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    
    cats = {}
    for prompt, target, chain, cat in TESTS:
        if cat not in cats:
            cats[cat] = [0, 0]
        
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        prob = get_prob(model, prompt, target)
        hit = any(target.lower() in w for w in top3)
        
        cats[cat][1] += 1
        cats[cat][0] += hit
        
        marker = "✓" if hit else "✗"
        print(f"  {marker} P={prob:>5.1%} [{chain:>35}] {prompt}")
        if not hit:
            print(f"    got: {[x[0] for x in preds[:3]]}")
    
    # PPL
    for text, name in [
        ("The cat sat on the mat. She looked at the birds.", "entity"),
        ("The president walked into the room and sat down.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    total = sum(v[0] for v in cats.values())
    total_all = sum(v[1] for v in cats.values())
    
    print(f"\n  Summary: {total}/{total_all}")
    for cat, (h, t) in cats.items():
        print(f"    {cat:>10}: {h}/{t}")
    
    if hook:
        print(f"  Hook detections: {hook.stats['detections']}")
        print(f"  Hook calls: {hook.stats['calls']}")
    
    return cats


if __name__ == "__main__":
    print("="*70)
    print("v35c — Engram-Style Context Scan")
    print("="*70)
    
    # ── Baseline ──
    print("\n\n### BASELINE (old single-position relay)")
    t0 = time.time()
    model = load_model(); model.eval()
    from v35_crossdim_attn import insert_knowledge
    insert_knowledge(model)
    r1 = run_tests(model, "BASELINE")
    del model
    
    # ── Engram-style ──
    print("\n\n### ENGRAM-STYLE (context scan at L17)")
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    entity_keys = compute_entity_keys_v2(model, LAYER_HOP1)
    hook, handle = insert_knowledge_engram(model, entity_keys)
    r2 = run_tests(model, "ENGRAM-STYLE", hook)
    
    # Cleanup
    hook.remove()
    handle.remove()
    del model
    
    # ── Comparison ──
    print(f"\n\n{'='*70}")
    print(f"  COMPARISON: baseline vs engram-style")
    print(f"{'='*70}")
    all_cats = set(list(r1.keys()) + list(r2.keys()))
    print(f"{'Category':>12} | {'Baseline':>10} | {'Engram':>10}")
    print("-" * 40)
    for cat in sorted(all_cats):
        b = r1.get(cat, [0,0])
        e = r2.get(cat, [0,0])
        marker = "⬆" if e[0] > b[0] else ("⬇" if e[0] < b[0] else "=")
        print(f"{cat:>12} | {b[0]:>2}/{b[1]:<2}      | {e[0]:>2}/{e[1]:<2}  {marker}")
    
    bt = sum(v[0] for v in r1.values())
    et = sum(v[0] for v in r2.values())
    ba = sum(v[1] for v in r1.values())
    print(f"{'TOTAL':>12} | {bt:>2}/{ba:<2}      | {et:>2}/{ba:<2}  {'⬆' if et>bt else '⬇' if et<bt else '='}")
    
    print(f"\nTotal time: {time.time()-t0:.0f}s")
