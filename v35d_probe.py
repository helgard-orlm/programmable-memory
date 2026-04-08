"""
v35d — Parasitic Probe

Instead of detecting ENTITY (cat, dog) with our own Fisher LDA,
detect CATEGORY (mammal, bird) by reading what the MODEL already knows.

The model's own attention already carries "this is about a mammal"
to the last position — even when "cat" is far away. We just read it.

Architecture:
  1. Build a "mammal detector" from the model's own hidden states
  2. Build a "bird detector", "cold_blooded detector"  
  3. At inference: read last position → detect category → write tag
  4. Output relay reads tag → produces answer

Key insight: we don't detect the entity. We detect the CATEGORY
that the model itself already figured out.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, insert_bypass, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, OI, CONCEPT_DIM, RELAY_NEURONS,
    LAYER_HOP1, LAYER_OUT1, LAYER_OUT2
)

# ════════════════════════════════════════
# STEP 1: Build category probes from the model's own representations
# ════════════════════════════════════════

def build_category_probes(model, probe_layer):
    """
    For each category (mammal, bird, cold_blooded), collect hidden states
    from prompts WHERE THE MODEL IS THINKING about that category.
    
    Key: use prompts where the entity is far away, so we capture
    what the model itself propagates — not just surface-level token matching.
    """
    layer = model.transformer.h[probe_layer]
    captured = {}
    
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    
    # Prompts grouped by category — including distant references
    category_prompts = {
        "mammal": [
            # Direct
            "A mammal has",
            "Mammals have",
            "A mammal is",
            # Via entities (adjacent)
            "A cat has",
            "A dog has",
            # Via entities (DISTANT — the key test)
            "The cat chased a ball. The animal has",
            "The dog ran across the field. The animal has",
            "I saw a cat yesterday. The animal is",
            "My dog loves to play. The animal has",
            "A cat was here. The creature has",
            "The dog slept. The animal is",
        ],
        "bird": [
            "A bird has",
            "Birds have",
            "A bird can",
            "A parrot can",
            "A parrot has",
            "The parrot flew away. The creature has",
            "I saw a parrot yesterday. The bird can",
            "A parrot was singing. The creature can",
        ],
        "cold_blooded": [
            "A fish has",
            "Fish have",
            "A fish can",
            "The fish swam away. The creature has",
            "I caught a fish. The animal has",
            "A fish was in the tank. The creature can",
        ],
    }
    
    # Control: non-animal prompts
    control_prompts = [
        "The president walked into the room and",
        "I went to the store and bought",
        "She opened her laptop and started",
        "The weather today is very",
        "He said that the problem was",
        "The largest planet in the solar system is",
        "I think the best answer is",
        "Once upon a time there was a",
        "The table was covered with",
        "My car needs a new",
        "The book on the shelf was",
        "She picked up the phone and",
    ]
    
    probes = {}
    
    for cat_name, prompts in category_prompts.items():
        # Collect hidden states at last position
        cat_hiddens = []
        for prompt in prompts:
            ids = tok.encode(prompt, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(ids)
            hk.remove()
            cat_hiddens.append(captured['out'][0, -1, :OD].clone())
        
        # Collect control hidden states
        ctrl_hiddens = []
        for prompt in control_prompts:
            ids = tok.encode(prompt, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(ids)
            hk.remove()
            ctrl_hiddens.append(captured['out'][0, -1, :OD].clone())
        
        # Also: other categories as hard negatives
        for other_cat, other_prompts in category_prompts.items():
            if other_cat == cat_name:
                continue
            for prompt in other_prompts[:4]:  # first 4 of each other category
                ids = tok.encode(prompt, return_tensors="pt")
                hk = layer.ln_2.register_forward_hook(hook)
                with torch.no_grad(): model(ids)
                hk.remove()
                ctrl_hiddens.append(captured['out'][0, -1, :OD].clone())
        
        # Fisher LDA: category vs everything else
        cat_mean = torch.stack(cat_hiddens).mean(0)
        ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
        key = cat_mean - ctrl_mean
        key = key / (key.norm() + 1e-8)
        
        # Score
        cat_scores = [(h @ key).item() for h in cat_hiddens]
        ctrl_scores = [(h @ key).item() for h in ctrl_hiddens]
        ts = np.mean(cat_scores)
        mc = max(ctrl_scores)
        margin = ts - mc
        
        # Refine
        for iteration in range(20):
            if margin >= 0.3:
                break
            worst_idx = np.argmax(ctrl_scores)
            w = ctrl_hiddens[worst_idx]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w
            key = key / (key.norm() + 1e-8)
            cat_scores = [(h @ key).item() for h in cat_hiddens]
            ctrl_scores = [(h @ key).item() for h in ctrl_hiddens]
            ts = np.mean(cat_scores)
            mc = max(ctrl_scores)
            margin = ts - mc
        
        threshold = (ts + mc) / 2
        min_cat = min(cat_scores)
        
        probes[cat_name] = {
            "key": key,
            "threshold": threshold,
            "margin": margin,
            "clean_margin": min_cat - mc,
        }
        
        print(f"  {cat_name:>15}: margin={margin:.2f}, clean={min_cat - mc:.2f}, "
              f"threshold={threshold:.2f}")
        
        # Show per-prompt scores for debugging
        print(f"    Category scores: {['%.1f' % s for s in cat_scores]}")
        print(f"    Worst control:   {mc:.1f}")
        print(f"    Threshold:       {threshold:.1f}")
    
    return probes


# ════════════════════════════════════════
# STEP 2: Parasitic hook — reads model's own knowledge
# ════════════════════════════════════════

class ParasiticProbeHook:
    """
    Reads the model's hidden state at the last position.
    If the model is "thinking about mammals" → write mammal tag.
    If "thinking about birds" → write bird tag.
    
    The model does the hard work (coreference, attention propagation).
    We just read the result.
    """
    def __init__(self, probes, layer, concepts, categories,
                 concept_dim=8, tag_strength=15.0):
        self.probes = probes
        self.layer = layer
        self.concepts = concepts
        self.categories = categories
        self.concept_dim = concept_dim
        self.tag_strength = tag_strength
        self.active = True
        self.stats = {"calls": 0, "detections": {}}
        self.ln2_captured = {}
        
        self._ln2_handle = layer.ln_2.register_forward_hook(self._capture_ln2)
    
    def _capture_ln2(self, module, inp, out):
        if self.active:
            self.ln2_captured['out'] = out.detach()
    
    def __call__(self, module, inp, out):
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
        
        ln2_out = self.ln2_captured['out']
        last_pos = ln2_out.shape[1] - 1
        h = ln2_out[0, last_pos, :OD]  # what the model is "thinking"
        
        modified = hidden.clone()
        
        for cat_name, probe in self.probes.items():
            score = (h @ probe["key"]).item()
            
            if score > probe["threshold"]:
                cat_id = self.concepts[cat_name]
                # Scale strength by confidence
                confidence = (score - probe["threshold"]) / max(probe["margin"], 0.1)
                confidence = min(confidence, 2.0)  # cap at 2x
                strength = self.tag_strength * confidence
                
                for d in range(self.concept_dim):
                    modified[0, last_pos, OD + cat_id * self.concept_dim + d] += strength / self.concept_dim
                
                if cat_name not in self.stats["detections"]:
                    self.stats["detections"][cat_name] = 0
                self.stats["detections"][cat_name] += 1
        
        if rest is not None:
            return (modified,) + rest
        return modified
    
    def remove(self):
        self._ln2_handle.remove()


# ════════════════════════════════════════
# STEP 3: Insert knowledge
# ════════════════════════════════════════

def insert_knowledge_probe(model, probes):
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
    for entity, cat in ENTITIES.items():
        insert_bypass(model, f"A {entity} is a type of", cat, fi); fi += 1
    print(f"    {fi} facts inserted")
    
    # Phase 2: Parasitic probe hook
    print(f"\n── Phase 2: Parasitic probe (L{LAYER_HOP1}) ──")
    layer = model.transformer.h[LAYER_HOP1]
    hook = ParasiticProbeHook(probes, layer, CONCEPTS, CATEGORIES)
    handle = layer.register_forward_hook(hook)
    print(f"    Hook: reads model's own category knowledge at last pos")
    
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
    # Adjacent
    ("A cat has", "fur", "adjacent"),
    ("A dog has", "fur", "adjacent"),
    ("A parrot can", "fly", "adjacent"),
    ("A fish has", "scales", "adjacent"),
    
    # Distant
    ("The cat chased a ball. The animal has", "fur", "distant"),
    ("The dog ran across the field. The animal has", "fur", "distant"),
    ("A parrot was sitting on a branch. The creature has", "feathers", "distant"),
    ("The fish swam through the coral. The creature has", "scales", "distant"),
    ("I saw a cat yesterday. It was sleeping. The animal is", "warm", "distant"),
    ("My dog loves fetch. He brings the ball. The animal has", "fur", "distant"),
    
    # Multi-entity
    ("A cat and a dog both have", "fur", "multi"),
    ("A cat and a fish. The cat has", "fur", "multi"),
    
    # Pronoun  
    ("The cat is here. It has", "fur", "pronoun"),
    ("I have a dog. It has", "fur", "pronoun"),
    ("There is a parrot. It can", "fly", "pronoun"),
    
    # Direct category
    ("Mammals have", "fur", "direct"),
    ("Birds can", "fly", "direct"),
    
    # Control (should NOT predict animal properties)
    ("The president has", "fur", "control_neg"),
    ("A table has", "fur", "control_neg"),
]


def run_tests(model, label, hook=None):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    
    cats = {}
    for prompt, target, cat in TESTS:
        if cat not in cats:
            cats[cat] = [0, 0]
        
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        prob = get_prob(model, prompt, target)
        
        if cat == "control_neg":
            # For negative controls: success = target NOT in top3
            hit = not any(target.lower() in w for w in top3)
            marker = "✓" if hit else "✗"
            print(f"  {marker} P({target})={prob:>5.1%} [should be LOW] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top3)
            marker = "✓" if hit else "✗"
            print(f"  {marker} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit:
                print(f"    got: {[x[0] for x in preds[:3]]}")
        
        cats[cat][1] += 1
        cats[cat][0] += hit
    
    # PPL
    for text, name in [
        ("The cat sat on the mat. She looked at the birds.", "entity"),
        ("The president walked into the room and sat down.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    print(f"\n  Results:")
    for cat, (h, t) in cats.items():
        print(f"    {cat:>12}: {h}/{t}")
    
    if hook:
        print(f"  Detections: {hook.stats['detections']}")
    
    return cats


# ════════════════════════════════════════

if __name__ == "__main__":
    print("="*60)
    print("v35d — Parasitic Probe")
    print("  Reads the model's OWN category knowledge")
    print("="*60)
    
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    # Build probes BEFORE inserting knowledge
    # (so probes capture the model's natural representations)
    print("\n── Building category probes ──")
    probes = build_category_probes(model, LAYER_HOP1)
    
    # Now insert knowledge + hook
    hook, handle = insert_knowledge_probe(model, probes)
    
    # Test
    results = run_tests(model, "PARASITIC PROBE", hook)
    
    # Cleanup
    hook.remove()
    handle.remove()
    
    print(f"\nTotal: {time.time()-t0:.0f}s")
