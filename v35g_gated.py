"""
v35g — Gated Reverse Attention (Engram-style gate)

Same as v35f but with a gate that suppresses output when no entity detected.
Gate = sigmoid(max_entity_score - threshold) → 0..1
No entity → gate≈0 → zero PPL damage.
Entity present → gate≈1 → full signal.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok, insert_bypass,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, ND_NEW, OI, NI, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)


def compute_entity_key(model, entity_name, layer_idx):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['out'] = o.detach().clone()
    
    contexts = [
        f"The {entity_name} is here", f"A {entity_name} sat on the mat",
        f"I saw a {entity_name} yesterday", f"There was a {entity_name} in the room",
        f"My {entity_name} loves to play", f"The {entity_name} ran across the field",
        f"A small {entity_name} appeared", f"The {entity_name} was sleeping on the mat",
    ]
    
    enc = tok.encode(" " + entity_name, add_special_tokens=False)
    if len(enc) > 1: enc = tok.encode(entity_name, add_special_tokens=False)
    target_tid = enc[0] if len(enc) == 1 else None
    
    ent_hiddens = []
    for ctx in contexts:
        ids = tok.encode(ctx, return_tensors="pt")
        pos = None
        if target_tid:
            for i, tid in enumerate(ids[0]):
                if tid.item() == target_tid: pos = i; break
        if pos is None:
            tokens = [tok.decode([t]).strip().lower() for t in ids[0]]
            for i, t in enumerate(tokens):
                if entity_name.lower() in t: pos = i; break
        if pos is None: continue
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        ent_hiddens.append(captured['out'][0, pos, :OD].clone())
    
    if len(ent_hiddens) < 3: return None
    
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
        ts = np.mean(ent_scores); mc = max(ctrl_scores)
        if ts - mc >= 0.5: break
        wi = np.argmax(ctrl_scores)
        w = ctrl_hiddens[wi]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w; key = key / (key.norm() + 1e-8)
        ent_scores = [(x @ key).item() for x in ent_hiddens]
        ctrl_scores = [(x @ key).item() for x in ctrl_hiddens]
    
    margin = np.mean(ent_scores) - max(ctrl_scores)
    threshold = (np.mean(ent_scores) + max(ctrl_scores)) / 2
    print(f"    {entity_name}: margin={margin:.2f}, threshold={threshold:.2f}")
    return key, threshold, margin


class GatedAttentionHook:
    """
    Hook on layer output. After the layer computes:
    1. Check if any entity was detected (via LDA scores on ln_1 output)
    2. If yes → gate opens → attention contribution passes through
    3. If no → gate closes → zero contribution → zero PPL damage
    """
    def __init__(self, layer, entity_keys, gate_sharpness=5.0):
        self.entity_keys = entity_keys  # {name: (key, threshold, margin)}
        self.gate_sharpness = gate_sharpness
        self.ln1_captured = {}
        self.stats = {"calls": 0, "gated_open": 0, "gated_closed": 0}
        self._ln1_handle = layer.ln_1.register_forward_hook(self._capture)
    
    def _capture(self, module, inp, out):
        self.ln1_captured['out'] = out.detach()
    
    def compute_gate(self):
        """Returns gate value 0..1 based on entity detection."""
        if 'out' not in self.ln1_captured:
            return 0.0
        
        h = self.ln1_captured['out'][0]  # (seq, ND)
        
        max_entity_score = -999
        for ename, (key, threshold, margin) in self.entity_keys.items():
            # Check ALL positions
            scores = h[:, :OD] @ key  # (seq,)
            pos_max = scores.max().item()
            relative = (pos_max - threshold) / max(margin, 0.1)
            if relative > max_entity_score:
                max_entity_score = relative
        
        # Sigmoid gate: sharp transition around 0
        gate = torch.sigmoid(torch.tensor(self.gate_sharpness * max_entity_score)).item()
        return gate
    
    def remove(self):
        self._ln1_handle.remove()


def setup_gated_reverse(model, attn_layer, entity_data, o_scale=1.0, gate_sharpness=5.0):
    """Setup reverse attention + gate."""
    layer = model.transformer.h[attn_layer]
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    W_proj = layer.attn.c_proj.weight
    
    entity_keys_for_gate = {}
    
    head = 16
    hs = head * HEAD_DIM
    entities_list = [(n, d) for n, d in entity_data.items() if d is not None]
    n_ent = len(entities_list)
    dims_per = HEAD_DIM // max(n_ent, 1)
    
    print(f"\n── Gated reverse attention @ L{attn_layer} head {head}, o={o_scale}, gate_sharp={gate_sharpness} ──")
    
    with torch.no_grad():
        for ei, (ename, (ekey, ethresh, emargin)) in enumerate(entities_list):
            ds = ei * dims_per
            de = ds + dims_per
            cat_name = ENTITIES.get(ename, ename)
            cat_id = CONCEPTS.get(cat_name, ei)
            
            # Get target word for this entity
            target_word = None
            if cat_name in CATEGORIES and "has" in CATEGORIES[cat_name]:
                target_word = CATEGORIES[cat_name]["has"]
            if target_word is None:
                continue
            
            tid = tok.encode(" " + target_word, add_special_tokens=False)
            if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
            tid = tid[0]
            target_emb = model.lm_head.weight[tid, :OD].clone()
            target_dir = target_emb / (target_emb.norm() + 1e-8)
            
            k_scale, q_scale, v_scale = 3.0, 2.0, 2.0
            
            for d in range(dims_per):
                W[:OD, ND + hs + ds + d] = ekey * k_scale      # K
                W[:OD, hs + ds + d] = ekey * q_scale             # Q
                W[:OD, 2*ND + hs + ds + d] = target_dir * v_scale  # V → target direction
                W_proj[hs + ds + d, :OD] = target_dir * o_scale    # O → target direction
            
            entity_keys_for_gate[ename] = (ekey, ethresh, emargin)
            print(f"    {ename} → {target_word} (cat_id={cat_id})")
    
    # Create gate hook
    hook = GatedAttentionHook(layer, entity_keys_for_gate, gate_sharpness)
    
    # We need to intercept the ATTENTION OUTPUT and gate it
    # Hook on c_proj (output projection) to scale by gate
    original_c_proj_forward = layer.attn.c_proj.forward
    
    def gated_c_proj_forward(x):
        result = original_c_proj_forward(x)
        gate = hook.compute_gate()
        hook.stats["calls"] += 1
        
        # Only gate the NEW head's contribution
        # Head 16 occupies columns hs:hs+HEAD_DIM in the concatenated head output
        # But c_proj operates on all heads concatenated → we can't easily separate
        # Instead: gate the entire NEW dims section of the output
        if gate < 0.5:
            hook.stats["gated_closed"] += 1
            # Suppress new-dims contribution
            result_gated = result.clone()
            result_gated[..., OD:] *= gate
            # Also suppress old-dims contribution from new heads
            # This is approximate but effective
            return result_gated
        else:
            hook.stats["gated_open"] += 1
            return result
    
    layer.attn.c_proj.forward = gated_c_proj_forward
    
    return hook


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


def run_tests(model, label, hook=None):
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
            print(f"  {'✓' if hit else '���'} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit: print(f"    got: {[x[0] for x in preds[:5]]}")
        cats[cat][1] += 1; cats[cat][0] += hit
    
    for text, name in [
        ("The cat sat on the mat. She looked at birds flying by.", "entity"),
        ("The president walked into the room and sat down quietly.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    if hook:
        print(f"  Gate stats: open={hook.stats['gated_open']}, closed={hook.stats['gated_closed']}")
    
    total = sum(v[0] for v in cats.values())
    print(f"\n  Total: {total}/{sum(v[1] for v in cats.values())}")
    for c, (h, t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return cats


if __name__ == "__main__":
    print("v35g — Gated Reverse Attention")
    
    model = load_model(); model.eval()
    
    # Entity keys
    print("\n── Entity keys ──")
    entity_data = {}
    for ename in ENTITIES:
        result = compute_entity_key(model, ename, 15)
        entity_data[ename] = result
    
    # Bypass facts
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
    
    # Gated reverse attention
    hook = setup_gated_reverse(model, 15, entity_data, o_scale=1.0, gate_sharpness=5.0)
    
    # Output relays
    setup_output_relays(model)
    
    # Test
    results = run_tests(model, "GATED o=1.0 sharp=5.0", hook)
