"""
v35e — Reverse-Engineered Attention

The idea:
  1. We KNOW the answer ("fur" for "A cat has")
  2. We KNOW all hidden states (from diagnostic)
  3. We compute BACKWARDS: what Q,K,V,O values make new heads
     produce the right answer?

For each entity→property pair:
  - K: detect entity at any position (Fisher LDA key from old dims)
  - Q: match K direction (so last pos attends to entity pos)
  - V: carry entity info
  - O: project to "property" direction in output space

All computed analytically. Zero training.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, GENERIC_CTRLS,
    OD, ND, ND_NEW, OI, NI, N_HEADS, HEAD_DIM
)

# ════════════════════════════════════════
# STEP 1: Collect hidden states and attention from the model
# ════════════════════════════════════════

def collect_hidden_states(model, prompt, layer_idx):
    """Get hidden states at all positions BEFORE attention at layer_idx."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook_ln1(module, inp, out):
        captured['ln1'] = out.detach().clone()  # input to attention
    
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode([t]) for t in ids[0]]
    
    h = layer.ln_1.register_forward_hook(hook_ln1)
    with torch.no_grad(): model(ids)
    h.remove()
    
    return tokens, captured['ln1'][0]  # (seq, 1280)


def find_token_pos(tokens, word):
    """Find position of word in token list."""
    for i, t in enumerate(tokens):
        if word.lower() in t.lower().strip():
            return i
    # Try encoded
    enc = tok.encode(" " + word, add_special_tokens=False)
    if len(enc) == 1:
        all_ids = tok.encode("".join(tokens), add_special_tokens=False)
        for i in range(len(all_ids)):
            if all_ids[i] == enc[0]:
                return i
    return None


def compute_entity_key(model, entity_name, layer_idx):
    """Fisher LDA key that detects entity at its token position."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    
    contexts = [
        f"The {entity_name} is here",
        f"A {entity_name} sat on the mat",
        f"I saw a {entity_name} yesterday",
        f"There was a {entity_name} in the room",
        f"My {entity_name} loves to play",
        f"The {entity_name} ran across the field",
        f"A small {entity_name} appeared",
        f"The little {entity_name} was sleeping",
    ]
    
    ent_hiddens = []
    for ctx in contexts:
        ids = tok.encode(ctx, return_tensors="pt")
        tokens = [tok.decode([t]).strip().lower() for t in ids[0]]
        
        pos = None
        enc = tok.encode(" " + entity_name, add_special_tokens=False)
        if len(enc) == 1:
            for i, tid in enumerate(ids[0]):
                if tid.item() == enc[0]:
                    pos = i
                    break
        if pos is None:
            for i, t in enumerate(tokens):
                if entity_name.lower() in t:
                    pos = i
                    break
        if pos is None:
            continue
        
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        ent_hiddens.append(captured['out'][0, pos, :OD].clone())
    
    if len(ent_hiddens) < 3:
        print(f"  WARNING: {entity_name} only {len(ent_hiddens)} samples")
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
    
    # Other entities as hard negatives
    for other in ENTITIES:
        if other == entity_name:
            continue
        ctx = f"The {other} is here"
        ids = tok.encode(ctx, return_tensors="pt")
        enc = tok.encode(" " + other, add_special_tokens=False)
        if len(enc) == 1:
            for i, tid in enumerate(ids[0]):
                if tid.item() == enc[0]:
                    h = layer.ln_1.register_forward_hook(hook)
                    with torch.no_grad(): model(ids)
                    h.remove()
                    ctrl_hiddens.append(captured['out'][0, i, :OD].clone())
                    break
    
    # Fisher LDA
    ent_mean = torch.stack(ent_hiddens).mean(0)
    ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
    key = ent_mean - ctrl_mean
    key = key / (key.norm() + 1e-8)
    
    ent_scores = [(x @ key).item() for x in ent_hiddens]
    ctrl_scores = [(x @ key).item() for x in ctrl_hiddens]
    ts = np.mean(ent_scores)
    mc = max(ctrl_scores)
    margin = ts - mc
    
    for _ in range(15):
        if margin >= 0.5:
            break
        wi = np.argmax(ctrl_scores)
        w = ctrl_hiddens[wi]
        p = (key @ w) / (w @ w + 1e-8)
        key = key - p * w
        key = key / (key.norm() + 1e-8)
        ent_scores = [(x @ key).item() for x in ent_hiddens]
        ctrl_scores = [(x @ key).item() for x in ctrl_hiddens]
        ts = np.mean(ent_scores)
        mc = max(ctrl_scores)
        margin = ts - mc
    
    print(f"    {entity_name}: margin={margin:.2f}, min_ent={min(ent_scores):.2f}, max_ctrl={mc:.2f}")
    return key


# ════════════════════════════════════════
# STEP 2: Reverse-engineer attention weights
# ════════════════════════════════════════

def setup_reverse_attention(model, layer_idx, head_idx, entity_keys, target_words):
    """
    Set up one attention head to:
      K: detect entities (high K for entity positions)
      Q: match K pattern (so any position can attend to entity)
      V: carry entity identity
      O: project to target word direction
    
    entity_keys: {entity_name: lda_key_vector}
    target_words: {entity_name: target_word} e.g. {"cat": "fur", "dog": "fur"}
    """
    layer = model.transformer.h[layer_idx]
    W_attn = layer.attn.c_attn.weight   # (1280, 3840) — [Q|K|V] column blocks
    B_attn = layer.attn.c_attn.bias      # (3840,)
    W_proj = layer.attn.c_proj.weight     # (1280, 1280)
    
    hs = head_idx * HEAD_DIM  # head slice start
    
    # We'll use the new dims (1024-1279) as our workspace
    # Each entity gets a "slot" in the head
    
    n_entities = len(entity_keys)
    dims_per_entity = HEAD_DIM // max(n_entities, 1)
    
    print(f"\n  Head {head_idx} @ L{layer_idx}: {n_entities} entities, {dims_per_entity} dims each")
    
    with torch.no_grad():
        for ei, (entity_name, lda_key) in enumerate(entity_keys.items()):
            target_word = target_words.get(entity_name)
            if target_word is None:
                continue
            
            # Entity's slice in this head
            d_start = ei * dims_per_entity
            d_end = d_start + dims_per_entity
            
            # ── K: entity detector ──
            # When entity is at position j, K[j] should be large
            # K[j] = h[j] @ W_K
            # We want: h_entity @ W_K → large in dims [d_start:d_end]
            # Solution: W_K[:OD, hs+d_start:hs+d_end] = lda_key (rank-1)
            
            k_scale = 3.0  # strength of entity detection
            for d in range(dims_per_entity):
                # Each dim in the head gets a slightly different projection
                # to avoid all being identical
                W_attn[:OD, ND + hs + d_start + d] = lda_key * k_scale
            
            # ── Q: match K direction ──
            # We want Q[last] · K[entity] to be large
            # Q[i] = h[i] @ W_Q
            # The simplest: make Q project onto the SAME lda_key direction
            # Then: Q[i] · K[j] = (h[i]·lda_key) * (h[j]·lda_key) * scale²
            # This means: positions where h correlates with "entity-ness" will
            # query for entity positions. "The animal" correlates with "cat-ness"!
            
            q_scale = 2.0
            for d in range(dims_per_entity):
                W_attn[:OD, hs + d_start + d] = lda_key * q_scale
            
            # ── V: carry target word direction ──
            # V[entity_pos] should encode info that helps predict target_word
            # We use the target word's embedding direction
            tid = tok.encode(" " + target_word, add_special_tokens=False)
            if len(tid) > 1:
                tid = tok.encode(target_word, add_special_tokens=False)
            tid = tid[0]
            target_emb = model.lm_head.weight[tid, :OD].clone()
            target_dir = target_emb / (target_emb.norm() + 1e-8)
            
            v_scale = 2.0
            for d in range(dims_per_entity):
                # V projects from old dims to head dims
                W_attn[:OD, 2*ND + hs + d_start + d] = target_dir * v_scale
            
            # ── O: project head output back to OLD dims ──
            # We want the output to push residual toward target_word direction
            # O maps head dims → residual dims
            # attn_out[last] ≈ attn_weight[last,entity] * V[entity]
            # After O: Δh ≈ attn_weight * V[entity] @ W_O → should be in target_dir
            
            o_scale = 0.05  # small to avoid PPL damage
            for d in range(dims_per_entity):
                W_proj[hs + d_start + d, :OD] = target_dir * o_scale
            
            print(f"    {entity_name} → {target_word}: K(lda×{k_scale}), Q(lda×{q_scale}), "
                  f"V(emb×{v_scale}), O(emb×{o_scale})")


# ════════════════════════════════════════
# STEP 3: Setup for all entities
# ════════════════════════════════════════

def setup_all(model, layer_idx):
    """Compute entity keys and set up attention heads."""
    
    print("\n── Computing entity detection keys ──")
    entity_keys = {}
    for entity_name in ENTITIES:
        key = compute_entity_key(model, entity_name, layer_idx)
        if key is not None:
            entity_keys[entity_name] = key
    
    # Map: entity → what property should be boosted
    # For two-hop: cat→mammal→fur, we want to boost "fur" when we see "cat"
    target_words = {}
    for entity, cat in ENTITIES.items():
        if cat in CATEGORIES and "has" in CATEGORIES[cat]:
            target_words[entity] = CATEGORIES[cat]["has"]  # fur, feathers, scales
    
    print(f"\n── Target words: {target_words} ──")
    
    # Use heads 16 and 17 (new heads, currently dead)
    # Head 16: "has" property (fur/feathers/scales)
    setup_reverse_attention(model, layer_idx, 16, entity_keys, target_words)
    
    # Head 17: "can" property
    can_targets = {}
    for entity, cat in ENTITIES.items():
        if cat in CATEGORIES and "can" in CATEGORIES[cat]:
            can_targets[entity] = CATEGORIES[cat]["can"]
    if can_targets:
        setup_reverse_attention(model, layer_idx, 17, entity_keys, can_targets)
    
    # Head 18: "is" property
    is_targets = {}
    for entity, cat in ENTITIES.items():
        if cat in CATEGORIES and "is" in CATEGORIES[cat]:
            is_targets[entity] = CATEGORIES[cat]["is"]
    if is_targets:
        setup_reverse_attention(model, layer_idx, 18, entity_keys, is_targets)
    
    return entity_keys


# ════════════════════════════════════════
# DIAGNOSTIC: verify attention patterns after setup
# ════════════════════════════════════════

def diagnose_attention(model, prompt, entity_word, layer_idx, head_idx):
    """Show attention pattern of our configured head."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook(module, inp, out):
        captured['out'] = out.detach().clone()
    
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode([t]) for t in ids[0]]
    seq_len = len(tokens)
    
    h = layer.ln_1.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    
    hidden = captured['out'][0]  # (seq, 1280)
    
    # Compute Q, K for our head
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    
    hs = head_idx * HEAD_DIM
    
    Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
    K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
    V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
    
    scores = Q @ K.T / (HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    
    # Show attention from last position
    last = seq_len - 1
    print(f"\n  Head {head_idx} @ L{layer_idx}: {prompt}")
    print(f"  Tokens: {tokens}")
    print(f"  Attention from last pos ({tokens[last]}):")
    for i in range(seq_len):
        bar = "█" * int(attn[last, i].item() * 40)
        print(f"    [{i}] {tokens[i]:>10} {attn[last,i]:.3f} {bar}")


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
    ("The fish swam in the coral. The creature has", "scales", "distant"),
    ("I saw a cat yesterday. The animal is", "warm", "distant"),
    ("My dog loves fetch. The animal has", "fur", "distant"),
    ("The cat is here. It has", "fur", "pronoun"),
    ("I have a dog. It has", "fur", "pronoun"),
    ("There is a parrot. It can", "fly", "pronoun"),
    # Controls
    ("The president has", "fur", "ctrl_neg"),
    ("A table has", "fur", "ctrl_neg"),
    ("The weather is", "warm", "ctrl_neg"),
]


def run_tests(model, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    
    cats = {}
    for prompt, target, cat in TESTS:
        if cat not in cats:
            cats[cat] = [0, 0]
        
        preds = get_pred(model, prompt, k=5)
        top5 = [x[0].lower().strip() for x in preds[:5]]
        prob = get_prob(model, prompt, target)
        
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top5[:3])
            marker = "✓" if hit else "✗"
            print(f"  {marker} P({target})={prob:.1%} [should be LOW] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top5[:3])
            marker = "✓" if hit else "✗"
            print(f"  {marker} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit:
                hit5 = any(target.lower() in w for w in top5)
                if hit5:
                    print(f"    top5 hit! {[x[0] for x in preds[:5]]}")
                else:
                    print(f"    got: {[x[0] for x in preds[:5]]}")
        
        cats[cat][1] += 1
        cats[cat][0] += hit
    
    # PPL
    for text, name in [
        ("The cat sat on the mat. She looked at birds flying by.", "entity"),
        ("The president walked into the room and sat down quietly.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    total = sum(v[0] for v in cats.values())
    total_n = sum(v[1] for v in cats.values())
    print(f"\n  Total: {total}/{total_n}")
    for c, (h, t) in cats.items():
        print(f"    {c:>10}: {h}/{t}")
    
    return cats


# ════════════════════════════════════════
# MAIN
# ════════════════════════════════════════

if __name__ == "__main__":
    # Try multiple layers — the diagnostic showed L15 has strong entity attention
    LAYERS_TO_TRY = [15]
    
    for target_layer in LAYERS_TO_TRY:
        print(f"\n{'#'*60}")
        print(f"#  v35e Reverse-Engineered Attention @ Layer {target_layer}")
        print(f"{'#'*60}")
        
        t0 = time.time()
        model = load_model(); model.eval()
        print(f"Model loaded ({time.time()-t0:.1f}s)")
        
        # Setup
        entity_keys = setup_all(model, target_layer)
        
        # Diagnostic: show attention patterns for our heads
        print("\n── Attention Diagnostic ──")
        for prompt in [
            "A cat has",
            "The cat chased a ball. The animal has",
            "I saw a cat yesterday. The animal is",
            "The president has",
        ]:
            diagnose_attention(model, prompt, "cat", target_layer, 16)
        
        # Run tests
        results = run_tests(model, f"v35e @ L{target_layer}")
        
        del model
    
    print(f"\nTotal time: {time.time()-t0:.0f}s")
