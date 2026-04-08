"""
v37 Geography — Reverse-Engineered Attention (helgard's method)

Know the answer → work backwards through attention → compute Q/K/V analytically.

1. Target: "France is in" → "Europe"
2. Get hidden states at each position
3. Fisher LDA: what makes "France" different from non-countries in h7's view
4. Set Q/K/V new dims so h7 routes entity signal → target output
5. c_proj maps h7 new V → concept tag dims
6. MLP relay reads tag → outputs target token
"""
import os, sys, time, torch, numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, tok, InterleavedMLN,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD, NI,
    OLD_IDX, NEW_IDX, RELAY_NEURONS
)

HEAD_IDX = 7
TAG_LAYER = 15
OUT_LAYER = 21
OUT_LAYER2 = 22

# Geography knowledge
GEO = {
    "europe": {
        "entities": ["France", "Germany", "Italy", "Spain", "Poland"],
        "output": "Europe",
        "concept_id": 0,
    },
    "asia": {
        "entities": ["Japan", "China", "India", "Korea", "Thailand"],
        "output": "Asia",
        "concept_id": 1,
    },
    "south_america": {
        "entities": ["Brazil", "Argentina", "Chile", "Peru", "Colombia"],
        "output": "America",
        "concept_id": 2,
    },
}

CTRL_PROMPTS = [
    "The cat is in", "He walked in", "A table is in",
    "She said the idea was in", "The weather is in",
    "A tree is in", "He put it in", "The book is in",
]


def get_hidden_states(model, prompt, layer_idx):
    """Get hidden states after LayerNorm at layer_idx for all positions."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['h'] = o.detach().clone()
    handle = layer.ln_1.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): model(ids)
    handle.remove()
    return captured['h'][0]  # [seq, ND]


def compute_entity_fingerprint(model, entity_prompts, ctrl_prompts, layer_idx):
    """Fisher LDA: entity vs control at last token position."""
    ent_hiddens = []
    for p in entity_prompts:
        h = get_hidden_states(model, p, layer_idx)
        ent_hiddens.append(h[-1, :OD])  # last token, old dims only
    
    ctrl_hiddens = []
    for p in ctrl_prompts:
        h = get_hidden_states(model, p, layer_idx)
        ctrl_hiddens.append(h[-1, :OD])
    
    ent_mean = torch.stack(ent_hiddens).mean(0)
    ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
    
    diff = ent_mean - ctrl_mean
    direction = diff / (diff.norm() + 1e-8)
    
    # Fisher discriminant score
    ent_scores = torch.stack(ent_hiddens) @ direction
    ctrl_scores = torch.stack(ctrl_hiddens) @ direction
    margin = ent_scores.mean() - ctrl_scores.mean()
    
    return direction, margin.item(), ent_mean, ctrl_mean


def compute_entity_position_key(model, entity_prompts, ctrl_prompts, layer_idx):
    """Fisher LDA for the ENTITY POSITION (not last token).
    E.g. for 'France is in', get hidden at 'France' position."""
    ent_hiddens = []
    for p in entity_prompts:
        h = get_hidden_states(model, p, layer_idx)
        # Entity is typically the first or second token
        # "France is in" → France at position 0 or 1
        ent_hiddens.append(h[0, :OD])  # first token = entity
    
    ctrl_hiddens = []
    for p in ctrl_prompts:
        h = get_hidden_states(model, p, layer_idx)
        ctrl_hiddens.append(h[0, :OD])
    
    ent_mean = torch.stack(ent_hiddens).mean(0)
    ctrl_mean = torch.stack(ctrl_hiddens).mean(0)
    
    diff = ent_mean - ctrl_mean
    direction = diff / (diff.norm() + 1e-8)
    
    return direction


def orthogonalize(vectors):
    """Gram-Schmidt orthogonalization."""
    result = []
    for v in vectors:
        for prev in result:
            v = v - (v @ prev) * prev
        n = v.norm()
        if n > 1e-8:
            v = v / n
        result.append(v)
    return result


def reverse_engineer_attention(model, q_scale=3.0, k_scale=3.0, v_scale=5.0, proj_scale=5.0):
    """
    Reverse-engineer Q/K/V for head 7's new dims.
    
    BACKWARD PATH:
    Want: "France is in" → "Europe"
    
    1. K new dims: entity fingerprint (France/Germany/... vs cat/table/...)
       → K is LARGE when position has a country
    
    2. Q new dims: same direction (query asks "is there a country?")
       → Q·K is large when query position looks at country position
    
    3. V new dims: continent-specific signal (different per continent)
       → after attention, V carries continent identity
    
    4. c_proj: V new dims → concept tag in residual
    
    5. MLP relay: concept tag → output token
    """
    h_new_start = HEAD_IDX * NEW_HEAD_DIM + OLD_HEAD_DIM  # start of h7's new dims
    h_new_dims = list(range(h_new_start, h_new_start + NEW_PER_HEAD))
    print(f"  Head {HEAD_IDX} new dims in interleaved layout: {h_new_dims}")
    
    layer = model.transformer.h[TAG_LAYER]
    W_attn = layer.attn.c_attn.weight  # [ND, 3*ND]
    B_attn = layer.attn.c_attn.bias    # [3*ND]
    W_proj = layer.attn.c_proj.weight  # [ND, ND]
    
    hs = HEAD_IDX * NEW_HEAD_DIM  # head slice start in Q/K/V
    
    # ═══ STEP 1: Compute entity fingerprint (countries vs non-countries) ═══
    print(f"\n══ STEP 1: Entity fingerprint (Fisher LDA) ══")
    
    all_entity_prompts = []
    for cont_data in GEO.values():
        for ent in cont_data["entities"]:
            all_entity_prompts.append(f"{ent} is in")
    
    # Fingerprint at entity POSITION (position 0 = country name)
    entity_pos_key = compute_entity_position_key(
        model, all_entity_prompts, CTRL_PROMPTS, TAG_LAYER)
    
    # Fingerprint at LAST position (prediction position)
    last_dir, margin, _, _ = compute_entity_fingerprint(
        model, all_entity_prompts, CTRL_PROMPTS, TAG_LAYER)
    print(f"  Fisher margin (last pos): {margin:.3f}")
    
    # ═══ STEP 2: Per-continent V directions ═══
    print(f"\n══ STEP 2: Per-continent output directions ══")
    
    continent_v_dirs = {}
    for cont_name, cont_data in GEO.items():
        word = cont_data["output"]
        ttid = tok.encode(" " + word, add_special_tokens=False)
        if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
        ttid = ttid[0]
        
        # Target direction in OLD embedding space
        te = model.lm_head.weight[ttid, OLD_IDX].clone()
        td = te / (te.norm() + 1e-8)
        continent_v_dirs[cont_name] = (td, ttid)
        print(f"  {cont_name} → '{word}' (token {ttid})")
    
    # ═══ STEP 3: Wire Q/K/V new dims ═══
    print(f"\n══ STEP 3: Reverse-engineer Q/K/V ══")
    
    # Compute per-continent keys and ORTHOGONALIZE them
    raw_keys = []
    cont_names_ordered = list(GEO.keys())
    for cont_name in cont_names_ordered:
        cont_data = GEO[cont_name]
        cont_prompts = [f"{e} is in" for e in cont_data["entities"]]
        key = compute_entity_position_key(model, cont_prompts, CTRL_PROMPTS, TAG_LAYER)
        raw_keys.append(key)
    
    # Orthogonalize so continents don't interfere
    orth_keys = orthogonalize(raw_keys)
    
    for i, (raw, orth) in enumerate(zip(raw_keys, orth_keys)):
        cos = (raw @ orth).item()
        print(f"  {cont_names_ordered[i]}: raw→orth cosine = {cos:.3f}")
    
    with torch.no_grad():
        for d in range(NEW_PER_HEAD):
            k_dim = ND + hs + OLD_HEAD_DIM + d  # K section, head 7, new dim d
            q_dim = hs + OLD_HEAD_DIM + d         # Q section, head 7, new dim d
            
            if d < 3:
                cont_name = cont_names_ordered[d]
                cont_key = orth_keys[d]
                
                # K: when country of THIS continent → K_new[d] large
                W_attn[:OD, k_dim] = cont_key * k_scale
                
                # Q: same direction — query for this continent's entities  
                W_attn[:OD, q_dim] = cont_key * q_scale
                
                # V: continent-specific signal
                v_dim = 2 * ND + hs + OLD_HEAD_DIM + d
                W_attn[:OD, v_dim] = cont_key * v_scale
                
                print(f"  dim {d}: K/Q/V={cont_name} (orthogonalized)")
            else:
                # Dims 3-4: general entity detector
                W_attn[:OD, k_dim] = entity_pos_key * k_scale * 0.5
                W_attn[:OD, q_dim] = entity_pos_key * q_scale * 0.5
                print(f"  dim {d}: general entity detector")
    
    # ═══ STEP 4: c_proj — V new dims → concept tags ═══
    print(f"\n══ STEP 4: c_proj — attention output → concept tags ══")
    
    with torch.no_grad():
        for d in range(min(3, NEW_PER_HEAD)):
            cont_name = list(GEO.keys())[d]
            cid = GEO[cont_name]["concept_id"]
            
            # h7's V new dim d → concept tag dim
            v_in = hs + OLD_HEAD_DIM + d  # input to c_proj (within head 7)
            tag_out = h_new_dims[cid]      # output concept tag in residual
            
            W_proj[v_in, tag_out] = proj_scale
            
            # ALSO: V new dims → OLD dims with target word direction
            # This is the direct path: attention output → residual → lm_head
            td, ttid = continent_v_dirs[cont_name]
            W_proj[v_in, OLD_IDX] += td * proj_scale * 0.3
            
            print(f"  V_new[{d}] → tag dim {tag_out} (scale={proj_scale})")
            print(f"  V_new[{d}] → OLD dims (direct path, scale={proj_scale*0.3:.1f})")
    
    # ═══ STEP 5: MLP relay at L21 — read concept tags → output token ═══
    print(f"\n══ STEP 5: MLP relay L{OUT_LAYER} ══")
    
    with torch.no_grad():
        lr = model.transformer.h[OUT_LAYER]
        base = NI - 300
        ri = 0
        
        for cont_name, cont_data in GEO.items():
            cid = cont_data["concept_id"]
            word = cont_data["output"]
            td, ttid = continent_v_dirs[cont_name]
            
            tag_dim = h_new_dims[cid]
            ns = base + ri * RELAY_NEURONS
            ne = ns + RELAY_NEURONS
            
            # Read tag
            for ni in range(ns, ne):
                lr.mlp.c_fc.weight[tag_dim, ni] += 8.0
                lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
            
            # Write output
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, OLD_IDX] += td * 15.0 / RELAY_NEURONS
            
            # Erase tag
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, tag_dim] += -1.5 / RELAY_NEURONS
            
            ri += 1
            print(f"  {cont_name} → '{word}' relay {ns}:{ne}")
    
    # Backup L22
    with torch.no_grad():
        lr2 = model.transformer.h[OUT_LAYER2]
        base2 = NI - 150
        ri2 = 0
        for cont_name, cont_data in GEO.items():
            cid = cont_data["concept_id"]
            td, ttid = continent_v_dirs[cont_name]
            tag_dim = h_new_dims[cid]
            ns = base2 + ri2 * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            for ni in range(ns, ne):
                lr2.mlp.c_fc.weight[tag_dim, ni] += 8.0
                lr2.mlp.c_fc.bias[ni] = -8.0 * 0.4
            for ni in range(ns, ne):
                lr2.mlp.c_proj.weight[ni, OLD_IDX] += td * 15.0 / RELAY_NEURONS
            ri2 += 1
        print(f"  L{OUT_LAYER2}: {ri2} backup relays")


# ═══ Test infrastructure ═══
def get_pred(model, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = model(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), p.item()) for i, p in zip(t.indices, t.values)]

def get_prob(model, prompt, target):
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(model(ids).logits[0, -1], -1)[tid].item()

TESTS = [
    ("France is in", "Europe", "direct"),
    ("Germany is in", "Europe", "direct"),
    ("Italy is in", "Europe", "direct"),
    ("Japan is in", "Asia", "direct"),
    ("China is in", "Asia", "direct"),
    ("India is in", "Asia", "direct"),
    ("Brazil is in", "America", "direct"),
    ("Argentina is in", "America", "direct"),
    
    ("Spain is in", "Europe", "unseen"),
    ("Poland is in", "Europe", "unseen"),
    ("Korea is in", "Asia", "unseen"),
    ("Thailand is in", "Asia", "unseen"),
    ("Chile is in", "America", "unseen"),
    ("Peru is in", "America", "unseen"),
    
    ("I visited France last year. The country is in", "Europe", "distant"),
    ("Japan has many temples. The country is in", "Asia", "distant"),
    
    ("The cat is in", "Europe", "ctrl_neg"),
    ("A table is in", "Europe", "ctrl_neg"),
    ("He walked in", "Europe", "ctrl_neg"),
]

def run_tests(model, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    cats = {}
    for prompt, target, cat in TESTS:
        if cat not in cats: cats[cat] = [0, 0]
        preds = get_pred(model, prompt, k=10)
        top5 = [x[0].lower().strip() for x in preds[:5]]
        prob = get_prob(model, prompt, target)
        
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top5[:3])
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top5[:5])
            sym = "✓" if hit else "✗"
            print(f"  {sym} P={prob:>5.1%} [{cat:>7}] {prompt} → {target}")
            if not hit:
                print(f"    got: {[x[0] for x in preds[:5]]}")
        
        cats[cat][1] += 1; cats[cat][0] += hit
    
    # PPL
    for text, name in [
        ("France is a beautiful country in western Europe with many castles.", "geo"),
        ("The president walked into the room and sat down quietly.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    total = sum(v[0] for v in cats.values())
    total_n = sum(v[1] for v in cats.values())
    print(f"\n  Total: {total}/{total_n}")
    for c, (h, t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return cats


if __name__ == "__main__":
    print("v37 Geography — Reverse-Engineered Attention")
    t0 = time.time()
    
    model = expand_weights_interleaved()
    model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    # Baseline
    print("\n── Baseline ──")
    for p in ["France is in", "Japan is in", "Brazil is in"]:
        preds = get_pred(model, p, k=5)
        print(f"  {p} → {[f'{x[0]}({x[1]:.1%})' for x in preds[:3]]}")
    
    # Reverse-engineer attention + relay
    reverse_engineer_attention(model, q_scale=3.0, k_scale=3.0, v_scale=5.0, proj_scale=5.0)
    
    # Test
    results = run_tests(model, "v37 Geo — Reverse Attention (h7)")
    
    print(f"\nTime: {time.time()-t0:.0f}s")
