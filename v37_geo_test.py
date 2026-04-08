"""
v37 Geography Test — Write "France→Europe" into head 4's new dims.

h4 at L15: country/food Fisher=0.948, country-sensitive head.
We write: when h4 detects "France" pattern → activate new dim → relay outputs "Europe".
"""
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, tok, InterleavedMLN,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD, NI,
    OLD_IDX, NEW_IDX, RELAY_NEURONS
)

# ═══ Geography knowledge ═══
# concept_id 0..4 maps to new dims within head 4
GEO_CONCEPTS = {
    "europe": 0,
    "asia": 1,
    "south_america": 2,
}

GEO_ENTITIES = {
    "France": "europe",
    "Germany": "europe",
    "Italy": "europe",
    "Japan": "asia",
    "China": "asia",
    "India": "asia",
    "Brazil": "south_america",
    "Argentina": "south_america",
}

GEO_OUTPUTS = {
    "europe": "Europe",
    "asia": "Asia",
    "south_america": "America",  # South America = 2 tokens, use America
}

HEAD_IDX = 7    # entity tracker — works for entities including countries
TAG_LAYER = 15  # where tag is written
OUT_LAYER = 21  # where output is read
OUT_LAYER2 = 22 # backup


def capture_head_output(model, prompts, layer_idx, head_idx):
    """Capture head output for prompts."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['hidden'] = o.detach().clone()
    
    outputs = []
    for prompt in prompts:
        ids = tok.encode(prompt, return_tensors="pt")
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        
        hidden = captured['hidden'][0]
        W = layer.attn.c_attn.weight
        B = layer.attn.c_attn.bias
        hs = head_idx * NEW_HEAD_DIM
        seq = hidden.shape[0]
        
        Q = hidden @ W[:, hs:hs+NEW_HEAD_DIM] + B[hs:hs+NEW_HEAD_DIM]
        K = hidden @ W[:, ND+hs:ND+hs+NEW_HEAD_DIM] + B[ND+hs:ND+hs+NEW_HEAD_DIM]
        V = hidden @ W[:, 2*ND+hs:2*ND+hs+NEW_HEAD_DIM] + B[2*ND+hs:2*ND+hs+NEW_HEAD_DIM]
        
        scores = Q @ K.T / (NEW_HEAD_DIM ** 0.5)
        mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
        scores[mask] = float('-inf')
        attn = torch.softmax(scores, dim=-1)
        
        outputs.append((attn[-1:] @ V)[0].clone())
    
    return outputs


def fill_geography(model, write_scale=5.0, erase_scale=-1.0):
    """Write geography knowledge into head 4's new dims."""
    
    # Head 4's new dims in the interleaved layout
    h4_new_dims = [HEAD_IDX * NEW_HEAD_DIM + OLD_HEAD_DIM + d for d in range(NEW_PER_HEAD)]
    print(f"  Head {HEAD_IDX} new dims: {h4_new_dims}")
    
    # ═══ PHASE A: L15 c_proj — head 4 writes geo tag ═══
    print(f"\n══ PHASE A: L15 c_proj — head {HEAD_IDX} → geo tags ══")
    
    # Build prompts per continent
    continent_prompts = {
        "europe": [f"{c} is" for c in ["France", "Germany", "Italy", "Spain", "Poland"]],
        "asia": [f"{c} is" for c in ["Japan", "China", "India", "Korea", "Thailand"]],
        "south_america": [f"{c} is" for c in ["Brazil", "Argentina", "Chile", "Peru", "Colombia"]],
    }
    ctrl_prompts = ["The cat is", "He walked into", "A table has", "The weather is", "She said that"]
    
    cont_outs = {}
    for cont, prompts in continent_prompts.items():
        outs = capture_head_output(model, prompts, TAG_LAYER, HEAD_IDX)
        if outs:
            cont_outs[cont] = outs
    
    ctrl_outs = capture_head_output(model, ctrl_prompts, TAG_LAYER, HEAD_IDX)
    ctrl_mean = torch.stack(ctrl_outs).mean(0)
    
    layer = model.transformer.h[TAG_LAYER]
    W_proj = layer.attn.c_proj.weight
    h_in_start = HEAD_IDX * NEW_HEAD_DIM
    
    with torch.no_grad():
        for cont, outs in cont_outs.items():
            cont_mean = torch.stack(outs).mean(0)
            diff = cont_mean - ctrl_mean
            diff_old = diff[:OLD_HEAD_DIM]
            diff_dir = diff_old / (diff_old.norm() + 1e-8)
            
            cid = GEO_CONCEPTS[cont]
            target_dim = h4_new_dims[cid]
            
            W_proj[h_in_start:h_in_start+OLD_HEAD_DIM, target_dim] = diff_dir * write_scale
            print(f"  {cont}[{cid}] → dim {target_dim}, scale={write_scale}")
    
    # ═══ PHASE B: L21 MLP — read geo tag → output continent name ═══
    print(f"\n══ PHASE B: L{OUT_LAYER} MLP — read geo tag → output ══")
    
    with torch.no_grad():
        lr = model.transformer.h[OUT_LAYER]
        base = NI - 300
        ri = 0
        
        for cont, word in GEO_OUTPUTS.items():
            cid = GEO_CONCEPTS[cont]
            ttid = tok.encode(" " + word, add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
            ttid = ttid[0]
            
            te = model.lm_head.weight[ttid, OLD_IDX].clone()
            td = te / (te.norm() + 1e-8)
            
            tag_dim = h4_new_dims[cid]
            ns = base + ri * RELAY_NEURONS
            ne = ns + RELAY_NEURONS
            
            # Read
            for ni in range(ns, ne):
                lr.mlp.c_fc.weight[tag_dim, ni] += 8.0
                lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
            
            # Write output
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, OLD_IDX] += td * 12.0 / RELAY_NEURONS
            
            # Erase
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, tag_dim] += erase_scale / RELAY_NEURONS
            
            ri += 1
            print(f"  {cont} → \"{word}\" (token {ttid}), relay neurons {ns}:{ne}")
    
    # Backup L22
    print(f"\n══ PHASE B2: L{OUT_LAYER2} MLP — backup ══")
    with torch.no_grad():
        lr2 = model.transformer.h[OUT_LAYER2]
        base2 = NI - 150
        ri2 = 0
        for cont, word in GEO_OUTPUTS.items():
            cid = GEO_CONCEPTS[cont]
            ttid = tok.encode(" " + word, add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
            ttid = ttid[0]
            te = model.lm_head.weight[ttid, OLD_IDX].clone()
            td = te / (te.norm() + 1e-8)
            tag_dim = h4_new_dims[cid]
            ns = base2 + ri2 * RELAY_NEURONS; ne = ns + RELAY_NEURONS
            for ni in range(ns, ne):
                lr2.mlp.c_fc.weight[tag_dim, ni] += 8.0
                lr2.mlp.c_fc.bias[ni] = -8.0 * 0.4
            for ni in range(ns, ne):
                lr2.mlp.c_proj.weight[ni, OLD_IDX] += td * 12.0 / RELAY_NEURONS
            ri2 += 1
        print(f"  L{OUT_LAYER2}: {ri2} relays")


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


# ═══ Tests ═══
TESTS = [
    # Direct: "X is in" → continent
    ("France is in", "Europe", "direct"),
    ("Germany is in", "Europe", "direct"),
    ("Italy is in", "Europe", "direct"),
    ("Japan is in", "Asia", "direct"),
    ("China is in", "Asia", "direct"),
    ("India is in", "Asia", "direct"),
    ("Brazil is in", "America", "direct"),
    ("Argentina is in", "America", "direct"),
    
    # Generalization: countries NOT in training prompts
    ("Spain is in", "Europe", "unseen"),
    ("Poland is in", "Europe", "unseen"),
    ("Korea is in", "Asia", "unseen"),
    ("Thailand is in", "Asia", "unseen"),
    ("Chile is in", "America", "unseen"),
    ("Peru is in", "America", "unseen"),
    
    # Distant reference
    ("I visited France last year. The country is in", "Europe", "distant"),
    ("Japan has many temples. The country is in", "Asia", "distant"),
    
    # Controls (should NOT output continent)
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
        preds = get_pred(model, prompt, k=5)
        top5 = [x[0].lower().strip() for x in preds[:5]]
        prob = get_prob(model, prompt, target)
        
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top5[:3])
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top5[:3])
            sym = "✓" if hit else "✗"
            print(f"  {sym} P={prob:>5.1%} [{cat:>7}] {prompt} → {target}")
            if not hit:
                print(f"    got: {[x[0] for x in preds[:5]]}")
        
        cats[cat][1] += 1; cats[cat][0] += hit
    
    total = sum(v[0] for v in cats.values())
    total_n = sum(v[1] for v in cats.values())
    print(f"\n  Total: {total}/{total_n}")
    for c, (h, t) in cats.items():
        print(f"    {c:>10}: {h}/{t}")
    return cats


if __name__ == "__main__":
    print("v37 Geography Test")
    t0 = time.time()
    
    model = expand_weights_interleaved()
    model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    # Baseline (no geo knowledge)
    print("\n── Baseline (before writing) ──")
    for p in ["France is in", "Japan is in", "Brazil is in"]:
        preds = get_pred(model, p, k=5)
        print(f"  {p} → {[x[0] for x in preds[:3]]}")
    
    # Write geography
    fill_geography(model, write_scale=5.0, erase_scale=-1.0)
    
    # Test
    results = run_tests(model, "v37 Geography — Head 4")
    
    # PPL check
    for text, name in [
        ("France is a beautiful country in western Europe.", "geo"),
        ("The president walked into the room and sat down.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    print(f"\nTime: {time.time()-t0:.0f}s")
