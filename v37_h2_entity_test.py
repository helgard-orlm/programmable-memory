"""
v37 Entity Test via Head 2 (Fisher=2.34, best entity separator)

Same entity knowledge as v35k but written through h2 instead of h7.
If h2 works better → it's the correct head for entities.
"""
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, tok,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD, NI,
    OLD_IDX, NEW_IDX, RELAY_NEURONS,
    ENTITIES, CATEGORIES, CONCEPTS
)

HEAD_IDX = 2    # best entity separator
TAG_LAYER = 15
OUT_LAYER = 21
OUT_LAYER2 = 22


def capture_head_output(model, prompts, layer_idx, head_idx):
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


def fill_entities(model, write_scale=5.0, erase_scale=-1.0):
    """Write entity knowledge via head 2."""
    h_new_dims = [HEAD_IDX * NEW_HEAD_DIM + OLD_HEAD_DIM + d for d in range(NEW_PER_HEAD)]
    print(f"  Head {HEAD_IDX} new dims: {h_new_dims}")
    
    entity_prompts = {
        "cat": ["A cat has", "The cat chased a ball. The animal has",
                "I saw a cat yesterday. The animal is", "The cat is here. It has"],
        "dog": ["A dog has", "The dog ran across the field. The animal has",
                "My dog loves fetch. The animal has", "I have a dog. It has"],
        "fish": ["A fish has", "The fish swam through coral. The creature has",
                 "I caught a fish. The animal has", "The fish is in the tank. It has"],
        "parrot": ["A parrot can", "The parrot flew away. The bird can",
                   "I saw a parrot. The bird has", "A parrot was singing. It can"],
    }
    ctrl_prompts = ["The president has", "A table has", "She walked into the room and",
                    "The weather is", "He said the problem was"]
    
    print(f"\n══ PHASE A: L{TAG_LAYER} c_proj — head {HEAD_IDX} → entity tags ══")
    
    ent_outs = {}
    for ename, prompts in entity_prompts.items():
        outs = capture_head_output(model, prompts, TAG_LAYER, HEAD_IDX)
        if outs: ent_outs[ename] = outs
    
    ctrl_outs = capture_head_output(model, ctrl_prompts, TAG_LAYER, HEAD_IDX)
    ctrl_mean = torch.stack(ctrl_outs).mean(0)
    
    layer = model.transformer.h[TAG_LAYER]
    W_proj = layer.attn.c_proj.weight
    h_in_start = HEAD_IDX * NEW_HEAD_DIM
    
    with torch.no_grad():
        for ename, outs in ent_outs.items():
            ent_mean = torch.stack(outs).mean(0)
            diff = ent_mean - ctrl_mean
            diff_old = diff[:OLD_HEAD_DIM]
            diff_dir = diff_old / (diff_old.norm() + 1e-8)
            
            cat_name = ENTITIES[ename]
            cid = CONCEPTS[cat_name]
            target_dim = h_new_dims[cid]
            
            W_proj[h_in_start:h_in_start+OLD_HEAD_DIM, target_dim] = diff_dir * write_scale
            print(f"  {ename} → {cat_name}[{cid}] → dim {target_dim}")
    
    # PHASE B: L21 MLP relay
    print(f"\n══ PHASE B: L{OUT_LAYER} MLP — read + output ══")
    with torch.no_grad():
        lr = model.transformer.h[OUT_LAYER]
        base = NI - 300
        ri = 0
        
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                cid = CONCEPTS[cat]
                ttid = tok.encode(" " + word, add_special_tokens=False)
                if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                ttid = ttid[0]
                te = model.lm_head.weight[ttid, OLD_IDX].clone()
                td = te / (te.norm() + 1e-8)
                
                tag_dim = h_new_dims[cid]
                ns = base + ri * RELAY_NEURONS
                ne = ns + RELAY_NEURONS
                
                for ni in range(ns, ne):
                    lr.mlp.c_fc.weight[tag_dim, ni] += 8.0
                    lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
                for ni in range(ns, ne):
                    lr.mlp.c_proj.weight[ni, OLD_IDX] += td * 12.0 / RELAY_NEURONS
                for ni in range(ns, ne):
                    lr.mlp.c_proj.weight[ni, tag_dim] += erase_scale / RELAY_NEURONS
                ri += 1
        print(f"  {ri} relays")
    
    # Backup L22
    with torch.no_grad():
        lr2 = model.transformer.h[OUT_LAYER2]
        base2 = NI - 150
        ri2 = 0
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                cid = CONCEPTS[cat]
                ttid = tok.encode(" " + word, add_special_tokens=False)
                if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                ttid = ttid[0]
                te = model.lm_head.weight[ttid, OLD_IDX].clone()
                td = te / (te.norm() + 1e-8)
                tag_dim = h_new_dims[cid]
                ns = base2 + ri2 * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                for ni in range(ns, ne):
                    lr2.mlp.c_fc.weight[tag_dim, ni] += 8.0
                    lr2.mlp.c_fc.bias[ni] = -8.0 * 0.4
                for ni in range(ns, ne):
                    lr2.mlp.c_proj.weight[ni, OLD_IDX] += td * 12.0 / RELAY_NEURONS
                ri2 += 1
        print(f"  L{OUT_LAYER2}: {ri2} backup relays")


# Tests — same as v35k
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


def run_tests(model, label):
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
    for c, (h, t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return total


if __name__ == "__main__":
    print("v37 Entity Test — Head 2 vs Head 7")
    t0 = time.time()
    
    # Test head 2
    model = expand_weights_interleaved()
    model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    fill_entities(model, write_scale=5.0, erase_scale=-1.0)
    score_h2 = run_tests(model, "Head 2 (Fisher=2.34)")
    del model
    
    # Test head 7 for comparison
    print("\n\n" + "▓" * 60)
    HEAD_IDX = 7
    model2 = expand_weights_interleaved()
    model2.eval()
    fill_entities(model2, write_scale=5.0, erase_scale=-1.0)
    score_h7 = run_tests(model2, "Head 7 (original entity tracker)")
    del model2
    
    print(f"\n{'='*60}")
    print(f"  COMPARISON: Head 2 = {score_h2}/16, Head 7 = {score_h7}/16")
    print(f"{'='*60}")
    print(f"\nTime: {time.time()-t0:.0f}s")
