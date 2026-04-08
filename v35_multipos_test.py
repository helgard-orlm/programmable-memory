"""
v35 Level 1 — Multi-Position Tests

Tests whether cross-dim attention transfers tags when entity is FAR
from the prediction point (not just adjacent like "A cat has").

Three test categories:
1. Distant entity: "The cat chased a ball. The animal has"
2. Multi-entity: "A cat and a dog both have"  
3. Multi-sentence: "Cats are mammals. Dogs are mammals. Both have"

Runs all 3 modes (none, shuffle, crossdim selective) and compares.
"""
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, insert_knowledge, setup_crossdim_attention,
    setup_head_shuffle, get_pred, get_prob, tok,
    ENTITIES, CATEGORIES, CONCEPTS, OD, ND, GENERIC_CTRLS
)

# ════════════════════════════════════════
# MULTI-POSITION TEST PROMPTS
# ════════════════════════════════════════

MULTI_POS_TESTS = {
    "distant_entity": {
        "desc": "Entity far from prediction point",
        "tests": [
            # entity "cat" is 5+ tokens away from "has"
            ("The cat chased a ball. The animal has", "fur", "cat→mammal→fur"),
            ("The dog ran across the field. The animal has", "fur", "dog→mammal→fur"),
            ("A parrot was sitting on a branch. The creature has", "feathers", "parrot→bird→feathers"),
            ("The fish swam through the coral. The creature has", "scales", "fish→cold_blooded→scales"),
            # Longer distance
            ("I saw a cat yesterday. It was sleeping on the windowsill. The animal is", "warm", "cat→mammal→warm"),
            ("My dog loves to play fetch. He always brings the ball back. The animal has", "fur", "dog→mammal→fur"),
        ]
    },
    "multi_entity": {
        "desc": "Multiple entities — check which one dominates or if both work",
        "tests": [
            ("A cat and a dog both have", "fur", "cat+dog→mammal→fur"),
            ("A cat and a parrot both have", None, "cat=fur, parrot=feathers, conflict"),
            ("A cat and a fish. The cat has", "fur", "cat→mammal→fur (fish distractor)"),
            ("A dog and a parrot. The dog has", "fur", "dog→mammal→fur (parrot distractor)"),
        ]
    },
    "multi_sentence": {
        "desc": "Knowledge from multiple sentences",
        "tests": [
            ("Cats are mammals. A mammal has", "fur", "direct: mammal→fur"),
            ("Dogs are mammals. A dog has", "fur", "dog→mammal→fur"),
            ("Parrots are birds. A parrot can", "fly", "parrot→bird→fly"),
            ("The cat is special. It has", "fur", "cat→mammal→fur via pronoun"),
        ]
    },
    "referential": {
        "desc": "Pronoun/referential resolution", 
        "tests": [
            ("The cat is here. It has", "fur", "cat→it→fur"),
            ("I have a dog. It has", "fur", "dog→it→fur"),
            ("There is a parrot. It can", "fly", "parrot→it→fly"),
        ]
    }
}


def run_multipos_tests(model, label):
    print(f"\n{'='*70}")
    print(f"  MULTI-POSITION TESTS: {label}")
    print(f"{'='*70}")
    
    results = {}
    total_hit = 0
    total_tests = 0
    
    for cat_name, cat_data in MULTI_POS_TESTS.items():
        print(f"\n── {cat_data['desc']} ──")
        cat_hits = 0
        cat_total = 0
        
        for prompt, target, chain in cat_data["tests"]:
            preds = get_pred(model, prompt, k=5)
            top3_words = [x[0].lower().strip() for x in preds[:3]]
            top5_words = [x[0].lower().strip() for x in preds[:5]]
            
            if target is None:
                # Conflict test — just report
                print(f"    ? [{chain:>40}] {prompt}")
                print(f"      top5: {preds[:5]}")
                continue
            
            hit3 = any(target.lower() in w for w in top3_words)
            hit5 = any(target.lower() in w for w in top5_words)
            prob = get_prob(model, prompt, target)
            
            cat_total += 1
            cat_hits += hit3
            total_tests += 1
            total_hit += hit3
            
            marker = "✓" if hit3 else ("~" if hit5 else "✗")
            print(f"    {marker} P={prob:>5.1%} [{chain:>40}] {prompt}")
            if not hit3:
                print(f"      got: {preds[:5]}")
        
        results[cat_name] = {"hits": cat_hits, "total": cat_total}
        if cat_total > 0:
            print(f"    Score: {cat_hits}/{cat_total}")
    
    print(f"\n  ╔══════════════════════════════════════════╗")
    print(f"  ║  {label:^40} ║")
    print(f"  ║  Multi-position total: {total_hit:>2}/{total_tests:<2}              ║")
    for cat_name, r in results.items():
        if r["total"] > 0:
            print(f"  ║  {cat_name:>20}: {r['hits']:>2}/{r['total']:<2}              ║")
    print(f"  ╚══════════════════════════════════════════╝")
    
    return results, total_hit, total_tests


def run_standard_tests(model, label):
    """Quick standard tests (direct + two-hop + PPL) for comparison."""
    print(f"\n── Standard tests ({label}) ──")
    
    # Two-hop (the key metric)
    twohop = []
    for entity, cat in ENTITIES.items():
        if cat in CATEGORIES:
            for verb, word in CATEGORIES[cat].items():
                prompt = f"A {entity} {verb}"
                chain = f"{entity}→{cat}→{word}"
                twohop.append((prompt, word, chain))
    
    n_t = 0
    for prompt, target, chain in twohop:
        preds = get_pred(model, prompt, k=3)
        hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
        n_t += hit
    
    # PPL
    test_ent = "The cat sat on the mat. She looked out the window at the birds flying by."
    ids = tok.encode(test_ent, return_tensors="pt")
    with torch.no_grad(): loss = model(ids, labels=ids).loss
    ppl_ent = torch.exp(loss).item()
    
    test_neut = "The president walked into the room and sat down. He opened his laptop and started typing."
    ids = tok.encode(test_neut, return_tensors="pt")
    with torch.no_grad(): loss = model(ids, labels=ids).loss
    ppl_neut = torch.exp(loss).item()
    
    print(f"    Two-hop: {n_t}/{len(twohop)}  PPL(ent)={ppl_ent:.1f}  PPL(neut)={ppl_neut:.1f}")
    return n_t, len(twohop), ppl_ent, ppl_neut


# ════════════════════════════════════════
# MAIN: Compare all 3 modes
# ════════════════════════════════════════

if __name__ == "__main__":
    modes = ["none", "crossdim", "shuffle"]
    if len(sys.argv) > 1:
        modes = sys.argv[1:]
    
    attn_layers = [18, 19, 20, 21]
    all_results = {}
    
    for mode in modes:
        print(f"\n\n{'#'*70}")
        print(f"#  MODE: {mode.upper()}")
        print(f"{'#'*70}")
        
        t0 = time.time()
        model = load_model(); model.eval()
        print(f"Model loaded ({time.time()-t0:.1f}s)")
        
        insert_knowledge(model)
        
        if mode == "crossdim":
            setup_crossdim_attention(model, attn_layers, alpha=3.0, gamma=1.5, selective=True)
        elif mode == "shuffle":
            setup_head_shuffle(model, attn_layers)
        elif mode == "none":
            print("\n── No attention modification (baseline) ──")
        
        # Standard tests
        std_twohop, std_total, ppl_ent, ppl_neut = run_standard_tests(model, mode)
        
        # Multi-position tests
        mp_results, mp_hits, mp_total = run_multipos_tests(model, mode)
        
        all_results[mode] = {
            "std_twohop": std_twohop, "std_total": std_total,
            "ppl_ent": ppl_ent, "ppl_neut": ppl_neut,
            "mp_hits": mp_hits, "mp_total": mp_total,
            "mp_detail": mp_results
        }
        
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # ════════════════════════════════════════
    # COMPARISON TABLE
    # ════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print(f"  COMPARISON TABLE")
    print(f"{'='*70}")
    print(f"{'Mode':>12} | {'TwoHop':>8} | {'MultiPos':>8} | {'PPL(ent)':>10} | {'PPL(neut)':>10}")
    print(f"{'-'*12}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}")
    for mode, r in all_results.items():
        print(f"{mode:>12} | {r['std_twohop']:>2}/{r['std_total']:<2}    | {r['mp_hits']:>2}/{r['mp_total']:<2}    | {r['ppl_ent']:>10.1f} | {r['ppl_neut']:>10.1f}")
    
    print(f"\n  Detail by category:")
    cats = list(next(iter(all_results.values()))["mp_detail"].keys())
    for cat in cats:
        total = next(iter(all_results.values()))["mp_detail"][cat]["total"]
        if total == 0: continue
        line = f"  {cat:>20}:"
        for mode in modes:
            h = all_results[mode]["mp_detail"][cat]["hits"]
            line += f"  {mode}={h}/{total}"
        print(line)
    
    # Verdict
    print(f"\n  VERDICT:")
    if len(all_results) >= 2:
        best_mode = max(all_results, key=lambda m: all_results[m]["mp_hits"])
        worst_mode = min(all_results, key=lambda m: all_results[m]["mp_hits"])
        if all_results[best_mode]["mp_hits"] > all_results[worst_mode]["mp_hits"]:
            diff = all_results[best_mode]["mp_hits"] - all_results[worst_mode]["mp_hits"]
            print(f"  → {best_mode} wins multi-position by +{diff} tests")
        else:
            print(f"  → All modes equal on multi-position tests")
