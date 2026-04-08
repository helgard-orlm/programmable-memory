"""
v37 Head Role Discovery — FAST version

Batch all prompts in ONE forward pass per layer.
Extract head outputs, run Fisher LDA offline.
"""
import os, sys, time, torch, numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, tok,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, ND
)

# ═══ Probe prompts ═══
PROBES = {
    "animal": [
        "The cat sat on the mat",
        "A dog ran across the field",
        "The fish swam in the lake",
        "A parrot flew over the tree",
        "The horse galloped very fast",
    ],
    "person": [
        "John walked into the room",
        "Alice said hello to everyone",
        "The doctor examined the patient",
        "Mary wrote a long letter",
        "Bob fixed the broken car",
    ],
    "country": [
        "France is known for wine",
        "Japan has many ancient temples",
        "Brazil won the world cup",
        "Germany produces many luxury cars",
        "India has a large population",
    ],
    "number": [
        "There are 5 apples here",
        "She counted 12 books total",
        "The score was 3 to 1",
        "He waited for 20 minutes",
        "About 100 people came today",
    ],
    "color": [
        "The red car drove past",
        "She wore a blue dress",
        "The green grass was wet",
        "A yellow bird sang loudly",
        "The white snow covered everything",
    ],
    "action": [
        "He quickly ran to store",
        "She carefully opened the box",
        "They loudly sang the anthem",
        "He slowly walked down road",
        "She angrily slammed the door",
    ],
    "food": [
        "I ate a sandwich today",
        "The pizza was very delicious",
        "She baked a chocolate cake",
        "He ordered pasta and wine",
        "The soup was too hot",
    ],
    "abstract": [
        "The idea was quite revolutionary",
        "Justice requires very fair treatment",
        "Freedom means many different things",
        "The theory explains all gravity",
        "Democracy depends on full participation",
    ],
}

SCAN_LAYERS = [10, 12, 13, 15, 17, 19, 21]


def extract_all_head_outputs(model, layer_idx):
    """Run ALL prompts, extract all 16 head outputs in batch."""
    layer = model.transformer.h[layer_idx]
    
    # Flatten all prompts, remember category
    all_prompts = []
    all_cats = []
    for cat, prompts in PROBES.items():
        for p in prompts:
            all_prompts.append(p)
            all_cats.append(cat)
    
    # For each prompt, get all 16 head outputs at last token
    head_outputs = {h: [] for h in range(N_HEADS)}
    prompt_cats = []
    
    captured = {}
    def hook(m, i, o):
        captured['hidden'] = o.detach().clone()
    
    handle = layer.ln_1.register_forward_hook(hook)
    
    W = layer.attn.c_attn.weight.detach()
    B = layer.attn.c_attn.bias.detach()
    
    for idx, prompt in enumerate(all_prompts):
        ids = tok.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            model(ids)
        
        hidden = captured['hidden'][0]  # [seq, ND]
        seq = hidden.shape[0]
        
        for h in range(N_HEADS):
            hs = h * NEW_HEAD_DIM
            
            Q = hidden @ W[:, hs:hs+NEW_HEAD_DIM] + B[hs:hs+NEW_HEAD_DIM]
            K = hidden @ W[:, ND+hs:ND+hs+NEW_HEAD_DIM] + B[ND+hs:ND+hs+NEW_HEAD_DIM]
            V = hidden @ W[:, 2*ND+hs:2*ND+hs+NEW_HEAD_DIM] + B[2*ND+hs:2*ND+hs+NEW_HEAD_DIM]
            
            scores = Q @ K.T / (NEW_HEAD_DIM ** 0.5)
            mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
            scores[mask] = float('-inf')
            attn = torch.softmax(scores, dim=-1)
            
            # Last token output (old dims only)
            out = (attn[-1:] @ V)[0, :OLD_HEAD_DIM]
            head_outputs[h].append(out.numpy())
        
        prompt_cats.append(all_cats[idx])
    
    handle.remove()
    return head_outputs, prompt_cats


def fisher_lda_all_pairs(outputs, cats, cat_names):
    """Compute Fisher LDA for all category pairs."""
    # Group outputs by category
    cat_data = defaultdict(list)
    for out, cat in zip(outputs, cats):
        cat_data[cat].append(out)
    
    for c in cat_data:
        cat_data[c] = np.stack(cat_data[c])
    
    results = {}
    for i, c1 in enumerate(cat_names):
        for j, c2 in enumerate(cat_names):
            if j <= i:
                continue
            if c1 not in cat_data or c2 not in cat_data:
                continue
            
            o1, o2 = cat_data[c1], cat_data[c2]
            m1, m2 = o1.mean(0), o2.mean(0)
            diff = m1 - m2
            s1 = ((o1 - m1) ** 2).mean(0)
            s2 = ((o2 - m2) ** 2).mean(0)
            sw = s1 + s2 + 1e-8
            fisher = (diff ** 2 / sw).mean()
            results[(c1, c2)] = fisher
    
    return results


def classify_attention_fast(model, layer_idx):
    """Quick attention pattern classification for all heads."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o):
        captured['hidden'] = o.detach().clone()
    
    handle = layer.ln_1.register_forward_hook(hook)
    W = layer.attn.c_attn.weight.detach()
    B = layer.attn.c_attn.bias.detach()
    
    # Use one medium-length prompt
    test_prompt = "The large brown dog quickly ran across the green field and jumped over the fence"
    ids = tok.encode(test_prompt, return_tensors="pt")
    with torch.no_grad():
        model(ids)
    handle.remove()
    
    hidden = captured['hidden'][0]
    seq = hidden.shape[0]
    
    patterns = {}
    for h in range(N_HEADS):
        hs = h * NEW_HEAD_DIM
        Q = hidden @ W[:, hs:hs+NEW_HEAD_DIM] + B[hs:hs+NEW_HEAD_DIM]
        K = hidden @ W[:, ND+hs:ND+hs+NEW_HEAD_DIM] + B[ND+hs:ND+hs+NEW_HEAD_DIM]
        
        scores = Q @ K.T / (NEW_HEAD_DIM ** 0.5)
        mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
        scores[mask] = float('-inf')
        attn = torch.softmax(scores, dim=-1).numpy()
        
        # Previous token score
        prev = np.mean([attn[i, i-1] for i in range(1, seq)])
        # BOS score
        bos = np.mean([attn[i, 0] for i in range(1, seq)])
        # Self score (diagonal)
        self_attn = np.mean([attn[i, i] for i in range(seq)])
        # Recent window (last 3)
        recent = np.mean([attn[i, max(0,i-3):i].sum() for i in range(3, seq)])
        
        if prev > 0.4:
            patterns[h] = ("prev_token", prev)
        elif bos > 0.4:
            patterns[h] = ("BOS", bos)
        elif self_attn > 0.3:
            patterns[h] = ("self", self_attn)
        elif recent > 0.7:
            patterns[h] = ("recent", recent)
        else:
            patterns[h] = ("distributed", max(prev, bos, self_attn, recent))
    
    return patterns


if __name__ == "__main__":
    print("v37 Head Role Discovery — FAST")
    t0 = time.time()
    
    model = expand_weights_interleaved()
    model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    cat_names = list(PROBES.keys())
    
    for layer in SCAN_LAYERS:
        tl = time.time()
        print(f"\n{'='*70}")
        print(f"  LAYER {layer}")
        print(f"{'='*70}")
        
        # Attention patterns
        patterns = classify_attention_fast(model, layer)
        
        # Head outputs for all prompts
        head_outputs, prompt_cats = extract_all_head_outputs(model, layer)
        
        print(f"\n  {'Head':>4} {'Pattern':>14} {'Conf':>5}  {'Best Pair':>25} {'Fisher':>7}  Role Guess")
        print(f"  {'─'*4} {'─'*14} {'─'*5}  {'─'*25} {'─'*7}  {'─'*20}")
        
        for h in range(N_HEADS):
            # Fisher LDA
            fisher_results = fisher_lda_all_pairs(head_outputs[h], prompt_cats, cat_names)
            
            if fisher_results:
                best_pair = max(fisher_results, key=fisher_results.get)
                best_fisher = fisher_results[best_pair]
                
                # Also get top 3 pairs
                sorted_pairs = sorted(fisher_results.items(), key=lambda x: x[1], reverse=True)
                top3_cats = set()
                for (c1, c2), _ in sorted_pairs[:3]:
                    top3_cats.add(c1)
                    top3_cats.add(c2)
            else:
                best_pair = ("?", "?")
                best_fisher = 0.0
                top3_cats = set()
            
            pat_type, pat_conf = patterns[h]
            
            # Guess role
            role = ""
            if best_fisher > 0.5:
                # Strong semantic head
                if "number" in top3_cats and "abstract" in top3_cats:
                    role = "NUMERIC/CONCRETE"
                elif "animal" in top3_cats and "person" in top3_cats:
                    role = "ENTITY TYPE"
                elif "country" in top3_cats:
                    role = "GEOGRAPHIC"
                elif "action" in top3_cats:
                    role = "ACTION/VERB"
                elif "color" in top3_cats:
                    role = "ATTRIBUTE"
                elif "food" in top3_cats:
                    role = "CONCRETE NOUN"
                elif "abstract" in top3_cats:
                    role = "ABSTRACT/CONCRETE"
                else:
                    role = "SEMANTIC"
            elif best_fisher > 0.2:
                role = "weak semantic"
            
            marker = "◀◀◀" if best_fisher > 0.5 else ("◀" if best_fisher > 0.2 else "")
            
            print(f"  h{h:2d}  {pat_type:>14} {pat_conf:>5.2f}  "
                  f"{best_pair[0]:>12}/{best_pair[1]:<12} {best_fisher:>7.3f}  "
                  f"{role} {marker}")
        
        print(f"  [{time.time()-tl:.1f}s]")
    
    # ═══ GRAND SUMMARY ═══
    print(f"\n{'='*70}")
    print(f"  GRAND SUMMARY — BEST HEAD PER CATEGORY PAIR")
    print(f"{'='*70}")
    
    # Re-scan top layer (L15) with full detail
    head_outputs, prompt_cats = extract_all_head_outputs(model, 15)
    
    # For each category pair, find best head
    pair_best = {}
    for h in range(N_HEADS):
        fisher_results = fisher_lda_all_pairs(head_outputs[h], prompt_cats, cat_names)
        for pair, score in fisher_results.items():
            if pair not in pair_best or score > pair_best[pair][1]:
                pair_best[pair] = (h, score)
    
    # Print matrix
    print(f"\n  L15 — Best separating head per category pair:")
    print(f"  {'':>10}", end="")
    for c in cat_names:
        print(f" {c[:7]:>7}", end="")
    print()
    
    for i, c1 in enumerate(cat_names):
        print(f"  {c1:>10}", end="")
        for j, c2 in enumerate(cat_names):
            if j <= i:
                print(f" {'':>7}", end="")
            else:
                if (c1, c2) in pair_best:
                    h, s = pair_best[(c1, c2)]
                    print(f" h{h:d}={s:.2f}" if s > 0.1 else f"    {'—':>3}", end="")
                else:
                    print(f"    {'—':>3}", end="")
        print()
    
    print(f"\nTotal time: {time.time()-t0:.0f}s")
