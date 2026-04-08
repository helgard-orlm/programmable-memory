"""
v37 Head Role Discovery

Scan all 16 heads across key layers to find specializations.
Method: feed diverse prompts, analyze attention patterns.

For each head we check:
1. Attention pattern type (previous-token, induction, positional, etc.)
2. Semantic sensitivity (does it differentiate categories?)
3. Fisher LDA margin between category pairs
"""
import os, sys, time, torch, numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))

from v37_interleaved_zeropad import (
    expand_weights_interleaved, tok, InterleavedMLN,
    N_HEADS, NEW_HEAD_DIM, OLD_HEAD_DIM, NEW_PER_HEAD, ND, OD,
    OLD_IDX, NEW_IDX
)

# ═══ Diverse probe prompts by category ═══
PROBES = {
    "animal": [
        "The cat sat on the mat",
        "A dog ran across the field",
        "The fish swam in the lake",
        "A parrot flew over the tree",
        "The horse galloped fast",
    ],
    "person": [
        "John walked into the room",
        "Alice said hello to everyone",
        "The doctor examined the patient",
        "Mary wrote a letter today",
        "Bob fixed the broken car",
    ],
    "country": [
        "France is known for wine",
        "Japan has many temples",
        "Brazil won the world cup",
        "Germany produces many cars",
        "India has a large population",
    ],
    "number": [
        "There are 5 apples on the table",
        "She counted 12 books on the shelf",
        "The score was 3 to 1",
        "He waited for 20 minutes",
        "About 100 people attended",
    ],
    "color": [
        "The red car drove past",
        "She wore a blue dress",
        "The green grass was wet",
        "A yellow bird sang loudly",
        "The white snow covered everything",
    ],
    "action": [
        "He quickly ran to the store",
        "She carefully opened the box",
        "They loudly sang the anthem",
        "He slowly walked down the road",
        "She angrily slammed the door",
    ],
    "food": [
        "I ate a sandwich for lunch",
        "The pizza was delicious",
        "She baked a chocolate cake",
        "He ordered pasta and wine",
        "The soup was too hot",
    ],
    "abstract": [
        "The idea was revolutionary",
        "Justice requires fair treatment",
        "Freedom means different things",
        "The theory explains gravity",
        "Democracy depends on participation",
    ],
}

# Layers to scan — focus on mid-to-late where semantics live
SCAN_LAYERS = [12, 15, 19]


def get_attention_pattern(model, prompt, layer_idx, head_idx):
    """Get attention weights for a specific head."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook(m, i, o):
        captured['hidden'] = o.detach().clone()
    
    h = layer.ln_1.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        model(ids)
    h.remove()
    
    hidden = captured['hidden'][0]  # [seq, ND]
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    
    hs = head_idx * NEW_HEAD_DIM
    
    Q = hidden @ W[:, hs:hs+NEW_HEAD_DIM] + B[hs:hs+NEW_HEAD_DIM]
    K = hidden @ W[:, ND+hs:ND+hs+NEW_HEAD_DIM] + B[ND+hs:ND+hs+NEW_HEAD_DIM]
    
    seq = hidden.shape[0]
    scores = Q @ K.T / (NEW_HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    
    return attn, ids[0]


def classify_attention_type(attn):
    """Classify attention pattern type."""
    seq = attn.shape[0]
    if seq < 3:
        return "too_short", 0.0
    
    # Check: previous token (diagonal -1)
    prev_score = 0.0
    for i in range(1, seq):
        prev_score += attn[i, i-1].item()
    prev_score /= (seq - 1)
    
    # Check: first token (BOS attention)
    bos_score = 0.0
    for i in range(1, seq):
        bos_score += attn[i, 0].item()
    bos_score /= (seq - 1)
    
    # Check: positional (uniform decay)
    # Check: induction (look for repeated patterns)
    
    # Check: last few tokens concentration
    recent_score = 0.0
    window = min(3, seq - 1)
    for i in range(max(1, seq - 5), seq):
        for j in range(max(0, i - window), i):
            recent_score += attn[i, j].item()
    recent_score /= max(1, min(5, seq - 1))
    
    if prev_score > 0.5:
        return "previous_token", prev_score
    elif bos_score > 0.5:
        return "bos_attention", bos_score
    elif recent_score > 0.6:
        return "recent_window", recent_score
    else:
        return "distributed", max(prev_score, bos_score, recent_score)


def get_head_output_for_last_token(model, prompt, layer_idx, head_idx):
    """Get head output vector for last token position."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    
    def hook(m, i, o):
        captured['hidden'] = o.detach().clone()
    
    h = layer.ln_1.register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        model(ids)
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
    
    # Output for last token
    out = (attn[-1:] @ V)[0]  # [NEW_HEAD_DIM]
    return out[:OLD_HEAD_DIM]  # only old dims for comparison


def fisher_lda_multi(model, layer_idx, head_idx, categories):
    """Fisher LDA between multiple category pairs. Returns max margin."""
    cat_outputs = {}
    
    for cat_name, prompts in categories.items():
        outs = []
        for p in prompts:
            out = get_head_output_for_last_token(model, p, layer_idx, head_idx)
            outs.append(out)
        if outs:
            cat_outputs[cat_name] = torch.stack(outs)
    
    if len(cat_outputs) < 2:
        return 0.0, "none", "none"
    
    # Pairwise Fisher LDA — find best separating pair
    best_margin = 0.0
    best_pair = ("none", "none")
    
    cat_names = list(cat_outputs.keys())
    for i in range(len(cat_names)):
        for j in range(i+1, len(cat_names)):
            c1, c2 = cat_names[i], cat_names[j]
            o1, o2 = cat_outputs[c1], cat_outputs[c2]
            
            m1, m2 = o1.mean(0), o2.mean(0)
            diff = m1 - m2
            
            # Within-class scatter
            s1 = ((o1 - m1) ** 2).mean(0)
            s2 = ((o2 - m2) ** 2).mean(0)
            sw = s1 + s2 + 1e-8
            
            # Fisher criterion: (m1 - m2)^2 / (s1 + s2)
            fisher = (diff ** 2 / sw).mean().item()
            
            if fisher > best_margin:
                best_margin = fisher
                best_pair = (c1, c2)
    
    return best_margin, best_pair[0], best_pair[1]


def scan_heads(model):
    """Full scan of all heads."""
    print("\n" + "=" * 70)
    print("  HEAD ROLE DISCOVERY SCAN")
    print("=" * 70)
    
    results = {}
    
    for layer in SCAN_LAYERS:
        print(f"\n── Layer {layer} ──")
        
        for head in range(N_HEADS):
            # 1. Attention pattern classification
            attn_types = defaultdict(list)
            for cat, prompts in PROBES.items():
                for p in prompts[:2]:  # 2 per category to save time
                    attn, ids = get_attention_pattern(model, p, layer, head)
                    atype, conf = classify_attention_type(attn)
                    attn_types[atype].append(conf)
            
            # Most common type
            dominant = max(attn_types.items(), key=lambda x: len(x[1]))
            dom_type = dominant[0]
            dom_conf = np.mean(dominant[1])
            
            # 2. Fisher LDA — semantic discrimination
            margin, cat1, cat2 = fisher_lda_multi(model, layer, head, PROBES)
            
            results[(layer, head)] = {
                'attn_type': dom_type,
                'attn_conf': dom_conf,
                'fisher_margin': margin,
                'best_pair': (cat1, cat2),
            }
            
            # Only print interesting heads
            marker = ""
            if margin > 0.3:
                marker = " ◀ SEMANTIC"
            elif margin > 0.15:
                marker = " ◀ weak"
            
            print(f"  h{head:2d}: {dom_type:>16s} ({dom_conf:.2f})  "
                  f"Fisher={margin:.3f} [{cat1}/{cat2}]{marker}")
    
    # ═══ Summary: top semantic heads ═══
    print("\n" + "=" * 70)
    print("  TOP SEMANTIC HEADS (by Fisher LDA margin)")
    print("=" * 70)
    
    ranked = sorted(results.items(), key=lambda x: x[1]['fisher_margin'], reverse=True)
    for (layer, head), info in ranked[:20]:
        print(f"  L{layer:2d} h{head:2d}: Fisher={info['fisher_margin']:.3f}  "
              f"pair={info['best_pair'][0]}/{info['best_pair'][1]}  "
              f"attn={info['attn_type']}")
    
    return results


if __name__ == "__main__":
    print("v37 Head Role Discovery")
    t0 = time.time()
    
    model = expand_weights_interleaved()
    model.eval()
    print(f"Model loaded ({time.time()-t0:.1f}s)")
    
    results = scan_heads(model)
    
    # ═══ Detailed analysis of top heads ═══
    print("\n" + "=" * 70)
    print("  DETAILED PAIRWISE ANALYSIS — TOP 5 HEADS")
    print("=" * 70)
    
    ranked = sorted(results.items(), key=lambda x: x[1]['fisher_margin'], reverse=True)
    
    for (layer, head), info in ranked[:5]:
        print(f"\n  L{layer} h{head} — Fisher={info['fisher_margin']:.3f}")
        
        # Full pairwise matrix
        cat_names = list(PROBES.keys())
        print(f"  {'':>10s}", end="")
        for c in cat_names:
            print(f"  {c[:6]:>6s}", end="")
        print()
        
        for i, c1 in enumerate(cat_names):
            print(f"  {c1:>10s}", end="")
            for j, c2 in enumerate(cat_names):
                if j <= i:
                    print(f"  {'---':>6s}", end="")
                else:
                    # Quick pairwise Fisher
                    subset = {c1: PROBES[c1], c2: PROBES[c2]}
                    m, _, _ = fisher_lda_multi(model, layer, head, subset)
                    print(f"  {m:>6.2f}", end="")
            print()
    
    print(f"\nTotal time: {time.time()-t0:.0f}s")
