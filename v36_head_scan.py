"""
v36 Head Scanner — fast version. Captures ALL heads at once per layer.
"""
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, tok, OD, ND, N_HEADS, HEAD_DIM
)

MATH = [
    "What is 2+2?", "Calculate 3 plus 5", "How much is 7 minus 3?",
    "2+3=", "Add 5 and 7", "What is the sum of 8 and 4?",
]
TEXT = [
    "The cat sat on the mat", "She went to the store",
    "The weather is nice today", "The president gave a speech",
    "A beautiful sunset over the ocean", "She walked into the room",
]


def capture_all_heads(model, prompt, layer_idx):
    """One forward pass → all 20 head outputs at last position."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['ln1'] = o.detach().clone()
    ids = tok.encode(prompt, return_tensors="pt")
    h = layer.ln_1.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    if 'ln1' not in captured: return None
    
    hidden = captured['ln1'][0]  # [seq, ND]
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    seq = hidden.shape[0]
    
    results = []
    for head in range(N_HEADS):
        hs = head * HEAD_DIM
        Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
        K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
        V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
        scores = Q @ K.T / (HEAD_DIM ** 0.5)
        mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
        scores[mask] = float('-inf')
        attn = torch.softmax(scores, dim=-1)
        results.append((attn[seq-1:seq] @ V)[0].clone())
    
    return results  # list of 20 tensors


def fisher_margin(pos_vecs, neg_vecs):
    pos = torch.stack(pos_vecs)
    neg = torch.stack(neg_vecs)
    mu_p, mu_n = pos.mean(0), neg.mean(0)
    Sw = torch.zeros(pos.shape[1], pos.shape[1])
    for v in pos: d = (v - mu_p).unsqueeze(1); Sw += d @ d.T
    for v in neg: d = (v - mu_n).unsqueeze(1); Sw += d @ d.T
    Sw_inv = torch.linalg.pinv(Sw + 1e-6 * torch.eye(Sw.shape[0]))
    w = Sw_inv @ (mu_p - mu_n)
    w = w / (w.norm() + 1e-8)
    return (pos @ w).mean().item() - (neg @ w).mean().item()


if __name__ == "__main__":
    print("v36 Head Scanner — Math vs Text (fast)")
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)\n")
    
    results = []
    
    for layer in range(8, 24):
        # Capture all heads for all prompts in this layer
        math_heads = [[] for _ in range(N_HEADS)]
        text_heads = [[] for _ in range(N_HEADS)]
        
        for p in MATH:
            heads = capture_all_heads(model, p, layer)
            if heads:
                for h in range(N_HEADS):
                    math_heads[h].append(heads[h])
        
        for p in TEXT:
            heads = capture_all_heads(model, p, layer)
            if heads:
                for h in range(N_HEADS):
                    text_heads[h].append(heads[h])
        
        for head in range(N_HEADS):
            if len(math_heads[head]) >= 3 and len(text_heads[head]) >= 3:
                margin = fisher_margin(math_heads[head], text_heads[head])
                results.append((margin, layer, head))
        
        print(f"  L{layer}: done ({time.time()-t0:.0f}s)")
    
    results.sort(reverse=True)
    
    print(f"\n{'='*50}")
    print(f"TOP 15 heads for math vs text:")
    print(f"{'='*50}")
    for margin, layer, head in results[:15]:
        q = "★★★" if margin > 1.0 else "★★" if margin > 0.5 else "★" if margin > 0.3 else ""
        print(f"  L{layer:2d} h{head:2d}: margin={margin:.3f} {q}")
    
    print(f"\nBottom 5:")
    for margin, layer, head in results[-5:]:
        print(f"  L{layer:2d} h{head:2d}: margin={margin:.3f}")
    
    print(f"\nTime: {time.time()-t0:.0f}s")
