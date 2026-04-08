"""
v35 Attention Diagnostic — extract attention via hooks
"""
import os, sys, torch
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import load_model, tok, OD, ND, N_HEADS, HEAD_DIM

def get_attention_via_hooks(model, prompt):
    """Extract attention weights by hooking into each layer's attention."""
    ids = tok.encode(prompt, return_tensors="pt")
    tokens = [tok.decode([t]) for t in ids[0]]
    
    all_attentions = {}
    hooks = []
    
    for li in range(24):
        layer = model.transformer.h[li]
        
        def make_hook(layer_idx):
            def hook_fn(module, args, kwargs, output):
                # GPT2Attention returns (attn_output, present, attn_weights)
                # or just (attn_output, present) if output_attentions=False
                # We need to capture inside the attention computation
                pass
            return hook_fn
    
    # Alternative: hook into the attention softmax by computing Q*K manually
    captured = {}
    
    for li in range(24):
        layer = model.transformer.h[li]
        
        def make_qkv_hook(layer_idx):
            def hook_fn(module, inp, out):
                # c_attn output = (batch, seq, 3*n_embd)
                # Split into Q, K, V
                h = out  # (1, seq, 3*1280)
                q, k, v = h.split(ND, dim=-1)
                
                seq_len = q.shape[1]
                
                # Reshape to heads: (1, seq, 20, 64) → (1, 20, seq, 64)
                q = q.view(1, seq_len, N_HEADS, HEAD_DIM).transpose(1, 2)
                k = k.view(1, seq_len, N_HEADS, HEAD_DIM).transpose(1, 2)
                
                # Compute attention scores
                scores = torch.matmul(q, k.transpose(-2, -1)) / (HEAD_DIM ** 0.5)
                
                # Apply causal mask
                mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
                scores[:, :, mask] = float('-inf')
                
                attn_weights = torch.softmax(scores, dim=-1)  # (1, 20, seq, seq)
                captured[layer_idx] = attn_weights[0].detach().cpu().numpy()
            return hook_fn
        
        h = layer.attn.c_attn.register_forward_hook(make_qkv_hook(li))
        hooks.append(h)
    
    with torch.no_grad():
        model(ids)
    
    for h in hooks:
        h.remove()
    
    attentions = [captured[li] for li in range(24)]
    return tokens, attentions


def analyze(model, prompt, entity_token, label):
    tokens, attentions = get_attention_via_hooks(model, prompt)
    
    # Find entity
    entity_pos = None
    for i, t in enumerate(tokens):
        if entity_token.lower() in t.lower().strip():
            entity_pos = i
            break
    
    tgt = len(tokens) - 1
    
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Tokens: {['%d:%s' % (i,t) for i,t in enumerate(tokens)]}")
    print(f"  Last pos {tgt} ({tokens[tgt]!r}) → entity pos {entity_pos} ({tokens[entity_pos]!r})")
    
    print(f"\n  {'L':>3} | {'best_h':>6} | {'→entity':>7} | {'sum_20h':>7} | what does last pos attend to most?")
    print(f"  {'-'*3}-+-{'-'*6}-+-{'-'*7}-+-{'-'*7}-+-{'-'*45}")
    
    results = []
    for li in range(24):
        attn = attentions[li]  # (20, seq, seq)
        heads_to_ent = attn[:, tgt, entity_pos]  # (20,)
        best_h = np.argmax(heads_to_ent)
        best_s = heads_to_ent[best_h]
        sum_s = np.sum(heads_to_ent)
        
        # Old heads (0-15) vs new heads (16-19)
        old_sum = np.sum(heads_to_ent[:16])
        new_sum = np.sum(heads_to_ent[16:])
        
        # Top attended by best head
        top_attn = attn[best_h, tgt, :]
        top3 = np.argsort(top_attn)[-3:][::-1]
        top_str = " ".join([f"{tokens[p]}({top_attn[p]:.2f})" for p in top3])
        
        results.append((li, best_h, best_s, sum_s, old_sum, new_sum))
        
        marker = " ★" if best_s > 0.05 else ("  " if best_s > 0.01 else "")
        if best_s > 0.005:
            print(f"  L{li:>2} | h{best_h:>4} | {best_s:.4f} | {sum_s:.4f}  | {top_str}{marker}")
    
    # Summary
    results.sort(key=lambda x: -x[2])
    print(f"\n  Top layers (single-head attention last→entity):")
    for li, bh, bs, ss, old_s, new_s in results[:5]:
        print(f"    L{li:>2} h{bh}: {bs*100:.1f}%  (old_heads={old_s*100:.1f}%, new_heads={new_s*100:.1f}%)")
    
    total_old = sum(r[4] for r in results)
    total_new = sum(r[5] for r in results)
    total = total_old + total_new
    print(f"\n  Total attention last→'{entity_token}': {total:.3f}")
    print(f"    Old heads (0-15): {total_old:.3f}")
    print(f"    New heads (16-19): {total_new:.3f}")


if __name__ == "__main__":
    print("v35 Attention Diagnostic (via hooks)")
    model = load_model(); model.eval()
    
    tests = [
        ("A cat has", "cat", "ADJACENT — should work"),
        ("The cat chased a ball. The animal has", "cat", "DISTANT — the failing case"),
        ("The cat is here. It has", "cat", "PRONOUN"),
        ("I saw a cat yesterday. It was sleeping. The animal is", "cat", "VERY DISTANT"),
    ]
    
    for prompt, entity, label in tests:
        analyze(model, prompt, entity, label)
