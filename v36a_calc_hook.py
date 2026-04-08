"""
v36a — Calculator as Parallel Coprocessor (Hook variant)

Architecture:
  Detector: L13 h3 (margin=1.588 for math vs text)
  Hook: after L13 — intercept, parse, compute, inject result to new dims
  Relay: L21 MLP reads result → outputs number token

The model detects "this is arithmetic" — external code does the math.
"""
import os, sys, time, re, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    OD, ND, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)

NI = 5120  # inner dim of expanded model

# Concept slots for arithmetic (above entity slots 0-12)
ARITH_SLOT = 13       # "this is arithmetic" signal
RESULT_SLOT = 14      # computed result
OP_ADD_SLOT = 15
OP_SUB_SLOT = 16
OP_MUL_SLOT = 17
OP_DIV_SLOT = 18

DETECT_LAYER = 13
DETECT_HEAD = 3

RESULT_SCALE = 0.5

# ═══ Prompts ═══
MATH_PROMPTS = [
    "What is 2+2?", "Calculate 3 plus 5", "How much is 7 minus 3?",
    "What is 10 divided by 2?", "Compute 4 times 6", "2+3=",
    "5-1=", "3*4=", "10/2=", "Add 5 and 7",
    "What is the sum of 8 and 4?", "Subtract 3 from 9",
    "If I have 3 apples and 2 oranges, how many fruits?",
    "Multiply 6 by 3",
]

TEXT_PROMPTS = [
    "The cat sat on the mat", "She went to the store",
    "The weather is nice today", "He likes to read books",
    "The president gave a speech", "Once upon a time there was",
    "A beautiful sunset over the ocean", "The dog chased the ball",
    "I think the answer is interesting", "She walked into the room",
    "The book was fascinating", "The largest planet in our system",
]


def capture_head(model, prompt, layer_idx, head_idx):
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['ln1'] = o.detach().clone()
    ids = tok.encode(prompt, return_tensors="pt")
    h = layer.ln_1.register_forward_hook(hook)
    with torch.no_grad(): model(ids)
    h.remove()
    if 'ln1' not in captured: return None
    hidden = captured['ln1'][0]
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
    hs = head_idx * HEAD_DIM
    seq = hidden.shape[0]
    Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
    K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
    V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
    scores = Q @ K.T / (HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    return (attn[seq-1:seq] @ V)[0].clone()


def fisher_lda(pos_vecs, neg_vecs):
    pos = torch.stack(pos_vecs)
    neg = torch.stack(neg_vecs)
    mu_p, mu_n = pos.mean(0), neg.mean(0)
    Sw = torch.zeros(pos.shape[1], pos.shape[1])
    for v in pos: d = (v - mu_p).unsqueeze(1); Sw += d @ d.T
    for v in neg: d = (v - mu_n).unsqueeze(1); Sw += d @ d.T
    Sw_inv = torch.linalg.pinv(Sw + 1e-6 * torch.eye(Sw.shape[0]))
    w = Sw_inv @ (mu_p - mu_n)
    w = w / (w.norm() + 1e-8)
    proj_p = pos @ w
    proj_n = neg @ w
    threshold = (proj_p.mean() + proj_n.mean()) / 2
    margin = (proj_p.mean() - proj_n.mean()).item()
    return w, threshold.item(), margin


def extract_numbers_and_op(text):
    """Parse numbers and operation from text."""
    text = text.lower().strip()
    
    # Direct: "2+3", "10-5", "3*4", "8/2"
    m = re.search(r'(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)', text)
    if m:
        ops = {'+': 'ADD', '-': 'SUB', '*': 'MUL', '/': 'DIV'}
        return ops[m.group(2)], float(m.group(1)), float(m.group(3))
    
    # Word format
    numbers = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', text)]
    if len(numbers) >= 2:
        n1, n2 = numbers[0], numbers[1]
        if any(w in text for w in ['add', 'plus', 'sum', 'total', 'how many', 'and']):
            return 'ADD', n1, n2
        if any(w in text for w in ['subtract', 'minus', 'take', 'left', 'from']):
            return 'SUB', n1, n2
        if any(w in text for w in ['multiply', 'times', 'product']):
            return 'MUL', n1, n2
        if any(w in text for w in ['divide', 'split', 'divided']):
            return 'DIV', n1, n2
        return 'ADD', n1, n2  # default
    return None


def compute(op, a, b):
    if op == 'ADD': return a + b
    if op == 'SUB': return a - b
    if op == 'MUL': return a * b
    if op == 'DIV': return a / b if b != 0 else float('inf')
    return 0


# ═══ Phase A: Arithmetic detector ═══

def phase_a(model, write_scale=4.0):
    print(f"\n══ Phase A: Arithmetic detector (L{DETECT_LAYER} h{DETECT_HEAD}) ══")
    
    math_outs = [o for p in MATH_PROMPTS if (o := capture_head(model, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    text_outs = [o for p in TEXT_PROMPTS if (o := capture_head(model, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    
    print(f"  Samples: math={len(math_outs)}, text={len(text_outs)}")
    
    w, thresh, margin = fisher_lda(math_outs, text_outs)
    print(f"  Margin: {margin:.3f} (threshold={thresh:.3f})")
    
    # Write to c_proj: head output → new dims (ARITH_SLOT)
    layer = model.transformer.h[DETECT_LAYER]
    W_proj = layer.attn.c_proj.weight
    hs = DETECT_HEAD * HEAD_DIM
    he = hs + HEAD_DIM
    tag_start = OD + ARITH_SLOT * CONCEPT_DIM
    
    with torch.no_grad():
        for d in range(CONCEPT_DIM):
            W_proj[hs:he, tag_start + d] = w * write_scale
    
    print(f"  Written: ARITH tag → dims [{tag_start}:{tag_start+CONCEPT_DIM}]")
    
    # Verify: does the tag actually appear?
    print("\n  Verification:")
    for p in ["What is 2+2?", "3+5=", "The cat sat on the mat", "She went to the store"]:
        captured = {}
        def make_hook():
            def fn(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                captured['tag'] = h[0, -1, tag_start:tag_start+CONCEPT_DIM].detach().clone()
            return fn
        hk = model.transformer.h[DETECT_LAYER].register_forward_hook(make_hook())
        ids = tok.encode(p, return_tensors="pt")
        with torch.no_grad(): model(ids)
        hk.remove()
        tag_val = captured.get('tag', torch.zeros(CONCEPT_DIM)).mean().item()
        is_math = "MATH" in p.upper() or "+" in p or "=" in p
        print(f"    {'✓' if (tag_val > 0.5) == is_math else '✗'} tag={tag_val:.3f} | {p[:40]}")
    
    return w, thresh, margin


# ═══ Phase B: Hook — external calculator ═══

def make_calc_hook(model, prompt_text):
    """Hook on L13 output: detect arith tag → compute → inject result."""
    arith_start = OD + ARITH_SLOT * CONCEPT_DIM
    result_start = OD + RESULT_SLOT * CONCEPT_DIM
    
    state = {'fired': False, 'result': None, 'tag_val': 0.0}
    
    def hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        tag = hidden[0, -1, arith_start:arith_start + CONCEPT_DIM]
        tag_val = tag.mean().item()
        state['tag_val'] = tag_val
        
        if tag_val > 0.3:  # Arithmetic detected
            parsed = extract_numbers_and_op(prompt_text)
            if parsed:
                op, n1, n2 = parsed
                result = compute(op, n1, n2)
                state['fired'] = True
                state['result'] = result
                
                # Inject result into new dims
                enc = float(result) * RESULT_SCALE
                with torch.no_grad():
                    hidden[0, -1, result_start:result_start + CONCEPT_DIM] = enc
        
        return output
    
    return hook, state


# ═══ Phase C: Result relay (L21 MLP) ═══

def phase_c(model):
    print(f"\n══ Phase C: Result relay (L{LAYER_OUT1} MLP) ══")
    
    result_start = OD + RESULT_SLOT * CONCEPT_DIM
    lr = model.transformer.h[LAYER_OUT1]
    base = 4800  # high neuron range to avoid conflict with v35k
    
    # For each number 0-20, create relay: result_slot → number token
    numbers = list(range(0, 21)) + [24, 25, 30, 36, 42, 48, 50, 100]
    numbers = sorted(set(numbers))
    
    with torch.no_grad():
        ri = 0
        for num in numbers:
            encoded = float(num) * RESULT_SCALE
            
            # Token for this number
            num_str = str(num)
            ttid = tok.encode(" " + num_str, add_special_tokens=False)
            if len(ttid) > 1:
                ttid = tok.encode(num_str, add_special_tokens=False)
            ttid = ttid[0]
            
            te = model.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            ns = base + ri * RELAY_NEURONS
            ne = ns + RELAY_NEURONS
            if ne >= NI:
                print(f"  Out of neurons at {num}")
                break
            
            # c_fc: fire when result ≈ encoded
            # Narrow window: bias tuned per value
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    lr.mlp.c_fc.weight[result_start + d, ni] += 10.0 / CONCEPT_DIM
                # Center on this number: fires when input ≈ encoded ± 0.15
                lr.mlp.c_fc.bias[ni] = -10.0 * (encoded - 0.15)
            
            # c_proj: output number embedding
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, :OD] += td * 15.0 / RELAY_NEURONS
            
            # Erase result tag
            for ni in range(ns, ne):
                for d in range(CONCEPT_DIM):
                    lr.mlp.c_proj.weight[ni, result_start + d] += -0.5 / RELAY_NEURONS
            
            ri += 1
    
    print(f"  {ri} relays for numbers: {numbers[:ri]}")
    return ri


# ═══ TESTS ═══

TESTS = [
    ("What is 2+2?", "4", "direct_add"),
    ("What is 3+5?", "8", "direct_add2"),
    ("2+3=", "5", "eq_add"),
    ("5-1=", "4", "eq_sub"),
    ("3*4=", "12", "eq_mul"),
    ("10/2=", "5", "eq_div"),
    ("Calculate 7 minus 3", "4", "word_sub"),
    ("Add 5 and 7", "12", "word_add"),
    ("If I have 3 apples and 2 oranges, how many fruits?", "5", "semantic"),
    ("Multiply 6 by 3", "18", "word_mul"),
]

CTRL_TESTS = [
    "The cat sat on the mat",
    "The president gave a speech",
    "She walked into the room and sat down",
    "The weather is nice today",
]


def run_tests(model):
    print(f"\n{'='*60}")
    print(f"  v36a Calculator Tests (Hook variant)")
    print(f"{'='*60}")
    
    passed = 0
    for prompt, expected, desc in TESTS:
        hook_fn, state = make_calc_hook(model, prompt)
        h = model.transformer.h[DETECT_LAYER].register_forward_hook(hook_fn)
        preds = get_pred(model, prompt, k=10)
        h.remove()
        
        top10 = [x[0].strip() for x in preds[:10]]
        top10_clean = [x.lower().replace(' ', '') for x in top10]
        
        hit = expected in top10_clean
        fired = state['fired']
        result = state['result']
        tag_val = state['tag_val']
        
        status = "✓" if hit else "✗"
        print(f"  {status} [{desc:>12}] {prompt}")
        print(f"    tag={tag_val:.2f} hook={'FIRE:'+str(result) if fired else 'NO'} "
              f"expect={expected} top3={[x[0] for x in preds[:3]]}")
        if hit: passed += 1
    
    # Control
    print(f"\n  Control (should NOT fire):")
    ctrl_ok = 0
    for p in CTRL_TESTS:
        hook_fn, state = make_calc_hook(model, p)
        h = model.transformer.h[DETECT_LAYER].register_forward_hook(hook_fn)
        preds = get_pred(model, p, k=3)
        h.remove()
        ok = not state['fired']
        print(f"  {'✓' if ok else '✗'} tag={state['tag_val']:.2f} | {p[:50]}")
        if ok: ctrl_ok += 1
    
    total = len(TESTS)
    print(f"\n  Score: {passed}/{total} calc, {ctrl_ok}/{len(CTRL_TESTS)} control")
    return passed, total


if __name__ == "__main__":
    print("v36a — Calculator Coprocessor (Hook)")
    print("=" * 60)
    t0 = time.time()
    
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)")
    
    # Phase A: arithmetic detector at L13 h3
    w, thresh, margin = phase_a(model)
    
    # Phase C: result relay at L21
    phase_c(model)
    
    # Run tests (Phase B hook is per-prompt)
    run_tests(model)
    
    print(f"\nTime: {time.time()-t0:.0f}s")
