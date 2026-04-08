"""
v36b — Calculator Two-Pass variant

Architecture:
  Pass 1: Run model on original prompt → detect arithmetic tag → extract result
  Pass 2: Run model on MODIFIED prompt with result already inserted

Example:
  Pass 1: "What is 2+2?" → detect math, compute 4
  Pass 2: "What is 2+2? The answer is 4" → model just completes normally

This is simpler but requires 2 forward passes.
Advantage: no weight modification for result relay — model already knows 
how to output a number when told "the answer is X".
"""
import os, sys, time, re, torch
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    OD, ND, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)

DETECT_LAYER = 13
DETECT_HEAD = 3
TAG_SCALE = 6.0
ARITH_SLOT = 13

MATH_PROMPTS = [
    "What is 2+2?", "Calculate 3 plus 5", "How much is 7 minus 3?",
    "What is 10 divided by 2?", "Compute 4 times 6", "2+3=",
    "5-1=", "3*4=", "10/2=", "Add 5 and 7",
    "What is the sum of 8 and 4?", "Subtract 3 from 9",
    "If I have 3 apples and 2 oranges, how many fruits?",
]
TEXT_PROMPTS = [
    "The cat sat on the mat", "She went to the store",
    "The weather is nice today", "He likes to read books",
    "The president gave a speech", "Once upon a time there was",
    "A beautiful sunset over the ocean", "The dog chased the ball",
    "I think the answer is interesting", "She walked into the room",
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
    W = layer.attn.c_attn.weight; B = layer.attn.c_attn.bias
    hs = head_idx * HEAD_DIM; seq = hidden.shape[0]
    Q = hidden @ W[:, hs:hs+HEAD_DIM] + B[hs:hs+HEAD_DIM]
    K = hidden @ W[:, ND+hs:ND+hs+HEAD_DIM] + B[ND+hs:ND+hs+HEAD_DIM]
    V = hidden @ W[:, 2*ND+hs:2*ND+hs+HEAD_DIM] + B[2*ND+hs:2*ND+hs+HEAD_DIM]
    scores = Q @ K.T / (HEAD_DIM ** 0.5)
    mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
    scores[mask] = float('-inf')
    attn = torch.softmax(scores, dim=-1)
    return (attn[seq-1:seq] @ V)[0].clone()


def fisher_lda(pos_vecs, neg_vecs):
    pos, neg = torch.stack(pos_vecs), torch.stack(neg_vecs)
    mu_p, mu_n = pos.mean(0), neg.mean(0)
    Sw = torch.zeros(pos.shape[1], pos.shape[1])
    for v in pos: d = (v - mu_p).unsqueeze(1); Sw += d @ d.T
    for v in neg: d = (v - mu_n).unsqueeze(1); Sw += d @ d.T
    Sw_inv = torch.linalg.pinv(Sw + 1e-6 * torch.eye(Sw.shape[0]))
    w = Sw_inv @ (mu_p - mu_n); w = w / (w.norm() + 1e-8)
    return w, ((pos @ w).mean() - (neg @ w).mean()).item()


def extract_math(text):
    text = text.lower().strip()
    m = re.search(r'(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)', text)
    if m:
        ops = {'+': 'ADD', '-': 'SUB', '*': 'MUL', '/': 'DIV'}
        return ops[m.group(2)], float(m.group(1)), float(m.group(3))
    numbers = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', text)]
    if len(numbers) >= 2:
        n1, n2 = numbers[0], numbers[1]
        if any(w in text for w in ['subtract', 'minus', 'take']): return 'SUB', n1, n2
        if any(w in text for w in ['multiply', 'times', 'product']): return 'MUL', n1, n2
        if any(w in text for w in ['divide', 'split', 'divided']): return 'DIV', n1, n2
        return 'ADD', n1, n2
    return None


def calc(op, a, b):
    if op == 'ADD': return a + b
    if op == 'SUB': return a - b
    if op == 'MUL': return a * b
    if op == 'DIV': return a / b if b else float('inf')
    return 0


def phase_a(model):
    """Same arithmetic detector as v36a3."""
    print(f"\n══ Phase A: Detector L{DETECT_LAYER} h{DETECT_HEAD} ══")
    math_outs = [o for p in MATH_PROMPTS if (o := capture_head(model, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    text_outs = [o for p in TEXT_PROMPTS if (o := capture_head(model, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    w, margin = fisher_lda(math_outs, text_outs)
    print(f"  Margin: {margin:.3f}")
    
    layer = model.transformer.h[DETECT_LAYER]
    hs = DETECT_HEAD * HEAD_DIM
    tag_start = OD + ARITH_SLOT * CONCEPT_DIM
    with torch.no_grad():
        for d in range(CONCEPT_DIM):
            layer.attn.c_proj.weight[hs:hs+HEAD_DIM, tag_start + d] = w * TAG_SCALE
    return w


def detect_arithmetic(model, prompt):
    """Pass 1: check if prompt triggers arithmetic tag."""
    arith_start = OD + ARITH_SLOT * CONCEPT_DIM
    captured = {}
    def hook(module, input, output):
        h = output[0] if isinstance(output, tuple) else output
        captured['tag'] = h[0, -1, arith_start:arith_start + CONCEPT_DIM].mean().item()
    
    hk = model.transformer.h[DETECT_LAYER].register_forward_hook(hook)
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): model(ids)
    hk.remove()
    
    return captured.get('tag', 0.0)


def two_pass_calc(model, prompt):
    """
    Two-pass calculator:
    1. Run prompt → detect arithmetic → compute result
    2. Run modified prompt with result → get final prediction
    """
    # Pass 1: detect
    tag = detect_arithmetic(model, prompt)
    
    if tag <= 0.3:
        # Not arithmetic — just run normally
        return get_pred(model, prompt, k=5), {'tag': tag, 'is_math': False}
    
    # Parse and compute
    parsed = extract_math(prompt)
    if not parsed:
        return get_pred(model, prompt, k=5), {'tag': tag, 'is_math': True, 'parse_fail': True}
    
    op, n1, n2 = parsed
    result = calc(op, n1, n2)
    result_int = int(result) if result == int(result) else result
    
    # Pass 2: few-shot format — GPT-2 completes patterns well
    # Build a mini few-shot with the result baked in
    op_sym = {
        'ADD': '+', 'SUB': '-', 'MUL': '*', 'DIV': '/'
    }[op]
    
    # Few-shot examples (different from the actual problem)
    n1i, n2i = int(n1), int(n2)
    
    # Generate 3 diverse few-shot examples
    examples = []
    for a, b in [(1,1), (7,3), (9,2)]:
        r = int(calc(op, a, b))
        examples.append(f"{a}{op_sym}{b}={r}")
    
    # The actual problem with answer
    few_shot = "\n".join(examples) + f"\n{n1i}{op_sym}{n2i}="
    augmented = few_shot
    
    # Get prediction on augmented prompt
    preds = get_pred(model, augmented, k=10)
    
    return preds, {
        'tag': tag, 'is_math': True, 'op': op,
        'n1': n1, 'n2': n2, 'result': result_int,
        'augmented': augmented,
    }


# ═══ Tests ═══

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
    ("What is 9-4?", "5", "sub2"),
    ("What is 8+4?", "12", "add3"),
    ("What is 15-7?", "8", "sub3"),
    ("What is 6+6?", "12", "add_same"),
]


def run_tests(model):
    print(f"\n{'='*60}")
    print(f"  v36b Calculator (Two-Pass)")
    print(f"{'='*60}")
    
    passed = 0
    for prompt, expected, desc in TESTS:
        preds, info = two_pass_calc(model, prompt)
        
        top10 = [x[0].strip().lower().replace(' ', '') for x in preds[:10]]
        hit = expected in top10
        
        aug = info.get('augmented', 'N/A')
        result = info.get('result', 'N/A')
        
        print(f"  {'✓' if hit else '✗'} [{desc:>12}] {prompt}")
        print(f"    tag={info['tag']:.2f} result={result} aug=\"{aug}\"")
        print(f"    top5={[x[0] for x in preds[:5]]}")
        if hit: passed += 1
    
    # Control
    print(f"\n  Control:")
    ctrl_ok = 0
    for p in ["The cat sat on the mat", "The president said", "She walked into the room"]:
        tag = detect_arithmetic(model, p)
        ok = tag <= 0.3
        print(f"  {'✓' if ok else '✗'} tag={tag:.2f} | {p}")
        if ok: ctrl_ok += 1
    
    print(f"\n  Score: {passed}/{len(TESTS)} calc, {ctrl_ok}/3 ctrl")
    return passed


# ═══ Comparison: also run v36a3 (hook variant) for direct comparison ═══

def run_comparison(model):
    """Run both variants side by side."""
    print(f"\n{'='*60}")
    print(f"  COMPARISON: v36a3 (Hook) vs v36b (Two-Pass)")
    print(f"{'='*60}")
    
    from v36a3_calc_late_inject import (
        make_two_hooks as make_a3_hooks,
        phase_c as phase_c_a3,
        DETECT_LAYER as DL_A3,
    )
    
    # Setup v36a3 relay (needed for hook variant)
    phase_c_a3(model)
    
    results_a = []
    results_b = []
    
    for prompt, expected, desc in TESTS:
        # v36b (two-pass)
        preds_b, info_b = two_pass_calc(model, prompt)
        top10_b = [x[0].strip().lower().replace(' ', '') for x in preds_b[:10]]
        hit_b = expected in top10_b
        results_b.append(hit_b)
        
        # v36a3 (hook)
        from v36a3_calc_late_inject import make_two_hooks, INJECT_LAYER
        dh, ih, state = make_two_hooks(model, prompt)
        h1 = model.transformer.h[DL_A3].register_forward_hook(dh)
        h2 = model.transformer.h[INJECT_LAYER].register_forward_hook(ih)
        preds_a = get_pred(model, prompt, k=10)
        h1.remove(); h2.remove()
        top10_a = [x[0].strip().lower().replace(' ', '') for x in preds_a[:10]]
        hit_a = expected in top10_a
        results_a.append(hit_a)
        
        a_sym = "✓" if hit_a else "✗"
        b_sym = "✓" if hit_b else "✗"
        print(f"  A={a_sym} B={b_sym} [{desc:>12}] {prompt}")
    
    a_total = sum(results_a)
    b_total = sum(results_b)
    print(f"\n  v36a3 (Hook):     {a_total}/{len(TESTS)}")
    print(f"  v36b  (Two-Pass): {b_total}/{len(TESTS)}")


if __name__ == "__main__":
    print("v36b — Calculator Two-Pass")
    print("=" * 60)
    t0 = time.time()
    
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)")
    
    phase_a(model)
    run_tests(model)
    
    print(f"\nTime: {time.time()-t0:.0f}s")
