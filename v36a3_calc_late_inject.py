"""
v36a3 — Calculator with late injection

Fix: injecting result at L13 → signal dies by L21 (8 layers of LayerNorm).
Solution: TWO hooks:
  1. L13: detect arithmetic (Fisher LDA tag)
  2. L20: inject result right BEFORE L21 relay reads it

This way the one-hot result only needs to survive 1 layer.
"""
import os, sys, time, re, torch
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    OD, ND, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)

NI = 5120

ARITH_SLOT = 13
RESULT_BASE_SLOT = 14
RESULT_DIMS = 48

DETECT_LAYER = 13
DETECT_HEAD = 3
TAG_SCALE = 6.0

INJECT_LAYER = 20   # inject result HERE, relay reads at L21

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
    """Arithmetic detector: L13 h3 → writes tag to new dims."""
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


def phase_c(model):
    """One-hot relay at L21: each number reads from one specific dim."""
    print(f"\n══ Phase C: One-hot relay L{LAYER_OUT1} ══")
    
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM
    lr = model.transformer.h[LAYER_OUT1]
    
    NEURONS = 10  # per number
    base_n = 4800
    
    with torch.no_grad():
        ri = 0
        for num in range(30):
            ttid = tok.encode(" " + str(num), add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(str(num), add_special_tokens=False)
            ttid = ttid[0]
            
            te = model.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            ns = base_n + ri * NEURONS
            ne = ns + NEURONS
            if ne >= NI: break
            
            dim_idx = result_base + num
            
            for ni in range(ns, ne):
                # Read from the one-hot dim — STRONG weight
                lr.mlp.c_fc.weight[dim_idx, ni] = 20.0
                # Threshold: fire when dim > ~0.2 (MLN shrinks 6.0→0.4)
                lr.mlp.c_fc.bias[ni] = -20.0 * 0.2
            
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, :OD] += td * 25.0 / NEURONS
            
            # Erase
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, dim_idx] += -2.0 / NEURONS
            
            ri += 1
    
    print(f"  {ri} relays (numbers 0-{ri-1})")
    return ri


def make_two_hooks(model, prompt_text):
    """Two hooks: L13 detects, L20 injects result."""
    arith_start = OD + ARITH_SLOT * CONCEPT_DIM
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM
    
    state = {'fired': False, 'result': None, 'tag': 0.0, 'injected': False}
    
    # Hook 1: L13 — detect arithmetic
    def detect_hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        tag = hidden[0, -1, arith_start:arith_start + CONCEPT_DIM].mean().item()
        state['tag'] = tag
        
        if tag > 0.3:
            parsed = extract_math(prompt_text)
            if parsed:
                op, n1, n2 = parsed
                result = int(calc(op, n1, n2))
                state['fired'] = True
                state['result'] = result
        
        return output
    
    # Hook 2: L20 — inject result into hidden states BEFORE L21 relay
    def inject_hook(module, input, output):
        if not state['fired'] or state['result'] is None:
            return output
        
        hidden = output[0] if isinstance(output, tuple) else output
        result = state['result']
        
        with torch.no_grad():
            # Clear result dims
            hidden[0, -1, result_base:result_base + RESULT_DIMS] = 0.0
            # One-hot injection
            if 0 <= result < RESULT_DIMS:
                hidden[0, -1, result_base + result] = TAG_SCALE
                state['injected'] = True
        
        return output
    
    return detect_hook, inject_hook, state


# ═══ Diagnostic: check signal at L21 ═══

def diagnostic(model):
    """Verify one-hot signal reaches L21 MLP."""
    print(f"\n══ Diagnostic: signal path L{INJECT_LAYER}→L{LAYER_OUT1} ══")
    
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM
    
    for prompt, expected_num in [("What is 2+2?", 4), ("3+5=", 8), ("The cat sat", None)]:
        detect_h, inject_h, state = make_two_hooks(model, prompt)
        
        h1 = model.transformer.h[DETECT_LAYER].register_forward_hook(detect_h)
        h2 = model.transformer.h[INJECT_LAYER].register_forward_hook(inject_h)
        
        # Also capture L21 ln_2 output (input to MLP)
        cap = {}
        def cap_hook(m, i, o):
            cap['pre_mlp'] = o.detach().clone()
        h3 = model.transformer.h[LAYER_OUT1].ln_2.register_forward_hook(cap_hook)
        
        ids = tok.encode(prompt, return_tensors="pt")
        with torch.no_grad(): model(ids)
        
        h1.remove(); h2.remove(); h3.remove()
        
        if 'pre_mlp' in cap:
            pre = cap['pre_mlp'][0, -1, result_base:result_base + 30]
            if expected_num is not None and expected_num < 30:
                target_val = pre[expected_num].item()
                max_val = pre.max().item()
                max_idx = pre.argmax().item()
                print(f"  {prompt[:25]:25s} → injected={state['injected']} "
                      f"dim[{expected_num}]={target_val:.3f} max=dim[{max_idx}]={max_val:.3f}")
            else:
                max_val = pre.max().item()
                print(f"  {prompt[:25]:25s} → fired={state['fired']} max_signal={max_val:.3f}")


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
]


def run_tests(model):
    print(f"\n{'='*60}")
    print(f"  v36a3 Calculator (Late Injection)")
    print(f"{'='*60}")
    
    passed = 0
    for prompt, expected, desc in TESTS:
        dh, ih, state = make_two_hooks(model, prompt)
        h1 = model.transformer.h[DETECT_LAYER].register_forward_hook(dh)
        h2 = model.transformer.h[INJECT_LAYER].register_forward_hook(ih)
        
        preds = get_pred(model, prompt, k=10)
        h1.remove(); h2.remove()
        
        top10 = [x[0].strip().lower().replace(' ', '') for x in preds[:10]]
        hit = expected in top10
        
        print(f"  {'✓' if hit else '✗'} [{desc:>12}] {prompt}")
        fired_str = f"→{state['result']}" if state['fired'] else 'NO'
        print(f"    tag={state['tag']:.2f} hook={fired_str} inj={state['injected']} "
              f"exp={expected} top5={[x[0] for x in preds[:5]]}")
        if hit: passed += 1
    
    # Control
    print(f"\n  Control:")
    ctrl_ok = 0
    for p in ["The cat sat on the mat", "The president said", "She walked into the room"]:
        dh, ih, state = make_two_hooks(model, p)
        h1 = model.transformer.h[DETECT_LAYER].register_forward_hook(dh)
        h2 = model.transformer.h[INJECT_LAYER].register_forward_hook(ih)
        get_pred(model, p, k=1)
        h1.remove(); h2.remove()
        ok = not state['fired']
        print(f"  {'✓' if ok else '✗'} tag={state['tag']:.2f} | {p}")
        if ok: ctrl_ok += 1
    
    print(f"\n  Score: {passed}/{len(TESTS)} calc, {ctrl_ok}/3 ctrl")
    return passed


if __name__ == "__main__":
    print("v36a3 — Calculator (Late Injection at L20)")
    print("=" * 60)
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)")
    
    phase_a(model)
    phase_c(model)
    diagnostic(model)
    run_tests(model)
    
    print(f"\nTime: {time.time()-t0:.0f}s")
