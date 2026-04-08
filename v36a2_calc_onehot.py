"""
v36a2 — Calculator with one-hot result encoding

Fix: magnitude encoding (result * 0.5) doesn't work because MLP neurons
have wide activation — multiple number relays fire at once.

Solution: one-hot encoding. Each number gets a UNIQUE pattern in new dims.
- Number 0 → dim offset 0 = high, rest low
- Number 1 → dim offset 1 = high, rest low
- etc.

We use RESULT_DIMS = 30 dims (numbers 0-29 directly addressable).
For larger numbers: encode tens + ones in separate dim ranges.
"""
import os, sys, time, re, torch
sys.path.insert(0, os.path.dirname(__file__))

from v35_crossdim_attn import (
    load_model, get_pred, get_prob, tok,
    OD, ND, N_HEADS, HEAD_DIM, CONCEPT_DIM,
    RELAY_NEURONS, LAYER_OUT1, LAYER_OUT2
)

NI = 5120

# Slots in new dims (each CONCEPT_DIM=8 wide)
ARITH_SLOT = 13    # arithmetic detector
# Result: use slots 14-19 = 48 dims for one-hot encoding
# That gives us numbers 0-47 directly, or use digits encoding
RESULT_BASE_SLOT = 14
RESULT_DIMS = 48   # 6 slots × 8 dims = 48 numbers direct

DETECT_LAYER = 13
DETECT_HEAD = 3
TAG_SCALE = 6.0     # stronger tag for cleaner detection

# Prompts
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
    W = layer.attn.c_attn.weight
    B = layer.attn.c_attn.bias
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
    margin = ((pos @ w).mean() - (neg @ w).mean()).item()
    return w, margin


def extract_math(text):
    text = text.lower().strip()
    m = re.search(r'(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)', text)
    if m:
        ops = {'+': 'ADD', '-': 'SUB', '*': 'MUL', '/': 'DIV'}
        return ops[m.group(2)], float(m.group(1)), float(m.group(3))
    numbers = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', text)]
    if len(numbers) >= 2:
        n1, n2 = numbers[0], numbers[1]
        if any(w in text for w in ['subtract', 'minus', 'take', 'left']): return 'SUB', n1, n2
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


# ═══ Phase A: Detector ═══

def phase_a(model):
    print(f"\n══ Phase A: L{DETECT_LAYER} h{DETECT_HEAD} arithmetic detector ══")
    math_outs = [o for p in MATH_PROMPTS if (o := capture_head(model, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    text_outs = [o for p in TEXT_PROMPTS if (o := capture_head(model, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    w, margin = fisher_lda(math_outs, text_outs)
    print(f"  Margin: {margin:.3f} (samples: {len(math_outs)} math, {len(text_outs)} text)")
    
    layer = model.transformer.h[DETECT_LAYER]
    W_proj = layer.attn.c_proj.weight
    hs = DETECT_HEAD * HEAD_DIM
    tag_start = OD + ARITH_SLOT * CONCEPT_DIM
    
    with torch.no_grad():
        for d in range(CONCEPT_DIM):
            W_proj[hs:hs+HEAD_DIM, tag_start + d] = w * TAG_SCALE
    
    # Verify
    for p in ["What is 2+2?", "3+5=", "The cat sat", "She went to store"]:
        cap = {}
        def mh():
            def fn(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                cap['t'] = h[0, -1, tag_start:tag_start+CONCEPT_DIM].mean().item()
            return fn
        hk = model.transformer.h[DETECT_LAYER].register_forward_hook(mh())
        with torch.no_grad(): model(tok.encode(p, return_tensors="pt"))
        hk.remove()
        print(f"  tag={cap.get('t',0):.2f} | {p}")
    
    return w


# ═══ Phase B: Hook with one-hot injection ═══

def make_hook(model, prompt_text):
    arith_start = OD + ARITH_SLOT * CONCEPT_DIM
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM  # start of one-hot dims
    
    state = {'fired': False, 'result': None, 'tag': 0.0}
    
    def hook(module, input, output):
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
                
                # One-hot: set dim[result] = TAG_SCALE, all others = 0
                with torch.no_grad():
                    # Clear all result dims
                    hidden[0, -1, result_base:result_base + RESULT_DIMS] = 0.0
                    # Set the one-hot position
                    if 0 <= result < RESULT_DIMS:
                        hidden[0, -1, result_base + result] = TAG_SCALE
                    else:
                        # Large number: encode as tens*10 + ones
                        # tens in first 10 dims, ones in next 10 dims
                        tens = result // 10
                        ones = result % 10
                        if tens < 10:
                            hidden[0, -1, result_base + tens] = TAG_SCALE
                            hidden[0, -1, result_base + 10 + ones] = TAG_SCALE
        
        return output
    
    return hook, state


# ═══ Phase C: One-hot relay ═══

def phase_c(model):
    """Each number gets dedicated neurons reading from its one-hot dim."""
    print(f"\n══ Phase C: One-hot result relay (L{LAYER_OUT1}) ══")
    
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM
    lr = model.transformer.h[LAYER_OUT1]
    
    NEURONS_PER_NUM = 8  # fewer neurons, one-hot is cleaner
    base_neuron = 4800
    
    with torch.no_grad():
        ri = 0
        for num in range(min(RESULT_DIMS, 30)):  # 0-29
            ttid = tok.encode(" " + str(num), add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(str(num), add_special_tokens=False)
            ttid = ttid[0]
            
            te = model.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            ns = base_neuron + ri * NEURONS_PER_NUM
            ne = ns + NEURONS_PER_NUM
            if ne >= NI: break
            
            # c_fc: read from ONE specific dim (one-hot position)
            dim_idx = result_base + num
            for ni in range(ns, ne):
                lr.mlp.c_fc.weight[dim_idx, ni] = 12.0  # strong read from one dim
                lr.mlp.c_fc.bias[ni] = -12.0 * 0.5  # threshold: fires when dim > 0.5
            
            # c_proj: output number token embedding
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, :OD] += td * 20.0 / NEURONS_PER_NUM
            
            # Erase: write negative back to clear the one-hot
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, dim_idx] += -1.0 / NEURONS_PER_NUM
            
            ri += 1
    
    print(f"  {ri} one-hot relays for numbers 0-{ri-1}")
    return ri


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
    print(f"  v36a2 Calculator Tests (One-Hot)")
    print(f"{'='*60}")
    
    passed = 0
    for prompt, expected, desc in TESTS:
        hook_fn, state = make_hook(model, prompt)
        h = model.transformer.h[DETECT_LAYER].register_forward_hook(hook_fn)
        preds = get_pred(model, prompt, k=10)
        h.remove()
        
        top10 = [x[0].strip().lower().replace(' ', '') for x in preds[:10]]
        hit = expected in top10
        
        print(f"  {'✓' if hit else '✗'} [{desc:>12}] {prompt}")
        print(f"    tag={state['tag']:.2f} hook={'→'+str(state['result']) if state['fired'] else 'NO'} "
              f"expect={expected} top5={[x[0] for x in preds[:5]]}")
        if hit: passed += 1
    
    # Control
    print(f"\n  Control:")
    ctrl_ok = 0
    for p in ["The cat sat on the mat", "She walked into the room", "The president said"]:
        hook_fn, state = make_hook(model, p)
        h = model.transformer.h[DETECT_LAYER].register_forward_hook(hook_fn)
        get_pred(model, p, k=1)
        h.remove()
        ok = not state['fired']
        print(f"  {'✓' if ok else '✗'} tag={state['tag']:.2f} | {p}")
        if ok: ctrl_ok += 1
    
    print(f"\n  Score: {passed}/{len(TESTS)} calc, {ctrl_ok}/3 ctrl")
    return passed


if __name__ == "__main__":
    print("v36a2 — Calculator (One-Hot Encoding)")
    print("=" * 60)
    t0 = time.time()
    model = load_model(); model.eval()
    print(f"Loaded ({time.time()-t0:.1f}s)")
    
    phase_a(model)
    phase_c(model)
    run_tests(model)
    
    print(f"\nTime: {time.time()-t0:.0f}s")
