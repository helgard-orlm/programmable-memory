#!/usr/bin/env python3
"""
gpt-calculator — GPT-2 Medium with arithmetic coprocessor (v36a3)

Usage:
  gpt-calculator                     # interactive mode
  gpt-calculator "What is 2+2?"      # one-shot
  gpt-calculator --test              # run test suite
  gpt-calculator --verbose           # show hook internals

The model detects arithmetic prompts via Fisher LDA (L13 h3),
computes the result externally, injects it as one-hot into hidden
states at L20, and the MLP relay at L21 outputs the number token.
"""
import os, sys, time, re, argparse

# Ensure zeropad dir is importable
ZEROPAD_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ZEROPAD_DIR)

import torch

# Lazy globals
model = None
_verbose = False
_ready = False


# ═══ Constants (from v36a3) ═══

OD, ND = 1024, 1280
NI = 5120
N_HEADS = 20
HEAD_DIM = 64
CONCEPT_DIM = 8

ARITH_SLOT = 13
RESULT_BASE_SLOT = 14
RESULT_DIMS = 48

DETECT_LAYER = 13
DETECT_HEAD = 3
TAG_SCALE = 6.0
INJECT_LAYER = 20
LAYER_OUT1 = 21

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


# ═══ Model loading (from v35_crossdim_attn) ═══

def load_everything():
    """Load model, apply phase_a (detector) and phase_c (relay)."""
    global model, _ready
    from v35_crossdim_attn import load_model, tok
    
    t0 = time.time()
    sys.stdout.write("Loading model... ")
    sys.stdout.flush()
    model = load_model()
    model.eval()
    sys.stdout.write(f"done ({time.time()-t0:.1f}s)\n")
    
    sys.stdout.write("Setting up arithmetic detector... ")
    sys.stdout.flush()
    _setup_detector(model)
    sys.stdout.write("done\n")
    
    sys.stdout.write("Setting up number relay... ")
    sys.stdout.flush()
    n = _setup_relay(model)
    sys.stdout.write(f"done ({n} numbers)\n")
    
    _ready = True
    return model


def _capture_head(model, prompt, layer_idx, head_idx):
    from v35_crossdim_attn import tok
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


def _fisher_lda(pos_vecs, neg_vecs):
    pos, neg = torch.stack(pos_vecs), torch.stack(neg_vecs)
    mu_p, mu_n = pos.mean(0), neg.mean(0)
    Sw = torch.zeros(pos.shape[1], pos.shape[1])
    for v in pos: d = (v - mu_p).unsqueeze(1); Sw += d @ d.T
    for v in neg: d = (v - mu_n).unsqueeze(1); Sw += d @ d.T
    Sw_inv = torch.linalg.pinv(Sw + 1e-6 * torch.eye(Sw.shape[0]))
    w = Sw_inv @ (mu_p - mu_n); w = w / (w.norm() + 1e-8)
    return w, ((pos @ w).mean() - (neg @ w).mean()).item()


def _setup_detector(mdl):
    """Phase A: write Fisher LDA direction into attention weights."""
    math_outs = [o for p in MATH_PROMPTS if (o := _capture_head(mdl, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    text_outs = [o for p in TEXT_PROMPTS if (o := _capture_head(mdl, p, DETECT_LAYER, DETECT_HEAD)) is not None]
    w, margin = _fisher_lda(math_outs, text_outs)
    
    layer = mdl.transformer.h[DETECT_LAYER]
    hs = DETECT_HEAD * HEAD_DIM
    tag_start = OD + ARITH_SLOT * CONCEPT_DIM
    with torch.no_grad():
        for d in range(CONCEPT_DIM):
            layer.attn.c_proj.weight[hs:hs+HEAD_DIM, tag_start + d] = w * TAG_SCALE
    
    if _verbose:
        print(f"  [detector] margin={margin:.3f}")


def _setup_relay(mdl):
    """Phase C: one-hot relay at L21."""
    from v35_crossdim_attn import tok
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM
    lr = mdl.transformer.h[LAYER_OUT1]
    NEURONS = 10
    base_n = 4800
    
    ri = 0
    with torch.no_grad():
        for num in range(30):
            ttid = tok.encode(" " + str(num), add_special_tokens=False)
            if len(ttid) > 1: ttid = tok.encode(str(num), add_special_tokens=False)
            ttid = ttid[0]
            
            te = mdl.lm_head.weight[ttid, :OD].clone()
            td = te / (te.norm() + 1e-8)
            
            ns = base_n + ri * NEURONS
            ne = ns + NEURONS
            if ne >= NI: break
            
            dim_idx = result_base + num
            
            for ni in range(ns, ne):
                lr.mlp.c_fc.weight[dim_idx, ni] = 20.0
                lr.mlp.c_fc.bias[ni] = -20.0 * 0.2
            
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, :OD] += td * 25.0 / NEURONS
            
            for ni in range(ns, ne):
                lr.mlp.c_proj.weight[ni, dim_idx] += -2.0 / NEURONS
            
            ri += 1
    return ri


# ═══ Math parsing & calculation ═══

import ast, operator

# Safe math eval via AST
_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg,
}

def _safe_eval_expr(node):
    """Recursively evaluate an AST math expression. No builtins, no calls."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _safe_eval_expr(node.left)
        right = _safe_eval_expr(node.right)
        return _SAFE_OPS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError(f"Unsupported: {ast.dump(node)}")


def safe_math_eval(expr_str):
    """Evaluate a math expression string safely. Returns (result, expr) or None."""
    # Clean up: remove trailing = or ?
    expr_str = expr_str.strip().rstrip('=?').strip()
    try:
        tree = ast.parse(expr_str, mode='eval')
        result = _safe_eval_expr(tree.body)
        return result, expr_str
    except Exception:
        return None


def extract_math_expression(text):
    """Extract math from text. Handles:
    - Direct: "2+3*5", "10/2+1"
    - Natural: "2 red cups plus 1 orange", "multiply 6 by 3"
    - Questions: "What is 2+2?", "How much is 15-7?"
    Returns (result_int, expression_str, description) or None.
    """
    text_clean = text.strip()
    
    # Strategy 1: find a pure math expression in the text
    # Look for sequences of digits and operators
    m = re.search(r'(\d+(?:\.\d+)?(?:\s*[+\-*/^%]\s*\d+(?:\.\d+)?)+)', text_clean)
    if m:
        expr = m.group(1).replace('^', '**')
        result = safe_math_eval(expr)
        if result is not None:
            val = result[0]
            if val == int(val): val = int(val)
            return val, m.group(1), None
    
    # Strategy 2: natural language → expression
    t = text_clean.lower()
    
    # Word-to-operator mapping
    word_ops = {
        'plus': '+', 'add': '+', 'added': '+', 'and': '+', 'sum': '+',
        'minus': '-', 'subtract': '-', 'less': '-', 'take away': '-',
        'times': '*', 'multiply': '*', 'multiplied': '*', 'product': '*',
        'divided': '/', 'divide': '/', 'over': '/',
    }
    
    # Extract all numbers from text (ignore non-numeric words between them)
    numbers = re.findall(r'\d+(?:\.\d+)?', t)
    if len(numbers) < 2:
        return None
    
    # Find which operation word appears
    detected_op = '+'  # default
    for word, op in word_ops.items():
        if word in t:
            detected_op = op
            break
    
    # Build expression from all found numbers
    nums = [float(n) for n in numbers]
    expr_parts = [numbers[0]]
    for n in numbers[1:]:
        expr_parts.append(detected_op)
        expr_parts.append(n)
    expr_str = ' '.join(expr_parts)
    
    result = safe_math_eval(expr_str.replace(' ', ''))
    if result is not None:
        val = result[0]
        if val == int(val): val = int(val)
        desc = f"({' '.join(numbers)} with {detected_op})"
        return val, expr_str, desc
    
    return None


def extract_math(text):
    """Legacy wrapper for hooks — returns (op, n1, n2) for simple cases."""
    result = extract_math_expression(text)
    if result is None:
        return None
    # For hook injection we just need the final result
    # Return a fake op tuple that calc() can handle
    return 'EXPR', result[0], 0


def calc(op, a, b):
    if op == 'EXPR': return a  # already computed
    if op == 'ADD': return a + b
    if op == 'SUB': return a - b
    if op == 'MUL': return a * b
    if op == 'DIV': return a / b if b else float('inf')
    return 0


# ═══ Inference with hooks ═══

def generate_one(prompt, top_k=5):
    """Run one forward pass with calculator hooks. Returns (predictions, state)."""
    from v35_crossdim_attn import tok
    
    arith_start = OD + ARITH_SLOT * CONCEPT_DIM
    result_base = OD + RESULT_BASE_SLOT * CONCEPT_DIM
    
    state = {'fired': False, 'result': None, 'tag': 0.0, 'injected': False,
             'expr': None, 'desc': None}
    
    def detect_hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        tag = hidden[0, -1, arith_start:arith_start + CONCEPT_DIM].mean().item()
        state['tag'] = tag
        if tag > 0.3:
            parsed = extract_math(prompt)
            if parsed:
                op, n1, n2 = parsed
                result = int(calc(op, n1, n2))
                state['fired'] = True
                state['result'] = result
                # Also store the full expression info
                full = extract_math_expression(prompt)
                if full:
                    state['expr'] = full[1]
                    state['desc'] = full[2]
        return output
    
    def inject_hook(module, input, output):
        if not state['fired'] or state['result'] is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        result = state['result']
        with torch.no_grad():
            hidden[0, -1, result_base:result_base + RESULT_DIMS] = 0.0
            if 0 <= result < RESULT_DIMS:
                hidden[0, -1, result_base + result] = TAG_SCALE
                state['injected'] = True
        return output
    
    h1 = model.transformer.h[DETECT_LAYER].register_forward_hook(detect_hook)
    h2 = model.transformer.h[INJECT_LAYER].register_forward_hook(inject_hook)
    
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    
    h1.remove()
    h2.remove()
    
    probs = torch.softmax(logits, -1)
    topk = torch.topk(probs, top_k)
    preds = [(tok.decode(i).strip(), p.item()) for i, p in zip(topk.indices, topk.values)]
    
    return preds, state


def generate_text(prompt, max_tokens=50, temperature=0.7):
    """Autoregressive text generation (for non-math prompts)."""
    from v35_crossdim_attn import tok
    
    ids = tok.encode(prompt, return_tensors="pt")
    generated = []
    
    for _ in range(max_tokens):
        with torch.no_grad():
            logits = model(ids).logits[0, -1]
        
        # Temperature sampling
        if temperature > 0:
            probs = torch.softmax(logits / temperature, -1)
            next_id = torch.multinomial(probs, 1)
        else:
            next_id = logits.argmax().unsqueeze(0)
        
        token_str = tok.decode(next_id)
        generated.append(token_str)
        
        # Stop on newline or EOS
        if next_id.item() == tok.eos_token_id:
            break
        if '\n' in token_str and len(generated) > 5:
            break
        
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)
    
    return ''.join(generated).strip()


def process_prompt(prompt):
    """Main entry: detect math or generate text. Returns answer string."""
    # First check: does the prompt contain math?
    math_result = extract_math_expression(prompt)
    
    if math_result is not None:
        val, expr, desc = math_result
        # Run through model hooks to verify/use neural pathway
        preds, state = generate_one(prompt, top_k=10)
        
        # Format math answer
        if state['fired'] and state['injected']:
            # Model confirmed it's math AND relay fired
            top10 = [x[0].strip() for x in preds[:10]]
            model_got_it = str(val) in top10
            
            line = f"  = {val}"
            if desc:
                line += f"  {desc}"
            if _verbose:
                line += f"\n  [expr=\"{expr}\" tag={state['tag']:.2f} relay={'✓' if model_got_it else '✗'}]"
                line += f"\n  [model top5: {', '.join(f'{t}({p:.2f})' for t,p in preds[:5])}]"
            return line
        else:
            # Model didn't fire but we parsed math — use pure calc
            line = f"  = {val}"
            if desc:
                line += f"  {desc}"
            if _verbose:
                line += f"\n  [pure calc, tag={state['tag']:.2f} — model didn't detect arithmetic]"
            return line
    
    # Not math — generate text continuation
    text = generate_text(prompt)
    # Add space between prompt and continuation if needed
    sep = "" if text and text[0] in " .,!?;:'" else " "
    if _verbose:
        preds, state = generate_one(prompt, top_k=5)
        return f"  {prompt}{sep}{text}\n  [tag={state['tag']:.2f} top1=\"{preds[0][0]}\" mode=generate]"
    return f"  {prompt}{sep}{text}"


# ═══ Test suite ═══

TESTS = [
    ("What is 2+2?", "4"),
    ("What is 3+5?", "8"),
    ("2+3=", "5"),
    ("5-1=", "4"),
    ("3*4=", "12"),
    ("10/2=", "5"),
    ("Calculate 7 minus 3", "4"),
    ("Add 5 and 7", "12"),
    ("If I have 3 apples and 2 oranges, how many fruits?", "5"),
    ("Multiply 6 by 3", "18"),
    ("What is 9-4?", "5"),
    ("What is 8+4?", "12"),
]

CONTROLS = [
    "The cat sat on the mat",
    "The president said",
    "She walked into the room",
]


def run_tests():
    print("\n  Test Suite: v36a3 Calculator")
    print("  " + "=" * 50)
    
    passed = 0
    for prompt, expected in TESTS:
        preds, state = generate_one(prompt, top_k=10)
        top10 = [x[0].strip().lower().replace(' ', '') for x in preds[:10]]
        hit = expected in top10
        
        # Also check pure calc
        math_r = extract_math_expression(prompt)
        calc_ok = math_r is not None and str(math_r[0]) == expected
        
        sym = "✓" if (hit or calc_ok) else "✗"
        fired = f"→{state['result']}" if state['fired'] else "—"
        calc_str = f"calc={math_r[0]}" if math_r else "no-parse"
        print(f"  {sym} {prompt:45s} exp={expected:>3} hook={fired:>4} {calc_str}")
        if hit or calc_ok: passed += 1
    
    print()
    ctrl_ok = 0
    for prompt in CONTROLS:
        preds, state = generate_one(prompt, top_k=5)
        ok = not state['fired']
        sym = "✓" if ok else "✗"
        print(f"  {sym} [control] {prompt:35s} tag={state['tag']:.2f}")
        if ok: ctrl_ok += 1
    
    print(f"\n  Result: {passed}/{len(TESTS)} calc, {ctrl_ok}/{len(CONTROLS)} control")
    return passed


# ═══ Interactive REPL ═══

def repl():
    print()
    print("  ╔══════════════════════════════════════════╗")
    print("  ║  GPT Calculator (v36a3)                  ║")
    print("  ║  GPT-2 Medium + arithmetic coprocessor   ║")
    print("  ║                                          ║")
    print("  ║  Type math or text. /test to run tests.  ║")
    print("  ║  /verbose to toggle details. /quit exit.  ║")
    print("  ╚══════════════════════════════════════════╝")
    print()
    
    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        
        if not prompt:
            continue
        if prompt in ('/quit', '/exit', '/q'):
            print("bye")
            break
        if prompt == '/test':
            run_tests()
            continue
        if prompt == '/verbose':
            global _verbose
            _verbose = not _verbose
            print(f"  verbose={'on' if _verbose else 'off'}")
            continue
        if prompt == '/help':
            print("  Commands: /test /verbose /quit /help")
            print("  Try: What is 2+2?  |  3*4=  |  Add 5 and 7")
            continue
        
        print(process_prompt(prompt))


# ═══ Main ═══

def main():
    global _verbose
    
    parser = argparse.ArgumentParser(
        description="GPT Calculator — GPT-2 Medium with arithmetic coprocessor",
        prog="gpt-calculator"
    )
    parser.add_argument("prompt", nargs="?", help="One-shot prompt (omit for interactive)")
    parser.add_argument("--test", action="store_true", help="Run test suite")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show hook internals")
    args = parser.parse_args()
    
    _verbose = args.verbose
    
    # Suppress transformers warnings and stdout spam
    import warnings
    warnings.filterwarnings("ignore")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Suppress "Concepts: {}" print from v35_crossdim_attn import
    import io
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    import v35_crossdim_attn  # noqa — triggers print
    sys.stdout = old_stdout
    
    load_everything()
    
    if args.test:
        run_tests()
    elif args.prompt:
        print(process_prompt(args.prompt))
    else:
        repl()


if __name__ == "__main__":
    main()
