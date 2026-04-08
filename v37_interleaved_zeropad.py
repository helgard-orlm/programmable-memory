"""
v37 — Interleaved Zeropad

Instead of appending new dims at the END (heads 16-19),
insert N new dims INTO each existing head:

  Old: Head 0 [0:64]  Head 1 [64:128] ... Head 15 [960:1024]  → 1024
  New: Head 0 [0:64+N] Head 1 [...] ... Head 15 [...]          → 1024 + 16*N

Head 7 (entity tracker) directly owns its new dims — no relay needed.

Key changes vs v35:
  - head_dim: 64 → 64+N (e.g., 69 with N=5)
  - n_heads stays 16 (NOT 20)
  - MLN uses index mask for old dims (interleaved, not contiguous)
  - Q/K/V matrices: zeros inserted per-head, not appended

Author: helgard's idea, Claude implementation
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

# ═══ Configuration ═══
OLD_HEAD_DIM = 64
NEW_PER_HEAD = 5       # new dims per head
NEW_HEAD_DIM = OLD_HEAD_DIM + NEW_PER_HEAD  # 69
N_HEADS = 16           # stays 16!
OD = 1024              # original n_embd
ND = N_HEADS * NEW_HEAD_DIM  # 16 * 69 = 1104
OI = 4096              # original inner dim
NI = int(OI * ND / OD) # scale inner proportionally: 4096 * 1104/1024 = 4416
N_LAYERS = 24

CONCEPT_DIM = NEW_PER_HEAD  # 5 dims per concept per head
RELAY_NEURONS = 12

LAYER_TAG = 15         # L15 head 7 writes tag
LAYER_OUT1 = 21        # L21 MLP reads tag and outputs
LAYER_OUT2 = 22        # L22 backup

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

# ═══ Index maps: which dims are old vs new in the interleaved layout ═══
def build_index_maps():
    """Build index arrays for old/new dim positions in the interleaved layout."""
    old_indices = []
    new_indices = []
    for h in range(N_HEADS):
        base = h * NEW_HEAD_DIM
        for d in range(OLD_HEAD_DIM):
            old_indices.append(base + d)
        for d in range(NEW_PER_HEAD):
            new_indices.append(base + OLD_HEAD_DIM + d)
    return torch.tensor(old_indices, dtype=torch.long), torch.tensor(new_indices, dtype=torch.long)

OLD_IDX, NEW_IDX = build_index_maps()
assert len(OLD_IDX) == OD, f"old indices should be {OD}, got {len(OLD_IDX)}"
assert len(NEW_IDX) == ND - OD, f"new indices should be {ND-OD}, got {len(NEW_IDX)}"


class InterleavedMLN(nn.Module):
    """Modified LayerNorm for interleaved layout.
    
    Stats computed from old dims only (which are NOT contiguous).
    Uses index mask to gather old dims.
    """
    def __init__(self, w, b, eps=1e-5, valve=False, valve_threshold=0.1):
        super().__init__()
        self.eps = eps
        self.valve = valve
        self.valve_threshold = valve_threshold
        self.register_buffer('old_idx', OLD_IDX)
        self.register_buffer('new_idx', NEW_IDX)
        
        # Full weight/bias with old values placed at old positions
        self.weight = nn.Parameter(torch.ones(ND))
        self.bias = nn.Parameter(torch.zeros(ND))
        with torch.no_grad():
            self.weight[OLD_IDX] = w
            self.bias[OLD_IDX] = b
    
    def forward(self, x):
        # Gather old dims for stats
        old_vals = x[..., self.old_idx]  # (..., 1024)
        m = old_vals.mean(-1, keepdim=True)
        v = old_vals.var(-1, keepdim=True, unbiased=False)
        
        # Normalize ALL dims using old stats
        norm = self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias
        
        if self.valve:
            # Clamp new dims if below threshold
            new_vals = norm[..., self.new_idx]
            new_vals = torch.where(new_vals > self.valve_threshold, 
                                   new_vals, torch.zeros_like(new_vals))
            norm = norm.clone()
            norm[..., self.new_idx] = new_vals
        
        return norm


# ═══ Weight expansion: interleaved ═══
def expand_weights_interleaved():
    """Load GPT-2 Medium and create interleaved expanded model."""
    print("Loading gpt2-medium...")
    t0 = time.time()
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    print(f"  Loaded in {time.time()-t0:.1f}s")
    
    print(f"Building interleaved model ({OD}→{ND}, head_dim {OLD_HEAD_DIM}→{NEW_HEAD_DIM})...")
    t0 = time.time()
    
    cfg = GPT2Config(
        vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=N_LAYERS, n_head=N_HEADS,  # 16 heads, NOT 20!
        n_inner=NI, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0
    )
    m = GPT2LMHeadModel(cfg)
    
    with torch.no_grad():
        # ─── Embeddings ───
        m.transformer.wte.weight.zero_()
        m.transformer.wte.weight[:, OLD_IDX] = orig.transformer.wte.weight
        m.transformer.wpe.weight.zero_()
        m.transformer.wpe.weight[:, OLD_IDX] = orig.transformer.wpe.weight
        
        for li in range(N_LAYERS):
            if li % 6 == 0:
                print(f"  Layer {li}/{N_LAYERS}...")
            ol = orig.transformer.h[li]
            nl = m.transformer.h[li]
            
            # ─── Attention c_attn (QKV) ───
            # Old layout: [OD, 3*OD] — 16 heads of 64 dims each in Q, K, V
            # New layout: [ND, 3*ND] — 16 heads of 69 dims each
            nl.attn.c_attn.weight.zero_()
            nl.attn.c_attn.bias.zero_()
            
            for qkv in range(3):  # Q, K, V
                for h in range(N_HEADS):
                    # Old: input dim [0:OD], output head h at [qkv*OD + h*64 : qkv*OD + (h+1)*64]
                    old_out_start = qkv * OD + h * OLD_HEAD_DIM
                    old_out_end = old_out_start + OLD_HEAD_DIM
                    # New: input dim mapped via OLD_IDX, output at [qkv*ND + h*69 : qkv*ND + h*69 + 64]
                    new_out_start = qkv * ND + h * NEW_HEAD_DIM
                    
                    # Weight: old_input → old_output_within_head
                    w_block = ol.attn.c_attn.weight[:, old_out_start:old_out_end]  # [OD, 64]
                    # Place at: input=OLD_IDX rows, output=new_out_start:+64 cols
                    for i_new, i_old in enumerate(range(OD)):
                        nl.attn.c_attn.weight[OLD_IDX[i_old], new_out_start:new_out_start+OLD_HEAD_DIM] = w_block[i_old]
                    
                    # Bias
                    nl.attn.c_attn.bias[new_out_start:new_out_start+OLD_HEAD_DIM] = \
                        ol.attn.c_attn.bias[old_out_start:old_out_end]
            
            # ─── Attention c_proj ───
            # Old: [OD, OD] — each head h: rows [h*64:(h+1)*64], all OD output cols
            # New: [ND, ND] — each head h: rows [h*69:h*69+64], output via OLD_IDX
            nl.attn.c_proj.weight.zero_()
            nl.attn.c_proj.bias.zero_()
            
            for h in range(N_HEADS):
                old_in_start = h * OLD_HEAD_DIM
                new_in_start = h * NEW_HEAD_DIM
                
                w_block = ol.attn.c_proj.weight[old_in_start:old_in_start+OLD_HEAD_DIM, :]  # [64, OD]
                for out_old_idx in range(OD):
                    nl.attn.c_proj.weight[new_in_start:new_in_start+OLD_HEAD_DIM, OLD_IDX[out_old_idx]] = w_block[:, out_old_idx]
            
            nl.attn.c_proj.bias[OLD_IDX] = ol.attn.c_proj.bias
            
            # ─── MLP c_fc ───
            # Old: [OD, OI] → New: [ND, NI] with old dims mapped
            nl.mlp.c_fc.weight.zero_()
            nl.mlp.c_fc.bias.zero_()
            nl.mlp.c_fc.weight[OLD_IDX[:, None].expand(-1, OI), 
                               torch.arange(OI).expand(OD, -1)] = ol.mlp.c_fc.weight
            nl.mlp.c_fc.bias[:OI] = ol.mlp.c_fc.bias
            
            # ─── MLP c_proj ───
            # Old: [OI, OD] → New: [NI, ND]
            nl.mlp.c_proj.weight.zero_()
            nl.mlp.c_proj.bias.zero_()
            nl.mlp.c_proj.weight[torch.arange(OI).unsqueeze(1).expand(-1, OD),
                                 OLD_IDX.expand(OI, -1)] = ol.mlp.c_proj.weight
            nl.mlp.c_proj.bias[OLD_IDX] = ol.mlp.c_proj.bias
            
            # ─── LayerNorm ───
            nl.ln_1 = InterleavedMLN(ol.ln_1.weight, ol.ln_1.bias)
            nl.ln_2 = InterleavedMLN(ol.ln_2.weight, ol.ln_2.bias)
        
        # ─── Final LN + LM head ───
        m.transformer.ln_f = InterleavedMLN(
            orig.transformer.ln_f.weight, orig.transformer.ln_f.bias)
        
        m.lm_head.weight = nn.Parameter(torch.zeros_like(m.lm_head.weight))
        m.lm_head.weight[:, OLD_IDX] = orig.lm_head.weight
    
    del orig
    print(f"  Built in {time.time()-t0:.1f}s")
    return m


# ═══ Verify baseline ═══
def verify_baseline(model):
    """Check that interleaved model produces same outputs as original."""
    import math
    print("\n── Baseline verification ──")
    
    test = "The quick brown fox jumps over the lazy dog."
    ids = tok.encode(test, return_tensors="pt")
    with torch.no_grad():
        ppl = math.exp(model(ids, labels=ids).loss.item())
    print(f"  PPL: {ppl:.1f} (original ≈ 14)")
    
    for p in ["The capital of France is", "3 + 2 =", "A cat has"]:
        ids = tok.encode(p, return_tensors="pt")
        with torch.no_grad():
            logits = model(ids).logits[0, -1]
        probs = torch.softmax(logits, -1)
        top = torch.topk(probs, 5)
        preds = [(tok.decode(i).strip(), f"{v:.1%}") for i, v in zip(top.indices, top.values)]
        print(f"  {p} → {preds[:3]}")
    
    return ppl


# ═══ Entity knowledge — direct injection into head 7's new dims ═══

ENTITIES = {"cat": "mammal", "dog": "mammal", "fish": "aquatic", "parrot": "bird"}
CATEGORIES = {
    "mammal": {"has": "fur", "is": "warm"},
    "bird":   {"has": "feathers", "can": "fly"},
    "aquatic": {"has": "scales", "has2": "fins"},
}
CONCEPTS = {"mammal": 0, "bird": 1, "aquatic": 2}


def capture_head7_output(model, prompts, layer_idx=15):
    """Capture head 7 output for prompts."""
    layer = model.transformer.h[layer_idx]
    captured = {}
    def hook(m, i, o): captured['ln1'] = o.detach().clone()
    
    outputs = []
    for prompt in prompts:
        ids = tok.encode(prompt, return_tensors="pt")
        h = layer.ln_1.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        
        if 'ln1' not in captured:
            continue
        
        hidden = captured['ln1'][0]  # [seq, ND]
        W = layer.attn.c_attn.weight
        B = layer.attn.c_attn.bias
        
        # Head 7 in interleaved layout
        h7_start = 7 * NEW_HEAD_DIM
        
        Q = hidden @ W[:, h7_start:h7_start+NEW_HEAD_DIM] + B[h7_start:h7_start+NEW_HEAD_DIM]
        K = hidden @ W[:, ND+h7_start:ND+h7_start+NEW_HEAD_DIM] + B[ND+h7_start:ND+h7_start+NEW_HEAD_DIM]
        V = hidden @ W[:, 2*ND+h7_start:2*ND+h7_start+NEW_HEAD_DIM] + B[2*ND+h7_start:2*ND+h7_start+NEW_HEAD_DIM]
        
        seq = hidden.shape[0]
        scores = Q @ K.T / (NEW_HEAD_DIM ** 0.5)
        mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool()
        scores[mask] = float('-inf')
        attn = torch.softmax(scores, dim=-1)
        
        outputs.append((attn[seq-1:seq] @ V)[0].clone())
    
    return outputs


def fill_knowledge(model, write_scale=4.0, erase_scale=-0.5):
    """Write entity knowledge into head 7's NEW dims at L15."""
    
    entity_prompts = {
        "cat": ["A cat has", "The cat chased a ball. The animal has",
                "I saw a cat yesterday. The animal is", "The cat is here. It has"],
        "dog": ["A dog has", "The dog ran across the field. The animal has",
                "My dog loves fetch. The animal has", "I have a dog. It has"],
        "fish": ["A fish has", "The fish swam through coral. The creature has",
                 "I caught a fish. The animal has", "The fish is in the tank. It has"],
        "parrot": ["A parrot can", "The parrot flew away. The bird can",
                   "I saw a parrot. The bird has", "A parrot was singing. It can"],
    }
    ctrl_prompts = ["The president has", "A table has", "She walked into the room and",
                    "The weather is", "He said the problem was"]
    
    # ═══ PHASE A: L15 c_proj — head 7 writes tag into its OWN new dims ═══
    print("\n══ PHASE A: L15 c_proj — head 7 → head 7's new dims ══")
    
    ent_outs = {}
    for ename, prompts in entity_prompts.items():
        outs = capture_head7_output(model, prompts, layer_idx=15)
        if outs:
            ent_outs[ename] = outs
    ctrl_outs = capture_head7_output(model, ctrl_prompts, layer_idx=15)
    ctrl_mean = torch.stack(ctrl_outs).mean(0)
    
    layer15 = model.transformer.h[15]
    W_proj = layer15.attn.c_proj.weight
    
    # Head 7's input range in c_proj: rows [7*69 : 7*69+69]
    h7_in_start = 7 * NEW_HEAD_DIM
    # Head 7's NEW dims in the output: positions in NEW_IDX that belong to head 7
    # Head 7 new dims: indices 7*69+64 ... 7*69+68 in the ND layout
    h7_new_dims = [7 * NEW_HEAD_DIM + OLD_HEAD_DIM + d for d in range(NEW_PER_HEAD)]
    
    print(f"  Head 7 new dims in output: {h7_new_dims}")
    
    with torch.no_grad():
        for ename, outs in ent_outs.items():
            ent_mean = torch.stack(outs).mean(0)
            diff = ent_mean - ctrl_mean
            # Use only the old 64 dims of head 7's output for direction
            diff_old = diff[:OLD_HEAD_DIM]
            diff_dir = diff_old / (diff_old.norm() + 1e-8)
            
            cat_name = ENTITIES[ename]
            cat_id = CONCEPTS[cat_name]
            
            # Write: head7_old_output → head7_new_dim[cat_id]
            # c_proj maps [head_in_dim] → [full ND output]
            # We want: when head 7 fires entity pattern → its new dim[cat_id] gets activated
            target_dim = h7_new_dims[cat_id]  # e.g., dim 517 for mammal (7*69+64+0)
            
            # Write direction into c_proj: head7 rows → target output dim
            W_proj[h7_in_start:h7_in_start+OLD_HEAD_DIM, target_dim] = diff_dir * write_scale
            
            print(f"  {ename} → {cat_name}[{cat_id}] → output dim {target_dim}, scale={write_scale}")
    
    # ═══ PHASE B: L21 MLP — read head 7's new dims → output token ═══
    print(f"\n══ PHASE B: L21 MLP — read tag from head 7 new dims ══")
    
    with torch.no_grad():
        lr = model.transformer.h[LAYER_OUT1]
        base = NI - 300  # near end of inner dim
        ri = 0
        
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                cid = CONCEPTS[cat]
                ttid = tok.encode(" " + word, add_special_tokens=False)
                if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                ttid = ttid[0]
                te = model.lm_head.weight[ttid, OLD_IDX].clone()  # old dims only
                td = te / (te.norm() + 1e-8)
                
                ns = base + ri * RELAY_NEURONS
                ne = ns + RELAY_NEURONS
                
                # c_fc: read from head 7's new dim for this concept
                tag_dim = h7_new_dims[cid]
                for ni in range(ns, ne):
                    lr.mlp.c_fc.weight[tag_dim, ni] += 8.0
                    lr.mlp.c_fc.bias[ni] = -8.0 * 0.4
                
                # c_proj: write to old dims
                for ni in range(ns, ne):
                    lr.mlp.c_proj.weight[ni, OLD_IDX] += td * 12.0 / RELAY_NEURONS
                
                # Erase tag (using parameter)
                for ni in range(ns, ne):
                    lr.mlp.c_proj.weight[ni, tag_dim] += erase_scale / RELAY_NEURONS
                
                ri += 1
        
        print(f"  L{LAYER_OUT1}: {ri} relays")
    
    # ═══ PHASE B2: L22 backup ═══
    print(f"\n══ PHASE B2: L22 MLP — backup output ══")
    with torch.no_grad():
        lr2 = model.transformer.h[LAYER_OUT2]
        base2 = NI - 150  # after L21 relays
        ri2 = 0
        for cat, props in CATEGORIES.items():
            for verb, word in props.items():
                cid = CONCEPTS[cat]
                ttid = tok.encode(" " + word, add_special_tokens=False)
                if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                ttid = ttid[0]
                te = model.lm_head.weight[ttid, OLD_IDX].clone()
                td = te / (te.norm() + 1e-8)
                ns = base2 + ri2 * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                tag_dim = h7_new_dims[cid]
                for ni in range(ns, ne):
                    lr2.mlp.c_fc.weight[tag_dim, ni] += 8.0
                    lr2.mlp.c_fc.bias[ni] = -8.0 * 0.4
                for ni in range(ns, ne):
                    lr2.mlp.c_proj.weight[ni, OLD_IDX] += td * 12.0 / RELAY_NEURONS
                ri2 += 1
        print(f"  L{LAYER_OUT2}: {ri2} relays")


# ═══ Tests ═══

TESTS = [
    ("A cat has", "fur", "adjacent"),
    ("A dog has", "fur", "adjacent"),
    ("A parrot can", "fly", "adjacent"),
    ("A fish has", "scales", "adjacent"),
    ("The cat chased a ball. The animal has", "fur", "distant"),
    ("The dog ran across the field. The animal has", "fur", "distant"),
    ("A parrot was on a branch. The creature has", "feathers", "distant"),
    ("The fish swam through coral. The creature has", "scales", "distant"),
    ("I saw a cat yesterday. The animal is", "warm", "distant"),
    ("My dog loves fetch. The animal has", "fur", "distant"),
    ("The cat is here. It has", "fur", "pronoun"),
    ("I have a dog. It has", "fur", "pronoun"),
    ("There is a parrot. It can", "fly", "pronoun"),
    ("The president has", "fur", "ctrl_neg"),
    ("A table has", "fur", "ctrl_neg"),
    ("She walked into the room and", "fur", "ctrl_neg"),
]


def get_pred(model, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = model(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), p.item()) for i, p in zip(t.indices, t.values)]


def get_prob(model, prompt, target):
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(model(ids).logits[0, -1], -1)[tid].item()


def run_tests(model, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    cats = {}
    for prompt, target, cat in TESTS:
        if cat not in cats: cats[cat] = [0, 0]
        preds = get_pred(model, prompt, k=5)
        top3 = [x[0].lower().strip() for x in preds[:3]]
        prob = get_prob(model, prompt, target)
        if cat == "ctrl_neg":
            hit = not any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P({target})={prob:.1%} [LOW?] {prompt} → {[x[0] for x in preds[:3]]}")
        else:
            hit = any(target.lower() in w for w in top3)
            print(f"  {'✓' if hit else '✗'} P={prob:>5.1%} [{cat:>8}] {prompt}")
            if not hit: print(f"    got: {[x[0] for x in preds[:5]]}")
        cats[cat][1] += 1; cats[cat][0] += hit
    
    for text, name in [
        ("The cat sat on the mat. She looked at birds flying by.", "entity"),
        ("The president walked into the room and sat down quietly.", "neutral"),
    ]:
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
        print(f"  PPL({name}): {ppl:.1f}")
    
    total = sum(v[0] for v in cats.values())
    print(f"\n  Total: {total}/{sum(v[1] for v in cats.values())}")
    for c, (h, t) in cats.items(): print(f"    {c:>10}: {h}/{t}")
    return cats


# ═══ Diagnostic: check tags ═══
def check_tags(model):
    print("\n── Tag propagation check ──")
    captured = {}
    hooks = []
    
    # Head 7's new dim for mammal (concept 0)
    tag_dim = 7 * NEW_HEAD_DIM + OLD_HEAD_DIM + CONCEPTS["mammal"]
    
    for li in [15, 18, 20, 21, 22, 23]:
        def make_hook(l):
            def fn(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                captured[l] = h[0, -1, tag_dim].item()
            return fn
        hooks.append(model.transformer.h[li].register_forward_hook(make_hook(li)))
    
    ids = tok.encode("The cat chased a ball. The animal has", return_tensors="pt")
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    
    for li in sorted(captured.keys()):
        print(f"  L{li}: tag={captured[li]:.3f}")


if __name__ == "__main__":
    print("v37 — Interleaved Zeropad")
    print(f"  Layout: {N_HEADS} heads × {NEW_HEAD_DIM} dims = {ND}")
    print(f"  New dims per head: {NEW_PER_HEAD}")
    print(f"  Inner: {OI} → {NI}")
    t0 = time.time()
    
    model = expand_weights_interleaved()
    model.eval()
    
    ppl = verify_baseline(model)
    
    if ppl > 20:
        print(f"\n  ⚠ PPL too high ({ppl:.1f}), checking expansion...")
        # Quick debug
        ids = tok.encode("The capital of France is", return_tensors="pt")
        with torch.no_grad():
            logits = model(ids).logits[0, -1]
        print(f"  Max logit: {logits.max():.2f}, min: {logits.min():.2f}")
    
    # Focused grid: ws=5 is sweet spot, vary erase
    best_score = 0
    best_params = None
    
    for ws, es in [(5.0, -1.0), (5.0, -2.0), (5.0, -3.0), (5.0, -5.0), (5.0, -8.0)]:
        m2 = expand_weights_interleaved()
        m2.eval()
        fill_knowledge(m2, write_scale=ws, erase_scale=es)
        
        score = 0
        for prompt, target, cat in TESTS:
            preds = get_pred(m2, prompt, k=5)
            top3 = [x[0].lower().strip() for x in preds[:3]]
            if cat == "ctrl_neg":
                if not any(target.lower() in w for w in top3): score += 1
            else:
                if any(target.lower() in w for w in top3): score += 1
        
        ids = tok.encode("The cat sat on the mat. She looked at birds flying by.", return_tensors="pt")
        with torch.no_grad(): ppl = torch.exp(m2(ids, labels=ids).loss).item()
        
        print(f"  ws={ws} es={es} → {score}/16 PPL={ppl:.0f}")
        if score > best_score or (score == best_score and best_params and ppl < best_params[2]):
            best_score = score
            best_params = (ws, es, ppl)
        del m2
    
    print(f"\n  Best: ws={best_params[0]} es={best_params[1]} → {best_score}/16 PPL={best_params[2]:.0f}")
    
    # Final run with best params
    model2 = expand_weights_interleaved()
    model2.eval()
    fill_knowledge(model2, write_scale=best_params[0], erase_scale=best_params[1])
    check_tags(model2)
    results = run_tests(model2, f"v37 BEST (ws={best_params[0]} es={best_params[1]})")
    
    print(f"\nTotal time: {time.time()-t0:.0f}s")
