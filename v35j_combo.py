
import os, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ["WRITE_SCALE"] = "4.0"

from v35_crossdim_attn import load_model, get_pred, get_prob, tok, OD, ND
from v35h_pipeline import fill_zeros_pipeline, TESTS

model = load_model(); model.eval()
fill_zeros_pipeline(model)

# Add cleanup hook at L23
layer23 = model.transformer.h[23]
def cleanup(module, inp, out):
    if isinstance(out, tuple):
        h = out[0].clone()
        h[..., OD:] = 0
        return (h,) + out[1:]
    h = out.clone()
    h[..., OD:] = 0
    return h
handle = layer23.register_forward_hook(cleanup)

# Test
cats = {}
for prompt, target, cat in TESTS:
    if cat not in cats: cats[cat] = [0,0]
    preds = get_pred(model, prompt, k=5)
    top3 = [x[0].lower().strip() for x in preds[:3]]
    prob = get_prob(model, prompt, target)
    if cat == "ctrl_neg":
        hit = not any(target.lower() in w for w in top3)
    else:
        hit = any(target.lower() in w for w in top3)
    cats[cat][1] += 1; cats[cat][0] += hit
    m = "V" if hit else "X"
    print(f"  {m} P={prob:>5.1%} [{cat:>8}] {prompt}")

for text, name in [
    ("The cat sat on the mat. She looked at birds.", "entity"),
    ("The president walked into the room and sat.", "neutral"),
]:
    ids = tok.encode(text, return_tensors="pt")
    with torch.no_grad(): ppl = torch.exp(model(ids, labels=ids).loss).item()
    print(f"  PPL({name}): {ppl:.1f}")

print(f"\nResults:")
for c,(h,t) in cats.items(): print(f"  {c:>10}: {h}/{t}")
