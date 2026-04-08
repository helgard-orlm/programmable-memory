"""
Proof of concept: zero-pad GPT-2 (2-layer) 768→960, fine-tune new dims.
2 layers = fast enough for N100 CPU. Proves the principle.
"""
import torch, torch.nn as nn, math, copy, time

OD, ND = 768, 960
OI, NI = 3072, 3840
OH, NH = 12, 15

WIKI = """Parrot Security OS is a Debian-based Linux distribution designed for security and privacy. It was created by Lorenzo Faletra in 2013. Parrot includes over 600 tools for penetration testing and forensics. The mascot is a green parrot named Pappagallo."""

class MLN(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight, self.bias = nn.Parameter(w), nn.Parameter(b)
    def forward(self, x):
        a = x[..., :self.ad]
        m = a.mean(-1, keepdim=True)
        v = a.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

def zp1(t, o, n):
    r = torch.zeros(n, dtype=t.dtype); r[:o] = t; return r
def zp2(t, or_, nr, oc, nc):
    r = torch.zeros(nr, nc, dtype=t.dtype); r[:or_, :oc] = t; return r
def zpe(w, od, nd):
    r = torch.zeros(w.shape[0], nd, dtype=w.dtype); r[:, :od] = w; return r

def build_expanded(orig_model):
    from transformers import GPT2LMHeadModel
    sd = orig_model.state_dict()
    cfg = copy.deepcopy(orig_model.config)
    cfg.n_embd, cfg.n_head, cfg.n_inner = ND, NH, NI
    m = GPT2LMHeadModel(cfg)
    ns = {}
    for name, p in sd.items():
        if name in ("transformer.wte.weight", "transformer.wpe.weight"):
            ns[name] = zpe(p, OD, ND)
        elif "ln_" in name or "ln_f" in name:
            ns[name] = zp1(p, OD, ND)
        elif "c_attn.weight" in name:
            w = torch.zeros(ND, 3*ND, dtype=p.dtype)
            for b in range(3): w[:OD, b*ND:b*ND+OD] = p[:, b*OD:(b+1)*OD]
            ns[name] = w
        elif "c_attn.bias" in name:
            b2 = torch.zeros(3*ND, dtype=p.dtype)
            for b in range(3): b2[b*ND:b*ND+OD] = p[b*OD:(b+1)*OD]
            ns[name] = b2
        elif "c_proj.weight" in name and "attn" in name:
            ns[name] = zp2(p, OD, ND, OD, ND)
        elif "c_proj.bias" in name and "attn" in name:
            ns[name] = zp1(p, OD, ND)
        elif "mlp.c_fc.weight" in name:
            ns[name] = zp2(p, OD, ND, OI, NI)
        elif "mlp.c_fc.bias" in name:
            ns[name] = zp1(p, OI, NI)
        elif "mlp.c_proj.weight" in name:
            ns[name] = zp2(p, OI, NI, OD, ND)
        elif "mlp.c_proj.bias" in name:
            ns[name] = zp1(p, OD, ND)
        elif name == "lm_head.weight":
            ns[name] = ns["transformer.wte.weight"]
        else:
            ns[name] = p
    m.load_state_dict(ns, strict=False)
    # Replace LayerNorm
    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.LayerNorm) and mod.normalized_shape[0] == ND:
            parts = name.rsplit('.', 1)
            parent = m
            for pp in parts[0].split('.'): parent = getattr(parent, pp)
            setattr(parent, parts[1], MLN(mod.weight.data.clone(), mod.bias.data.clone(), OD, mod.eps))
    return m

def main():
    from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
    t0 = time.time()

    # --- Step 1: Create 2-layer GPT-2 with pretrained weights ---
    print("Loading pretrained GPT-2 (full 12-layer)...")
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    full = GPT2LMHeadModel.from_pretrained("gpt2")
    
    # Create 2-layer config from full model
    cfg2 = GPT2Config(n_embd=768, n_head=12, n_inner=3072, n_layer=2,
                      vocab_size=50257, n_positions=1024)
    orig = GPT2LMHeadModel(cfg2)
    
    # Copy first 2 layers from pretrained
    orig_sd = orig.state_dict()
    full_sd = full.state_dict()
    new_sd = {}
    for k in orig_sd:
        if k in full_sd:
            new_sd[k] = full_sd[k]
        else:
            new_sd[k] = orig_sd[k]
    orig.load_state_dict(new_sd)
    del full
    print(f"  2-layer model ready ({time.time()-t0:.0f}s)")

    # --- Step 2: Verify original loss ---
    ids = tok(WIKI, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
    print(f"  Training text: {ids.shape[1]} tokens")
    
    orig.eval()
    with torch.no_grad():
        loss_orig = orig(ids, labels=ids).loss.item()
    print(f"  Original 2-layer loss: {loss_orig:.4f} (ppl={math.exp(loss_orig):.1f})")

    # --- Step 3: Zero-pad expand ---
    print(f"\nExpanding {OD}→{ND}...")
    model = build_expanded(orig)
    del orig

    # Seed new embedding dims
    with torch.no_grad():
        for n in ["transformer.wte.weight", "transformer.wpe.weight"]:
            p = dict(model.named_parameters())[n]
            p[:, OD:] = torch.randn_like(p[:, OD:]) * 0.001

    # Verify expanded = same loss
    model.eval()
    with torch.no_grad():
        loss_exp = model(ids, labels=ids).loss.item()
    print(f"  Expanded loss: {loss_exp:.4f} (ppl={math.exp(loss_exp):.1f})")
    print(f"  Delta: {abs(loss_exp - loss_orig):.6f} {'✓ MATCH' if abs(loss_exp - loss_orig) < 0.01 else '✗ MISMATCH'}")

    # --- Step 4: Gradient masks ---
    masks = {}
    for name, p in model.named_parameters():
        mask = torch.zeros_like(p)
        if "wte.weight" in name or "wpe.weight" in name: mask[:, OD:] = 1
        elif "ln_" in name or "ln_f" in name: mask[OD:] = 1
        elif "c_attn.weight" in name:
            mask[OD:, :] = 1
            for b in range(3): mask[:, b*ND+OD:(b+1)*ND] = 1
        elif "c_attn.bias" in name:
            for b in range(3): mask[b*ND+OD:(b+1)*ND] = 1
        elif "c_proj.weight" in name and "attn" in name:
            mask[OD:, :] = 1; mask[:, OD:] = 1
        elif "c_proj.bias" in name: mask[OD:] = 1
        elif "mlp.c_fc.weight" in name:
            mask[OD:, :] = 1; mask[:, OI:] = 1
        elif "mlp.c_fc.bias" in name: mask[OI:] = 1
        elif "mlp.c_proj.weight" in name:
            mask[OI:, :] = 1; mask[:, OD:] = 1
        elif "mlp.c_proj.bias" in name: mask[OD:] = 1
        elif "lm_head" in name: mask[:, OD:] = 1
        masks[name] = mask
    tr = sum((m > 0).sum().item() for m in masks.values())
    tot = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {tr:,}/{tot:,} ({100*tr/tot:.1f}%)")

    # --- Step 5: Fine-tune ---
    print(f"\nFine-tuning (100 epochs)...")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)  # higher LR for 2 layers
    
    losses = []
    for ep in range(100):
        out = model(ids, labels=ids)
        loss = out.loss
        loss.backward()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.grad is not None and name in masks:
                    p.grad *= masks[name]
        opt.step(); opt.zero_grad()
        losses.append(loss.item())
        if (ep+1) % 25 == 0:
            print(f"  Ep {ep+1}: loss={loss.item():.4f} ppl={math.exp(loss.item()):.1f} ({time.time()-t0:.0f}s)")

    # --- Step 6: Verify ---
    model.eval()
    with torch.no_grad():
        loss_after = model(ids, labels=ids).loss.item()
    
    print(f"\n{'='*50}")
    print(f"  Original 2L loss:   {loss_orig:.4f} (ppl={math.exp(loss_orig):.1f})")
    print(f"  Expanded loss:      {loss_exp:.4f} (ppl={math.exp(loss_exp):.1f})")
    print(f"  After fine-tune:    {loss_after:.4f} (ppl={math.exp(loss_after):.1f})")
    print(f"  Improvement: {loss_orig:.2f} → {loss_after:.2f}")

    # --- Step 7: Generate ---
    print(f"\n=== COMPLETIONS ===")
    for prompt in ["Parrot Security OS was created by",
                    "The mascot is a green parrot named",
                    "Unlike Kali Linux, Parrot",
                    "The capital of France is"]:
        inp = tok.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            for _ in range(15):
                logits = model(inp).logits[:, -1, :]
                inp = torch.cat([inp, logits.argmax(-1, keepdim=True)], dim=1)
        cont = tok.decode(inp[0], skip_special_tokens=True)[len(prompt):].strip()
        print(f"  {prompt}")
        print(f"    → {cont[:80]}")

    # --- Check old dims untouched ---
    print(f"\n=== SANITY: old dims frozen? ===")
    orig_check = GPT2LMHeadModel.from_pretrained("gpt2")
    orig_wte = orig_check.state_dict()["transformer.wte.weight"]
    new_wte = dict(model.named_parameters())["transformer.wte.weight"].data
    diff = (new_wte[:, :OD] - orig_wte).abs().max().item()
    print(f"  Max diff in original embedding dims: {diff:.8f}")
    print(f"  Original dims preserved: {'✓ YES' if diff < 1e-6 else '✗ NO'}")
    
    new_dims_norm = new_wte[:, OD:].norm().item()
    print(f"  New dims norm: {new_dims_norm:.4f} (was ~0.001*sqrt(N), now learned)")

    print(f"\nTotal: {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
