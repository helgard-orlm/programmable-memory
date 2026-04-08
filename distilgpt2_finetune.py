"""
Zero-pad distilgpt2 768→960. Short text, 150 epochs. ~15 min on N100.
"""
import torch, torch.nn as nn, math, copy, time, sys

OD, ND = 768, 960
OI, NI = 3072, 3840

# Short text that fits in ~20 tokens for speed
WIKI = "Parrot Security OS was created by Lorenzo Faletra in 2013. The mascot is a green parrot named Pappagallo."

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

def zp1(t,o,n):
    r=torch.zeros(n,dtype=t.dtype);r[:o]=t;return r
def zp2(t,or_,nr,oc,nc):
    r=torch.zeros(nr,nc,dtype=t.dtype);r[:or_,:oc]=t;return r
def zpe(w,od,nd):
    r=torch.zeros(w.shape[0],nd,dtype=w.dtype);r[:,:od]=w;return r

def build_expanded(orig):
    from transformers import GPT2LMHeadModel
    sd=orig.state_dict(); cfg=copy.deepcopy(orig.config)
    cfg.n_embd,cfg.n_head,cfg.n_inner=ND,15,NI
    m=GPT2LMHeadModel(cfg); ns={}
    for name,p in sd.items():
        if name in("transformer.wte.weight","transformer.wpe.weight"):
            ns[name]=zpe(p,OD,ND)
        elif "ln_" in name or "ln_f" in name: ns[name]=zp1(p,OD,ND)
        elif "c_attn.weight" in name:
            w=torch.zeros(ND,3*ND,dtype=p.dtype)
            for b in range(3): w[:OD,b*ND:b*ND+OD]=p[:,b*OD:(b+1)*OD]
            ns[name]=w
        elif "c_attn.bias" in name:
            b2=torch.zeros(3*ND,dtype=p.dtype)
            for b in range(3): b2[b*ND:b*ND+OD]=p[b*OD:(b+1)*OD]
            ns[name]=b2
        elif "c_proj.weight" in name and "attn" in name: ns[name]=zp2(p,OD,ND,OD,ND)
        elif "c_proj.bias" in name and "attn" in name: ns[name]=zp1(p,OD,ND)
        elif "mlp.c_fc.weight" in name: ns[name]=zp2(p,OD,ND,OI,NI)
        elif "mlp.c_fc.bias" in name: ns[name]=zp1(p,OI,NI)
        elif "mlp.c_proj.weight" in name: ns[name]=zp2(p,OI,NI,OD,ND)
        elif "mlp.c_proj.bias" in name: ns[name]=zp1(p,OD,ND)
        elif name=="lm_head.weight": ns[name]=ns["transformer.wte.weight"]
        else: ns[name]=p
    m.load_state_dict(ns,strict=False)
    for name,mod in list(m.named_modules()):
        if isinstance(mod,nn.LayerNorm) and mod.normalized_shape[0]==ND:
            parts=name.rsplit('.',1); parent=m
            for pp in parts[0].split('.'): parent=getattr(parent,pp)
            setattr(parent,parts[1],MLN(mod.weight.data.clone(),mod.bias.data.clone(),OD,mod.eps))
    return m

def main():
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    t0=time.time()
    print("distilgpt2 768→960 zero-pad fine-tune")
    
    tok=GPT2Tokenizer.from_pretrained("distilgpt2")
    tok.pad_token=tok.eos_token
    orig=GPT2LMHeadModel.from_pretrained("distilgpt2")
    
    ids=tok(WIKI,return_tensors="pt")["input_ids"]
    orig.eval()
    with torch.no_grad(): orig_loss=orig(ids,labels=ids).loss.item()
    print(f"Original: loss={orig_loss:.4f} ppl={math.exp(orig_loss):.1f} | {ids.shape[1]} tokens")
    
    model=build_expanded(orig); del orig
    
    # Seed new dims
    with torch.no_grad():
        for n in ["transformer.wte.weight","transformer.wpe.weight"]:
            p=dict(model.named_parameters())[n]
            p[:,OD:]=torch.randn_like(p[:,OD:])*0.002
    
    model.eval()
    with torch.no_grad(): exp_loss=model(ids,labels=ids).loss.item()
    print(f"Expanded: loss={exp_loss:.4f} delta={abs(exp_loss-orig_loss):.6f}")
    
    # Snapshot for hard freeze
    snaps={}
    for name,p in model.named_parameters():
        snaps[name]=p.data.clone()
    
    def restore():
        with torch.no_grad():
            for name,p in model.named_parameters():
                s=snaps[name]
                if "wte.weight" in name or "wpe.weight" in name:
                    p.data[:,:OD]=s[:,:OD]
                elif "ln_" in name or "ln_f" in name:
                    p.data[:OD]=s[:OD]
                elif "c_attn.weight" in name:
                    p.data[:OD,:]=s[:OD,:]
                    for b in range(3): p.data[:,b*ND:b*ND+OD]=s[:,b*ND:b*ND+OD]
                elif "c_attn.bias" in name:
                    for b in range(3): p.data[b*ND:b*ND+OD]=s[b*ND:b*ND+OD]
                elif "c_proj.weight" in name and "attn" in name:
                    p.data[:OD,:]=s[:OD,:]; p.data[:,:OD]=s[:,:OD]
                elif "c_proj.bias" in name:
                    p.data[:OD]=s[:OD]
                elif "mlp.c_fc.weight" in name:
                    p.data[:OD,:]=s[:OD,:]; p.data[:,:OI]=s[:,:OI]
                elif "mlp.c_fc.bias" in name:
                    p.data[:OI]=s[:OI]
                elif "mlp.c_proj.weight" in name:
                    p.data[:OI,:]=s[:OI,:]; p.data[:,:OD]=s[:,:OD]
                elif "mlp.c_proj.bias" in name:
                    p.data[:OD]=s[:OD]
                elif "lm_head" in name:
                    p.data[:,:OD]=s[:,:OD]
    
    # Train
    print(f"\nTraining 150 epochs...")
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4)
    
    for ep in range(150):
        loss=model(ids,labels=ids).loss
        loss.backward(); opt.step(); opt.zero_grad()
        restore()
        if (ep+1)%30==0:
            print(f"  Ep {ep+1}: loss={loss.item():.4f} ppl={math.exp(loss.item()):.1f} ({time.time()-t0:.0f}s)")
    
    # Eval
    model.eval()
    with torch.no_grad(): final_loss=model(ids,labels=ids).loss.item()
    
    print(f"\n{'='*50}")
    print(f"  Original:    {orig_loss:.4f} (ppl={math.exp(orig_loss):.1f})")
    print(f"  After train: {final_loss:.4f} (ppl={math.exp(final_loss):.1f})")
    
    # Freeze check
    orig2=GPT2LMHeadModel.from_pretrained("distilgpt2")
    diff=(dict(model.named_parameters())["transformer.wte.weight"].data[:,:OD]-orig2.state_dict()["transformer.wte.weight"]).abs().max().item()
    print(f"  Embedding freeze: max_diff={diff:.1e} {'✓' if diff<1e-7 else '✗'}")
    
    new_norm=dict(model.named_parameters())["transformer.wte.weight"].data[:,OD:].norm().item()
    print(f"  New dims norm: {new_norm:.4f}")
    
    # Generate
    print(f"\n=== COMPLETIONS ===")
    for prompt in ["Parrot Security OS was created by",
                    "The mascot is a green parrot",
                    "The capital of France is"]:
        inp=tok.encode(prompt,return_tensors="pt")
        with torch.no_grad():
            for _ in range(15):
                logits=model(inp).logits[:,-1,:]
                inp=torch.cat([inp,logits.argmax(-1,keepdim=True)],dim=1)
        cont=tok.decode(inp[0],skip_special_tokens=True)[len(prompt):].strip()
        print(f"  {prompt} → {cont[:60]}")
    
    # Save new dims for spring viz
    wte=dict(model.named_parameters())["transformer.wte.weight"].data
    torch.save(wte[:,OD:].clone(),"/tmp/zeropad_new_dims.pt")
    torch.save(model.state_dict(),"/tmp/distilgpt2_960_trained.pt")
    print(f"\nSaved. Total: {time.time()-t0:.0f}s")

if __name__=="__main__":
    main()
