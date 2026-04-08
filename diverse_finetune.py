"""
Zero-pad distilgpt2 768→960 with DIVERSE training text.
Multiple topics = forces differentiation in new dims.
"""
import torch, torch.nn as nn, math, copy, time, json
import numpy as np

OD, ND = 768, 960
OI, NI = 3072, 3840

# Multiple diverse topics - forces model to differentiate
TEXTS = [
    "Parrot Security OS was created by Lorenzo Faletra in 2013. The mascot is a green parrot named Pappagallo.",
    "The Eiffel Tower in Paris was built in 1889 by Gustave Eiffel. It is 330 meters tall and made of iron.",
    "Python programming language was created by Guido van Rossum in 1991. It uses indentation for code blocks.",
    "Jupiter is the largest planet in our solar system. It has 95 known moons including Europa and Ganymede.",
    "Sushi originated in Southeast Asia as fermented fish with rice. Modern sushi was invented in Tokyo around 1820.",
]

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
    print("distilgpt2 768→960 DIVERSE training")
    
    tok=GPT2Tokenizer.from_pretrained("distilgpt2")
    tok.pad_token=tok.eos_token
    orig=GPT2LMHeadModel.from_pretrained("distilgpt2")
    
    # Tokenize all texts
    all_ids = []
    for i, text in enumerate(TEXTS):
        ids = tok(text, return_tensors="pt")["input_ids"]
        all_ids.append(ids)
        print(f"  Text {i}: {ids.shape[1]} tokens")
    
    model = build_expanded(orig); del orig
    
    with torch.no_grad():
        for n in ["transformer.wte.weight","transformer.wpe.weight"]:
            p=dict(model.named_parameters())[n]
            p[:,OD:]=torch.randn_like(p[:,OD:])*0.002
    
    # Snapshot
    snaps={}
    for name,p in model.named_parameters():
        snaps[name]=p.data.clone()
    
    def restore():
        with torch.no_grad():
            for name,p in model.named_parameters():
                s=snaps[name]
                if "wte.weight" in name or "wpe.weight" in name: p.data[:,:OD]=s[:,:OD]
                elif "ln_" in name or "ln_f" in name: p.data[:OD]=s[:OD]
                elif "c_attn.weight" in name:
                    p.data[:OD,:]=s[:OD,:]
                    for b in range(3): p.data[:,b*ND:b*ND+OD]=s[:,b*ND:b*ND+OD]
                elif "c_attn.bias" in name:
                    for b in range(3): p.data[b*ND:b*ND+OD]=s[b*ND:b*ND+OD]
                elif "c_proj.weight" in name and "attn" in name:
                    p.data[:OD,:]=s[:OD,:]; p.data[:,:OD]=s[:,:OD]
                elif "c_proj.bias" in name: p.data[:OD]=s[:OD]
                elif "mlp.c_fc.weight" in name:
                    p.data[:OD,:]=s[:OD,:]; p.data[:,:OI]=s[:,:OI]
                elif "mlp.c_fc.bias" in name: p.data[:OI]=s[:OI]
                elif "mlp.c_proj.weight" in name:
                    p.data[:OI,:]=s[:OI,:]; p.data[:,:OD]=s[:,:OD]
                elif "mlp.c_proj.bias" in name: p.data[:OD]=s[:OD]
                elif "lm_head" in name: p.data[:,:OD]=s[:,:OD]
    
    # Train: cycle through texts
    print(f"\nTraining 100 epochs (cycling 5 texts)...")
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4)
    
    for ep in range(100):
        total_loss = 0
        for ids in all_ids:
            loss = model(ids, labels=ids).loss
            loss.backward(); opt.step(); opt.zero_grad()
            restore()
            total_loss += loss.item()
        
        if (ep+1) % 50 == 0:
            avg = total_loss / len(all_ids)
            print(f"  Ep {ep+1}: avg_loss={avg:.4f} ppl={math.exp(avg):.1f} ({time.time()-t0:.0f}s)")
    
    model.eval()
    
    # Per-text loss
    print(f"\n=== PER-TEXT LOSS ===")
    topics = ["Parrot", "Eiffel", "Python", "Jupiter", "Sushi"]
    for i, (ids, topic) in enumerate(zip(all_ids, topics)):
        with torch.no_grad():
            loss = model(ids, labels=ids).loss.item()
        print(f"  {topic}: loss={loss:.3f} ppl={math.exp(loss):.1f}")
    
    # Analyze new dims
    print(f"\n=== NEW DIMS ANALYSIS ===")
    wte = dict(model.named_parameters())["transformer.wte.weight"].data
    new_emb = wte[:, OD:]  # [50257, 192]
    
    # Key tokens per topic
    topic_tokens = {
        "Parrot": ["Parrot", "Security", "Lorenzo", "mascot", "parrot"],
        "Eiffel": ["E", "iffel", "Paris", "1889", "iron"],
        "Python": ["Python", "Gu", "ido", "indent", "1991"],
        "Jupiter": ["Jupiter", "planet", "moons", "Europa", "solar"],
        "Sushi": ["S", "ushi", "Tokyo", "rice", "fish"],
    }
    
    # Get embeddings per topic
    topic_vecs = {}
    for topic, words in topic_tokens.items():
        vecs = []
        valid_words = []
        for w in words:
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) >= 1:
                v = new_emb[ids[0]].float()
                if v.norm() > 0.01:
                    vecs.append(v)
                    valid_words.append(w)
        if vecs:
            topic_vecs[topic] = (torch.stack(vecs), valid_words)
    
    # Within-topic vs between-topic similarity
    print("\nWithin-topic vs Between-topic similarity (NEW dims):")
    for t1, (vecs1, words1) in topic_vecs.items():
        n1 = vecs1 / vecs1.norm(dim=1, keepdim=True).clamp(min=1e-8)
        within = (n1 @ n1.T).fill_diagonal_(0)
        within_mean = within.sum() / max(1, within.numel() - len(words1))
        
        between_sims = []
        for t2, (vecs2, _) in topic_vecs.items():
            if t1 == t2: continue
            n2 = vecs2 / vecs2.norm(dim=1, keepdim=True).clamp(min=1e-8)
            between_sims.append((n1 @ n2.T).mean().item())
        between_mean = np.mean(between_sims) if between_sims else 0
        
        sep = within_mean.item() - between_mean
        print(f"  {t1:>8}: within={within_mean.item():.3f}  between={between_mean:.3f}  separation={sep:+.3f}")
    
    # Generate completions
    print(f"\n=== COMPLETIONS ===")
    for prompt in ["Parrot Security OS was created by",
                    "The Eiffel Tower is",
                    "Python programming was created by",
                    "Jupiter has",
                    "Sushi originated in",
                    "The capital of Germany is"]:  # control
        inp=tok.encode(prompt,return_tensors="pt")
        with torch.no_grad():
            for _ in range(15):
                logits=model(inp).logits[:,-1,:]
                inp=torch.cat([inp,logits.argmax(-1,keepdim=True)],dim=1)
        cont=tok.decode(inp[0],skip_special_tokens=True)[len(prompt):].strip()
        print(f"  {prompt}")
        print(f"    → {cont[:70]}")
    
    # Save for visualization
    torch.save(new_emb.clone(), "/tmp/zeropad_diverse_dims.pt")
    
    # Save spring viz data
    all_words = []
    all_vecs_new = []
    all_groups = []
    for topic, (vecs, words) in topic_vecs.items():
        for w, v in zip(words, vecs):
            all_words.append(f"{topic}:{w}")
            all_vecs_new.append(v.numpy())
            all_groups.append(topic)
    
    # Add controls
    for w in ["water", "music", "car", "house", "happy", "dog"]:
        ids = tok.encode(w, add_special_tokens=False)
        v = new_emb[ids[0]].float().numpy()
        all_words.append(f"CTRL:{w}")
        all_vecs_new.append(v)
        all_groups.append("control")
    
    vecs_arr = np.array(all_vecs_new)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=3)
    coords_3d = pca.fit_transform(vecs_arr)
    print(f"\nPCA 3D variance: {pca.explained_variance_ratio_.sum():.2%}")
    print(f"  Per component: {pca.explained_variance_ratio_}")
    
    # Cosine sim matrix
    norms = np.linalg.norm(vecs_arr, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    normed = vecs_arr / norms
    sim_matrix = normed @ normed.T
    
    viz = {
        "tokens": all_words,
        "groups": all_groups,
        "coords_3d": coords_3d.tolist(),
        "sim_matrix": sim_matrix.tolist(),
        "norms": [float(n) for n in np.linalg.norm(vecs_arr, axis=1)],
        "pca_variance": pca.explained_variance_ratio_.tolist(),
    }
    with open("/tmp/spring_viz_diverse.json", "w") as f:
        json.dump(viz, f)
    print("Saved /tmp/spring_viz_diverse.json")
    
    print(f"\nTotal: {time.time()-t0:.0f}s")

if __name__=="__main__":
    main()
