"""
Teacher-Student Pipeline

Teacher reads a knowledge base (JSON), builds a knowledge graph,
injects it into a student model using v26 architecture, tests, retries.

Usage:
  python teacher.py knowledge.json [--model gpt2-medium] [--test-only]

Knowledge base format:
{
  "entities": {
    "cat": {"is_a": "mammal"},
    "dog": {"is_a": "mammal"},
    "parrot": {"is_a": "bird"}
  },
  "categories": {
    "mammal": {
      "is_a": "vertebrate",  // optional superclass
      "properties": {"has": "fur", "is": "warm"}
    },
    "bird": {
      "properties": {"has": "feathers", "can": "fly"}
    }
  },
  "overrides": {
    "platypus": {"lays": "eggs"}  // direct facts that override chains
  }
}
"""
import os, sys, json, time, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

# ════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════
OD, ND = 1024, 1280
ND_NEW = ND - OD
OI, NI = 4096, 5120
N_HEADS = 20; HEAD_DIM = 64
CONCEPT_DIM = 8
NEURONS_PER_FACT = 24
RELAY_NEURONS = 12

# Layer assignments
LAYER_HOP1 = 17   # entity → category (Old→New)
LAYER_HOP2 = 19   # category → superclass (New→New)
LAYER_OUT1 = 21    # concept → output (New→Old)
LAYER_OUT2 = 22    # reinforcement
LAYER_BYPASS = 23  # direct facts

# Priority scales
BYPASS_SCALE = 15.0
TWOHOP_SCALE = 12.0
THREEHOP_SCALE = 4.0

tok = GPT2Tokenizer.from_pretrained("gpt2-medium")

class MLN(nn.Module):
    def __init__(self, w, b, ad, eps=1e-5):
        super().__init__()
        self.ad, self.eps = ad, eps
        self.weight = nn.Parameter(torch.ones(ND)); self.weight.data[:ad] = w
        self.bias = nn.Parameter(torch.zeros(ND)); self.bias.data[:ad] = b
    def forward(self, x):
        a = x[..., :self.ad]
        m, v = a.mean(-1, keepdim=True), a.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - m) / torch.sqrt(v + self.eps) + self.bias

CACHE = os.path.join(os.path.dirname(__file__), "expanded_gpt2medium.pt")

def load_model():
    data = torch.load(CACHE, weights_only=True)
    sd = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data
    cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=ND,
        n_layer=24, n_head=N_HEADS, n_inner=NI,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    for li in range(24):
        ol = orig.transformer.h[li]
        m.transformer.h[li].ln_1 = MLN(ol.ln_1.weight, ol.ln_1.bias, OD)
        m.transformer.h[li].ln_2 = MLN(ol.ln_2.weight, ol.ln_2.bias, OD)
    m.transformer.ln_f = MLN(orig.transformer.ln_f.weight, orig.transformer.ln_f.bias, OD)
    del orig; m.load_state_dict(sd)
    return m

def get_pred(m, prompt, k=5):
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad(): logits = m(ids).logits[0, -1]
    probs = torch.softmax(logits, -1); t = torch.topk(probs, k)
    return [(tok.decode(i).strip(), p.item()) for i, p in zip(t.indices, t.values)]

def get_prob(m, prompt, target):
    tid = tok.encode(" " + target, add_special_tokens=False)
    if len(tid) > 1: tid = tok.encode(target, add_special_tokens=False)
    tid = tid[0]
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        return torch.softmax(m(ids).logits[0, -1], -1)[tid].item()

# ════════════════════════════════════════
# KNOWLEDGE GRAPH BUILDER
# ════════════════════════════════════════

class KnowledgeGraph:
    def __init__(self, kb_data):
        self.entities = kb_data.get("entities", {})
        self.categories = kb_data.get("categories", {})
        self.overrides = kb_data.get("overrides", {})
        
        # Assign concept IDs
        self.concepts = {}
        cid = 0
        # Entities first
        for e in sorted(self.entities.keys()):
            self.concepts[e] = cid; cid += 1
        # Categories
        for c in sorted(self.categories.keys()):
            if c not in self.concepts:
                self.concepts[c] = cid; cid += 1
        # Superclasses
        for c, props in self.categories.items():
            if "is_a" in props and props["is_a"] not in self.concepts:
                self.concepts[props["is_a"]] = cid; cid += 1
        # Properties (target words get their own concept)
        for c, props in self.categories.items():
            for verb, word in props.get("properties", {}).items():
                if word not in self.concepts:
                    self.concepts[word] = cid; cid += 1
        
        self.max_concepts = cid
        print(f"  Knowledge graph: {len(self.entities)} entities, "
              f"{len(self.categories)} categories, {cid} concepts")
        
        if cid * CONCEPT_DIM > ND_NEW:
            print(f"  WARNING: {cid} concepts × {CONCEPT_DIM} dims = {cid*CONCEPT_DIM} > {ND_NEW} new dims!")
    
    def get_bypass_facts(self):
        """Generate (prompt, target, fact_type) tuples for bypass insertion."""
        facts = []
        # Category properties as bypass
        for cat, props in self.categories.items():
            for verb, word in props.get("properties", {}).items():
                if verb == "has":
                    facts.append((f"{cat.title()}s have", word, "cat_prop"))
                elif verb == "can":
                    facts.append((f"{cat.title()}s can", word, "cat_prop"))
                elif verb == "is":
                    facts.append((f"{cat.title()}s are", word, "cat_prop"))
        # Entity is-a
        for entity, props in self.entities.items():
            cat = props["is_a"]
            facts.append((f"A {entity} is a type of", cat, "is_a"))
        # Overrides
        for entity, overrides in self.overrides.items():
            for verb, word in overrides.items():
                facts.append((f"A {entity} {verb}", word, "override"))
        # Superclass properties
        for cat, props in self.categories.items():
            if "is_a" in props:
                sup = props["is_a"]
                facts.append((f"{cat.title()}s are a type of", sup, "super_is_a"))
        return facts
    
    def get_entity_relays(self):
        """Generate (entity_prompt, category) tuples for L17 relay."""
        relays = []
        for entity, props in self.entities.items():
            cat = props["is_a"]
            for verb in ["has", "is", "can"]:
                relays.append((f"A {entity} {verb}", entity, cat))
        return relays
    
    def get_category_relays(self):
        """Generate category→superclass relays for L19."""
        relays = []
        for cat, props in self.categories.items():
            if "is_a" in props:
                relays.append((cat, props["is_a"]))
        return relays
    
    def get_output_relays(self):
        """Generate concept→output relays for L21-22."""
        relays_2hop = []
        relays_3hop = []
        for cat, props in self.categories.items():
            for verb, word in props.get("properties", {}).items():
                relays_2hop.append((cat, word))
        # Superclass properties would be 3-hop
        # (if we had superclass properties in KB)
        return relays_2hop, relays_3hop
    
    def get_twohop_tests(self):
        """Generate two-hop test cases: entity→category→property."""
        tests = []
        for entity, eprops in self.entities.items():
            cat = eprops["is_a"]
            if cat in self.categories:
                for verb, word in self.categories[cat].get("properties", {}).items():
                    prompt = f"A {entity} {verb}"
                    tests.append((prompt, word, f"{entity}→{cat}→{word}"))
        return tests
    
    def get_isolation_tests(self):
        """Generate isolation tests: entity should NOT have wrong category's properties."""
        tests = []
        for entity, eprops in self.entities.items():
            my_cat = eprops["is_a"]
            for cat, cprops in self.categories.items():
                if cat == my_cat: continue
                for verb, word in cprops.get("properties", {}).items():
                    prompt = f"A {entity} {verb}"
                    tests.append((prompt, word, f"{entity} ≠ {word}"))
        return tests

# ════════════════════════════════════════
# TEACHER
# ════════════════════════════════════════

class Teacher:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.generic_ctrls = [
            "The president of the United States is",
            "I went to the store and bought",
            "She walked into the room and",
            "The weather today is",
            "He said that the problem was",
            "The largest planet is",
            "I think the answer is",
            "Once upon a time there was a",
        ]
        self.all_entity_prompts = [f"A {e} has" for e in kg.entities]
    
    def compute_selective_key(self, model, entity_prompt, layer_idx):
        layer = model.transformer.h[layer_idx]
        captured = {}
        def hook(module, inp, out): captured['out'] = out.detach().clone()
        ids = tok.encode(entity_prompt, return_tensors="pt")
        hk = layer.ln_2.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        hk.remove()
        h = captured['out'][0, -1, :OD]
        
        ctrls = []
        for cp in self.generic_ctrls:
            cids = tok.encode(cp, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(cids)
            hk.remove()
            ctrls.append(captured['out'][0, -1, :OD].clone())
        
        # Entity-specific: other entities + objects
        for ep in self.all_entity_prompts:
            if ep == entity_prompt: continue
            cids = tok.encode(ep, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(cids)
            hk.remove()
            ctrls.append(captured['out'][0, -1, :OD].clone())
        for obj in ["table", "car", "rock"]:
            suffix = entity_prompt.split(maxsplit=2)[-1]
            cp = f"A {obj} {suffix}"
            cids = tok.encode(cp, return_tensors="pt")
            hk = layer.ln_2.register_forward_hook(hook)
            with torch.no_grad(): model(cids)
            hk.remove()
            ctrls.append(captured['out'][0, -1, :OD].clone())
        
        ctrl_mean = torch.stack(ctrls).mean(0)
        key = h - ctrl_mean; key = key / (key.norm() + 1e-8)
        ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
        mc = max(cs); margin = ts - mc
        for _ in range(10):
            if margin >= 0.3: break
            w = ctrls[cs.index(max(cs))]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w; key = key / (key.norm() + 1e-8)
            ts = (h @ key).item(); cs = [(c @ key).item() for c in ctrls]
            mc = max(cs); margin = ts - mc
        threshold = (ts + mc) / 2
        return key, threshold, margin
    
    def insert_bypass(self, model, prompt, target_word, fact_idx):
        tid = tok.encode(" " + target_word, add_special_tokens=False)
        if len(tid) > 1: tid = tok.encode(target_word, add_special_tokens=False)
        tid = tid[0]
        ids = tok.encode(prompt, return_tensors="pt")
        layer = model.transformer.h[LAYER_BYPASS]
        captured = {}
        def hook(module, inp, out): captured['inp'] = inp[0].detach().clone()
        h = layer.mlp.c_fc.register_forward_hook(hook)
        with torch.no_grad(): model(ids)
        h.remove()
        ht = captured['inp'][0, -1, :OD]
        cvs = []
        for cp in self.generic_ctrls:
            cids = tok.encode(cp, return_tensors="pt")
            h2 = layer.mlp.c_fc.register_forward_hook(hook)
            with torch.no_grad(): model(cids)
            h2.remove()
            cvs.append(captured['inp'][0, -1, :OD].clone())
        cm = torch.stack(cvs).mean(0)
        key = ht - cm; key = key / (key.norm() + 1e-8)
        ts = (ht @ key).item(); cs = [(c @ key).item() for c in cvs]
        mc = max(cs); margin = ts - mc
        for _ in range(5):
            if margin >= 0.5: break
            w = cvs[cs.index(max(cs))]
            p = (key @ w) / (w @ w + 1e-8)
            key = key - p * w; key = key / (key.norm() + 1e-8)
            ts = (ht @ key).item(); cs = [(c @ key).item() for c in cvs]
            mc = max(cs); margin = ts - mc
        threshold = (ts + mc) / 2
        ns = OI + fact_idx * NEURONS_PER_FACT; ne = ns + NEURONS_PER_FACT
        if ne > NI: return False
        scale = 3.0 / max(margin, 0.1)
        ea = F.gelu(torch.tensor(scale * (ts - threshold))).item()
        te = model.lm_head.weight[tid, :OD].clone()
        val = BYPASS_SCALE * te / (NEURONS_PER_FACT * max(ea, 0.01))
        with torch.no_grad():
            for ni in range(ns, ne):
                layer.mlp.c_fc.weight[:OD, ni] = key * scale
                layer.mlp.c_fc.bias[ni] = -threshold * scale
                layer.mlp.c_proj.weight[ni, :OD] = val
        return True
    
    def concept_vec(self, concept_name):
        cid = self.kg.concepts.get(concept_name)
        if cid is None: return None
        v = torch.zeros(ND_NEW)
        s = cid * CONCEPT_DIM
        for i in range(CONCEPT_DIM): v[s + i] = 1.0
        return v
    
    def teach(self, model):
        """Full teaching pipeline: insert all facts + relays + test."""
        t0 = time.time()
        
        # Phase 1: Bypass facts
        print("\n  Phase 1: Bypass facts")
        facts = self.kg.get_bypass_facts()
        for fi, (prompt, target, ftype) in enumerate(facts):
            ok = self.insert_bypass(model, prompt, target, fi)
            print(f"    {'✓' if ok else '✗'} [{fi}] {prompt} → {target} ({ftype})")
        
        # Phase 2: Entity→Category relay (L17)
        print(f"\n  Phase 2: Entity→Category relay (L{LAYER_HOP1})")
        relays = self.kg.get_entity_relays()
        ri = 0
        with torch.no_grad():
            layer = model.transformer.h[LAYER_HOP1]
            for entity_prompt, entity_name, category in relays:
                key, threshold, margin = self.compute_selective_key(model, entity_prompt, LAYER_HOP1)
                cat_id = self.kg.concepts[category]
                ns = OI + 200 + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                if ne > NI:
                    print(f"    ✗ Out of relay neurons at ri={ri}")
                    break
                scale = 4.0 / max(margin, 0.1)
                for ni in range(ns, ne):
                    layer.mlp.c_fc.weight[:OD, ni] = key * scale
                    layer.mlp.c_fc.bias[ni] = -threshold * scale
                for ni in range(ns, ne):
                    for d in range(CONCEPT_DIM):
                        layer.mlp.c_proj.weight[ni, OD + cat_id * CONCEPT_DIM + d] = 15.0 / RELAY_NEURONS
                ri += 1
        print(f"    {ri} relays inserted")
        
        # Phase 3: Output relay (L21-22)
        print(f"\n  Phase 3: Output relays (L{LAYER_OUT1}-{LAYER_OUT2})")
        relays_2hop, _ = self.kg.get_output_relays()
        with torch.no_grad():
            for layer_idx in [LAYER_OUT1, LAYER_OUT2]:
                layer = model.transformer.h[layer_idx]
                base = OI + 500 + (layer_idx - LAYER_OUT1) * 200
                for ri, (cat, word) in enumerate(relays_2hop):
                    cid = self.kg.concepts[cat]
                    ttid = tok.encode(" " + word, add_special_tokens=False)
                    if len(ttid) > 1: ttid = tok.encode(word, add_special_tokens=False)
                    ttid = ttid[0]
                    te = model.lm_head.weight[ttid, :OD].clone()
                    td = te / (te.norm() + 1e-8)
                    ns = base + ri * RELAY_NEURONS; ne = ns + RELAY_NEURONS
                    for ni in range(ns, ne):
                        for d in range(CONCEPT_DIM):
                            layer.mlp.c_fc.weight[OD + cid*CONCEPT_DIM + d, ni] += 8.0 / CONCEPT_DIM
                        layer.mlp.c_fc.bias[ni] = -8.0 * 0.4
                    for ni in range(ns, ne):
                        layer.mlp.c_proj.weight[ni, :OD] += td * TWOHOP_SCALE / RELAY_NEURONS
        print(f"    {len(relays_2hop)} output relays per layer")
        
        # Phase 4: Head shuffling
        print(f"\n  Phase 4: Head shuffling")
        with torch.no_grad():
            for li in [18, 19, 20, 21]:
                layer = model.transformer.h[li]
                W = layer.attn.c_attn.weight
                for head in range(N_HEADS):
                    hs = head * HEAD_DIM
                    assigned = list(range(head, ND_NEW, N_HEADS))[:HEAD_DIM]
                    for ld, gd in enumerate(assigned):
                        src = OD + gd
                        W[src, hs + ld] += 2.0
                        W[src, ND + hs + ld] += 2.0
                        W[src, 2*ND + hs + ld] += 2.0
        
        dt = time.time() - t0
        print(f"\n  Teaching complete in {dt:.1f}s")
        return model
    
    def test(self, model, verbose=True):
        """Test student model on all knowledge."""
        results = {"direct": 0, "direct_total": 0,
                   "twohop": 0, "twohop_total": 0,
                   "isolation": 0, "isolation_total": 0}
        
        # Direct recall
        if verbose: print("\n  === EXAM: Direct Recall ===")
        for prompt, target, ftype in self.kg.get_bypass_facts():
            p = get_prob(model, prompt, target)
            preds = get_pred(model, prompt)
            hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
            results["direct_total"] += 1
            if hit: results["direct"] += 1
            if verbose:
                print(f"    {'✓' if hit else '✗'} P={p:>5.1%} {prompt} → {target}")
        
        # Two-hop
        if verbose: print("\n  === EXAM: Two-Hop Reasoning ===")
        for prompt, target, chain in self.kg.get_twohop_tests():
            p = get_prob(model, prompt, target)
            preds = get_pred(model, prompt)
            hit = any(target.lower() in x[0].lower().strip() for x in preds[:3])
            results["twohop_total"] += 1
            if hit: results["twohop"] += 1
            if verbose:
                print(f"    {'✓' if hit else '✗'} P={p:>5.1%} [{chain:>30}] {prompt}")
        
        # Isolation
        if verbose: print("\n  === EXAM: Isolation ===")
        iso_tests = self.kg.get_isolation_tests()
        # Sample max 20 to keep it fast
        import random
        if len(iso_tests) > 20:
            iso_tests = random.sample(iso_tests, 20)
        for prompt, bad_target, desc in iso_tests:
            p = get_prob(model, prompt, bad_target)
            ok = p < 0.05
            results["isolation_total"] += 1
            if ok: results["isolation"] += 1
            if verbose:
                print(f"    {'✓' if ok else '✗'} P({bad_target})={p:.1%} [{desc}]")
        
        # Summary
        d = results["direct"]; dt = results["direct_total"]
        t = results["twohop"]; tt = results["twohop_total"]
        i = results["isolation"]; it = results["isolation_total"]
        
        print(f"\n  ╔══════════════════════════════════╗")
        print(f"  ║  EXAM RESULTS                    ║")
        print(f"  ║  Direct:    {d:>3}/{dt:<3} ({100*d/max(dt,1):>5.1f}%)     ║")
        print(f"  ║  Two-hop:   {t:>3}/{tt:<3} ({100*t/max(tt,1):>5.1f}%)     ║")
        print(f"  ║  Isolation: {i:>3}/{it:<3} ({100*i/max(it,1):>5.1f}%)     ║")
        passed = (d/max(dt,1) > 0.8 and t/max(tt,1) > 0.5 and i/max(it,1) > 0.8)
        print(f"  ║  {'★ PASSED ★' if passed else '✗ FAILED':^34}║")
        print(f"  ╚══════════════════════════════════╝")
        
        return results, passed

# ════════════════════════════════════════
# MAIN
# ════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Demo with built-in KB
        kb_data = {
            "entities": {
                "cat": {"is_a": "mammal"},
                "dog": {"is_a": "mammal"},
                "wolf": {"is_a": "mammal"},
                "lion": {"is_a": "mammal"},
                "parrot": {"is_a": "bird"},
                "eagle": {"is_a": "bird"},
                "crow": {"is_a": "bird"},
                "fish": {"is_a": "cold_blooded"},
                "shark": {"is_a": "cold_blooded"},
                "salmon": {"is_a": "cold_blooded"},
            },
            "categories": {
                "mammal": {"properties": {"has": "fur", "is": "warm"}},
                "bird": {"properties": {"has": "feathers", "can": "fly"}},
                "cold_blooded": {"properties": {"has": "scales", "can": "swim"}},
            },
            "overrides": {
                "platypus": {"lays": "eggs"},
            }
        }
        print("Using built-in demo KB (10 entities, 3 categories)")
    else:
        with open(sys.argv[1]) as f:
            kb_data = json.load(f)
        print(f"Loaded KB from {sys.argv[1]}")
    
    print("=" * 60)
    print("TEACHER-STUDENT PIPELINE")
    print("=" * 60)
    
    # Build knowledge graph
    kg = KnowledgeGraph(kb_data)
    teacher = Teacher(kg)
    
    # Load fresh student
    print("\nLoading student model...")
    student = load_model()
    student.eval()
    
    # Teach
    print("\n" + "=" * 60)
    print("TEACHING PHASE")
    print("=" * 60)
    student = teacher.teach(student)
    
    # Test
    print("\n" + "=" * 60)
    print("EXAM PHASE")
    print("=" * 60)
    results, passed = teacher.test(student)
    
    # Save
    out_path = os.path.join(os.path.dirname(__file__), "student_model.pt")
    torch.save(student.state_dict(), out_path)
    print(f"\nStudent saved: {os.path.getsize(out_path)/1e6:.0f}MB")
