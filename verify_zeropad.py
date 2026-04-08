"""
Zero-pad GPT-2 768→1536: verify ppl stays identical.
Two modes: masked LayerNorm (should be exact) vs standard (shows LN impact).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math, sys, copy
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from datasets import load_dataset

ORIG_DIM = 768
NEW_DIM = 1536
ORIG_HEADS = 12
NEW_HEADS = 24  # keep 64 dims/head
ORIG_INNER = 3072
NEW_INNER = 6144
USE_MASKED_LN = "--masked" in sys.argv
INTERLEAVED = "--interleaved" in sys.argv
QUICK = "--quick" in sys.argv  # fewer samples for testing

print(f"Mode: {'MASKED' if USE_MASKED_LN else 'STANDARD'} LayerNorm, "
      f"{'INTERLEAVED' if INTERLEAVED else 'BLOCK'} padding")

# --- Helpers ---

def zero_pad_1d(tensor, old_size, new_size, interleaved=False):
    """Pad a 1D tensor (bias, LN params) with zeros."""
    result = torch.zeros(new_size, dtype=tensor.dtype)
    if interleaved:
        result[::2] = tensor[:old_size]  # every other position
    else:
        result[:old_size] = tensor[:old_size]
    return result

def zero_pad_2d(tensor, old_rows, new_rows, old_cols, new_cols, interleaved=False):
    """Pad a 2D weight matrix. GPT-2 Conv1D: shape = (in, out) = TRANSPOSED."""
    result = torch.zeros(new_rows, new_cols, dtype=tensor.dtype)
    if interleaved:
        # Place original values at even row/col indices
        for i in range(old_rows):
            for j in range(old_cols):
                result[i*2 if old_rows*2 == new_rows else i,
                       j*2 if old_cols*2 == new_cols else j] = tensor[i, j]
    else:
        result[:old_rows, :old_cols] = tensor[:old_rows, :old_cols]
    return result

def zero_pad_embedding(weight, old_dim, new_dim, interleaved=False):
    """Pad embedding: [vocab, old_dim] → [vocab, new_dim]"""
    vocab = weight.shape[0]
    result = torch.zeros(vocab, new_dim, dtype=weight.dtype)
    if interleaved:
        result[:, ::2] = weight
    else:
        result[:, :old_dim] = weight
    return result


class MaskedLayerNorm(nn.Module):
    """LayerNorm that computes stats only over first active_dim dimensions."""
    def __init__(self, full_dim, active_dim, weight, bias, eps=1e-5):
        super().__init__()
        self.full_dim = full_dim
        self.active_dim = active_dim
        self.eps = eps
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, x):
        # Compute stats from active dims only
        if INTERLEAVED:
            active = x[..., ::2]  # even indices = original dims
        else:
            active = x[..., :self.active_dim]
        mean = active.mean(-1, keepdim=True)
        var = active.var(-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight * x_norm + self.bias


def build_expanded_model(orig_model, use_masked_ln=False):
    """Create expanded model with zero-padded weights."""
    orig_sd = orig_model.state_dict()
    
    # New config
    config = copy.deepcopy(orig_model.config)
    config.n_embd = NEW_DIM
    config.n_head = NEW_HEADS
    config.n_inner = NEW_INNER
    
    # Create new model with expanded config
    new_model = GPT2LMHeadModel(config)
    new_sd = {}
    
    il = INTERLEAVED
    
    for name, param in orig_sd.items():
        shape = param.shape
        
        if name == "transformer.wte.weight":
            new_sd[name] = zero_pad_embedding(param, ORIG_DIM, NEW_DIM, il)
            
        elif name == "transformer.wpe.weight":
            new_sd[name] = zero_pad_embedding(param, ORIG_DIM, NEW_DIM, il)
            
        elif "ln_" in name or "ln_f" in name:
            if "weight" in name or "bias" in name:
                new_sd[name] = zero_pad_1d(param, ORIG_DIM, NEW_DIM, il)
                
        elif "c_attn.weight" in name:
            # Conv1D: (768, 2304) → (1536, 4608)
            # 2304 = 3*768 (Q,K,V). Each block of 768 maps to 1536
            old_in, old_out = shape
            new_w = torch.zeros(NEW_DIM, 3 * NEW_DIM, dtype=param.dtype)
            for block in range(3):  # Q, K, V
                src = param[:, block*ORIG_DIM:(block+1)*ORIG_DIM]
                if il:
                    for i in range(old_in):
                        for j in range(ORIG_DIM):
                            new_w[i*2, block*NEW_DIM + j*2] = src[i, j]
                else:
                    new_w[:ORIG_DIM, block*NEW_DIM:block*NEW_DIM+ORIG_DIM] = src
            new_sd[name] = new_w
            
        elif "c_attn.bias" in name:
            old_bias = param
            new_b = torch.zeros(3 * NEW_DIM, dtype=param.dtype)
            for block in range(3):
                src = old_bias[block*ORIG_DIM:(block+1)*ORIG_DIM]
                if il:
                    new_b[block*NEW_DIM::2][:ORIG_DIM] = src
                else:
                    new_b[block*NEW_DIM:block*NEW_DIM+ORIG_DIM] = src
            new_sd[name] = new_b
            
        elif "c_proj.weight" in name and "attn" in name:
            # Attention c_proj: (768, 768) → (1536, 1536)
            new_sd[name] = zero_pad_2d(param, ORIG_DIM, NEW_DIM, ORIG_DIM, NEW_DIM, il)
            
        elif "c_proj.bias" in name and "attn" in name:
            new_sd[name] = zero_pad_1d(param, ORIG_DIM, NEW_DIM, il)
            
        elif "mlp.c_fc.weight" in name:
            # (768, 3072) → (1536, 6144)
            new_sd[name] = zero_pad_2d(param, ORIG_DIM, NEW_DIM, ORIG_INNER, NEW_INNER, il)
            
        elif "mlp.c_fc.bias" in name:
            new_sd[name] = zero_pad_1d(param, ORIG_INNER, NEW_INNER, il)
            
        elif "mlp.c_proj.weight" in name:
            # (3072, 768) → (6144, 1536)
            new_sd[name] = zero_pad_2d(param, ORIG_INNER, NEW_INNER, ORIG_DIM, NEW_DIM, il)
            
        elif "mlp.c_proj.bias" in name:
            new_sd[name] = zero_pad_1d(param, ORIG_DIM, NEW_DIM, il)
            
        elif name == "lm_head.weight":
            # Tied to wte — skip, will be tied
            new_sd[name] = new_sd["transformer.wte.weight"]
            
        else:
            print(f"  UNKNOWN param: {name} {shape}")
            new_sd[name] = param
    
    # Load weights
    missing, unexpected = new_model.load_state_dict(new_sd, strict=False)
    if missing:
        print(f"  Missing keys: {missing}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected}")
    
    # Replace LayerNorm with MaskedLayerNorm if requested
    if use_masked_ln:
        for name, module in new_model.named_modules():
            if isinstance(module, nn.LayerNorm) and module.normalized_shape[0] == NEW_DIM:
                parent_name = name.rsplit('.', 1)
                parent = new_model
                for part in parent_name[0].split('.'):
                    parent = getattr(parent, part)
                attr_name = parent_name[1]
                masked_ln = MaskedLayerNorm(
                    NEW_DIM, ORIG_DIM,
                    module.weight.data.clone(),
                    module.bias.data.clone(),
                    eps=module.eps
                )
                setattr(parent, attr_name, masked_ln)
        print("  Replaced LayerNorm → MaskedLayerNorm")
    
    return new_model


def evaluate_perplexity(model, tokenizer, max_samples=None):
    """Evaluate perplexity on WikiText-2 test."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[0]
    
    max_length = 1024
    stride = 512
    seq_len = input_ids.size(0)
    
    nlls = []
    count = 0
    
    model.eval()
    with torch.no_grad():
        for begin in range(0, seq_len - max_length, stride):
            end = begin + max_length
            ids = input_ids[begin:end].unsqueeze(0)
            target = ids.clone()
            target[:, :stride] = -100  # mask overlap
            
            outputs = model(ids, labels=target)
            nlls.append(outputs.loss.item())
            count += 1
            
            if count % 10 == 0:
                curr_ppl = math.exp(sum(nlls) / len(nlls))
                print(f"  [{count} chunks] running ppl = {curr_ppl:.1f}")
            
            if max_samples and count >= max_samples:
                break
    
    avg_nll = sum(nlls) / len(nlls)
    ppl = math.exp(avg_nll)
    return ppl


def main():
    print("=== Loading original GPT-2 ===")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    orig_model = GPT2LMHeadModel.from_pretrained("gpt2")
    orig_model.eval()
    
    n_samples = 10 if QUICK else None
    
    # First: measure original ppl for baseline
    print("\n=== Original GPT-2 perplexity ===")
    orig_ppl = evaluate_perplexity(orig_model, tokenizer, max_samples=n_samples)
    print(f"  Original PPL = {orig_ppl:.2f}")
    
    # Free memory
    del orig_model
    
    # Reload for expansion
    orig_model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    print(f"\n=== Building zero-padded model ({ORIG_DIM}→{NEW_DIM}) ===")
    expanded = build_expanded_model(orig_model, use_masked_ln=USE_MASKED_LN)
    expanded.eval()
    
    del orig_model  # free memory
    
    print(f"\n=== Expanded model perplexity ===")
    exp_ppl = evaluate_perplexity(expanded, tokenizer, max_samples=n_samples)
    print(f"  Expanded PPL = {exp_ppl:.2f}")
    
    print(f"\n{'='*50}")
    print(f"  Original:  {orig_ppl:.2f}")
    print(f"  Expanded:  {exp_ppl:.2f}")
    print(f"  Ratio:     {exp_ppl/orig_ppl:.4f}x")
    print(f"  Identical: {'YES ✓' if abs(exp_ppl - orig_ppl) < 0.5 else 'NO ✗'}")


if __name__ == "__main__":
    main()
