# Zero-Pad Upscaling Experiments

## Concept
Expand LLM weight matrices by padding zeros (not interpolation).
Original model behavior preserved exactly. New dims = blank canvas for fine-tuning.

## Key Results (2026-04-05)

| Metric | Value |
|--------|-------|
| Zero-pad ppl match | delta 0.000001 ✓ |
| MaskedLayerNorm | REQUIRED (standard LN breaks stats) |
| New dims learning | loss 10.73→7.08 in 100 epochs |
| Gradient mask | AdamW momentum leaks — needs fix |

## Files

- `verify_zeropad.py` — proves zero-pad preserves ppl. Flags: --masked, --interleaved, --quick
- `finetune_proof.py` — 2-layer GPT-2 proof of concept fine-tuning

## Critical Insights

1. **LayerNorm breaks**: mean=sum/1536 ≠ sum/768. Fix: MaskedLayerNorm (stats from active dims only)
2. **Dead neurons**: all-zero dims have zero gradients. Fix: seed embedding new dims with N(0, 0.001)
3. **AdamW leaks**: gradient mask ×0 doesn't stop momentum updates. Fix: snapshot original values, restore after step
4. **Block padding works**: [orig, zeros] not [orig, 0, orig, 0]. Both work for linear, but block is simpler.

## Next Steps

- [ ] Find smaller pretrained model with decent baseline (not 2-layer random)
- [ ] Fix gradient freezing (snapshot+restore pattern)
- [ ] Train on larger text, more epochs
- [ ] Visualize learned new dims through spring simulator
- [ ] Compare: what patterns emerge in new vs original dims?

## helgard's Key Idea
Train ONLY new dims → extract learned weights → feed to spring simulator → 
find what structure emerges. The new dims are a clean experiment: 
no pretrained baggage, pure learned signal from new data.
