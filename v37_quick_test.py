"""Quick v37 test: just run ws=5.0 es=-0.5 (paper claim: 16/16) and ws=5.0 es=-1.0 (14/16)"""
import sys
sys.path.insert(0, '.')

# Import everything from v37
from v37_interleaved_zeropad import *

print("v37 Quick Test — Interleaved Zeropad")
print(f"  Layout: {N_HEADS} heads × {NEW_HEAD_DIM} dims = {ND}")

t0 = time.time()

# Test 1: ws=5.0, es=-0.5 (paper claim: 16/16)
print("\n" + "="*60)
print("  TEST 1: ws=5.0, es=-0.5 (paper claim: 16/16)")
print("="*60)
m1 = expand_weights_interleaved()
m1.eval()
fill_knowledge(m1, write_scale=5.0, erase_scale=-0.5)
check_tags(m1)
r1 = run_tests(m1, "v37 ws=5.0 es=-0.5")
del m1

# Test 2: ws=5.0, es=-1.0 (paper claim: 14/16)
print("\n" + "="*60)
print("  TEST 2: ws=5.0, es=-1.0 (first run / paper claim: 14/16)")
print("="*60)
m2 = expand_weights_interleaved()
m2.eval()
fill_knowledge(m2, write_scale=5.0, erase_scale=-1.0)
r2 = run_tests(m2, "v37 ws=5.0 es=-1.0")
del m2

print(f"\nTotal time: {time.time()-t0:.0f}s")
