"""Quick unit test for the metrics module."""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import compute_metrics, print_metrics

# Test 1: perfectly separable scores → EER = 0.00%
y_true  = [1]*50 + [0]*50
y_scores = [0.9]*50 + [0.1]*50
m = compute_metrics(y_true, y_scores)
print_metrics(m, "Unit Test 1: Perfect Separation")
assert m["eer_pct"] == 0.0,   f"Expected EER=0.0, got {m['eer_pct']}"
assert m["roc_auc"] == 100.0, f"Expected AUC=100.0, got {m['roc_auc']}"
print("✓ Test 1 PASSED: EER = 0.00%, AUC = 100.00%\n")

# Test 2: random scores → EER ~ 50%
np.random.seed(42)
y_true2  = [1]*500 + [0]*500
y_scores2 = np.random.rand(1000).tolist()
m2 = compute_metrics(y_true2, y_scores2)
print_metrics(m2, "Unit Test 2: Random Scores")
assert 40 < m2["eer_pct"] < 60, f"Expected EER near 50%, got {m2['eer_pct']}"
print(f"✓ Test 2 PASSED: EER = {m2['eer_pct']}% (expected ~50%)\n")

print("=" * 50)
print("  All metrics unit tests PASSED ✓")
print("=" * 50)
