import sys
sys.path.insert(0, '.')
import numpy as np
np.random.seed(42)
from reproduction.fig910 import _arrival_counts

counts = _arrival_counts(100, "beta", 10)
print("counts:", counts, "sum:", counts.sum())
