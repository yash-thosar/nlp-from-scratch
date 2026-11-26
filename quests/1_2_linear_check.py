import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.layers import Linear

rng = np.random.default_rng(seed=4)

in_dim = 4
out_dim = 3
linear_layer = Linear(in_dim, out_dim)


def check(name, got, want):
    print(f"{name:>5}: {str(got):>8} vs {str(want):>8}")
    assert got == want, f"{name} shape mismatch: {got} != {want}"


# Same layer, several batch sizes: shapes must not depend on B
for B in (5, 1, 7):
    print(f"--- B = {B} ---")

    x = rng.standard_normal((B, in_dim))
    y = linear_layer.forward(x)
    check("y", y.shape, (B, out_dim))

    dy = rng.standard_normal(y.shape)
    dx = linear_layer.backward(dy)
    check("dW", linear_layer.dW.shape, linear_layer.W.shape)
    check("db", linear_layer.db.shape, linear_layer.b.shape)
    check("dx", dx.shape, x.shape)

# params(): 2 pairs, each gradient shaped like its parameter
ps = linear_layer.params()
assert len(ps) == 2, f"params() should return 2 pairs, got {len(ps)}"
print("--- params() ---")
for p, g in ps:
    check("param", g.shape, p.shape)

print("1.2 cleared")
