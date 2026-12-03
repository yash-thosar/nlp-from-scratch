import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

from forge.gradcheck import numerical_grad, rel_error
from forge.layers import ReLU, Sigmoid, Tanh

rng = np.random.default_rng(0)

for Layer in [ReLU, Tanh, Sigmoid]:
    layer = Layer()
    x = rng.standard_normal((4, 5))  # (B, D)
    x[np.abs(x) < 1e-3] = 0.1  # keep ReLU away from its kink at 0
    R = rng.standard_normal((4, 5))  # fixed upstream gradient, dL/dy = R

    # analytic first (numerical_grad will overwrite the cache)
    layer.forward(x)
    dx = layer.backward(R)

    # numeric
    def f(layer=layer, x=x, R=R):
        return (layer.forward(x) * R).sum()

    num = numerical_grad(f, x)

    err = rel_error(dx, num)
    print(
        f"{Layer.__name__:8s} rel err = {err:.2e}  {'PASS' if err < 1e-6 else 'FAIL'}"
    )

print("sigmoid(0) =", Sigmoid().forward(np.array([0.0])))  # should be [0.5]
