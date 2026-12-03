import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.optim import SGD, Adam, Momentum


def run(make_opt, steps=2000):
    x = np.array([0.0])  # float array, so it can change in place
    grad = np.zeros_like(x)  # the optimizer reads this same array
    opt = make_opt([(x, grad)])
    for _ in range(steps):
        grad[...] = 2 * (x - 3)  # write the gradient in place
        opt.update()
    return x[0]


print("SGD:     ", run(lambda pg: SGD(pg, step_size=1e-2)))
print("Momentum:", run(lambda pg: Momentum(pg, step_size=1e-2)))
print("Adam:    ", run(lambda pg: Adam(pg, step_size=1e-2)))
