import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from forge.gradcheck import numerical_grad, rel_error

rng = np.random.default_rng(seed=0)
w = rng.random(3)


def f():
    return np.sum(w**2)


num_gradient = numerical_grad(f, w)

a = w * 2

print(rel_error(a, num_gradient))


print("Testing the linear layer\n")
from forge.layers import Linear

B = 3
in_dim = 4
out_dim = 5

linear_layer = Linear(in_dim, out_dim)

x = rng.standard_normal((B, in_dim))

R = rng.standard_normal((B, out_dim))


def f_linear():
    y = linear_layer.forward(x)
    return np.multiply(y, R).sum()


linear_layer.forward(x)
dx = linear_layer.backward(R)

dW = linear_layer.dW.copy()
db = linear_layer.db.copy()
dx_copy = dx.copy()

print("FOR W\n")

numerical_linear_w = numerical_grad(f_linear, linear_layer.W)
print(rel_error(dW, numerical_linear_w))

print("FOR b\n")

numerical_linear_b = numerical_grad(f_linear, linear_layer.b)
print(rel_error(db, numerical_linear_b))


print("FOR x\n")

numerical_linear_x = numerical_grad(f_linear, x)
print(rel_error(dx_copy, numerical_linear_x))
