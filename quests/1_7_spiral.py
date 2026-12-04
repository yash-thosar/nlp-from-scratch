import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.layers import Linear, ReLU, Sequential
from forge.losses import softmax_ce
from forge.optim import Adam

X = np.zeros((300, 2), dtype=np.float64)
Y = np.zeros(300, dtype=np.int32)
rng = np.random.default_rng(seed=0)
for k in range(3):
    for i in range(100):
        r = i / 99
        theta = 4 * k + 4 * r + rng.standard_normal() * 0.2
        X[k * 100 + i] = [r * math.sin(theta), r * math.cos(theta)]
        Y[k * 100 + i] = k


plt.figure(figsize=(5, 5))
plt.scatter(X[:, 0], X[:, 1], c=Y, cmap="viridis", s=15)  # colour = class
plt.axis("equal")  # circles stay round
plt.title("Spiral dataset")
plt.savefig(ROOT / "assets" / "spiral_data.png", dpi=150)
plt.show()


# Building Model : Linear(2 -> 100) -> ReLU -> Linear (100 -> 3)

Linear1 = Linear(2, 100)
ReLU1 = ReLU()
Linear2 = Linear(100, 3)
layers = [Linear1, ReLU1, Linear2]

model = Sequential(layers)

optimizer = Adam(model.params(), step_size=1e-2)

for i in range(2001):
    logits = model.forward(X)
    loss, dlogits = softmax_ce(logits, Y)
    model.backward(dlogits)
    optimizer.update()
    if (i) % 100 == 0:
        predicted = np.argmax(logits, axis=1)
        accuracy = (predicted == Y).mean()
        print("i: ", i, "loss: ", loss, "accuracy: ", accuracy)


# ---- decision boundary ----
n = 300
xs = np.linspace(-1.1, 1.1, n)
xx, yy = np.meshgrid(xs, xs)  # each (n, n)

grid = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (n*n, 2), same layout as X
preds = model.forward(grid).argmax(axis=1)  # (n*n,) class per grid point
preds = preds.reshape(xx.shape)  # back to (n, n)

plt.figure(figsize=(6, 6))
plt.contourf(xx, yy, preds, levels=[-0.5, 0.5, 1.5, 2.5], cmap="viridis", alpha=0.3)
plt.scatter(X[:, 0], X[:, 1], c=Y, cmap="viridis", s=15, edgecolors="k", linewidths=0.3)
plt.axis("equal")
plt.title("Spiral: decision regions (NumPy forge)")
plt.savefig(ROOT / "assets" / "spiral_boundary.png", dpi=150)
plt.show()
