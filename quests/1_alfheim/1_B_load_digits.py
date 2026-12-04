import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sklearn.datasets import load_digits

digits, labels = load_digits(return_X_y=True)
print(digits.shape)
print(labels.shape)
print("Min pixel value: ", np.min(digits), " Max pixel value: ", np.max(digits))
print(np.bincount(labels))

# Normalize data:
digits /= np.max(digits)
rng = np.random.default_rng(seed=0)
order = rng.permutation(digits.shape[0])
train_ids = order[: int(0.8 * len(order))]
val_ids = order[int(0.8 * len(order)) :]

X_train = digits[train_ids]
Y_train = labels[train_ids]
X_val = digits[val_ids]
Y_val = labels[val_ids]
print("train size: ", X_train.shape, " label size: ", Y_train.shape)
print("val size: ", X_val.shape, " label size: ", Y_val.shape)


from forge.layers import Linear, ReLU, Sequential
from forge.losses import softmax_ce
from forge.optim import Adam

layers = [Linear(64, 64, seed=0), ReLU(), Linear(64, 10, seed=1)]
model = Sequential(layers)

# logits = model.forward(X_train)
# loss, _dlogits = softmax_ce(logits, Y_train)

# print(loss)

optimizer = Adam(model.params(), step_size=1e-3)
batch_size = 64
num_epochs = 50

ini_time = time.perf_counter()
for epoch in range(num_epochs):
    perm = rng.permutation(Y_train.shape[0])
    for start in range(0, len(perm), batch_size):
        curr_ids = perm[start : start + batch_size]
        logits = model.forward(X_train[curr_ids])
        loss, dlogits = softmax_ce(logits, Y_train[curr_ids])
        model.backward(dlogits)
        optimizer.update()
    val_logits = model.forward(X_val)
    val_preds = np.argmax(val_logits, axis=1)
    correct = val_preds == Y_val
    accuracy = correct.mean()
    print("epoch: ", epoch, ", Accuracy: ", accuracy * 100)

print("training time: ", time.perf_counter() - ini_time)
