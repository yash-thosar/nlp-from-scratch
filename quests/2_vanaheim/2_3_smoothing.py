from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
vocab = (DATA / "vocab.txt").read_text(encoding="utf-8").split("\n")
train_ids = np.load(DATA / "train_ids.npy")
V = len(vocab)
N = len(train_ids)
bigram_counts = Counter(zip(train_ids[:-1], train_ids[1:]))
trigram_counts = Counter(zip(train_ids[:-2], train_ids[1:-1], train_ids[2:]))

val_ids = np.load(DATA / "val_ids.npy").tolist()

# ---------- add-k ----------
context = list(zip(val_ids[:-2], val_ids[1:-1]))
val_trigram = list(zip(val_ids[:-2], val_ids[1:-1], val_ids[2:]))
res = {}
frac = [(trigram_counts[a], bigram_counts[b]) for a, b in zip(val_trigram, context)]
for k in [
    1,
    0.1,
    0.01,
    0.001,
    0.0015,
    0.002,
    0.003,
    0.004,
    0.005,
    0.0001,
    0.0005,
    0.00001,
    0.00_0001,
]:
    probs = np.array([(a + k) / (b + k * V) for a, b in frac])
    PPL = np.exp(-(np.log(probs)).mean())
    res[k] = PPL
    print("K: ", k, " PPL: ", PPL)

# ---------- linear interpolation ----------
uni_count = np.bincount(train_ids)

counters = {
    "v": [uni_count[a] for a in val_ids][1:-1],
    "w": [uni_count[a] for a in val_ids][2:],
    "uv": [bigram_counts[a] for a in zip(val_ids, val_ids[1:])][:-1],
    "vw": [bigram_counts[a] for a in zip(val_ids, val_ids[1:])][1:],
    "uvw": [trigram_counts[a] for a in zip(val_ids, val_ids[1:], val_ids[2:])],
}
P1 = np.divide(counters["w"], N)
P2 = np.divide(counters["vw"], counters["v"])
P3 = np.divide(
    counters["uvw"],
    counters["uv"],
    out=np.zeros_like(counters["uvw"], dtype=np.float64),
    where=(np.array(counters["uv"]) != 0),
)

print("P1 min: ", P1.min(), " P1 max: ", P1.max())
print("P2 min: ", P2.min(), " P2 max: ", P2.max())
print("P3 min: ", P3.min(), " P3 max: ", P3.max())
print("% P3 = 0: ", (P3 == 0).mean())
res = {}
for t3 in range(10):
    for t2 in range(10 - t3):
        l2 = t2 / 10
        l3 = t3 / 10
        t1 = 10 - t2 - t3
        l1 = t1 / 10
        P = l1 * P1 + l2 * P2 + l3 * P3
        PPL = np.exp(-(np.log(P)).mean())
        res[(l1, l2, l3)] = PPL

print(
    "BEST LAMBDAS: ",
    min(res, key=lambda k: res[k]),
    " with PPL: ",
    res[min(res, key=lambda k: res[k])],
)
