from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
vocab = (DATA / "vocab.txt").read_text(encoding="utf-8").split("\n")
train_ids = np.load(DATA / "train_ids.npy")
V = len(vocab)
bigram_counts = Counter(zip(train_ids[:-1], train_ids[1:]))
trigram_counts = Counter(zip(train_ids[:-2], train_ids[1:-1], train_ids[2:]))

val_ids = np.load(DATA / "val_ids.npy").tolist()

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
    print("K: ", k, " PLL: ", PPL)
