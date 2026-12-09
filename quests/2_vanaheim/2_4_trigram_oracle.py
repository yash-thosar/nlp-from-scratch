from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
vocab = (DATA / "vocab.txt").read_text(encoding="utf-8").split("\n")
stoi = {token: i for i, token in enumerate(vocab)}  # word -> id
train_ids = np.load(DATA / "train_ids.npy")
V = len(vocab)
bigram_counts = Counter(zip(train_ids[:-1], train_ids[1:]))
trigram_counts = Counter(zip(train_ids[:-2], train_ids[1:-1], train_ids[2:]))
uni_count = np.bincount(train_ids)

# best weights from 2_3_smoothing.py (val PPL 296.53)
l1, l2, l3 = 0.3, 0.5, 0.2

print("Enter 2 words:(space separated) ")
words = input().lower().split()  # vocab is lowercase
u, v = stoi.get(words[0], 0), stoi.get(words[1], 0)  # unknown word -> <UNK> (id 0)
rng = np.random.default_rng(seed=0)
generated = []
P1 = uni_count / uni_count.sum()  # (V,) same every step, so compute once
for i in range(50):
    c_uv = bigram_counts[(u, v)]
    P2 = np.array([bigram_counts[(v, w)] for w in range(V)]) / uni_count[v]  # (V,)
    P3 = (
        np.array([trigram_counts[(u, v, w)] for w in range(V)]) / c_uv
        if c_uv > 0
        else np.zeros(V)
    )  # (V,)
    P = l1 * P1 + l2 * P2 + l3 * P3  # (V,)
    P = P / P.sum()  # sums to exactly 1
    index = rng.choice(V, p=P)
    generated.append(vocab[index])
    u, v = v, index  # slide the 2-word window
print(" ".join(words + generated))
