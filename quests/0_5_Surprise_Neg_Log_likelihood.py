import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from forge.text import build_vocab, encode, load_text

text = load_text("0_02_tiny_shakespeare.txt")
train = text[: int(0.9 * len(text))]
val = text[int(0.9 * len(text)) :]
sorted_chars, stoi, itos = build_vocab(text)
V = len(sorted_chars)
N = np.zeros((V, V))
train_ids = encode(train, stoi)
val_ids = encode(val, stoi)
np.add.at(N, (train_ids[:-1], train_ids[1:]), 1)

k = 1
K = np.full((V, V), k)
N = np.add(N, K)
P = N / np.sum(N, axis=1, keepdims=True)

probs = P[val_ids[:-1], val_ids[1:]]

neg_log = -np.log(probs).sum().mean()
perp = np.exp(neg_log)
print("The negative log Likelihood is: ", neg_log)
print("The perplexity is: ", perp)
