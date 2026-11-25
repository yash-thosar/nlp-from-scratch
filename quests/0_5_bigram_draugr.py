import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.text import build_vocab, decode, encode, load_text


def perplexity(P, ids):
    probs = P[(ids[:-1], ids[1:])]
    log_p = np.log(probs).mean()
    return np.exp(-log_p)


text = load_text("0_02_tiny_shakespeare.txt")

sorted_chars, stoi, itos = build_vocab(text)

train = text[: int(0.9 * len(text))]
val = text[int(0.9 * len(text)) :]

V = len(sorted_chars)

N = np.zeros((V, V))

ids = encode(train, stoi)
val_ids = encode(val, stoi)
np.add.at(N, (ids[:-1], ids[1:]), 1)
d = {}
for k in [0.01, 0.1, 1, 10]:
    nk = N + k
    P = nk / np.sum(nk, axis=1, keepdims=True)
    d[k] = (perplexity(P, ids), perplexity(P, val_ids))


import matplotlib.pyplot as plt

ks = list(d.keys())
train_ppl = [d[k][0] for k in ks]
val_ppl = [d[k][1] for k in ks]

print(f"{'k':>6} | {'train PPL':>9} | {'val PPL':>8}")
for k, tr, va in zip(ks, train_ppl, val_ppl):
    print(f"{k:>6} | {tr:>9.3f} | {va:>8.3f}")

plt.plot(ks, train_ppl, marker="o", label="train")
plt.plot(ks, val_ppl, marker="o", label="val")
plt.xscale("log")
plt.xlabel("k (add-k smoothing)")
plt.ylabel("perplexity")
plt.title("Midgard: bigram perplexity vs k")
plt.legend()
plt.grid(True, alpha=0.3)

out = ROOT / "assets" / "midgard_ppl_vs_k.png"
out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
