from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

vocab = (DATA / "vocab.txt").read_text(encoding="utf-8").split("\n")
train_ids = np.load(DATA / "train_ids.npy")
val_ids = np.load(DATA / "val_ids.npy")
V = len(vocab)
N = len(train_ids)
stoi = {t: i for i, t in enumerate(vocab)}
print(f"V = {V}, N (train tokens) = {N}")

# ---- Phase A: three tables, all from TRAIN ----
uni_count = np.bincount(train_ids, minlength=V)  # (V,)  entry i = count of id i
tr = train_ids.tolist()  # plain ints: faster hashing in the Counters
bigram_counts = Counter(zip(tr[:-1], tr[1:]))
trigram_counts = Counter(zip(tr[:-2], tr[1:-1], tr[2:]))

assert len(uni_count) == V and uni_count.sum() == N
print("c(of, the) =", bigram_counts[(stoi["of"], stoi["the"])], "(expect 17284)")

# ---- Phase B: five lookups at each VAL position (u, v -> w) ----
u, v, w = val_ids[:-2], val_ids[1:-1], val_ids[2:]  # (M,) each, M = len(val) - 2
ul, vl, wl = u.tolist(), v.tolist(), w.tolist()

c_w = uni_count[w].astype(np.float64)  # fancy index, no loop
c_v = uni_count[v].astype(np.float64)
c_vw = np.array([bigram_counts[k] for k in zip(vl, wl)], dtype=np.float64)
c_uv = np.array([bigram_counts[k] for k in zip(ul, vl)], dtype=np.float64)
c_uvw = np.array([trigram_counts[k] for k in zip(ul, vl, wl)], dtype=np.float64)

# ---- Phase C: three MLE estimates ----
P1 = c_w / N
P2 = c_vw / c_v  # c(v) > 0 always: every vocab id occurs in train
P3 = np.divide(
    c_uvw, c_uv, out=np.zeros_like(c_uvw), where=c_uv > 0
)  # unseen context -> 0

assert (P1 > 0).all()
for name, P in [("P1", P1), ("P2", P2), ("P3", P3)]:
    assert np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all(), name
print(f"P3 == 0 at {(P3 == 0).mean():.1%} of positions (expect ~59.6%)")

# ---- Phase D: grid over lambdas (tenths as ints, so l1 is exact and >= 0.1) ----
best = None
for t3 in range(10):  # l3 = 0.0 ... 0.9
    for t2 in range(10 - t3):  # leaves l1 >= 0.1
        l3, l2, l1 = t3 / 10, t2 / 10, (10 - t3 - t2) / 10
        p = l3 * P3 + l2 * P2 + l1 * P1  # (M,)
        ppl = np.exp(-np.log(p).mean())
        print(f"l3={l3:.1f}  l2={l2:.1f}  l1={l1:.1f}  PPL={ppl:9.2f}")
        if best is None or ppl < best[0]:
            best = (ppl, l3, l2, l1)

print(
    f"\nbest interpolation: PPL={best[0]:.2f} at l3={best[1]:.1f}, l2={best[2]:.1f}, l1={best[3]:.1f}"
)
print("best add-k (2.3):   PPL=2732.52 at k=0.001")
