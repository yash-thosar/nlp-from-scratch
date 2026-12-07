import math
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

train_ids = np.load(DATA / "train_ids.npy").tolist()
itos = (DATA / "vocab.txt").read_text(encoding="utf-8").split("\n")
assert itos[0] == "<UNK>"

# all three as tuples: zip(ids) gives 1-tuples, so every key looks the same
counters = {
    "unigram": Counter(zip(train_ids)),
    "bigram": Counter(zip(train_ids, train_ids[1:])),
    "trigram": Counter(zip(train_ids, train_ids[1:], train_ids[2:])),
}

for name, counter in counters.items():
    print(f"{name}: {len(counter)} distinct")

for name, counter in counters.items():
    print(f"\nMost common {name}s:")
    for key, count in counter.most_common(5):
        words = " ".join(itos[i] for i in key)
        print(f"  {words!r}: {count}")
val_ids = np.load(DATA / "val_ids.npy").tolist()

context = list(zip(val_ids[:-2], val_ids[1:-1]))
val_trigram = list(zip(val_ids[:-2], val_ids[1:-1], val_ids[2:]))
context_counts = [counters["bigram"][item] for item in context]
trigram_counts = [counters["trigram"][item] for item in val_trigram]

cases = [0, 0, 0]
probs = []
probs_good = []
for a, b in zip(context_counts, trigram_counts):
    if a == 0:
        cases[0] += 1
        probs.append(0)
    elif b == 0:
        cases[1] += 1
        probs.append(0)
    else:
        cases[2] += 1
        probs.append(b / a)
        probs_good.append(b / a)
total = len(context_counts)
probs = np.exp(-(np.log(np.array(probs))).mean())
probs_good = np.exp(-(np.log(np.array(probs_good))).mean())

print(
    " Case 1: ",
    cases[0] / total * 100,
    " Case 2: ",
    cases[1] / total * 100,
    " Case 3: ",
    cases[2] / total * 100,
    "GOOD PROBS: ",
    probs_good,
)

EOS = itos.index(".")
UNK = "<UNK>"
EQUALS_ID = itos.index("=")
val_complete_sentences = []
for k, g in groupby(val_ids, lambda x: x == EOS):
    if not k:
        val_complete_sentences.append(list(g))

print(len(val_complete_sentences))

print(val_complete_sentences[0])

val_good_sentences = [
    s
    for s in val_complete_sentences
    if 8 <= len(s) <= 20 and all(t != 0 and t != EQUALS_ID for t in s)
]

bi, tri = counters["bigram"], counters["trigram"]

sentence_probs = [
    math.prod(tri[t] / bi[t[:2]] if bi[t[:2]] else 0 for t in zip(s, s[1:], s[2:]))
    for s in val_good_sentences
]

print(
    f"\n{len(val_good_sentences)} ordinary val sentences (8-20 tokens, no <UNK>, no =)"
)
print(f"{sentence_probs.count(0)} of them get probability exactly 0")

# the first ordinary sentence with probability 0, and which trigrams killed it
i = sentence_probs.index(0)
s = val_good_sentences[i]
print("\nSentence:", " ".join(itos[t] for t in s))
for t in zip(s, s[1:], s[2:]):
    words = " ".join(itos[w] for w in t)
    if bi[t[:2]] == 0:
        print(
            f"  {words!r}: context {' '.join(itos[w] for w in t[:2])!r} never seen in train"
        )
    elif tri[t] == 0:
        print(
            f"  {words!r}: context seen {bi[t[:2]]} times, but never followed by {itos[t[2]]!r}"
        )

# contrast: an ordinary sentence the trigram model can actually score
nonzero = [p for p in sentence_probs if p > 0]
if nonzero:
    j = sentence_probs.index(nonzero[0])
    print("\nNonzero example:", " ".join(itos[t] for t in val_good_sentences[j]))
    print("  probability:", nonzero[0])
else:
    print("\nNo ordinary sentence got a nonzero probability.")
