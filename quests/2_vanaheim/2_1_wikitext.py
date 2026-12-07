import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

MAX_VOCAB = 30_000  # assignment: keep the 30k most frequent train tokens
MIN_COUNT = 2  # assignment: tokens seen < 2 times in train -> <UNK>
UNK = "<UNK>"


def tokenize(text):
    # a run of word chars, OR a run of punctuation (keeps @-@ and @,@ whole)
    return re.findall(r"\w+|[^\w\s]+", text.lower())


ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

# one long token stream per split (lines are a storage artifact)
splits = {"train": "train", "val": "validation", "test": "test"}
tokens = {name: tokenize(" ".join(ds[hf]["text"])) for name, hf in splits.items()}

counter = Counter(tokens["train"])
counts = np.array(list(counter.values()))

for name, toks in tokens.items():
    print(f"{name} tokens: {len(toks)}")
print("Most common train tokens:", counter.most_common(10))
print("Unique tokens in train:", len(counter))
print("Tokens that occur only once:", (counts == 1).sum())

# vocab: <UNK> = id 0, then tokens by frequency (most_common keeps that order)
itos = [UNK]
for token, count in counter.most_common(MAX_VOCAB):
    if count < MIN_COUNT:
        break  # sorted by count, so everything after this is rarer
    itos.append(token)
stoi = {token: i for i, token in enumerate(itos)}
print("Vocab size (incl. <UNK>):", len(itos))

# encode: unknown tokens -> 0
ids = {
    name: np.array([stoi.get(t, 0) for t in toks], dtype=np.int64)
    for name, toks in tokens.items()
}
print(f"OOV rate on val: {(ids['val'] == 0).mean():.2%}")

# sanity check: decode the first 30 val ids back to text
print("Val decoded:", " ".join(itos[i] for i in ids["val"][:30]))

for name, arr in ids.items():
    np.save(DATA / f"{name}_ids.npy", arr)
(DATA / "vocab.txt").write_text("\n".join(itos), encoding="utf-8")
print("Saved ids and vocab to", DATA)
