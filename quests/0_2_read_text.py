from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "0_02_tiny_shakespeare.txt"

with open(DATA, encoding="utf-8") as f:
    text = f.read()

chars = set(text)
sorted_chars = sorted(chars)
stoi = {}
itos = {}


def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join([itos[i] for i in ids])


for index, char in enumerate(sorted_chars):
    stoi[char] = index
    itos[index] = char

data = np.array(encode(text), dtype=np.int64)
print(data.shape)
n = 0.9
train = data[: int(n * data.shape[0])]
val = data[int(n * data.shape[0]) :]

print(len(sorted_chars))  # print 65.
print(decode(encode("hello")) == "hello")  # should print True.
print(
    len(train), len(val)
)  # should be about 1,003,854 and 111,540, adding up to data.shape[0].
