import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
from forge.text import build_vocab, decode, encode, load_text

text = load_text("0_02_tiny_shakespeare.txt")
sorted_chars, stoi, itos = build_vocab(text)

char_list = encode(text, stoi)

text_nparr = np.array(char_list, dtype=np.int64)

train = text_nparr[: int(text_nparr.shape[0] * 0.9)]

val = text_nparr[int(text_nparr.shape[0] * 0.9) :]

curr = train[:-1]
nxt = train[1:]

N = np.zeros((len(sorted_chars), len(sorted_chars)))
np.add.at(N, (curr, nxt), 1)
print(int(N.sum()) == len(train) - 1)

P = N / N.sum(axis=1, keepdims=True)

print(np.allclose(P.sum(1), 1))
