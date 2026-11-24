from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_text(filename):
    DATA = ROOT / "data" / filename

    with open(DATA, encoding="utf-8") as f:
        text = f.read()

    return text


def build_vocab(text):
    chars = set(text)
    sorted_chars = sorted(chars)
    stoi = {}
    itos = {}

    for index, char in enumerate(sorted_chars):
        stoi[char] = index
        itos[index] = char

    return sorted_chars, stoi, itos


def encode(s, stoi):
    return [stoi[c] for c in s]


def decode(ids, itos):
    return "".join([itos[i] for i in ids])
