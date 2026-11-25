# nlp-from-scratch

Building NLP models from scratch: first in plain NumPy (my own library, `forge/`), then again in
PyTorch. Quests follow my "Nine Realms of NLP" plan, one realm at a time.

## Layout

```
forge/    my library (text.py so far: load_text, build_vocab, encode, decode)
quests/   one script per quest
assets/   plots used in this README
data/     datasets (gitignored)
```

---

## Midgard: character bigram language model

Dataset: Tiny Shakespeare (~1.1M characters, 65-character vocabulary), split 90/10 contiguously
into train / val.

**What I built**

- Char tokenizer (`forge/text.py`): sorted vocab, `stoi` / `itos`, encode / decode round-trip.
- Bigram count matrix $N \in \mathbb{R}^{65 \times 65}$ built with `np.add.at` (no Python loops).
- Row-normalized probabilities $P(c_{t+1} = j \mid c_t = i) = N_{ij} / \sum_k N_{ik}$.
- Sampling 400 characters of pseudo-Shakespeare, both with `rng.choice` and by hand
  (inverse-CDF: `cumsum` + `searchsorted`).
- Average negative log-likelihood and perplexity on val, with add-k smoothing.

**Add-k smoothing: perplexity vs k**

| k    | train PPL | val PPL    |
|------|-----------|------------|
| 0.01 | 11.611    | 12.032     |
| 0.1  | 11.614    | 11.988     |
| 1    | 11.641    | **11.964** |
| 10   | 11.893    | 12.145     |

![Perplexity vs k](assets/midgard_ppl_vs_k.png)

For reference, a uniform model over 65 characters has perplexity 65.

**Why a very large k hurts.** Adding a large k to every count flattens each row of $P$ towards
the uniform distribution ($1/V$ for every character), which washes out the structure the counts
learned. The model becomes less informative, so both train and val perplexity rise; k = 1 gave
the lowest val perplexity on this grid.

**Lessons**

- `np.add.at` accumulates repeated indices; plain fancy-index `+=` does not.
- `keepdims=True` keeps row sums as a column `(V, 1)` so they broadcast across each row.
  On a square matrix, forgetting it does not error; it silently divides by the wrong sums.
- Perplexity is `exp(mean NLL)`: average over the number of predictions, not the vocab size.
- Tune hyperparameters (k) on val, never on train or test.
