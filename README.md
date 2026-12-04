# nlp-from-scratch

Building NLP models from scratch: first in plain NumPy (my own library, `forge/`), then again in
PyTorch. Quests follow my "Nine Realms of NLP" plan, one realm at a time.

## Use this for your own learning

This repo comes with **The Nine Realms of NLP**, the quest site I use to plan and track the whole
journey: 60+ quests from a character bigram model to your own GPT, each with a "done when"
target, a 3-step hint ladder, a 25-minute stuck timer, NumPy pattern cards, reading guides for
two key papers, and optional Neovim side quests.

**▶ Open it: https://yash-thosar.github.io/nlp-from-scratch/**

### How to use it

1. **Start your own repo** with the same layout: `forge/` for your library (code later realms
   reuse), `quests/` for one script per quest (a folder per realm), `notebooks/` for the
   Colab/PyTorch quests, `assets/` for plots, `data/` (gitignored).
2. **Work one quest at a time.** Open it, read the "Done when" box, write the code yourself.
3. **Stuck for 25 minutes?** Climb one rung of the hint ladder: Concept → Pseudocode → Snippet.
4. **Tick quests off** as you finish. Progress is saved in *your* browser (localStorage), so
   it's private to you, but clearing site data resets it, and the hosted site and a local
   copy keep separate progress.
5. **Stopping rule:** end the day when the next quest is Loot or a Scroll. If a Trial is next,
   read its Hint I first. Write tomorrow's first move in the Save Point box.

Keys: `1`–`6` switch tabs, `/` searches, `n` jumps to the next quest, `b` goes back to the quest.

### Good to know

- **Spoilers:** my own solutions live in `forge/` and `quests/`. Try each quest first.
- **NumPy first, Torch second:** each model is built in NumPy, then rebuilt in PyTorch. Torch
  and GPU quests run on Google Colab; the NumPy quests run on any laptop.
- **Course references:** some quests mention "Assignment Project N" or a datasets PDF. Those
  come from IIT Kharagpur's CS60075 NLP course; the quest text has everything you need.
- **Neovim side quests are optional.** They assume
  [kickstart.nvim](https://github.com/nvim-lua/kickstart.nvim) plus a few custom keymaps from my
  [dotfiles](https://github.com/yash-thosar/dotfiles).
- **Offline:** you can also download `docs/index.html` and open it directly. Fonts, math
  rendering and syntax highlighting load from CDNs, so it looks best with internet access.

## Layout

```
forge/       my library
               text.py       load_text, build_vocab, encode, decode
               layers.py     Linear, ReLU, Tanh, Sigmoid, Sequential
               losses.py     softmax_ce
               optim.py      SGD, Momentum, Adam
               gradcheck.py  numerical_grad, rel_error
quests/      one NumPy script per quest, run locally
               0_midgard/
               1_alfheim/
notebooks/   one Colab notebook per PyTorch quest
               1_alfheim/    1_8_mirror.ipynb, 1_B_forge_trial.ipynb
assets/      plots used in this README
docs/        the quest site (GitHub Pages)
data/        datasets (gitignored)
```

Each notebook starts with a setup cell that clones this repo and adds it to `sys.path`, so
`forge` imports work on Colab exactly as they do locally.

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

---

## Alfheim: the forge (my own mini-PyTorch)

Layers that know their own derivatives, a gradient checker to prove them right, a loss, and
optimizers. Everything later realms build on.

**What I built**

| Module | Contents | Check |
|---|---|---|
| `forge/gradcheck.py` | `numerical_grad` (central differences, $h = 10^{-5}$), `rel_error` | `rel_error(a, a) = 0` |
| `forge/layers.py` | `Linear`, `ReLU`, `Tanh`, `Sigmoid` | gradcheck: Linear W 3.0e-10, b 4.1e-10, x 4.5e-10; activations ~1e-10 |
| `forge/layers.py` | `Sequential`: forward in order, backward in reverse, flat `params()` | trains the spiral below |
| `forge/losses.py` | `softmax_ce`: stable (row-max shift), fully vectorized | gradcheck 3.7e-10; loss = $\log V$ for uniform logits |
| `forge/optim.py` | `SGD`, `Momentum`, `Adam` (bias-corrected), all in-place | all reach x = 3.000 on $(x-3)^2$ from x = 0 (2000 steps, lr 1e-2) |

The layer contract: `forward(x)` caches what backward needs, `backward(dy)` returns `dx` and
writes `dW`, `db` **in place**, `params()` returns `[(W, dW), (b, db)]`. The optimizer receives
those pairs once and keeps reading the same gradient arrays every step.

**Softmax + cross-entropy gradient**

$$
\frac{\partial L}{\partial z} = \frac{1}{B}\big(\text{softmax}(z) - \text{onehot}(y)\big)
$$

Prediction minus target: the correct logit is pushed up by the probability it is missing, and
every wrong logit is pushed down by the probability it wrongly took.

**Spiral (1.7)**

3-arm spiral, 300 points. Linear(2→100) → ReLU → Linear(100→3), full batch, Adam (lr 1e-2),
2000 steps. Initial loss 1.107 (≈ $\log 3$), initial accuracy 32% (≈ chance), final train
accuracy **99.3%**.

| Data | Decision regions |
|---|---|
| ![Spiral data](assets/spiral_data.png) | ![Spiral decision regions](assets/spiral_boundary.png) |

The hidden ReLU layer lets the boundaries curl with the arms; a single linear layer could only
draw straight lines. The remaining errors sit at the centre, where all three arms start.

**Mirror in Torch (1.8)**

Same MLP built twice: forge, and `nn.Sequential` in float64 with my NumPy weights copied in
(transposed, since `nn.Linear.weight` is `(out, in)`). One batch through both:

| Check | Result |
|---|---|
| logits | match, max abs difference 4.4e-16 |
| loss (`softmax_ce` vs `F.cross_entropy`) | match |
| gradients, 4 tensors (`dW`, `db` per layer vs `.grad`) | all match (`np.allclose`) |

So my whole forward, loss and backward chain computes exactly what autograd computes. The weight
gradient is transposed for the same reason the weight is: each derivative travels with its
weight,

$$
\texttt{dW}[i, j] = \frac{\partial L}{\partial W_{ij}} = \texttt{weight.grad}[j, i]
$$

Notebook: `notebooks/1_alfheim/1_8_mirror.ipynb`.

**Boss: The Forge Trial (1.B)**

sklearn `load_digits`: 1797 images of 8×8 pixels (64 features, values 0–16), 10 balanced classes
(~180 each). Scaled to [0, 1], shuffled with a fixed seed, split 80/20 into 1437 train / 360 val.
Model Linear(64→64) → ReLU → Linear(64→10), mini-batches of 64, Adam (lr 1e-3), 50 epochs.
Untrained loss 2.29 ≈ $\ln 10$, as expected for 10 classes.

Both versions timed in the same Colab CPU runtime (training plus a val pass each epoch):

| Library | Val accuracy | Training time |
|---|---|---|
| forge (my NumPy library) | 97.2% | **0.60 s** |
| PyTorch (CPU) | 98.6% | 0.76 s |

On my laptop, the forge script (`quests/1_alfheim/1_B_load_digits.py`) reaches 97.5% val in
0.37 s. The accuracy gap is initialization and shuffle noise (one point on 360 val images is
about 4 images), not a library difference.

**Why forge is faster here.** One step multiplies a batch of 64 by a 64×64 matrix, about
$2.6 \times 10^5$ multiply-adds, which takes microseconds. At that size the time goes to the
work *around* the math: torch records every op for autograd, dispatches each op through its
dtype/device checks, and runs module and optimizer bookkeeping. forge calls NumPy's matmul
almost directly. With large layers or a GPU, the math dominates and torch wins by orders of
magnitude.

Notebook: `notebooks/1_alfheim/1_B_forge_trial.ipynb`.

**Lessons**

- Backward = upstream gradient × local derivative, elementwise. The local derivative comes
  from values cached in forward.
- Gradcheck can pass on a wrong forward; also sanity-check forward values (`sigmoid(0) = 0.5`,
  loss = $\log V$ for uniform logits).
- A numerical gradient never matches exactly: ~1e-10 relative error is a pass, not "almost".
- Stateful layers: run the analytic backward before `numerical_grad`, which overwrites the
  cache. A pure function like `softmax_ce` has no cache, so order doesn't matter.
- In place vs rebind: `p -= lr * g` and `m[...] = ...` change the stored array;
  `p = p - lr * g` only moves the name. Optimizer state and gradients must be updated in place.
- Never exponentiate raw logits: shift each row by its max, and compute log-softmax directly.
- Fancy indexing: put both index arrays in one bracket, `a[rows, y]`. Chained `a[rows][y] -= 1`
  writes into a temporary copy and silently does nothing.
- Classes are objects: `ReLU` is the class, `ReLU()` is a layer.
- Nested comprehensions read left to right, outer loop first:
  `[a for l in layers for a in l.params()]`.
- Floats never land exactly on a target: loop a fixed number of steps, don't `while x != 3`.
- Cross-entropy uses the natural log, so an untrained model starts at $\ln(\text{classes})$:
  1.10 for the spiral, 2.30 for digits. $\log_2$ would measure bits instead.
- Scale inputs to about size 1. The $1/\sqrt{\text{in}}$ weight init assumes it; raw 0–16
  pixels make every first-layer unit start about 16× too large.
- Two different shuffles: the split permutation is done once and never changes; a fresh
  permutation of the train rows every epoch gives new random batches.
- Batching: `for start in range(0, N, batch_size)` with `perm[start : start + batch_size]`.
  Hand-counted loop bounds gave me an off-by-one (one row never trained) and an empty last
  batch (an Adam step with no data).
- torch adds onto `.grad`, so call `optimizer.zero_grad()` every step. Forgetting it made my
  first torch run lurch between 62% and 96%. My forge layers write `dW[...] =` and don't
  need it.
- torch: weight copies go inside `torch.no_grad()`, written in place with `.copy_()`; the
  forward pass for a gradient check must be outside it. Call `model(x)`, not
  `model.forward(x)`.
- In a notebook, only "Restart session → Run all" proves it works from scratch.
