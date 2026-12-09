# NLP from scratch

I started this project to understand what happens inside a language model. This December I’m building models in NumPy, writing my own backward passes, and using PyTorch to check and rebuild them. It’s a learning project that starts with two-character counts and works up to a small GPT.

[**Open The Nine Realms of NLP**](https://yash-thosar.github.io/nlp-from-scratch/) to follow the quests. Each one has a finish line and hints for when you get stuck. The site also has a study guide, a NumPy reference, two attention paper walkthroughs, and optional Neovim side quests.

## Midgard · Cleared

I trained a character bigram model on Tiny Shakespeare and sampled my first vaguely Shakespearean text. For the boss quest, I measured how much add-k smoothing helped on held-out text. **Validation perplexity reached 11.96 at `k = 1`**, the best of the four settings I tried.

![Midgard plot showing validation perplexity lowest at k = 1](assets/midgard_ppl_vs_k.png)

## Alfheim · Cleared

I built [forge](forge/), a small NumPy library with layers, softmax cross-entropy, optimizers, and a numerical gradient checker. Its first real test was learning a three-arm spiral. The two-layer network went from **32% to 99.3% training accuracy** in that run.

| Training data | Learned decision regions |
| --- | --- |
| ![Three interleaved spiral arms](assets/spiral_data.png) | ![Classifier decision regions curving around the spiral arms](assets/spiral_boundary.png) |

I copied the NumPy weights into the same model in PyTorch. The largest logit difference was **4.4 × 10⁻¹⁶**, and the loss and all four parameter gradients matched within numerical tolerance.

For the Forge Trial, I trained both versions on scikit-learn’s handwritten digits dataset with an 80/20 split. These are single runs on the same Colab CPU runtime.

| Implementation | Validation accuracy | Time including validation |
| --- | ---: | ---: |
| forge (NumPy) | 97.2% | 0.60 s |
| PyTorch | 98.6% | 0.76 s |

## Vanaheim · In progress

I built the WikiText-2 pipeline and counted unigrams, bigrams, and trigrams. The unsmoothed trigram model assigned zero probability to **about 60% of validation positions**, so its perplexity was infinite. Ordinary sentences fail too: the training text contains “it is” 1,219 times but never “it is closely”, so “it is closely related to the american lobster” gets probability zero.

Add-k smoothing makes every probability positive, but with a 30,001-word vocabulary it hands most of the mass to words that never appeared. Linear interpolation works better: it mixes the trigram, bigram, and unigram estimates, with weights tuned on validation. The bigram got the largest weight, because the trigram has no data at most positions.

| Model | Validation perplexity |
| --- | ---: |
| Unsmoothed trigram | ∞ |
| Add-k trigram (`k = 0.001`) | 2,732.52 |
| Unigram only | 867.67 |
| **Interpolated trigram** (λ₃ = 0.2, λ₂ = 0.5, λ₁ = 0.3) | **296.53** |

Even a unigram model, which ignores context entirely, beats the best add-k trigram.

Then I let the interpolated model write 50 words, starting from “patriarchal cathedral”:

```text
patriarchal cathedral has not the <UNK> weight vehicle had unable to remedy these <UNK> solid the ring . earthquake february over ) the s headquarters two groups and stalking patriarchal cathedral @,@ 200 would ' church from . it yankovic parody of men to give it ' rapidly a powerful , loud
```

A few words at a time it sounds plausible, but the passage as a whole goes nowhere, because the model never looks further back than two words. Next up: an embedding layer and Bengio’s neural language model.

## Realms ahead

| Realm | What I’ll build |
| --- | --- |
| Svartalfheim | Word embeddings with PPMI, SVD, and word2vec |
| Jötunheim | RNNs and LSTMs |
| Muspelheim | Sequence taggers with HMMs, Viterbi, and BiLSTMs |
| Niflheim | A sequence-to-sequence model with attention |
| Asgard | A small GPT |
| Helheim (optional) | Experiments with BPE, LoRA, and Transformer backpropagation in NumPy |

The code is in [forge/](forge/), the experiments are in [quests/](quests/), and the PyTorch work is in [notebooks/](notebooks/). If you’re following along, try each quest before opening my solution.

[MIT license](LICENSE)
