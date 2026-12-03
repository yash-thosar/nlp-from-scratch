import numpy as np


def softmax_ce(logits, y):
    """Mean softmax cross-entropy and its gradient.

    logits: (B, V) float, raw scores
    y:      (B,)   int, correct class per row
    returns: loss (scalar), dlogits (B, V)
    """
    B = logits.shape[0]
    rows = np.arange(B)  # (B,) row numbers 0..B-1

    shifted = logits - logits.max(
        axis=1, keepdims=True
    )  # (B, V), each row's max is now 0
    exp = np.exp(shifted)  # (B, V), computed once
    sum_exp = exp.sum(axis=1, keepdims=True)  # (B, 1)

    log_probs = shifted - np.log(sum_exp)  # (B, V), stable log-softmax
    loss = -log_probs[rows, y].mean()  # pick (n, y_n) for every row

    dlogits = exp / sum_exp  # softmax, a NEW array
    dlogits[rows, y] -= 1  # subtract the one-hot
    dlogits /= B
    return loss, dlogits
