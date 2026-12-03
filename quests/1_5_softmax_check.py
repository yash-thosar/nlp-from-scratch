import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.gradcheck import numerical_grad, rel_error
from forge.losses import softmax_ce

B = 4
V = 5
rng = np.random.default_rng(seed=0)

y = rng.integers(0, high=5, size=B)
logits = rng.standard_normal((B, V))

mean_loss, dlogits = softmax_ce(logits, y)


def f():
    mean_loss, _dlogits = softmax_ce(logits, y)
    return mean_loss


num = numerical_grad(f, logits)

res = rel_error(num, dlogits)

print(res)
