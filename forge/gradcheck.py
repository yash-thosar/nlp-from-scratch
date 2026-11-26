import numpy as np


def rel_error(a, n):
    num = np.abs(a - n)
    den = np.maximum(np.maximum(np.abs(a), np.abs(n)), 1e-12)
    return np.max(num / den)


def numerical_grad(f, param, h=1e-5):
    results = np.zeros(param.shape)
    for index in np.ndindex(param.shape):
        w = param[index]
        param[index] += h
        f_plus = f()
        param[index] -= 2 * h
        f_minus = f()
        param[index] = w
        results[index] = (f_plus - f_minus) / (2 * h)
    return results
