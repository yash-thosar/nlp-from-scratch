import numpy as np


class Linear:
    def __init__(self, in_dim, out_dim, seed=None):
        self.in_dim = in_dim
        self.out_dim = out_dim
        rng = np.random.default_rng(seed=seed)
        self.W = rng.standard_normal((self.in_dim, self.out_dim)) / np.sqrt(self.in_dim)
        self.dW = np.zeros((self.in_dim, self.out_dim))
        self.db = np.zeros(out_dim)
        self.b = np.zeros(out_dim)

    def forward(self, x):
        self.x = x
        return (self.x @ self.W) + self.b

    def backward(self, dy):
        self.dW = np.transpose(self.x) @ dy
        self.db = dy.sum(axis=0)
        return dy @ np.transpose(self.W)

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]
