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
        self.dW[...] = np.transpose(self.x) @ dy
        self.db[...] = dy.sum(axis=0)
        return dy @ np.transpose(self.W)

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return np.where(self.mask, x, 0)

    def backward(self, dout):
        return dout * self.mask

    def params(self):
        return []


class Tanh:
    def forward(self, x):
        self.y = np.tanh(x)
        return self.y

    def backward(self, dy):
        return dy * (1 - self.y**2)

    def params(self):
        return []


class Sigmoid:
    def forward(self, x):
        self.y = 1 / (1 + np.exp(-x))
        return self.y

    def backward(self, dy):
        return dy * self.y * (1 - self.y)

    def params(self):
        return []


class Sequential:
    """
    Takes in objects of layers during initialisation
    """

    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, dout):
        for l in reversed(self.layers):
            dout = l.backward(dout)
        return dout

    def params(self):
        return [a for l in self.layers for a in l.params()]
