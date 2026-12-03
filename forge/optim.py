import numpy as np


class SGD:
    def __init__(self, param_grad_list, step_size=1e-3) -> None:
        self.param_grad_list = param_grad_list
        self.step_size = step_size

    def update(self) -> None:
        for param, grad in self.param_grad_list:
            param -= self.step_size * grad  # in place


class Momentum:
    def __init__(self, param_grad_list, step_size=1e-3, vel_mult=0.9) -> None:
        self.param_grad_list = param_grad_list
        self.step_size = step_size
        self.vel_mult = vel_mult
        self.vels = [np.zeros_like(p) for p, _ in param_grad_list]  # one per param

    def update(self) -> None:
        for (param, grad), vel in zip(self.param_grad_list, self.vels):
            vel[...] = self.vel_mult * vel + grad  # in place: list keeps it
            param -= self.step_size * vel


class Adam:
    def __init__(
        self, param_grad_list, step_size=1e-3, beta_1=0.9, beta_2=0.999, epsilon=1e-8
    ) -> None:
        self.param_grad_list = param_grad_list
        self.step_size = step_size
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.ms = [np.zeros_like(p) for p, _ in param_grad_list]  # 1st moment
        self.vs = [np.zeros_like(p) for p, _ in param_grad_list]  # 2nd moment
        self.t = 0

    def update(self) -> None:
        self.t += 1  # first step uses t = 1
        b1, b2 = self.beta_1, self.beta_2
        for (param, grad), m, v in zip(self.param_grad_list, self.ms, self.vs):
            m[...] = b1 * m + (1 - b1) * grad
            v[...] = b2 * v + (1 - b2) * grad**2
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            param -= self.step_size * m_hat / (np.sqrt(v_hat) + self.epsilon)
