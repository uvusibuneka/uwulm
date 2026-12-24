from abc import ABC, abstractmethod

from nn_from_scratch.core.backend import get_array_module


class Optimizer(ABC):
    def __init__(self, params):
        self.params = list(params)

    @abstractmethod
    def step(self) -> None:
        pass

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad.fill(0)


class SGD(Optimizer):
    def __init__(self, lr: float, params, weight_decay: float = 0.0):
        super().__init__(params)
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0

    def step(self):
        self.t += 1
        for p in self.params:
            if p.grad is None:
                continue
            reg_grad = p.grad + self.weight_decay * p.data
            p.data -= self.lr * reg_grad


class AdaGrad(SGD):
    def __init__(self, lr: float, params, eps: float = 1e-9, weight_decay: float = 0.0):
        super().__init__(lr, params, weight_decay)
        np = get_array_module()
        self.eps = eps
        self.weight_decay = weight_decay
        self.G = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        np = get_array_module()
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            reg_grad = p.grad + self.weight_decay * p.data
            self.G[i] += reg_grad**2
            p.data -= self.lr * reg_grad / (np.sqrt(self.G[i]) + self.eps)


class RMSProp(AdaGrad):
    def __init__(self, lr, params, weight_decay=0.0, eps=1e-9, beta_g=0.9):
        super().__init__(lr, params, eps, weight_decay)
        self.beta_g = beta_g
        self.t = 0

    def step(self):
        np = get_array_module()
        self.t += 1

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            reg_grad = p.grad + self.weight_decay * p.data
            self.G[i] = self.beta_g * self.G[i] + (1 - self.beta_g) * reg_grad**2
            p.data -= self.lr * reg_grad / (np.sqrt(self.G[i]) + self.eps)


class Adam(AdaGrad):
    def __init__(self, lr, params, weight_decay=0.0, eps=1e-9, beta_g=0.999, beta_m=0.9):
        super().__init__(lr, params, eps, weight_decay)
        np = get_array_module()
        self.beta_g = beta_g
        self.beta_m = beta_m
        self.t = 0
        self.M = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        np = get_array_module()
        self.t += 1

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            reg_grad = p.grad + self.weight_decay * p.data
            self.G[i] = self.beta_g * self.G[i] + (1 - self.beta_g) * reg_grad**2
            self.M[i] = self.beta_m * self.M[i] + (1 - self.beta_m) * reg_grad
            corrected_momentum = self.M[i] / (1 - self.beta_m**self.t)
            corrected_g = self.G[i] / (1 - self.beta_g**self.t)
            p.data -= self.lr * corrected_momentum / (np.sqrt(corrected_g) + self.eps)


class AdamW(AdaGrad):
    def __init__(self, lr, params, weight_decay=0.01, eps=1e-9, beta_g=0.999, beta_m=0.9):
        super().__init__(lr, params, eps, weight_decay)
        np = get_array_module()
        self.beta_g = beta_g
        self.beta_m = beta_m
        self.t = 0
        self.M = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        np = get_array_module()
        self.t += 1

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            self.G[i] = self.beta_g * self.G[i] + (1 - self.beta_g) * grad**2
            self.M[i] = self.beta_m * self.M[i] + (1 - self.beta_m) * grad
            corrected_momentum = self.M[i] / (1 - self.beta_m**self.t)
            corrected_g = self.G[i] / (1 - self.beta_g**self.t)
            p.data -= (
                self.lr * corrected_momentum / (np.sqrt(corrected_g) + self.eps)
                + self.lr * self.weight_decay * p.data
            )


def newton_schulz(G, steps=5, eps=1e-7):
    xp = get_array_module()
    X = G.astype(xp.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (xp.linalg.norm(X) + eps)

    for _ in range(steps):
        A = X @ X.T
        B = -4.7750 * A + 2.0315 * (A @ A)
        X = 3.4445 * X + B @ X

    return X.T if transposed else X


class Muon(Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.01):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        xp = get_array_module()
        self.M = [xp.zeros_like(p.data, dtype=xp.float32) for p in self.params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None or p.grad.ndim != 2:
                continue
            G = p.grad.astype(self.M[i].dtype)
            self.M[i] = self.momentum * self.M[i] + (1 - self.momentum) * G
            update = (1 - self.momentum) * G + self.momentum * self.M[i]
            update = newton_schulz(update)
            scale = 0.2 * max(p.data.shape) ** 0.5
            p.data *= 1 - self.lr * self.weight_decay
            p.data -= self.lr * scale * update
