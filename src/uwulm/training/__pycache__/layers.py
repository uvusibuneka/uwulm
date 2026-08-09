from abc import ABC, abstractmethod

class Module(ABC):
    def __init__(self):
        self.training = False

    @abstractmethod
    def forward(self):
        raise NotImplementedError

    @abstractmethod
    def backward(self, gradient_out):
        raise NotImplementedError

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()
    def parameters(self):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    