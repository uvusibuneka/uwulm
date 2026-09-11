from .layers import Module
import numpy as np
from .autograd import Tensor

class TransformerBlock(Module):
    pass

class Dropout(Module):
    pass

class Linear(Module):
    def __init__(self, in_features: int, out_features: int):
        self.input = in_features
        self.output = out_features
        self.W = list()
        self.W = [Tensor(data=np.random.rand(in_features + 1).astype(float)) for i in range(out_features)]

    def forward(self, x):
        return x @ self.W


class Sigmoid(Module):
    def __init__(self, in_features: int):
        self.input = in_features

    def forward(self, x):
        return 1 / (1 + x.exp()) 
    

class LayerNorm(Module):
    pass

class TokenEmbedding(Module):
    pass

class PositionalEmbedding(Module):
    pass
