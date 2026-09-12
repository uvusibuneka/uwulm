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
        self.bias = Tensor(data=[2*np.random.rand(out_features) - 1])
        self.W = Tensor(data=[2*(np.random.rand(in_features).astype(float)) - 1 for i in range(out_features)])

    def forward(self, x):
        return x @ self.W.transpose(1, 0) + self.bias


class Sigmoid(Module):
    def __init__(self, in_features: int):
        self.input = in_features

    def forward(self, x):
        ones = Tensor(1.0)
        return ones / (ones + (-x).exp()) 
    

class LayerNorm(Module):
    pass

class TokenEmbedding(Module):
    pass

class PositionalEmbedding(Module):
    pass
