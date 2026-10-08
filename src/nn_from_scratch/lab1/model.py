
from ..core.layers import Linear, Module, Sigmoid


class Mushrooms(Module):
    def __init__(self, d_model, in_features):
        super().__init__()
        layers = [
            Linear(
                in_features=in_features,
                out_features=d_model
            ),
            Sigmoid(
                in_features=d_model
            ),
            Linear(
                in_features=d_model,
                out_features=2
            ),
            Sigmoid(
                in_features=2
            )
        ]
        self.d_model = d_model
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
