from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module


class GNN(Module):
    def __init__(self):
        super().__init__()
        self.input = Linear(5, 32)
        self.self_layers = [Linear(32, 32), Linear(32, 32)]
        self.message_layers = [Linear(32, 32), Linear(32, 32)]
        self.hidden = Linear(32 * 2 + 10, 128)
        self.output = Linear(128, 1)
        xp = get_array_module()
        for parameter in self.parameters():
            parameter.data = parameter.data.astype(xp.float32)

    def forward(self, batch):
        x, adjacency, mask, features = batch
        mask = Tensor(mask)
        adjacency = Tensor(adjacency)
        h = self.input(Tensor(x)).tanh()
        for self_layer, message_layer in zip(self.self_layers, self.message_layers):
            h = (self_layer(h) + message_layer(adjacency @ h)).tanh()
        pooled = Tensor.concatenate([
            (h * mask).sum(axis=1) / mask.sum(axis=1),
            h.masked_fill(mask.data == 0, -float("inf")).max(axis=1),
            Tensor(features),
        ], axis=1)
        return self.output(self.hidden(pooled).tanh())
