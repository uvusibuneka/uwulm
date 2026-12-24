from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module


class GCN(Module):
    def __init__(self):
        super().__init__()
        self.layers = [Linear(5, 64, bias=False), Linear(64, 64, bias=False)]
        self.hidden = Linear(64 * 2 + 10, 128)
        self.output = Linear(128, 1)
        xp = get_array_module()
        for parameter in self.parameters():
            parameter.data = parameter.data.astype(xp.float32)

    def forward(self, batch):
        x, adjacency, mask, features = batch
        mask = Tensor(mask)
        adjacency = Tensor(adjacency)
        h = Tensor(x)
        for layer in self.layers:
            h = layer(adjacency @ h).tanh()
        pooled = Tensor.concatenate(
            [
                (h * mask).sum(axis=1) / mask.sum(axis=1),
                h.masked_fill(mask.data == 0, -float("inf")).max(axis=1),
                Tensor(features),
            ],
            axis=1,
        )

        return self.output(self.hidden(pooled).tanh())
