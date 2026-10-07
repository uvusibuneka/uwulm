from ..training.layers import Module
from ..training.components import Linear, Sigmoid, Conv2d, MaxPool2d


class MNISTModel(Module):
    def __init__(self):
        super().__init__()

        self.conv1 = Conv2d(kernel_size=5)
        self.pool1 = MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = Conv2d(kernel_size=3)
        self.pool2 = MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = Linear(in_features=25, out_features=128)
        self.sigmoid = Sigmoid(in_features=128)
        self.fc2 = Linear(in_features=128, out_features=10)

        self.layers = [
            self.conv1,
            self.pool1,
            self.conv2,
            self.pool2,
            self.fc1,
            self.sigmoid,
            self.fc2,
        ]

    def _features(self, x):
        """Общий путь до 128-мерного эмбеддинга (выход sigmoid)."""
        batch_size = x.data.shape[0]

        h = x.reshape(batch_size, 28, 28)

        h = self.conv1(h)
        h = self.pool1(h)

        h = self.conv2(h)
        h = self.pool2(h)

        h = h.reshape(batch_size, -1)

        h = self.fc1(h)
        h = self.sigmoid(h)
        return h

    def forward(self, x):
        h = self._features(x)
        return self.fc2(h)

    def embed(self, x):
        """Возвращает 128-мерные эмбеддинги для t-SNE / анализа ошибок."""
        return self._features(x)
    