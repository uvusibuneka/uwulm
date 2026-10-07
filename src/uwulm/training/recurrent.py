import numpy as np

from .autograd import Tensor
from .components import Linear
from .layers import Module


class RNN(Module):
    """Recurrent MLP (RMLP)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.fc_in = Linear(
            input_size + hidden_size,
            hidden_size,
        )

        self.fc_hidden = Linear(
            hidden_size,
            hidden_size,
        )

    def forward(self, series):
        if not isinstance(series, Tensor):
            series = Tensor(series)

        if series.data.ndim != 3:
            raise ValueError(
                "RNN expects input of shape "
                "(batch_size, sequence_length, input_size)"
            )

        batch_size, sequence_length, input_size = series.data.shape

        if input_size != self.input_size:
            raise ValueError(
                f"Expected input_size={self.input_size}, got {input_size}"
            )

        h = Tensor(
            np.zeros(
                (batch_size, self.hidden_size),
                dtype=float,
            )
        )

        for t in range(sequence_length):
            x_t = series[:, t, :]

            recurrent_input = Tensor.concatenate(
                (x_t, h),
                axis=1,
            )

            h = self.fc_in(recurrent_input).tanh()
            h = self.fc_hidden(h).tanh()

        return h


def sigmoid(x):
    return Tensor(1.0) / (Tensor(1.0) + (-x).exp())


class GRU(Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        concat_size = input_size + hidden_size
        self.update_gate = Linear(concat_size, hidden_size)
        self.reset_gate = Linear(concat_size, hidden_size)
        self.candidate = Linear(concat_size, hidden_size)

    def forward(self, series):
        if not isinstance(series, Tensor):
            series = Tensor(series)

        if series.data.ndim != 3:
            raise ValueError("GRU expects input of shape (batch_size, sequence_length, input_size)")

        batch_size, sequence_length, input_size = series.data.shape
        if input_size != self.input_size:
            raise ValueError(f"Expected input_size={self.input_size}, got {input_size}")

        h = Tensor(np.zeros((batch_size, self.hidden_size), dtype=float))

        for t in range(sequence_length):
            x_t = series[:, t, :]
            gate_input = Tensor.concatenate((x_t, h), axis=1)
            z = sigmoid(self.update_gate(gate_input))
            r = sigmoid(self.reset_gate(gate_input))
            candidate_input = Tensor.concatenate((x_t, r * h), axis=1)
            h_tilde = self.candidate(candidate_input).tanh()
            h = (Tensor(1.0) - z) * h + z * h_tilde

        return h


class LSTM(Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        concat_size = input_size + hidden_size
        self.forget_gate = Linear(concat_size, hidden_size)
        self.input_gate = Linear(concat_size, hidden_size)
        self.output_gate = Linear(concat_size, hidden_size)
        self.candidate = Linear(concat_size, hidden_size)

    def forward(self, series):
        if not isinstance(series, Tensor):
            series = Tensor(series)

        if series.data.ndim != 3:
            raise ValueError("LSTM expects input of shape (batch_size, sequence_length, input_size)")

        batch_size, sequence_length, input_size = series.data.shape
        if input_size != self.input_size:
            raise ValueError(f"Expected input_size={self.input_size}, got {input_size}")

        h = Tensor(np.zeros((batch_size, self.hidden_size), dtype=float))
        c = Tensor(np.zeros((batch_size, self.hidden_size), dtype=float))

        for t in range(sequence_length):
            x_t = series[:, t, :]
            gate_input = Tensor.concatenate((x_t, h), axis=1)
            f = sigmoid(self.forget_gate(gate_input))
            i = sigmoid(self.input_gate(gate_input))
            o = sigmoid(self.output_gate(gate_input))
            c_tilde = self.candidate(gate_input).tanh()
            c = f * c + i * c_tilde
            h = o * c.tanh()

        return h


class BiLSTM(Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.forward_lstm = LSTM(input_size, hidden_size)
        self.backward_lstm = LSTM(input_size, hidden_size)

    def forward(self, series):
        if not isinstance(series, Tensor):
            series = Tensor(series)

        if series.data.ndim != 3:
            raise ValueError("BiLSTM expects input of shape (batch_size, sequence_length, input_size)")

        batch_size, sequence_length, input_size = series.data.shape
        if input_size != self.input_size:
            raise ValueError(f"Expected input_size={self.input_size}, got {input_size}")

        forward_h = self.forward_lstm(series)
        reversed_steps = [
            series[:, sequence_length - 1 - t, :]
            for t in range(sequence_length)
        ]
        reversed_series = Tensor.concatenate(
            [step.reshape(batch_size, 1, input_size) for step in reversed_steps],
            axis=1,
        )
        backward_h = self.backward_lstm(reversed_series)
        return Tensor.concatenate((forward_h, backward_h), axis=1)
