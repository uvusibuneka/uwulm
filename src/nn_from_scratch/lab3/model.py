from ..core.autograd import Tensor
from ..core.layers import Linear, Module
from .recurrent import GRU, LSTM, RNN, BiLSTM


class UsageModel(Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        recurrent_type: str = "rnn",
        mlp_size: int | None = None,
        skip_last_input: bool = True,
        linear_residual: bool = False,
    ):
        super().__init__()

        if mlp_size is None:
            mlp_size = max(hidden_size // 2, 1)

        recurrent_type = recurrent_type.lower()
        recurrent_classes = {
            "rnn": RNN,
            "rmlp": RNN,
            "gru": GRU,
            "lstm": LSTM,
            "bilstm": BiLSTM,
        }
        if recurrent_type not in recurrent_classes:
            raise ValueError("recurrent_type must be one of: rnn, rmlp, gru, lstm, bilstm")

        self.recurrent_type = recurrent_type
        self.skip_last_input = skip_last_input
        self.linear_residual = linear_residual
        self.rnn = recurrent_classes[recurrent_type](
            input_size=input_size,
            hidden_size=hidden_size,
        )
        recurrent_output_size = hidden_size * 2 if recurrent_type == "bilstm" else hidden_size
        head_input_size = (
            recurrent_output_size + input_size if skip_last_input else recurrent_output_size
        )

        self.head_hidden = Linear(
            in_features=head_input_size,
            out_features=mlp_size,
        )

        self.output = Linear(
            in_features=mlp_size,
            out_features=1,
        )
        self.skip_output = (
            Linear(
                in_features=input_size,
                out_features=1,
            )
            if skip_last_input and linear_residual
            else None
        )

    def forward(self, x):
        h = self.rnn(x)
        residual = None

        if self.skip_last_input:
            residual = x[:, -1, :]
            h = Tensor.concatenate((h, residual), axis=1)

        h = self.head_hidden(h).tanh()
        y = self.output(h)
        if self.skip_output is not None and residual is not None:
            y = y + self.skip_output(residual)

        return y
