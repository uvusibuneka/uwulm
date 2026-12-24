import numpy as np
import pytest
import torch

from nn_from_scratch.core.autograd import Tensor
from nn_from_scratch.core.optimizers import (
    SGD,
    AdaGrad,
    Adam,
    AdamW,
    RMSProp,
)

GRADIENTS = [
    np.array([0.2, -0.3, 0.5], dtype=np.float64),
    np.array([-0.1, 0.4, 0.2], dtype=np.float64),
    np.array([0.7, -0.2, -0.4], dtype=np.float64),
]


def run_comparison(
    custom_parameter: Tensor,
    custom_optimizer,
    torch_parameter: torch.nn.Parameter,
    torch_optimizer: torch.optim.Optimizer,
    *,
    steps: int = 3,
    atol: float = 1e-10,
) -> None:
    for step, gradient in enumerate(GRADIENTS[:steps], start=1):
        custom_parameter.grad[...] = gradient

        torch_parameter.grad = torch.tensor(
            gradient,
            dtype=torch.float64,
        )

        custom_optimizer.step()
        torch_optimizer.step()

        np.testing.assert_allclose(
            custom_parameter.data,
            torch_parameter.detach().numpy(),
            rtol=1e-9,
            atol=atol,
            err_msg=f"Parameters differ after step {step}",
        )


def make_parameters() -> tuple[Tensor, torch.nn.Parameter]:
    initial_value = np.array(
        [1.0, -2.0, 3.0],
        dtype=np.float64,
    )

    custom_parameter = Tensor(initial_value.copy())

    torch_parameter = torch.nn.Parameter(
        torch.tensor(
            initial_value,
            dtype=torch.float64,
        )
    )

    return custom_parameter, torch_parameter


def test_sgd_matches_pytorch() -> None:
    custom_parameter, torch_parameter = make_parameters()

    custom_optimizer = SGD(
        params=[custom_parameter],
        lr=0.01,
        weight_decay=0.1,
    )

    torch_optimizer = torch.optim.SGD(
        params=[torch_parameter],
        lr=0.01,
        weight_decay=0.1,
    )

    run_comparison(
        custom_parameter,
        custom_optimizer,
        torch_parameter,
        torch_optimizer,
    )


def test_adagrad_matches_pytorch() -> None:
    custom_parameter, torch_parameter = make_parameters()

    custom_optimizer = AdaGrad(
        params=[custom_parameter],
        lr=0.01,
        eps=1e-8,
        weight_decay=0.1,
    )

    torch_optimizer = torch.optim.Adagrad(
        params=[torch_parameter],
        lr=0.01,
        eps=1e-8,
        weight_decay=0.1,
        lr_decay=0.0,
        initial_accumulator_value=0.0,
    )

    run_comparison(
        custom_parameter,
        custom_optimizer,
        torch_parameter,
        torch_optimizer,
    )


def test_rmsprop_matches_pytorch() -> None:
    custom_parameter, torch_parameter = make_parameters()

    custom_optimizer = RMSProp(
        params=[custom_parameter],
        lr=0.01,
        weight_decay=0.1,
        eps=1e-8,
        beta_g=0.9,
    )

    torch_optimizer = torch.optim.RMSprop(
        params=[torch_parameter],
        lr=0.01,
        alpha=0.9,
        eps=1e-8,
        weight_decay=0.1,
        momentum=0.0,
        centered=False,
    )

    run_comparison(
        custom_parameter,
        custom_optimizer,
        torch_parameter,
        torch_optimizer,
    )


def test_adam_matches_pytorch() -> None:
    custom_parameter, torch_parameter = make_parameters()

    custom_optimizer = Adam(
        params=[custom_parameter],
        lr=0.01,
        weight_decay=0.1,
        eps=1e-8,
        beta_m=0.9,
        beta_g=0.999,
    )

    torch_optimizer = torch.optim.Adam(
        params=[torch_parameter],
        lr=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.1,
    )

    run_comparison(
        custom_parameter,
        custom_optimizer,
        torch_parameter,
        torch_optimizer,
        atol=1e-9,
    )


def test_adamw_matches_pytorch() -> None:
    custom_parameter, torch_parameter = make_parameters()

    custom_optimizer = AdamW(
        params=[custom_parameter],
        lr=0.01,
        weight_decay=0.1,
        eps=1e-8,
        beta_m=0.9,
        beta_g=0.999,
    )

    torch_optimizer = torch.optim.AdamW(
        params=[torch_parameter],
        lr=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.1,
    )

    run_comparison(
        custom_parameter,
        custom_optimizer,
        torch_parameter,
        torch_optimizer,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "optimizer_name",
    ["sgd", "adagrad", "rmsprop", "adam", "adamw"],
)
def test_zero_grad(optimizer_name: str) -> None:
    parameter = Tensor(np.array([1.0, 2.0], dtype=np.float64))
    parameter.grad[...] = [3.0, 4.0]

    optimizers = {
        "sgd": lambda: SGD(
            params=[parameter],
            lr=0.01,
        ),
        "adagrad": lambda: AdaGrad(
            params=[parameter],
            lr=0.01,
        ),
        "rmsprop": lambda: RMSProp(
            params=[parameter],
            lr=0.01,
            weight_decay=0.0,
            eps=1e-8,
        ),
        "adam": lambda: Adam(
            params=[parameter],
            lr=0.01,
            weight_decay=0.0,
            eps=1e-8,
        ),
        "adamw": lambda: AdamW(
            params=[parameter],
            lr=0.01,
            weight_decay=0.0,
            eps=1e-8,
        ),
    }

    optimizer = optimizers[optimizer_name]()
    optimizer.zero_grad()

    np.testing.assert_array_equal(
        parameter.grad,
        np.zeros_like(parameter.grad),
    )
