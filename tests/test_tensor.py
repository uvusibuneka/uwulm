import numpy as np
import torch

from nn_from_scratch.core.autograd import CrossEntropyLoss, Tensor


def assert_close(actual, expected, atol=1e-8):
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-7,
        atol=atol,
    )


def test_add():
    x = Tensor([1.0, 2.0, 3.0])
    y = Tensor([4.0, 5.0, 6.0])

    out = (x + y).sum()

    out.backward()

    tx = torch.tensor(
        [1.0, 2.0, 3.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    ty = torch.tensor(
        [4.0, 5.0, 6.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (tx + ty).sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(x.grad, tx.grad.numpy())
    assert_close(y.grad, ty.grad.numpy())


def test_add_broadcast():
    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )
    b = Tensor([10.0, 20.0, 30.0])

    out = (x + b).sum()

    out.backward()

    tx = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    tb = torch.tensor(
        [10.0, 20.0, 30.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (tx + tb).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())
    assert_close(b.grad, tb.grad.numpy())


def test_mul():
    x = Tensor([1.0, 2.0, 3.0])
    y = Tensor([4.0, 5.0, 6.0])

    out = (x * y).sum()

    out.backward()

    tx = torch.tensor(
        [1.0, 2.0, 3.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    ty = torch.tensor(
        [4.0, 5.0, 6.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (tx * ty).sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(x.grad, tx.grad.numpy())
    assert_close(y.grad, ty.grad.numpy())


def test_mul_broadcast():
    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )
    b = Tensor([2.0, 3.0, 4.0])

    out = (x * b).sum()

    out.backward()

    tx = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    tb = torch.tensor(
        [2.0, 3.0, 4.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (tx * tb).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())
    assert_close(b.grad, tb.grad.numpy())


def test_pow():
    x = Tensor([1.0, 2.0, 3.0])

    out = (x**3).sum()

    out.backward()

    tx = torch.tensor(
        [1.0, 2.0, 3.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (tx**3).sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(x.grad, tx.grad.numpy())


def test_div():
    x = Tensor([2.0, 4.0, 8.0])
    y = Tensor([1.0, 2.0, 4.0])

    out = (x / y).sum()

    out.backward()

    tx = torch.tensor(
        [2.0, 4.0, 8.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    ty = torch.tensor(
        [1.0, 2.0, 4.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (tx / ty).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())
    assert_close(y.grad, ty.grad.numpy())


def test_exp():
    x = Tensor([0.5, 1.0, 2.0])

    out = x.exp().sum()

    out.backward()

    tx = torch.tensor(
        [0.5, 1.0, 2.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.exp().sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(x.grad, tx.grad.numpy())


def test_log():
    x = Tensor([0.5, 1.0, 2.0])

    out = x.log().sum()

    out.backward()

    tx = torch.tensor(
        [0.5, 1.0, 2.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.log().sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(x.grad, tx.grad.numpy())


def test_sum_axis():
    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    out = x.sum(axis=1).sum()

    out.backward()

    tx = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.sum(dim=1).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())


def test_sum_axis_keepdims():
    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    out = x.sum(axis=1, keepdims=True).sum()

    out.backward()

    tx = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.sum(dim=1, keepdim=True).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())


def test_mean():
    x = Tensor([1.0, 2.0, 3.0, 4.0])

    out = x.mean()

    out.backward()

    tx = torch.tensor(
        [1.0, 2.0, 3.0, 4.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.mean()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(x.grad, tx.grad.numpy())


def test_matmul_2d():
    a = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    b = Tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )

    out = (a @ b).sum()

    out.backward()

    ta = torch.tensor(
        a.data,
        dtype=torch.float64,
        requires_grad=True,
    )
    tb = torch.tensor(
        b.data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (ta @ tb).sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(a.grad, ta.grad.numpy())
    assert_close(b.grad, tb.grad.numpy())


def test_matmul_batched():
    rng = np.random.default_rng(42)

    a_data = rng.normal(size=(2, 3, 4, 5))
    b_data = rng.normal(size=(2, 3, 5, 6))

    a = Tensor(a_data)
    b = Tensor(b_data)

    out = (a @ b).sum()

    out.backward()

    ta = torch.tensor(
        a_data,
        dtype=torch.float64,
        requires_grad=True,
    )
    tb = torch.tensor(
        b_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = (ta @ tb).sum()

    tout.backward()

    assert_close(out.data, tout.detach().numpy())
    assert_close(a.grad, ta.grad.numpy())
    assert_close(b.grad, tb.grad.numpy())


def test_reshape():
    x = Tensor(np.arange(24.0).reshape(2, 3, 4))

    out = x.reshape(4, 6).sum()

    out.backward()

    tx = torch.tensor(
        x.data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.reshape(4, 6).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())


def test_transpose():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(2, 3, 4))

    x = Tensor(data)

    out = x.transpose(1, 2, 0).sum()

    out.backward()

    tx = torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx.permute(1, 2, 0).sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())


def test_getitem():
    x = Tensor([1.0, 2.0, 3.0, 4.0])

    out = x[[1, 1, 3]].sum()

    out.backward()

    tx = torch.tensor(
        [1.0, 2.0, 3.0, 4.0],
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = tx[[1, 1, 3]].sum()

    tout.backward()

    assert_close(x.grad, tx.grad.numpy())


def test_same_tensor_used_twice():
    x = Tensor(3.0)

    loss = x * x

    loss.backward()

    assert_close(x.grad, np.array(6.0))


def test_branch_convergence():
    w = Tensor(2.0)

    x = w * Tensor(5.0)

    a = x * Tensor(3.0)
    b = x * Tensor(4.0)

    loss = a + b

    loss.backward()

    assert_close(x.grad, np.array(7.0))
    assert_close(w.grad, np.array(35.0))


def test_cross_entropy():
    logits_data = np.array(
        [1.0, 3.0, 2.0],
        dtype=np.float64,
    )
    target = 1

    logits = Tensor(logits_data)

    criterion = CrossEntropyLoss()
    loss = criterion.forward(logits, target)

    loss.backward()

    torch_logits = torch.tensor(
        logits_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    torch_loss = torch.nn.functional.cross_entropy(
        torch_logits.reshape(1, -1),
        torch.tensor([target]),
    )

    torch_loss.backward()

    assert_close(
        loss.data,
        torch_loss.detach().numpy(),
    )

    assert_close(
        logits.grad,
        torch_logits.grad.numpy(),
    )
