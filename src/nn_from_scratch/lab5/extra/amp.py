


import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[3])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from nn_from_scratch.core.autograd import Tensor
from nn_from_scratch.core.backend import get_array_module

FP32 = np.float32


class AMP:
    def __init__(
        self,
        params: list[Tensor],
        lr: float = 1e-3,
        enabled: bool = True,
        init_scale: float = 2.0**16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ) -> None:
        self._params: list[Tensor] = list(params)
        self._lr = float(lr)
        self._enabled = bool(enabled)
        self._scale = float(init_scale)
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._growth_tracker = 0

        self._found_inf = False
        self._unscaled = False
        self._master = [p.data.astype(FP32).copy() for p in self._params]

    @contextmanager
    def autocast(self) -> Iterator[None]:
        yield

    def scale(self, loss: Tensor) -> Tensor:

        if not self._enabled:
            return loss

        self._unscaled = False
        return loss * Tensor(self._scale)

    def zero_grad(self) -> None:

        xp = get_array_module()
        for p in self._params:
            p.grad = xp.zeros_like(p.data, dtype=FP32)
        self._unscaled = False
        self._found_inf = False

    def step(self) -> None:


        if self._enabled and self._unscaled:
            return

        xp = get_array_module()

        if self._enabled:

            inv = FP32(1.0 / self._scale)
            self._found_inf = False
            for p in self._params:
                p.grad = p.grad.astype(FP32) * inv
                if not xp.isfinite(p.grad).all():
                    self._found_inf = True
            self._unscaled = True

            if self._found_inf:

                self._scale *= self._backoff_factor
                self._growth_tracker = 0
            else:
                self._apply_update()
                self._growth_tracker += 1
                if self._growth_tracker >= self._growth_interval:
                    self._scale *= self._growth_factor
                    self._growth_tracker = 0
        else:

            self._apply_update()

        self._found_inf = False

    def _apply_update(self) -> None:
        for p, master in zip(self._params, self._master):
            g = p.grad.astype(FP32)
            master -= FP32(self._lr) * g

            p.data = master.astype(p.data.dtype)

    @property
    def scale_value(self) -> float:

        return self._scale


_T1_GRAD = 3.2e-8


if __name__ == "__main__":
    np.random.seed(42)


    W = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp1 = AMP([W], lr=1e-3, enabled=False)
    amp1.zero_grad()
    loss = W * Tensor(_T1_GRAD)
    loss.backward()
    assert W.grad.dtype == np.float32
    assert np.allclose(W.grad, _T1_GRAD, rtol=1e-6)
    amp1.step()

    assert np.max(np.abs(W.data - (-1e-3 * _T1_GRAD))) < 1e-15
    print("Тест 1 (enabled=False, маленький градиент жив): ОК")


    W2 = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp2 = AMP([W2], lr=1e-3, enabled=True, init_scale=2.0**16)
    amp2.zero_grad()
    loss2 = amp2.scale(W2 * Tensor(_T1_GRAD))
    loss2.backward()

    assert np.allclose(W2.grad, _T1_GRAD * 2.0**16, rtol=1e-6)
    assert W2.grad.dtype == np.float32
    amp2.step()
    assert W2.grad.dtype == np.float32
    assert np.allclose(W2.grad, _T1_GRAD, rtol=1e-6)
    assert amp2.scale_value == 2.0**16
    assert np.max(np.abs(W2.data - W.data)) < 1e-15
    print("Тест 2 (scaling -> unscale -> шаг совпадает с fp32): ОК")


    W3 = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp3 = AMP([W3], lr=1e-3, enabled=True, init_scale=2.0**16)
    before = W3.data.copy()
    W3.grad = np.array([np.inf], dtype=np.float32)
    amp3.step()
    assert amp3.scale_value == 2.0**16 * 0.5
    assert np.array_equal(W3.data, before)
    assert np.array_equal(amp3._master[0], np.zeros((4, 4), dtype=np.float32))
    print("Тест 3 (inf -> skip шага, backoff S): ОК")


    W4 = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp4 = AMP([W4], lr=1e-3, enabled=True, init_scale=2.0**16)
    for _ in range(2000):
        amp4.zero_grad()
        loss4 = amp4.scale(W4 * Tensor(1.0))
        loss4.backward()
        amp4.step()

    assert amp4.scale_value == 2.0**17


    assert np.allclose(W4.data, -2.0, atol=1e-3)
    print("Тест 4 (рост S за growth_interval шагов): ОК")


    amp5 = AMP([], lr=1e-3, enabled=True)
    with amp5.autocast():

        out = Tensor(20.0).exp()
        assert np.isfinite(out.data).all()
        assert np.allclose(out.data, np.exp(20.0), rtol=1e-5)


        a = Tensor(np.full((1, 4000), 1.0, dtype=np.float16))
        b = Tensor(np.full((4000, 1), 2.0**-11, dtype=np.float16))
        out_mm = a @ b
        assert out_mm.data.dtype == np.float16
        assert np.allclose(out_mm.data, 1.953125, atol=1e-3)


        a2 = Tensor(np.array([[1000.0]], dtype=np.float16))
        b2 = Tensor(np.array([[0.01]], dtype=np.float16))
        assert np.allclose((a2 @ b2).data, 10.0, atol=1e-3)
    print("Тест 5 (autocast-политика Tensor: fp32 exp/matmul-аккумулятор): ОК")

    print("Все тесты прошли")
