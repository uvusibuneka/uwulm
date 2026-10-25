"""Mixed precision в терминах torch.autocast + torch.amp.GradScaler, без torch.

Работает поверх существующего Tensor (nn_from_scratch.core.autograd):
    amp.scale(loss).backward() -> amp.step()
    - master fp32-веса: обновляется только master, p.data — «тень»
      (master.astype(p.data.dtype));
    - loss scaling на python-float S (не Tensor);
    - unscale строго в fp32, inf/nan-check по всем .grad;
    - при found_inf шаг пропускается, S ужимается (backoff);
    - иначе S растёт в 2 раза каждые growth_interval чистых шагов.

Контракт на Tensor, на который рассчитан amp.py (реализован в autograd.py):
    - Tensor.grad — ndarray, всегда float32;
    - чувствительные операции (exp, log, sum, mean, max, masked_fill,
      CrossEntropyLoss.forward) считают внутри в float32;
    - __matmul__ аккумулирует в fp32:
          (a.astype(fp32) @ b.astype(fp32)).astype(input_dtype);
    - методы to(dtype)/float()/half() для явного приведения .data.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# Запуск файла напрямую (python amp.py): добавляем src/ в путь
# для абсолютного импорта пакета nn_from_scratch.
_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from nn_from_scratch.core.autograd import Tensor  # noqa: E402
from nn_from_scratch.core.backend import get_array_module  # noqa: E402

FP32 = np.float32


class AMP:
    """autocast (совместимый по API контекст) + GradScaler.

    enabled=True:  fp16-политика forward — внутри Tensor; здесь master-weight,
                   loss scaling, skip-шаг по inf/nan и динамика S.
    enabled=False: fp32-режим для отладки — обычный шаг, S не меняется.
    """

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

        # S — python float на протяжении всей жизни (не Tensor):
        # ни лишних аллокаций, ни кастов.
        self._scale = float(init_scale)
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._growth_tracker = 0

        self._found_inf = False
        self._unscaled = False

        # fp32 master-веса: единственное место жизни обновлений.
        self._master = [p.data.astype(FP32).copy() for p in self._params]

    @contextmanager
    def autocast(self) -> Iterator[None]:
        """Совместимо по API с torch.autocast: политика mixed precision
        (какие операции в каком формате) уже реализована внутри Tensor."""
        yield

    def scale(self, loss: Tensor) -> Tensor:
        """Возвращает loss * S при enabled, иначе loss как есть."""
        if not self._enabled:
            return loss
        # Новый цикл backward: unscale снова разрешён.
        self._unscaled = False
        return loss * Tensor(self._scale)

    def zero_grad(self) -> None:
        """Обнулить .grad у всех params (у master градиентов нет)."""
        xp = get_array_module()
        for p in self._params:
            p.grad = xp.zeros_like(p.data, dtype=FP32)
        self._unscaled = False
        self._found_inf = False

    def step(self) -> None:
        # Защита от двойного unscale: без нового backward (scale()/zero_grad()
        # не вызывались) повторный step() — no-op: градиенты уже поделены на S,
        # веса уже обновлены. Поэтому флаг сбрасывается в scale()/zero_grad(),
        # а не в конце step().
        if self._enabled and self._unscaled:
            return

        xp = get_array_module()

        if self._enabled:
            # unscale строго в fp32 (в fp16 были бы субнормали/потеря точности)
            inv = FP32(1.0 / self._scale)
            self._found_inf = False
            for p in self._params:
                p.grad = p.grad.astype(FP32) * inv
                if not xp.isfinite(p.grad).all():
                    self._found_inf = True
            self._unscaled = True

            if self._found_inf:
                # шаг пропускается: master и тень нетронуты; S — backoff
                self._scale *= self._backoff_factor
                self._growth_tracker = 0
            else:
                self._apply_update()
                self._growth_tracker += 1
                if self._growth_tracker >= self._growth_interval:
                    self._scale *= self._growth_factor
                    self._growth_tracker = 0
        else:
            # fp32-режим: обычный шаг, без unscale и инф-чека; S не меняется
            self._apply_update()

        self._found_inf = False

    def _apply_update(self) -> None:
        for p, master in zip(self._params, self._master):
            g = p.grad.astype(FP32)
            master -= FP32(self._lr) * g
            # тень получает master в родном dtype веса
            p.data = master.astype(p.data.dtype)

    @property
    def scale_value(self) -> float:
        """Текущий масштаб S."""
        return self._scale


# Числа для тестов 1–3: dL/dW = 3.2e-8.
# fp16 не представляет 3.2e-8 (минимум нормали 6.1e-8), fp32 — представляет.
_T1_GRAD = 3.2e-8


if __name__ == "__main__":
    np.random.seed(42)

    # --- Тест 1: baseline (enabled=False) — градиент 3.2e-8 жив в fp32. ---
    W = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp1 = AMP([W], lr=1e-3, enabled=False)
    amp1.zero_grad()
    loss = W * Tensor(_T1_GRAD)
    loss.backward()
    assert W.grad.dtype == np.float32
    assert np.allclose(W.grad, _T1_GRAD, rtol=1e-6)
    amp1.step()
    # W до шага = 0: около нуля шаг 3.2e-11 представим в fp32-мастере.
    assert np.max(np.abs(W.data - (-1e-3 * _T1_GRAD))) < 1e-15
    print("Тест 1 (enabled=False, маленький градиент жив): ОК")

    # --- Тест 2: scaling сохраняет градиент — результат совпадает с тестом 1. ---
    W2 = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp2 = AMP([W2], lr=1e-3, enabled=True, init_scale=2.0**16)
    amp2.zero_grad()
    loss2 = amp2.scale(W2 * Tensor(_T1_GRAD))
    loss2.backward()
    # градиент промасштабирован: dL/dW * S
    assert np.allclose(W2.grad, _T1_GRAD * 2.0**16, rtol=1e-6)
    assert W2.grad.dtype == np.float32
    amp2.step()  # unscale + шаг
    assert W2.grad.dtype == np.float32  # после unscale остаётся fp32
    assert np.allclose(W2.grad, _T1_GRAD, rtol=1e-6)
    assert amp2.scale_value == 2.0**16
    assert np.max(np.abs(W2.data - W.data)) < 1e-15
    print("Тест 2 (scaling -> unscale -> шаг совпадает с fp32): ОК")

    # --- Тест 3: inf в градиенте -> шаг пропускается, S уменьшился. ---
    W3 = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp3 = AMP([W3], lr=1e-3, enabled=True, init_scale=2.0**16)
    before = W3.data.copy()
    W3.grad = np.array([np.inf], dtype=np.float32)
    amp3.step()
    assert amp3.scale_value == 2.0**16 * 0.5
    assert np.array_equal(W3.data, before)          # тень нетронута
    assert np.array_equal(amp3._master[0], np.zeros((4, 4), dtype=np.float32))
    print("Тест 3 (inf -> skip шага, backoff S): ОК")

    # --- Тест 4: рост S — 2000 чистых шагов -> S = 2^17. ---
    W4 = Tensor(np.zeros((4, 4), dtype=np.float32))
    amp4 = AMP([W4], lr=1e-3, enabled=True, init_scale=2.0**16)
    for _ in range(2000):
        amp4.zero_grad()
        loss4 = amp4.scale(W4 * Tensor(1.0))
        loss4.backward()
        amp4.step()
    # 1999 шагов держали S, на 2000-м сработал рост интервала
    assert amp4.scale_value == 2.0**17
    # каждый шаг сдвигал веса на lr * 1.0 (допуск — из-за накопления ошибки
    # в fp32: пол-ulp округления на каждом из 2000 добавлений)
    assert np.allclose(W4.data, -2.0, atol=1e-3)
    print("Тест 4 (рост S за growth_interval шагов): ОК")

    # --- Тест 5: autocast-политика Tensor. ---
    amp5 = AMP([], lr=1e-3, enabled=True)
    with amp5.autocast():
        # exp(20) в fp16 = inf; политика Tensor считает exp в fp32
        out = Tensor(20.0).exp()
        assert np.isfinite(out.data).all()
        assert np.allclose(out.data, np.exp(20.0), rtol=1e-5)

        # matmul fp16 x fp16: выход fp16, аккумуляция в fp32.
        # 4000 слагаемых 2^-11: fp16-накопитель застрял бы на 1.0
        # (1.0 + 2^-11 не представим в fp16), fp32-аккумулятор даёт 1.953125.
        a = Tensor(np.full((1, 4000), 1.0, dtype=np.float16))
        b = Tensor(np.full((4000, 1), 2.0**-11, dtype=np.float16))
        out_mm = a @ b
        assert out_mm.data.dtype == np.float16
        assert np.allclose(out_mm.data, 1.953125, atol=1e-3)

        # один элемент: 1000 * 0.01 = 10.0 без накопленной ошибки
        a2 = Tensor(np.array([[1000.0]], dtype=np.float16))
        b2 = Tensor(np.array([[0.01]], dtype=np.float16))
        assert np.allclose((a2 @ b2).data, 10.0, atol=1e-3)
    print("Тест 5 (autocast-политика Tensor: fp32 exp/matmul-аккумулятор): ОК")

    print("Все тесты прошли")
