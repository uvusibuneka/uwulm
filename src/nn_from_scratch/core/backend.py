import numpy as _numpy

_xp = _numpy
_name = "numpy"


def set_array_backend(name: str = "auto", mem_limit_gb: float | None = None):
    global _xp, _name
    if name not in {"auto", "numpy", "cupy"}:
        raise ValueError("array backend must be 'auto', 'numpy', or 'cupy'")

    if name in {"auto", "cupy"}:
        try:
            import cupy as _cupy

            device_count = _cupy.cuda.runtime.getDeviceCount()
            if device_count <= 0:
                raise RuntimeError("CuPy is installed but no CUDA device is available")
            _cupy.cuda.Device(0).use()

            if mem_limit_gb is not None:
                pool = _cupy.cuda.MemoryPool()
                _cupy.cuda.set_allocator(pool.malloc)
                pool.set_limit(size=int(mem_limit_gb * 1024**3))

            _xp = _cupy
            _name = "cupy"
            return _xp
        except Exception:
            if name == "cupy":
                raise

    _xp = _numpy
    _name = "numpy"
    return _xp


def get_array_module():
    return _xp


def backend_name() -> str:
    return _name


def to_numpy(value):
    if _name == "cupy":
        return _xp.asnumpy(value)
    return value


def free_gpu_memory():
    if _name == "cupy":
        _xp.get_default_memory_pool().free_all_blocks()
        _xp.get_default_pinned_memory_pool().free_all_blocks()
