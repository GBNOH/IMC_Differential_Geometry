"""렌더러에 의존하지 않는 벡터와 매개변수 격자 계산."""

import numpy as np


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("A zero vector has no unit direction.")
    return v / length


def sphere(u, v, r=1):
    """경도 u, 위도 v."""
    return xyz(r*np.cos(v)*np.cos(u), r*np.cos(v)*np.sin(u), r*np.sin(v))
