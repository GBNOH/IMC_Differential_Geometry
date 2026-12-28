"""여러 연습문제에서 공유하는 곡선과 곡면 계산."""

import numpy as np

from .figure_plotly import sphere, unit, xyz


def frenet(v, a, j):
    """속도, 가속도, 3계 도함수에서 표구, 곡률, 열률을 구한다."""
    cross = np.cross(v, a)
    t, b = unit(v), unit(cross)
    size = np.linalg.norm(cross, axis=-1)
    k = size / np.linalg.norm(v, axis=-1)**3
    tau = (cross * j).sum(axis=-1) / size**2
    return t, np.cross(b, t), b, k, tau


def helix(s):
    """반지름 1, 높이 증가율 1인 원나선의 호장 매개화와 단위접선."""
    t = s / np.sqrt(2)
    return xyz(np.cos(t), np.sin(t), t), xyz(-np.sin(t), np.cos(t), 1) / np.sqrt(2)


def ellipsoid(lon, lat, axes):
    if np.shape(axes) != (3,) or not np.all(np.asarray(axes) > 0):
        raise ValueError("타원면을 만들려면 양수인 반축 세 개가 필요합니다.")
    p = sphere(lon, lat) * axes
    weights = 1 / np.square(axes)
    normal = p * weights
    norm = np.linalg.norm(normal, axis=-1)
    k = weights.prod() / norm**4
    h = (weights.sum() - (normal**2 * weights).sum(axis=-1) / norm**2) / (2 * norm)
    area = np.prod(axes) * np.cos(lat) * norm
    return p, k, h, area


def enneper(u, v):
    return xyz(u - u**3/3 + u*v**2, v - v**3/3 + v*u**2, u**2 - v**2)


def sphere_circle(t, height):
    """단위구 위 위선, 접선, 주법선, 반지름."""
    if not -1 < height < 1:
        raise ValueError("위선이 한 점으로 퇴화하지 않도록 −1 < 높이 < 1로 정하세요.")
    radius = np.sqrt(1 - height**2)
    n = xyz(-np.cos(t), -np.sin(t), 0)
    return xyz(0, 0, height) - radius*n, xyz(-np.sin(t), np.cos(t), 0), n, radius
