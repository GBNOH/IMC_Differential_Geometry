"""6.3 측지곡률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "6.3 · 측지곡률"


def build():
    """위도를 0으로 바꾼 뒤 경로의 진행 방향도 뒤집어 보세요."""
    X = (sp.cos(u)*sp.cos(v), sp.sin(u)*sp.cos(v), sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (-np.pi/2, np.pi/2), TITLE)
    latitude = .5
    def uv(t):
        return t, latitude

    s.path(uv, (0, 2*np.pi))
    s.normal_vector(uv(0))
    print("측지곡률과 tan(위도)", s.geodesic_curvature(uv, 0), np.tan(latitude))

    s.steps(uv(0), order=1)

    t = dg.t
    path = dict(zip((u, v), uv(t)))
    gamma = s.expr.subs(path)
    V, A = gamma.diff(t), gamma.diff(t, 2)
    N = (s.area_vector/sp.sqrt(s.area2)).subs(path)
    kg = sp.trigsimp(A.dot(N.cross(V))/V.norm()**3)
    dg.explain(s, [("합성곡선 γ(t)", gamma), ("속도 γ′", V), ("가속도 γ″", A),
                   ("측지곡률 · γ″ · (N × γ′) / ‖γ′‖³", kg)], {t: 0})

    # 직접 해 보기: 위도를 0으로 바꾼 뒤 경로의 진행 방향도 뒤집어 보세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "6.3")
