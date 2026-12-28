"""6.1 곡면의 대역적 정리"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "6.1 · 곡면의 대역적 정리"


def build():
    """구면의 높이 최댓점에서 접평면과 주곡률을 조사하고 다른 점과 비교하세요."""
    # 극점의 좌표 특이점을 피하려고 구의 x축을 z축으로 돌린다.
    X = (-sp.sin(v), sp.cos(v)*sp.sin(u), sp.cos(v)*sp.cos(u))
    s = dg.symbolic_surface(X, (-np.pi, np.pi), (-np.pi/2, np.pi/2), TITLE)
    p = (0, 0)
    s.tangent_plane(p)
    s.normal_vector(p)
    print("최고점, 주곡률", s.point(p), s.principal_curvatures(p))

    s.steps(p)

    z = s.expr[2]
    dg.explain(s, [("높이의 편도함수", sp.Matrix([z.diff(u), z.diff(v)])),
                   ("높이의 헤세 행렬", sp.hessian(z, (u, v)))], dict(zip((u, v), p)))

    # 직접 해 보기: 구면의 높이 최댓점에서 접평면과 주곡률을 조사하고 다른 점과 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "6.1")
