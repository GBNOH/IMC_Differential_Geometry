"""4.1 편도함수"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.1 · 편도함수"


def build():
    """p를 바꾸고 두 화살표가 각각 어느 좌표곡선의 접선인지 확인하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p = (.3, .2)
    s.coordinate_curve(p, "u")
    s.coordinate_curve(p, "v", "royalblue")
    Xu = s.tangent_vector(p, (1, 0), "Xu")
    Xv = s.tangent_vector(p, (0, 1), "Xv", "royalblue")
    print("두 편도함수", Xu, Xv)

    s.steps(p, order=1)

    # 직접 해 보기: p를 바꾸고 두 화살표가 각각 어느 좌표곡선의 접선인지 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.1")
