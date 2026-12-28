"""3.1 평면곡선의 회전수"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t

TITLE = "3.1 · 평면곡선의 회전수"


def build():
    """t를 -t로 바꾸고 회전수와 전곡률을 비교하세요."""
    X = (2*sp.cos(t), sp.sin(t))
    s = dg.symbolic_curve(X, (0, 2*np.pi), TITLE)
    for at in np.arange(4)*np.pi/2:
        s.tangent_vector(at)
    print("회전수, 전곡률", s.turning_number(), s.total_curvature())

    s.steps(0)

    V, A, _ = s.jet
    turn = sp.trigsimp(V.cross(A)[2] / V.dot(V))
    dg.explain(s, [("접선각의 변화율 · det(X′, X″) / ‖X′‖²", turn),
                   ("회전수 · 방향을 포함한 수치적분", sp.Integral(turn, (t, *s.interval))/(2*sp.pi))])

    # 직접 해 보기: t를 -t로 바꾸고 회전수와 전곡률을 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "3.1")
