"""4.2 정칙 곡면"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.2 · 정칙 곡면"


def build():
    """p를 (0,0)으로 바꿔 매개화가 정칙성을 잃는 이유를 설명하세요."""
    X = (u*sp.cos(v), u*sp.sin(v), u**2)
    s = dg.symbolic_surface(X, (0, 1), (0, 2*np.pi), TITLE)
    p = (.5, .6)
    try:
        print("면적 요소", np.linalg.norm(np.cross(*s.basis(p))))
        s.tangent_plane(p)
        s.normal_vector(p)
    except ValueError as error:
        print(error)

    s.steps(p, order=1)

    # 직접 해 보기: p를 (0,0)으로 바꿔 매개화가 정칙성을 잃는 이유를 설명하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.2")
