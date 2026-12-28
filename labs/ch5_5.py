"""5.5 회전면의 곡률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "5.5 · 회전면의 곡률"


def build():
    """모선을 (1,u)로 바꾸고 H가 0인 곡면을 구분하세요."""
    r, z = sp.cosh(u), u
    X = (r*sp.cos(v), r*sp.sin(v), z)
    s = dg.symbolic_surface(X, (-1, 1), (0, 2*np.pi), TITLE)
    for height in (-.8, 0, .8):
        p = (height, 0)
        s.coordinate_curve(p, "v")
        print("u, 주곡률, H", height, s.principal_curvatures(p), s.mean_curvature(p))

    s.steps((0, 0))

    # 직접 해 보기: 모선을 (1,u)로 바꾸고 H가 0인 곡면을 구분하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.5")
