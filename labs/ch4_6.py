"""4.6 법곡률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.6 · 법곡률"


def build(*, include_135=False):
    """법곡률이 0인 두 방향을 찾아 화살표를 추가하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p = (0, 0)
    s.normal_vector(p)
    angles = (0, 45, 90, 135) if include_135 else (0, 45, 90)
    for degrees in angles:
        angle = np.deg2rad(degrees)
        d = (np.cos(angle), np.sin(angle))
        k = s.normal_curvature(p, d)
        label = f"{degrees}°  {0.0 if np.isclose(k, 0) else k:.2f}"
        s.tangent_vector(p, d, label=label)
        print(label)

    s.steps(p)

    theta = sp.Symbol("theta", real=True)
    D = sp.Matrix([sp.cos(theta), sp.sin(theta)])
    I, II = s.forms
    k = D.dot(II*D)/D.dot(I*D)
    dg.explain(s, [("관찰점의 법곡률 · II(d,d) / I(d,d)",
                    sp.trigsimp(k.subs(dict(zip((u, v), p)))))])

    # 직접 해 보기: 법곡률이 0인 두 방향을 찾아 화살표를 추가하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.6")
