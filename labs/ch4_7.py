"""4.7 주곡률과 주방향"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.7 · 주곡률과 주방향"


def build():
    """주방향을 구한 뒤 두 방향의 내적과 길이를 확인하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p = (.5, .3)
    e1, e2 = s.principal_directions(p)
    s.tangent_plane(p)
    print("주곡률", s.principal_curvatures(p))
    print("주방향의 내적", e1 @ e2)

    s.steps(p)

    I, II = s.forms
    k = sp.Symbol("k")
    eq = (II-k*I).subs(dict(zip((u, v), p))).det()
    dg.explain(s, [("주곡률 방정식 · det(II − kI) = 0", sp.Eq(eq, 0)),
                   ("두 근 · H ± √(H² − K)", sp.Matrix(s.principal_curvatures(p)))])

    # 직접 해 보기: 주방향을 구한 뒤 두 방향의 내적과 길이를 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.7")
