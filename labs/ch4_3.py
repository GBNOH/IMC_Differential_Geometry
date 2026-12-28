"""4.3 곡면의 예"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.3 · 곡면의 예"


def build():
    """X를 구면의 식으로 바꾸고 법선 분포를 비교하세요."""
    X = (u-u**3/3+u*v**2, v-v**3/3+v*u**2, u**2-v**2)
    s = dg.symbolic_surface(X, title=TITLE)
    points = [(u, v) for u in (-.6, 0, .6) for v in (-.6, 0, .6)]
    normals = s.gauss_map(points)
    print("가우스 사상의 상", normals.round(3))

    s.steps(points[4], order=1)

    # 직접 해 보기: X를 구면의 식으로 바꾸고 법선 분포를 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.3")
