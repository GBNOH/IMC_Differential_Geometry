"""4장 독립 과제 · 안장면의 접평면"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v


def build():
    """s.tangent_vector로 두 좌표 접벡터를 그리세요. s.tangent_plane과 s.normal_vector를 호출하세요. s.normal_curvature로 방향 (1,1)의 법곡률이 0인지 확인하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title="4장 · 접평면")
    p = (0, 0)

    s.steps(p, order=1)

    # TODO 1. s.tangent_vector로 두 좌표 접벡터를 그리세요.
    # TODO 2. s.tangent_plane과 s.normal_vector를 호출하세요.
    # TODO 3. s.normal_curvature로 방향 (1,1)의 법곡률이 0인지 확인하세요.

    return s.fig


if __name__ == "__main__":
    dg.run(build, "실습 4")
