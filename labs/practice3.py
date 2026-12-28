"""3장 독립 과제 · 회전수와 전곡률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t


def build():
    """네 곳에서 s.tangent_vector를 호출하세요. s.turning_number와 s.total_curvature를 출력하세요. 시계 방향으로 바꾸고 회전수만 부호가 바뀌는지 확인하세요."""
    X = (sp.cos(t), sp.sin(t))
    s = dg.symbolic_curve(X, (0, 2*np.pi), "3장 · 원의 방향")

    s.steps(0)

    # TODO 1. 네 곳에서 s.tangent_vector를 호출하세요.
    # TODO 2. s.turning_number와 s.total_curvature를 출력하세요.
    # TODO 3. 시계 방향으로 바꾸고 회전수만 부호가 바뀌는지 확인하세요.

    return s.fig


if __name__ == "__main__":
    dg.run(build, "실습 3")
