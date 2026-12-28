"""2장 독립 과제 · 원나선의 표구"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t


def build():
    """s.frenet_frame으로 세 단위벡터를 그리고 각 쌍의 내적을 구하세요. s.curvature와 s.torsion으로 두 값이 모두 1/2인지 확인하세요. z성분을 -t로 바꾸고 다시 계산하세요."""
    X = (sp.cos(t), sp.sin(t), t)
    s = dg.symbolic_curve(X, (-4, 4), "2장 · 원나선")
    at = 1.0

    s.steps(at)

    # TODO 1. s.frenet_frame으로 세 단위벡터를 그리고 각 쌍의 내적을 구하세요.
    # TODO 2. s.curvature와 s.torsion으로 두 값이 모두 1/2인지 확인하세요.
    # TODO 3. z성분을 -t로 바꾸고 다시 계산하세요.

    return s.fig


if __name__ == "__main__":
    dg.run(build, "실습 2")
