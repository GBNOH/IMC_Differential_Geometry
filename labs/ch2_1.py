"""2.1 공간곡선"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t

TITLE = "2.1 · 공간곡선"


def build():
    """at을 바꿔 단위접선과 속도벡터의 길이를 비교하세요."""
    X = (sp.cos(t), sp.sin(t), sp.Rational(3, 10)*t)
    s = dg.symbolic_curve(X, (0, 4*np.pi), TITLE)
    at = np.pi
    T = s.tangent_vector(at)
    print("속력과 단위접선 길이", s.speed(at), np.linalg.norm(T))

    s.steps(at)

    # 직접 해 보기: at을 바꿔 단위접선과 속도벡터의 길이를 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "2.1")
