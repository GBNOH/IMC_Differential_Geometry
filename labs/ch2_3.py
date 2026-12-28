"""2.3 자연방정식"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "2.3 · 자연방정식"


def build():
    """열률을 0으로 바꿔 복원된 곡선이 어느 평면에 놓이는지 설명하세요."""
    k, w = sp.Integer(1), sp.Rational(2, 5)
    kappa = sp.lambdify(dg.t, k, "numpy")
    tau = sp.lambdify(dg.t, w, "numpy")
    s = dg.natural_curve(kappa, tau, (0, 10), TITLE)
    s.frenet_frame(3)
    print("복원한 속력, 곡률, 열률", s.speed(3), s.curvature(3), s.torsion(3))

    T, N, B = sp.symbols("T N B")
    dg.explain(s, [("곡률 κ", k), ("열률 τ", w), ("T′ = κN", k*N),
                   ("N′ = −κT + τB", -k*T+w*B), ("B′ = −τN", -w*N),
                   ("프레네 방정식을 수치 적분해 곡선을 복원합니다.", None)])

    # 직접 해 보기: 열률을 0으로 바꿔 복원된 곡선이 어느 평면에 놓이는지 설명하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "2.3")
