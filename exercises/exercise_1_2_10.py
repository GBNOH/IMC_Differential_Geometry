"""연습문제 1.2.10 · 양방향 정사영"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import ACCENT, unit, run

TITLE = "1.2.10  ·  양방향 정사영"
A = np.array([-1, 1, -2])
B = np.array([1, -1, 1])


def build_figure():
    if not np.any(A) or not np.any(B):
        raise ValueError("양방향 사영을 위해 A, B 모두 영벡터가 아니어야 합니다.")
    d = Activity(TITLE, "파랑은 사영 방향, 빨강은 원벡터다. 점선 잔차가 사라지는 조건은?", 2)
    for label, a, b in [("Pᵦ(a)", A, B), ("Pₐ(b)", B, A), ("평행", A, -A)]:
        p = (a @ b) / (b @ b) * b
        d.option(f"{label}={p.round(3)} · 잔차 길이 {np.linalg.norm(a-p):.3f} · 내적 {(a-p)@b:.2f}")
        d.vector(np.zeros(3), a)
        d.vector(np.zeros(3), b, color=BLUE)
        d.curve([-2.8*unit(b), 2.8*unit(b)], width=1)
        d.curve([a, p], dash="dash", width=5)
        d.point(p, "P", color=ACCENT)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.2.10")
