"""연습문제 3.1.2 · 극곡선의 두 정점"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Flat, RED
from modules.figure_plotly import TAU, run
from exercises.exercise_3_1_9 import beta

TITLE = "3.1.2  ·  극곡선의 두 정점"
N = 721
AMPLITUDE = 2


def build_figure():
    a = AMPLITUDE
    if a <= 1 or N < 25:
        raise ValueError("내고리를 유지하려면 AMPLITUDE > 1, N ≥ 25로 설정하세요.")
    cross = np.arcsin(1/a)
    angles = [np.pi/2, 3*np.pi/2, cross, np.pi-cross]
    t = np.unique(np.r_[np.linspace(0, TAU, N), angles])
    p = np.column_stack(beta(t, a))
    d = Flat(TITLE, "자기교차와 정점을 구분하자. 곡률의 극값은 어떤 θ에서 나타나는가?",
             (-a-0.6, a+0.6), (-a-1.5, max(1, a-1)+0.6))
    k = (1+2*a*a-3*a*np.sin(t))/(1+a*a-2*a*np.sin(t))**1.5
    d.line(p)
    d.chart(t/np.pi, k, "곡률", xlabel="θ / π")
    for angle in angles:
        j = np.searchsorted(t, angle)
        d.option(f"θ={np.degrees(angle):.2f}° · κ={k[j]:.3f}")
        d.dot(p[j], "P")
        d.chart([t[j]/np.pi], [k[j]], "P", RED, True, "θ / π")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "3.1.2")
