"""연습문제 2.2.9 · 원나선의 표구 근사"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, INK, run
from modules.exercise_geometry import helix

TITLE = "2.2.9  ·  원나선의 표구 근사"
RADII = (2, 1, 0.5, 0.25)


def build_figure():
    d = Activity(TITLE, "청록은 원곡선, 빨강은 교재 근사식이다. 구간을 줄이면 어떤 성분의 오차가 가장 큰가?", 0)
    p, t = helix(0)
    n = np.array([-1, 0, 0])
    b = np.cross(t, n)
    for radius in RADII:
        s = np.linspace(-radius, radius, 201)
        exact, _ = helix(s)
        # κ=τ=1/2. 교재는 성분별 첫 비영항을 취한다.
        approx = p + np.outer(s, t) + np.outer(s**2/4, n) + np.outer(s**3/24, b)
        d.option(f"−{radius} ≤ s ≤ {radius} · β(0)을 원점으로 평행이동")
        d.frame(radius)
        d.curve(exact-p, color=ACCENT, width=6)
        d.curve(approx-p, color=RED, dash="dash", width=4)
        for w, name, color in [(t, "T", RED), (n, "N", BLUE), (b, "B", INK)]:
            d.chart(s, (exact - approx) @ w, name + " 오차", color, xlabel="s")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.2.9")
