"""연습문제 2.1.10 · 등시간 점과 등호장 점"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import ACCENT, run
from exercises.exercise_2_1_12 import CURVES

TITLE = "2.1.10  ·  등시간 점과 등호장 점"
COUNT = 13


def arc(t, case_a):
    return np.sqrt(2)*np.sinh(t) if case_a else 2*t + t**3/3


def inverse(s, case_a):
    if case_a:
        return np.arcsinh(s/np.sqrt(2))
    # t=2√2 sinh w로 치환하면 3s = 4√2 sinh(3w).
    return 2*np.sqrt(2)*np.sinh(np.arcsinh(3*s/(4*np.sqrt(2)))/3)


def build_figure():
    if COUNT < 3:
        raise ValueError("구간을 비교하려면 COUNT는 3 이상이어야 합니다.")
    d = Activity(TITLE, "등시간과 등호장 표본을 비교하자. 호장 s를 기준으로 한 속력은 얼마인가?", 2)
    max_gap = 0
    d.fig.update_scenes(camera_eye=dict(x=1.3, y=-0.6, z=0.4))
    for label, _, _, f in CURVES:
        if not label.startswith("연습 10"):
            continue
        t = np.linspace(-1.25, 1.25, 4001)
        case_a = label.endswith("(a)")
        s = arc(t, case_a)
        for equal in (False, True):
            ts = inverse(np.linspace(s[0], s[-1], COUNT), case_a) if equal else np.linspace(t[0], t[-1], COUNT)
            formula = "√2 sinh t" if label.endswith("(a)") else "2t+t³/3"
            d.option(f"{label} · s={formula}" + (" · 등호장" if equal else " · 등시간"))
            d.curve(f(t[::10]), color=ACCENT, width=5)
            for p in f(ts):
                d.point(p, color=RED)
            gaps = np.diff(arc(ts, case_a))
            max_gap = max(max_gap, gaps.max())
            d.chart(np.arange(1, COUNT), gaps, "구간 호장", xlabel="구간 번호")
    d.fig.update_layout(yaxis2_range=[0, 1.15*max_gap])
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.1.10")
