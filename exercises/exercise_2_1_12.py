"""연습문제 2.1.12 · 공간곡선 탐색"""

import sys
from pathlib import Path

import numpy as np
from numpy import cos, cosh, exp, sin, sinh, sqrt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import ACCENT, TAU, unit, xyz, run

TITLE = "2.1.12  ·  공간곡선 탐색"
N = 721
PITCH = 0.28

# 무한 구간은 관찰할 범위를 택한다. 급성장하는 두 호는 확대 보기도 제공한다.
CURVES = [
    ("예제 2 · 직선", -1, 1, lambda t: xyz(1 + t, t, 2 * t)),
    ("예제 2 · 원", 0, TAU, lambda t: xyz(cos(t), sin(t), 0)),
    ("예제 2 · 원나선", 0, 2 * TAU, lambda t: xyz(cos(t), sin(t), PITCH * t)),
    ("예제 2 · 포물선", -2, 2, lambda t: xyz(t + 3, t**2 + 3, 0)),
    ("예제 4", -1, 2, lambda t: xyz(exp(-t), 2 * cos(3*t), 2 * sin(3*t))),
    ("예제 6 · 첨점", -1, 1, lambda t: xyz(t**2, t**3, 0)),
    ("예제 7 · 두 배 속도", 0.001, np.pi - 0.001, lambda t: xyz(cos(2*t), sin(2*t), 0)),
    ("예제 8 · 원곡선", 0.0001, 1.99**2, lambda t: xyz(sqrt(t), t * sqrt(t), 1 - t)),
    ("예제 8 · t=s² 재매개화", 0.01, 1.99, lambda s: xyz(s, s**3, 1 - s**2)),
    ("예제 10", 0, np.pi, lambda t: xyz(3*cosh(2*t), 3*sinh(2*t), 6*t)),
    ("예제 12", -5, 1, lambda t: xyz(exp(t)*cos(t), exp(t)*sin(t), exp(t))),
    ("연습 1", 0, TAU, lambda t: xyz(sin(t), cos(t), t)),
    ("연습 2", -1, 2, lambda t: xyz(2*t**2, t**2 - 4*t, 3*t - 5)),
    ("연습 4 · A", -1, 1, lambda t: xyz(5*t**2, t, -t**3)),
    ("연습 4 · B", 0, TAU, lambda t: xyz(sin(t), -cos(t), 0)),
    ("연습 6(a)", 0, TAU, lambda t: xyz(cos(t), 1 - cos(t) - sin(t), sin(t))),
    ("연습 6(b)", 0, TAU, lambda t: xyz(2*sin(t), 2*sin(t)**2*cos(t), 0)),
    ("연습 6(c)", 0, TAU, lambda t: xyz(cos(t), cos(t)**2, sin(t))),
    ("연습 7", 0, TAU, lambda t: xyz(sin(3*t)*cos(t), sin(3*t)*sin(t), 0)),
    ("연습 8", 0, TAU, lambda t: xyz(2*cosh(3*t), -2*sinh(3*t), 6*t)),
    ("연습 9 · p에서 q까지", 1, 2, lambda t: xyz(2*t, t**2, np.log(t))),
    ("연습 10(a)", -2, 2, lambda t: xyz(cosh(t), sinh(t), t)),
    ("연습 10(b)", -2, 2, lambda t: xyz(2*t, t**2, t**3/3)),
]


def build_figure():
    if N < 11:
        raise ValueError("진행 방향을 구하려면 N을 11 이상으로 설정하세요.")
    d = Activity(TITLE, "빨간 점은 시작점, 화살표는 진행 방향이다. 커서로 매개변수 값을 읽어 보자.", 0)
    for label, start, stop, curve in CURVES:
        ends = (stop, 0.6) if label in ("예제 10", "연습 8") else (stop,)
        for end in ends:
            variable = "s" if "재매개화" in label or "두 배" in label else "t"
            d.option(f"{label}  ·  {start:.4g} ≤ {variable} ≤ {end:.5g}")
            t = np.linspace(start, end, N)
            points = curve(t)
            size = np.max(np.abs(points))
            d.frame(size * 0.85)
            d.curve(points, color=ACCENT, width=6)
            d.fig.data[-1].update(customdata=t, hoverinfo=None,
                                  hovertemplate=variable+"=%{customdata:.4f}<br>(%{x}, %{y}, %{z})<extra></extra>")
            d.point(points[0], color=RED)
            # 급성장하는 곡선도 화살표가 시작점에 묻히지 않도록 호장으로 위치를 잡는다.
            lengths = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            i = np.clip(np.searchsorted(lengths, 0.36 * lengths[-1]) + 1, 1, N - 2)
            tangent = unit(points[i + 1] - points[i - 1])
            d.arrow(points[i], 0.22 * size * tangent, color=RED)
            d.fig.data[-1].update(sizeref=0.095 * size)
    return d.build(active=2)


if __name__ == "__main__":
    run(build_figure, "2.1.12")
