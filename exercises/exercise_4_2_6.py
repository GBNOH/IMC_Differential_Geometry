"""연습문제 4.2.6 · 매개격자와 함수 그래프"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import grid, sphere, xyz, run

TITLE = "4.2.6  ·  매개격자와 함수 그래프"
N = 65
GAP = 0.025


def build_figure():
    if not 0 < GAP < 1:
        raise ValueError("구면 경계를 벌리는 GAP은 0과 1 사이여야 합니다.")
    d = Activity(TITLE, "같은 안장면에서 격자 방향을 비교하자. 구면의 빨간 경계는 정의역에서 빠진다.", 1.7)
    # 빠진 경선이 있는 음의 x축 쪽에서 본다.
    d.fig.update_scenes(camera_eye=dict(x=-1.2, y=0.55, z=0.5))
    u, v = grid(n=N)
    d.option("2번 · (u+v, u−v, uv)")
    d.patch(xyz(u + v, u - v, u * v))
    # |u|, |v| ≤ 1의 상은 |x| + |y| ≤ 2인 마름모이다.
    x = 2 * u
    y = v * (2 - np.abs(x))
    d.option("2번 · z = (x²−y²)/4")
    d.surface(xyz(x, y, (x**2 - y**2) / 4))
    for a, b in [(x, y), (y, x)]:
        for xx, yy in zip(a[::8], b[::8]):
            d.curve(xyz(xx, yy, (xx**2 - yy**2) / 4), width=2)

    d.option("3번 · 열린 구면 조각")
    u, v = grid((-1 + GAP, 1 - GAP), (-np.pi + GAP, np.pi - GAP), N)
    d.patch(sphere(v, np.arcsin(u)))
    d.curve(sphere(np.pi, np.linspace(-np.pi/2, np.pi/2, 121)), dash="dash", color=RED)
    for z in (-1, 1):
        d.point([0, 0, z], color=RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.2.6")
