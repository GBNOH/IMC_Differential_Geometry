"""연습문제 5.5.1 · 회전면의 가우스곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, xyz, run

TITLE = "5.5.1  ·  회전면의 가우스곡률"
LIMIT = 2.5


def curvature(x):
    # 반지름 함수 f에 대해 K = −f″ / (f (1 + f′²)²).
    return (1 - x**2) / (1 + x**2 * np.exp(-x**2))**2


def surface(x, theta):
    radius = np.exp(-x**2 / 2)
    return xyz(x, radius * np.cos(theta), radius * np.sin(theta))


def build_figure():
    if LIMIT <= 1:
        raise ValueError("두 변곡점을 모두 포함하도록 LIMIT를 1보다 크게 설정하세요.")
    d = Activity(TITLE, "빨강 K > 0   ·   파랑 K < 0   ·   검은 원 K = 0   |   측면곡선의 변곡점과 비교하자.", 1.6)
    # 회전축을 옆에서 보아 두 경계 원이 겹치지 않도록 한다.
    d.fig.update_scenes(camera_eye=dict(x=0.48, y=1.33, z=0.5))
    for x in (-1, 1):
        d.curve(surface(x, np.linspace(0, TAU, 201)), width=6, name=f"x={x}, K=0")
    d.option("K의 부호 영역")
    for left, right, color in [(-LIMIT, -1, BLUE), (-1, 1, RED), (1, LIMIT, BLUE)]:
        x, t = grid((left, right), (0, TAU), 65)
        d.surface(surface(x, t), color=color, opacity=0.94)
        d.fig.data[-1].update(customdata=curvature(x), hoverinfo=None,
                              hovertemplate="x=%{x:.3f} · K=%{customdata:.4f}<extra></extra>")
    d.option("측면곡선과 회전면")
    x, t = grid((-LIMIT, LIMIT), (0, TAU), 81)
    d.surface(surface(x, t), opacity=0.35)
    d.curve(surface(x[:, 0], 0), color=RED, width=7)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.5.1")
