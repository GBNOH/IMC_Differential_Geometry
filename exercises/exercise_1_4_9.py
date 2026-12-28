"""연습문제 1.4.9 · 직선과 평면, 원"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, TAU, grid, sphere, unit, xyz, run

TITLE = "1.4.9  ·  직선과 평면, 원"
A = np.array([2, 1, -3])
B = np.array([1, 0, 1])
C = np.array([0, 1, -3])
RADIUS = 2


def build_figure():
    if RADIUS <= 0 or not np.any(np.cross(A, B)) or np.array_equal(B, C):
        raise ValueError("양의 반지름, 일차독립인 A와 B, 서로 다른 B와 C가 필요합니다.")
    d = Activity(TITLE, "지정점을 지나는가? 평면의 법선과 평면 위 두 방향의 내적을 확인하자.", 4)
    # 두 평면을 모두 비스듬히 보고 첫 직선과 시선이 겹치지 않게 한다.
    d.fig.update_scenes(camera_eye=dict(x=-0.8, y=1.2, z=0.8))
    d.option("(a) a + tb")
    d.curve([A - 2 * B, A + 2 * B], color=ACCENT, width=6)
    d.point(A, "a", color=RED)
    d.arrow(A, B, color=BLUE)
    d.option("(b) b + t(c − b)")
    d.curve([B - 0.4 * (C - B), C + 0.4 * (C - B)], color=ACCENT, width=6)
    d.point(B, "b", color=RED)
    d.point(C, "c", color=RED)

    for label, center, normal, direction in [
        ("(c) b를 지나고 a에 수직", B, A, np.cross(A, B)),
        ("(d) c를 지나고 a, b에 평행", C, np.cross(A, B), A),
    ]:
        d.option(label)
        d.plane(center, unit(direction), unit(np.cross(normal, direction)), size=2.6)
        d.point(center, "b" if center is B else "c", color=RED)
        d.arrow(center, 2 * unit(normal), color=BLUE)

    d.option(f"(e) z = {A[2]} 위의 원 · r = {RADIUS}")
    t = np.linspace(0, TAU, 241)
    circle = A + RADIUS * xyz(np.cos(t), np.sin(t), 0)
    d.curve(circle, color=ACCENT, width=6)
    d.curve([A, circle[0]], dash="dash")
    d.point(A, "a", color=RED)
    # 해답 371쪽의 거리 조건만 적용하면 구면이 된다.
    d.option(f"(e) 해답의 구면과 z = {A[2]} 단면")
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 49)
    d.surface(A + sphere(u, v, RADIUS), opacity=0.35)
    d.curve(circle, color=RED, width=6)
    d.point(A, "a")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.4.9")
