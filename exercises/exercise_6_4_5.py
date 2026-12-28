"""연습문제 6.4.5 · 구면삼각형의 내각과 넓이"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import TAU, grid, sphere, run

TITLE = "6.4.5  ·  구면삼각형의 내각과 넓이"
ANGLES = (30, 45, 60, 90, 120, 150)


def excess(vertices):
    """각 꼭짓점에서 양쪽 대원호의 접벡터로 내각을 구한다."""
    angles = []
    for i, p in enumerate(vertices):
        a, b = vertices[i-1], vertices[(i+1) % 3]
        u, v = a-(a@p)*p, b-(b@p)*p
        angles.append(np.arctan2(np.linalg.norm(np.cross(u, v)), u@v))
    return sum(angles) - np.pi


def build_figure():
    d = Activity(TITLE, "단위구에서 두 적도각은 각각 π/2다. 내각합−π와 쐐기 넓이의 절반을 비교하자.", 1.4)
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 49)
    d.surface(sphere(u, v), opacity=0.16)
    for angle in ANGLES:
        if not 0 < angle < 180:
            raise ValueError("짧은 대원호로 둘러싸인 삼각형에 맞게 0° < 각도 < 180°로 정하세요.")
        a = np.deg2rad(angle)
        lon, lat = grid((0, a), (0, np.pi/2), 33)
        p = sphere(lon, lat)
        area = 4*np.pi*(angle/360)/2
        delta = excess([p[0, 0], p[-1, 0], p[0, -1]])
        d.option(f"내각 90°, 90°, {angle}° · 내각합−π={delta:.3f} · 넓이 {area:.3f}")
        d.surface(p, color="#f3b85e")
        for arc in [p[0], p[-1], p[:, 0]]:
            d.curve(arc, color=RED, width=6)
        for point in (p[0, 0], p[-1, 0], p[0, -1]):
            d.point(point)
    return d.build(active=min(3, len(ANGLES)-1))


if __name__ == "__main__":
    run(build_figure, "6.4.5")
