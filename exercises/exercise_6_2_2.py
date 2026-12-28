"""연습문제 6.2.2 · 원판 위 안장면의 넓이"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, CYAN, TAU, xyz, run

TITLE = "6.2.2  ·  원판 위 안장면의 넓이"
RADII = (0.5, 1, 1.5)
STEPS = (4, 8, 16, 32)


def disk(c, n):
    if c <= 0 or n < 2:
        raise ValueError("반지름은 양수, 분할 수는 2 이상이어야 합니다.")
    r, a = np.meshgrid(np.linspace(0, c, n+1), np.linspace(0, TAU, 4*n+1))
    x, y = r*np.cos(a), r*np.sin(a)
    return xyz(x, y, x*y)


def triangles(p):
    """각 칸을 같은 대각선으로 나누고 중심에서 넓이가 0인 면은 제외한다."""
    ids = np.arange(p.shape[0]*p.shape[1]).reshape(p.shape[:2])
    a, b = ids[:-1, :-1], ids[1:, :-1]
    c, d = ids[1:, 1:], ids[:-1, 1:]
    return np.vstack((xyz(a, d, c).reshape(-1, 3), xyz(a, c, b)[:, 1:].reshape(-1, 3)))


def area(p):
    a, b, c = p.reshape(-1, 3)[triangles(p).T]
    return np.linalg.norm(np.cross(b-a, c-a), axis=-1).sum()/2


def build_figure():
    d = Activity(TITLE, "반지름 c를 바꾸고 분할을 늘리자. 삼각형 넓이 합이 면적 적분에 가까워지는가?", 1.7)
    for c in RADII:
        exact = TAU*((1+c*c)**1.5-1)/3
        values = [area(disk(c, n)) for n in STEPS]
        for n, value in zip(STEPS, values):
            d.option(f"c={c} · n={n} · 근사 {value:.4f} · 적분 {exact:.4f}")
            p = disk(c, n)
            x, y, z = p.reshape(-1, 3).T
            i, j, k = triangles(p).T
            d.add(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, flatshading=True,
                            color=CYAN, opacity=0.86, hoverinfo="skip"))
            # 각 부채꼴의 대각선과 원호를 따라간 뒤 반지름을 따라 중심으로 돌아온다.
            edges = []
            for row, following in zip(p[:-1], p[1:]):
                path = np.stack((row[:-1], following[1:], row[1:]), axis=1)
                edges.extend([path.reshape(-1, 3), row[::-1]])
            d.curve(np.vstack(edges), color=ACCENT, width=1)
            d.chart(STEPS, values, "넓이 합", xlabel="반지름 분할 수")
            d.chart(STEPS, [exact]*len(STEPS), "적분", BLUE, xlabel="반지름 분할 수")
            d.chart([n], [value], "현재", RED, True, "반지름 분할 수")
    return d.build(active=len(STEPS) if len(RADII) > 1 else 0)


if __name__ == "__main__":
    run(build_figure, "6.2.2")
