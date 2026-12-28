"""연습문제 6.4.6 · 각결손으로 구한 전곡률"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity
from modules.figure_plotly import TAU, sphere, run

TITLE = "6.4.6  ·  각결손으로 구한 전곡률"
STEPS = (6, 12, 24, 36)


def mesh(n):
    if n < 3:
        raise ValueError("위도 분할 수를 3 이상으로 정하세요.")
    # 단위구 위 경도 이음매와 두 극은 한 번만 저장한다.
    m = 2*n
    lon, lat = np.meshgrid(TAU*np.arange(m)/m, np.pi*np.arange(1, n)/n - np.pi/2)
    directions = np.vstack(([0, 0, -1], sphere(lon, lat).reshape(-1, 3), [0, 0, 1]))
    low, high = np.ones(len(directions)), np.full(len(directions), 2.0)
    for _ in range(48):
        mid = (low+high)/2
        x, y, z = (directions*mid[:, None]).T
        inside = x**2 + y**4 + z**6 < 1
        low = np.where(inside, mid, low)
        high = np.where(inside, high, mid)
    vertices = directions*low[:, None]
    faces = []
    for i in range(m):
        j = (i+1) % m
        faces.append((0, 1+j, 1+i))
        for row in range(n-2):
            a, b = 1+row*m+i, 1+row*m+j
            faces.extend([(a, b, a+m), (b, b+m, a+m)])
        a = 1+(n-2)*m
        faces.append((a+i, a+j, len(vertices)-1))
    return vertices, np.array(faces)


def deficits(vertices, faces):
    values = np.full(len(vertices), TAU)
    for i in range(3):
        a, b, c = np.roll(faces, i, axis=1).T
        u, v = vertices[b]-vertices[a], vertices[c]-vertices[a]
        angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u*v).sum(axis=1))
        np.subtract.at(values, a, angle)
    return values


def build_figure():
    d = Activity(TITLE, "x²+y⁴+z⁶=1 · 색은 꼭짓점별 각결손이다. 망이 촘촘해질 때 최댓값과 합은?", 1.55)
    for n in STEPS:
        points, faces = mesh(n)
        delta = deficits(points, faces)
        d.option(f"삼각형 {len(faces)}개 · 최대 {delta.max():.4f} · 합 {delta.sum()/np.pi:.5f}π")
        x, y, z = points.T
        i, j, k = faces.T
        d.add(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, intensity=delta,
                        colorscale="Viridis", flatshading=True, showscale=True,
                        colorbar=dict(title="각결손", len=0.7)))
    return d.build(active=min(1, len(STEPS)-1))


if __name__ == "__main__":
    run(build_figure, "6.4.6")
