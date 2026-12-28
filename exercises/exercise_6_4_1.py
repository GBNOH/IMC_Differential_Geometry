"""연습문제 6.4.1 · 윤환면의 오일러 지표와 전곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, torus, run

TITLE = "6.4.1  ·  윤환면의 오일러 지표와 전곡률"
DIVISIONS = (8, 12, 24, 32)


def counts(n):
    if n < 3:
        raise ValueError("주기 경계를 구별하도록 각 방향을 3회 이상 분할하세요.")
    # 주기 경계를 붙인 뒤의 꼭짓점 번호로 수평·수직 변을 센다.
    ids = np.arange(n*n).reshape(n, n)
    edges = set()
    for axis in (0, 1):
        for a, b in zip(ids.flat, np.roll(ids, 1, axis).flat):
            edges.add(tuple(sorted((a, b))))
    return ids.size, len(edges), n*n


def build_figure():
    d = Activity(TITLE, "주기 경계를 한 번만 세자. 지표 계산과 별개로 K dA = cos v du dv를 적분하면?", 2.7)
    for n in DIVISIONS:
        u, v = grid((0, TAU), (0, TAU), n+1)
        vertices, edges, faces = counts(n)
        values = np.cos((np.arange(n)+0.5)*TAU/n)*TAU**2/n
        total = np.round(values.sum(), 10) + 0.0
        d.option(f"V−E+F={vertices}−{edges}+{faces}={vertices-edges+faces} · 적분 {total:.5f}")
        p = torus(u, v)
        d.surface(p, values=np.cos(v), colorscale=[[0, BLUE], [0.5, "#ffffff"], [1, RED]])
        for family in (p, p.swapaxes(0, 1)):
            for line in family[:-1]:
                d.curve(line, width=2)
        d.chart(np.linspace(0, TAU, n+1), np.r_[0, values.cumsum()], "누적 전곡률", xlabel="단면각 v")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "6.4.1")
