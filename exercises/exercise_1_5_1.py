"""연습문제 1.5.1 · 공간벡터장"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import ACCENT, xyz, run

TITLE = "1.5.1  ·  공간벡터장"
N = 5
LEVELS = (-1, 0, 1)


def build_figure():
    if N < 3 or N % 2 == 0:
        raise ValueError("원점을 표본에 포함하려면 N을 3 이상의 홀수로 설정하세요.")
    d = Activity(TITLE, "같은 위치에서 방향과 길이를 비교하자. 빨간 점은 영벡터의 위치다.")
    t = np.linspace(-1.5, 1.5, N)
    for label, signs in [("(a) (x, y, 0)", (1, 1, 0)), ("(b) (−x, −y, 0)", (-1, -1, 0)),
                         ("(c) (−x, y, z)", (-1, 1, 1))]:
        for levels in (LEVELS, *([(z,) for z in LEVELS] if len(LEVELS)>1 else [])):
            d.option(label + (" · 전체" if len(levels) > 1 else f" · z = {levels[0]}"))
            p = xyz(*np.meshgrid(t, t, levels)).reshape(-1, 3)
            vectors = p * signs
            x, y, z = p.T
            u, v, w = vectors.T
            d.add(go.Cone(x=x, y=y, z=z, u=u, v=v, w=w, anchor="tail",
                          sizemode="raw", sizeref=0.30, showscale=False,
                          colorscale=[[0, ACCENT], [1, ACCENT]]))
            for point in p[~vectors.any(axis=1)]:
                d.point(point, color=RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.5.1")
