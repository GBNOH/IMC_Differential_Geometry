"""연습문제 5.4.6 · 엔네퍼 곡면의 두 곡선망"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import grid, run
from modules.exercise_geometry import enneper

TITLE = "5.4.6  ·  엔네퍼 곡면의 두 곡선망"
COUNT = 9


def build_figure():
    d = Activity(TITLE, "주곡선은 좌표선, 점근선은 매개평면의 대각선 방향이다. 두 망의 교각을 비교하자.", 1.45)
    u, v = grid(n=49)
    d.surface(enneper(u, v), opacity=0.55)
    for mode in ("주곡선", "점근선", "두 곡선망"):
        d.option(mode)
        for b in np.linspace(-1, 1, COUNT):
            t = np.linspace(-1, 1, 121)
            if mode != "점근선":
                for x, y in [(t, b), (b, t)]:
                    d.curve(enneper(x, y), color=BLUE, width=3)
                    d.chart(np.broadcast_to(x, t.shape), np.broadcast_to(y, t.shape), "주곡선", BLUE, xlabel="u")
                    d.fig.data[-1].showlegend = False
            if mode != "주곡선":
                x = t*(1-abs(b)/2)
                for sign in (-1, 1):
                    y = sign*(x-b/2)
                    d.curve(enneper(x+b/2, y), color=RED, width=3)
                    d.chart(x+b/2, y, "점근선", RED, xlabel="u")
                    d.fig.data[-1].showlegend = False
    d.fig.update_layout(yaxis2_scaleanchor="x2", yaxis2_title="v")
    return d.build(active=2)


if __name__ == "__main__":
    run(build_figure, "5.4.6")
