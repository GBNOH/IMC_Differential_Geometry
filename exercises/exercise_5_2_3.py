"""연습문제 5.2.3 · 벡터장의 길이와 변화율"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Flat, RED
from modules.figure_plotly import TAU, run

TITLE = "5.2.3  ·  벡터장의 길이와 변화율"
TIMES = np.arange(0, 360, 45)


def build_figure():
    d = Flat(TITLE, "파랑은 W, 빨강은 0.55 W′이다. 길이가 변할 때 W와 W′은 직교할까?", (-2, 2), (-2, 2))
    t = np.linspace(0, TAU, 241)
    for rate in (0, 0.1):
        r = 0.8 + rate*t
        for a in TIMES:
            s = np.deg2rad(a)
            e = np.array([np.cos(s), np.sin(s)])
            w = (0.8+rate*s)*e
            dw = rate*e + np.array([-w[1], w[0]])
            d.option(f"길이 증가율 {rate} · t={a}° · W·W′={rate*(0.8+rate*s):.3f}")
            d.line(np.column_stack((r*np.cos(t), r*np.sin(t))))
            d.vector([0, 0], w)
            d.vector(w, 0.55*dw, RED)
            d.chart(t, rate*r, "W·W′", xlabel="t (rad)")
            d.chart([s], [rate*(0.8+rate*s)], "현재", RED, True, "t (rad)")
    d.fig.update_layout(yaxis2_range=[-0.02, 0.17])
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.2.3")
