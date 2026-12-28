"""연습문제 4.3.2 · 두 직선족으로 만드는 곡면"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, xyz, run
from exercises.exercise_4_4_6 import ruling

TITLE = "4.3.2  ·  두 직선족으로 만드는 곡면"
COUNT = 12


def build_figure():
    d = Activity(TITLE, "두 곡면에서 표시한 점을 지나는 서로 다른 두 직선을 찾아보자.", 2)
    u, v = grid()
    a, z = grid((0, TAU), (-1.3, 1.3))
    for saddle in (True, False):
        for signs in [(1,), (-1,), (1, -1)]:
            name = "쌍곡포물면" if saddle else "일엽쌍곡면"
            d.option(name + " · " + {1: "빨강", -1: "파랑", 0: "두 직선족"}[sum(signs)])
            d.surface(xyz(u, v, u*u-v*v) if saddle else ruling(a, z, 1), opacity=0.35)
            d.point([0, 0, 0] if saddle else [1, 0, 0], "P")
            for sign in signs:
                for k in range(-(COUNT//2), COUNT-COUNT//2):
                    if saddle:
                        b = 4*k/(COUNT+1)
                        t = np.array([-1, 1])*(1-abs(b)/2)
                        line = xyz(t+b/2, sign*(t-b/2), 2*t*b)
                    else:
                        line = ruling(TAU*k/COUNT, np.array([-1.3, 1.3]), sign)
                    d.curve(line, color=RED if sign == 1 else BLUE, width=7 if k == 0 else 2)
    return d.build(active=2)


if __name__ == "__main__":
    run(build_figure, "4.3.2")
