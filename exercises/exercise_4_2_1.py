"""연습문제 4.2.1 · 좌표조각의 정칙성과 일대일성"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, xyz, run

TITLE = "4.2.1  ·  좌표조각의 정칙성과 일대일성"
N = 49


def build_figure():
    d = Activity(TITLE, "빨간 선에서는 외적이 0이다. 서로 다른 매개점이 같은 점으로 가는 경우와 구별하자.", 1.6)
    if N < 9 or N % 2 == 0:
        raise ValueError("u=0인 선을 포함하도록 N은 9 이상의 홀수로 정하세요.")
    u, v = grid(n=N)
    for label, p in [
        ("(a) (u, uv, v) · 일대일, 정칙", xyz(u, u*v, v)),
        ("(b) (u², u³, v) · u=0에서 비정칙", xyz(u**2, u**3, v)),
        ("(c) (u, u², v+v³) · 일대일, 정칙", xyz(u, u**2, v+v**3)),
        ("(d) 원주면 · 정칙이지만 전역 일대일 아님", xyz(np.cos(TAU*u), np.sin(TAU*u), v)),
    ]:
        d.option(label)
        if label.startswith("(d)"):
            # 중복된 곡면의 반투명 렌더링을 피한다. 정의역 전체에서는 주기가 1이다.
            d.patch(p[N//2:], step=max(1, (N-1)//12))
        else:
            d.patch(p)
        if label.startswith("(b)"):
            d.curve(p[N//2], color=RED, width=7)
        if label.startswith("(d)"):
            d.point(p[0, N//2], "u = −1, 0, 1", color=BLUE)
        else:
            for i in (0, N//2, -1):
                d.point(p[i, N//2], f"u={u[i,0]:g}", color=BLUE)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.2.1")
