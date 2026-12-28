"""연습문제 4.2.4 · 접선이 만드는 곡면"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import run
from modules.exercise_geometry import helix

TITLE = "4.2.4  ·  접선이 만드는 곡면"
SPANS = (1.6, 0.8, 0.2, 0.02)
BASE = 0.75


def build_figure():
    d = Activity(TITLE, "원나선의 접선 위에서 t를 줄이자. t=0을 정의역에서 제외하는 이유는?", 2.5)
    s = np.linspace(-3, 3, 81)
    p, tangent = helix(s)
    if not SPANS or min(np.abs(SPANS)) == 0 or abs(BASE) > 3:
        raise ValueError("−3 ≤ BASE ≤ 3이며 SPANS는 0을 제외한 접선 매개변수 목록입니다.")
    span = max(np.abs(SPANS))
    d.curve(p, color=RED, width=6, dash="dash")
    for sign in (-1, 1):
        t = sign*np.linspace(min(np.abs(SPANS))/2, span, 25)
        d.patch(p[:, None] + t[None, :, None]*tangent[:, None])
    base, direction = helix(BASE)
    d.curve([base-span*direction, base+span*direction], color=BLUE, width=6)
    for a in SPANS:
        d.option(f"s={BASE:.2f} · t={a} · 면적 배율 |t|κ={abs(a)/2:.3f}")
        d.point(base+a*direction, "X", color=RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.2.4")
