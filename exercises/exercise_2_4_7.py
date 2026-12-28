"""연습문제 2.4.7 · 타원의 축폐선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import TAU, unit, run

TITLE = "2.4.7  ·  타원의 축폐선"
A, B = 2, 1


def build_figure():
    if not A > B > 0:
        raise ValueError("가로 장축 타원은 A > B > 0을 만족해야 합니다.")
    extent = max(A+1, (A*A-B*B)/B + 0.5)
    d = Flat(TITLE, "빨강은 축폐선이다. 뾰족점에서 사라지는 미분벡터는? 큰 곡률원은 화면에 일부만 표시한다.",
             (-extent, extent), (-extent, extent))
    t = np.linspace(0, TAU, 361)
    c, s = np.cos(t), np.sin(t)
    p = np.column_stack((A*c, B*s))
    centers = (A*A-B*B)*np.column_stack((c**3/A, -s**3/B))
    d.line(p)
    d.line(centers, RED)
    for i in range(0, 360, 30):
        r = np.linalg.norm(p[i]-centers[i])
        cusp = i % 90 == 0
        d.option(f"t={i}° · 반지름 {r:.3f}" + (" · 뾰족점" if cusp else ""))
        d.line(centers[i] + r*np.column_stack((c, s)), "#98acba", "dot", 2)
        d.line([centers[i], p[i]], BLUE, "dash")
        d.dot(centers[i], "C")
        d.vector(p[i], unit([-A*s[i], B*c[i]]))
        if not cusp:
            # C′(t)는 원래 타원의 법선 방향이다.
            d.vector(centers[i], unit(-c[i]*s[i]*np.array([c[i]/A, s[i]/B])), RED)
    return d.build(active=1)


if __name__ == "__main__":
    run(build_figure, "2.4.7")
