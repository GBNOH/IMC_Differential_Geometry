"""연습문제 4.7.2 · 뒤팽 지시곡선과 주방향"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Flat, RED
from modules.figure_plotly import TAU, run

TITLE = "4.7.2  ·  뒤팽 지시곡선과 주방향"
A, B = 4, 1


def radius(theta):
    return 1/np.sqrt(2*A*np.cos(theta)**2 + 2*B*np.sin(theta)**2)


def build_figure():
    if min(A, B) <= 0:
        raise ValueError("지시타원을 그리려면 A와 B가 모두 양수여야 합니다.")
    limit = 1.4/np.sqrt(2*min(A, B))
    d = Flat(TITLE, f"z={A}u²+{B}v² · κₙ r²=1인 지시타원에서 반지름이 짧은 방향의 곡률은?",
             (-limit, limit), (-limit, limit), labels=("u", "v"))
    a = np.linspace(0, TAU, 361)
    d.line(np.column_stack((np.cos(a), np.sin(a)))*radius(a)[:, None])
    d.chart(np.degrees(a), radius(a)**-2, "법곡률", xlabel="방향각 (°)")
    for angle in range(0, 181, 15):
        t = np.deg2rad(angle)
        p = radius(t)*np.array([np.cos(t), np.sin(t)])
        d.option(f"θ={angle}° · κₙ={radius(t)**-2:.3f}")
        d.line([-p, p], RED)
        d.dot(p)
        d.chart([angle], [radius(t)**-2], "현재", RED, True, "방향각 (°)")
    return d.build(active=2)


if __name__ == "__main__":
    run(build_figure, "4.7.2")
