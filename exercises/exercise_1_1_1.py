"""연습문제 1.1.1 · 두 벡터가 만드는 평면"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Flat, RED
from modules.figure_plotly import run

TITLE = "1.1.1  ·  두 벡터가 만드는 평면"
A = np.array([2, 1])
TARGET = np.array([1, 2])
COEFFICIENTS = (0.5, -1.25)


def build_figure():
    d = Flat(TITLE, "파랑 a와 빨강 b를 합성하자. 평행한 두 벡터로 모든 점에 닿을 수 있는가?", (-5, 5), (-5, 5))
    for b in (np.array([1, 1]), np.array([-1, 2]), -0.5 * A):
        matrix = np.column_stack((A, b))
        det = np.linalg.det(matrix)
        s, t = np.linalg.lstsq(matrix, TARGET, rcond=None)[0]
        exact = np.allclose(matrix @ [s, t], TARGET)
        result = f"s={s:.2f}, t={t:.2f}" if exact else "도달 불가"
        for solve in (True, False):
            u, v = (s, t) if solve else COEFFICIENTS
            label = result if solve else f"직접 입력 s={u}, t={v}"
            d.option(f"b={b} · det={det:g} · {label}")
            for k in range(-8, 9) if not np.isclose(det, 0) else [0]:
                for first, second in [(A, b), (b, A)]:
                    d.line([k*first - 12*second, k*first + 12*second], "#aac6cf", width=1)
            d.vector([0, 0], A)
            d.vector([0, 0], b, RED)
            if exact or not solve:
                end = u*A + v*b
                d.line([[0, 0], u*A, end], dash="dash")
                if not solve:
                    d.dot(end, "sa+tb", "#008d98")
            d.dot(TARGET, "목표")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.1.1")
