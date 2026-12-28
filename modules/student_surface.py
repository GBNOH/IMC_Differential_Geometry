"""R³ 매개곡면 실습. X(u, v)는 NumPy 배열에도 적용되는 세 좌표를 반환한다."""

import numpy as np

from .figure_plotly import Drawing, grid, unit, xyz


class Surface:
    def __init__(self, X, u_range, v_range, title):
        self.X = X
        self.drawing = Drawing(title)
        u, v = grid(u_range, v_range)
        self.drawing.surface(xyz(*X(u, v)), opacity=.55)

    def _frame(self, at):
        """중심차분을 사용하므로 점 주변에서도 X가 정의되어 있어야 한다."""
        u, v = at
        h = 1e-5

        def point(s, t):
            return np.asarray(self.X(s, t), dtype=float)

        p = point(u, v)
        xu = (point(u+h, v) - point(u-h, v)) / (2*h)
        xv = (point(u, v+h) - point(u, v-h)) / (2*h)
        if not np.isfinite([p, xu, xv]).all() or np.linalg.norm(np.cross(xu, xv)) < 1e-12:
            raise ValueError("이 점에서 접평면을 계산할 수 없습니다. 매개화와 점을 확인하세요.")
        return p, xu, xv

    def tangent_vector(self, at, direction, label="T", color="#ba3825"):
        """방향 (a, b)에 대응하는 a X_u + b X_v를 그리고 반환한다."""
        p, xu, xv = self._frame(at)
        a, b = direction
        vector = a*xu + b*xv
        self.drawing.arrow(p, vector, label, color=color)
        return vector

    def normal_vector(self, at, label="N", color="#7041ab"):
        """X_u × X_v 방향의 단위법선을 그리고 반환한다."""
        p, xu, xv = self._frame(at)
        normal = unit(np.cross(xu, xv))
        self.drawing.arrow(p, normal, label, color=color)
        return normal

    def show(self):
        self.drawing.fig.show()


def surface(X, u_range=(-1, 1), v_range=(-1, 1), title="매개곡면"):
    return Surface(X, u_range, v_range, title)
