"""한 번 입력한 SymPy 식에서 도함수와 Plotly용 수치 함수를 만든다."""
from functools import cached_property

import numpy as np
import sympy as sp

from .curves import Curve
from .surfaces import Surface
from .report import explain, display

t, u, v = sp.symbols("t u v", real=True)


def _matrix(expr, variables, sizes):
    X = sp.ImmutableMatrix(expr)
    if X.cols != 1 or X.rows not in sizes:
        raise ValueError(f"좌표 개수를 확인하세요. 허용되는 개수는 {sizes}입니다.")
    if X.free_symbols.difference(variables):
        raise ValueError(f"매개변수 {variables} 외의 상수에는 값을 대입하세요.")
    return X


def _compile(variables, expressions):
    return sp.lambdify(variables, list(expressions), modules="numpy", cse=True)


class SymbolicCurve(Curve):
    def __init__(self, expr, interval, title):
        if interval[0] >= interval[1]:
            raise ValueError("매개변수 범위는 작은 값부터 입력하세요.")
        self.expr = _matrix(expr, (t,), (2, 3))
        X = self.expr if len(self.expr) == 3 else self.expr.col_join(sp.Matrix([0]))
        self.jet = tuple(X.diff(t, k) for k in (1, 2, 3))
        self._evaluate = _compile(t, sp.Matrix.vstack(*map(sp.Matrix, self.jet)))
        super().__init__(_compile(t, self.expr), interval, title)

    def derivatives(self, at, h=None):
        return tuple(np.asarray(self._evaluate(at), float).reshape(3, 3))

    def steps(self, at, *, torsion=True):
        V, A, J = self.jet
        cross = V.cross(A)
        speed2 = sp.trigsimp(V.dot(V))
        area2 = sp.trigsimp(cross.dot(cross))
        rows = [("입력 · X(t)", self.expr),
                ("속도 · dX/dt", V[:len(self.expr), :], self.expr, t),
                ("가속도 · d²X/dt²", A[:len(self.expr), :], V, t),
                ("속력 · ‖X′‖", sp.sqrt(speed2))]
        if speed2.subs(t, at).equals(0):
            rows.append(("속력이 0인 점에서는 단위접선을 정의할 수 없습니다.", None))
        else:
            rows += [("단위접선 · X′ / ‖X′‖", V[:len(self.expr), :]/sp.sqrt(speed2)),
                     ("곡률 · ‖X′ × X″‖ / ‖X′‖³", sp.sqrt(area2)/speed2**sp.Rational(3, 2))]
            if torsion and len(self.expr) == 3:
                rows += [("3계 도함수 · d³X/dt³", J, A, t), ("외적 · X′ × X″", cross)]
                if area2.subs(t, at).equals(0):
                    rows.append(("곡률이 0인 점에서 열률은 정의되지 않습니다.", None))
                else:
                    rows.append(("열률 · (X′ × X″) · X‴ / ‖X′ × X″‖²",
                                 sp.trigsimp(cross.dot(J))/area2))
        explain(self, rows, {t: at})
        return self

    def show(self):
        display(self.fig)


class SymbolicSurface(Surface):
    def __init__(self, expr, u_range, v_range, title):
        if any(a >= b for a, b in (u_range, v_range)):
            raise ValueError("매개변수 범위는 작은 값부터 입력하세요.")
        X = self.expr = _matrix(expr, (u, v), (3,))
        self.xu, self.xv = X.diff(u), X.diff(v)
        self.second = self.xu.diff(u), self.xu.diff(v), self.xv.diff(v)
        self._first = _compile((u, v), self.xu.col_join(self.xv))
        self._higher = _compile((u, v), self.second[0].col_join(self.second[1]).col_join(self.second[2]))
        super().__init__(_compile((u, v), X), u_range, v_range, title)

    def _frame(self, at):
        a, b = np.asarray(self._first(*at), float).reshape(2, 3)
        if not np.isfinite([a, b]).all() or np.linalg.norm(np.cross(a, b)) < 1e-12:
            raise ValueError("두 편도함수가 독립인 정칙점을 선택하세요.")
        return self.point(at), a, b

    def _second(self, p, h=None):
        a, b, c = np.asarray(self._higher(*p), float).reshape(3, 3)
        return np.array([[a, b], [b, c]])

    @cached_property
    def area_vector(self):
        return self.xu.cross(self.xv).applyfunc(sp.trigsimp)

    @cached_property
    def area2(self):
        return sp.trigsimp(self.area_vector.dot(self.area_vector))

    @cached_property
    def forms(self):
        J = self.expr.jacobian((u, v))
        I = (J.T*J).applyfunc(sp.trigsimp)
        a, b, c = [sp.trigsimp(w.dot(self.area_vector)) for w in self.second]
        II = sp.ImmutableMatrix([[a, b], [b, c]])/sp.sqrt(self.area2)
        return I, II

    @cached_property
    def K(self):
        return sp.trigsimp(sp.cancel(self.forms[1].det()/self.area2))

    @cached_property
    def H(self):
        I, II = self.forms
        return sp.trigsimp((I[1, 1]*II[0, 0] - 2*I[0, 1]*II[0, 1]
                            + I[0, 0]*II[1, 1])/(2*self.area2))

    def steps(self, at, *, order=2):
        rows = [("입력 · X(u,v)", self.expr), ("v를 고정 · ∂X/∂u", self.xu, self.expr, u),
                ("u를 고정 · ∂X/∂v", self.xv, self.expr, v), ("외적 · Xᵤ × Xᵥ", self.area_vector),
                ("면적 요소 · ‖Xᵤ × Xᵥ‖", sp.sqrt(self.area2))]
        try:
            self._frame(tuple(map(float, at)))
        except ValueError:
            rows.append(("정칙점이 아니므로 단위법선과 곡률을 생략합니다.", None))
        else:
            rows.append(("단위법선 · (Xᵤ × Xᵥ) / ‖Xᵤ × Xᵥ‖", self.area_vector/sp.sqrt(self.area2)))
            if order == 2:
                rows.extend(zip(("Xᵤᵤ", "Xᵤᵥ", "Xᵥᵥ"), self.second,
                                (self.xu, self.xu, self.xv), (u, v, v)))
                rows.extend([("제1기본형식 · I = JᵀJ", self.forms[0]),
                             ("제2기본형식 · IIᵢⱼ = Xᵢⱼ · N", self.forms[1]),
                             ("가우스곡률 · det II / det I", self.K),
                             ("평균곡률 · tr(I⁻¹ II) / 2", self.H)])
        explain(self, rows, dict(zip((u, v), at)))
        return self

    def show(self):
        display(self.fig)


def symbolic_curve(expr, interval, title="매개곡선"):
    return SymbolicCurve(expr, interval, title)


def symbolic_surface(expr, u_range=(-1, 1), v_range=(-1, 1), title="매개곡면"):
    return SymbolicSurface(expr, u_range, v_range, title)
