"""4~6장. 매개곡면의 국소 계산과 적분."""
import numpy as np

from modules import style
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

from modules.student_surface import Surface as BasicSurface
from modules.figure_plotly import unit
from .curves import Scene, point3


def directional_derivative(f, p, direction, h=1e-5):
    """매개변수 평면에서 스칼라 또는 벡터 함수의 방향미분."""
    d = h*np.asarray(direction)
    return (np.asarray(f(*(p+d))) - np.asarray(f(*(p-d))))/(2*h)


def wedge(alpha, beta):
    """두 1차 형식의 쐐기곱에서 du∧dv의 계수."""
    return alpha[0]*beta[1] - alpha[1]*beta[0]


def exterior_derivative(form, p, h=1e-3):
    return (directional_derivative(form, p, (1, 0), h)[1]
            - directional_derivative(form, p, (0, 1), h)[0])


def revolution(profile, u_range, title="회전면"):
    """모선 (r(u), z(u))을 z축 둘레로 회전한다."""
    def X(u, v):
        r, z = profile(u)
        return r*np.cos(v), r*np.sin(v), z
    return surface(X, u_range, (0, 2*np.pi), title)


class Surface(BasicSurface, Scene):
    def __init__(self, X, u_range, v_range, title):
        self.ranges = u_range, v_range

        def coordinates(u, v):
            values = X(u, v)
            if isinstance(values, np.ndarray) and values.shape == np.shape(u)+(3,):
                return tuple(np.moveaxis(values, -1, 0))
            return values

        super().__init__(coordinates, u_range, v_range, title)

    def point(self, p):
        return point3(self.X(*p))

    def basis(self, p):
        return self._frame(p)[1:]

    def normal(self, p):
        return unit(np.cross(*self.basis(p)))

    def tangent_plane(self, p, size=.6):
        e = unit(self.basis(p)[0])
        return self.plane(self.point(p), e, np.cross(self.normal(p), e), size)

    def path(self, uv, interval, color="crimson"):
        points = np.array([self.point(uv(t)) for t in np.linspace(*interval, 301)])
        self.drawing.curve(points, color=color, width=style.HIGHLIGHT_WIDTH)
        return points

    def coordinate_curve(self, p, axis="u", color="crimson"):
        """axis는 변화시키는 변수다."""
        if axis == "u":
            return self.path(lambda t: (t, p[1]), self.ranges[0], color)
        if axis == "v":
            return self.path(lambda t: (p[0], t), self.ranges[1], color)
        raise ValueError("axis는 u 또는 v입니다.")

    def _second(self, p, h=2e-4):
        u, v = p
        def f(i, j):
            return self.point((u+i*h, v+j*h))
        uu = (f(1, 0)-2*f(0, 0)+f(-1, 0))/h**2
        vv = (f(0, 1)-2*f(0, 0)+f(0, -1))/h**2
        uv = (f(1, 1)-f(1, -1)-f(-1, 1)+f(-1, -1))/(4*h**2)
        return np.array([[uu, uv], [uv, vv]])

    def fundamental_forms(self, p):
        J = np.array(self.basis(p))
        return J @ J.T, self._second(p) @ unit(np.cross(*J))

    def normal_curvature(self, p, direction):
        I, II = self.fundamental_forms(p)
        d = unit(direction)
        return (d @ II @ d)/(d @ I @ d)

    def shape_operator(self, p):
        I, II = self.fundamental_forms(p)
        return np.linalg.solve(I, II)

    def principal_curvatures(self, p):
        I, II = self.fundamental_forms(p)
        return eigh(II, I, eigvals_only=True)

    def principal_directions(self, p):
        I, II = self.fundamental_forms(p)
        _, V = eigh(II, I)
        vectors = V.T @ np.array(self.basis(p))
        self.vector(vectors[0], self.point(p), "e₁")
        self.vector(vectors[1], self.point(p), "e₂", "royalblue")
        return vectors

    def gaussian_curvature(self, p):
        return np.linalg.det(self.shape_operator(p))

    def mean_curvature(self, p):
        return np.trace(self.shape_operator(p))/2

    def gauss_map(self, points):
        """각 점에 단위법선을 그리고 단위구 위의 상을 배열로 반환한다."""
        return np.array([self.normal_vector(p, label="") for p in points])

    def covariant_derivative(self, field, p, direction):
        """R³ 좌표로 주어진 접벡터장의 미분을 접평면에 정사영한다."""
        v = directional_derivative(field, p, direction)
        n = self.normal(p)
        return v - (v @ n)*n

    def connection_form(self, p):
        """e₁ = 단위 X_u, e₂ = N × e₁에 대한 <de₁,e₂>의 두 계수."""
        def e1(u, v):
            return unit(self.basis((u, v))[0])
        e2 = np.cross(self.normal(p), e1(*p))
        return np.array([directional_derivative(e1, p, d, h=.001) @ e2
                         for d in np.eye(2)])

    def geodesic(self, p, direction, duration=1):
        """좌표 초기속도에서 시작해 접평면 성분이 0인 가속도를 구한다."""
        def system(t, y):
            q, d = y[:2], y[2:]
            J = np.array(self.basis(q)).T
            acc = np.einsum("i,j,ijk->k", d, d, self._second(q))
            return np.r_[d, -np.linalg.lstsq(J, acc, rcond=None)[0]]

        result = solve_ivp(system, (0, duration), np.r_[p, direction],
                           rtol=1e-7, atol=1e-9, dense_output=True)
        if not result.success:
            raise ValueError(result.message)
        return self.path(lambda t: result.sol(t)[:2], (0, duration))

    def geodesic_curvature(self, uv, t, h=1e-4):
        """부호 규약은 <γ'', N × γ'> / |γ'|³ 이다."""
        a, b, c = [self.point(uv(s)) for s in (t-h, t, t+h)]
        v = (c-a)/(2*h)
        acc = (a-2*b+c)/h**2
        return acc @ np.cross(self.normal(uv(t)), unit(v))/(v @ v)

    def integrate(self, f=lambda p: 1., n=16):
        """직사각형 매개변수 영역에서 ∫ f(p) dA. 경계는 평가하지 않는다."""
        x, w = np.polynomial.legendre.leggauss(n)
        def nodes(a, b):
            return list(zip((a+b)/2 + (b-a)*x/2, (b-a)*w/2))
        U, V = [nodes(*bounds) for bounds in self.ranges]
        return sum(wu*wv*f((u, v))*np.linalg.norm(np.cross(*self.basis((u, v))))
                   for u, wu in U for v, wv in V)


def surface(X, u_range=(-1, 1), v_range=(-1, 1), title="매개곡면"):
    if any(a >= b for a, b in (u_range, v_range)):
        raise ValueError("매개변수 범위는 작은 값부터 입력하세요.")
    return Surface(X, u_range, v_range, title)
