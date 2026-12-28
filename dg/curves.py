"""1~3장. 벡터와 정칙곡선."""
import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from modules.figure_plotly import Drawing, unit
from modules.exercise_geometry import frenet


def projection(v, onto):
    e = unit(onto)
    return np.dot(v, e) * e


class Scene:
    def __init__(self, title="벡터"):
        self.drawing = Drawing(title)

    @property
    def fig(self):
        return self.drawing.fig

    def show(self):
        self.fig.show()

    def vector(self, v, at=(0, 0, 0), label="", color="crimson"):
        self.drawing.arrow(at, v, label, color=color)
        return np.asarray(v, float)

    def line(self, at, direction, interval=(-1, 1)):
        points = np.asarray(at) + np.outer(interval, direction)
        self.drawing.curve(points)
        return points

    def plane(self, at, e1, e2, size=1):
        n = unit(np.cross(e1, e2))
        self.drawing.plane(at, np.asarray(e1), np.asarray(e2), size=size)
        return n

    def vector_field(self, field, points, scale=1):
        """화살표 길이만 scale배 하고 원래 벡터들을 반환한다."""
        values = []
        for p in points:
            v = np.asarray(field(*p), float)
            self.vector(scale*v, p)
            values.append(v)
        return np.asarray(values)


def point3(p):
    p = np.asarray(p, float)
    if p.shape == (2,):
        p = np.append(p, 0.)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("유한한 평면 또는 공간 좌표를 입력하세요.")
    return p


class Curve(Scene):
    def __init__(self, X, interval, title):
        super().__init__(title)
        self.X = X
        self.interval = interval
        points = np.array([self.point(t) for t in np.linspace(*interval, 501)])
        self.drawing.curve(points)
        if np.all(points[:, 2] == 0):
            self.fig.update_scenes(camera_eye=dict(x=0, y=0, z=2),
                                   camera_up=dict(x=0, y=1, z=0))

    def point(self, t):
        return point3(self.X(t))

    def derivatives(self, t, h=1e-3):
        """중심차분으로 속도, 가속도, 3계 도함수를 근사한다."""
        l, a, p, b, r = [self.point(t+i*h) for i in range(-2, 3)]
        return ((b-a)/(2*h), (a-2*p+b)/h**2, (r-2*b+2*a-l)/(2*h**3))

    def speed(self, t):
        return np.linalg.norm(self.derivatives(t)[0])

    def curvature(self, t):
        v, a, _ = self.derivatives(t)
        unit(v)
        return np.linalg.norm(np.cross(v, a))/np.linalg.norm(v)**3

    def frame(self, t):
        """곡률이 양수인 점에서 T, N, B, κ, τ 순서로 반환한다."""
        return frenet(*self.derivatives(t))

    def torsion(self, t):
        return self.frame(t)[4]

    def tangent_vector(self, t):
        return self.vector(unit(self.derivatives(t)[0]), self.point(t), "T")

    def normal_vector(self, t):
        return self.vector(self.frame(t)[1], self.point(t), "N", "royalblue")

    def binormal_vector(self, t):
        return self.vector(self.frame(t)[2], self.point(t), "B", "seagreen")

    def frenet_frame(self, t):
        return self.tangent_vector(t), self.normal_vector(t), self.binormal_vector(t)

    def osculating_circle(self, t):
        T, N, _, k, _ = self.frame(t)
        center = self.point(t) + N/k
        a = np.linspace(0, 2*np.pi, 180)
        self.drawing.curve(center + (np.outer(np.sin(a), T) - np.outer(np.cos(a), N))/k,
                           color="darkorange")
        return center, 1/k

    def length(self, n=401):
        t = np.linspace(*self.interval, n)
        return trapezoid([self.speed(s) for s in t], t)

    def total_curvature(self, n=401):
        t = np.linspace(*self.interval, n)
        return trapezoid([self.curvature(s)*self.speed(s) for s in t], t)

    def turning_number(self, n=501):
        """xy 평면의 매끄러운 폐곡선에서 접선의 회전수를 구한다."""
        t = np.linspace(*self.interval, n)
        p = np.array([self.point(s) for s in t])
        v = np.array([unit(self.derivatives(s)[0]) for s in t])
        if not (np.allclose(p[:, 2], 0) and np.allclose(p[0], p[-1])
                and np.allclose(v[0], v[-1], atol=1e-6)):
            raise ValueError("시작점과 끝점 및 단위접선이 일치하는 xy 평면곡선이 필요합니다.")
        angle = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        return (angle[-1]-angle[0])/(2*np.pi)


def curve(X, interval, title="매개곡선"):
    if interval[0] >= interval[1]:
        raise ValueError("매개변수 범위는 작은 값부터 입력하세요.")
    return Curve(X, interval, title)


def natural_curve(kappa, tau, interval, title="자연방정식"):
    """호장 s에 대한 프레네 방정식을 초기점 0, 표준기저에서 적분한다."""
    def system(s, y):
        _, T, N, B = y.reshape(4, 3)
        k, t = kappa(s), tau(s)
        return np.concatenate([T, k*N, -k*T+t*B, -t*N])

    y0 = np.r_[np.zeros(3), np.eye(3).ravel()]
    result = solve_ivp(system, interval, y0, method="DOP853",
                       dense_output=True, rtol=1e-11, atol=1e-13)
    if not result.success:
        raise ValueError(result.message)
    return curve(lambda s: result.sol(s)[:3], interval, title)
