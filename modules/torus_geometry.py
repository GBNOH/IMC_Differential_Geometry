import numpy as np

CENTER = np.array([3.85, 1.02])
RIM = np.array([
    [5.69, 1.28], [5.30, 1.85], [4.28, 2.18], [3.24, 2.16],
    [1.91, 1.75], [0.80, 1.36], [-0.04, 0.61], [-0.57, -0.28],
    [-0.59, -1.15], [-0.10, -1.76], [0.95, -2.09], [1.94, -1.95],
    [2.78, -1.32], [3.60, -0.60], [4.71, -0.18], [5.49, 0.34],
])
def closed_curve(knots, t):
    i = np.floor(t).astype(int)
    f = (t - i)[:, None]
    a, b, c, d = (knots[(i+k) % len(knots)] for k in (-1, 0, 1, 2))
    return b + 0.5*f*((c-a) + f*((2*a-5*b+4*c-d) + f*(3*b-a-3*c+d)))


def torus(u, v):
    """u는 고리를 따라 돌고 v는 관의 단면을 한 바퀴 돈다."""
    u, v = np.broadcast_arrays(u, v)
    outer = closed_curve(RIM, (u.ravel() * len(RIM)/(2*np.pi))).reshape(u.shape + (2,))
    center = CENTER
    ray = outer - center
    dx, dy = ray[..., 0], ray[..., 1]
    scale = 1 / np.sqrt((dx/0.48)**2 + ((dy-0.45*dx)/0.33)**2)
    inner = center + ray * scale[..., None]
    xy = inner + (outer-inner) * ((1 + np.cos(v))/2)[..., None]
    height = (0.35 + 0.24*np.linalg.norm(outer-inner, axis=-1))*np.sin(v)
    height += 0.14*np.sin(2*u) - 0.12*xy[..., 0]
    return np.concatenate([xy, height[..., None]], axis=-1)


def tangent_frame():
    u, v = upper_surface(np.zeros(2))
    h = 1e-5
    du = (torus(u+h, v) - torus(u-h, v))/(2*h)
    dv = (torus(u, v+h) - torus(u, v-h))/(2*h)
    jac = np.column_stack((du, dv))
    # 같은 접평면에서 교재의 두 좌표 방향을 쓰도록 국소 매개변수를 바꾼다.
    change = np.linalg.solve(jac[:2], [[0.80, 0.20], [-0.23, 0.82]])
    xu, xv = (jac @ change).T
    return torus(u, v), xu, xv



def upper_surface(xy):
    """구멍 중심에서 뻗은 반직선으로 윗면의 매개변수를 찾는다."""
    rays = np.asarray(xy) - CENTER
    samples = np.linspace(0, 2*np.pi, 8193)
    rim = torus(samples, 0)[:, :2] - CENTER
    angles = np.unwrap(np.arctan2(rim[:, 1], rim[:, 0]))
    angle = np.arctan2(rays[..., 1], rays[..., 0])
    u = np.interp((angle-angles[0]) % (2*np.pi) + angles[0], angles, samples)
    outer = torus(u, 0)[..., :2]
    inner = torus(u, np.pi)[..., :2]
    ratio = np.linalg.norm(xy-inner, axis=-1)/np.linalg.norm(outer-inner, axis=-1)
    return u, np.arccos(np.clip(2*ratio-1, -1, 1))


def surface_curves():
    """교재의 두 호를 윗면으로 올린다."""
    t = np.linspace(0, 1, 201)[:, None]
    def arc(a, b, c, d):
        xy = (1-t)**3*np.array(a) + 3*t*(1-t)**2*np.array(b)
        xy += 3*t**2*(1-t)*np.array(c) + t**3*np.array(d)
        return torus(*upper_surface(xy))

    return (arc((0,0), (0.54,0.91), (2.04,1.10), (3.87,-0.13)),
            arc((0,0), (-0.25,-1.0), (0.64,-0.71), (0,-1.40)))
