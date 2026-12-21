"""교재 제5장: 벡터 미분, 모양연산자, 곡률, 측지선, 맞춤표구장.

일반 곡면의 개념도는 명시적인 이차 그래프로 구현한다. 곡률과 법선의 부호는
각 그림의 표기와 함께 읽어야 하며, 구면의 바깥 법선에 대한 S는 -Id/r이다.
"""
import numpy as np
import plotly.graph_objects as go
from modules.figure_plotly import (
    Drawing, TAU, ACCENT, grid, xyz, unit, sphere, graph, normal_graph,
)


def figure_5_1():
    """그림 5.1. 벡터장의 공변미분 (정의 5.2)."""
    fig = go.Figure()

    def line(points, color="#202020", width=3, dash="solid"):
        x, y = np.asarray(points).T
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width/2, dash=dash))

    def arrow(path, dashed=False):
        end = path[-1]
        direction = end-path[-2]
        direction /= np.linalg.norm(direction)
        line(path, dash="dash" if dashed else "solid")
        normal = np.array([-direction[1], direction[0]])
        base = end-0.074*direction
        x, y = np.array([end, base+0.022*normal, base-0.022*normal]).T
        fig.add_scatter(x=x, y=y, mode="lines", fill="toself", fillcolor="#202020",
                        line=dict(width=0), hoverinfo="skip")

    def dot(point):
        fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers",
                        marker=dict(size=16, color="#202020"))

    def text(anchor, offset, formula):
        label = formula.replace(r"\nabla_{\mathbf{v}}", "∇<sub>𝐯</sub>")
        label = label.replace(r"\mathbf{p}", "𝐩").replace(r"\mathbf{v}", "𝐯")
        fig.add_annotation(x=anchor[0], y=anchor[1], text=label, showarrow=False,
                           xshift=offset[0]*350, yshift=offset[1]*350)

    # 정의 5.2의 개념도. 직선 위에서 벡터장의 값과 초기 변화율을 함께 정한다.
    p = np.zeros(2)
    v = np.array([1.86, 0.38])
    initial = np.array([-0.18, 0.82])
    derivative = np.array([0.86, -0.17])

    def field(t):
        return initial + t*derivative + t**2*np.array([
            -2.70 + 3.90*t - 2.07*t**2, 0.24 + 0.25*t**4
        ])

    def tip(t):
        return p + t*v + field(t)

    cyan = "#00C8D2"
    line([p, p+v], cyan, 5)
    line([tip(t) for t in np.linspace(-0.015, 1, 301)], cyan, 5)
    text(p+v, (0.09, 0), r"\mathbf{v}")
    text(tip(1), (0, 0.11), "W")

    # 첫 화살표는 교재처럼 끝으로 갈수록 왼쪽으로 휘게 그린다.
    path = [p + np.array([initial[0]*s**2, initial[1]*s]) for s in np.linspace(0, 1, 81)]
    arrow(path)
    text(tip(0), (-0.14, 0.11), r"W(\mathbf{p})")
    for t in (0.30, 0.54, 0.84):
        arrow([p+t*v, tip(t)], dashed=True)
    dot(p)
    dot(p+0.30*v)
    text(p, (-0.04, -0.11), r"\mathbf{p}")
    text(p+0.30*v, (0.16, -0.085), r"\mathbf{p}+t\mathbf{v}")
    text(tip(0.30), (-0.18, 0.115), r"W(\mathbf{p}+t\mathbf{v})")
    arrow([p, p+derivative])
    text(p+derivative, (0.20, -0.04), r"\nabla_{\mathbf{v}}W")

    fig.update_layout(width=960, height=794, template="plotly_white", showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0),
                      font=dict(family="Times New Roman", size=43, color="#202020"))
    fig.update_xaxes(visible=False, range=[-0.60, 2.08])
    fig.update_yaxes(visible=False, range=[-0.415, 1.795], scaleanchor="x")
    return fig


def mobius(u, v):
    return xyz((1+v*np.cos(u/2))*np.cos(u),
               (1+v*np.cos(u/2))*np.sin(u), v*np.sin(u/2))


def figure_5_2():
    """그림 5.2. 유향곡면이 아닌 뫼비우스 띠."""
    d = Drawing("")

    # 한 바퀴 돌면 폭 방향이 뒤집히므로 마지막 단면은 처음과 겹친다.
    half_width = 0.30
    angles = np.linspace(0, TAU, 41)
    offsets = np.linspace(-half_width, half_width, 7)
    t = np.linspace(0, TAU, 481)
    strip = mobius(t[:, None], offsets[None, :])

    d.surface(strip, opacity=1, color="#56E4FF")
    for angle in angles[:-1]:
        d.curve(mobius(angle, offsets), color="#00A9D8", width=3)
    for curve in strip.transpose(1, 0, 2):
        d.curve(curve, color="#00A9D8", width=3)
    d.fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.45, y=2.50, z=0.64), camera=dict(
        eye=dict(x=0.17, y=-1.32, z=0.95), projection=dict(type="orthographic")))
    return d.fig


def figure_5_3():
    """그림 5.3. 접평면 위의 모양연산자."""
    d = Drawing("")
    # 교재의 개념도에 맞춰 원점에서 수평인 곡면을 잡는다.
    p = np.zeros(3)
    v = np.array([0.75, 0., 0.])
    normal = np.array([0., 0., 1.])
    hessian = np.array([[-0.45, 1.2], [1.2, -4.4]])

    def graph_point(x, y):
        # 원점 부근의 곡률을 유지하면서 바깥쪽 경사를 줄인다.
        q = 0.35*x*x - 2.4*x*y + 4.30*y*y
        z = -0.05*(x*x + y*y) - 0.012*(np.sqrt(1 + q/0.012) - 1)
        return xyz(x, y, z - 0.022*x**4 - 0.15*x**4/(1+x**4))

    x, t = grid((-2.36, 1.76), (0, 1), 161)
    back = 0.97 - 0.14*(x+0.3)**2 - 0.33*x
    front = np.interp(x, [-2.36, -1.15, 1.76], [back[0, 0], -1.31, back[-1, 0]])
    front -= np.where(x < -1.15, 1.2*(x+2.36)*(-1.15-x), 0.105*(x+1.15)*(1.76-x))
    surface = graph_point(x, front + t*(back-front))
    a, b = grid((-1.30, 1.30), (-0.90, 0.90), 21)
    plane = xyz(a + 0.38*b, b, 0)

    # 원점에서 위쪽 단위법선을 미분하면 -Hess(f)v가 된다.
    shape = np.r_[hessian @ v[:2], 0.]

    d.surface(surface, opacity=1)
    d.surface(plane, opacity=0.60, color="#CAFDFD")
    d.curve(surface[:, 0])
    rear = surface[:, -1]
    d.curve(rear[:47])
    d.curve(rear[46:141], dash="dash")
    d.curve(rear[140:])
    d.boundary(plane)
    d.point(p)
    for vector, label, dx, dy in (
        (normal, "U(p)", 9, -6), (v, "𝐯", 7, 0),
        (shape, "Sₚ(𝐯)", -12, 24), (-shape, "∇<sub>𝐯</sub>U", 8, 15)
    ):
        d.arrow(p, vector, label)
        d.fig.layout.scene.annotations[-1].update(xshift=dx, yshift=dy,
            xanchor="left" if dx > 0 else "right", font=dict(size=23))
    d.text((-0.09, -0.16, 0), "𝐩")
    d.text((-1.10, -0.45, 0), "Tₚ(M)")
    d.text(graph_point(-1.16, -1.01), "M")
    d.fig.update_layout(width=1150, height=650, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.56, y=1.4, z=1.45),
                        camera=dict(eye=dict(x=0, y=-1.6, z=1.2), projection=dict(type="orthographic")))
    return d.fig


def figure_5_4():
    """그림 5.4. 구면, 평면, 원주면의 단위법선."""
    d = Drawing("", ("(1)", "(2)", "(3)"))

    def sheet(panel, points):
        d.surface(points, panel, opacity=0.77, color="#91FFFF" if panel != 2 else "#CAFFFF")

    def line(panel, points, dashed=False):
        d.curve(points, panel, dash="dash" if dashed else None)

    def dot(panel, point):
        d.point(point, panel=panel)

    def label(panel, point, formula, dx=0, dy=0):
        scene = d.fig.layout[("scene", "scene2", "scene3")[panel-1]]
        text = formula.replace(r"\mathbf{", "").replace("}", "").replace(r"\pi", "π")
        text = text.replace("_1", "₁").replace("_2", "₂")
        scene.annotations += (dict(x=point[0], y=point[1], z=point[2], text=text,
                                   showarrow=False, xshift=dx/3, yshift=dy/3, font=dict(size=20)),)

    def arrow(panel, start, vector, formula, dx, dy):
        d.arrow(start, vector, panel=panel)
        if formula:
            label(panel, start+vector, formula, dx, dy)
    origin = np.zeros(3)
    vertical = np.array([0., 0., 1.])
    right = np.array([1., 0., 0.])
    normal_label = r"\mathbf{U}(\mathbf{p})"

    def ring(panel, z, hidden=True):
        for side in (-1, 1):
            t = np.linspace(0, np.pi, 201)
            line(panel, xyz(np.cos(t), side*np.sin(t), z), hidden and side > 0)

    # 구면에서는 반지름을 연장한 방향이 바깥 단위법선이다.
    u, w = grid((0, TAU), (-np.pi/2, np.pi/2), 121)
    sheet(1, sphere(u, w))
    ring(1, 0)
    top = np.array([0., 0.31, np.sqrt(1-0.31**2)])

    def meridian(t):
        return np.cos(t)*top + np.sin(t)*right

    line(1, [2*meridian(t) for t in np.linspace(-0.18, 0.74, 151)], True)
    for angle in (0, 0.27, 0.54):
        q = meridian(angle)
        line(1, [origin, q], True)
        arrow(1, q, q, normal_label if angle == 0 else "", -90, -42)
    arrow(1, top, 0.95*right, r"\mathbf{v}", 40, 0)
    label(1, top, r"\mathbf{p}", -30, -43)

    # 평면의 법선은 어느 점에서나 같다.
    x, y = grid((-1.1, 1.1), (-1.18, 1.18), 11)
    plane = xyz(x+0.31*y, y, 0)
    sheet(2, plane)
    for edge in (plane[0], plane[-1], plane[:, 0], plane[:, -1]):
        line(2, edge)
    for i, q in enumerate(((-0.10, 0.10, 0), (-0.43, -0.41, 0),
                           (0.34, -0.32, 0), (0.76, 0.19, 0))):
        q = np.asarray(q)
        dot(2, q)
        arrow(2, q, 0.72*vertical, normal_label if i == 0 else "", 90, 0)
    label(2, (-0.10, 0.10, 0), r"\mathbf{p}", 0, -52)
    label(2, (-1.20, -0.89, 0), r"\pi")

    # 원주면에서 e₁은 원둘레 방향, e₂는 축 방향이다.
    u, z = grid((0, TAU), (-0.93, 1.15), 121)
    sheet(3, xyz(np.cos(u), np.sin(u), z))
    for height in (-0.93, 0, 1.15):
        ring(3, height, height != 1.15)
    for side in (-1, 1):
        line(3, [(side, 0, -0.93), (side, 0, 1.15)])
    p = np.array([0.44, -np.sqrt(1-0.44**2), 0.])
    e1 = np.cross(vertical, p)
    dot(3, origin)
    line(3, [origin, p])
    label(3, p, r"\mathbf{p}", 0, -51)
    arrow(3, p, 0.64*e1, r"\mathbf{e}_1", 61, -8)
    arrow(3, p, 0.64*vertical, r"\mathbf{e}_2", -58, -37)
    arrow(3, p, p, normal_label, 105, -39)

    d.fig.update_layout(width=1540, height=660, margin=dict(l=0, r=0, t=5, b=48))
    for note in d.fig.layout.annotations:
        note.update(y=0, yanchor="top")
    for panel, slope in enumerate((0.326, 0.89, 0.33), 1):
        camera = dict(eye=dict(x=0, y=-1.7, z=1.7*slope), projection=dict(type="orthographic"))
        d.fig.update_scenes(camera=camera, aspectmode="data", row=1, col=panel)
    return d.fig


def figure_5_5():
    """그림 5.5. 가속도의 법선 성분과 모양연산자 (정리 5.9)."""
    d = Drawing("")

    def sheet(points):
        d.surface(points, opacity=0.66, values=points[..., 1],
                  colorscale=[[0, "#51FFFF"], [1, "#FFFFFF"]])

    def line(points, dashed=False):
        d.curve(points, dash="dash" if dashed else None)

    def text(point, formula, dx=0, dy=0):
        labels = {r"\alpha": "α", r"\alpha^\prime": "α′", r"\alpha^{\prime\prime}": "α″",
                  r"\mathbf{U}": "U", r"\langle\alpha^{\prime\prime},\mathbf{U}\rangle": "⟨α″, U⟩"}
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=labels.get(formula, formula), showarrow=False, xshift=dx/2.7, yshift=dy/2.7,
            font=dict(size=28, family="Times New Roman")),)

    def arrow(vector, label, dx, dy):
        d.arrow(p, vector)
        text(p+vector, label, dx, dy)

    # 원점에서 접평면은 z=0이고 높이 함수의 이계편도함수는 f_xx=k이다.
    k = 3.6

    def surface(x, y):
        r2 = x*x + y*y
        z = 0.5*k*x*x/(1 + 36*r2) - 0.085*r2*r2/(1+r2) - 0.16*r2*r2/(0.04+r2*r2)*np.exp(-2*r2)
        return xyz(x, y, z)

    def alpha(t):
        x = 0.4*t + 0.225*t**2 + 0.30*t**3
        blend = 0.5*(1 + np.tanh(6*t))
        y = 0.32*t - (0.42+0.83*blend)*t**3 - 0.31*t**4 + (1.05+0.88*blend)*t**5
        return surface(x, y)

    # 교재의 네 모서리를 잇는 곡면 조각
    s, t = grid((0, 1), (0, 1), 161)
    x = (1-t)*(-0.26+1.34*s) + t*(-1.63+2.84*s)
    y = (1-t)*(-1.35+0.54*s+0.55*s*(1-s)) + t*(-0.34+1.50*s+1.85*s*(1-s))
    patch = surface(x, y)
    sheet(patch)
    line(patch[:, -1])
    for edge in (patch[:, 0], patch[0], patch[-1]):
        line(edge, True)
    curve = alpha(np.linspace(-0.85, 0.88, 401))
    line(curve)
    text(curve[-1], r"\alpha", 50, 0)
    text(surface(-1.10, -0.56), "M")

    p = alpha(0)
    normal = np.array([0., 0., 1.])
    velocity = np.array([0.4, 0.32, 0.])
    acceleration = np.array([0.45, 0., k*velocity[0]**2])
    projection = np.dot(acceleration, normal)*normal
    arrow(normal, r"\mathbf{U}", -56, 22)
    arrow(velocity, r"\alpha^\prime", 27, 38)
    arrow(acceleration, r"\alpha^{\prime\prime}", 53, 21)

    # 가속도의 끝에서 법선에 내린 수선과 직각 표시
    tangent = acceleration-projection
    step = 0.06*tangent/np.linalg.norm(tangent)
    down = 0.075*normal
    line(np.array([acceleration, projection]))
    line(np.array([projection+step, projection+step-down, projection-down]))
    line(np.linspace(p, -0.97*normal, 181), True)
    line(np.array([-0.97*normal, -1.36*normal]))
    inset = 0.055*tangent/np.linalg.norm(tangent)
    line(np.array([p, p-inset+0.04*normal, projection-down-inset, projection-down]))
    text(0.30*projection, r"\langle\alpha^{\prime\prime},\mathbf{U}\rangle", -198, 0)

    d.fig.update_layout(width=1060, height=740, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.45, y=2.35, z=2.04), camera=dict(eye=dict(x=0, y=-1.6, z=1.2),
                        projection=dict(type="orthographic")))
    return d.fig


def figure_5_6():
    """그림 5.6. 곡률벡터와 법곡률."""
    d = Drawing("")

    def sheet(points):
        d.surface(points, opacity=0.43, values=points[..., 1],
                  colorscale=[[0, "#51FFFF"], [1, "#FFFFFF"]])

    def line(points, dashed=False):
        d.curve(points, dash="dash" if dashed else None)

    def text(point, formula, dx=0, dy=0):
        labels = {r"\alpha": "α", r"\mathbf{p}": "𝐩", r"\theta": "θ",
                  r"\mathbf{U}(\mathbf{p})": "U(p)", r"\mathbf{u}": "𝐮",
                  r"\kappa(0)\mathbf{N}(0)": "κ(0)N(0)", r"\kappa_n(\mathbf{u})": "κₙ(𝐮)"}
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=labels.get(formula, formula), showarrow=False, xshift=dx/2.7, yshift=dy/2.7,
            font=dict(size=28, family="Times New Roman")),)

    def arrow(vector, label, dx, dy):
        d.arrow(p, vector)
        text(p+vector, label, dx, dy)

    # 반지름 2인 구의 북극을 원점에 놓는다.
    radius = 2.0
    p = np.zeros(3)
    normal = np.array([0., 0., 1.])
    u = np.array([np.cos(0.27), np.sin(0.27), 0.])
    side = np.cross(u, normal)

    # 구와 비스듬한 평면이 만나는 작은 원을 호의 길이로 매개화한다.
    curvature = 0.40*side - normal/radius
    kappa = np.linalg.norm(curvature)
    principal = curvature/kappa
    kn = np.dot(curvature, normal)
    theta = np.arccos(np.dot(principal, normal))

    def beta(s):
        angle = np.asarray(s)[..., None]*kappa
        return p + (np.sin(angle)*u + (1-np.cos(angle))*principal)/kappa

    a, b = grid((-1, 1), (0, 1), 161)
    x = a*(0.55 + 0.69*b) + 0.05*(1-b)
    y = -1.115 + 1.95*b + 0.05*a
    patch = xyz(x, y, np.sqrt(radius**2-x*x-y*y)-radius)
    sheet(patch)
    line(patch[:, -1])
    for edge in (patch[:, 0], patch[0], patch[-1]):
        line(edge, True)

    curve = beta(np.linspace(-0.58, 0.66, 301))
    line(curve)
    text(curve[-1], r"\alpha", 17, -44)
    text(p, r"\mathbf{p}", -53, 38)
    line(np.array([p, -0.70*normal]))
    arrow(normal, r"\mathbf{U}(\mathbf{p})", 115, -28)
    # 접선 방향은 다른 화살표와 겹치지 않게 짧게 표시한다.
    arrow(0.46*u, r"\mathbf{u}", 42, 25)
    arrow(curvature, r"\kappa(0)\mathbf{N}(0)", 65, -51)

    # 곡률벡터의 법선 성분은 이 법선 방향에서 음수이다.
    foot = kn*normal
    line(np.array([foot, curvature]))
    t = np.linspace(0, theta, 121)[:, None]
    arc = p + 0.155*(np.cos(t)*normal + np.sin(t)*side)
    line(arc)
    text(arc[len(arc)//2], r"\theta", 50, 105)
    offset = 0.047*u
    line(np.array([p, p-offset, foot-offset, foot]))
    text(foot/2, r"\kappa_n(\mathbf{u})", -143, -34)

    d.fig.update_layout(width=1060, height=740, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.93, y=1.60, z=1.45), camera=dict(eye=dict(x=0, y=-1.6, z=1.2),
                        projection=dict(type="orthographic")))
    return d.fig


def figure_5_7():
    """그림 5.7. 법단면이 휘는 방향과 법곡률의 부호."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0)

    def line(panel, x, y, color="#202020", width=3.5):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width/1.8),
                        row=1, col=panel)

    def axis(panel, start, end):
        suffix = "" if panel == 1 else "2"
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1],
                           xref="x"+suffix, yref="y"+suffix, axref="x"+suffix, ayref="y"+suffix,
                           text="", showarrow=True, arrowhead=3, arrowwidth=1.6,
                           arrowcolor="#202020", arrowsize=1.45)

    def text(panel, x, y, formula):
        label = formula.replace(r"\mathbf{", "").replace("}", "").replace(r"\beta", "β")
        fig.add_annotation(x=x, y=y, text=label, showarrow=False, row=1, col=panel)

    def dot(panel):
        fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(color="#202020", size=12),
                        row=1, col=panel)

    # 두 법단면의 접선과 곡면의 단위법선 U는 같고, 주법선 N의 방향만 바뀐다.
    x = np.linspace(-1.6, 1.6, 401)
    for panel, sign in ((1, 1), (2, -1)):
        line(panel, x, sign*0.52*x**2, "#00C8D2", 5.5)
        line(panel, [-1.68, 1.68], [0, 0])
        axis(panel, (0, 0), (1, 0))
        text(panel, 0.96, -0.19 if panel == 1 else 0.17, r"\mathbf{u}")
        text(panel, 1.66, sign*1.33-0.14, r"\beta")

        # (a)에서는 두 법선이 포개지므로 화살표 하나로 표시한다.
        if panel == 1:
            axis(panel, (0, 0), (0, 2.2))
            text(panel, 0.73, 2.08, r"\mathbf{N}(0)=\mathbf{U}(\mathbf{p})")
            text(panel, 0, -0.18, r"\mathbf{p}")
            text(panel, 0, -0.94, "(a)")
        else:
            axis(panel, (0, 0), (0, 0.92))
            axis(panel, (0, 0), (0, -1.60))
            text(panel, 0.36, 0.81, r"\mathbf{U}(\mathbf{p})")
            text(panel, 0.36, -1.56, r"\mathbf{N}(0)")
            text(panel, 0, -2.22, "(b)")
        dot(panel)

    fig.update_layout(width=1280, height=605, showlegend=False, template="plotly_white",
                      font=dict(family="Times New Roman", size=33, color="#202020"),
                      margin=dict(l=0, r=0, t=0, b=0))
    for panel, y in enumerate((0.63, -0.65), 1):
        fig.update_xaxes(visible=False, range=[-2, 2], row=1, col=panel)
        fig.update_yaxes(visible=False, range=[y-1.89, y+1.89], row=1, col=panel,
                         scaleanchor="x" if panel == 1 else "x2")
    return fig


def figure_5_8():
    """그림 5.8. 접평면의 단위원과 주방향."""
    fig = go.Figure()

    def line(x, y, color="#202020", width=3.4):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width/2))

    def arrow(tip):
        fig.add_annotation(x=tip[0], y=tip[1], ax=0, ay=0, xref="x", yref="y",
                           axref="x", ayref="y", text="", showarrow=True,
                           arrowhead=3, arrowwidth=2, arrowsize=1.7, arrowcolor="#202020")

    def text(position, formula):
        labels = {r"\theta": "θ", r"\mathbf{e}_1": "𝐞₁", r"\mathbf{e}_2": "𝐞₂",
                  r"\mathbf{u}": "𝐮", r"\mathbf{p}": "𝐩", r"T_{\mathbf{p}}(M)": "Tₚ(M)"}
        fig.add_annotation(x=position[0], y=position[1], text=labels[formula], showarrow=False)

    # 접평면의 두 주방향을 좌표축으로 잡는다.
    e1, e2 = np.eye(2)
    theta = np.pi / 4
    u = np.cos(theta)*e1 + np.sin(theta)*e2

    t = np.linspace(0, 2*np.pi, 501)
    line(np.cos(t), np.sin(t), "#00C8D2", 5)
    line([-1.34, 1.34], [0, 0])
    line([0, 0], [-1.34, 1.34])
    for tip in (e1, e2, u):
        arrow(tip)

    # 각도 표시도 u와 같은 theta를 쓴다.
    t = np.linspace(0, theta, 81)
    line(0.26*np.cos(t), 0.26*np.sin(t))
    text(0.40*np.array([np.cos(theta/2), np.sin(theta/2)]), r"\theta")
    text(e1+[0.13, -0.13], r"\mathbf{e}_1")
    text(e2+[0.14, 0.12], r"\mathbf{e}_2")
    text(1.14*u, r"\mathbf{u}")
    text((-0.13, -0.13), r"\mathbf{p}")
    text((0.79, -1.05), r"T_{\mathbf{p}}(M)")

    fig.update_layout(width=800, height=800, showlegend=False, template="plotly_white",
                      font=dict(family="Times New Roman", size=52, color="#202020"),
                      margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False, range=[-1.48, 1.48])
    fig.update_yaxes(visible=False, range=[-1.48, 1.48], scaleanchor="x")
    return fig


def figure_5_9():
    """그림 5.9. cos θ에 따른 법곡률 (정리 5.10)."""
    fig = go.Figure()

    def line(x, y, color, width):
        hover = "x+y" if x[0] >= -1 and x[-1] <= 1 else "skip"
        fig.add_scatter(x=x, y=y, mode="lines", hoverinfo=hover,
                        line=dict(color=color, width=width/2))

    def guide(start, end):
        fig.add_shape(type="line", x0=start[0], y0=start[1], x1=end[0], y1=end[1],
                      line=dict(color="#555555", width=1.4, dash="dash"))

    def axis(start, end):
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1],
                           xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=3, arrowwidth=1.7, arrowsize=1.7,
                           arrowcolor="#202020")

    def text(position, formula):
        labels = {r"\cos\theta": "cos θ", r"\kappa_n(\theta)": "κₙ(θ)",
                  r"\kappa_1": "κ₁", "S_{22}": "S₂₂", "-1": "−1"}
        fig.add_annotation(x=position[0], y=position[1], text=labels.get(formula, formula),
                           showarrow=False)

    # 정리 5.10의 증명에서 두 번째 주곡률을 구하기 전의 표기를 쓴다.
    k1, s22 = 1.5, 0.58
    axis((-1.52, 0), (1.80, 0))
    axis((0, -0.78), (0, 2.30))
    for end in (-1, 1):
        guide((end, 0), (end, k1))
    guide((-1, k1), (1, k1))

    # x = cos θ의 범위는 [-1, 1]이다. 양 끝은 책처럼 조금 연장한다.
    for left, right in ((-1.11, -1), (-1, 1), (1, 1.11)):
        x = np.linspace(left, right, 201)
        line(x, s22 + (k1-s22)*x**2, "#00C8D2", 5)

    text((-1, -0.17), "-1")
    text((-0.13, -0.17), "0")
    text((1, -0.17), "1")
    text((1.57, -0.18), r"\cos\theta")
    text((-0.42, 2.16), r"\kappa_n(\theta)")
    text((0.22, k1-0.17), r"\kappa_1")
    text((0.27, s22-0.16), "S_{22}")

    fig.update_layout(width=880, height=800, showlegend=False, template="plotly_white",
                      font=dict(family="Times New Roman", size=50, color="#202020"),
                      margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False, range=[-1.785, 2.065])
    fig.update_yaxes(visible=False, range=[-0.99, 2.51], scaleanchor="x")
    return fig


def figure_5_10():
    """그림 5.10. 타원점, 쌍곡점, 포물점의 주방향."""
    d = Drawing("", ("", "", ""))

    def sheet(panel, points):
        d.surface(points, panel, opacity=0.77, color="#91FFFF" if panel != 2 else "#CAFFFF")

    def line(panel, points, dashed=False):
        d.curve(points, panel, dash="dash" if dashed else None)

    def dot(panel, point):
        d.point(point, panel=panel)

    def label(panel, point, formula, dx=0, dy=0):
        scene = d.fig.layout[("scene", "scene2", "scene3")[panel-1]]
        text = formula.replace(r"\mathbf{", "").replace("}", "").replace(r"\pi", "π")
        text = text.replace("_1", "₁").replace("_2", "₂")
        scene.annotations += (dict(x=point[0], y=point[1], z=point[2], text=text,
                                   showarrow=False, xshift=dx/3, yshift=dy/3, font=dict(size=20)),)

    def arrow(panel, start, vector, formula, dx, dy):
        d.arrow(start, vector, panel=panel)
        if formula:
            label(panel, start+vector, formula, dx, dy)
    p = np.zeros(3)
    ex, ey, ez = np.eye(3)
    t = np.linspace(-1, 1, 161)

    # 위쪽 법선을 택하면 타원체의 꼭대기에서는 두 주곡률이 모두 음수다.
    angle, latitude = grid((0, TAU), (0, np.pi/2), 161)
    def cap(a, b):
        return xyz(np.cos(a)*np.cos(b), 1.12*np.sin(a)*np.cos(b), np.sin(b)-1)

    sheet(1, cap(angle, latitude))
    for sign in (-1, 1):
        line(1, cap(sign*np.pi*(t+1)/2, 0), sign > 0)
    for angle in (0, np.pi/2):
        for sign in (-1, 1):
            line(1, cap(angle if sign > 0 else angle+np.pi, (t+1)*np.pi/4),
                 angle > 0 and sign > 0)
    label(1, (0.80, -0.58, -0.83), "M", 0, -14)

    # 안장곡면과 포물기둥은 y축 방향으로 위로 휜다.
    x, y = grid(n=161)
    for panel, a, b in ((2, -0.16, 0.34), (3, 0., 0.94)):
        width = 0.63 - 0.40*np.cos(np.pi*x) if panel == 2 else 1
        v = np.where(y < 0, 0.83*y, y*width) if panel == 2 else y
        patch = xyz(x, v, a*x*x+b*v*v)
        sheet(panel, patch)
        for edge in (patch[-1], patch[:, 0], patch[:, -1]):
            line(panel, edge)
        if panel == 3:
            for section in (patch[0], patch[len(t)//2]):
                line(panel, section[:81])
                line(panel, section[80:113], True)
                line(panel, section[112:])
        else:
            line(panel, patch[0])
            line(panel, patch[len(t)//2])
        if panel == 3:
            line(panel, xyz(t, 0, 0))
    label(2, (-0.72, 0.36, -0.039), "M", 0, 0)

    for panel, direction in enumerate((-ey, ey, -ey), 1):
        dot(panel, p)
        label(panel, p, r"\mathbf{p}", 43, 45 if panel == 1 else -42)
        arrow(panel, p, (0.52 if panel == 1 else 0.76)*ez,
              r"\mathbf{U}(\mathbf{p})", (-75, 85, 0)[panel-1], 34 if panel == 3 else -15)
        arrow(panel, p, (0.73 if panel == 2 else 0.84)*direction, r"\mathbf{e}_1",
              46 if panel == 2 else -49, 38 if panel == 2 else -15)
        arrow(panel, p, 0.53*ex, r"\mathbf{e}_2", 44, -40 if panel == 3 else 0)

    d.fig.update_layout(width=1450, height=1020, margin=dict(l=0, r=0, t=0, b=0))
    centers = (0.25, 0.75, 0.50)
    for i, (center, slope) in enumerate(zip(centers, (0.30, 0.47, 0.38))):
        bottom = 0.52 if i < 2 else 0.04
        scene = d.fig.layout[("scene", "scene2", "scene3")[i]]
        scene.domain = dict(x=[center-0.24, center+0.24], y=[bottom, bottom+0.46])
        scene.camera = dict(eye=dict(x=(0.25, 0.72, 0.86)[i], y=-1.6, z=1.6*slope),
                            projection=dict(type="orthographic"))
        scene.aspectmode = "data"
        d.fig.add_annotation(x=center, y=bottom, xref="paper", yref="paper", text=f"({i+1})",
                             showarrow=False, font=dict(size=22))
        for j, sign in enumerate((("<", "<"), (">", "<"), (">", "="))[i]):
            d.fig.add_annotation(x=center+0.155, y=bottom+0.40-0.05*j, xref="paper", yref="paper",
                                 text=f"κ{'₁₂'[j]}(p) {sign} 0", showarrow=False, font=dict(size=23))
    return d.fig


def figure_5_11():
    """그림 5.11. 일정한 각으로 만나는 곡면과 평면의 교선."""
    d = Drawing("")

    def sheet(points):
        d.surface(points, opacity=1, values=-points[..., 0],
                  colorscale=[[0, "#51FFFF"], [1, "#FFFFFF"]])

    def line(points, dashed=False):
        d.curve(points, dash="dash" if dashed else None)

    def text(point, formula, dx=0, dy=0):
        labels = {r"\alpha": "α", r"\pi": "π", r"\mathbf{U}": "U", r"\mathbf{V}": "V"}
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=labels.get(formula, formula), showarrow=False, xshift=dx/2.7, yshift=dy/2.7,
            font=dict(size=28, family="Times New Roman")),)

    def marker(tip, tangent):
        d.add(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[tangent[0]], v=[tangent[1]], w=[0],
                      anchor="tip", sizemode="absolute", sizeref=0.19, showscale=False,
                      colorscale=[[0, "#202020"], [1, "#202020"]], hoverinfo="skip"), 1)

    def arrow(p, vector, label, dx, dy):
        d.arrow(p, vector)
        text(p+vector, label, dx, dy)

    # 평면 z=0 위의 교선과 그에 수직인 평면 내 단위벡터
    def alpha(t):
        return xyz(2.25*t, -2.55*t + 0.55*t*t, 0)

    def transverse(t):
        n = xyz(2.55-1.10*t, 2.25, 0)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    V = np.array([0., 0., 1.])
    angle = np.deg2rad(26)

    def normal(t):
        return np.cos(angle)*V - np.sin(angle)*transverse(t)

    # 교선에서 출발하는 이차 베지에 곡선의 첫 접선으로 교각을 정한다.
    def surface(t, s):
        start = alpha(t)
        control = start + np.asarray(1.15-0.84*t)[..., None]*(transverse(t) + np.tan(angle)*V)
        end = xyz(1.65+0.08*(1-np.exp(-5*t))+0.98*t, 0.43-1.64*(1-(1-t)**5), 1.54)
        w = np.asarray(s)[..., None]
        return (1-w)**2*start + 2*w*(1-w)*control + w**2*end

    t, s = grid((0, 1), (0, 1), 151)
    left = xyz(-1.36 + 0.95*t, -2.85*t, 0)
    plane = (1-s[..., None])*alpha(t) + s[..., None]*left
    patch = surface(t, s)
    for piece in (plane, patch):
        sheet(piece)
        for edge in (piece[0], piece[-1], piece[:, -1]):
            line(edge)
    line(patch[:, 0])
    text(plane[12, 138], r"\pi")
    text(surface(0.81, 0.64), "M")
    text(alpha(0.66), r"\alpha", -30, -52)

    for t0 in (0., 0.37):
        p = alpha(t0)
        arrow(p, normal(t0), r"\mathbf{U}", -56, -23)
        arrow(p, V, r"\mathbf{V}", 53, 16)
        a = np.linspace(0, angle, 61)[:, None]
        line(p + 0.21*(np.cos(a)*V - np.sin(a)*transverse(t0)))

    # 교선 위의 화살촉은 매개변수가 증가하는 방향을 가리킨다.
    tip = alpha(0.55)
    tangent = alpha(0.551)-alpha(0.549)
    tangent /= np.linalg.norm(tangent)
    marker(tip, tangent)

    d.fig.update_layout(width=1060, height=740, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.52, y=2.04, z=0.96), camera=dict(eye=dict(x=0, y=-1.6, z=1.2),
                        projection=dict(type="orthographic")))
    return d.fig


def figure_5_12():
    """그림 5.12. 평면, 구면, 원주면의 측지선."""
    d = Drawing("", ("(1)", "(2)", "(3)"))

    def sheet(panel, points):
        d.surface(points, panel, opacity=0.62, color="#8CFFFF")

    def line(panel, points):
        d.curve(points, panel)

    def dot(panel, point):
        d.point(point, panel=panel)

    def label(panel, point, formula, dx=0, dy=0):
        text = {r"\pi": "π", r"\alpha": "α", r"\beta": "β"}[formula]
        scene = d.fig.layout[("scene", "scene2", "scene3")[panel-1]]
        scene.annotations += (dict(x=point[0], y=point[1], z=point[2], text=text,
                                   showarrow=False, xshift=dx/3, yshift=dy/3, font=dict(size=22)),)

    def path(panel, points, arrows=()):
        # HTML에서는 처음 열었을 때의 시점을 기준으로 숨은선을 정한다.
        front = -points[:, 1] + (0.32*points[:, 2] if panel == 2 else 0) >= -1e-9
        cuts = np.flatnonzero(np.diff(front)) + 1
        for part in np.split(np.arange(len(points)), cuts):
            if len(part) > 1:
                d.curve(points[part[0]:part[-1]+2], panel, dash=None if front[part[0]] else "dash")
        for fraction in arrows:
            i = round(fraction*(len(points)-1))
            tip = points[i]
            v = unit(points[i+1]-points[i-1])
            d.add(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[v[0]], v=[v[1]], w=[v[2]],
                          anchor="tip", sizemode="absolute", sizeref=0.19, showscale=False,
                          colorscale=[[0, "#202020"], [1, "#202020"]], hoverinfo="skip"), panel)

    # 평면에서는 직선이 측지선이다.
    x, y = grid((-1, 1), (-1, 1), 11)
    plane = xyz(x+0.33*y, y, 0)
    sheet(1, plane)
    for edge in (plane[0], plane[-1], plane[:, 0], plane[:, -1]):
        line(1, edge)
    line(1, [(-0.89, -0.60, 0), (0.65, 0.54, 0)])
    label(1, (0.15, 0.04, 0), r"\alpha", 0, -35)
    label(1, (-0.54, 0.82, 0), r"\pi")

    # 두 원의 평면은 모두 구의 중심을 지난다.
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 121)
    sheet(2, sphere(u, v))
    dot(2, np.zeros(3))
    t = np.linspace(-np.pi, np.pi, 801)
    equator = xyz(np.cos(t), np.sin(t), 0)
    diagonal = xyz(np.cos(t)/np.sqrt(2), np.sin(t), np.cos(t)/np.sqrt(2))
    path(2, equator, (0.21, 0.33))
    path(2, diagonal, (0.40,))
    label(2, equator[284], r"\alpha", 8, -40)
    label(2, diagonal[305], r"\beta", 60, 23)

    # 원주면을 펼치면 원, 모선, 나선은 모두 직선이 된다.
    h = 1.44
    u, z = grid((0, TAU), (-h, h), 121)
    sheet(3, xyz(np.cos(u), np.sin(u), z))
    line(3, xyz(np.cos(t), np.sin(t), h))
    path(3, xyz(np.cos(t), np.sin(t), -h))
    path(3, equator)
    z = np.linspace(-h, h, 201)
    path(3, xyz(0.29, -np.sqrt(1-0.29**2), z))
    t = np.linspace(-np.pi, 4*np.pi, 2001)
    spiral = xyz(np.cos(t), np.sin(t), h*(2*t-3*np.pi)/(5*np.pi))
    path(3, spiral, (0.09, 0.49, 0.89))
    label(3, spiral[270], r"\alpha", 4, 78)

    d.fig.update_layout(width=1550, height=650, margin=dict(l=0, r=0, t=0, b=45))
    for note in d.fig.layout.annotations:
        note.update(y=0, yanchor="top")
    for panel, slope in enumerate((1., 0.32, 0.34), 1):
        camera = dict(eye=dict(x=0, y=-1.6, z=1.6*slope), projection=dict(type="orthographic"))
        d.fig.update_scenes(camera=camera, aspectmode="data", row=1, col=panel)
    return d.fig


def figure_5_13():
    """그림 5.13. 측면곡선과 x축 둘레의 회전면."""
    d = Drawing("")

    def sheet(points):
        d.surface(points, opacity=0.42, values=points[..., 1],
                  colorscale=[[0, "#51FFFF"], [1, "#FFFFFF"]])

    def line(points, dashed=False):
        d.curve(points, dash="dash" if dashed else None)

    def text(point, formula, dx=0, dy=0):
        labels = {r"\alpha(t)": "α(t)"}
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=labels.get(formula, formula), showarrow=False, xshift=dx/2.7, yshift=dy/2.7,
            font=dict(size=28, family="Times New Roman")),)

    def section(points):
        line(points[:241])
        line(points[240:], True)

    def marker(tip, tangent):
        d.add(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[tangent[0]], v=[tangent[1]], w=[tangent[2]],
                      anchor="tip", sizemode="absolute", sizeref=0.19, showscale=False,
                      colorscale=[[0, "#202020"], [1, "#202020"]], hoverinfo="skip"), 1)

    def arrow(p, vector, label, dx, dy):
        d.arrow(p, vector)
        text(p+vector, label, dx, dy)

    def g(u):
        return 0.80 + 3.55*u

    def h(u):
        return 0.56 + 0.093*(g(u)-2.52)**2

    def revolved(u, v):
        return xyz(g(u), h(u)*np.cos(v), h(u)*np.sin(v))

    u, v = grid((0, 1), (0, 2*np.pi), 181)
    sheet(revolved(u, v))
    t = np.linspace(0, 1, 301)
    line(revolved(t, 0))
    line(revolved(t, np.pi))
    text(revolved(1, 0), r"\alpha(t)", 133, 2)

    # x축에 수직인 단면은 반지름이 h(u)인 원이다.
    for value in (0.075, 0.49, 0.87):
        section(revolved(value, np.linspace(0, 2*np.pi, 481)))

    origin = np.zeros(3)
    ex, ey, ez = np.eye(3)
    for end, name, dx, dy in ((5.4*ex, "x", -12, -46),
                              (2.24*ey, "y", -44, -14),
                              (5.3*ez, "z", -30, 35)):
        arrow(origin, end, name, dx, dy)
    text(origin, "0", 0, -61)

    def dimension(a, b):
        direction = (b-a)/np.linalg.norm(b-a)
        line(np.array([a, b]))
        marker(a, -direction)
        marker(b, direction)

    # g(u)의 치수선은 회전축과 겹치지 않도록 z축 방향으로 옮긴다.
    u0 = 0.56
    base = g(u0)*ex
    point = revolved(u0, 0)
    dimension(base, point)
    text((base+point)/2, "h(u)", 96, 0)
    text(point, "(g(u),h(u),0)", 0, 115)
    offset = 4.55*ez
    dimension(offset, offset+base)
    line(np.array([base+4.1*ez, base+5.15*ez]))
    text(offset+base/2, "g(u)", 0, -64)

    d.fig.update_layout(width=1250, height=720, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.2, y=1.22, z=2.42), camera=dict(eye=dict(x=0.52, y=0.40, z=1.8), up=dict(x=0, y=1, z=0),
                        projection=dict(type="orthographic")))
    return d.fig


def add_frame(d, p, e1, e2, e3, panel=1, scale=.5):
    for e, label, color in [(e1, "E₁", ACCENT), (e2, "E₂", "#b26472"), (e3, "E₃", "#273a68")]:
        d.arrow(p, scale*np.asarray(e), label, panel, color)


def figure_5_14():
    """그림 5.14. 곡면의 맞춤표구장 (정의 5.12)."""
    d = Drawing("")

    def sheet(points, planar):
        d.surface(points, opacity=1, color="#DFFFFF" if planar else "#87FFFF")
        d.boundary(points)

    def mark(point):
        d.add(go.Scatter3d(x=[point[0]], y=[point[1]], z=[point[2]], mode="markers", hoverinfo="skip",
                           marker=dict(size=5, color="white", line=dict(color="black", width=2))), 1)

    def text(point, formula, dx=0, dy=0):
        labels = {r"\mathrm{E}_1": "E₁", r"\mathrm{E}_2": "E₂", r"\mathrm{E}_3": "E₃",
                  r"T_p(M)": "Tₚ(M)"}
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=labels.get(formula, formula), showarrow=False, xshift=dx/2.8, yshift=dy/2.8,
            font=dict(size=28, family="Times New Roman")),)

    def arrow(p, vector, label, dx, dy):
        d.arrow(p, vector)
        text(p+vector, label, dx, dy)

    def surface(x, y):
        return xyz(x, y, -0.135*x*x - 0.29*y*y + 0.032*x**3)

    x, y = grid((-1.30, 1.66), (-1.27, 1.42), 161)
    patch = surface(x, y)
    sheet(patch, False)

    # 원점에서 높이 함수의 두 편미분이 모두 0이므로 접평면은 z=0이다.
    p = surface(0., 0.)
    x, y = grid((-0.78, 1.27), (-1.25, 0.62), 21)
    plane = xyz(x, y, 0)
    sheet(plane, True)

    # E₁과 E₂의 순서를 따라 오른손 법칙으로 E₃를 정한다.
    e1 = np.array([0., -1., 0.])
    e2 = np.array([1., 0., 0.])
    e3 = np.cross(e1, e2)
    arrow(p, e1, r"\mathrm{E}_1", -65, 34)
    arrow(p, e2, r"\mathrm{E}_2", -36, -63)
    arrow(p, e3, r"\mathrm{E}_3", 66, -27)
    mark(p)
    text(plane[-1, -1], r"T_p(M)", 72, 86)
    text(surface(-1.03, -1.00), "M")

    d.fig.update_layout(width=1050, height=740, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.95, y=1.92, z=1.72),
                        camera=dict(eye=dict(x=0.47, y=-1.6, z=0.93),
                                    projection=dict(type="orthographic")))
    return d.fig


def figure_5_15():
    """그림 5.15. 원주면과 두 극점을 제외한 구면의 맞춤표구장."""
    d = Drawing("", ("(1)", "(2)"))

    def sheet(panel, points):
        d.surface(points, panel, opacity=0.52, color="#CEFFFF")

    def line(panel, points):
        d.curve(points, panel, width=2)

    def sides(radius):
        for x in (-radius, radius):
            line(1, xyz(x, 0, np.array([-1.25, 1.19])))

    def dot(panel, point):
        d.point(point, panel=panel)

    def dashed(panel, start, end):
        d.curve([start, end], panel, dash="dash", width=2)

    def guide(panel, points):
        front = -points[:, 1] + (0.26*points[:, 2] if panel == 2 else 0) >= -1e-9
        for part in np.split(np.arange(len(points)), np.flatnonzero(np.diff(front))+1):
            if len(part) > 1 and (panel == 1 or front[part[0]]):
                d.curve(points[part[0]:part[-1]+2], panel, width=2,
                        dash=None if front[part[0]] else "dash")

    def label(panel, point, formula):
        scene = d.fig.layout["scene" if panel == 1 else "scene2"]
        scene.annotations += (dict(x=point[0], y=point[1], z=point[2], showarrow=False,
                                   text="Σ" if panel == 2 else "M", font=dict(size=22)),)

    def frame(panel, p, vectors):
        for i, vector in enumerate(vectors):
            d.arrow(p, vector, ("E₁", "E₂", "E₃")[i], panel, color="#00CBD5")
            note = d.fig.layout["scene" if panel == 1 else "scene2"].annotations[-1]
            note.update(font=dict(size=22, color="#202020"), yshift=14 if vector[2]>0 else 0)

    t = np.linspace(0, TAU, 601)
    axis = np.array([0., 0., 1.])
    origin = np.zeros(3)

    # 원주면에서는 E₁이 모선 방향이고 E₂가 원둘레 방향이다.
    radius = 0.74
    a = -1.08
    n = np.array([np.cos(a), np.sin(a), 0.])
    p = radius*n
    for z in (-0.96, 0, 0.90):
        guide(1, xyz(radius*np.cos(t), radius*np.sin(t), z))
    for x in (-p[0], p[0]):
        line(1, xyz(x, p[1], np.array([-1.08, 1.36])))
    sides(radius)
    dashed(1, origin, p)
    label(1, (-0.51, -0.49, -0.36), "M")
    frame(1, p, (axis, np.cross(axis, n), n))

    # 구면에서는 위도선의 접벡터를 정규화한다. 두 극점에서는 이 벡터가 0이다.
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 141)
    sheet(2, sphere(u, v))
    longitude, latitude = -1.08, 0.88
    p = sphere(longitude, latitude)
    e1 = np.cross(axis, p)
    e1 /= np.linalg.norm(e1)
    guide(2, sphere(t, 0))
    guide(2, sphere(t, latitude))
    guide(2, sphere(longitude, np.linspace(-np.pi/2, np.pi/2, 401)))
    for point in (origin, axis, -axis):
        dot(2, point)
    dashed(2, origin, p)
    label(2, sphere(-1.68, -0.26), r"\Sigma")
    frame(2, p, (e1, np.cross(p, e1), p))

    for trace in d.fig.data:
        if trace.type == "surface":
            trace.lighting.update(ambient=1, diffuse=0.18)
    d.fig.update_layout(width=1250, height=650, margin=dict(l=8, r=8, t=12, b=50))
    for note in d.fig.layout.annotations:
        note.update(y=0, yanchor="top")
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.12, y=1.34, z=1.44), camera=dict(eye=dict(x=0, y=-1.7, z=0.442),
                        projection=dict(type="orthographic")))
    d.fig.layout.scene2.aspectratio = dict(x=1.29, y=1.10, z=1.47)
    return d.fig
