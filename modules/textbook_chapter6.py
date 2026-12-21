"""제6장의 대역적 곡면기하 및 Gauss–Bonnet 그림."""
import numpy as np
import plotly.graph_objects as go
from scipy.spatial import Delaunay
from scipy.integrate import solve_bvp
from modules.figure_plotly import Drawing, TAU, ACCENT, grid, xyz, unit, sphere, torus, graph


def figure_6_1():
    """그림 6.1. 모양연산자가 0인 연결곡면."""
    from scipy.interpolate import CubicSpline

    d = Drawing("")

    def line(points, color="#202020", width=3.2):
        d.curve(points, color=color, width=width/1.5)

    def dot(point):
        d.point(point)

    def arrow(point, direction):
        d.arrow(point, direction)

    def text(point, formula, dx=0, dy=0):
        label = formula.replace(r"\alpha", "α").replace(r"\mathbf{p}", "𝐩").replace(r"\mathbf{q}", "𝐪")
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=label, showarrow=False, xshift=dx/2.4, yshift=dy/2.4,
            font=dict(size=28, family="Times New Roman", color="#202020")),)

    # 평면 위에서 p와 q를 잇는 곡선은 자유롭게 고를 수 있다.
    knots = np.array([
        [-0.76, -1.07], [-0.95, -0.52], [-0.90, -0.15],
        [-0.66, 0.04], [-0.28, -0.08], [0.00, -0.36],
        [0.66, -0.92], [1.10, -1.10], [1.34, -0.83],
        [1.32, -0.30], [1.17, 0.25],
    ])
    spline = CubicSpline(np.linspace(0, 1, len(knots)), knots)

    def alpha(t):
        x, y = spline(t).T
        return xyz(x, y, 0)

    boundary = np.array([[-2.88, -2, 0], [2.88, -2, 0], [2.88, 2, 0],
                         [-2.88, 2, 0], [-2.88, -2, 0]])
    line(boundary)
    line(alpha(np.linspace(0, 1, 401)), "#00C8D2", 6)

    # S=0이므로 곡선을 따라가도 단위법선은 변하지 않는다.
    normal = np.array([0., 0., 1.])
    for t in (0., 0.30, 0.50, 0.60, 1.):
        arrow(alpha(t), normal)
    p, q = alpha(0.), alpha(1.)
    dot(p)
    dot(q)
    text(p, r"\mathbf{p}=\alpha(0)", 50, -64)
    text(q, r"\mathbf{q}=\alpha(1)", 162, 31)
    text(alpha(0.84), r"\alpha(t)", 94, -49)
    text((2.48, -1.74, 0), "M")

    d.fig.update_layout(width=1200, height=650, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.74, y=1.90, z=0.48),
                        camera=dict(eye=dict(x=0.43, y=-1.5, z=1.3), projection=dict(type="orthographic")))
    return d.fig


def figure_6_2():
    """그림 6.2. 콤팩트 곡면을 감싸는 구와 접점 m."""
    d = Drawing("")

    def line(points, dashed=False):
        d.curve(points, dash="dash" if dashed else None, width=2.5)

    def surfaces(ball, inner):
        d.surface(ball, opacity=0.28, color="#82FFFF")
        d.surface(inner, opacity=0.72, color="#44E8EC")
        t = np.linspace(0, TAU, 401)
        line(np.cos(t)[:, None]*right + np.sin(t)[:, None]*up)
        line(compact(np.cos(t), np.sin(t), np.zeros_like(t)))

    def equator(points):
        front = points @ eye >= 0
        for part in np.split(np.arange(len(points)), np.flatnonzero(np.diff(front))+1):
            line(points[part[0]:part[-1]+2], not front[part[0]])

    def text(point, label, dx=0, dy=0):
        d.fig.layout.scene.annotations += (dict(x=point[0], y=point[1], z=point[2],
            text=label.replace("^2", "²"), showarrow=False, xshift=dx/2.6, yshift=dy/2.6,
            font=dict(size=24, family="Times New Roman", color="#202020")),)

    def arrow(start, vector, name, dx, dy):
        d.arrow(start, vector)
        text(start+vector, name, dx, dy)

    # 원점에서 가장 먼 점 m을 구의 오른쪽 아래에 둔다.
    eye = np.array([0.88, 0.40, 0.30])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    m = np.cos(0.47)*right - np.sin(0.47)*up
    tangent = np.cross(eye, m)

    # 단위구를 변형하되 x=1인 점은 고정하고 나머지는 구 안으로 옮긴다.
    def compact(x, y, z):
        d = 0.54 + 0.46*x - 0.15*y*y + 0.13*(1-x)*np.exp(-6*y*y)
        return np.stack((d, 0.76*y, 0.32*z), axis=-1) @ np.array([m, tangent, eye])

    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 161)
    ball = sphere(u, v)
    inner = compact(*np.moveaxis(ball, -1, 0))
    surfaces(ball, inner)
    t = np.linspace(0, TAU, 601)
    equator(sphere(t, 0))
    origin = np.zeros(3)
    for axis, length, name, dx, dy in (
        (0, 4.25, "x", -34, 28), (1, 2.23, "y", -36, -56), (2, 1.88, "z", -42, -6)
    ):
        direction = np.eye(3)[axis]
        cut = 1/np.sqrt(1-eye[axis]**2)
        line(np.linspace(origin, cut*direction, 121), True)
        arrow(cut*direction, (length-cut)*direction, name, dx, dy)
    line(np.linspace(origin, m, 101), True)
    text(origin, "0", 0, -47)
    text(m, "m", 65, -24)
    text(0.58*m, "r", 0, -52)
    text(-0.36*right+0.69*up, "S^2(r)")
    text(0.20*right-0.61*up, "M")

    d.fig.update_layout(width=960, height=760, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.60, y=1.62, z=1.43), camera=dict(eye=dict(zip("xyz", 1.7*eye)),
                        projection=dict(type="orthographic")))
    return d.fig


def figure_6_3():
    """그림 6.3. 조르당호와 닫힌 단순 조르당호."""
    from plotly.subplots import make_subplots
    from scipy.interpolate import CubicSpline

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0)

    def line(panel, points):
        fig.add_scatter(x=points[:, 0], y=points[:, 1], mode="lines",
                        line=dict(color="#00C8D2", width=2.5, simplify=False), row=1, col=panel)

    def dot(panel, point):
        fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers",
                        marker=dict(size=16, color="black"), row=1, col=panel)

    def label(panel, position, number):
        fig.add_annotation(x=position[0], y=position[1], text=f"<i>C</i><sub>{number}</sub>",
                           showarrow=False, row=1, col=panel)

    # 각 행은 3차 베지에 곡선의 시작점, 두 조절점, 끝점이다.
    open_arcs = [
        [(24, 67), (-12, 59), (-42, 46), (-38, 32)],
        None,
        [(41, -23), (34, -30), (12, -47), (-3, -46)],
        [(-3, -46), (2, -61), (12, -68), (25, -63)],
    ]
    closed_arcs = [
        [(9, 61), (-27, 45), (-55, 26), (-64, -2)],
        [(-64, -2), (-48, -2), (-27, 1), (-10, 4)],
        [(-10, 4), (-25, -14), (-36, -37), (-24, -52)],
        [(-24, -52), (0, -52), (26, -36), (31, -11)],
        [(31, -11), (53, -10), (68, 4), (67, 28)],
        [(67, 28), (31, 20), (14, 35), (9, 61)],
    ]
    labels = [
        [(-12, 68), (35, 7), (31, -45), (0, -67)],
        [(-40, 45), (-39, -10), (-18, -23), (7, -55), (63, -9), (31, 39)],
    ]

    # C₂는 자기 교점에서도 끊기지 않는 하나의 정칙호다.
    knots = np.array([(-38, 32), (-27, 22), (-2, 16), (24, 17), (41, 23),
                      (43, 27), (37, 28), (14, 22), (-5, 13), (-14, 2),
                      (-7, -8), (14, -13), (33, -15), (41, -23)])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    loop = CubicSpline(distance/distance[-1], knots)
    t = np.linspace(0, 1, 501)[:, None]
    for panel, arcs in enumerate((open_arcs, closed_arcs), 1):
        for i, controls in enumerate(arcs):
            if controls is None:
                points = loop(t[:, 0])
            else:
                a, b, c, d = np.asarray(controls)
                points = (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t**2*c + t**3*d
            line(panel, points)
            if panel == 2 or i > 0:
                dot(panel, points[0])
            label(panel, labels[panel-1][i], i+1)

    fig.data = tuple(sorted(fig.data, key=lambda trace: trace.mode == "markers"))
    fig.update_layout(width=1440, height=704, showlegend=False, template="plotly_white",
                      font=dict(family="Times New Roman", size=51, color="#202020"),
                      margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False, range=[-90, 90])
    for panel in (1, 2):
        fig.update_yaxes(visible=False, range=[-88, 88], row=1, col=panel,
                         scaleanchor="x" if panel == 1 else "x2")
    return fig


def oriented_patch(d, panel=1):
    u, v = grid(); p = graph(u, v, .18, -.12)
    d.surface(p, panel); d.boundary(p, panel)
    f = lambda u, v: graph(u, v, .18, -.12)
    t = np.linspace(-1, 1, 220)
    paths = [f(t, -1), f(1, t), f(t[::-1], 1), f(-1, t[::-1])]
    for path, name in zip(paths, ["α", "β", "-γ", "-δ"]):
        d.curve(path, panel, ACCENT, 5)
        d.arrow(path[100], path[125]-path[100], name, panel)
    for i, (a, b) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1):
        d.point(f(a, b), f"p{i}", panel)
    return f


def figure_6_4():
    """그림 6.4. 닫힌 사각영역과 2차원 단편의 경계."""
    drawing = Drawing("")

    def sheet(points, shaded=False):
        if shaded:
            drawing.surface(points, opacity=1, color="#58FFFF")
        else:
            drawing.surface(points+[0, 0, 0.002], opacity=1, color="#D6FFFF")

    def line(points, dashed=False):
        drawing.curve(np.asarray(points)+[0, 0, 0.005], dash="dash" if dashed else None, width=2.5)

    def head(tip, tangent):
        v = tangent/np.linalg.norm(tangent)
        drawing.add(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]+0.008], u=[v[0]], v=[v[1]], w=[v[2]],
                      anchor="tip", sizemode="absolute", sizeref=0.2, showscale=False,
                      colorscale=[[0, "#101010"], [1, "#101010"]], hoverinfo="skip"), 1)

    def label(position, formula):
        names = {r"\alpha":"α", r"\beta":"β", r"-\gamma":"−γ", r"-\delta":"−δ", r"\mathbf{x}":"𝐱"}
        drawing.fig.layout.scene.annotations += (dict(x=position[0], y=position[1], z=position[2],
            text=names.get(formula, formula), showarrow=False,
            font=dict(size=26, family="Times New Roman", color="#111111")),)

    a, b, c, d = 0.38, 1.88, 0.37, 1.32
    def uv(u, v):
        return xyz(u-3.77, v-1, 0)

    def surface(x, y):
        return xyz(x, y, 0.5 - 0.19*(x-2.25)**2 - 0.32*y*y)

    def mapping(u, v):
        s = 2*(u-a)/(b-a)-1
        t = 2*(v-c)/(d-c)-1
        x = 2.16 + 0.19*t + s*(0.74-0.17*(1-t*t))
        y = 0.24 + 0.56*t - (0.05+0.21*t)*(1-s*s)
        return surface(x, y)

    # 매개변수 영역에서는 네 변을 모두 u 또는 v가 증가하는 쪽으로 따른다.
    u, v = np.meshgrid(np.linspace(a, b, 101), np.linspace(c, d, 101), indexing="ij")
    rectangle = uv(u, v)
    sheet(rectangle)
    for start, end in ((uv(-0.40, 0), uv(2.43, 0)), (uv(0, -0.45), uv(0, 2.02))):
        line([start, end])
        head(end, end-start)
    for value, name in ((a, "a"), (b, "b")):
        line([uv(value, -0.05), uv(value, 0.05)])
        label(uv(value, -0.23), name)
    for value, name in ((c, "c"), (d, "d")):
        line([uv(-0.05, value), uv(0.05, value)])
        label(uv(-0.19, value), name)
    label(uv(2.36, -0.17), "u")
    label(uv(-0.16, 1.92), "v")
    label(uv(0.53, 1.16), "R")

    t = np.linspace(0, 1, 161)
    arrow = xyz(-1.25+1.5*t, -0.04+0.9*t-0.61*t*t, 0)
    line(arrow)
    head(arrow[-1], arrow[-1]-arrow[-2])
    label(arrow[66]+[0, 0.18, 0], r"\mathbf{x}")

    s, t = np.meshgrid(np.linspace(-1, 1, 161), np.linspace(-1, 1, 161), indexing="ij")
    x = 2.18+1.46*s+0.54*t+0.24*s*t-0.20*(1-t*t)
    y = -0.25+0.86*t+(0.52+0.22*t)*(1-s*s)+0.22*(1-t*t)
    patch = surface(x, y)
    sheet(patch, shaded=True)
    for i, edge in enumerate((patch[0], patch[:, -1], patch[-1], patch[:, 0])):
        line(edge, dashed=i >= 2)

    # 곡면에서는 α, β, -γ, -δ 순으로 돌아 출발점으로 되돌아온다.
    image = mapping(u, v)
    sheet(image)
    for region, oriented in ((rectangle, False), (image, True)):
        edges = [region[:, 0], region[-1], region[:, -1], region[0]]
        for i, edge in enumerate(edges):
            if oriented and i >= 2:
                edge = edge[::-1]
            line(edge)
            head(edge[54], edge[55]-edge[53])
    for point, name in [((2.06, -0.36), r"\alpha"), ((2.97, 0.22), r"\beta"),
                        ((2.47, 0.88), r"-\gamma"), ((1.87, 0.21), r"-\delta")]:
        label(surface(*point), name)

    for trace in drawing.fig.data:
        if trace.type == "surface":
            trace.lighting.update(ambient=1, diffuse=0.16, specular=0)
    drawing.fig.update_layout(width=1500, height=610, margin=dict(l=0, r=0, t=0, b=0))
    drawing.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=3.9, y=1.29, z=0.43),
                        camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0),
                                    projection=dict(type="orthographic")))
    return drawing.fig


def angle_arc(d, p, incoming, outgoing, panel=1):
    """접평면에서 들어오는/나가는 접선 사이의 부호 있는 회전각."""
    a, b = unit(incoming), unit(outgoing)
    angle = np.arccos(np.clip(np.dot(a, b), -1, 1))
    ortho = unit(b-np.dot(a, b)*a)
    t = np.linspace(0, angle, 80)
    d.curve(p+.25*(np.cos(t)[:, None]*a+np.sin(t)[:, None]*ortho), panel, "#b26472", 4)


def figure_6_5():
    """그림 6.5. 2차원 단편의 내각과 외각."""
    from scipy.interpolate import CubicSpline

    drawing = Drawing("")

    def sheet(points):
        drawing.surface(points, opacity=0.93, color="#CCFFFF")
        drawing.fig.data[-1].lighting.update(ambient=1, diffuse=0.1, specular=0)

    def line(points):
        drawing.curve(points+[0, 0, 0.01], width=2)

    def head(tip, tangent):
        v = tangent/np.linalg.norm(tangent)
        drawing.add(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]+0.015],
                            u=[v[0]], v=[v[1]], w=[v[2]], anchor="tip",
                            sizemode="absolute", sizeref=0.18, showscale=False,
                            colorscale=[[0, "#101010"], [1, "#101010"]], hoverinfo="skip"), 1)

    def label(position, name, index=None):
        text = f"{name}<sub>{index}</sub>" if index else "𝐱(R)"
        drawing.fig.layout.scene.annotations += (dict(x=position[0], y=position[1], z=position[2],
            text=text, showarrow=False, font=dict(size=25, family="Times New Roman", color="#101010")),)

    # p₁에서 출발해 경계를 반시계 방향으로 돈다.
    corners = np.array([[-2.46, -1.32], [2.06, -1.10], [2.44, 1.28], [-1.86, 1.08]])
    controls = [
        [(-1.48, -1.52), (-0.54, -1.05), (0.34, -0.71), (1.35, -0.83)],
        [(2.25, -0.62), (2.40, 0.02), (2.48, 0.71)],
        [(1.40, 1.42), (0.04, 1.45), (-1.09, 1.34)],
        [(-1.62, 0.46), (-1.65, -0.13), (-2.26, -0.81)],
    ]
    # 끝점에서의 접선이 각 꼭짓점의 회전각을 결정한다.
    slopes = [
        ((4.7, -1.9), (3.6, -1.8)),
        ((1.1, 2.0), (-0.42, 2.4)),
        ((-4.0, 1.2), (-3.9, -1.9)),
        ((1.1, -2.5), (-0.38, -2.4)),
    ]
    edges = []
    for j, middle in enumerate(controls):
        nodes = np.vstack((corners[j], middle, corners[(j+1) % 4]))
        start, end = slopes[j]
        edges.append(CubicSpline(np.linspace(0, 1, len(nodes)), nodes,
                                 bc_type=((1, start), (1, end))))

    def lift(xy):
        x, y = np.moveaxis(xy, -1, 0)
        return xyz(x, y, 0.045*x*x - 0.075*y*y)

    def tangent(edge, t):
        x, y = edge(t)
        dx, dy = edge(t, 1)
        v = np.array([dx, dy, 0.09*x*dx - 0.15*y*dy])
        return v/np.linalg.norm(v)

    # 네 경계 곡선을 보간할 때 모서리에서 두 번 더한 부분을 뺀다.
    t = np.linspace(0, 1, 201)
    u, v = t[:, None, None], t[None, :, None]
    bottom, right, top, left = edges
    sides = (1-v)*bottom(t)[:, None] + v*top(1-t)[:, None]
    sides += (1-u)*left(1-t)[None, :] + u*right(t)[None, :]
    a, b, c, d = corners
    bilinear = (1-v)*((1-u)*a+u*b) + v*((1-u)*d+u*c)
    patch = lift(sides-bilinear)
    sheet(patch)

    offsets = [(-0.23, 0.10), (-0.06, -0.28), (0.26, 0.03), (-0.22, 0.13)]
    for j, edge in enumerate(edges):
        line(lift(edge(t)))
        head(lift(edge(0.48)), tangent(edge, 0.48))
        p = lift(corners[j])
        incoming = tangent(edges[j-1], 1)
        outgoing = tangent(edge, 0)
        line(np.array([p-0.55*incoming, p+0.44*incoming]))
        line(np.array([p, p+0.58*outgoing]))
        head(p+0.44*incoming, incoming)
        head(p+0.58*outgoing, outgoing)

        # 외각은 경계의 진행 방향이 바뀐 각이고 내각과 합하면 π이다.
        epsilon = np.arccos(np.clip(incoming @ outgoing, -1, 1))
        across = (outgoing - np.cos(epsilon)*incoming)/np.sin(epsilon)
        def ray(angle):
            return np.cos(angle)*incoming + np.sin(angle)*across

        for start, stop, name, radius in ((0, epsilon, "ε", 0.40),
                                          (epsilon, np.pi, "i", 0.36)):
            angles = np.linspace(start, stop, 51)[:, None]
            line(p+0.18*ray(angles))
            label(p+radius*ray((start+stop)/2), name, j+1)
        label(lift(corners[j]+offsets[j]), "p", j+1)

    angle = np.linspace(2.10, 2*np.pi+0.20, 101)
    turn = lift(np.column_stack((-0.25+0.20*np.cos(angle), 0.24+0.25*np.sin(angle+0.38))))
    line(turn)
    head(turn[-1], turn[-1]-turn[-2])
    label(lift(np.array([0.21, 0.55])), "x(R)")

    drawing.fig.update_layout(width=1080, height=720, margin=dict(l=0, r=0, t=0, b=0))
    drawing.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.55, y=1.65, z=0.24),
                        camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0),
                                    projection=dict(type="orthographic")))
    return drawing.fig


def figure_6_6():
    """그림 6.6. 곡면의 직사각형분할."""
    drawing = Drawing("")

    def draw(points):
        drawing.curve(points, color="#00D4DE", width=3)

    # 세 줄의 공통 꼭짓점. 각 변은 양쪽 조각에서 같은 좌표를 쓴다.
    a, b, c, d = (-90, 37), (-20, 50), (40, 54), (94, 43)
    e, f, g, h = (-84, -25), (-11, -7), (47, 0), (94, 15)
    i, j, k, l = (-78, -66), (1, -64), (86, -27), (128, -30)

    def edge(start, first, second, end):
        t = np.linspace(0, 1, 101)[:, None]
        x, y = ((1-t)**3*np.array(start) + 3*(1-t)**2*t*np.array(first)
                + 3*(1-t)*t**2*np.array(second) + t**3*np.array(end)).T
        x, y = x/50, y/50
        return np.column_stack((x, y, 0.08*x*y - 0.06*x*x))

    rows = [
        [edge(a, (-63, 34), (-30, 38), b),
         edge(b, (2, 47), (26, 48), c),
         edge(c, (59, 46), (77, 42), d)],
        [edge(e, (-57, -24), (-17, -16), f),
         edge(f, (14, -10), (39, -6), g),
         edge(g, (61, 8), (79, 13), h)],
        [edge(i, (-38, -46), (-47, -48), j),
         edge(j, (35, -80), (54, -32), k),
         edge(k, (102, -26), (115, -28), l)],
    ]
    columns = [
        [edge(a, (-97, 15), (-99, -10), e), edge(e, (-84, -39), (-82, -54), i)],
        [edge(b, (-12, 35), (-6, 6), f), edge(f, (-3, -29), (1, -47), j)],
        [edge(c, (38, 31), (37, 11), g), edge(g, (63, -7), (80, -16), k)],
        [edge(d, (96, 32), (97, 22), h), edge(h, (119, 8), (125, -6), l)],
    ]

    # 그림 바깥으로 분할이 이어지는 부분은 변의 일부만 그린다.
    extensions = [
        edge((-118, 78), (-115, 65), (-103, 45), a),
        edge((-150, -1), (-132, 2), (-97, 21), a),
        edge((-40, 87), (-30, 80), (-22, 64), b),
        edge((48, 90), (44, 75), (42, 66), c),
        edge((87, 71), (90, 60), (92, 53), d),
        edge(d, (98, 42), (102, 43), (106, 44)),
        edge((-137, -43), (-123, -34), (-103, -28), e),
        edge(h, (107, 17), (119, 16), (128, 11)),
        edge((-122, -84), (-107, -81), (-90, -72), i),
        edge(i, (-74, -76), (-67, -87), (-58, -91)),
        edge(j, (1, -71), (0, -76), (-2, -81)),
        edge(k, (90, -36), (90, -51), (83, -58)),
        edge(l, (112, -41), (126, -55), (147, -59)),
        edge(l, (137, -31), (145, -34), (149, -37)),
    ]
    for group in rows + columns + [extensions]:
        for points in group:
            draw(points)

    drawing.fig.update_layout(width=1080, height=702, margin=dict(l=0, r=0, t=0, b=0))
    drawing.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=2.38, y=1.44, z=0.42),
                              camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0),
                                          projection=dict(type="orthographic")))
    return drawing.fig


def figure_6_7():
    """그림 6.7. 육면체와 삼각기둥에서 얻은 구면의 두 분할."""
    d = Drawing("")

    def edge(points, dashed=False):
        d.curve(points, dash="dash" if dashed else None, width=2)

    def arrow(start, end):
        d.arrow([start, 0, 0], [end-start, 0, 0])

    def globe(center, index):
        u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 81)
        d.surface(center+sphere(u, v), opacity=0.42, color="#ACFFFF")
        edge(center+sphere(np.linspace(0, TAU, 321), 0))
        d.fig.layout.scene.annotations += (dict(x=center[0], y=-1.24, z=0,
            text=("𝒟₁", "𝒟₂")[index-1], font=dict(size=24), showarrow=False),)

    def arc(points, center, cyan):
        front = points[:, 2] >= 0
        for part in np.split(np.arange(len(points)), np.flatnonzero(np.diff(front))+1):
            if len(part)>1:
                d.curve(points[part[0]:part[-1]+2], color="#00CBD8" if cyan else "#202020",
                        width=3, dash=None if front[part[0]] else "dash")

    def dot(point, center):
        if point[2] > 0:
            d.point(point)

    # 육면체와 삼각기둥에서 앞면의 네 꼭짓점을 먼저 나열한다.
    cube = np.array([[-4.43, -0.73, 0.4], [-3.17, -0.73, 0.4],
                     [-3.17, -0.08, 0.4], [-4.43, -0.08, 0.4]])
    cube = np.vstack((cube, cube+[0.34, 0.51, -0.8]))
    prism = np.array([[2.85, -0.82, 0.42], [3.98, -0.82, 0.42],
                      [3.98, 0.34, 0.42], [2.85, 0.34, 0.42],
                      [3.62, -0.27, -0.53], [3.62, 0.89, -0.53]])
    for vertices in (cube, prism):
        n = len(vertices)
        for i in range(4):
            edge(vertices[[i, (i+1) % 4]])
            back = 4+i if n == 8 else 4+i//2
            edge(vertices[[i, back]], i == 0 if n == 8 else i < 2)
        if n == 8:
            for i in range(4):
                edge(vertices[[4+i, 4+(i+1) % 4]], i in (0, 3))
        else:
            edge(vertices[[4, 5]], True)

    arrow(-2.73, -2.41)
    arrow(2.70, 2.38)
    t = np.linspace(0, 1, 241)
    latitude = np.arccos(0.435)
    for index, offset in enumerate((-1.22, 1.24), 1):
        center = np.array([offset, 0., 0.])
        globe(center, index)
        angles = np.deg2rad([39, 139, 194, 274] if index == 1 else [45, 130, 245, 292])

        def point(a, b):
            q = sphere(a, b)
            if index == 1:
                # 앞뒤 사각형이 겹치지 않도록 분할 전체를 기울인다.
                c, s = np.cos(0.20), np.sin(0.20)
                q = q @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
                q = q @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
            return center + q

        # 앞면은 위도선 위의 네 호로 나눈다.
        for i, a in enumerate(angles):
            b = angles[i+1] if i < 3 else angles[0]+TAU
            arc(point(a+(b-a)*t, latitude), center, False)
            dot(point(a, latitude), center)
            if index == 1:
                # 육면체는 뒷면도 사각형이다.
                arc(point(a+(b-a)*t, -latitude), center, False)
                dot(point(a, -latitude), center)
                arc(point(a+0.12*np.sin(np.pi*t), latitude*(1-2*t)), center, True)
            else:
                # 삼각기둥에서는 두 변씩 뒤쪽의 한 꼭짓점에서 만난다.
                target = np.pi/2 if i < 2 else 3*np.pi/2
                longitude = a+(target-a)*t**3
                if i >= 2:
                    longitude += np.sign(a-target)*0.52*np.sin(np.pi*t)
                arc(point(longitude, latitude-(2.0 if i < 2 else 2.65)*t), center, True)
        if index == 2:
            for a in (np.pi/2, 3*np.pi/2):
                dot(point(a, latitude-(2.0 if a < np.pi else 2.65)), center)
            arc(point(np.pi/2, (latitude-2)*(1-t)+(2.65-latitude-np.pi)*t), center, True)

    for trace in d.fig.data:
        if trace.type == "surface":
            trace.lighting.update(ambient=1, diffuse=0.15, specular=0)
    d.fig.update_layout(width=1600, height=550, margin=dict(l=0, r=0, t=0, b=0))
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=5.10, y=1.34, z=1.21),
                        camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0),
                                    projection=dict(type="orthographic")))
    return d.fig


def figure_6_8():
    """윤환면의 다각형분할. 꼭짓점 4개, 변 8개, 면 4개로 χ = 0."""
    d = Drawing("")

    tilt = 0.55
    depth = np.sqrt(1 - tilt**2)
    c, s = np.cos(0.15), np.sin(0.15)

    def project(x, y, z):
        h = tilt*y + depth*z
        return xyz(c*x + s*h, -s*x + c*h, tilt*z - depth*y)

    def tube(u, v):
        normal = project(np.cos(u)*np.cos(v), np.sin(u)*np.cos(v), np.sin(v))
        center = project(2*np.cos(u), 2*np.sin(u), 0)
        return center + 0.36*normal, normal

    # 두 주기 방향에서 각각 두 곡선을 택하면 네 교점이 생긴다.
    def partition(t, w):
        u = t + 0.085*np.sin(t)*np.cos(w) + 0.035*np.sin(w)
        v = np.arctan2(tilt, -depth*np.sin(u)) + w
        v -= 0.21*np.sin(t)*(1 - np.cos(w))
        return tube(u, v)

    points, normals = tube(*grid((0, TAU), (0, TAU), 180))
    shade = np.abs(normals[..., 2])**3

    d.surface(points, opacity=0.48, values=shade,
              colorscale=[[0, "#32ffff"], [0.5, "#32ffff"], [1, "#ffffff"]])
    d.fig.update_traces(lighting=dict(ambient=1, diffuse=0, specular=0))

    def edge(path, normal, near=True):
        front = normal[:, 2] >= 0
        for mask, dash in [(front, None), (~front & near, "dash")]:
            ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            for start, stop in ends.reshape(-1, 2):
                if stop - start > 1:
                    d.curve(path[start:stop], color="#111111", width=6, dash=dash)

    def vertex(point):
        d.point(point, color="#111111")
        d.fig.data[-1].marker.size = 9

    angles = (np.pi/2 + 0.10, 3*np.pi/2 + 0.01)
    t = np.linspace(0, TAU, 1441)
    near = (np.abs(t - angles[0]) < 0.32) | (np.abs(t - angles[1]) < 0.38)
    edge(*partition(t, 0), near)
    edge(*partition(t, np.pi), near)
    for a in angles:
        edge(*partition(a, t))
        for w in (0, np.pi):
            vertex(partition(a, w)[0])

    d.text((-1.8, -1.48, 0), "𝑇")
    d.fig.data[-1].textfont.update(size=46, color="black")
    d.fig.update_layout(width=1000, height=740, margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(aspectmode="manual", aspectratio=dict(x=2.28,y=1.48,z=2.02),
                   camera=dict(eye=dict(x=0,y=0,z=2), up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return d.fig


def handle_mesh(genus=2):
    """구멍 genus개인 평면 영역의 double. 반환값의 χ=2-2genus를 검증한다.

    Delaunay 평면 삼각분할의 실제 경계 정점을 공유하여 위/아래 면을 붙인다.
    모든 모서리가 정확히 두 삼각형에 속하는 닫힌 연결 메시이다.
    """
    a, b = 1.25*genus+.3, 1.25
    centers = np.linspace(-1.25*(genus-1), 1.25*(genus-1), genus)
    radius = .62
    t = np.linspace(0, TAU, 160, endpoint=False)
    boundary = [np.c_[a*np.cos(t), b*np.sin(t)]]
    for c in centers: boundary.append(np.c_[c+radius*np.cos(t), radius*np.sin(t)])
    x, y = np.meshgrid(np.linspace(-a, a, 95), np.linspace(-b, b, 43))
    valid = (x/a)**2+(y/b)**2 < .96**2
    for c in centers: valid &= (x-c)**2+y*y > (radius+.045)**2
    points = np.vstack(boundary+[np.c_[x[valid], y[valid]]])
    triangles = Delaunay(points).simplices
    centroids = points[triangles].mean(axis=1)
    keep = np.ones(len(triangles), dtype=bool)
    for c in centers:
        keep &= (centroids[:,0]-c)**2+centroids[:,1]**2 > radius**2
    triangles = triangles[keep]
    # 재사용되는 정점만 유지한다.
    used, inverse = np.unique(triangles, return_inverse=True)
    points = points[used]; triangles = inverse.reshape(-1,3)
    edges = np.sort(np.vstack([triangles[:,[0,1]], triangles[:,[1,2]], triangles[:,[2,0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_ids = np.unique(unique[counts == 1])
    height = 1-(points[:,0]/a)**2-(points[:,1]/b)**2
    for c in centers:
        height = np.minimum(height, ((points[:,0]-c)**2+points[:,1]**2-radius**2)/radius**2)
    height = .65*np.sqrt(np.maximum(height, 0)); height[boundary_ids] = 0
    top = np.c_[points, height]; interior = np.setdiff1d(np.arange(len(points)), boundary_ids)
    bottom_index = np.arange(len(points)); bottom_index[interior] = len(points)+np.arange(len(interior))
    vertices = np.vstack([top, np.c_[points[interior], -height[interior]]])
    faces = np.vstack([triangles, bottom_index[triangles[:,::-1]]])
    # 평면 Delaunay 삼각형의 방향을 맞추고 위아래 면의 법선을 반대로 한다.
    cross = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]])
    first = len(triangles)
    flip = np.r_[cross[:first,2] < 0, cross[first:,2] > 0]
    faces[flip] = faces[flip][:, [0,2,1]]
    edges = np.sort(np.vstack([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    chi = len(vertices)-len(unique)+len(faces)
    if not np.all(counts == 2) or chi != 2-2*genus:
        raise ValueError(f"Invalid genus {genus} mesh: χ={chi}")
    return vertices, faces


def add_handles(d, genus, panel=1):
    vertices, faces = handle_mesh(genus)
    d.add(go.Mesh3d(x=vertices[:,0], y=vertices[:,1], z=vertices[:,2],
        i=faces[:,0], j=faces[:,1], k=faces[:,2], color="#83e5e5",
        flatshading=False, lighting=dict(ambient=.7, diffuse=.75), hoverinfo="skip"), panel)


def figure_6_9():
    """손잡이가 하나인 구면에 윤환면을 붙이면 지표가 2만큼 감소한다."""
    d = Drawing("")

    def surface(points, shade, sphere=False):
        cyan = "#42ffff" if sphere else "#28ffff"
        d.surface(points, opacity=1, values=shade,
                  colorscale=[[0, cyan], [0.5, cyan], [1, "#ffffff"]])
        d.fig.data[-1].update(cmin=-1, cmax=1)
        d.fig.data[-1].lighting.update(ambient=1, diffuse=0, specular=0)

    def line(path, dashed=False):
        path = path.copy()
        path[:, 2] += 0.008
        d.curve(path, color="#111111", width=4, dash="dash" if dashed else None)

    # 손잡이의 두 끝을 지나는 평면에서 중심선을 그린다.
    a = np.array([-0.80, -0.48, 0.36])
    a /= np.linalg.norm(a)
    b = np.cross([0, 0, 1], a)
    b /= np.linalg.norm(b)
    k = np.cross(a, b)
    radius = 0.115
    phi = 0.39
    h = np.sqrt(1 - radius**2)
    w = np.linspace(0, TAU, 129)[None, :]
    t = np.linspace(0, 1, 161)[:, None]
    light = np.array([-0.5, 0.7, 0.51])

    # 두 반구를 각각 구멍 가장자리에서 공통 적도까지 펼친다.
    for sign in (-1, 1):
        axis = np.cos(phi)*a + sign*np.sin(phi)*b
        side = -np.sin(phi)*a + sign*np.cos(phi)*b
        stop = np.arctan2(np.sin(phi), -np.cos(phi)*np.cos(w))
        angle = np.arcsin(radius)*(1-t) + stop*t
        ring = np.cos(w)[..., None]*side + np.sin(w)[..., None]*k
        p = np.cos(angle)[..., None]*axis + np.sin(angle)[..., None]*ring
        surface(p, ((1 + p @ light)/2)**5, True)

    # 양 끝의 단면은 구면에서 잘라낸 두 원과 정확히 일치한다.
    q = 2*t - 1
    x = h*np.cos(phi) + 0.70*(1-q*q)
    y = h*np.sin(phi)*q*(1 + 0.5*(1-q*q))
    dx = -1.4*q
    dy = 1.5*h*np.sin(phi)*(1-q*q)
    angle = np.arctan2(dy, dx)
    angle -= phi*q
    side = -np.sin(angle)[..., None]*a + np.cos(angle)[..., None]*b
    normal = np.cos(w)[..., None]*side + np.sin(w)[..., None]*k
    handle = x[..., None]*a + y[..., None]*b + radius*normal
    surface(handle, np.abs(normal[..., 2])**5)

    def ring_point(u, v):
        x, y = np.cos(u), np.sin(u)
        def rotate(i, j, z):
            height = 0.60*j + 0.80*z
            return xyz(0.966*i - 0.259*height, 0.259*i + 0.966*height, 0.60*z - 0.80*j)

        n = rotate(x*np.cos(v), y*np.cos(v), np.sin(v))
        return [2.26, 0.08, 0] + 0.65*rotate(x, y, 0) + 0.16*n, n

    ring, normal = ring_point(TAU*t, w)
    brightness = np.abs(normal[..., 2])
    surface(ring, (brightness / brightness.max(axis=1, keepdims=True))**5)

    # 각 사각형의 꼭짓점을 같은 순서로 돌며 대응시킨다.
    left = np.array([[0.46, 0.42], [0.57, 0.11], [0.50, -0.075], [0.33, 0.26]])
    from scipy.optimize import least_squares
    right = []
    for target in [(1.77, 0.36), (1.70, 0.22), (1.77, 0.11), (1.85, 0.25)]:
        fit = least_squares(lambda uv: ring_point(*uv)[0][:2] - target, [2.45, 2.1])
        right.append(fit.x)

    def on_sphere(xy):
        x, y = xy.T
        return xyz(x, y, np.sqrt(1-x*x-y*y))

    for i in range(4):
        j = (i+1) % 4
        first = on_sphere((1-t)*left[i] + t*left[j])
        second = ring_point(*((1-t)*right[i] + t*right[j]).T)[0]
        line(first)
        line(second)
        link = (1-t)*first[0] + t*second[0]
        link[:, 2] += 0.90*t[:, 0]*(1-t[:, 0])
        line(link, dashed=i == 3)

    d.fig.update_layout(width=1200, height=600, margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(aspectmode="manual", aspectratio=dict(x=3.52,y=1.68,z=1.60), camera=dict(eye=dict(x=0,y=0,z=2),
                   up=dict(x=0,y=1,z=0), projection=dict(type="orthographic"))))
    return d.fig


def figure_6_10():
    """손잡이 수와 오일러 지표 (정리 6.15)."""
    d = Drawing("")

    def surface(vertices, faces, shade):
        x, y, z = vertices.T
        i, j, k = faces.T
        d.add(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, intensity=shade, opacity=0.58 if x.mean() < -2 else 1,
                        colorscale=[[0, "#41ffff"], [1, "#ffffff"]], cmin=0, cmax=1,
                        lighting=dict(ambient=1, diffuse=0, specular=0), showscale=False))

    def line(path, equator=False):
        if equator:
            rear = path[:241].copy()
            rear[:, 2] *= 1.01
            d.curve(rear, color="#111111", width=6, dash="dash")
            path = path[240:]
        d.curve(path, color="#222222")

    def label(offset, text):
        d.text((offset, -1.36, 0), text)
        d.fig.data[-1].textfont.update(size=32, color="black")

    # 구멍마다 중심, 두 반지름, 기울기를 정한다.
    holes = [[], [(0.13, -0.41, 0.42, 0.235, 0.24)],
             [(-0.30, -0.15, 0.17, 0.10, 0.34), (0.38, 0.05, 0.24, 0.14, -0.1)]]
    labels = ["χ(S²) = 2", "χ(T) = 0", "χ(T²) = −2"]
    t = np.linspace(0, TAU, 240, endpoint=False)

    def oval(spec, u, v):
        x, y, a, b, angle = spec
        c, s = np.cos(angle), np.sin(angle)
        if a < 1:
            v = v / np.sqrt(1 + 0.85*u*u)
        return np.column_stack((x + c*a*u - s*b*v, y + s*a*u + c*b*v))

    def level(spec, points):
        x, y, a, b, angle = spec
        c, s = np.cos(angle), np.sin(angle)
        dx, dy = points.T - np.array([[x], [y]])
        u, v = (c*dx+s*dy)/a, (c*dy-s*dx)/b
        return u*u + v*v + (0.85*u*u*v*v if a < 1 else 0)

    def shape(genus, offset):
        height = 0.70 if genus == 2 else 1.0
        outer = (0, 0, 1, height, 0)
        rims = [oval(spec, np.cos(t), np.sin(t)) for spec in [outer, *holes[genus]]]
        x, y = np.mgrid[-1:1:131j, -1:1:131j]
        inner = np.column_stack((x.ravel(), y.ravel()))
        inner = inner[level(outer, inner) < 0.98]
        for spec in holes[genus]:
            inner = inner[level(spec, inner) > 1.08]
        points = np.vstack([*rims, inner])
        triangles = Delaunay(points).simplices
        for spec in holes[genus]:
            triangles = triangles[level(spec, points[triangles].mean(axis=1)) > 1]

        # 앞뒷면이 바깥 테두리와 구멍의 정점을 공유한다.
        z = np.sqrt(np.maximum(0, 1-level(outer, points))) * height
        for spec in holes[genus]:
            z *= np.sqrt(np.maximum(0, 1 - 1/level(spec, points)))
        n = len(t)*len(rims)
        z[:n] = 0
        vertices = np.vstack((np.c_[points, z], np.c_[points[n:], -z[n:]]))
        back = np.arange(len(points))
        back[n:] += len(inner)
        faces = np.vstack((triangles, back[triangles[:, ::-1]]))
        edges = np.sort(np.vstack([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]]), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        chi = len(vertices) - len(unique) + len(faces)
        if not np.all(counts == 2) or chi != 2 - 2*genus:
            raise ValueError(f"Invalid genus {genus} mesh: χ={chi}")

        x, y, z = vertices.T
        if genus == 0:
            shade = ((1 - 0.52*x + 0.70*y + 0.48*z)/2)**3
        else:
            shade = 0.58 - 0.40*np.exp(-((y+0.15)/0.28)**2) * z
        vertices[:, 0] += offset
        surface(vertices, faces, shade)
        for rim in rims:
            path = np.vstack((rim, rim[0]))
            line(xyz(path[:, 0]+offset, path[:, 1], 0))
        # 구멍의 아래쪽 윤곽이 양 끝에서 곡면 위로 조금 더 이어진다.
        for spec in holes[genus]:
            q = np.linspace(0, 1, 60)
            for sign in (-1, 1):
                xy = oval(spec, sign*(1 + 0.24*q*q), 0.92*q*q)
                depth = height*np.sqrt(1-level(outer, xy))
                for hole in holes[genus]:
                    depth *= np.sqrt(np.maximum(0, 1-1/level(hole, xy)))
                line(xyz(xy[:, 0]+offset, xy[:, 1], depth+0.005))
        if genus == 0:
            u = np.linspace(0, TAU, 481)
            equator = xyz(offset+np.cos(u), 0.30*np.sin(u), -np.sqrt(0.91)*np.sin(u))
            line(equator, equator=True)
        label(offset, labels[genus])

    for genus, offset in enumerate((-2.82, 0, 2.62)):
        shape(genus, offset)

    d.fig.update_layout(width=1500, height=540, margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis=dict(range=[-4.06,3.86]), yaxis=dict(range=[-1.80,1.14]), aspectmode="manual", aspectratio=dict(x=5.28,y=1.96,z=1.58),
                   camera=dict(eye=dict(x=0,y=0,z=2), up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return d.fig


def figure_6_11():
    """공통변의 방향과 꼭짓점 주위의 내각 (교재 249쪽)."""
    d = Drawing("")

    def line(path, color, width):
        d.curve(path, color=color, width=width)

    def head(points, color):
        x, y, z = points.T
        d.add(go.Mesh3d(x=x, y=y, z=z, i=[0, 0], j=[1, 2], k=[2, 3],
                        color=color, lighting=dict(ambient=1, diffuse=0, specular=0)))

    def label(point, text):
        d.text((point[0], -1.43, 0), text)
        d.fig.data[-1].textfont.update(size=36, color="black", family="Times New Roman")

    black, cyan = "#171717", "#00dfe4"

    def lift(points):
        x, y = np.asarray(points).T
        u, v = (x-978)/200, (259-y)/200
        z = np.where(x < 630, 0.35*np.sin((x-270)/150) + 0.5*v*v,
                     0.72*u - 0.22*u*u + 0.14*v*v)
        return xyz((x-630)/200, (280-y)/200, z)

    def stroke(*controls, arrow=None, color=black, width=2.4):
        # 베지에 곡선의 접선 방향으로 화살촉을 놓는다.
        t = np.linspace(0, 1, 101)[:, None, None]
        p = np.array(controls, dtype=float)[None, :, :]
        while p.shape[1] > 1:
            p = (1-t)*p[:, :-1] + t*p[:, 1:]
        path = p[:, 0]
        line(lift(path), color, width)
        if arrow is not None:
            i = round(100*arrow)
            tangent = path[i+1] - path[i-1]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            tip = path[i] + 9*tangent
            base = tip - 18*tangent
            head(lift([tip, base + 6*normal, base + 4*tangent, base - 6*normal]), color)

    # (1) 세 조각의 경계를 모두 반시계 방향으로 돈다.
    cells = [
        [(232,113), (113,210), (146,335), (265,239)],
        [(396,103), (247,110), (283,234), (420,237)],
        [(409,274), (274,256), (159,352), (317,421)],
    ]
    for cell in cells:
        for start, end in zip(cell, cell[1:] + cell[:1]):
            stroke(start, end, arrow=0.53)
    for start, end in [
        ((232,113),(225,43)), ((113,210),(42,149)), ((113,210),(29,264)),
        ((146,335),(44,435)), ((396,103),(397,26)), ((396,103),(529,94)),
        ((420,237),(544,242)), ((317,421),(281,481)), ((317,421),(369,444)),
    ]:
        stroke(start, end)
    stroke((181,226),(152,271),(214,266),(210,228), arrow=0.90, color=cyan)
    stroke((319,170),(320,220),(364,190),(345,156), arrow=0.90, color=cyan)
    stroke((294,311),(246,347),(320,356),(320,324), arrow=0.88, color=cyan)

    # (2) 한 꼭짓점에서 만나는 네 영역의 내각을 합하면 2π이다.
    center = (978,259)
    stroke((773,140),(846,106),(949,72))
    stroke((949,72),(1030,47),(1096,36))
    stroke((1096,36),(1092,93),(1125,207))
    stroke((1125,207),(1160,326),(1213,472))
    stroke((1213,472),(1150,431),(1020,418),(937,414))
    stroke((937,414),(856,410),(777,412))
    stroke((777,412),(816,352),(812,263))
    stroke((812,263),(809,193),(773,140))
    stroke((949,72),(916,137),(953,221),center)
    stroke((812,263),(850,246),(937,227),center)
    stroke(center,(947,292),(942,368),(937,414))
    stroke(center,(1009,224),(1044,210),(1125,207))
    t = np.linspace(0, 2*np.pi, 241)
    line(lift(np.c_[978+37*np.cos(t), 259+55*np.sin(t)]), black, 2.4)
    for end in [(914,215), (937,200), (1027,203), (924,322)]:
        stroke(center, end, color=cyan, width=4.2)
    for x, text in [(300, "(1)"), (970, "(2)")]:
        label(lift([[x, 527]])[0], text)

    d.fig.update_layout(width=1400, height=630, margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis=dict(range=[-3.3,3.3]), yaxis=dict(range=[-1.5,1.5]),
                   zaxis=dict(range=[-2,2]), aspectmode="manual",
                   aspectratio=dict(x=4.4,y=2,z=2.67),
                   camera=dict(eye=dict(x=0,y=0,z=2), up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return d.fig


def spherical_arc(a, b, n=180):
    a, b = unit(a), unit(b); angle = np.arccos(np.clip(a@b, -1, 1))
    t = np.linspace(0,1,n)[:,None]
    return (np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/np.sin(angle)


def figure_6_12():
    """곡면 삼각형의 직사각형분할 (교재 251쪽)."""
    d = Drawing("")

    def line(path, color, width):
        d.curve(path, color=color, width=width)

    def head(points, color):
        x, y, z = points.T
        d.add(go.Mesh3d(x=x, y=y, z=z, i=[0, 0], j=[1, 2], k=[2, 3],
                        color=color, lighting=dict(ambient=1, diffuse=0, specular=0)))

    def label(point, text, index=None):
        symbol = {"p": "𝐩", "i": "𝑖"}.get(text, text)
        d.text(point, symbol + ("₁₂₃"[index-1] if index else ""))
        d.fig.data[-1].textposition = "middle center"
        d.fig.data[-1].textfont.update(size=46, color="black", family="Times New Roman")

    from scipy.interpolate import CubicSpline

    cyan, black = "#00e4e9", "#111111"

    def lift(points):
        # 교재의 정면 구도를 기준으로 완만한 곡면 위에 선을 놓는다.
        x, y = np.asarray(points).T
        u, v = (x-575)/200, (335-y)/200
        return xyz(u, v, -0.10*u*u - 0.18*v*v + 0.12*u*v)

    def curve(*points, arrow=None, color=cyan, width=4):
        points = np.asarray(points, dtype=float)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        knots = np.r_[0, length.cumsum()]
        spline = CubicSpline(knots, points)
        t = np.unique(np.r_[knots, np.linspace(0, knots[-1], 301)])
        line(lift(spline(t)), color, width)
        if arrow is not None:
            pos = knots[arrow]
            direction = spline(pos, 1)
            direction /= np.linalg.norm(direction)
            normal = np.array([-direction[1], direction[0]])
            base = points[arrow] - 10*direction
            head(lift([base + 20*direction, base + 7*normal,
                       base + 5*direction, base - 7*normal]), black)

    p1, p2, p3 = (128, 229), (569, 545), (1040, 165)
    a, b, c = (371, 342), (797, 284), (575, 60)
    center = (576, 233)
    # 진행 방향은 p₁ → p₂ → p₃ → p₁이다. 외각을 위해 양 끝을 연장한다.
    curve((30,215), p1, (250,270), a, (461,419), p2, (626,630), arrow=4)
    curve((537,645), p2, (648,425), (734,335), b, (915,209), p3, (1123,154), arrow=3)
    curve((1101,204), p3, (831,83), c, (456,75), (263,140), p1, (56,292), arrow=4)

    # 각 분할선은 이웃한 두 사각형의 공통변이다.
    curve(a, (463,274), center, (691,234), b)
    curve(c, (560,135), (562,198), center)

    def angle(*points):
        curve(*points, color=black, width=2.7)

    angle((67,219), (122,197), (166,201), (185,219), (192,247))
    angle((545,514), (558,508), (584,518), (597,545), (593,577))
    angle((979,179), (975,156), (989,139), (1024,134), (1086,157))
    angle((346,325), (365,314), (389,324), (399,363))
    angle((773,301), (769,278), (786,262), (822,265))
    angle((521,65), (547,86), (582,86), (606,59))
    t = np.linspace(0, 2*np.pi, 161)
    line(lift(center + 28*np.c_[np.cos(t), np.sin(t)]), black, 2.7)
    line(lift([(362,215),(391,170),(421,215),(362,215)]), black, 5)

    for symbol, anchors in [
        ("p", [(145,262),(572,590),(1040,196)]),
        ("i", [(211,211),(570,475),(951,163)]),
        ("ε", [(119,167),(621,546),(1044,109)]),
        ("α", [(448,455),(755,365),(454,41)]),
    ]:
        for j, anchor in enumerate(anchors, 1):
            label(lift([anchor])[0], symbol, j)
    for point in [(425,334), (744,289), (623,76), (636,203)]:
        label(lift([point])[0], "2π" if point == (636,203) else "π")

    d.fig.update_layout(width=1380, height=804, margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis=dict(range=[-3,3]), yaxis=dict(range=[-1.75,1.75]),
                   zaxis=dict(range=[-2,2]), aspectmode="manual",
                   aspectratio=dict(x=3.43,y=2,z=2.29),
                   camera=dict(eye=dict(x=0,y=0,z=2), up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return d.fig


def saddle_geodesic(a, b, samples=240):
    """z=xy의 Levi-Civita 측지방정식을 두 끝점 경계값 문제로 풀이.

    Γ^k_ij=f_k f_ij/(1+|∇f|²)이므로
    x''=-2y x'y'/(1+x²+y²), y''=-2x x'y'/(1+x²+y²).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    def ode(t, Y):
        x, y, dx, dy = Y
        q = -2*dx*dy/(1+x*x+y*y)
        return np.vstack([dx, dy, y*q, x*q])
    def bc(left, right):
        return np.r_[left[:2]-a, right[:2]-b]
    t = np.linspace(0,1,45); uv = a[:,None]+(b-a)[:,None]*t
    guess = np.vstack([uv, np.broadcast_to((b-a)[:,None], uv.shape)])
    result = solve_bvp(ode, bc, t, guess, tol=1e-8, max_nodes=5000)
    if not result.success:
        raise RuntimeError(result.message)
    Y = result.sol(np.linspace(0,1,samples))
    points = xyz(Y[0], Y[1], Y[0]*Y[1])
    velocity = xyz(Y[2], Y[3], Y[1]*Y[2]+Y[0]*Y[3])
    return points, velocity


def pseudosphere(u, v):
    """K=-1인 의구면. v>1에서 제1기본형식은 (du²+dv²)/v²이다."""
    return xyz(np.sin(u) / v, -np.cos(u) / v,
               np.arccosh(v) - np.sqrt(v**2 - 1) / v)


def pseudosphere_geodesic(a, b, samples=240):
    """상반평면의 수직선 또는 v=0에 직교하는 원호를 의구면으로 옮긴다."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if min(a[1], b[1]) <= 1:
        raise ValueError("의구면의 두 끝점은 v>1이어야 합니다.")
    if a[0] == b[0]:
        u = np.full(samples, a[0])
        v = np.geomspace(a[1], b[1], samples)
        du = np.zeros(samples)
        dv = v * np.log(b[1] / a[1])
    else:
        center = (b @ b - a @ a) / (2 * (b[0] - a[0]))
        r = np.hypot(a[0] - center, a[1])
        start, end = (np.arcsinh((p[0] - center) / p[1]) for p in (a, b))
        s = np.linspace(start, end, samples)
        u, v = center + r * np.tanh(s), r / np.cosh(s)
        du = (end - start) * v**2 / r
        dv = -(end - start) * v * np.tanh(s)
    xu = xyz(np.cos(u) / v, np.sin(u) / v, 0)
    xv = xyz(-np.sin(u), np.cos(u), np.sqrt(v**2 - 1)) / v[:, None]**2
    return pseudosphere(u, v), xu * du[:, None] + xv * dv[:, None]


def triangle_angles(curves):
    """순서대로 연결된 세 변의 공간 접벡터로 내각을 계산."""
    angles = []
    for j in range(3):
        outgoing = unit(curves[j][1][0])
        incoming_reversed = -unit(curves[(j-1)%3][1][-1])
        angles.append(np.arccos(np.clip(outgoing@incoming_reversed, -1, 1)))
    return np.asarray(angles)


def figure_6_13():
    """곡률에 따른 측지삼각형의 내각 합 (교재 252쪽)."""
    d = Drawing("")

    def line(path):
        d.curve(path, color="#101010", width=3)

    def outline(center, t):
        line(center + 169*xyz(np.cos(t), np.sin(t), 0))

    def great_circle(path, normals):
        front = normals[:, 2] >= 0
        for mask, dash in [(front, None), (~front, "dash")]:
            ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            for start, stop in ends.reshape(-1, 2):
                d.curve(path[start:stop+1], color="#101010", width=3, dash=dash)

    def fill(points, color):
        d.surface(points, opacity=1, color=color)
        d.fig.data[-1].lighting.update(ambient=1, diffuse=0, specular=0)

    def label(point, text):
        d.text(point, text)
        d.fig.data[-1].textposition = "middle center"
        d.fig.data[-1].textfont.update(size=42, color="black", family="Times New Roman")

    t = np.linspace(0, 2*np.pi, 721)
    s, w = grid((0, 1), (0, 1), 81)

    def triangle(vertices, project, labels, extension, color):
        a, b, c = vertices
        base = (1-w[..., None])*b + w[..., None]*c
        fill(project((1-s[..., None])*a + s[..., None]*base), color)
        angles = []
        for j, vertex in enumerate(vertices):
            def edge(k, end=1):
                v = vertices[k % 3] - vertex
                return project(vertex + np.linspace(0, end, 301)[:, None]*v)

            left, right = edge(j+1), edge(j-1)
            u, v = unit(left[1]-left[0]), unit(right[1]-right[0])
            angles.append(np.arccos(np.clip(u @ v, -1, 1)))
            # 각 변을 따라 같은 거리만큼 이동한 두 점 사이에 각 표시를 그린다.
            def mark(path, k):
                dist = np.linalg.norm(path-path[0], axis=1)
                fraction = np.argmin(abs(dist-16)) / (len(path)-1)
                return fraction*(vertices[k % 3]-vertex)

            f = np.linspace(0, 1, 61)[:, None]
            delta = (1-f)*mark(left, j+1) + f*mark(right, j-1)
            for _ in range(3):
                distance = np.linalg.norm(project(vertex+delta)-left[0], axis=1)
                delta *= (16/distance)[:, None]
            line(project(vertex+delta))
            offset = np.array([*labels[j], 0])
            label(left[0]+offset, "ABC"[j])
            if extension[j] is not None:
                line(left)
                if extension[j]:
                    line(edge(j+1, -extension[j]))
                    direction = vertex - vertices[(j+1) % 3]
                    line(project(vertex - np.linspace(1, 1+extension[j], 61)[:, None]*direction))
        return sum(angles)

    # (1) 기울여 놓은 평면
    def flat(p):
        x, y = np.moveaxis(p, -1, 0)
        return xyz(x, y, 0.65*y)

    line(flat(np.array([[-665,-99], [-305,-99], [-186,142], [-546,142], [-665,-99]])))
    plane_sum = triangle(np.array([[-440,71], [-527,-31], [-352,-31]]), flat,
                         [(8,27), (-21,-1), (24,-1)], [0,0,0], "#caffff")

    # (2) 원점에서 구면으로 방사 투영하면 선분은 대원호가 된다.
    center = np.array([60, 22, 0])
    xy = np.array([[4,72], [-48,-32], [69,-24]])
    corners = np.c_[xy, np.sqrt(169**2 - np.sum(xy**2, axis=1))]
    def globe(p):
        return center + 169*unit(p)
    sphere_sum = triangle(corners, globe, [(-14,37), (-34,-26), (38,-28)],
                          [None,None,0.17], "#aaffff")
    outline(center, t)
    for a, b in zip(corners, corners[1:]):
        x = unit(a)
        y = unit(b - (b @ x)*x)
        circle = np.cos(t[:,None])*x + np.sin(t[:,None])*y
        great_circle(center + 169*circle, circle)

    # (3) 상반평면을 클라인 원판으로 옮기면 측지선이 직선이 된다.
    def horn(u, v):
        x, y, z = np.moveaxis(pseudosphere(u, v), -1, 0)
        h = np.sqrt(1-0.3**2)
        return [488,-105,0] + 169*xyz(x, 0.3*y+h*z, 0.3*z-h*y)

    def inverse(p):
        x, y = np.moveaxis(p, -1, 0)
        return horn(x/(1-y), np.sqrt(1-x*x-y*y)/(1-y))

    line(horn(t, 1.0))
    for sign in (-1,1):
        line(horn(sign*np.pi/2, np.geomspace(1, 9.5, 300)))
    u = np.array([-0.04, -0.44, 0.52])
    v = np.array([2.58, 1.38, 1.38])
    q = u*u + v*v
    klein = np.c_[2*u/(1+q), (q-1)/(1+q)]
    horn_sum = triangle(klein, inverse, [(36,18), (11,-25), (-12,-25)],
                        [0.13,0.14,0.13], "#aaffff")
    if not (np.isclose(plane_sum, np.pi) and horn_sum < np.pi < sphere_sum):
        raise ValueError("측지삼각형의 내각 합을 확인하세요.")
    for j, x in enumerate((-445,60,495), 1):
        label((x,-208,0), f"({j})")

    d.fig.update_layout(width=1680, height=588, margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis=dict(range=[-710,710]), yaxis=dict(range=[-250,250]),
                   zaxis=dict(range=[-250,250]), aspectmode="manual",
                   aspectratio=dict(x=5.68,y=2,z=2),
                   camera=dict(eye=dict(x=0,y=0,z=2), up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return d.fig
