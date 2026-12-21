"""교재 제4장의 매개화, 접평면과 곡률을 Plotly로 그린다."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modules.figure_plotly import (
    Drawing, TAU, ACCENT, INK, grid, xyz, unit, sphere, torus, graph, normal_graph,
)



def _fix_domain(fig, split):
    """원판이나 직사각형과 사상 화살표는 왼쪽 장면에 남긴다."""
    scene = fig.layout.scene
    lo, hi = scene.xaxis.range
    ratio = (split-lo)/(hi-lo)
    right = scene.to_plotly_json()
    for trace in fig.data:
        if np.mean(trace.x) >= split:
            trace.scene = "scene2"
    right["domain"] = dict(x=[ratio,1], y=[0,1])
    right["xaxis"]["range"] = [split,hi]
    right["aspectratio"]["x"] *= 1-ratio
    scene.domain.x = [0,ratio]
    scene.xaxis.range = [lo,split]
    scene.aspectratio.x *= ratio
    scene.dragmode = False
    fig.update_layout(scene2=right)
    return fig


def figure_4_2():
    """열린 단위원판에서 단위 상반구면으로 (교재 102쪽)."""
    d = Drawing("")

    def surface(p, flat):
        d.surface(p, opacity=0.55, color="#9fffff" if flat else "#36ffff")
        d.fig.data[-1].lighting.update(ambient=1,diffuse=0,specular=0)

    def line(path, dashed=False):
        d.curve(path, width=3,dash="dash" if dashed else None)

    def arrow(a,b):
        direction = (b-a)/np.linalg.norm(b-a)
        side = np.cross([0,0,1], direction)
        side *= 5/np.linalg.norm(side)
        base = b-17*direction/np.linalg.norm(direction[:2])
        line([a,base])
        x,y,z = np.array([b,base+side,base-side]).T
        d.add(go.Mesh3d(x=x,y=y,z=z,i=[0],j=[1],k=[2],color="black"))

    def dot(p):
        d.point(p, color="black")

    def label(p,text):
        d.text(p,text)
        d.fig.data[-1].update(textposition="middle center",
                              textfont=dict(size=33,family="Times New Roman",color="black"))

    def outline(center,pole):
        t = np.linspace(0,np.pi,361)
        line(center+140*xyz(np.cos(t),np.sin(t),0))

    # 두 그림의 단위 길이는 교재처럼 서로 다르게 잡았다.
    left = np.array([-365., -8., 0.])
    right = np.array([268., -50., 0.])
    t = np.linspace(0, 2*np.pi, 721)
    u, v = 0.42, 0.49

    def circle(radius):
        return xyz(radius*np.cos(t), radius*np.sin(t), 0)

    disk = circle(115)
    surface(left + np.linspace(0, 1, 41)[:,None,None]*disk, True)
    line(left+disk, True)
    arrow(left+[-214,0,0], left+[218,0,0])
    arrow(left+[0,-177,0], left+[0,185,0])
    for x,y,text in [(210,-18,"u"), (-14,179,"v"), (-16,-18,"O"),
                     (127,-19,"1"), (-136,-21,"−1"), (-13,133,"1"), (-23,-135,"−1")]:
        label(left+[x,y,0], text)
    point = left + 115*np.array([u,v,0])
    dot(point)
    label(point+[16,-23,0], "(u,v)")

    s = np.linspace(0,1,101)
    path = xyz(-107+144*s, 65+63*s*(1-s)-4*s, 0)
    line(path[:-16])
    arrow(path[-17],path[-1])
    label((-26,62,0), "𝐱")

    # 시선에 수직인 두 단위벡터로 화면의 가로와 세로를 정한다.
    c, b = np.cos(0.33), np.sin(0.33)
    h, k = 0.21, np.sqrt(1-0.21**2)
    rotation = np.array([[-b,c,0], [-h*c,-h*b,k], [k*c,k*b,h]])

    def image(p):
        return right + 140*(np.asarray(p) @ rotation.T)

    # 위도로 나누면 적도 가까이에서도 삼각형이 길게 늘어나지 않는다.
    phi = np.linspace(0,np.pi/2,101)[:,None]
    hemisphere = xyz(np.cos(phi)*np.cos(t), np.cos(phi)*np.sin(t), np.sin(phi))
    surface(image(hemisphere), False)
    line(image(circle(1)), True)
    outline(right, rotation[:,2])
    for axis, length, name, shift in zip(np.eye(3), (4.12,2.28,1.75), "xyz",
                                          [(-12,0,0),(-6,-19,0),(-16,-4,0)]):
        end = image(length*axis)
        arrow(right, end)
        label(end+shift, name)
    label(right+[2,-17,0], "O")
    label(image([1,0,0])+[3,-20,0], "1")
    label(image([0,1,0])+[16,-14,0], "1")
    foot = image([u,v,0])
    top = image([u,v,np.sqrt(1-u*u-v*v)])
    line(np.linspace(foot,top,97), True)
    dot(foot)
    dot(top)
    label(foot+[0,-23,0], "(x,y)")
    label(top+[0,23,0], "𝐱(u,v)")

    d.fig.update_layout(width=1440,height=516,margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis=dict(range=[-620,620]),yaxis=dict(range=[-222,222]),
                   zaxis=dict(range=[-650,650]),aspectmode="manual",
                   aspectratio=dict(x=5.58,y=2,z=5.86),
                   camera=dict(eye=dict(x=0,y=0,z=4),up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return _fix_domain(d.fig, 54)


def figure_4_7():
    """매개변수곡선과 편속도벡터 (교재 114쪽)."""
    d = Drawing("")

    def surface(points, flat):
        d.surface(points, opacity=0.75 if flat else 0.88, color="#adffff")
        d.fig.data[-1].lighting.update(ambient=1, diffuse=0, specular=0)

    def line(points, dashed=False):
        d.curve(points, width=2, dash="dash" if dashed else None)

    def add_text(point, text):
        text = text.replace("$","").replace(r"\mathbf{x}","𝐱").replace("_0","₀")
        d.text(point, text)
        d.fig.data[-1].update(textposition="middle center", textfont=dict(size=25,color="black"))

    def add_arrow(start, vector, label=""):
        d.arrow(start, vector)
        if label:
            is_v = "_v" in label
            add_text(start+vector, label.replace("_u","ᵤ").replace("_v","ᵥ"))
            d.fig.data[-1].textposition = "top left" if is_v else "bottom right"

    add_point = d.point

    from scipy.interpolate import RectBivariateSpline

    def pos(x, y, z=0):
        return xyz((np.asarray(x)-670)/100, (250-np.asarray(y))/100, z)

    # 각 행은 v가 일정한 곡선이다. 왼쪽 아래부터 위로 읽는다.
    rows = np.array([
        [(821,485), (886,403), (975,345), (1091,315)],
        [(773,445), (846,363), (950,294), (1081,253)],
        [(742,397), (809,308), (933,233), (1080,191)],
        [(722,332), (791,264), (923,178), (1086,138)],
        [(711,267), (782,187), (919,109), (1098,88)],
    ])
    coords = [RectBivariateSpline(np.arange(5), [0,1,2.35,4], data)
              for data in np.moveaxis(rows,-1,0)]

    # 왼쪽 경계에서도 편미분이 0이 되지 않도록 지수함수로 간격을 조절한다.
    def patch(u, v):
        # u₀, v₀에서 두 매개변수곡선이 만난다.
        s, t = (3**((u-1)/2)-1)/2, v-1.5
        x, y = (f.ev(t,s) for f in coords)
        return pos(x, y, 0.16*s - 0.09*(s-1)**2 - 0.10*(t-2)**2 + 0.14*t)

    def domain(u, v):
        return pos(85+69*u, 428-45*v)

    u0, v0 = 3., 3.5
    u = np.linspace(1,5,161)
    v = np.linspace(1.5,5.5,161)
    a,b = np.meshgrid(u,v)
    surface(domain(a,b), True)
    surface(patch(a,b), False)
    for j in range(5):
        line(domain(u, 1.5+j), dashed=j in (0,4))
        line(domain(1+j, v), dashed=j in (0,4))
        line(patch(u, 1.5+j))
    for i in (1,3,1+2*np.log(5.7)/np.log(3),5):
        line(patch(i,v))

    def arrow(start, end):
        add_arrow(start, end-start)

    arrow(pos(15,428),pos(496,428))
    arrow(pos(85,481),pos(85,94))
    line([pos(292,422),pos(292,434)])
    line([pos(79,270),pos(91,270)])
    add_point(domain(u0,v0))
    for x,y,text in [(487,452,"u"),(65,102,"v"),(292,451,"u_0"),(62,270,"v_0"),
                     (292,293,"(u_0,v_0)"),(451,220,"D"),(544,110,r"\mathbf{x}")]:
        add_text(pos(x,y), "$"+text+"$")

    def pointer(start, control, end):
        t = np.linspace(0,1,101)[:,None]
        path = (1-t)**2*start + 2*t*(1-t)*control + t**2*end
        line(path[:-22])
        arrow(path[-23],end)

    pointer(pos(478,151),pos(545,112),pos(610,151))
    point = patch(u0,v0)
    h = 1e-5
    xu = (patch(u0+h,v0)-patch(u0-h,v0))/(2*h)
    xv = (patch(u0,v0+h)-patch(u0,v0-h))/(2*h)
    add_point(point)
    add_arrow(point,xu,r"$\mathbf{x}_u(u_0,v_0)$")
    add_arrow(point,xv,r"$\mathbf{x}_v(u_0,v_0)$")
    add_text(pos(710,451),r"$\mathbf{x}(u_0,v_0)$")
    pointer(pos(697,429),pos(723,350),point)
    add_text(pos(1095,349),r"$\mathbf{x}(D)$")
    add_text(pos(815,34),r"$\mathbf{x}(u_0,v):$")
    add_text(pos(862,76),"v-매개변수곡선")
    pointer(pos(826,103),pos(815,172),patch(u0,5.04))
    add_text(pos(1161,204),r"$\mathbf{x}(u,v_0):$")
    add_text(pos(1210,245),"u-매개변수곡선")
    pointer(pos(1102,222),pos(1055,219),patch(4.72,v0))

    d.fig.update_layout(width=1608,height=600,margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis=dict(range=[-6.9,6.9]), yaxis=dict(range=[-2.58,2.58]),
                   zaxis=dict(range=[-2,2]),aspectmode="manual",aspectratio=dict(x=5.35,y=2,z=1.55),
                   camera=dict(eye=dict(x=0,y=0,z=2),up=dict(x=0,y=1,z=0),
                               projection=dict(type="orthographic"))))
    return _fix_domain(d.fig, -0.45)


def figure_4_8():
    """그림 4.8 · 포물면과 평면 x−y=2v₀의 교선."""
    d = Drawing("그림 4.8 · 포물면의 u-매개변수곡선")

    def line(points, dashed=False, width=2):
        d.curve(points, width=width, dash="dash" if dashed else None)

    def surface(u, v):
        return xyz(u + v, u - v, u**2 + v**2)

    # v를 고정하면 x-y=2v₀이고, u만 변할 때의 궤적은 포물선이다.
    v0 = 0.82
    height = 2.32
    r, angle = grid((0, np.sqrt(height)), (0, TAU), 181)
    bowl = surface(r * np.cos(angle), r * np.sin(angle))
    d.surface(bowl, opacity=0.62)
    line(bowl[-1], dashed=True, width=1.7)

    s, h = grid((-3.10, 5.38), (-1.95, 2.94), 2)
    plane = xyz(s + v0, s - v0, h)
    d.surface(plane, opacity=0.36)
    for edge in (plane[0], plane[-1], plane[:, 0], plane[:, -1]):
        line(edge, width=1.65)

    # 시선과 포물면의 법선 (-x,-y,1)이 수직인 지점에서 실선과 점선을 나눈다.
    limit = np.sqrt(height - v0**2)
    split = (0.35 - 0.58 * v0) / 1.42
    line(surface(np.linspace(-limit, split, 180), v0), dashed=True, width=2.4)
    line(surface(np.linspace(split, limit, 180), v0), width=3.0)

    origin = np.zeros(3)
    line([origin, [6.8, 0, 0]], dashed=True)
    d.arrow((6.8, 0, 0), (1.25, 0, 0))
    d.arrow(origin, (0, 4.8, 0))
    line([origin, [0, 0, height]], dashed=True)
    d.arrow((0, 0, height), (0, 0, 4.55 - height))
    d.text((8.5, 0, 0), r"x")
    d.text((0, 4.68, -0.33), r"y")
    d.text((0, -0.31, 4.42), r"z")
    d.text((0, 4.08, 2.31), r"z = (x²+y²)/2")
    d.text((0, 3.22, -4.06), r"x−y = 2v₀")

    # 설명선의 끝은 실제 교선 위에 둔다.
    end = surface(0.06, v0)
    start = np.array([0, -3.48, -1.22])
    t = np.linspace(0, 1, 100)[:, None]
    leader = (1-t)**2 * start + 2*t*(1-t)*[0, -1.68, -1.22] + t**2 * end
    line(leader[:-23], width=1.6)
    d.arrow(leader[-24], end - leader[-24])
    d.text((0, -7.67, -1.22), r"x(u,v₀)")
    d.text((0, -5.41, -1.22), "u-매개변수곡선")

    d.fig.update_layout(width=1240, height=800)
    d.fig.update_scenes(camera=dict(eye=dict(x=1.82, y=0.76, z=0.64)))
    return d.fig


def figure_4_9():
    """구면의 위선과 경선."""
    d = Drawing("그림 4.9 · 구면의 위선과 경선", ("", ""))
    add_curve, add_surface, add_point, add_text = d.curve, d.surface, d.point, d.text
    pi = np.pi
    u0, v0 = 1.35, 0.60
    az, el = 0.99, 0.21
    eye = sphere(az, el)
    right = np.array([-np.sin(az), np.cos(az), 0])
    up = np.cross(eye, right)

    def screen(x, y, panel):
        if panel == 1:
            return np.array([x, y, 0.])
        return x * right + y * up + 1.1 * eye

    def stroke(points, panel=1, dashed=False, width=1.8):
        add_curve(points, panel, width=width, dash="dash" if dashed else None)

    def leader(start, end, panel=1, bend=0):
        a, b = np.array(start), np.array(end)
        t = np.linspace(0, 1, 40)[:, None]
        path = a + t * (b-a) + 4*t*(1-t)*np.array([0, bend])
        stroke([screen(x, y, panel) for x, y in path], panel)
        direction = b - path[-2]
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        size = 0.21 if panel == 1 else 0.075
        stroke([screen(*p, panel) for p in
                (b-size*(direction+0.32*normal), b, b-size*(direction-0.32*normal))], panel)

    # 정의역의 경계는 포함되지 않는다.
    u, v = grid((-pi, pi), (-pi/2, pi/2), 3)
    add_surface(xyz(u, v, 0), opacity=0.48)
    for sign in (-1, 1):
        stroke([[sign*pi, y, 0] for y in (-pi/2, pi/2)], dashed=True)
        stroke([[x, sign*pi/2, 0] for x in (-pi, pi)], dashed=True)
    for x in np.arange(-4, 4.1, 1.25):
        a, b = max(-pi/2, (-pi-x)/0.68), min(pi/2, (pi-x)/0.68)
        stroke([[x+0.68*y, y, 0] for y in (a, b)], width=1.1)
    leader((-4, 0), (4.1, 0))
    leader((0, -2.8), (0, 3.5))
    stroke([[-pi, v0, 0], [pi, v0, 0]], width=2.6)
    stroke([[u0, -pi/2, 0], [u0, pi/2, 0]], width=2.6)
    leader((-2, 2.15), (-2, v0+0.08))
    leader((2.65, 2.2), (u0+0.07, 0.93), bend=0.12)
    leader((4.7, 0.65), (6.68, 0.65), bend=0.22)
    for x, y, label in [
        (-2.72, 1, "D"), (-0.32, -0.36, "0"), (4.25, -0.3, "u"), (-0.32, 3.45, "v"),
        (-3.63, -0.35, "−π"), (3.4, -0.35, "π"), (-0.53, 1.98, "π/2"),
        (-0.66, -2, "−π/2"), (u0-0.32, 0.29, "u₀"), (-0.35, v0+0.34, "v₀"),
        (-2, 2.5, "v = v₀"), (2.65, 2.55, "u = u₀"), (5.7, 1.22, "𝐱")
    ]:
        add_text((x, y, 0), label)

    u, v = grid((-pi, pi), (-pi/2, pi/2), 161)
    add_surface(sphere(u, v), 2, opacity=0.76)
    # 구면의 법선과 시선이 직교하는 곳에서 실선과 점선을 나눈다.
    for lat in (0, v0):
        delta = np.arccos(-np.tan(lat)*np.tan(el))
        for a, b, hidden in [(-delta, delta, False), (delta, 2*pi-delta, True)]:
            stroke(sphere(az+np.linspace(a, b, 241), lat), 2, hidden, 2.2)
    cut = -np.arctan2(np.cos(u0-az)*np.cos(el), np.sin(el))
    stroke(sphere(u0, np.linspace(cut, pi/2, 200)), 2, width=2.3)
    stroke(sphere(u0, np.linspace(-pi/2, cut, 40)), 2, True)
    stroke(sphere(u0-pi, np.linspace(-pi/2, pi/2, 180)), 2, True)

    origin = np.zeros(3)
    p = sphere(u0, v0)
    foot = p * [1, 1, 0]
    for axis in np.eye(3):
        stroke([origin, axis], 2, True)
        a = np.array([axis @ right, axis @ up])
        leader(a, a*1.46, 2)
    stroke([origin, p], 2, width=2.4)
    stroke([origin, foot, p], 2, True)
    stroke(0.48*sphere(np.linspace(0, u0, 60), 0), 2)
    stroke(0.51*sphere(u0, np.linspace(0, v0, 40)), 2)
    add_point(p, panel=2)
    leader((1.06, 0.78), (0.56, 0.67), 2, 0.025)
    leader((0.61, -1.13), (0.28, -0.71), 2, 0.07)
    for x, y, label in [
        (-1.27, -0.25, "x"), (0.90, -0.37, "y"), (-0.09, 1.41, "z"),
        (0.52, 1.05, "S²(r)"), (-0.09, 0.05, "0"), (0.06, 0.29, "r"),
        (-0.09, -0.26, "u₀"), (0.43, 0.10, "v₀"), (0.65, 0.34, "x(u₀, v₀)"),
        (1.34, 0.88, "x(u, v₀)  위선"), (0.73, -1.23, "x(u₀, v)  경선")
    ]:
        add_text(screen(x, y, 2), label, 2)

    d.fig.update_layout(width=1500, height=660)
    for col, direction in enumerate(([0, 0, 1], eye), 1):
        camera = dict(eye=dict(zip("xyz", np.array(direction)*(1.6 if col == 1 else 0.92))),
                      up=dict(zip("xyz", [0, 1, 0] if col == 1 else [0, 0, 1])))
        d.fig.update_scenes(camera=camera, row=1, col=col)
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.65, y=1.65, z=1.65), row=1, col=2)
    return d.fig


def figure_4_10():
    """주면의 모선과 횡단면곡선."""
    d = Drawing("그림 4.10 · 주면의 모선과 횡단면곡선")
    add_surface, add_arrow, add_point, add_text = d.surface, d.arrow, d.point, d.text

    def line(points, dashed=False, width=2):
        d.curve(points, width=width, dash="dash" if dashed else None)

    # 밑곡선 C를 z축 방향으로 평행이동한 주면이다.
    a, b, center = 2.38, 0.85, 2.26
    def cylinder(u, v):
        return xyz(a*np.cos(u), center+b*np.sin(u), v)

    end = np.pi/2
    height = 2.34
    u0, v0 = 0.84, height/2
    u, v = grid((-end, end), (0, height), 161)
    patch = cylinder(u, v)
    add_surface(patch, opacity=0.88)

    # 화면의 가로 좌표 y - 0.42x가 최소인 모선에서 앞뒤가 갈린다.
    fold = -np.arctan2(b, 0.42*a)
    line(patch[:, -1])
    for level in (0, v0):
        line(cylinder(np.linspace(-end, fold, 90), level), dashed=True)
        line(cylinder(np.linspace(fold, end, 200), level), width=2.4)
    for angle in (fold, u0, end):
        line(cylinder(angle, np.array([0, height])))
    # 뒤쪽 끝 모선은 앞쪽 윗변보다 높은 부분만 보인다.
    front = 2*fold + end
    split = height - 0.44*a*np.cos(front)
    line(cylinder(-end, np.array([0, split])), dashed=True)
    line(cylinder(-end, np.array([split, height])))

    point = cylinder(u0, v0)
    tangent = np.array([-a*np.sin(u0), b*np.cos(u0), 0])
    add_arrow(point, 0.38*tangent)
    add_arrow(point, (0, 0, 0.62))
    add_point(point)
    add_text(point + (0, 0.47, -0.25), "x(u₀, v₀)")
    add_text(cylinder(1.40, 2.06), "M")

    def leader(start, control, tip):
        t = np.linspace(0, 1, 60)[:, None]
        path = (1-t)**2*np.array(start) + 2*t*(1-t)*np.array(control) + t**2*tip
        line(path[:-9], width=1.8)
        direction = tip - path[-10]
        direction -= direction[0] * np.array([1, 0.42, 0.44])
        add_arrow(tip-direction, direction)

    leader((1.59, 2.60, 2.79), (1.59, 2.42, 2.10), cylinder(u0, 1.99))
    add_text((0, 1.98, 2.31), "x(u₀, v)")
    add_text((0, 2.64, 2.31), "모선")
    leader((0, 3.56, 1.39), (0, 3.01, 1.40), cylinder(1.35, v0))
    add_text((0, 4.04, 1.39), "x(u, v₀)")
    add_text((0, 5.06, 1.39), "횡단면곡선")
    leader((0, 3.16, -0.71), (0, 3.01, -0.50), cylinder(1.26, 0))
    add_text((0, 4.34, -0.84), "C: (α₁(u), α₂(u), 0)")

    origin = np.zeros(3)
    add_arrow(origin, (2.71, 0, 0))
    add_arrow(origin, (0, 0, 2.6))
    line([origin, (0, center-np.hypot(b, 0.42*a), 0)])
    add_arrow((0, center+b, 0), (0, 0.90, 0))
    add_text((2.71, -0.13, -0.07), "x")
    add_text((0, 3.94, -0.19), "y")
    add_text((0, -0.15, 2.54), "z")
    d.fig.update_layout(width=1200, height=780)
    d.fig.update_scenes(camera=dict(eye=dict(x=2.3, y=0.97, z=1.1)))
    return d.fig


def figure_4_12():
    """단면원과 윤환면."""
    d = Drawing("그림 4.12 · 윤환면의 매개변수표현", ("", ""))
    add_surface, add_curve, add_point, add_text = d.surface, d.curve, d.point, d.text
    R, r = 2.0, 0.74
    u0, v0 = 0.82, 1.06
    pi = np.pi
    az, el = 0.75, 0.605
    eye = sphere(az, el)
    right = np.array([-np.sin(az), np.cos(az), 0])
    up = np.cross(eye, right)

    def surface(u, v, radius=r):
        rho = R + radius*np.cos(u)
        return xyz(rho*np.cos(v), rho*np.sin(v), radius*np.sin(u))

    def line(points, panel=1, dashed=False, width=2):
        add_curve(points, panel, width=width, dash="dash" if dashed else None)

    def arrow(a, b, panel=1):
        a, b = np.asarray(a), np.asarray(b)
        line([a, b], panel)
        f = (b-a)/np.linalg.norm(b-a)
        n = np.cross([0,-1,0] if panel == 1 else eye, f)
        n /= np.linalg.norm(n)
        line([b-0.14*f+0.045*n, b, b-0.14*f-0.045*n], panel, width=3)

    # xz 평면에서 원의 중심까지 거리는 R, 반지름은 r이다.
    center = surface(0, 0, 0)
    arrow([-1.85,0,0], [3.28,0,0])
    arrow([0,0,-1.47], [0,0,1.38])
    add_curve(surface(np.linspace(0, 2*pi, 320), 0), color="#00BFC5", width=2.4)
    add_point(center)
    line([center, surface(u0, 0)])
    arc = np.linspace(0, u0, 60)
    line(surface(arc, 0, 0.39))
    for x, start in [(0, 0.72), (R, 1.28)]:
        arrow([start,0,-1.16], [x,0,-1.16])
        line([[x,0,-1.32], [x,0,-1.01]])
    for x, z, label in [(3.22,-0.2,"x"), (-0.2,1.27,"z"), (R,-0.35,"(R, 0)"),
                        (1,-1.16,"R"), (R+0.1,0.42,"r"), (R+0.55,0.2,"u")]:
        add_text([x,0,z], label)

    # 단면원을 z축 둘레로 v만큼 회전한다.
    u, v = grid((0, 2*pi), (0, 2*pi), 201)
    add_surface(surface(u, v), 2, opacity=0.65)
    for angle in (0, v0):
        # 원의 법선이 시선과 직교하는 두 점에서 앞뒤가 바뀐다.
        phase = np.arctan2(eye[2], np.cos(el)*np.cos(angle-az))
        start = phase - pi/2
        line(surface(np.linspace(start, start+pi, 180), angle), 2)
        line(surface(np.linspace(start+pi, start+2*pi, 180), angle), 2, True)

    # 단면원의 중심이 그리는 원 중 앞쪽 호를 표시한다.
    sweep = np.linspace(az-pi/2-0.22, az+pi/2+0.22, 240)
    line(surface(0, sweep, 0), 2, width=1.65)
    origin = np.zeros(3)
    for axis, length in zip(np.eye(3), (3.94, 3.81, 3.0)):
        if axis[2]:
            line([origin, 2.15*axis], 2, True)
            arrow(2.15*axis, length*axis, 2)
        else:
            line([origin, (R-r)*axis], 2)
            line([(R-r)*axis, (R+r)*axis], 2, True)
            arrow((R+r)*axis, length*axis, 2)
    c = surface(0, v0, 0)
    p = surface(u0, v0)
    line([origin, (R-r)*c/R], 2)
    line([(R-r)*c/R, (R+r)*c/R], 2, True)
    line([(R+r)*c/R, 3.17*c/R], 2)
    line([c, p], 2, width=2.6)
    line(surface(arc, v0, 0.34), 2)
    line(0.55*surface(0, np.linspace(0, v0, 80), 0)/R, 2)
    add_point(p, panel=2)
    for pos, label in [(3.94*np.eye(3)[0]-0.15*right,"x"),
                       (3.81*np.eye(3)[1]-0.2*up,"y"), (3*np.eye(3)[2]-0.17*right,"z"),
                       (p+0.60*right-0.22*up,"x(u,v)"), (c+0.39*right-0.24*up,"u"),
                       (-0.16*right-0.43*up,"v")]:
        add_text(pos, label, 2)
    d.fig.update_layout(width=1500, height=720)
    for col, direction in enumerate(([0,-1,0], eye), 1):
        camera = dict(eye=dict(zip("xyz", 2*np.array(direction))), up=dict(x=0,y=0,z=1))
        d.fig.update_scenes(camera=camera, row=1, col=col)
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.54,y=0.1,z=0.86),row=1,col=1)
    return d.fig


def tangent_diagram(title, normal=True, differential=False):
    d = Drawing(title)
    u, v = grid((-1.5, 1.5), (-1.2, 1.2))
    d.surface(graph(u, v))
    q = graph(.15, -.1); e1 = np.array([1, 0, .075]); e2 = np.array([0, 1, -.024])
    d.plane(q, e1, e2, size=1.05)
    d.point(q, "p=x(u₀,v₀)")
    d.arrow(q, e1*.8, "xᵤ"); d.arrow(q, e2*.8, "xᵥ")
    if normal:
        d.arrow(q, normal_graph(.15, -.1)*1.3, "U")
    if differential:
        dq = .65*e1+.5*e2
        d.arrow(q, dq, "dx = xᵤ du + xᵥ dv", color=ACCENT)
        d.curve([q+.65*e1, q+dq, q+.5*e2], dash="dash")
    return d


def figure_4_13():
    """변형한 윤환면 위의 접평면과 접벡터."""
    from modules.torus_geometry import tangent_frame, torus, surface_curves
    d = Drawing("그림 4.13 · 접평면")
    add_surface, add_arrow, add_point, add_text = d.surface, d.arrow, d.point, d.text

    def line(points, hidden=False):
        d.curve(points, width=2, dash="dash" if hidden else None)

    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 401), np.linspace(0, 2*np.pi, 129))
    add_surface(torus(u, v))
    p, xu, xv = tangent_frame()

    def plane(dx, dy):
        basis = np.column_stack((xu, xv))
        return p + basis @ np.linalg.solve(basis[:2], [dx, dy])

    corners = np.array([plane(-1.4, -1.59), plane(-1.4, 1.17),
                        plane(3.56, 4.14), plane(3.56, 1.38)])
    add_surface(corners[[0, 1, 3, 2]].reshape(2, 2, 3), opacity=0.53)
    line(corners[:3])
    line([corners[2], plane(3.56, 2.20)])
    line([corners[0], plane(-0.56, -1.09)])
    line([plane(3.56, 2.20), corners[3], plane(-0.56, -1.09)], True)

    # 접평면 너머의 윤곽과 곡선은 점선으로 표시한다.
    rim = torus(u[0], 0)
    for start, stop, hidden in [(0,100,False),(100,195,True),(195,400,False)]:
        line(rim[start:stop+1], hidden)
    line(torus(u[0], np.pi))
    for curve, split in zip(surface_curves(), (39, 58)):
        line(curve[:split+1], True)
        line(curve[split:])
    add_arrow(p, xu, "xᵤ")
    add_arrow(p, xv, "xᵥ")
    add_arrow(p, 0.42*xu + 1.32*xv, "v")
    add_point(p)
    for x, y, label in [(0.17, -0.35, "p"),
                        (2.98, 3.15, "Tₚ(M)"), (5.10, 1.07, "M")]:
        add_text(plane(x, y), label)
    d.fig.update_layout(width=1000, height=900)
    d.fig.update_scenes(camera=dict(eye=dict(x=0,y=0,z=2.5), up=dict(x=0,y=1,z=0)))
    return d.fig


def figure_4_14():
    """접평면과 단위법선."""
    d = Drawing("그림 4.14 · 접평면과 단위법선")
    add_surface, add_arrow, add_point, add_text = d.surface, d.arrow, d.point, d.text

    def line(points, hidden=False):
        d.curve(points, width=2, dash="dash" if hidden else None)

    # 꼭대기에서는 높이 변화가 0이므로 두 접벡터는 xy 평면과 평행하다.
    p = np.zeros(3)
    xu = np.array([0.95, 0.46, 0.0])
    xv = np.array([0.54, 1.79, 0.0])
    cross = np.cross(xu, xv)
    normal = unit(cross)
    sine = 0.45
    cosine = np.sqrt(1 - sine**2)
    eye = np.array([0, -cosine, sine])
    up = np.array([0, sine, cosine])

    # 모든 수평 단면의 중심이 z축 위에 있는 반타원체.
    a, b, height = 2.72, 2.10, 1.87
    t, angle = grid((0, np.pi/2), (0, TAU), 241)
    cap = xyz(a*np.sin(t)*np.cos(angle), b*np.sin(t)*np.sin(angle),
              height*(np.cos(t)-1))
    add_surface(cap)
    line(cap[-1, :121], True)
    line(cap[-1, 120:])

    # 단위구에서 시선에 수직인 대원을 구한 뒤 타원체로 옮긴다.
    radii = np.array([a, b, height])
    side = np.array([1., 0., 0.])
    vertical = unit(np.cross(eye/radii, side))
    theta = np.linspace(np.pi, 0, 401)[:, None]
    rim = radii*(np.cos(theta)*side + np.sin(theta)*vertical) - height*normal
    projected = rim @ up
    edge = 1.85*(projected + 0.855)/2.475
    inside = np.flatnonzero((projected >= -0.855) & (rim[:,0] >= edge-2.72) & (rim[:,0] <= edge+1.48))
    start, split = inside[0], inside[-1]
    line(rim[:start+1])
    line(rim[start:split+1], True)
    line(rim[split:])

    corners = np.array([[-2.72,-1.9,0], [-0.87,3.6,0], [3.33,3.6,0], [1.48,-1.9,0]])
    add_surface(corners[[0,1,3,2]].reshape(2,2,3), opacity=0.48)
    line(corners[[0,1,2,3,0]])
    line([-3.09*normal, -2.93*normal])
    line([-2.93*normal, p], True)
    line([p, 2.32*normal])
    for vector, label in [(xu, "xᵤ"), (xv, "xᵥ"), (cross, "xᵤ × xᵥ"), (normal, "U")]:
        add_arrow(p, vector, label)
    for side in (xu, xv):
        offset = 0.17*unit(side)
        line([offset, offset+0.17*normal, 0.17*normal])
    add_point(p)

    def screen(x, y):
        return np.array([x, 0, 0]) + y*up

    s = np.linspace(0,1,40)
    leader = np.array([screen(0.34-0.30*i, 1.96-0.22*i*i) for i in s])
    line(leader[:-10])
    add_arrow(leader[-11], leader[-1]-leader[-11])
    for x, y, label in [
        (0.68,2.0,"법선"), (0.20,-0.20,"p"),
        (2.96,-1.57,"M")
    ]:
        add_text(screen(x, y), label)
    add_text((2.47, 1.36/sine, 0), "Tₚ(M)")
    d.fig.update_layout(width=1100, height=800)
    d.fig.update_scenes(camera=dict(eye=dict(zip("xyz",2*eye)), up=dict(zip("xyz",up))))
    return d.fig


def figure_4_15():
    """구면의 접평면과 바깥쪽 단위법선."""
    d = Drawing("그림 4.15 · 구면과 단위법선")
    add_surface, add_arrow, add_point, add_text = d.surface, d.arrow, d.point, d.text

    def line(points, hidden=False):
        d.curve(points, width=2, dash="dash" if hidden else None)

    # 반지름을 1보다 크게 잡아 p와 U의 길이 차이를 보인다.
    r = 1.5
    origin = np.zeros(3)
    eye = np.array([0, -np.sqrt(1-0.22**2), 0.22])
    right = np.array([1., 0., 0.])
    up = np.cross(eye, right)
    normal = 0.44*right + 0.49*up + np.sqrt(1-0.44**2-0.49**2)*eye
    p = r*normal
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 181)
    add_surface(sphere(u, v, r))

    # 접평면 위의 점 q는 p·q = r²을 만족한다.
    def plane(x, y):
        q = r*(x*right + y*up)
        return q + (r*r - p@q)/(p@eye)*eye

    a = plane(-1.06, 0.61)
    b = plane(-0.03, 1.43)
    c = plane(2.22, 0.14)
    corner = a+c-b
    add_surface(np.array([[a,b],[corner,c]]), opacity=0.52)
    line([a,b,c,corner,a])

    # 접평면의 아래쪽 변을 기준으로 구의 윤곽과 적도에 점선을 넣는다.
    def covered(points):
        return (points-a)@up > ((corner-a)@up / ((corner-a)@right))*((points-a)@right)

    def draw_arcs(points, hidden):
        breaks = np.flatnonzero(np.diff(hidden)) + 1
        for i, j in zip(np.r_[0, breaks], np.r_[breaks, len(points)-1]):
            if i < j:
                line(points[i:j+1], bool(hidden[i]))

    t = np.linspace(0, TAU, 721)
    equator = sphere(t, 0, r)
    draw_arcs(equator, covered(equator) | (equator@eye < 0))
    line([origin, p], True)
    add_point(origin)
    add_point(p)
    add_arrow(p, p, "pₚ")
    add_arrow(p, normal, "U")
    add_text(origin-0.10*right-0.16*up, "0")
    add_text(p+0.18*right-0.06*up, "p")
    add_text(plane(1.68, 0.11), "Tₚ(S²(r))")
    add_text(-1.81*right-0.94*up, "S²(r)")
    d.fig.update_layout(width=1100, height=800)
    d.fig.update_scenes(camera=dict(eye=dict(zip("xyz",2*eye)), up=dict(zip("xyz",up))))
    return d.fig


def figure_4_16():
    """접벡터 dx를 이용한 곡면 위 변위의 근사."""
    d = Drawing("그림 4.16 · 접벡터와 곡면 위의 변위", ("", ""))
    add_surface, add_arrow, add_point = d.surface, d.arrow, d.point

    def line(points, panel, dashed=False):
        d.curve(points, panel, width=2, dash="dash" if dashed else None)

    def label(point, text, panel, x, y):
        scene = d.fig.layout.scene if panel == 1 else d.fig.layout.scene2
        scene.annotations += (dict(zip("xyz",point),text=text, showarrow=False,
                                   xshift=x*0.48, yshift=y*0.48),)

    u0, v0 = 0.56, 0.42
    du, dv = 0.56, 0.29
    a = np.array([u0, v0, 0.])
    delta = np.array([du, dv, 0.])
    u, v = grid((0.33, 1.35), (0.25, 0.95), 2)
    domain = xyz(u, v, 0)
    add_surface(domain, 1, opacity=0.50)
    for edge in (domain[0], domain[-1], domain[:,0], domain[:,-1]):
        line(edge, 1, True)
    add_arrow((-0.30,0,0), (2.04,0,0))
    add_arrow((0,-0.22,0), (0,1.43,0))
    label((1.70,0,0), "u", 1, 0,-30)
    label((0,1.17,0), "v", 1,-30,0)
    label(domain[0,-1], "D", 1,12,31)
    add_arrow(a, delta)
    add_point(a)
    add_point(a+delta)
    label(a, "(u,v)", 1,-8,-39)
    label(a+delta, "(u+du,v+dv)", 1,-88,38)

    # 2차항은 (u₀,v₀)에서 미분하면 사라진다.
    xu = np.array([1.47, 0.03, 0.50])
    xv = np.array([1.16, 2.06, -0.66])
    def surface(u, v):
        s, t = np.asarray(u-u0)[...,None], np.asarray(v-v0)[...,None]
        return s*xu + t*xv + (s*s + 1.1*t*t + 0.35*s*t)*np.array([0.36,-1.,-0.90])

    # 접평면 아래에서도 곡률이 보이도록 주변까지 연장한다.
    u, v = grid((u0-0.65, u0+1.01), (v0-0.49, v0+0.88), 121)
    patch = surface(u, v)
    add_surface(patch, 2)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        line(edge, 2)

    p = surface(u0, v0)
    q = surface(u0+du, v0+dv)
    dx = du*xu + dv*xv
    # 접평면의 두 변을 같은 접벡터 기저로 나타낸다.
    basis = np.column_stack((xu, xv))
    def tangent(x, y):
        return p + basis @ np.linalg.solve(basis[:2], [x,y])

    corner = tangent(-1.69,-0.69)
    width = tangent(3.54,0.46)-p
    height = tangent(0.67,1.56)-p
    plane = np.array([[corner, corner+height], [corner+width, corner+width+height]])
    add_surface(plane, 2, opacity=0.45)
    line([corner, corner+width, corner+width+height, corner+height, corner], 2)
    line([p,q], 2, True)
    line([q,p+dx], 2, True)
    add_arrow(p, dx, "dx", 2)
    for point in (p, q, p+dx):
        add_point(point, panel=2)
    label(p, "x(u,v)", 2,-10,-35)
    label(p+dx, "x(u,v)+dx", 2,38,40)
    label(q, "x(u+du,v+dv)", 2,15,-35)
    d.fig.update_layout(width=1500, height=680)
    d.fig.update_scenes(camera=dict(eye=dict(x=0,y=0,z=2),up=dict(x=0,y=1,z=0)))
    return d.fig


def figure_4_17():
    """곡면 조각과 넓이를 근사하는 두 접벡터."""
    d = Drawing("그림 4.17 · 곡면의 면적요소")
    add_surface, add_point = d.surface, d.point

    def line(points, dashed=False):
        d.curve(points, width=2, dash="dash" if dashed else None)

    def label(point, text, x, y):
        d.fig.layout.scene.annotations += (dict(zip("xyz",point),text=text, showarrow=False,
                                                xshift=x*0.28, yshift=y*0.28),)

    def add_arrow(point, vector, text):
        d.arrow(point, vector)
        label(point+vector, text, -95, 85 if text == "Δxᵤ" else -40)

    # 좌표곡선과 경계선을 모두 같은 곡면 위에 놓는다.
    def graph(x, y):
        return xyz(x, y, 0.24*x + 0.42*y - 0.13*x*x - 0.18*y*y)

    def surface(u, v):
        x = 1.18*u + 0.63*v + 0.17*v*v - 0.16*u*v - 0.04*u*u
        y = -0.23*u + 0.88*v - 0.18*u*u - 0.08*u*v - 0.06*v*v
        return graph(x, y)

    du, dv = 1., 1.
    u, v = grid((0, du), (0, dv), 101)
    patch = surface(u, v)
    add_surface(patch)
    P, Q, R, T = patch[0,0], patch[-1,0], patch[-1,-1], patch[0,-1]

    # 교재에서 실선과 점선이 만나는 양 끝을 기준으로 외곽을 잇는다.
    def boundary(knots, dashed=False):
        knots = np.asarray(knots, float)
        extended = np.vstack([2*knots[0]-knots[1], knots, 2*knots[-1]-knots[-2]])
        t = np.linspace(0, 1, 61)[:,None]
        arcs = []
        for i in range(len(knots)-1):
            a,b,c,d = extended[i:i+4]
            arcs.append(b + 0.5*t*((c-a) + t*((2*a-5*b+4*c-d) + t*(3*b-a-3*c+d))))
        x, y = np.vstack(arcs).T
        line(graph(x, y), dashed)
        return np.column_stack((x,y))

    left, right = (-1.46,-0.73), (3.33,0.17)
    top = boundary([left, (-1.50,-0.39), (-1.17,0.20), (-0.50,0.91), (0.29,1.35),
              (1.18,1.47), (2.07,1.32), (2.84,0.94), (3.24,0.52), right])
    bottom = boundary([left, (-1.10,-0.86), (-0.30,-0.91), (0.61,-0.98), (0.77,-1.13),
              (0.79,-1.75), (1.19,-2.00), (1.78,-1.85), (2.05,-1.15),
              (2.56,-0.46), (3.13,-0.06), right], True)

    # 각 좌표곡선을 외곽선과 만나는 곳까지 연장한다.
    border = np.vstack([top, bottom[::-1]])
    def coordinate_curve(f):
        def inside(t):
            x, y = f(t)[:2]
            a, b = border[:-1], border[1:]
            crossing = (a[:,1] > y) != (b[:,1] > y)
            a, b = a[crossing], b[crossing]
            hits = a[:,0] + (y-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1])
            return np.count_nonzero(hits > x) % 2

        def endpoint(direction):
            near, far = 0.5, 0.5 + direction*2.5
            for _ in range(36):
                mid = (near+far)/2
                if inside(mid):
                    near = mid
                else:
                    far = mid
            return near

        line(f(np.linspace(endpoint(-1), endpoint(1), 301)))

    for v0 in (0., dv):
        coordinate_curve(lambda t: surface(t, v0))
    for u0 in (0., du):
        coordinate_curve(lambda t: surface(u0, t))

    # P에서의 편미분에 매개변수 증분을 곱한다.
    xu = np.array([1.18,-0.23,0.24*1.18-0.42*0.23])
    xv = np.array([0.63,0.88,0.24*0.63+0.42*0.88])
    add_arrow(P, du*xu, "Δxᵤ")
    add_arrow(P, dv*xv, "Δxᵥ")
    for point, name, coords, dx, dy, sx, sy in [
        (P, "P", "x(u,v)", 10,-43, 26,-110),
        (Q, "Q", "x(u+Δu,v)", 0,-49, 102,-114),
        (R, "R", "x(u+Δu,v+Δv)", 61,20, 168,-62),
        (T, "T", "x(u,v+Δv)", 12,59, 235,12),
    ]:
        add_point(point)
        label(point, name, dx, dy)
        label(point, coords, sx, sy)
    d.fig.update_layout(width=1100, height=800)
    d.fig.update_scenes(camera=dict(eye=dict(x=0,y=0,z=2),up=dict(x=0,y=1,z=0)))
    return d.fig


def figure_4_18():
    """단위법선의 미분과 접평면."""
    d = Drawing("그림 4.18 · 단위법선의 변화")
    add_arrow, add_curve, add_point = d.arrow, d.curve, d.point
    def add_surface(points):
        d.surface(points, opacity=0.55 if points.shape[0]==2 else 1)
    def line(points):
        d.curve(points, width=2)
    def label(point, text, x, y):
        d.fig.layout.scene.annotations += (dict(zip("xyz",point), text=text, showarrow=False,
                                                xshift=x/4, yshift=y/4),)

    # 원점에서 높이 함수의 헤세 행렬은 -A이다.
    A = np.array([[0.65, 0.88], [0.88, 1.36]])

    def surface(u, v):
        q = A[0,0]*u*u + 2*A[0,1]*u*v + A[1,1]*v*v
        return xyz(u, v, (1 - np.sqrt(1 + 3*q))/3)

    # 접평면 아래로 드러나는 곡면 조각
    s, t = grid((0, 1), (0, 1), 161)
    u = -1.00 + 1.73*s + 1.39*t
    v = -0.54 - 0.68*s + 2.21*t + 1.42*s*(1-s) - 0.53*t*(1-t)
    patch = surface(u, v)
    add_surface(patch)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        add_curve(edge, width=2.4)

    a = np.array([-1.17, -0.54, 0.])
    b = np.array([2.38, 0.40, 0.])
    c = np.array([0.58, 1.55, 0.])
    plane = np.array([[a, a+c], [a+b, a+b+c]])
    add_surface(plane)
    line([a, a+b, a+b+c, a+c, a])

    # U = (-f_u,-f_v,1)/‖(-f_u,-f_v,1)‖이고 원점에서 ∇f = 0이다.
    p = np.zeros(3)
    normal = np.array([0., 0., 1.])
    dx = np.array([0.74, 0., 0.])
    dU = np.r_[A @ dx[:2], 0.]
    for tangent in (dx, dU):
        side = 0.14*tangent/np.linalg.norm(tangent)
        line([side, side+0.14*normal, 0.14*normal])
    add_point(p)
    add_arrow(p, normal, "U")
    add_arrow(p, dx, "dx")
    add_arrow(p, dU, "dU")
    label(p, "x", -5, -50)
    d.fig.update_layout(width=1100, height=800)
    d.fig.update_scenes(camera=dict(eye=dict(x=0,y=-1.388,z=1.44),up=dict(x=0,y=0.72,z=0.694)))
    return d.fig


def figure_4_19():
    """접평면까지의 거리."""
    d = Drawing("그림 4.19 · 접평면까지의 거리")
    add_arrow, add_curve, add_point = d.arrow, d.curve, d.point
    def add_surface(points):
        d.surface(points, opacity=0.55 if points.shape[0]==2 else 0.46)
    def line(points, dashed=False):
        d.curve(points, width=2, dash="dash" if dashed else None)
    def label(point, text, x, y):
        d.fig.layout.scene.annotations += (dict(zip("xyz",point), text=text, showarrow=False,
                                                xshift=x/4, yshift=y/4),)

    # 위로 열린 이차곡면을 비스듬히 잘라 낸다.
    def surface(x, w):
        return xyz(x, w + 0.64*x, 0.34*x*x + 0.82*w*w)

    u, v = grid((0,1), (0,1), 161)
    x = -2.01 + 2.37*u + 1.05*v + 0.51*u*v
    w = -0.11 - 1.45*u + 1.51*v - 0.06*u*v
    w += 4*u*(1-u)*(0.64*v-0.32) + 4*v*(1-v)*(0.21-0.52*u)
    w = 1.5*np.tanh(1.04*w)
    patch = surface(x,w)
    add_surface(patch)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        line(edge, True)

    # 원점에서의 접평면은 z=0이다.
    a = np.array([-2.55,-2.85,0.])
    b = np.array([3.7,0.,0.])
    c = np.array([1.10,8.50,0.])
    plane = np.array([[a,a+c],[a+b,a+b+c]])
    add_surface(plane)
    add_curve([a,a+b,a+b+c,a+c,a], width=2.5)

    p = np.zeros(3)
    normal = np.array([0.,0.,1.])
    q = surface(0.96,-0.64*0.96)
    # q에서 법선에 내린 수선의 발 h까지, p에서 잰 길이가 d이다.
    height = (q-p) @ normal
    h = p + height*normal
    add_arrow(p, normal, "U")
    add_arrow(p, q-p)
    add_point(p)
    add_point(q)
    line([h,q])
    e = 0.10*(q-h)/np.linalg.norm(q-h)
    f = 0.10*normal
    line([h+e,h+e-f,h-f])
    label(p, "p", 0,-42)
    label(q, "q", 26,39)
    label((p+h)/2, "d", -65,0)

    # 괄호의 양 끝은 p와 h 높이에 맞춘다.
    t = np.linspace(0,1,100)
    gap = 0.045 + 0.032*np.exp(-((t-0.5)/0.06)**2)
    gap -= 0.035*(np.exp(-t/0.04)+np.exp((t-1)/0.04))
    line(xyz(-gap, 0, t*height))
    d.fig.update_layout(width=1100, height=800)
    d.fig.update_scenes(camera=dict(eye=dict(x=0,y=-1.967,z=0.36),up=dict(x=0,y=0.18,z=0.984)))
    return d.fig


def figure_4_20():
    """타원점, 쌍곡점, 포물점에서 접평면과 곡면이 만나는 모습."""
    d = Drawing("그림 4.20 · 곡면의 점 분류", ("", "", ""))
    add_point, add_arrow, add_curve = d.point, d.arrow, d.curve

    def add_surface(points, panel, opacity=0.68):
        d.surface(points, panel, opacity=opacity)

    def hidden_edge(edge, panel):
        d.curve(edge, panel, dash="dash", width=1.5)

    def point_label(p, panel):
        scene = d.fig.layout["scene" if panel == 1 else f"scene{panel}"]
        scene.annotations += (dict(x=0,y=0,z=0,text="p",showarrow=False,
                                   xshift=11 if panel==2 else 0, yshift=-14),)

    p = np.zeros(3)
    for panel in (1,2,3):
        # 안장면에서는 접평면의 앞쪽을 짧게 자른다.
        a = np.array([-1.8, -0.54 if panel == 2 else -2.04, 0.])
        b = np.array([2.76, 0., 0.])
        c = np.array([0.70, 4.66, 0.])
        plane = np.array([[a,a+c], [a+b,a+b+c]])
        add_surface(plane, panel, opacity=0.01)
        for edge in (plane[0], plane[1], plane[:,0], plane[:,1]):
            add_curve(edge, panel, width=3.0)
            hidden_edge(edge, panel)
        add_point(p, panel=panel)
        point_label(p, panel)
        add_arrow(p, (0,0,1), "U", panel)

    # (1) 타원적 포물면은 원점에서만 접평면에 닿는다.
    r, t = grid((0, 0.97), (0, 2*np.pi), 161)
    bowl = xyz(r*np.cos(t), r*np.sin(t), 1.67*r**2)
    add_surface(bowl, 1)
    add_curve(bowl[-1], 1, width=3.2)

    # (2) 안장면의 높이는 s와 t 방향에서 부호가 바뀐다.
    s, w = grid((-1.04, 1.04), (-1, 1), 161)
    t = w*np.sqrt(0.20 + 1.04*s*s)
    saddle = xyz(s+0.48*t, t, 0.71*s*s - 0.66*t*t)
    add_surface(saddle, 2)
    for edge in (saddle[0], saddle[-1], saddle[:,0], saddle[:,-1]):
        add_curve(edge, 2, width=3.0)

    # (3) 포물주면의 모선 t=0 전체가 접평면에 놓인다.
    s, t = grid((-0.70, 0.70), (-0.76, 0.94), 161)
    trough = xyz(s+0.38*t, t, 1.04*t*t)
    add_surface(trough, 3)
    for edge in (trough[0], trough[-1], trough[:,0], trough[:,-1]):
        add_curve(edge, 3, width=3.0)
    hidden_edge(trough[0], 3)
    hidden_edge(trough[:,0], 3)
    add_curve([[-0.70,0,0], [0.70,0,0]], 3, width=2.7)
    d.fig.update_layout(width=1680, height=620)
    d.fig.update_scenes(camera=dict(eye=dict(x=0,y=-1.94,z=0.5),up=dict(x=0,y=0.25,z=0.968)))
    for k in range(3):
        d.fig.add_annotation(x=(k+0.5)/3, y=0, xref="paper", yref="paper",
                             text=f"({k+1})", showarrow=False, font=dict(size=20))
    return d.fig


def figure_4_21():
    """단면원과 윤환면의 타원점, 쌍곡점, 포물점."""
    d = Drawing("그림 4.21 · 윤환면 위 점의 분류", ("", ""))
    add_surface, add_curve, add_arrow, add_text = d.surface, d.curve, d.arrow, d.text

    def mark(point, name, x, y):
        d.point(point, panel=2)
        scene = d.fig.layout.scene2
        scene.annotations += (dict(zip("xyz",point), text=name, showarrow=False,
                                   xshift=x*0.35, yshift=y*0.35),)

    def line(points, dashed=False):
        d.curve(points, 2, width=2, dash="dash" if dashed else None)

    # 왼쪽은 각 u를 읽기 쉽도록 단면을 크게 그린 모식도다.
    R, r = 2., 0.46
    section_r = 0.92
    angle = 0.88
    t = np.linspace(0, TAU, 481)
    center = np.array([R, 0., 0.])
    add_arrow((-0.8,0,0), (4.65,0,0))
    add_arrow((0,0,-1.42), (0,0,3.75))
    add_text((3.79,0,-0.26), "x")
    add_text((-0.20,0,2.20), "z")
    add_curve(torus(0,t,R,section_r), color="#00CACE", width=2.8)
    add_curve([center, torus(0,angle,R,section_r)])
    add_curve(torus(0,np.linspace(0,angle,61),R,0.28))
    add_text((R+0.10,0,0.48), "r")
    add_text((R+0.43,0,0.20), "u")
    s = np.linspace(0,1,161)
    gap = 0.078 + 0.04*np.exp(-((s-0.5)/0.037)**2)
    add_curve(xyz(R*s, 0, -gap*(1-np.exp(-80*s))*(1-np.exp(-80*(1-s)))))
    add_text((R/2,0,-0.42), "R")

    # 교재의 단면각 u가 torus 함수의 두 번째 인수에 해당한다.
    v, u = grid((0,TAU), (0,TAU), 201)
    add_surface(torus(v,u,R,r), 2)
    az, el = 0.50, 0.58
    eye = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.])
    up = np.cross(eye,right)
    for axis, length, name in zip(np.eye(3), (4.8,5.1,4.5), "xyz"):
        tip = length*axis
        add_arrow(np.zeros(3), tip, panel=2)
        add_text(tip + (-0.30*right if name=="x" else -0.23*right if name=="z" else -0.25*up), name, 2)

    # cos u = 0인 두 위도선에서 가우스곡률이 0이다.
    for lat in (np.pi/2, -np.pi/2):
        add_curve(torus(t,lat,R,r), 2, width=2.6)

    v0 = az + 0.47
    direction = np.array([np.cos(v0), np.sin(v0), 0.])
    line([np.zeros(3), 4.05*direction])
    phase = np.arctan2(eye[2], direction@eye)
    for start, hidden in [(phase-np.pi/2, False), (phase+np.pi/2, True)]:
        line(torus(v0,np.linspace(start,start+np.pi,181),R,r), hidden)

    inner = torus(az+np.pi+0.84, 2.56, R,r)
    outer = torus(v0, 0.10, R,r)
    mark(inner, "쌍곡점", -56, -48)
    mark(outer, "타원점", 103, -23)
    top = torus(az+np.pi-0.61, np.pi/2, R,r)
    path = top + (1-s[:,None])*right + (1-s[:,None]**2)*0.69*up
    line(path[:-20])
    add_arrow(path[-21],top-path[-21],panel=2)
    add_text(path[0]+0.64*right+0.05*up, "포물점", 2)
    d.fig.update_layout(width=1500,height=700)
    for col, view in enumerate(([0,-1,0],eye),1):
        camera = dict(eye=dict(zip("xyz",2*np.array(view))), up=dict(x=0,y=0,z=1))
        d.fig.update_scenes(camera=camera, row=1,col=col)
    d.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.46,y=0.1,z=1.18),row=1,col=1)
    return d.fig


def figure_4_22():
    """접촉평면과 법단면에서의 주법선과 곡면의 단위법선."""
    d = Drawing("그림 4.22 · 법곡률과 곡선의 곡률", ("(1)", "(2)"))
    add_arrow, add_curve, add_point = d.arrow, d.curve, d.point

    def add_surface(points, panel, opacity=1.0):
        d.surface(points, panel, opacity=opacity*0.78)

    def line(points, panel):
        d.curve(points, panel, width=3)

    def label(point, text, panel, dx, dy):
        scene = d.fig.layout.scene if panel == 1 else d.fig.layout.scene2
        scene.annotations += (dict(zip("xyz",point), text=text, showarrow=False,
                                   xshift=dx/3, yshift=dy/3),)

    p = np.zeros(3)
    T = np.array([1., 0., 0.])
    U = np.array([0., 0., 1.])
    for panel in (1, 2):
        inclined = panel == 1
        slope = 0.58 if inclined else 0.
        k = 0.17 if inclined else 0.44
        N = unit(np.array([0., -slope, -1.]))
        # 교선의 이차 미분이 (0, -k*slope, -k)이므로 주법선은 N이다.
        def surface(x, y):
            along = x if inclined else x - 0.22*y
            return xyz(x, y, -0.5*k*along*along + 0.045*y*y)

        s, t = grid((-1, 1), (-1, 1), 121)
        if inclined:
            patch = surface(s, 1.29*t+0.09)
        else:
            patch = surface(0.89*s + 0.23*t, 1.05*t-0.04)
        add_surface(patch, panel)
        for edge in (patch[0],patch[-1],patch[:,0],patch[:,-1]):
            add_curve(edge, panel, width=2.6)

        # y = slope*z 를 곡면 방정식에 대입한 뒤 원점을 지나는 근을 택한다.
        x = np.linspace(-1.,1.,301) if inclined else np.linspace(-0.88,0.88,301)
        z = -k*x*x/(1+np.sqrt(1+0.09*slope**2*k*x*x))
        curve = surface(x, slope*z)

        # T와 N이 생성하는 접촉평면. 법단면에서는 이 평면이 U도 포함한다.
        lo, hi = (-0.02, 1.30) if inclined else (-1.43, 0.80)
        a = -1.13*T - lo*N
        b = 2.24*T
        c = -(hi-lo)*N
        plane = np.array([[a,a+c],[a+b,a+b+c]])
        if inclined:
            upper = np.column_stack((x, np.full_like(x, slope*hi*(-N[2])), np.full_like(x, -hi*N[2])))
            plane = np.stack([curve,upper])
            line([curve[0],upper[0],upper[-1],curve[-1]], panel)
        else:
            line([a,a+c,a+b+c,a+b,a], panel)
        add_surface(plane, panel, opacity=0.64)
        label(a+c+(1.61 if inclined else 0.45)*T, "접촉평면", panel, 0, 39)
        label(patch[0,0], "M", panel, -38, -17)

        line(curve, panel)
        add_point(p, panel=panel)
        label(p, "p", panel, 30, -36)
        add_arrow(p, 0.78*T, "T", panel)
        add_arrow(p, U, "U" if inclined else "U(p)", panel)
        add_arrow(p, N, "N", panel)

        if inclined:
            add_arrow(p, -N, "−N", panel)
            corner = 0.15*T
            line([corner, corner-0.15*N, -0.15*N], panel)
            angle = np.linspace(0, np.arccos(N@U), 100)
            arc = xyz(0., -0.32*np.sin(angle), 0.32*np.cos(angle))
            line(arc, panel)
            label(arc[57], "θ", panel, -39, -7)
        else:
            tip = curve[269]
            start = np.array([1.51, 0., -0.63])
            add_arrow(start, tip-start, panel=panel)
            label(start, "법단면 C", panel, 28, -33)
    d.fig.update_layout(width=1450,height=740)
    d.fig.update_scenes(camera=dict(eye=dict(x=1.1,y=-2,z=1.05),up=dict(x=0,y=0,z=1)))
    return d.fig


def figure_4_23():
    """원점에서의 법곡률 κₙ=2cos(2θ)와 방향별 부호."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.075)

    def line(panel, x, y, color=INK, width=2.8):
        fig.add_trace(go.Scatter(x=x,y=y,mode="lines",line=dict(color=color,width=width/1.6),
                                 hoverinfo="x+y" if len(x)>2 else "skip"),1,panel)

    def axis(panel, start, end):
        suffix = "" if panel==1 else "2"
        fig.add_annotation(x=end[0],y=end[1],ax=start[0],ay=start[1],
                           xref="x"+suffix,yref="y"+suffix,axref="x"+suffix,ayref="y"+suffix,
                           text="",showarrow=True,arrowhead=3,arrowwidth=1.4,arrowsize=1.25)

    def text(panel, x, y, formula):
        fig.add_annotation(x=x,y=y,text=formula,showarrow=False,row=1,col=panel)

    def fraction(j):
        return ("−" if j<0 else "") + ("" if abs(j)==1 else str(abs(j))) + "π/4"

    def shade(sign):
        fig.add_trace(go.Scatter(x=[0,sign,sign],y=[0,-1,1],mode="lines",
                      fill="toself",fillcolor="#D5FBFB",line=dict(width=0),hoverinfo="skip"),1,2)

    cyan = "#00CACF"
    roots = np.arange(-1, 8, 2)*np.pi/4
    theta = np.linspace(roots[0], roots[-1], 801)
    curvature = 2*np.cos(2*theta)
    line(1, theta, curvature, cyan, 4)
    axis(1, (-1.36,0), (6.28,0))
    axis(1, (0,-2.95), (0,6.1))
    text(1, 1.41, 5.53, r"κₙ = 2cos 2θ")
    text(1, 6.28, -0.65, r"θ")
    for x, j in zip(roots, (-1,1,3,5,7)):
        line(1, [x,x], [-0.15,0.15])
        text(1, x, 1.02 if j == 7 else -1.03, fraction(j))
    for y in (-2,2):
        line(1, [-0.1,0.1], [y,y])
        text(1, -0.49 if y<0 else -0.34, y, str(y))

    # 점근방향 v=±u를 경계로 |u|>|v|인 두 영역에서 법곡률이 양수다.
    for sign in (-1,1):
        shade(sign)
        line(2, [-1,1], [-sign,sign], cyan, 4)
        text(2, sign*0.63, 0.17, r"κₙ>0")
        text(2, 0.42, sign*0.96, r"κₙ<0")
    axis(2, (-1.43,0), (1.74,0))
    axis(2, (0,-1.35), (0,1.59))
    text(2, 1.67, -0.18, "u")
    text(2, -0.18, 1.52, "v")
    # 오른쪽 아래의 -π/4는 왼쪽 그래프의 7π/4와 같은 방향이다.
    for j, x, y in [(3,-1.02,1.23), (1,1.29,1.20), (5,-1.02,-1.19), (-1,1.42,-0.92)]:
        text(2, x, y, r"θ="+fraction(j))

    fig.update_layout(width=1500,height=620,showlegend=False,template="plotly_white",
                      font=dict(family="Times New Roman",size=24),margin=dict(l=20,r=20,t=20,b=20))
    fig.update_xaxes(visible=False,range=[-1.65,7.0],row=1,col=1)
    fig.update_yaxes(visible=False,range=[-6.0,8.2],row=1,col=1)
    fig.update_xaxes(visible=False,range=[-2.2,2.2],row=1,col=2)
    fig.update_yaxes(visible=False,range=[-1.49,2.03],scaleanchor="x2",row=1,col=2)
    return fig


def figure_4_24():
    """원점의 두 단위 접벡터와 좌표축."""
    d = Drawing("그림 4.24 · 원점에서의 접벡터")
    add_surface = d.surface

    def boundary(edge):
        d.curve(edge, width=2, dash="dash")

    def origin_label(p):
        annotate(p, "P", 6, -17)

    def annotate(p, text, x, y):
        d.fig.layout.scene.annotations += (dict(zip("xyz",p), text=text, showarrow=False,
                                                xshift=x, yshift=y),)

    def add_arrow(start, vector, text, color=INK):
        d.arrow(start, vector, color=color)
        offsets = {"x₁=u":(24,-6), "x₂=v":(25,0), "x₃":(-15,0),
                   "xᵤ":(12,-10), "xᵥ":(-10,-15)}
        annotate(start+vector, text, *offsets[text])

    def surface(u, v):
        return xyz(u, v, 1.65*u**2 + 0.24*(v-0.73*u)**2)

    # 매개변수 평면에서 네 꼭짓점을 잇는 영역을 잘라 낸다.
    s, t = grid((0,1), (0,1), 161)
    u = 0.13 - 0.71*s + 0.74*t - 0.03*s*t
    v = -1.525 + 0.02*s + 2.9*t + 0.70*s*t
    bend = 4*s*(1-s)*(0.08*t-0.04) + 4*t*(1-t)*(0.10-0.33*s)
    u += bend
    v += 0.73*bend
    patch = surface(u,v)
    add_surface(patch)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        boundary(edge)

    # 원점에서 높이의 두 편미분은 0이다.
    p = surface(0.,0.)
    xu, xv, vertical = np.eye(3)
    add_arrow(xu, 1.30*xu, "x₁=u")
    add_arrow(xv, 1.02*xv, "x₂=v")
    add_arrow(p, 1.36*vertical, "x₃")
    add_arrow(p, xu, "xᵤ", color="#00C9D3")
    add_arrow(p, xv, "xᵥ", color="#00C9D3")
    origin_label(p)
    d.fig.update_layout(width=1200, height=760)
    d.fig.update_scenes(camera=dict(eye=dict(x=1.75,y=1.25,z=0.88)))
    return d.fig


def indicatrix(d, L, N, panel=1):
    """Lx²+Ny²=±1을 유한한 절단 범위에서 정확히 매개화."""
    t = np.linspace(0, TAU, 400)
    if L*N > 0:
        d.curve(xyz(np.cos(t)/np.sqrt(abs(L)), np.sin(t)/np.sqrt(abs(N)), 0), panel, ACCENT, 5)
    elif L*N < 0:
        t = np.linspace(-1.5, 1.5, 240)
        for sign in [-1, 1]:
            d.curve(xyz(sign*np.cosh(t)/np.sqrt(abs(L)), np.sinh(t)/np.sqrt(abs(N)), 0), panel, ACCENT, 5)
            d.curve(xyz(np.sinh(t)/np.sqrt(abs(L)), sign*np.cosh(t)/np.sqrt(abs(N)), 0), panel, "#aa6677", 5)
        t = np.linspace(-1.5, 1.5, 100)
        for sign in [-1, 1]:
            d.curve(xyz(t, sign*np.sqrt(abs(L/N))*t, 0), panel, dash="dash", width=2)
    else:
        t = np.linspace(-1.6, 1.6, 80)
        for sign in [-1, 1]:
            d.curve(xyz(sign/np.sqrt(L), t, 0), panel, ACCENT, 5)
    d.axes(2.1, panel, ("x₁", "x₂", ""))
    d.fig.update_scenes(camera=dict(eye=dict(x=0, y=0, z=2.5), up=dict(x=0, y=1, z=0)), row=1, col=panel)


def figure_4_25():
    """뒤팽의 지시곡선과 주방향."""
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.018)

    def line(panel, x, y, color=INK, width=2.8):
        fig.add_trace(go.Scatter(x=x,y=y,mode="lines",line=dict(color=color,width=width/1.6),
                                 hoverinfo="x+y" if len(x)>2 else "skip"),1,panel)

    def axis(panel, start, end):
        suffix = "" if panel==1 else str(panel)
        fig.add_annotation(x=end[0],y=end[1],ax=start[0],ay=start[1],
                           xref="x"+suffix,yref="y"+suffix,axref="x"+suffix,ayref="y"+suffix,
                           text="",showarrow=True,arrowhead=3,arrowwidth=1.4,arrowsize=1.25)

    def text(panel, x, y, formula):
        fig.add_annotation(x=x,y=y,text=formula.replace("x_1","x₁").replace("x_2","x₂"),showarrow=False,row=1,col=panel)

    def leader(panel, start, control, end):
        t = np.linspace(0, 1, 81)[:,None]
        path = (1-t)**2*start + 2*t*(1-t)*control + t**2*end
        line(panel, *path[:-8].T, width=2.1)
        axis(panel, path[-9], end)

    for panel, degrees in enumerate((29, 20, -30), 1):
        angle = np.deg2rad(degrees)
        e1 = np.array([np.cos(angle), np.sin(angle)])
        e2 = np.array([-np.sin(angle), np.cos(angle)])
        left, right, bottom = [(1.81,1.94,1.56), (2.06,2.26,1.57), (1.75,1.71,1.46)][panel-1]
        axis(panel, (-left,0), (right,0))
        axis(panel, (0,-bottom), (0,2.10))
        text(panel, right-0.05, -0.19, "x_1")
        text(panel, -0.20, 2.06, "x_2")
        text(panel, 0, -1.96, f"({panel})")

        # 좌표축은 고정하고 지시곡선과 두 주방향을 함께 돌린다.
        def curve(s, t):
            points = np.asarray(s)[:,None]*e1 + np.asarray(t)[:,None]*e2
            line(panel, *points.T, color="#00C8D2", width=4.2)

        if panel == 1:
            t = np.linspace(0, 2*np.pi, 401)
            curve(1.65*np.cos(t), 0.65*np.sin(t))
            spans = [(-1.93,2.0), (-1.30,1.93)]
        elif panel == 2:
            # s²/a² − t²/b² = ±1의 두 공액쌍곡선
            t = np.linspace(-1.40, 1.40, 301)
            for sign in (-1,1):
                curve(sign*0.85*np.cosh(t), 0.5*np.sinh(t))
                curve(0.85*np.sinh(t), sign*0.5*np.cosh(t))
                # 두 공액쌍곡선이 공유하는 점근선
                direction = 0.85*e1 + sign*0.5*e2
                line(panel, *np.outer([-2.13, 2.13], direction).T, width=2.6)
            spans = [(-2.0,1.87), (-1.51,1.89)]
        else:
            # 법곡률이 0인 주방향과 평행한 두 직선
            for sign in (-1,1):
                curve([-1.65,1.45], [sign*0.40]*2)
            spans = [(-1.65,1.45), (-1.34,1.56)]

        for e, span in zip((e1,e2), spans):
            line(panel, *(np.array(span)[:,None]*e).T, width=4.3)

        x,y = [(0.92,1.57),(1.08,1.84),(1.31,0.76)][panel-1]
        text(panel, x, y, "주방향")
        start = np.array([x-0.46,y])
        leader(panel, start, np.array([x-0.94,y]), (1.36 if panel!=3 else 0.82)*e2)
        leader(panel, start-[0,0.06], np.array([x-0.95,y-0.28]), (0.41 if panel!=2 else 0.52)*e1)

    fig.update_layout(width=1740,height=590,showlegend=False,template="plotly_white",
                      font=dict(family="Times New Roman",size=21),margin=dict(l=15,r=15,t=15,b=15))
    for panel in range(1,4):
        axis_name = "x" if panel==1 else f"x{panel}"
        fig.update_xaxes(visible=False,range=[-2.38,2.48],row=1,col=panel)
        fig.update_yaxes(visible=False,range=[-2.29,2.39],scaleanchor=axis_name,row=1,col=panel)
    return fig


def figure_4_26():
    """그림 4.26. z = u² − v²의 원점에서 본 뒤팽의 지시곡선."""
    fig = go.Figure()

    def line(x, y, color=INK, width=3):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width/2))

    def arrow(start, end):
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1],
                           xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=3, arrowwidth=1.5, arrowsize=1.5)

    def dot(x, y):
        fig.add_scatter(x=[x], y=[y], mode="markers", marker=dict(size=15, color=INK))

    def text(x, y, formula):
        fig.add_annotation(x=x, y=y, text=formula, showarrow=False)

    # 법곡률이 0인 두 방향이 공액쌍곡선의 공통 점근선이다.
    arrow((-2.32, 0), (2.66, 0))
    arrow((0, -1.78), (0, 2.00))
    text(2.58, -0.18, "x₁")
    text(-0.22, 1.92, "x₂")
    a = 1 / np.sqrt(2)
    t = np.linspace(-1.46, 1.46, 401)
    u, v = a*np.cosh(t), a*np.sinh(t)
    for sign in (-1, 1):
        line([-1.51, 1.51], [-1.51*sign, 1.51*sign])
        line(sign*u, v, "#00C8D2", 4)
        line(v, sign*u, "#00C8D2", 4)
        text(sign*1.72, 0.58, r"κₙ >0")
        text(-0.62, sign*1.39, r"κₙ <0")
    text(1.96, 1.61, "x₂=x₁")
    text(2.03, -1.61, "x₂=-x₁")

    # 양의 두 반축 위에 주곡률의 절댓값으로 정해지는 꼭짓점을 표시한다.
    for x, y in ((a, 0), (0, a)):
        dot(x, y)
    arrow((0.52, 1.58), (0.05, a+0.06))
    arrow((1.15, 0.20), (a+0.08, 0.04))
    text(0.81, 1.78, r"(0, 1/√2)")
    text(1.78, 0.22, r"(1/√2, 0)")

    fig.update_layout(width=1000, height=760, template="plotly_white", showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0), font=dict(family="Times New Roman", size=35, color=INK))
    fig.update_xaxes(visible=False, range=[-2.59, 2.93])
    fig.update_yaxes(visible=False, range=[-1.99, 2.21], scaleanchor="x")
    return fig


def figure_4_27():
    """그림 4.27. z = u² − 2v²의 원점에서 본 뒤팽의 지시곡선."""
    fig = go.Figure()

    def line(x, y, color=INK, width=3):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width/2))

    def arrow(start, end):
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1],
                           xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=3, arrowwidth=1.5, arrowsize=1.5)

    def dot(x, y):
        fig.add_scatter(x=[x], y=[y], mode="markers", marker=dict(size=12, color=INK))

    def text(x, y, formula):
        fig.add_annotation(x=x, y=y, text=formula, showarrow=False)

    line([-2.28, 0.96], [0, 0], width=2.4)
    arrow((1.64, 0), (3.12, 0))
    arrow((0, -2.13), (0, 2.57))
    text(3.08, -0.30, "x₁")
    text(-0.17, 2.42, "x₂")

    # 주곡률 2, -4에서 두 꼭짓점까지의 거리가 정해진다.
    a, b = 1 / np.sqrt(2), 0.5
    t = np.linspace(-1.73, 1.73, 401)
    u, v = np.cosh(t), np.sinh(t)
    x = np.array([-2.1, 2.1])
    for sign in (-1, 1):
        line(x, sign*(b/a)*x)
        line(sign*a*u, b*v, "#00C8D2", 4)
        line(a*v, sign*b*u, "#00C8D2", 4)

    dot(a, 0)
    dot(0, b)
    text(0.40, 1.05, r"(0,½)")
    text(1.30, 0, r"(1/√2,0)")
    text(2.18, 1.91, r"x₂=(1/√2)x₁")
    text(2.25, -1.88, r"x₂=-(1/√2)x₁")

    fig.update_layout(width=1200, height=660, template="plotly_white", showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0), font=dict(family="Times New Roman", size=34, color=INK))
    fig.update_xaxes(visible=False, range=[-2.49, 3.33])
    fig.update_yaxes(visible=False, range=[-2.45, 2.89], scaleanchor="x", scaleratio=0.60)
    return fig


def figure_4_28():
    """그림 4.28. 음의 가우스곡률을 갖는 나선면과 안장곡면."""
    d = Drawing("", ("(1)", "(2)"))
    # 나선면의 모선은 z축을 중심으로 돌면서 일정한 속도로 올라간다.
    b = 0.255
    stop = 2.75 * np.pi
    cyan = "#00C8D2"

    def helicoid(u, v):
        return xyz(u*np.cos(v), u*np.sin(v), b*v)

    v = np.linspace(0, stop, 501)
    d.curve(helicoid(0.34, v), 1, cyan, 5)
    d.curve(helicoid(1, v), 1, cyan, 5)
    for angle in np.linspace(0, stop, 18)[1:]:
        d.curve(helicoid(np.array([0.34, 1]), angle), 1, cyan, 4)

    def axes(panel, lengths, hidden):
        for direction, label, length, cut in zip(np.eye(3), "xyz", lengths, hidden):
            start = cut * direction
            if cut:
                d.curve([np.zeros(3), start], panel, width=3, dash="dash")
            d.arrow(start, (length-cut)*direction, label, panel)

    axes(1, (1.78, 1.46, 2.65), (1, 0, b*stop))

    # z=xy를 주방향 좌표로 나타내고 양 끝에서 폭을 넓힌다.
    s, t = grid((-0.84, 0.84), (-1.0, 1.0), 121)
    t *= np.sqrt(0.36 + 0.80*(s/0.84)**2)
    x, y = (s+t)/np.sqrt(2), (s-t)/np.sqrt(2)
    saddle = xyz(x, y, x*y)
    d.surface(saddle, 2, 1.0)
    for edge in (saddle[0], saddle[-1], saddle[:, 0], saddle[:, -1]):
        d.curve(edge, 2, width=3.5)
    axes(2, (1.62, 1.65, 1.18), (0.94, 1.25, 0))
    d.text((-0.06, -0.62, 0.0372), "M", 2)

    for panel, eye in enumerate(((0.32, 1, 0.57), (1, -0.60, 0.26)), 1):
        position = 1.32*np.array(eye)/np.linalg.norm(eye)
        camera = dict(eye=dict(zip("xyz", position)), projection=dict(type="orthographic"))
        d.fig.update_scenes(camera=camera, aspectmode="data", row=1, col=panel)
    d.fig.update_layout(width=1300, height=650, margin=dict(l=0, r=0, t=10, b=42))
    for note in d.fig.layout.annotations:
        note.update(y=0, yanchor="top")
    for scene in (d.fig.layout.scene, d.fig.layout.scene2):
        for note in scene.annotations:
            if note.text == "x":
                note.update(xshift=-6, yshift=-16)
    return d.fig
