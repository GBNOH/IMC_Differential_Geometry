"""그림 4.4. 정칙 등위면을 점 p 근방에서 그래프로 나타내기 (107쪽)."""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from matplotlib.path import Path as Polygon
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay, cKDTree

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pyvista_tools import (
    add_axis, add_curve, billboard_label, create_plotter, make_overlay_renderer, show_plotter,
)


def project(x, y, z):
    """교재의 사투영에 맞춰 x축을 왼쪽 아래로 기울인다."""
    return np.stack(np.broadcast_arrays(y - 0.866*x, z - 0.5*x, 0.55*x), axis=-1)


def chart(u, v):
    h = 396 - 0.0002*((u-110)**2 + (v-383)**2)
    return project(u, v, h)


def outline(points, count):
    knots = np.vstack([points, points[0]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    return CubicSpline(s, knots, bc_type="periodic")(np.linspace(0, s[-1], count, endpoint=False))


def deformed_torus():
    # 구멍 난 영역의 앞뒷면을 두 테두리에서 붙인다.
    outer = outline([(131,391),(167,317),(278,259),(355,184),(355,117),
                     (398,61),(526,37),(623,115),(645,204),(599,294),
                     (467,364),(362,395),(293,440),(202,451)], 620)
    inner = outline([(202,398),(213,371),(250,354),(288,352),(271,375),(234,394)], 120)
    x, y = np.mgrid[130:650:3, 34:455:3]
    grid = np.c_[x.ravel(), y.ravel()]
    rim = np.vstack([outer, inner])
    tree = cKDTree(rim)

    def inside(p):
        return Polygon(outer).contains_points(p) & ~Polygon(inner).contains_points(p)

    points = np.vstack([rim, grid[inside(grid) & (tree.query(grid)[0] > 2)]])
    faces = Delaunay(points).simplices
    faces = faces[inside(points[faces].mean(axis=1))]
    x, y = points.T
    # p 근방에서 그래프의 높이 식을 역으로 풀어 패치와 곡면을 일치시킨다.
    a = y - 132
    b = x - 227 - (383 - 0.866*110)
    delta = 2*np.clip(a, -65, 65)
    for _ in range(10):
        delta = 2*(np.clip(a, -65, 65) - 0.0002*(delta**2 + (b+0.866*delta)**2))
        delta = np.clip(delta, -160, 160)
    blend = np.clip((np.hypot(x-515,y-132)-69)/65, 0, 1)
    blend = blend**2*(3-2*blend)
    distance = tree.query(points)[0]
    thickness = 135*np.sqrt(1-np.exp(-distance/35))
    depth = (1-blend)*(110+delta) + blend*(140+0.4*(y-250)+0.5*thickness)
    n = len(rim)
    front = project(depth, x-227+0.866*depth, 473-y+0.5*depth)
    back = front[n:].copy()
    back[:,2] -= 0.55*thickness[n:]
    indices = np.arange(len(points))
    indices[n:] += len(back)
    triangles = np.vstack([faces[:,::-1], indices[faces]])
    mesh = pv.PolyData(np.vstack([front, back]), np.c_[np.full(len(triangles),3), triangles])
    if mesh.n_open_edges or mesh.n_points - mesh.n_cells//2 != 0:
        raise ValueError("닫힌 윤환면의 오일러 지표와 경계를 확인하세요.")
    shade = np.exp(-((y-430+0.37*x)/46)**2)
    mesh["shade"] = np.r_[shade, shade[n:]]
    return mesh, [front[:len(outer)], front[len(outer):n]]


def build_figure(off_screen=None):
    plotter = create_plotter((2460,1830), off_screen=off_screen)
    overlay = make_overlay_renderer(plotter)
    labels = make_overlay_renderer(plotter)
    plotter.render_window.SetNumberOfLayers(3)
    labels.SetLayer(2)
    mesh, rims = deformed_torus()
    plotter.add_mesh(mesh, scalars="shade", cmap=[f"#{i:02x}ffff" for i in range(205,114,-1)],
                     lighting=False, show_scalar_bar=False)
    for rim in rims:
        plotter.add_mesh(pv.lines_from_points(rim, close=True).tube(radius=0.94),
                         lighting=False, color="#171717")

    for letter, end, offset in zip("xyz", project(*np.diag([204,446,440])),
                                    [(-44,-6),(-28,-55),(-54,-22)]):
        add_axis(plotter, end, np.linalg.norm(end), tip_length=22, tip_radius=7, width=5)
        billboard_label(plotter, end, letter, size=112, italic=True, offset=offset, front=labels)

    # 하나의 정의역을 평면과 그래프에 각각 그린다.
    t, r = np.meshgrid(np.linspace(0, 2*np.pi, 241), np.linspace(0,1,51))
    u = 110 + 94*r*np.sin(t)
    v = 383 + 54*r*np.sin(t) + 56*r*np.cos(t)
    base, patch = project(u,v,0), chart(u,v)
    for disk in (base, patch):
        actor = plotter.add_mesh(pv.StructuredGrid(*np.moveaxis(disk,-1,0)),
                                 color="#82e3e4", lighting=False)
        overlay.AddActor(actor)
        add_curve(plotter, disk[-1], dashed=True, width=5, front=overlay)
        dot = plotter.add_mesh(pv.Sphere(radius=6, center=disk[0,0]), color="black", lighting=False)
        overlay.AddActor(dot)

    edge = base[-1,:,0]
    for i in [edge.argmin(), edge.argmax(), None]:
        lower, upper = [(d[0,0] if i is None else d[-1,i]) for d in (base, patch)]
        add_curve(plotter, np.linspace(lower,upper,265), dashed=True, width=4, front=overlay)

    def label(p, text, offset):
        billboard_label(plotter, p, text, size=109, front=labels, offset=offset)

    label(base[0,0], r"$(u,v)$", (-54,-78))
    label(base[-1,edge.argmax()], "$D$", (72,-22))
    label(patch[0,0], r"$\mathbf{p}=(u,v,h(u,v))$", (417,28))
    label(patch[0,0], r"$\mathbf{x}(D)$", (-24,212))
    label(rims[1][0], "$M$", (168,-50))
    target = np.array([183,168,0])
    plotter.camera_position = [target+[0,0,1800],target,(0,1,0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 310
    plotter.camera.clipping_range = (10,4000)
    return plotter


if __name__ == "__main__":
    show_plotter(build_figure())
