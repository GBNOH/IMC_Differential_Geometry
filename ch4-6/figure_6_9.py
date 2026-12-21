"""그림 6.9. 손잡이가 하나인 구면과 윤환면의 연결합 (교재 248쪽)."""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer
import vtkmodules.vtkRenderingMatplotlib

INK = "#202020"
TAU = 2 * np.pi


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(2000, 1000), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    plotter.render_window.SetNumberOfLayers(2)
    overlay = vtkRenderer()
    overlay.SetLayer(1)
    overlay.SetActiveCamera(plotter.camera)
    overlay.SetPreserveColorBuffer(True)
    overlay.InteractiveOff()
    plotter.render_window.AddRenderer(overlay)

    def ink(mesh, color=INK, width=3):
        actor = plotter.add_mesh(mesh, color=color, line_width=width, lighting=False,
                                 reset_camera=False, render=False)
        overlay.AddActor(actor)
        return actor


    def surface(points, shade, sphere=False):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        palette = [f"#{i:02x}ffff" for i in range(66 if sphere else 40, 256)]
        plotter.add_mesh(mesh, scalars=shade.ravel(order="F"), cmap=palette, clim=(0, 1),
                         lighting=False, show_scalar_bar=False)

    def line(path, dashed=False):
        mesh = pv.lines_from_points(path)
        if dashed:
            ids = np.arange(len(path)-1)
            ids = ids[ids % 12 < 7]
            mesh.lines = np.column_stack((np.full(ids.size, 2), ids, ids+1)).ravel()
        ink(mesh, width=3.6)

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
        line(link, dashed=i == 3)

    # 시선과 수직인 대원이 구면의 윤곽이다.
    theta = np.linspace(0, TAU, 501)[:, None]
    outline = pv.lines_from_points(xyz(np.cos(theta[:, 0]), np.sin(theta[:, 0]), 0))
    plotter.add_mesh(outline, color=INK, line_width=3.5, lighting=False)

    def update(camera, event):
        view = np.array(camera.GetViewPlaneNormal())
        right = np.cross(camera.GetViewUp(), view)
        if np.linalg.norm(right) < 1e-10:
            return
        right /= np.linalg.norm(right)
        up = np.cross(view, right)
        outline.points = 1.001*(np.cos(theta)*right + np.sin(theta)*up)

    plotter.camera.AddObserver("ModifiedEvent", update)
    plotter.camera_position = [(0.84, 0, 14), (0.84, 0, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.24
    update(plotter.camera, None)
    return plotter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--png", type=Path, default=os.environ.get("PYVISTA_SCREENSHOT")
    )
    parser.add_argument("--no-show", action="store_true", help="창을 열지 않고 장면을 구성")
    parser.add_argument("--html", type=Path, help="대화형 HTML 저장 (pyvista[jupyter] 필요)")
    args = parser.parse_args()
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
    plotter = build_figure(off_screen=bool(args.png or args.html or args.no_show))
    try:
        if args.html:
            args.html.parent.mkdir(parents=True, exist_ok=True)
            plotter.export_html(str(args.html))
        if args.png or not (args.html or args.no_show):
            plotter.show(screenshot=str(args.png) if args.png else None)
    finally:
        plotter.close()
