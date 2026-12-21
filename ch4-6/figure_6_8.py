"""그림 6.8. 윤환면의 다각형분할 (교재 247쪽, 예제 6.4.2)."""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib

INK = "#202020"
TAU = 2 * np.pi


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(1600, 1150), off_screen=off_screen)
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

    surface = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
    plotter.add_mesh(surface, scalars=shade.ravel(order="F"), lighting=False,
                     cmap=[f"#{i:02x}ffff" for i in range(50, 256)], show_scalar_bar=False)
    plotter.camera_position = [(0, 0, 14), (0, 0, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.92

    def edge(path, normal, near=True):
        mesh = pv.lines_from_points(path)
        ink(mesh, width=4)
        length = np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
        dashed = (length % 0.18 < 0.095) & np.broadcast_to(near, len(path))[:-1]

        def update(camera, event):
            front = normal[:-1] @ camera.GetViewPlaneNormal() >= 0
            ids = np.flatnonzero(front | dashed)
            mesh.lines = np.column_stack((np.full(ids.size, 2), ids, ids+1)).ravel()

        update(plotter.camera, None)
        plotter.camera.AddObserver("ModifiedEvent", update)

    def vertex(point):
        ink(pv.Sphere(radius=0.055, center=point))

    angles = (np.pi/2 + 0.10, 3*np.pi/2 + 0.01)
    t = np.linspace(0, TAU, 1441)
    near = (np.abs(t - angles[0]) < 0.32) | (np.abs(t - angles[1]) < 0.38)
    edge(*partition(t, 0), near)
    edge(*partition(t, np.pi), near)
    for a in angles:
        edge(*partition(a, t))
        for w in (0, np.pi):
            vertex(partition(a, w)[0])

    label = vtkBillboardTextActor3D()
    label.SetInput("T")
    label.SetPosition(-1.84, -1.63, 0)
    prop = label.GetTextProperty()
    prop.SetFontFamilyToTimes()
    prop.ItalicOn()
    prop.SetFontSize(110)
    prop.SetColor(0, 0, 0)
    overlay.AddActor(label)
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
