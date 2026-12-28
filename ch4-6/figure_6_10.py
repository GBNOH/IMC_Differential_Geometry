"""그림 6.10. 손잡이 수와 오일러 지표 (교재 248쪽, 정리 6.15)."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib
from scipy.spatial import Delaunay

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.geometry import xyz
from modules.style import PYVISTA_INK as INK

TAU = 2 * np.pi


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(2700, 960), off_screen=off_screen)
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

    def surface(vertices, faces, shade):
        mesh = pv.PolyData(vertices, np.c_[np.full(len(faces), 3), faces])
        plotter.add_mesh(mesh, scalars=shade, clim=(0, 1), show_scalar_bar=False,
                         cmap=[f"#{i:02x}ffff" for i in range(65, 256)], lighting=False)

    def line(path, equator=False):
        mesh = pv.lines_from_points(path)
        if not equator:
            plotter.add_mesh(mesh, color=INK, line_width=6, lighting=False)
            return
        ink(mesh, width=4)

        def update(camera, event):
            front = (path[:-1] - [-2.82, 0, 0]) @ camera.GetViewPlaneNormal() >= 0
            ids = np.flatnonzero(front | (np.arange(len(front)) % 8 < 5))
            mesh.lines = np.column_stack((np.full(len(ids), 2), ids, ids+1)).ravel()

        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    def label(offset, text):
        actor = vtkBillboardTextActor3D()
        actor.SetInput(text)
        actor.SetPosition(offset, -1.28, 0)
        prop = actor.GetTextProperty()
        prop.SetFontSize(78)
        prop.SetColor(0, 0, 0)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        overlay.AddActor(actor)

    # 구멍마다 중심, 두 반지름, 기울기를 정한다.
    holes = [[], [(0.13, -0.41, 0.42, 0.235, 0.24)],
             [(-0.30, -0.15, 0.17, 0.10, 0.34), (0.38, 0.05, 0.24, 0.14, -0.1)]]
    labels = [r"$\chi(S^2)=2$", r"$\chi(T)=0$", r"$\chi(T^2)=-2$"]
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

    plotter.camera_position = [(-0.1, -0.18, 14), (-0.1, -0.18, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.42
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
