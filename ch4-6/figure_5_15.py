"""그림 5.15. 원주면과 구면의 맞춤표구장 (교재 217쪽)."""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"
TAU = 2 * np.pi


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def sphere(u, v, r=1):
    """경도 u, 위도 v."""
    return xyz(r * np.cos(v) * np.cos(u), r * np.cos(v) * np.sin(u), r * np.sin(v))


def build_figure(off_screen=False):
    panels = 2
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2400, 1200),
        border=False,
    )
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    overlays = []
    plotter.render_window.SetNumberOfLayers(2)
    for column in range(panels):
        plotter.subplot(0, column)
        overlay = vtkRenderer()
        overlay.SetViewport(*plotter.renderer.GetViewport())
        overlay.SetLayer(1)
        overlay.SetActiveCamera(plotter.camera)
        overlay.SetPreserveColorBuffer(True)
        overlay.SetPreserveDepthBuffer(False)
        overlay.InteractiveOff()
        plotter.render_window.AddRenderer(overlay)
        overlays.append(overlay)


    def sheet(panel, points):
        plotter.subplot(0, panel-1)
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        x, y, z = mesh.points.T
        palette = [f"#{i:02x}ffff" for i in range(155, 255)]
        plotter.add_mesh(mesh, scalars=z-x-0.7*y, cmap=palette,
                         lighting=False, show_scalar_bar=False)
        outline = vtkPolyDataSilhouette()
        outline.SetInputData(mesh.extract_surface().clean(tolerance=1e-8))
        outline.SetCamera(plotter.camera)
        outline.SetEnableFeatureAngle(False)
        outline.SetBorderEdges(False)
        outline.SetDirectionToSpecifiedVector()
        def update(camera, event):
            outline.SetVector(*camera.GetViewPlaneNormal())
        plotter.camera.AddObserver("ModifiedEvent", update)
        actor = plotter.add_mesh(outline, color=INK, lighting=False, line_width=4)
        overlays[panel-1].AddActor(actor)
    def add(panel, mesh, width=3):
        plotter.subplot(0, panel-1)
        actor = plotter.add_mesh(mesh, color=INK, lighting=False, line_width=width,
                                 reset_camera=False, render=False)
        overlays[panel-1].AddActor(actor)
        return actor

    def line(panel, points):
        add(panel, pv.lines_from_points(np.asarray(points, float)))


    def sides(radius):
        actors = [add(1, pv.lines_from_points(xyz(x, 0, np.array([-1.25, 1.19]))))
                  for x in (-radius, radius)]
        def rotate(camera, event):
            x, y, _ = camera.GetViewPlaneNormal()
            for actor in actors:
                actor.SetOrientation(0, 0, np.degrees(np.arctan2(x, -y)))
        plotter.camera.AddObserver("ModifiedEvent", rotate)
        rotate(plotter.camera, None)

    def dashed(panel, start, end):
        for segment in np.array_split(np.linspace(start, end, 120), 19)[::2]:
            line(panel, segment)

    def guide(panel, points):
        normals = points.copy()
        if panel == 1:
            normals[:, 2] = 0
        mesh = pv.lines_from_points(points)
        add(panel, mesh)
        edges = np.arange(len(points)-1)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()

        def update(camera, event):
            front = normals @ camera.GetViewPlaneNormal() >= 0
            keep = front[:-1]
            if panel == 1:
                keep = keep | (length % 0.09 < 0.052)
            visible = edges[keep]
            mesh.lines = np.c_[np.full(len(visible), 2), visible, visible+1].ravel()

        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    def dot(panel, point):
        add(panel, pv.Sphere(radius=0.032, center=point))

    def label(panel, point, formula, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(63)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[panel-1].AddActor(actor)


    def frame(panel, p, vectors):
        offsets = ((55, 26), (58, 0), (53, -28)) if panel == 1 else ((55, 0), (-15, 42), (15, 46))
        for i, (vector, offset) in enumerate(zip(vectors, offsets), 1):
            tip = p + vector
            shaft = pv.lines_from_points(np.array([p, tip]))
            head = pv.Cone(center=tip-0.065*vector, direction=vector,
                           height=0.13, radius=0.04, resolution=32)
            for part in (shaft, head):
                actor = add(panel, part, 6)
                actor.GetProperty().SetColor(0., 0.81, 0.85)
            label(panel, tip, f"E_{i}", *offset)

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

    for i, (center, scale) in enumerate(((0., 1.89), (0.32, 1.81))):
        plotter.subplot(0, i)
        target = np.array([0., 0., center])
        plotter.camera_position = [target+[0, -10, 2.6], target, (0, 0, 1)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
        plotter.add_text(f"({i+1})", position=(555, 18), font="times", font_size=30, color=INK)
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
