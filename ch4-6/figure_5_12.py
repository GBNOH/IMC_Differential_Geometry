"""그림 5.12. 평면, 구면, 원주면의 측지선 (교재 196쪽)."""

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
    panels = 3
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(3000, 1240),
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
        if panel == 1:
            plotter.add_mesh(mesh, color="#CAFFFF", lighting=False)
            return
        x, y, z = mesh.points.T
        shade = z-0.55*x if panel == 2 else x
        palette = [f"#{i:02x}ffff" for i in range(56, 256)]
        plotter.add_mesh(mesh, scalars=shade, cmap=palette, lighting=False, show_scalar_bar=False)
        if panel in (2, 3):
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

    def path(panel, points, arrows=()):
        normals = points.copy()
        if panel == 3:
            normals[:, 2] = 0
        mesh = pv.lines_from_points(points)
        add(panel, mesh, 4)
        edges = np.arange(len(points)-1)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()
        markers = []
        for fraction in arrows:
            i = round(fraction*(len(points)-1))
            tangent = points[i+1]-points[i-1]
            tangent /= np.linalg.norm(tangent)
            head = pv.Cone(center=points[i]-0.06*tangent, direction=tangent,
                           height=0.12, radius=0.037, resolution=24)
            markers.append((i, add(panel, head)))

        # 곡면의 바깥 법선이 시선과 반대인 구간만 점선으로 바꾼다.
        def update(camera, event):
            front = normals @ camera.GetViewPlaneNormal() >= 0
            visible = edges[front[:-1] | (length % 0.115 < 0.058)]
            mesh.lines = np.c_[np.full(len(visible), 2), visible, visible+1].ravel()
            for i, actor in markers:
                actor.SetVisibility(bool(front[i]))

        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    def dot(panel, point):
        add(panel, pv.Sphere(radius=0.04, center=point))

    def label(panel, point, formula, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(70)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[panel-1].AddActor(actor)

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

    for i, (center, slope, scale) in enumerate(((-0.16, 1., 2.24), (-0.06, 0.32, 1.84),
                                                (-0.03, 0.34, 2.24))):
        plotter.subplot(0, i)
        target = np.array([0., 0., center])
        plotter.camera_position = [target+[0, -10, 10*slope], target, (0, 0, 1)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
        plotter.add_text(f"({i+1})", position=(449, 16), font="times", font_size=29, color=INK)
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
