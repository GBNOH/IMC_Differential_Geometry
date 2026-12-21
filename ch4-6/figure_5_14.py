"""그림 5.14. 곡면의 맞춤표구장 (교재 216쪽, 정의 5.12)."""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"
ACCENT = "#202020"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1800, 1240),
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




    def sheet(points, planar):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        if planar:
            plotter.add_mesh(mesh, color="#DFFFFF", lighting=False, render=False)
        else:
            palette = [f"#{i:02x}ffff" for i in range(125, 256)]
            plotter.add_mesh(mesh, scalars=mesh.points[:, 2], cmap=palette,
                             lighting=False, show_scalar_bar=False, render=False)
            outline = vtkPolyDataSilhouette()
            outline.SetInputData(mesh.extract_surface())
            outline.SetCamera(plotter.camera)
            outline.SetDirectionToSpecifiedVector()
            outline.SetEnableFeatureAngle(False)
            outline.SetBorderEdges(False)

            def update(camera, event):
                eye = -np.asarray(camera.GetDirectionOfProjection())
                right = np.cross(camera.GetViewUp(), eye)
                right /= np.linalg.norm(right)
                dx, dy, _ = camera.GetViewShear()
                outline.SetVector(*(eye + dx*right + dy*np.cross(eye, right)))

            plotter.camera.AddObserver("ModifiedEvent", update)
            plotter.add_mesh(outline, color=INK, lighting=False, line_width=5, render=False)
            update(plotter.camera, None)
        for edge in (points[0], points[-1], points[:, 0], points[:, -1]):
            plotter.add_mesh(pv.lines_from_points(edge), color=INK, line_width=5,
                             lighting=False, render=False)

    def mark(point):
        plotter.render_window.SetNumberOfLayers(3)
        center = vtkRenderer()
        center.SetLayer(2)
        center.SetActiveCamera(plotter.camera)
        center.SetPreserveColorBuffer(True)
        center.InteractiveOff()
        plotter.render_window.AddRenderer(center)
        for size, color in ((35, INK), (23, "white")):
            actor = plotter.add_points(np.array([point]), color=color, point_size=size,
                                       render_points_as_spheres=True, lighting=False, render=False)
            (center if color == "white" else overlays[0]).AddActor(actor)

    def line(points):
        actor = plotter.add_mesh(pv.lines_from_points(points), color=INK, line_width=5,
                                 lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)

    def text(point, label, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+label+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(75)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[0].AddActor(actor)


    def marker(tip, direction):
        head = pv.Cone(center=tip-0.06*direction, direction=direction,
                       height=0.12, radius=0.038, resolution=32)
        actor = plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)

    def arrow(p, vector, label, dx, dy):
        tip = p + vector
        line(np.array([p, tip]))
        marker(tip, vector)
        text(tip, label, dx, dy)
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

    target = np.array([0.18, 0., -0.31])
    plotter.camera_position = [target + [0, -10, 0], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.95
    plotter.camera.SetViewShear(0.29, 0.54, 1.)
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
