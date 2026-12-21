"""그림 5.10. 주곡률의 부호에 따른 점의 분류 (교재 188쪽)."""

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


def build_figure(off_screen=False):
    panels = 3
    cells = [(0, 0), (0, 1), (1, 0)]
    plotter = pv.Plotter(
        shape=(2, 2), groups=[(1, [0, 1])],
        off_screen=off_screen,
        window_size=(2400, 1660),
        border=False,
    )
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    overlays = []
    plotter.render_window.SetNumberOfLayers(2)
    for column in range(panels):
        plotter.subplot(*cells[column])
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
        plotter.subplot(*cells[panel-1])
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        x, y, z = mesh.points.T
        shade = (z-0.3*x, y-1.2*x, z+0.5*y)[panel-1]
        palette = [f"#{i:02x}ffff" for i in range(56, 256)]
        plotter.add_mesh(mesh, scalars=shade, cmap=palette, lighting=False, show_scalar_bar=False)
        if panel == 1:
            outline = vtkPolyDataSilhouette()
            outline.SetInputData(mesh.extract_surface().clean(tolerance=1e-8))
            outline.SetCamera(plotter.camera)
            outline.SetEnableFeatureAngle(False)
            outline.SetBorderEdges(False)
            outline.SetDirectionToSpecifiedVector()
            def update(camera, event):
                eye = np.array(camera.GetViewPlaneNormal())
                up = np.array(camera.GetViewUp())
                right = np.cross(up, eye)
                dx, dy, _ = camera.GetViewShear()
                outline.SetVector(*(eye + dx*right + dy*np.cross(eye, right)))
            plotter.camera.AddObserver("ModifiedEvent", update)
            actor = plotter.add_mesh(outline, color=INK, lighting=False, line_width=4)
            overlays[panel-1].AddActor(actor)

    def add(panel, mesh, width=3):
        plotter.subplot(*cells[panel-1])
        actor = plotter.add_mesh(mesh, color=INK, lighting=False, line_width=width,
                                 reset_camera=False, render=False)
        overlays[panel-1].AddActor(actor)
        return actor

    def line(panel, points, dashed=False):
        if dashed:
            if len(points) == 2:
                points = np.linspace(*points, 101)
            count = 9 if len(points) < 50 else 39
            for segment in np.array_split(points, count)[::2]:
                line(panel, segment)
        else:
            add(panel, pv.lines_from_points(np.asarray(points, float)))

    def dot(panel, point):
        add(panel, pv.Sphere(radius=0.04, center=point))

    def label(panel, point, formula, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(54)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[panel-1].AddActor(actor)

    def arrow(panel, start, vector, formula, dx, dy):
        tip = start+vector
        direction = vector/np.linalg.norm(vector)
        line(panel, [start, tip])
        add(panel, pv.Cone(center=tip-0.064*direction, direction=direction,
                           height=0.128, radius=0.041, resolution=24))
        if formula:
            label(panel, tip, formula, dx, dy)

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

    for i, (height, slope, shear, scale) in enumerate((
        (-0.37, 0.30, 0.14, 1.36), (0.16, 0.51, 0.29, 1.48), (0.61, 0.36, 0.49, 1.26)
    )):
        plotter.subplot(*cells[i])
        target = np.array([0., 0., height])
        plotter.camera_position = [target+[0, -10, 0], target, (0, 0, 1)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
        plotter.camera.SetViewShear(shear, slope, 1.)
        center = 600 if i < 2 else 1200
        plotter.add_text(f"({i+1})", position=(center-44, 18), font="times", font_size=23, color=INK)
        for j, sign in enumerate((("<", "<"), (">", "<"), (">", "="))[i]):
            formula = rf"$\kappa_{j+1}(\mathbf{{p}}){sign}0$"
            plotter.add_text(formula, position=(center+(258, 299, 535)[i], 702-86*j),
                             font="times", font_size=24, color=INK)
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
