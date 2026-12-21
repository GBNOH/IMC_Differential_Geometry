"""그림 5.4: 바깥 법선의 구면 S=-Id/r, 평면 S=0, 원주면의 주곡률 -1/r,0.

PDF 185쪽, 교재 179쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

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
        window_size=(3000, 1330),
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
        if panel == 2:
            plotter.add_mesh(mesh, color="#CAFFFF", lighting=False)
            return
        x, y, z = mesh.points.T
        shade = z-0.55*x if panel == 1 else x
        palette = [f"#{i:02x}ffff" for i in range(56, 256)]
        plotter.add_mesh(mesh, scalars=shade, cmap=palette, lighting=False, show_scalar_bar=False)
        if panel in (1, 3):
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

    def line(panel, points, dashed=False):
        if dashed:
            if len(points) == 2:
                points = np.linspace(*points, 101)
            count = 19 if len(points) == 101 else 47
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
        prop.SetFontSize(59)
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
    def ring(panel, z, hidden=True):
        # 시점이 바뀌면 뒤쪽 반원의 점선도 함께 돌린다.
        t = np.linspace(0, np.pi, 201)
        actors = []
        actors.append(add(panel, pv.lines_from_points(xyz(np.cos(t), -np.sin(t), z))))
        rear = xyz(np.cos(t), np.sin(t), z)
        for piece in np.array_split(rear, 47 if hidden else 1)[::2]:
            actors.append(add(panel, pv.lines_from_points(piece)))

        def rotate(camera, event):
            x, y, _ = camera.GetViewPlaneNormal()
            angle = np.degrees(np.arctan2(x, -y))
            for actor in actors:
                actor.SetOrientation(0, 0, angle)

        plotter.camera.AddObserver("ModifiedEvent", rotate)

    origin = np.zeros(3)
    vertical = np.array([0., 0., 1.])
    right = np.array([1., 0., 0.])
    normal_label = r"\mathbf{U}(\mathbf{p})"

    # 구면에서는 반지름을 연장한 방향이 바깥 단위법선이다.
    u, w = grid((0, TAU), (-np.pi/2, np.pi/2), 121)
    sheet(1, sphere(u, w))
    ring(1, 0)
    top = np.array([0., 0.31, np.sqrt(1-0.31**2)])

    def meridian(t):
        return np.cos(t)*top + np.sin(t)*right

    line(1, [2*meridian(t) for t in np.linspace(-0.18, 0.74, 151)], True)
    for angle in (0, 0.27, 0.54):
        q = meridian(angle)
        line(1, [origin, q], True)
        arrow(1, q, q, normal_label if angle == 0 else "", -90, -42)
    arrow(1, top, 0.95*right, r"\mathbf{v}", 40, 0)
    label(1, top, r"\mathbf{p}", -30, -43)

    # 평면의 법선은 어느 점에서나 같다.
    x, y = grid((-1.1, 1.1), (-1.18, 1.18), 11)
    plane = xyz(x+0.31*y, y, 0)
    sheet(2, plane)
    for edge in (plane[0], plane[-1], plane[:, 0], plane[:, -1]):
        line(2, edge)
    for i, q in enumerate(((-0.10, 0.10, 0), (-0.43, -0.41, 0),
                           (0.34, -0.32, 0), (0.76, 0.19, 0))):
        q = np.asarray(q)
        dot(2, q)
        arrow(2, q, 0.72*vertical, normal_label if i == 0 else "", 90, 0)
    label(2, (-0.10, 0.10, 0), r"\mathbf{p}", 0, -52)
    label(2, (-1.20, -0.89, 0), r"\pi")

    # 원주면에서 e₁은 원둘레 방향, e₂는 축 방향이다.
    u, z = grid((0, TAU), (-0.93, 1.15), 121)
    sheet(3, xyz(np.cos(u), np.sin(u), z))
    for height in (-0.93, 0, 1.15):
        ring(3, height, height != 1.15)
    p = np.array([0.44, -np.sqrt(1-0.44**2), 0.])
    e1 = np.cross(vertical, p)
    dot(3, origin)
    line(3, [origin, p])
    label(3, p, r"\mathbf{p}", 0, -51)
    arrow(3, p, 0.64*e1, r"\mathbf{e}_1", 61, -8)
    arrow(3, p, 0.64*vertical, r"\mathbf{e}_2", -58, -37)
    arrow(3, p, p, normal_label, 105, -39)

    for i, (center, slope, scale) in enumerate(((0.55, 0.326, 2.21),
                                                (1.08, 0.89, 2.77),
                                                (0.56, 0.33, 2.55))):
        plotter.subplot(0, i)
        target = np.array([0., 0., center])
        plotter.camera_position = [target+[0, -10, 10*slope], target, (0, 0, 1)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
        plotter.add_text(f"({i+1})", position=(455, 30), font="times", font_size=28, color=INK)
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
