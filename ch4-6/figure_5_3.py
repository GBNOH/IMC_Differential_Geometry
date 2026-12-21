"""그림 5.3: S_p(v)=-dU_p(v)는 접평면 안의 벡터.

PDF 184쪽, 교재 178쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib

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
        window_size=(1800, 1020),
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


    def sheet(points, color):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        plotter.add_mesh(mesh, color=color, lighting=False, reset_camera=False, render=False)

    def line(points, dashed=False):
        if dashed:
            for chunk in np.array_split(points, 37)[::2]:
                line(chunk)
            return
        actor = plotter.add_mesh(pv.lines_from_points(points), color=INK, line_width=3,
                                 lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)

    def text(point, label, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+label+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(62)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[0].AddActor(actor)

    def arrow(vector, label, dx, dy):
        tip = p + vector
        unit = vector/np.linalg.norm(vector)
        line(np.array([p, tip]))
        head = pv.Cone(center=tip-0.05*unit, direction=unit, height=0.1, radius=0.032)
        actor = plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)
        text(tip, label, dx, dy)
    # 교재의 개념도에 맞춰 원점에서 수평인 곡면을 잡는다.
    p = np.zeros(3)
    v = np.array([0.75, 0., 0.])
    normal = np.array([0., 0., 1.])
    hessian = np.array([[-0.45, 1.2], [1.2, -4.4]])

    def graph_point(x, y):
        # 원점 부근의 곡률을 유지하면서 바깥쪽 경사를 줄인다.
        q = 0.35*x*x - 2.4*x*y + 4.30*y*y
        z = -0.05*(x*x + y*y) - 0.012*(np.sqrt(1 + q/0.012) - 1)
        return xyz(x, y, z - 0.022*x**4 - 0.15*x**4/(1+x**4))

    x, t = grid((-2.36, 1.76), (0, 1), 161)
    back = 0.97 - 0.14*(x+0.3)**2 - 0.33*x
    front = np.interp(x, [-2.36, -1.15, 1.76], [back[0, 0], -1.31, back[-1, 0]])
    front -= np.where(x < -1.15, 1.2*(x+2.36)*(-1.15-x), 0.105*(x+1.15)*(1.76-x))
    surface = graph_point(x, front + t*(back-front))
    a, b = grid((-1.30, 1.30), (-0.90, 0.90), 21)
    plane = xyz(a + 0.38*b, b, 0)

    # 원점에서 위쪽 단위법선을 미분하면 -Hess(f)v가 된다.
    shape = np.r_[hessian @ v[:2], 0.]

    mesh = pv.StructuredGrid(*np.moveaxis(surface, -1, 0))
    plotter.add_mesh(mesh, scalars=mesh.points[:, 0], cmap=[f"#{r:02x}ffff" for r in range(255, 55, -1)],
                     show_scalar_bar=False, lighting=False, render=False)
    sheet(plane, "#CAFDFD")
    line(surface[:, 0])
    rear = surface[:, -1]
    line(rear[:47])
    line(rear[46:141], dashed=True)
    line(rear[140:])
    for edge in (plane[0], plane[-1], plane[:, 0], plane[:, -1]):
        line(edge)

    arrow(normal, r"\mathbf{U}(\mathbf{p})", 95, -25)
    arrow(v, r"\mathbf{v}", 42, 0)
    arrow(shape, r"S_{\mathbf{p}}(\mathbf{v})", -60, 54)
    arrow(-shape, r"\nabla_{\mathbf{v}}\mathbf{U}", 106, 57)
    dot = plotter.add_mesh(pv.Sphere(radius=0.034, center=p), color=INK, lighting=False)
    overlays[0].AddActor(dot)
    text(p, r"\mathbf{p}", -38, -42)
    text((-1.10, -0.45, 0), r"T_{\mathbf{p}}(M)")
    text(graph_point(-1.16, -1.01), "M")

    target = np.array([-0.30, 0, -0.17])
    plotter.camera_position = [target + [0, -8, 6], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.40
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
