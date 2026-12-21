"""그림 4.8: x=(u+v,u-v,u²+v²), v=v₀에서의 u-매개변수곡선.

PDF 23쪽, 교재 115쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"
ACCENT = "#202020"
TAU = 2 * np.pi


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1440, 900),
        border=False,
    )
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    framing_points = [[] for _ in range(panels)]
    surfaces = []
    views = ["oblique"] * panels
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

    def add_surface(points, panel=1, opacity=1.0):
        plotter.subplot(0, panel - 1)
        if isinstance(points, pv.PolyData):
            mesh = points
        else:
            mesh = pv.StructuredGrid(
                *(np.ascontiguousarray(points[..., i]) for i in range(3))
            )
        mesh = mesh.extract_surface().clean(tolerance=1.0e-9)
        surfaces.append(mesh)
        framing_points[panel - 1].append(mesh.points)
        plotter.add_mesh(
            mesh,
            color="#91ECEB",
            smooth_shading=True,
            show_edges=False,
            ambient=0.85,
            diffuse=0.70,
            specular=0.08,
            specular_power=18,
            opacity=opacity,
            reset_camera=False,
            render=False,
        )
        outline = vtkPolyDataSilhouette()
        outline.SetInputData(mesh)
        outline.SetCamera(plotter.camera)
        outline.SetDirectionToSpecifiedVector()
        outline.SetVector(*plotter.camera.GetViewPlaneNormal())
        plotter.camera.AddObserver(
            "ModifiedEvent",
            lambda camera, event, edge=outline: edge.SetVector(
                *camera.GetViewPlaneNormal()
            ),
        )
        outline.SetEnableFeatureAngle(False)
        outline.SetBorderEdges(False)
        plotter.add_mesh(
            outline,
            color="#202020",
            line_width=1.8,
            lighting=False,
            reset_camera=False,
            render=False,
        )

    def add_curve(points, panel=1, color=INK, width=2, dash=None, name=""):
        plotter.subplot(0, panel - 1)
        points = np.asarray(points, float)
        framing_points[panel - 1].append(points)
        if dash:
            # Sample by arc length so two-point construction lines can also be dashed.
            length = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            ]
            distance = np.linspace(0, length[-1], 10 * max(1, round(length[-1] / 0.27)) + 1)
            points = np.column_stack(
                [np.interp(distance, length, axis) for axis in points.T]
            )
        indices = np.arange(len(points) - 1)
        if dash:
            indices = indices[indices // 5 % 2 == 0]
        line = pv.PolyData()
        line.points = points
        line.lines = np.c_[np.full(len(indices), 2), indices, indices + 1].ravel()
        return plotter.add_mesh(
            line,
            color=color,
            line_width=width,
            lighting=False,
            reset_camera=False,
            render=False,
        )

    def add_text(position, label, panel=1):
        plotter.subplot(0, panel - 1)
        position = np.asarray(position, float)
        framing_points[panel - 1].append(position.reshape(1, 3))
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position)
        actor.SetInput(label)
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(32)
        prop.SetColor(0.12, 0.12, 0.12)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        overlays[panel - 1].AddActor(actor)

    def set_font(prop):
        for filename in [
            os.environ.get("FIGURE_FONT"),
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "C:/Windows/Fonts/malgun.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ]:
            if filename and Path(filename).is_file():
                prop.SetFontFamilyAsString("File")
                prop.SetFontFile(filename)
                return
        prop.SetFontFamilyToTimes()

    def add_arrow(origin, vector, label="", panel=1, color=INK):
        origin, vector = np.asarray(origin, float), np.asarray(vector, float)
        length = np.linalg.norm(vector)
        if length < 1e-10:
            return
        direction = vector / length
        tip_height = min(0.27, 0.42 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 2)
        overlays[panel - 1].AddActor(shaft)
        cone = pv.Cone(
            center=end - 0.5 * tip_height * direction,
            direction=direction,
            height=tip_height,
            radius=0.23 * tip_height,
            resolution=32,
        )
        tip = plotter.add_mesh(
            cone, color=color, lighting=False, reset_camera=False, render=False
        )
        overlays[panel - 1].AddActor(tip)
        framing_points[panel - 1].append(end.reshape(1, 3))
        if label:
            add_text(end + 0.08 * vector, label, panel)

    def line(points, dashed=False, width=2):
        overlays[0].AddActor(add_curve(points, dash=dashed, width=width))

    def surface(u, v):
        return xyz(u + v, u - v, u**2 + v**2)

    # v를 고정하면 x-y=2v₀이고, u만 변할 때의 궤적은 포물선이다.
    v0 = 0.82
    height = 2.32
    r, angle = grid((0, np.sqrt(height)), (0, TAU), 181)
    bowl = surface(r * np.cos(angle), r * np.sin(angle))
    add_surface(bowl, opacity=0.96)
    line(bowl[-1], dashed=True, width=1.7)

    s, h = grid((-3.10, 5.38), (-1.95, 2.94), 2)
    plane = xyz(s + v0, s - v0, h)
    add_surface(plane, opacity=0.36)
    for edge in (plane[0], plane[-1], plane[:, 0], plane[:, -1]):
        line(edge, width=1.65)

    # 시선과 포물면의 법선 (-x,-y,1)이 수직인 지점에서 실선과 점선을 나눈다.
    limit = np.sqrt(height - v0**2)
    split = (0.35 - 0.58 * v0) / 1.42
    line(surface(np.linspace(-limit, split, 180), v0), dashed=True, width=2.4)
    line(surface(np.linspace(split, limit, 180), v0), width=3.0)

    origin = np.zeros(3)
    line([origin, [6.8, 0, 0]], dashed=True)
    add_arrow((6.8, 0, 0), (1.25, 0, 0))
    add_arrow(origin, (0, 4.8, 0))
    line([origin, [0, 0, height]], dashed=True)
    add_arrow((0, 0, height), (0, 0, 4.55 - height))
    add_text((8.5, 0, 0), r"$x$")
    add_text((0, 4.68, -0.33), r"$y$")
    add_text((0, -0.31, 4.42), r"$z$")
    add_text((0, 4.08, 2.31), r"$z=\frac{1}{2}(x^2+y^2)$")
    add_text((0, 3.22, -4.06), r"$x-y=2v_0$")

    # 설명선의 끝은 실제 교선 위에 둔다.
    end = surface(0.06, v0)
    start = np.array([0, -3.48, -1.22])
    t = np.linspace(0, 1, 100)[:, None]
    leader = (1-t)**2 * start + 2*t*(1-t)*[0, -1.68, -1.22] + t**2 * end
    line(leader[:-23], width=1.6)
    add_arrow(leader[-24], end - leader[-24])
    add_text((0, -7.67, -1.22), r"$\mathbf{x}(u,v_0)$")
    add_text((0, -5.41, -1.22), "u-매개변수곡선")

    target = np.array([0, -1.19, 0.08])
    plotter.camera_position = [target + [38, 0, 0], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.SetViewShear(0.42, 0.35, 1.0)
    plotter.camera.parallel_scale = 5.55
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
