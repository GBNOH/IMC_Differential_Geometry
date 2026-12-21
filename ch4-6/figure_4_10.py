"""그림 4.10: 주면 x(u,v)=(a₁(u),a₂(u),v), 모선과 횡단면곡선.

PDF 25쪽, 교재 117쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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
            distance = np.linspace(0, length[-1], 10 * max(1, round(length[-1] / 0.13)) + 1)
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
        formulas = {
            "x(u₀, v)": r"$\mathbf{x}(u_0,v)$",
            "x(u, v₀)": r"$\mathbf{x}(u,v_0)$",
            "x(u₀, v₀)": r"$\mathbf{x}(u_0,v_0)$",
            "C: (α₁(u), α₂(u), 0)": r"$C:(\alpha_1(u),\alpha_2(u),0)$",
        }
        actor.SetInput(formulas.get(label, f"${label}$" if len(label)==1 else label))
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(33)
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
        tip_height = min(0.15, 0.75 * length)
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

    def add_point(position, label="", panel=1, color=INK):
        plotter.subplot(0, panel - 1)
        point = np.asarray(position, float).reshape(1, 3)
        framing_points[panel - 1].append(point)
        actor = plotter.add_points(
            point,
            color=color,
            point_size=12,
            render_points_as_spheres=True,
            reset_camera=False,
            render=False,
        )
        overlays[panel - 1].AddActor(actor)
        if label:
            add_text(position, label, panel)

    # 밑곡선 C를 z축 방향으로 평행이동한 주면이다.
    a, b, center = 2.38, 0.85, 2.26
    def cylinder(u, v):
        return xyz(a*np.cos(u), center+b*np.sin(u), v)

    end = np.pi/2
    height = 2.34
    u0, v0 = 0.84, height/2
    u, v = grid((-end, end), (0, height), 161)
    patch = cylinder(u, v)
    add_surface(patch, opacity=0.88)

    # 화면의 가로 좌표 y - 0.42x가 최소인 모선에서 앞뒤가 갈린다.
    fold = -np.arctan2(b, 0.42*a)
    line(patch[:, -1])
    for level in (0, v0):
        line(cylinder(np.linspace(-end, fold, 90), level), dashed=True)
        line(cylinder(np.linspace(fold, end, 200), level), width=2.4)
    for angle in (fold, u0, end):
        line(cylinder(angle, np.array([0, height])))
    # 뒤쪽 끝 모선은 앞쪽 윗변보다 높은 부분만 보인다.
    front = 2*fold + end
    split = height - 0.44*a*np.cos(front)
    line(cylinder(-end, np.array([0, split])), dashed=True)
    line(cylinder(-end, np.array([split, height])))

    point = cylinder(u0, v0)
    tangent = np.array([-a*np.sin(u0), b*np.cos(u0), 0])
    add_arrow(point, 0.38*tangent)
    add_arrow(point, (0, 0, 0.62))
    add_point(point)
    add_text(point + (0, 0.47, -0.25), "x(u₀, v₀)")
    add_text(cylinder(1.40, 2.06), "M")

    def leader(start, control, tip):
        t = np.linspace(0, 1, 60)[:, None]
        path = (1-t)**2*np.array(start) + 2*t*(1-t)*np.array(control) + t**2*tip
        line(path[:-9], width=1.8)
        direction = tip - path[-10]
        direction -= direction[0] * np.array([1, 0.42, 0.44])
        add_arrow(tip-direction, direction)

    leader((1.59, 2.60, 2.79), (1.59, 2.42, 2.10), cylinder(u0, 1.99))
    add_text((0, 1.98, 2.31), "x(u₀, v)")
    add_text((0, 2.64, 2.31), "모선")
    leader((0, 3.56, 1.39), (0, 3.01, 1.40), cylinder(1.35, v0))
    add_text((0, 4.04, 1.39), "x(u, v₀)")
    add_text((0, 5.06, 1.39), "횡단면곡선")
    leader((0, 3.16, -0.71), (0, 3.01, -0.50), cylinder(1.26, 0))
    add_text((0, 4.34, -0.84), "C: (α₁(u), α₂(u), 0)")

    origin = np.zeros(3)
    add_arrow(origin, (2.71, 0, 0))
    add_arrow(origin, (0, 0, 2.6))
    line([origin, (0, center-np.hypot(b, 0.42*a), 0)])
    add_arrow((0, center+b, 0), (0, 0.90, 0))
    add_text((2.71, -0.13, -0.07), "x")
    add_text((0, 3.94, -0.19), "y")
    add_text((0, -0.15, 2.54), "z")
    target = np.array([0, 2.21, 0.67])
    plotter.camera_position = [target + [38, 0, 0], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.SetViewShear(0.42, 0.44, 1.0)
    plotter.camera.parallel_scale = 2.24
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
