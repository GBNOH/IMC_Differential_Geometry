"""그림 4.9: 구면 x=r(cos u cos v, sin u cos v, sin v)의 위선과 경선.

PDF 24쪽, 교재 116쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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
        window_size=(1760, 760),
        border=False,
    )
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    framing_points = [[] for _ in range(panels)]
    surfaces = []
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
            line_width=2.6,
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
            distance = np.linspace(0, length[-1], 10 * max(1, round(length[-1] / (0.26 if panel == 1 else 0.085))) + 1)
            points = np.column_stack(
                [np.interp(distance, length, axis) for axis in points.T]
            )
        indices = np.arange(len(points) - 1)
        if dash:
            indices = indices[indices // 5 % 2 == 0]
        line = pv.PolyData()
        line.points = points
        line.lines = np.c_[np.full(len(indices), 2), indices, indices + 1].ravel()
        actor = plotter.add_mesh(
            line,
            color=color,
            line_width=width,
            lighting=False,
            reset_camera=False,
            render=False,
        )

        plotter.renderer.RemoveActor(actor)
        overlays[panel - 1].AddActor(actor)
        return actor

    def add_text(position, label, panel=1):
        plotter.subplot(0, panel - 1)
        position = np.asarray(position, float)
        framing_points[panel - 1].append(position.reshape(1, 3))
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position)
        formula = label
        formula = formula.replace("₀", "_0").replace("²", "^2").replace("−", "-").replace("π", r"\pi ").replace("𝐱", r"\mathbf{x}")
        actor.SetInput(label if label in ("위선", "경선") else f"${formula}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(26)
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

    def add_point(position, label="", panel=1, color=INK):
        plotter.subplot(0, panel - 1)
        point = np.asarray(position, float).reshape(1, 3)
        framing_points[panel - 1].append(point)
        actor = plotter.add_points(
            point,
            color=color,
            point_size=7,
            render_points_as_spheres=True,
            reset_camera=False,
            render=False,
        )
        overlays[panel - 1].AddActor(actor)
        if label:
            add_text(position, label, panel)

    pi = np.pi
    u0, v0 = 1.35, 0.60
    az, el = 0.99, 0.21
    eye = sphere(az, el)
    right = np.array([-np.sin(az), np.cos(az), 0])
    up = np.cross(eye, right)

    def screen(x, y, panel):
        if panel == 1:
            return np.array([x, y, 0.])
        return x * right + y * up + 1.1 * eye

    def stroke(points, panel=1, dashed=False, width=2.2):
        add_curve(points, panel, width=width, dash="dash" if dashed else None)

    def leader(start, end, panel=1, bend=0):
        a, b = np.array(start), np.array(end)
        t = np.linspace(0, 1, 40)[:, None]
        path = a + t * (b-a) + 4*t*(1-t)*np.array([0, bend])
        stroke([screen(x, y, panel) for x, y in path], panel)
        direction = b - path[-2]
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        size = 0.21 if panel == 1 else 0.075
        stroke([screen(*p, panel) for p in
                (b-size*(direction+0.32*normal), b, b-size*(direction-0.32*normal))], panel)

    # 정의역의 경계는 포함되지 않는다.
    u, v = grid((-pi, pi), (-pi/2, pi/2), 3)
    add_surface(xyz(u, v, 0), opacity=0.48)
    for sign in (-1, 1):
        stroke([[sign*pi, y, 0] for y in (-pi/2, pi/2)], dashed=True)
        stroke([[x, sign*pi/2, 0] for x in (-pi, pi)], dashed=True)
    for x in np.arange(-4, 4.1, 1.25):
        a, b = max(-pi/2, (-pi-x)/0.68), min(pi/2, (pi-x)/0.68)
        stroke([[x+0.68*y, y, 0] for y in (a, b)], width=1.1)
    leader((-4, 0), (4.1, 0))
    leader((0, -2.8), (0, 3.5))
    stroke([[-pi, v0, 0], [pi, v0, 0]], width=2.6)
    stroke([[u0, -pi/2, 0], [u0, pi/2, 0]], width=2.6)
    leader((-2, 2.15), (-2, v0+0.08))
    leader((2.65, 2.2), (u0+0.07, 0.93), bend=0.12)
    leader((4.7, 0.65), (6.68, 0.65), bend=0.22)
    for x, y, label in [
        (-2.72, 1, "D"), (-0.32, -0.36, "0"), (4.25, -0.3, "u"), (-0.32, 3.45, "v"),
        (-3.63, -0.35, "−π"), (3.4, -0.35, "π"), (-0.53, 1.98, "π/2"),
        (-0.66, -2, "−π/2"), (u0-0.32, 0.29, "u₀"), (-0.35, v0+0.34, "v₀"),
        (-2, 2.5, "v = v₀"), (2.65, 2.55, "u = u₀"), (5.7, 1.22, "𝐱")
    ]:
        add_text((x, y, 0), label)

    u, v = grid((-pi, pi), (-pi/2, pi/2), 161)
    add_surface(sphere(u, v), 2, opacity=0.76)
    # 구면의 법선과 시선이 직교하는 곳에서 실선과 점선을 나눈다.
    for lat in (0, v0):
        delta = np.arccos(-np.tan(lat)*np.tan(el))
        for a, b, hidden in [(-delta, delta, False), (delta, 2*pi-delta, True)]:
            stroke(sphere(az+np.linspace(a, b, 241), lat), 2, hidden, 2.2)
    cut = -np.arctan2(np.cos(u0-az)*np.cos(el), np.sin(el))
    stroke(sphere(u0, np.linspace(cut, pi/2, 200)), 2, width=2.3)
    stroke(sphere(u0, np.linspace(-pi/2, cut, 40)), 2, True)
    stroke(sphere(u0-pi, np.linspace(-pi/2, pi/2, 180)), 2, True)

    origin = np.zeros(3)
    p = sphere(u0, v0)
    foot = p * [1, 1, 0]
    for axis in np.eye(3):
        stroke([origin, axis], 2, True)
        a = np.array([axis @ right, axis @ up])
        leader(a, a*1.46, 2)
    stroke([origin, p], 2, width=2.4)
    stroke([origin, foot, p], 2, True)
    stroke(0.48*sphere(np.linspace(0, u0, 60), 0), 2)
    stroke(0.51*sphere(u0, np.linspace(0, v0, 40)), 2)
    add_point(p, panel=2)
    leader((1.06, 0.78), (0.56, 0.67), 2, 0.025)
    leader((0.61, -1.13), (0.28, -0.71), 2, 0.07)
    for x, y, label in [
        (-1.27, -0.25, "x"), (0.90, -0.37, "y"), (-0.09, 1.41, "z"),
        (0.52, 1.05, "S²(r)"), (-0.09, 0.05, "0"), (0.06, 0.29, "r"),
        (-0.09, -0.26, "u₀"), (0.43, 0.10, "v₀"), (0.65, 0.34, "x(u₀, v₀)"),
        (1.24, 0.88, "x(u, v₀)"), (1.58, 0.88, "위선"),
        (0.63, -1.23, "x(u₀, v)"), (0.97, -1.23, "경선")
    ]:
        add_text(screen(x, y, 2), label, 2)

    for panel, target, direction, vertical, scale in [
        (0, np.array([1.35, 0.75, 0]), np.array([0, 0, 1]), [0, 1, 0], 4.97),
        (1, 0.12*right+0.07*up, eye, up, 1.56)
    ]:
        plotter.subplot(0, panel)
        plotter.camera_position = [target + 20*direction, target, vertical]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
        plotter.camera.clipping_range = (1, 40)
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
