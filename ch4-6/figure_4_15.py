"""그림 4.15: 구면 g=x²+y²+z²-r²의 구배와 접평면.

PDF 32쪽, 교재 124쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib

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
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1480, 1090),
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
    def add_curve(points, panel=1, color=INK, width=2, dash=None, name=""):
        plotter.subplot(0, panel - 1)
        points = np.asarray(points, float)
        framing_points[panel - 1].append(points)
        if dash:
            # Sample by arc length so two-point construction lines can also be dashed.
            length = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            ]
            distance = np.linspace(0, length[-1], max(1, round(length[-1]/0.123))*10+1)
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
        formulas = {"pₚ": r"\mathbf{p}_{\mathbf{p}}", "p": r"\mathbf{p}",
                    "Tₚ(S²(r))": r"T_{\mathbf{p}}(S^2(r))", "S²(r)": "S^2(r)"}
        actor.SetInput(f"${formulas.get(label, label)}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(57)
        prop.SetColor(0.12, 0.12, 0.12)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        overlays[panel - 1].AddActor(actor)
        return actor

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
            point_size=22,
            render_points_as_spheres=True,
            reset_camera=False,
            render=False,
        )
        overlays[panel - 1].AddActor(actor)
        if label:
            add_text(position, label, panel)

    def add_arrow(origin, vector, label="", panel=1, color=INK):
        origin, vector = np.asarray(origin, float), np.asarray(vector, float)
        length = np.linalg.norm(vector)
        if length < 1e-10:
            return
        direction = vector / length
        tip_height = min(0.22, 0.24 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 4)
        overlays[panel - 1].AddActor(shaft)
        cone = pv.Cone(
            center=end - 0.5 * tip_height * direction,
            direction=direction,
            height=tip_height,
            radius=0.16 * tip_height,
            resolution=32,
        )
        tip = plotter.add_mesh(
            cone, color=color, lighting=False, reset_camera=False, render=False
        )
        overlays[panel - 1].AddActor(tip)
        framing_points[panel - 1].append(end.reshape(1, 3))
        if label:
            # 화살촉을 기준으로 글자 간격만 화면 픽셀로 띄운다.
            text = add_text(end, label, panel)
            prop = text.GetTextProperty()
            if label == "U":
                prop.SetJustificationToRight()
                text.SetDisplayOffset(-28, -12)
            else:
                prop.SetJustificationToLeft()
                text.SetDisplayOffset(14, 6)

    def line(points, hidden=False):
        actor = add_curve(points, width=2.7, dash=hidden)
        overlays[0].AddActor(actor)

    # 반지름을 1보다 크게 잡아 p와 U의 길이 차이를 보인다.
    r = 1.5
    origin = np.zeros(3)
    eye = np.array([0, -np.sqrt(1-0.22**2), 0.22])
    right = np.array([1., 0., 0.])
    up = np.cross(eye, right)
    normal = 0.44*right + 0.49*up + np.sqrt(1-0.44**2-0.49**2)*eye
    p = r*normal
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 181)
    add_surface(sphere(u, v, r))

    # 접평면 위의 점 q는 p·q = r²을 만족한다.
    def plane(x, y):
        q = r*(x*right + y*up)
        return q + (r*r - p@q)/(p@eye)*eye

    a = plane(-1.06, 0.61)
    b = plane(-0.03, 1.43)
    c = plane(2.22, 0.14)
    corner = a+c-b
    add_surface(np.array([[a,b],[corner,c]]), opacity=0.52)
    line([a,b,c,corner,a])

    # 외곽선은 시선에 수직인 대원이다. 카메라를 돌리면 가려진 구간도 달라진다.
    def outline():
        mesh = pv.PolyData()
        mapper = pv.DataSetMapper(dataset=mesh)
        actor = pv.Actor(mapper=mapper)
        actor.prop.color = INK
        actor.prop.line_width = 2.7
        actor.prop.lighting = False
        overlays[0].AddActor(actor)
        return mesh

    rim, equator = outline(), outline()
    edges = np.column_stack((b-a, corner-a))
    coordinates = np.linalg.pinv(edges)
    t = np.linspace(0, TAU, 721)
    indices = np.arange(len(t)-1)

    def update_arc(mesh, points, view, back):
        denominator = view @ normal
        hidden = back.copy()
        if abs(denominator) > 1e-8:
            distance = (p-points) @ normal / denominator
            uv = (points + distance[:, None]*view - a) @ coordinates.T
            hidden |= (distance > 0) & np.all((uv >= 0) & (uv <= 1), axis=1)
        keep = indices[~hidden[:-1] | (indices % 10 < 5)]
        mesh.points = points
        mesh.lines = np.c_[np.full(len(keep), 2), keep, keep+1].ravel()

    def update_outline(camera, event=None):
        view = np.asarray(camera.GetViewPlaneNormal())
        horizontal = np.cross(camera.GetViewUp(), view)
        length = np.linalg.norm(horizontal)
        if length < 1e-9:
            return
        horizontal /= length
        vertical = np.cross(view, horizontal)
        points = r*(np.cos(t[:, None])*horizontal + np.sin(t[:, None])*vertical)
        update_arc(rim, points, view, np.zeros(len(t), dtype=bool))
        points = sphere(t, 0, r)
        update_arc(equator, points, view, points@view < 0)

    line([origin, p], True)
    add_point(origin)
    add_point(p)
    add_arrow(p, p, "pₚ")
    add_arrow(p, normal, "U")
    add_text(origin-0.10*right-0.16*up, "0")
    add_text(p+0.18*right-0.06*up, "p")
    add_text(plane(1.68, 0.11), "Tₚ(S²(r))")
    add_text(-1.81*right-0.94*up, "S²(r)")

    target = 0.58*right + 0.32*up
    plotter.camera_position = [target + 40*eye, target, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.16
    update_outline(plotter.camera)
    plotter.camera.AddObserver("ModifiedEvent", update_outline)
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
