"""그림 4.14 · 접평면의 기저 x_u, x_v와 외적을 정규화한 단위법선 U.

PDF 30쪽, 교재 122쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("A zero vector has no unit direction.")
    return v / length


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1560, 1120),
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
    def add_curve(points, panel=1, color=INK, width=2, dash=None, name=""):
        plotter.subplot(0, panel - 1)
        points = np.asarray(points, float)
        framing_points[panel - 1].append(points)
        if dash:
            # Sample by arc length so two-point construction lines can also be dashed.
            length = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            ]
            distance = np.linspace(0, length[-1], max(1, round(length[-1]/0.16))*10+1)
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
        formulas = {"x_u": r"\mathbf{x}_u", "x_v": r"\mathbf{x}_v",
                    "x_u × x_v": r"\mathbf{x}_u \times \mathbf{x}_v", "p": r"\mathbf{p}"}
        actor.SetInput(label if label == "법선" else f"${formulas.get(label, label)}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(56)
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
            point_size=21,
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
        tip_height = min(0.20, 0.65 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 3)
        overlays[panel - 1].AddActor(shaft)
        cone = pv.Cone(
            center=end - 0.5 * tip_height * direction,
            direction=direction,
            height=tip_height,
            radius=0.28 * tip_height,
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
            prop.SetVerticalJustificationToCentered()
            gap = max(10, prop.GetFontSize() // 3)
            if label == "U":
                prop.SetJustificationToRight()
                text.SetDisplayOffset(-gap, 0)
            else:
                prop.SetJustificationToLeft()
                text.SetDisplayOffset(gap, gap)

    def line(points, hidden=False):
        overlays[0].AddActor(add_curve(points, width=2.4, dash=hidden))

    # 꼭대기에서는 높이 변화가 0이므로 두 접벡터는 xy 평면과 평행하다.
    p = np.zeros(3)
    xu = np.array([0.95, 0.46, 0.0])
    xv = np.array([0.54, 1.79, 0.0])
    cross = np.cross(xu, xv)
    normal = unit(cross)
    sine = 0.45
    cosine = np.sqrt(1 - sine**2)
    eye = np.array([0, -cosine, sine])
    up = np.array([0, sine, cosine])

    # 모든 수평 단면의 중심이 z축 위에 있는 반타원체.
    a, b, height = 2.72, 2.10, 1.87
    t, angle = grid((0, np.pi/2), (0, TAU), 241)
    cap = xyz(a*np.sin(t)*np.cos(angle), b*np.sin(t)*np.sin(angle),
              height*(np.cos(t)-1))
    add_surface(cap)
    line(cap[-1, :121], True)
    line(cap[-1, 120:])

    # 단위구에서 시선에 수직인 대원을 구한 뒤 타원체로 옮긴다.
    radii = np.array([a, b, height])
    side = np.array([1., 0., 0.])
    vertical = unit(np.cross(eye/radii, side))
    theta = np.linspace(np.pi, 0, 401)[:, None]
    rim = radii*(np.cos(theta)*side + np.sin(theta)*vertical) - height*normal
    projected = rim @ up
    edge = 1.85*(projected + 0.855)/2.475
    inside = np.flatnonzero((projected >= -0.855) & (rim[:,0] >= edge-2.72) & (rim[:,0] <= edge+1.48))
    start, split = inside[0], inside[-1]
    line(rim[:start+1])
    line(rim[start:split+1], True)
    line(rim[split:])

    corners = np.array([[-2.72,-1.9,0], [-0.87,3.6,0], [3.33,3.6,0], [1.48,-1.9,0]])
    add_surface(corners[[0,1,3,2]].reshape(2,2,3), opacity=0.48)
    line(corners[[0,1,2,3,0]])
    line([-3.09*normal, -2.93*normal])
    line([-2.93*normal, p], True)
    line([p, 2.32*normal])
    for vector, label in [(xu, "x_u"), (xv, "x_v"), (cross, "x_u × x_v"), (normal, "U")]:
        add_arrow(p, vector, label)
    for side in (xu, xv):
        offset = 0.17*unit(side)
        line([offset, offset+0.17*normal, 0.17*normal])
    add_point(p)

    def screen(x, y):
        return np.array([x, 0, 0]) + y*up

    s = np.linspace(0,1,40)
    leader = np.array([screen(0.34-0.30*i, 1.96-0.22*i*i) for i in s])
    line(leader[:-10])
    add_arrow(leader[-11], leader[-1]-leader[-11])
    for x, y, label in [
        (0.68,2.0,"법선"), (0.20,-0.20,"p"),
        (2.96,-1.57,"M")
    ]:
        add_text(screen(x, y), label)
    add_text((2.47, 1.36/sine, 0), "T_p(M)")

    target = screen(0.30, -0.14)
    plotter.camera_position = [target + 40*eye, target, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.83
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
