"""그림 4.16: 제1기본형식 I=<dx,dx>와 접벡터 dx의 개념도.

PDF 33쪽, 교재 125쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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
    panels = 2
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2000, 800),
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
            ambient=0.73,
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
            distance = np.linspace(0, length[-1], max(1, round(length[-1]/(0.06 if panel==1 else 0.12)))*10+1)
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
        formula = label.replace("d", r"\mathrm{d}").replace("x", r"\mathbf{x}")
        actor.SetInput(f"${formula}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(36)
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
            point_size=15,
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
        tip_height = min(0.08 if panel==1 else 0.16, 0.20 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 2.7)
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
            prop.SetJustificationToRight()
            text.SetDisplayOffset(-36, 0)

    def line(points, panel, dashed=False):
        actor = add_curve(points, panel, width=2.4, dash=dashed)
        overlays[panel-1].AddActor(actor)

    def label(point, text, panel, x, y):
        add_text(point, text, panel).SetDisplayOffset(x, y)

    u0, v0 = 0.56, 0.42
    du, dv = 0.56, 0.29
    a = np.array([u0, v0, 0.])
    delta = np.array([du, dv, 0.])
    u, v = grid((0.33, 1.35), (0.25, 0.95), 2)
    domain = xyz(u, v, 0)
    add_surface(domain, 1, opacity=0.50)
    for edge in (domain[0], domain[-1], domain[:,0], domain[:,-1]):
        line(edge, 1, True)
    add_arrow((-0.30,0,0), (2.04,0,0))
    add_arrow((0,-0.22,0), (0,1.43,0))
    label((1.70,0,0), "u", 1, 0,-30)
    label((0,1.17,0), "v", 1,-30,0)
    label(domain[0,-1], "D", 1,12,31)
    add_arrow(a, delta)
    add_point(a)
    add_point(a+delta)
    label(a, "(u,v)", 1,-8,-39)
    label(a+delta, "(u+du,v+dv)", 1,-88,38)

    # 2차항은 (u₀,v₀)에서 미분하면 사라진다.
    xu = np.array([1.47, 0.03, 0.50])
    xv = np.array([1.16, 2.06, -0.66])
    def surface(u, v):
        s, t = np.asarray(u-u0)[...,None], np.asarray(v-v0)[...,None]
        return s*xu + t*xv + (s*s + 1.1*t*t + 0.35*s*t)*np.array([0.36,-1.,-0.90])

    # 접평면 아래에서도 곡률이 보이도록 주변까지 연장한다.
    u, v = grid((u0-0.65, u0+1.01), (v0-0.49, v0+0.88), 121)
    patch = surface(u, v)
    add_surface(patch, 2)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        add_curve(edge, 2, width=2.2)

    p = surface(u0, v0)
    q = surface(u0+du, v0+dv)
    dx = du*xu + dv*xv
    # 접평면의 두 변을 같은 접벡터 기저로 나타낸다.
    basis = np.column_stack((xu, xv))
    def tangent(x, y):
        return p + basis @ np.linalg.solve(basis[:2], [x,y])

    corner = tangent(-1.69,-0.69)
    width = tangent(3.54,0.46)-p
    height = tangent(0.67,1.56)-p
    plane = np.array([[corner, corner+height], [corner+width, corner+width+height]])
    add_surface(plane, 2, opacity=1.0)
    line([corner, corner+width, corner+width+height, corner+height, corner], 2)
    line([p,q], 2, True)
    line([q,p+dx], 2, True)
    add_arrow(p, dx, "dx", 2)
    for point in (p, q, p+dx):
        add_point(point, panel=2)
    label(p, "x(u,v)", 2,-10,-35)
    label(p+dx, "x(u,v)+dx", 2,38,40)
    label(q, "x(u+du,v+dv)", 2,15,-35)

    for panel, target, scale in [(0,[0.59,0.52,0],1.14), (1,[0.79,-0.38,0],2.67)]:
        plotter.subplot(0, panel)
        plotter.camera_position = [np.array(target)+[0,0,30], target, (0,1,0)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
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
