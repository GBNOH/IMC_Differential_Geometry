"""그림 4.22 · 법단면과 경사단면의 곡률벡터, κ_n=κ cos θ.

PDF 48쪽, 교재 140쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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
    panels = 2
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2160, 900),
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
            color="#58EDEE" if opacity == 1 else "#B3F7F8",
            smooth_shading=True,
            show_edges=False,
            ambient=0.74 if opacity == 1 else 1.0,
            diffuse=0.70 if opacity == 1 else 0.0,
            specular=0.0,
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
            distance = np.linspace(0, length[-1], 121)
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
        symbols = {"p":r"\mathbf{p}", "U(p)":r"\mathbf{U}(\mathbf{p})",
                   "U":r"\mathbf{U}", "T":r"\mathbf{T}", "N":r"\mathbf{N}",
                   "−N":r"-\mathbf{N}", "θ":r"\theta", "M":"M"}
        actor.SetInput(f"${symbols[label]}$" if label in symbols else label)
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(46)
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
            point_size=18,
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
        tip_height = min(0.105, 0.20 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 2)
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
            offsets = {"U":(-34,-18), "U(p)":(76,-5), "N":(41,-3),
                       "T":(8,36) if panel == 2 else (32,7), "−N":(59,0)}
            text.SetDisplayOffset(*offsets[label])

    def line(points, panel):
        overlays[panel-1].AddActor(add_curve(points, panel, width=2.6))

    def label(point, text, panel, dx, dy):
        add_text(point, text, panel).SetDisplayOffset(dx, dy)

    p = np.zeros(3)
    T = np.array([1., 0., 0.])
    U = np.array([0., 0., 1.])
    for panel in (1, 2):
        inclined = panel == 1
        slope = 0.58 if inclined else 0.
        k = 0.17 if inclined else 0.44
        N = unit(np.array([0., -slope, -1.]))
        # 교선의 이차 미분이 (0, -k*slope, -k)이므로 주법선은 N이다.
        def surface(x, y):
            along = x if inclined else x - 0.22*y
            return xyz(x, y, -0.5*k*along*along + 0.045*y*y)

        s, t = grid((-1, 1), (-1, 1), 121)
        if inclined:
            patch = surface(s, 1.29*t+0.09)
        else:
            patch = surface(0.89*s + 0.23*t, 1.05*t-0.04)
        add_surface(patch, panel)
        for edge in (patch[0],patch[-1],patch[:,0],patch[:,-1]):
            add_curve(edge, panel, width=2.6)

        # y = slope*z 를 곡면 방정식에 대입한 뒤 원점을 지나는 근을 택한다.
        x = np.linspace(-1.,1.,301) if inclined else np.linspace(-0.88,0.88,301)
        z = -k*x*x/(1+np.sqrt(1+0.09*slope**2*k*x*x))
        curve = surface(x, slope*z)

        # T와 N이 생성하는 접촉평면. 법단면에서는 이 평면이 U도 포함한다.
        lo, hi = (-0.02, 1.30) if inclined else (-1.43, 0.80)
        a = -1.13*T - lo*N
        b = 2.24*T
        c = -(hi-lo)*N
        plane = np.array([[a,a+c],[a+b,a+b+c]])
        if inclined:
            upper = np.column_stack((x, np.full_like(x, slope*hi*(-N[2])), np.full_like(x, -hi*N[2])))
            plane = np.stack([curve,upper])
            line([curve[0],upper[0],upper[-1],curve[-1]], panel)
        else:
            line([a,a+c,a+b+c,a+b,a], panel)
        add_surface(plane, panel, opacity=0.64)
        label(a+c+(1.61 if inclined else 0.45)*T, "접촉평면", panel, 0, 39)
        label(patch[0,0], "M", panel, -38, -17)

        line(curve, panel)
        add_point(p, panel=panel)
        label(p, "p", panel, 30, -36)
        add_arrow(p, 0.78*T, "T", panel)
        add_arrow(p, U, "U" if inclined else "U(p)", panel)
        add_arrow(p, N, "N", panel)

        if inclined:
            add_arrow(p, -N, "−N", panel)
            corner = 0.15*T
            line([corner, corner-0.15*N, -0.15*N], panel)
            angle = np.linspace(0, np.arccos(N@U), 100)
            arc = xyz(0., -0.32*np.sin(angle), 0.32*np.cos(angle))
            line(arc, panel)
            label(arc[57], "θ", panel, -39, -7)
        else:
            tip = curve[269]
            start = np.array([1.51, 0., -0.63])
            add_arrow(start, tip-start, panel=panel)
            label(start, "법단면 C", panel, 28, -33)

    for i in range(2):
        plotter.subplot(0, i)
        target = np.array([0., 0., 0.19 if i==0 else -0.18])
        plotter.camera_position = [target+[0,-30,0], target, (0,0,1)]
        plotter.camera.parallel_projection = True
        plotter.camera.SetViewShear(0.72, 0.56, 1.)
        plotter.camera.parallel_scale = 1.98 if i==0 else 2.08
        caption = plotter.add_text(f"({i+1})", position="lower_edge", font_size=22, color=INK)
        caption.GetTextProperty().SetFontFamilyToTimes()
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
