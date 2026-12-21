"""그림 4.13 · 변형한 윤환면 위의 점 p에서 접평면과 두 기저벡터의 일차결합.

PDF 29쪽, 교재 121쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D


INK = "#202020"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)




CENTER = np.array([3.85, 1.02])
RIM = np.array([
    [5.69, 1.28], [5.30, 1.85], [4.28, 2.18], [3.24, 2.16],
    [1.91, 1.75], [0.80, 1.36], [-0.04, 0.61], [-0.57, -0.28],
    [-0.59, -1.15], [-0.10, -1.76], [0.95, -2.09], [1.94, -1.95],
    [2.78, -1.32], [3.60, -0.60], [4.71, -0.18], [5.49, 0.34],
])
def closed_curve(knots, t):
    i = np.floor(t).astype(int)
    f = (t - i)[:, None]
    a, b, c, d = (knots[(i+k) % len(knots)] for k in (-1, 0, 1, 2))
    return b + 0.5*f*((c-a) + f*((2*a-5*b+4*c-d) + f*(3*b-a-3*c+d)))


def torus(u, v):
    """u는 고리를 따라 돌고 v는 관의 단면을 한 바퀴 돈다."""
    u, v = np.broadcast_arrays(u, v)
    outer = closed_curve(RIM, (u.ravel() * len(RIM)/(2*np.pi))).reshape(u.shape + (2,))
    center = CENTER
    ray = outer - center
    dx, dy = ray[..., 0], ray[..., 1]
    scale = 1 / np.sqrt((dx/0.48)**2 + ((dy-0.45*dx)/0.33)**2)
    inner = center + ray * scale[..., None]
    xy = inner + (outer-inner) * ((1 + np.cos(v))/2)[..., None]
    height = (0.35 + 0.24*np.linalg.norm(outer-inner, axis=-1))*np.sin(v)
    height += 0.14*np.sin(2*u) - 0.12*xy[..., 0]
    return np.concatenate([xy, height[..., None]], axis=-1)


def tangent_frame():
    u, v = upper_surface(np.zeros(2))
    h = 1e-5
    du = (torus(u+h, v) - torus(u-h, v))/(2*h)
    dv = (torus(u, v+h) - torus(u, v-h))/(2*h)
    jac = np.column_stack((du, dv))
    # 같은 접평면에서 교재의 두 좌표 방향을 쓰도록 국소 매개변수를 바꾼다.
    change = np.linalg.solve(jac[:2], [[0.80, 0.20], [-0.23, 0.82]])
    xu, xv = (jac @ change).T
    return torus(u, v), xu, xv



def upper_surface(xy):
    """구멍 중심에서 뻗은 반직선으로 윗면의 매개변수를 찾는다."""
    rays = np.asarray(xy) - CENTER
    samples = np.linspace(0, 2*np.pi, 8193)
    rim = torus(samples, 0)[:, :2] - CENTER
    angles = np.unwrap(np.arctan2(rim[:, 1], rim[:, 0]))
    angle = np.arctan2(rays[..., 1], rays[..., 0])
    u = np.interp((angle-angles[0]) % (2*np.pi) + angles[0], angles, samples)
    outer = torus(u, 0)[..., :2]
    inner = torus(u, np.pi)[..., :2]
    ratio = np.linalg.norm(xy-inner, axis=-1)/np.linalg.norm(outer-inner, axis=-1)
    return u, np.arccos(np.clip(2*ratio-1, -1, 1))


def surface_curves():
    """교재의 두 호를 윗면으로 올린다."""
    t = np.linspace(0, 1, 201)[:, None]
    def arc(a, b, c, d):
        xy = (1-t)**3*np.array(a) + 3*t*(1-t)**2*np.array(b)
        xy += 3*t**2*(1-t)*np.array(c) + t**3*np.array(d)
        return torus(*upper_surface(xy))

    return (arc((0,0), (0.54,0.91), (2.04,1.10), (3.87,-0.13)),
            arc((0,0), (-0.25,-1.0), (0.64,-0.71), (0,-1.40)))


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1480, 1360),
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
            ambient=0.77,
            diffuse=0.72,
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
            distance = np.linspace(0, length[-1], max(1, round(length[-1]/0.21))*10+1)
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
        if label in ("p", "x_u", "x_v", "v"):
            label = r"\mathbf{" + label + "}"
        actor.SetInput(f"${label}$")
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
            point_size=24,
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
        tip_height = min(0.20, 0.20 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 4)
        overlays[panel - 1].AddActor(shaft)
        cone = pv.Cone(
            center=end - 0.5 * tip_height * direction,
            direction=direction,
            height=tip_height,
            radius=0.32 * tip_height,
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
            if label == "x_v":
                prop.SetJustificationToRight()
                text.SetDisplayOffset(-gap, gap)
            else:
                prop.SetJustificationToLeft()
                text.SetDisplayOffset(gap, gap)

    def line(points, hidden=False):
        actor = add_curve(points, width=3.0, dash=hidden)
        overlays[0].AddActor(actor)

    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 401), np.linspace(0, 2*np.pi, 129))
    add_surface(torus(u, v))
    p, xu, xv = tangent_frame()

    def plane(dx, dy):
        basis = np.column_stack((xu, xv))
        return p + basis @ np.linalg.solve(basis[:2], [dx, dy])

    corners = np.array([plane(-1.4, -1.59), plane(-1.4, 1.17),
                        plane(3.56, 4.14), plane(3.56, 1.38)])
    add_surface(corners[[0, 1, 3, 2]].reshape(2, 2, 3), opacity=0.53)
    line(corners[:3])
    line([corners[2], plane(3.56, 2.20)])
    line([corners[0], plane(-0.56, -1.09)])
    line([plane(3.56, 2.20), corners[3], plane(-0.56, -1.09)], True)

    # 접평면 너머의 윤곽과 곡선은 점선으로 표시한다.
    rim = torus(u[0], 0)
    for start, stop, hidden in [(0,100,False),(100,195,True),(195,400,False)]:
        line(rim[start:stop+1], hidden)
    line(torus(u[0], np.pi))
    for curve, split in zip(surface_curves(), (39, 58)):
        line(curve[:split+1], True)
        line(curve[split:])
    add_arrow(p, xu, "x_u")
    add_arrow(p, xv, "x_v")
    add_arrow(p, 0.42*xu + 1.32*xv, "v")
    add_point(p)
    for x, y, label in [(0.17, -0.35, "p"),
                        (2.98, 3.15, "T_p(M)"), (5.10, 1.07, "M")]:
        add_text(plane(x, y), label)

    target = np.array([2.15, 1.0, 0])
    plotter.camera_position = [target + [0, 0, 40], target, (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 3.68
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
