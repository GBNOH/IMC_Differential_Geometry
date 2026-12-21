"""그림 4.21 · 윤환면의 바깥쪽과 안쪽에서 가우스곡률의 부호 및 K=0인 두 원.

PDF 43쪽, 교재 135쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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


def torus(u, v, R=2, r=0.65):
    return xyz(
        (R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)
    )


def build_figure(off_screen=False):
    panels = 2
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2060, 850),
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

    def add_surface(points, panel=1, opacity=1.0, color="#49E9EB"):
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
            scalars=np.column_stack((0.15+0.68*(mesh.points[:,2]/0.46)**2, np.full(mesh.n_points, 0.96), np.ones(mesh.n_points))),
            rgb=True,
            show_scalar_bar=False,
            smooth_shading=True,
            show_edges=False,
            ambient=0.56,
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
            distance = np.linspace(0, length[-1], 81)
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
        actor.SetInput(f"${label}$" if label.isascii() else label)
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(43)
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

    def add_arrow(origin, vector, label="", panel=1, color=INK):
        origin, vector = np.asarray(origin, float), np.asarray(vector, float)
        length = np.linalg.norm(vector)
        if length < 1e-10:
            return
        direction = vector / length
        tip_height = min(0.20 if panel==1 else 0.32, 0.60 * length)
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
            prop.SetVerticalJustificationToBottom()
            text.SetDisplayOffset(0, 6)

    def mark(point, name, x, y):
        plotter.subplot(0, 1)
        dot = plotter.add_points(np.array([point]), color=INK, point_size=11,
                                 reset_camera=False, render=False)
        overlays[1].AddActor(dot)
        add_text(point, name, 2).SetDisplayOffset(x, y)

    def line(points, dashed=False):
        overlays[1].AddActor(add_curve(points, 2, width=2.1, dash=dashed))

    # 왼쪽은 각 u를 읽기 쉽도록 단면을 크게 그린 모식도다.
    R, r = 2., 0.46
    section_r = 0.92
    angle = 0.88
    t = np.linspace(0, TAU, 481)
    center = np.array([R, 0., 0.])
    add_arrow((-0.8,0,0), (4.65,0,0))
    add_arrow((0,0,-1.42), (0,0,3.75))
    add_text((3.79,0,-0.26), "x")
    add_text((-0.20,0,2.20), "z")
    add_curve(torus(0,t,R,section_r), color="#00CACE", width=2.8)
    add_curve([center, torus(0,angle,R,section_r)])
    add_curve(torus(0,np.linspace(0,angle,61),R,0.28))
    add_text((R+0.10,0,0.48), "r")
    add_text((R+0.43,0,0.20), "u")
    s = np.linspace(0,1,161)
    gap = 0.078 + 0.04*np.exp(-((s-0.5)/0.037)**2)
    add_curve(xyz(R*s, 0, -gap*(1-np.exp(-80*s))*(1-np.exp(-80*(1-s)))))
    add_text((R/2,0,-0.42), "R")

    # 교재의 단면각 u가 torus 함수의 두 번째 인수에 해당한다.
    v, u = grid((0,TAU), (0,TAU), 201)
    add_surface(torus(v,u,R,r), 2)
    az, el = 0.50, 0.58
    eye = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.])
    up = np.cross(eye,right)
    for axis, length, name in zip(np.eye(3), (4.8,5.1,4.5), "xyz"):
        tip = length*axis
        add_arrow(np.zeros(3), tip, panel=2)
        add_text(tip + (-0.30*right if name=="x" else -0.23*right if name=="z" else -0.25*up), name, 2)

    # cos u = 0인 두 위도선에서 가우스곡률이 0이다.
    for lat in (np.pi/2, -np.pi/2):
        add_curve(torus(t,lat,R,r), 2, width=4.2)

    v0 = az + 0.47
    direction = np.array([np.cos(v0), np.sin(v0), 0.])
    line([np.zeros(3), 4.05*direction])
    phase = np.arctan2(eye[2], direction@eye)
    for start, hidden in [(phase-np.pi/2, False), (phase+np.pi/2, True)]:
        line(torus(v0,np.linspace(start,start+np.pi,181),R,r), hidden)

    inner = torus(az+np.pi+0.84, 2.56, R,r)
    outer = torus(v0, 0.10, R,r)
    mark(inner, "쌍곡점", -56, -48)
    mark(outer, "타원점", 103, -23)
    top = torus(az+np.pi-0.61, np.pi/2, R,r)
    path = top + (1-s[:,None])*right + (1-s[:,None]**2)*0.69*up
    line(path[:-20])
    add_arrow(path[-21],top-path[-21],panel=2)
    add_text(path[0]+0.64*right+0.05*up, "포물점", 2)

    for panel, target, view, vertical, scale in [
        (0, np.array([1.79,0,0.35]), np.array([0,-1,0]), [0,0,1], 2.49),
        (1, 0.45*right + 0.56*up, eye, up, 3.78),
    ]:
        plotter.subplot(0,panel)
        plotter.camera_position = [target+30*view, target, vertical]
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
