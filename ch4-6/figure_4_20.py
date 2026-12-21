"""그림 4.20 · 타원점, 쌍곡점, 포물점에서 접평면과 곡면이 만나는 모습.

PDF 41쪽, 교재 133쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    panels = 3
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2460, 800),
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
            color="#73F5F5",
            smooth_shading=True,
            show_edges=False,
            ambient=0.64,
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

    def add_curve(points, panel=1, color=INK, width=2, dash=None, name="", *, on_top=False):
        plotter.subplot(0, panel - 1)
        points = np.asarray(points, float)
        framing_points[panel - 1].append(points)
        if dash:
            # Sample by arc length so two-point construction lines can also be dashed.
            length = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            ]
            distance = np.linspace(0, length[-1], 10*max(1,round(length[-1]/0.15))+1)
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

        if on_top:
            overlays[panel - 1].AddActor(actor)
        return actor

    def add_text(position, label, panel=1):
        plotter.subplot(0, panel - 1)
        position = np.asarray(position, float)
        framing_points[panel - 1].append(position.reshape(1, 3))
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position)
        actor.SetInput(label)
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToTimes()
        prop.SetFontSize(55)
        prop.SetColor(0.12, 0.12, 0.12)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        prop.BoldOn()
        overlays[panel - 1].AddActor(actor)
        return actor

    def add_point(position, label="", panel=1, color=INK):
        plotter.subplot(0, panel - 1)
        point = np.asarray(position, float).reshape(1, 3)
        framing_points[panel - 1].append(point)
        actor = plotter.add_points(
            point,
            color=color,
            point_size=19,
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
        tip_height = min(0.13, 0.20 * length)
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
            prop.SetJustificationToRight()
            text.SetDisplayOffset(-14, -22)

    def hidden_edge(edge, panel):
        add_curve(edge, panel, dash=True, width=1.6, on_top=True)

    def point_label(p, panel):
        actor = add_text(p, "p", panel)
        actor.SetDisplayOffset(*((35, -18) if panel == 2 else (0, -40)))

    p = np.zeros(3)
    for panel in (1,2,3):
        # 안장면에서는 접평면의 앞쪽을 짧게 자른다.
        a = np.array([-1.8, -0.54 if panel == 2 else -2.04, 0.])
        b = np.array([2.76, 0., 0.])
        c = np.array([0.70, 4.66, 0.])
        plane = np.array([[a,a+c], [a+b,a+b+c]])
        add_surface(plane, panel, opacity=0.01)
        for edge in (plane[0], plane[1], plane[:,0], plane[:,1]):
            add_curve(edge, panel, width=3.0)
            hidden_edge(edge, panel)
        add_point(p, panel=panel)
        point_label(p, panel)
        add_arrow(p, (0,0,1), "U", panel)

    # (1) 타원적 포물면은 원점에서만 접평면에 닿는다.
    r, t = grid((0, 0.97), (0, 2*np.pi), 161)
    bowl = xyz(r*np.cos(t), r*np.sin(t), 1.67*r**2)
    add_surface(bowl, 1)
    add_curve(bowl[-1], 1, width=3.2)

    # (2) 안장면의 높이는 s와 t 방향에서 부호가 바뀐다.
    s, w = grid((-1.04, 1.04), (-1, 1), 161)
    t = w*np.sqrt(0.20 + 1.04*s*s)
    saddle = xyz(s+0.48*t, t, 0.71*s*s - 0.66*t*t)
    add_surface(saddle, 2)
    for edge in (saddle[0], saddle[-1], saddle[:,0], saddle[:,-1]):
        add_curve(edge, 2, width=3.0)

    # (3) 포물주면의 모선 t=0 전체가 접평면에 놓인다.
    s, t = grid((-0.70, 0.70), (-0.76, 0.94), 161)
    trough = xyz(s+0.38*t, t, 1.04*t*t)
    add_surface(trough, 3)
    for edge in (trough[0], trough[-1], trough[:,0], trough[:,-1]):
        add_curve(edge, 3, width=3.0)
    hidden_edge(trough[0], 3)
    hidden_edge(trough[:,0], 3)
    add_curve([[-0.70,0,0], [0.70,0,0]], 3, width=2.7)

    eye = np.array([0., -np.sqrt(1-0.25**2), 0.25])
    up = np.array([0., eye[2], -eye[1]])
    for i, offset in enumerate((0.56, 0.45, 0.56)):
        plotter.subplot(0, i)
        target = offset*up
        plotter.camera_position = [target + 30*eye, target, up]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = 1.85
        caption = plotter.add_text(f"({i+1})", position="lower_edge",
                                   font_size=21, color=INK, render=False)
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
