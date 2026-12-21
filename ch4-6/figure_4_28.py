"""그림 4.28: 나선면 (u cos v,u sin v,bv) 및 안장곡면 (u,v,uv).

PDF 167쪽, 교재 161쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"
TAU = 2 * np.pi


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    panels = 2
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2200, 1120),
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
            # 두 점으로 주어진 축도 같은 간격으로 끊는다.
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
        actor = plotter.add_mesh(
            line,
            color=color,
            line_width=width,
            lighting=False,
            reset_camera=False,
            render=False,
        )

        if dash:
            overlays[panel-1].AddActor(actor)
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
        prop.ItalicOn()
        prop.SetFontSize(62)
        prop.SetColor(0.12, 0.12, 0.12)
        prop.SetJustificationToCentered()
        actor.SetDisplayOffset(0, 5)
        overlays[panel - 1].AddActor(actor)
        return actor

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
            prop.SetVerticalJustificationToBottom()
            text.SetDisplayOffset(*{"x": (0, -70), "y": (42, -30), "z": (-40, -30)}[label])

    # 나선면의 모선은 z축을 중심으로 돌면서 일정한 속도로 올라간다.
    b = 0.255
    stop = 2.75 * np.pi
    cyan = "#00C8D2"

    def helicoid(u, v):
        return xyz(u*np.cos(v), u*np.sin(v), b*v)

    v = np.linspace(0, stop, 501)
    add_curve(helicoid(0.34, v), 1, cyan, 5)
    add_curve(helicoid(1, v), 1, cyan, 5)
    for angle in np.linspace(0, stop, 18)[1:]:
        add_curve(helicoid(np.array([0.34, 1]), angle), 1, cyan, 4)

    def axes(panel, lengths, hidden):
        for direction, label, length, cut in zip(np.eye(3), "xyz", lengths, hidden):
            start = cut * direction
            if cut:
                add_curve([np.zeros(3), start], panel, width=3, dash="dash")
            add_arrow(start, (length-cut)*direction, label, panel)

    axes(1, (1.78, 1.46, 2.65), (1, 0, b*stop))

    # z=xy를 주방향 좌표로 나타내고 양 끝에서 폭을 넓힌다.
    s, t = grid((-0.84, 0.84), (-1.0, 1.0), 121)
    t *= np.sqrt(0.36 + 0.80*(s/0.84)**2)
    x, y = (s+t)/np.sqrt(2), (s-t)/np.sqrt(2)
    saddle = xyz(x, y, x*y)
    add_surface(saddle, 2, 1.0)
    for edge in (saddle[0], saddle[-1], saddle[:, 0], saddle[:, -1]):
        add_curve(edge, 2, width=3.5)
    axes(2, (1.62, 1.65, 1.18), (0.94, 1.25, 0))
    add_text((-0.06, -0.62, 0.0372), "M", 2)

    for i, direction in enumerate(((0.32, 1, 0.57), (1, -0.60, 0.26))):
        plotter.subplot(0, i)
        points = np.vstack(framing_points[i])
        eye = np.asarray(direction) / np.linalg.norm(direction)
        up = np.array([0., 0., 1.])
        right = np.cross(up, eye)
        right /= np.linalg.norm(right)
        vertical = np.cross(eye, right)
        horizontal, heights = points @ right, points @ vertical
        # Center in world space, then compensate for the oblique projection.
        target = (points.max(axis=0) + points.min(axis=0)) / 2
        screen_right = right
        screen_up = vertical
        target += screen_right * (
            (horizontal.max() + horizontal.min()) / 2 - right @ target
        )
        target += screen_up * ((heights.max() + heights.min()) / 2 - vertical @ target)
        extent = max(np.ptp(points, axis=0).max(), 0.1)
        plotter.camera_position = [target + 10 * extent * eye, target, up]
        plotter.camera.parallel_projection = True
        aspect = plotter.window_size[0] / (panels * plotter.window_size[1])
        plotter.camera.parallel_scale = (0.61 if i == 0 else 0.68) * max(
            np.ptp(heights), np.ptp(horizontal) / aspect, 0.1
        )
        plotter.camera.clipping_range = (0.01 * extent, 30.0 * extent)
        plotter.add_text(f"({i+1})", position=(515, 18), font="times", font_size=24, color=INK)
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
