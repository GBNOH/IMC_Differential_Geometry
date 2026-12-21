"""그림 4.24: p=0, x_u=e1, x_v=e2인 국소 몽주곡면.

PDF 53쪽, 교재 145쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1600, 950),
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
            ambient=0.79,
            diffuse=0.70,
            specular=0.08,
            specular_power=18,
            opacity=opacity,
            reset_camera=False,
            render=False,
        )
        # 시선과 법선이 직교하는 곳이 화면에서 보이는 곡면의 윤곽이다.
        x, y, _ = mesh.points.T
        w = y-0.73*x
        normals = np.column_stack((-3.3*x+0.3504*w, -0.48*w, np.ones_like(x)))
        outline = pv.PolyData()
        mapper = pv.DataSetMapper(dataset=outline)
        actor = pv.Actor(mapper=mapper)
        actor.prop.color = INK
        actor.prop.line_width = 3.2
        actor.prop.lighting = False
        overlays[0].AddActor(actor)

        def update_direction(camera, event=None):
            view = -np.array(camera.GetDirectionOfProjection())
            right = np.cross(camera.GetViewUp(), view)
            length = np.linalg.norm(right)
            if length < 1e-9:
                return
            right /= length
            up = np.cross(view, right)
            sx, sy, _ = camera.GetViewShear()
            mesh["visibility"] = normals @ (view + sx*right + sy*up)
            outline.ShallowCopy(mesh.contour([0.], scalars="visibility", compute_scalars=False))

        update_direction(plotter.camera)
        plotter.camera.AddObserver("ModifiedEvent", update_direction)

    def add_curve(points, panel=1, color=INK, width=2, dash=None, name=""):
        plotter.subplot(0, panel - 1)
        points = np.asarray(points, float)
        framing_points[panel - 1].append(points)
        if dash:
            # Sample by arc length so two-point construction lines can also be dashed.
            length = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            ]
            distance = np.linspace(0, length[-1], 10*max(1,round(length[-1]/0.11))+1)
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
        formulas = {"x₁=u": "x_1=u", "x₂=v": "x_2=v", "x₃": "x_3",
                    "xᵤ": r"\mathbf{x}_u", "xᵥ": r"\mathbf{x}_v"}
        actor.SetInput("$"+formulas.get(label, label)+"$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(52)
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
            point_size=7,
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
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 3.2)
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
            offsets = {"x₁=u":(132,-12), "x₂=v":(132,-12), "x₃":(-52,-10),
                       "xᵤ":(49,-29), "xᵥ":(-49,-47)}
            text.SetDisplayOffset(*offsets[label])

    def boundary(edge):
        add_curve(edge, width=3.1)
        overlays[0].AddActor(add_curve(edge, dash=True, width=2.6))

    def origin_label(p):
        add_text(p, "P").SetDisplayOffset(23,-45)

    def surface(u, v):
        return xyz(u, v, 1.65*u**2 + 0.24*(v-0.73*u)**2)

    # 매개변수 평면에서 네 꼭짓점을 잇는 영역을 잘라 낸다.
    s, t = grid((0,1), (0,1), 161)
    u = 0.13 - 0.71*s + 0.74*t - 0.03*s*t
    v = -1.525 + 0.02*s + 2.9*t + 0.70*s*t
    bend = 4*s*(1-s)*(0.08*t-0.04) + 4*t*(1-t)*(0.10-0.33*s)
    u += bend
    v += 0.73*bend
    patch = surface(u,v)
    add_surface(patch)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        boundary(edge)

    # 원점에서 높이의 두 편미분은 0이다.
    p = surface(0.,0.)
    xu, xv, vertical = np.eye(3)
    add_arrow(xu, 1.30*xu, "x₁=u")
    add_arrow(xv, 1.02*xv, "x₂=v")
    add_arrow(p, 1.36*vertical, "x₃")
    add_arrow(p, xu, "xᵤ", color="#00C9D3")
    add_arrow(p, xv, "xᵥ", color="#00C9D3")
    origin_label(p)

    target = np.array([0.,0.24,0.19])
    plotter.camera_position = [target+[30,0,0], target, (0,0,1)]
    plotter.camera.parallel_projection = True
    plotter.camera.SetViewShear(0.73,0.42,1.0)
    plotter.camera.parallel_scale = 1.66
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
