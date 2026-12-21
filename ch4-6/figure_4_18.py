"""그림 4.18: 단위법선의 변화 dU는 접평면 안에 놓인다. II=-<dx,dU>.

PDF 38쪽, 교재 130쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib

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
        window_size=(1600, 1160),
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
            color="#56EDED" if len(surfaces)==1 else "#C8FAFA",
            smooth_shading=True, lighting=True,
            show_edges=False,
            ambient=0.63 if len(surfaces)==1 else 1.0,
            diffuse=0.76 if len(surfaces)==1 else 0.0,
            specular=0.16 if len(surfaces)==1 else 0.0,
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
            distance = np.linspace(0, length[-1], max(1, round(length[-1]/0.09))*10+1)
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
        formula = label.replace("x", r"\mathbf{x}").replace("U", r"\mathbf{U}").replace("d", r"\mathrm{d}")
        actor.SetInput(f"${formula}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(60)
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
            point_size=11,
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
        tip_height = min(0.093, 0.19 * length)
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
            if label == "U":
                prop.SetJustificationToRight()
                text.SetDisplayOffset(-18, -14)
            else:
                prop.SetJustificationToLeft()
                text.SetDisplayOffset(16, 0)

    def line(points, dashed=False):
        actor = add_curve(points, width=3.0, dash=dashed)
        overlays[0].AddActor(actor)

    def label(point, text, x, y):
        add_text(point, text).SetDisplayOffset(x, y)

    # 원점에서 높이 함수의 헤세 행렬은 -A이다.
    A = np.array([[0.65, 0.88], [0.88, 1.36]])

    def surface(u, v):
        q = A[0,0]*u*u + 2*A[0,1]*u*v + A[1,1]*v*v
        return xyz(u, v, (1 - np.sqrt(1 + 3*q))/3)

    # 접평면 아래로 드러나는 곡면 조각
    s, t = grid((0, 1), (0, 1), 161)
    u = -1.00 + 1.73*s + 1.39*t
    v = -0.54 - 0.68*s + 2.21*t + 1.42*s*(1-s) - 0.53*t*(1-t)
    patch = surface(u, v)
    add_surface(patch)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        add_curve(edge, width=2.4)

    a = np.array([-1.17, -0.54, 0.])
    b = np.array([2.38, 0.40, 0.])
    c = np.array([0.58, 1.55, 0.])
    plane = np.array([[a, a+c], [a+b, a+b+c]])
    add_surface(plane)
    line([a, a+b, a+b+c, a+c, a])

    # U = (-f_u,-f_v,1)/‖(-f_u,-f_v,1)‖이고 원점에서 ∇f = 0이다.
    p = np.zeros(3)
    normal = np.array([0., 0., 1.])
    dx = np.array([0.74, 0., 0.])
    dU = np.r_[A @ dx[:2], 0.]
    for tangent in (dx, dU):
        side = 0.14*tangent/np.linalg.norm(tangent)
        line([side, side+0.14*normal, 0.14*normal])
    add_point(p)
    add_arrow(p, normal, "U")
    add_arrow(p, dx, "dx")
    add_arrow(p, dU, "dU")
    label(p, "x", -5, -50)

    eye = np.array([0, -np.sqrt(1-0.72**2), 0.72])
    up = np.array([0, eye[2], -eye[1]])
    target = np.array([0.47,0.,0.]) - 0.15*up
    plotter.camera_position = [target + 30*eye, target, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.58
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
