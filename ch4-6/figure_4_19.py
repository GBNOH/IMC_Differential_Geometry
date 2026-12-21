"""그림 4.19: 접평면으로부터의 거리 D≈II/2. 이 이차곡면에서는 정확히 일치.

PDF 41쪽, 교재 133쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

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
        window_size=(1660, 1020),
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
        if len(surfaces) == 1:
            outline = vtkPolyDataSilhouette()
            outline.SetInputData(mesh)
            outline.SetCamera(plotter.camera)
            outline.SetEnableFeatureAngle(False)
            outline.SetBorderEdges(False)
            plotter.add_mesh(outline, color=INK, line_width=5, lighting=False,
                             reset_camera=False, render=False)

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
        formula = label if label == "d" else r"\mathbf{" + label + "}"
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
            point_size=20,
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

    # 위로 열린 이차곡면을 비스듬히 잘라 낸다.
    def surface(x, w):
        return xyz(x, w + 0.64*x, 0.34*x*x + 0.82*w*w)

    u, v = grid((0,1), (0,1), 161)
    x = -2.01 + 2.37*u + 1.05*v + 0.51*u*v
    w = -0.11 - 1.45*u + 1.51*v - 0.06*u*v
    w += 4*u*(1-u)*(0.64*v-0.32) + 4*v*(1-v)*(0.21-0.52*u)
    w = 1.5*np.tanh(1.04*w)
    patch = surface(x,w)
    add_surface(patch)
    for edge in (patch[0], patch[-1], patch[:,0], patch[:,-1]):
        line(edge, True)

    # 원점에서의 접평면은 z=0이다.
    a = np.array([-2.55,-2.85,0.])
    b = np.array([3.7,0.,0.])
    c = np.array([1.10,8.50,0.])
    plane = np.array([[a,a+c],[a+b,a+b+c]])
    add_surface(plane)
    add_curve([a,a+b,a+b+c,a+c,a], width=2.5)

    p = np.zeros(3)
    normal = np.array([0.,0.,1.])
    q = surface(0.96,-0.64*0.96)
    # q에서 법선에 내린 수선의 발 h까지, p에서 잰 길이가 d이다.
    height = (q-p) @ normal
    h = p + height*normal
    add_arrow(p, normal, "U")
    add_arrow(p, q-p)
    add_point(p)
    add_point(q)
    line([h,q])
    e = 0.10*(q-h)/np.linalg.norm(q-h)
    f = 0.10*normal
    line([h+e,h+e-f,h-f])
    label(p, "p", 0,-42)
    label(q, "q", 26,39)
    label((p+h)/2, "d", -65,0)

    # 괄호의 양 끝은 p와 h 높이에 맞춘다.
    t = np.linspace(0,1,100)
    gap = 0.045 + 0.032*np.exp(-((t-0.5)/0.06)**2)
    gap -= 0.035*(np.exp(-t/0.04)+np.exp((t-1)/0.04))
    line(xyz(-gap, 0, t*height))

    eye = np.array([0, -np.sqrt(1-0.18**2), 0.18])
    up = np.array([0, eye[2], -eye[1]])
    target = np.array([-0.14,0.,0.]) + 0.73*up
    plotter.camera_position = [target + 30*eye, target, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.95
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
