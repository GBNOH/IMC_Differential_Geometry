"""그림 4.17: 매개변수 작은 직사각형의 상과 면적요소 |x_u×x_v|du dv.

PDF 37쪽, 교재 129쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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
            distance = np.linspace(0, length[-1], max(1, round(length[-1]/0.125))*10+1)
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
        formula = label.replace("x", r"\mathbf{x}").replace("Δ", r"\Delta ")
        actor.SetInput(f"${formula}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(49)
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
        tip_height = min(0.13, 0.20 * length)
        end = origin + vector
        shaft = add_curve([origin, end - tip_height * direction], panel, color, 4)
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
            text.SetDisplayOffset(-33, 78 if label == "Δx_u" else -49)

    def line(points, dashed=False):
        actor = add_curve(points, width=3.0, dash=dashed)
        overlays[0].AddActor(actor)

    def label(point, text, x, y):
        actor = add_text(point, text)
        actor.SetDisplayOffset(x, y)
        if text.startswith('x('):
            actor.GetTextProperty().SetBackgroundColor(1, 1, 1)
            actor.GetTextProperty().SetBackgroundOpacity(0.87)

    # 좌표곡선과 경계선을 모두 같은 곡면 위에 놓는다.
    def graph(x, y):
        return xyz(x, y, 0.24*x + 0.42*y - 0.13*x*x - 0.18*y*y)

    def surface(u, v):
        x = 1.18*u + 0.63*v + 0.17*v*v - 0.16*u*v - 0.04*u*u
        y = -0.23*u + 0.88*v - 0.18*u*u - 0.08*u*v - 0.06*v*v
        return graph(x, y)

    du, dv = 1., 1.
    u, v = grid((0, du), (0, dv), 101)
    patch = surface(u, v)
    add_surface(patch)
    P, Q, R, T = patch[0,0], patch[-1,0], patch[-1,-1], patch[0,-1]

    # 교재에서 실선과 점선이 만나는 양 끝을 기준으로 외곽을 잇는다.
    def boundary(knots, dashed=False):
        knots = np.asarray(knots, float)
        extended = np.vstack([2*knots[0]-knots[1], knots, 2*knots[-1]-knots[-2]])
        t = np.linspace(0, 1, 61)[:,None]
        arcs = []
        for i in range(len(knots)-1):
            a,b,c,d = extended[i:i+4]
            arcs.append(b + 0.5*t*((c-a) + t*((2*a-5*b+4*c-d) + t*(3*b-a-3*c+d))))
        x, y = np.vstack(arcs).T
        line(graph(x, y), dashed)
        return np.column_stack((x,y))

    left, right = (-1.46,-0.73), (3.33,0.17)
    top = boundary([left, (-1.50,-0.39), (-1.17,0.20), (-0.50,0.91), (0.29,1.35),
              (1.18,1.47), (2.07,1.32), (2.84,0.94), (3.24,0.52), right])
    bottom = boundary([left, (-1.10,-0.86), (-0.30,-0.91), (0.61,-0.98), (0.77,-1.13),
              (0.79,-1.75), (1.19,-2.00), (1.78,-1.85), (2.05,-1.15),
              (2.56,-0.46), (3.13,-0.06), right], True)

    # 각 좌표곡선을 외곽선과 만나는 곳까지 연장한다.
    border = np.vstack([top, bottom[::-1]])
    def coordinate_curve(f):
        def inside(t):
            x, y = f(t)[:2]
            a, b = border[:-1], border[1:]
            crossing = (a[:,1] > y) != (b[:,1] > y)
            a, b = a[crossing], b[crossing]
            hits = a[:,0] + (y-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1])
            return np.count_nonzero(hits > x) % 2

        def endpoint(direction):
            near, far = 0.5, 0.5 + direction*2.5
            for _ in range(36):
                mid = (near+far)/2
                if inside(mid):
                    near = mid
                else:
                    far = mid
            return near

        line(f(np.linspace(endpoint(-1), endpoint(1), 301)))

    for v0 in (0., dv):
        coordinate_curve(lambda t: surface(t, v0))
    for u0 in (0., du):
        coordinate_curve(lambda t: surface(u0, t))

    # P에서의 편미분에 매개변수 증분을 곱한다.
    xu = np.array([1.18,-0.23,0.24*1.18-0.42*0.23])
    xv = np.array([0.63,0.88,0.24*0.63+0.42*0.88])
    add_arrow(P, du*xu, "Δx_u")
    add_arrow(P, dv*xv, "Δx_v")
    for point, name, coords, dx, dy, sx, sy in [
        (P, "P", "x(u,v)", 10,-43, 26,-110),
        (Q, "Q", "x(u+Δu,v)", 0,-49, 102,-114),
        (R, "R", "x(u+Δu,v+Δv)", 61,20, 168,-62),
        (T, "T", "x(u,v+Δv)", 12,59, 235,12),
    ]:
        add_point(point)
        label(point, name, dx, dy)
        label(point, coords, sx, sy)

    target = np.array([1.01,-0.26,0])
    plotter.camera_position = [target+[0,0,30], target, (0,1,0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.08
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
