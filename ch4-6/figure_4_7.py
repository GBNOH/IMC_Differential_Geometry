"""그림 4.7: 매개변수곡선 및 편속도벡터 x_u, x_v의 개념도.

PDF 22쪽, 교재 114쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

INK = "#202020"
ACCENT = "#202020"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


from modules.pyvista_tools import fix_left_panel


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2680, 1000),
        border=False,
    )
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    framing_points = [[] for _ in range(panels)]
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
        mesh = mesh.extract_surface(algorithm="dataset_surface").clean(tolerance=1.0e-9)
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
            # 점선 간격을 호의 길이에 맞춘다.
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
        actor.SetInput(label)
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
            point_size=17,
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
        tip_height = min(0.18, 0.42 * length)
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
            prop.SetVerticalJustificationToCentered()
            gap = max(10, prop.GetFontSize() // 3)
            if label == r"$\mathbf{x}_v(u_0,v_0)$":
                prop.SetJustificationToRight()
                text.SetDisplayOffset(-2*gap, gap)
            else:
                prop.SetJustificationToLeft()
                text.SetDisplayOffset(-gap, -5*gap)

    def line(points, width=2.6, dashed=False):
        actor = add_curve(points, width=width, dash=dashed)
        overlays[0].AddActor(actor)

    def surface(points, flat):
        add_surface(points, opacity=0.72 if flat else 1)

    from scipy.interpolate import RectBivariateSpline

    def pos(x, y, z=0):
        return xyz((np.asarray(x)-670)/100, (250-np.asarray(y))/100, z)

    # 각 행은 v가 일정한 곡선이다. 왼쪽 아래부터 위로 읽는다.
    rows = np.array([
        [(821,485), (886,403), (975,345), (1091,315)],
        [(773,445), (846,363), (950,294), (1081,253)],
        [(742,397), (809,308), (933,233), (1080,191)],
        [(722,332), (791,264), (923,178), (1086,138)],
        [(711,267), (782,187), (919,109), (1098,88)],
    ])
    coords = [RectBivariateSpline(np.arange(5), [0,1,2.35,4], data)
              for data in np.moveaxis(rows,-1,0)]

    # 왼쪽 경계에서도 편미분이 0이 되지 않도록 지수함수로 간격을 조절한다.
    def patch(u, v):
        # u₀, v₀에서 두 매개변수곡선이 만난다.
        s, t = (3**((u-1)/2)-1)/2, v-1.5
        x, y = (f.ev(t,s) for f in coords)
        return pos(x, y, 0.16*s - 0.09*(s-1)**2 - 0.10*(t-2)**2 + 0.14*t)

    def domain(u, v):
        return pos(85+69*u, 428-45*v)

    u0, v0 = 3., 3.5
    u = np.linspace(1,5,161)
    v = np.linspace(1.5,5.5,161)
    a,b = np.meshgrid(u,v)
    surface(domain(a,b), True)
    surface(patch(a,b), False)
    for j in range(5):
        line(domain(u, 1.5+j), dashed=j in (0,4))
        line(domain(1+j, v), dashed=j in (0,4))
        line(patch(u, 1.5+j))
    for i in (1,3,1+2*np.log(5.7)/np.log(3),5):
        line(patch(i,v))

    def arrow(start, end):
        add_arrow(start, end-start)

    arrow(pos(15,428),pos(496,428))
    arrow(pos(85,481),pos(85,94))
    line([pos(292,422),pos(292,434)])
    line([pos(79,270),pos(91,270)])
    add_point(domain(u0,v0))
    for x,y,text in [(487,452,"u"),(65,102,"v"),(292,451,"u_0"),(62,270,"v_0"),
                     (292,293,"(u_0,v_0)"),(451,220,"D"),(544,110,r"\mathbf{x}")]:
        add_text(pos(x,y), "$"+text+"$")

    def pointer(start, control, end):
        t = np.linspace(0,1,101)[:,None]
        path = (1-t)**2*start + 2*t*(1-t)*control + t**2*end
        line(path[:-22])
        arrow(path[-23],end)

    pointer(pos(478,151),pos(545,112),pos(610,151))
    point = patch(u0,v0)
    h = 1e-5
    xu = (patch(u0+h,v0)-patch(u0-h,v0))/(2*h)
    xv = (patch(u0,v0+h)-patch(u0,v0-h))/(2*h)
    add_point(point)
    add_arrow(point,xu,r"$\mathbf{x}_u(u_0,v_0)$")
    add_arrow(point,xv,r"$\mathbf{x}_v(u_0,v_0)$")
    add_text(pos(710,451),r"$\mathbf{x}(u_0,v_0)$")
    pointer(pos(697,429),pos(723,350),point)
    add_text(pos(1095,349),r"$\mathbf{x}(D)$")
    add_text(pos(815,34),r"$\mathbf{x}(u_0,v):$")
    add_text(pos(862,76),"v-매개변수곡선")
    pointer(pos(826,103),pos(815,172),patch(u0,5.04))
    add_text(pos(1161,204),r"$\mathbf{x}(u,v_0):$")
    add_text(pos(1210,245),"u-매개변수곡선")
    pointer(pos(1102,222),pos(1055,219),patch(4.72,v0))

    plotter.camera_position = [(0,0,24),(0,0,0),(0,1,0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 2.56
    plotter.camera.clipping_range = (0.1,100)
    fix_left_panel(plotter, -0.45, 3.2)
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
