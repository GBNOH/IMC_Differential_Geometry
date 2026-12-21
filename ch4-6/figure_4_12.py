"""그림 4.12: 단면원과 윤환면 x=((R+r cos u)cos v,(R+r cos u)sin v,r sin u).

PDF 27쪽, 교재 119쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"
ACCENT = "#202020"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def sphere(u, v, r=1):
    """경도 u, 위도 v."""
    return xyz(r * np.cos(v) * np.cos(u), r * np.cos(v) * np.sin(u), r * np.sin(v))


def build_figure(off_screen=False):
    panels = 2
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1920, 840),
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
            line_width=2.6,
            lighting=False,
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
            distance = np.linspace(0, length[-1], 10 * max(1, round(length[-1] / (0.26 if panel == 1 else 0.135))) + 1)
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

        plotter.renderer.RemoveActor(actor)
        overlays[panel - 1].AddActor(actor)
        return actor

    def add_text(position, label, panel=1):
        plotter.subplot(0, panel - 1)
        position = np.asarray(position, float)
        framing_points[panel - 1].append(position.reshape(1, 3))
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position)
        if label == "x(u,v)":
            label = r"\mathbf{x}(u,v)"
        actor.SetInput(f"${label}$")
        prop = actor.GetTextProperty()
        set_font(prop)
        prop.SetFontSize(35)
        prop.SetColor(0.12, 0.12, 0.12)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        overlays[panel - 1].AddActor(actor)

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

    R, r = 2.0, 0.74
    u0, v0 = 0.82, 1.06
    pi = np.pi
    az, el = 0.75, 0.605
    eye = sphere(az, el)
    right = np.array([-np.sin(az), np.cos(az), 0])
    up = np.cross(eye, right)

    def surface(u, v, radius=r):
        rho = R + radius*np.cos(u)
        return xyz(rho*np.cos(v), rho*np.sin(v), radius*np.sin(u))

    def line(points, panel=1, dashed=False, width=2):
        add_curve(points, panel, width=width, dash="dash" if dashed else None)

    def arrow(a, b, panel=1):
        a, b = np.asarray(a), np.asarray(b)
        line([a, b], panel)
        f = (b-a)/np.linalg.norm(b-a)
        n = np.cross([0,-1,0] if panel == 1 else eye, f)
        n /= np.linalg.norm(n)
        line([b-0.14*f+0.045*n, b, b-0.14*f-0.045*n], panel, width=3)

    # xz 평면에서 원의 중심까지 거리는 R, 반지름은 r이다.
    center = surface(0, 0, 0)
    arrow([-1.85,0,0], [3.28,0,0])
    arrow([0,0,-1.47], [0,0,1.38])
    add_curve(surface(np.linspace(0, 2*pi, 320), 0), color="#00BFC5", width=2.4)
    add_point(center)
    line([center, surface(u0, 0)])
    arc = np.linspace(0, u0, 60)
    line(surface(arc, 0, 0.39))
    for x, start in [(0, 0.72), (R, 1.28)]:
        arrow([start,0,-1.16], [x,0,-1.16])
        line([[x,0,-1.32], [x,0,-1.01]])
    for x, z, label in [(3.22,-0.2,"x"), (-0.2,1.27,"z"), (R,-0.35,"(R, 0)"),
                        (1,-1.16,"R"), (R+0.1,0.42,"r"), (R+0.55,0.2,"u")]:
        add_text([x,0,z], label)

    # 단면원을 z축 둘레로 v만큼 회전한다.
    u, v = grid((0, 2*pi), (0, 2*pi), 201)
    add_surface(surface(u, v), 2, opacity=1.0)
    for angle in (0, v0):
        # 원의 법선이 시선과 직교하는 두 점에서 앞뒤가 바뀐다.
        phase = np.arctan2(eye[2], np.cos(el)*np.cos(angle-az))
        start = phase - pi/2
        line(surface(np.linspace(start, start+pi, 180), angle), 2)
        line(surface(np.linspace(start+pi, start+2*pi, 180), angle), 2, True)

    # 단면원의 중심이 그리는 원 중 앞쪽 호를 표시한다.
    sweep = np.linspace(az-pi/2-0.22, az+pi/2+0.22, 240)
    line(surface(0, sweep, 0), 2, width=1.65)
    origin = np.zeros(3)
    for axis, length in zip(np.eye(3), (3.94, 3.81, 3.0)):
        if axis[2]:
            line([origin, 2.15*axis], 2, True)
            arrow(2.15*axis, length*axis, 2)
        else:
            line([origin, (R-r)*axis], 2)
            line([(R-r)*axis, (R+r)*axis], 2, True)
            arrow((R+r)*axis, length*axis, 2)
    c = surface(0, v0, 0)
    p = surface(u0, v0)
    line([origin, (R-r)*c/R], 2)
    line([(R-r)*c/R, (R+r)*c/R], 2, True)
    line([(R+r)*c/R, 3.17*c/R], 2)
    line([c, p], 2, width=2.6)
    line(surface(arc, v0, 0.34), 2)
    line(0.55*surface(0, np.linspace(0, v0, 80), 0)/R, 2)
    add_point(p, panel=2)
    for pos, label in [(3.94*np.eye(3)[0]-0.15*right,"x"),
                       (3.81*np.eye(3)[1]-0.2*up,"y"), (3*np.eye(3)[2]-0.17*right,"z"),
                       (p+0.60*right-0.22*up,"x(u,v)"), (c+0.39*right-0.24*up,"u"),
                       (-0.16*right-0.43*up,"v")]:
        add_text(pos, label, 2)

    for panel, target, direction, vertical, scale in [
        (0, np.array([0.72, 0, 0]), np.array([0,-1,0]), [0,0,1], 2.89),
        (1, 0.04*up, eye, up, 2.87)
    ]:
        plotter.subplot(0, panel)
        plotter.camera_position = [target + 20*direction, target, vertical]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
        plotter.camera.clipping_range = (1, 40)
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
