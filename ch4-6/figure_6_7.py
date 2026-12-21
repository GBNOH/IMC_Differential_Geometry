"""그림 6.7. 구면의 두 다각형분할 (교재 247쪽, 예제 6.4.2)."""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

INK = "#202020"
TAU = 2 * np.pi


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def sphere(u, v, r=1):
    """경도 u, 위도 v."""
    return xyz(r * np.cos(v) * np.cos(u), r * np.cos(v) * np.sin(u), r * np.sin(v))



def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(2700, 870), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    plotter.render_window.SetNumberOfLayers(2)
    overlay = vtkRenderer()
    overlay.SetLayer(1)
    overlay.SetActiveCamera(plotter.camera)
    overlay.SetPreserveColorBuffer(True)
    overlay.InteractiveOff()
    plotter.render_window.AddRenderer(overlay)

    def ink(mesh, color=INK, width=3):
        actor = plotter.add_mesh(mesh, color=color, line_width=width, lighting=False,
                                 reset_camera=False, render=False)
        overlay.AddActor(actor)
        return actor

    def edge(points, dashed=False):
        if dashed:
            for part in np.array_split(np.linspace(*points, 141), 25)[::2]:
                edge(part)
        else:
            ink(pv.lines_from_points(points))

    def arrow(start, end):
        direction = np.array([np.sign(end-start), 0., 0.])
        edge(np.array([[start, 0., 0.], [end, 0., 0.]]))
        ink(pv.Cone(center=[end, 0., 0.]-0.055*direction, direction=direction,
                    height=0.11, radius=0.034))

    def globe(center, index):
        ball = pv.Sphere(radius=1, center=center, theta_resolution=151, phi_resolution=151)
        palette = [f"#{i:02x}ffff" for i in range(128, 256)]
        plotter.add_mesh(ball, scalars=(ball.points-center) @ [-0.25, 0.35, 1],
                         cmap=palette, lighting=False, show_scalar_bar=False)
        outline = vtkPolyDataSilhouette()
        outline.SetInputData(ball)
        outline.SetCamera(plotter.camera)
        outline.SetEnableFeatureAngle(False)
        outline.SetDirectionToSpecifiedVector()
        plotter.camera.AddObserver("ModifiedEvent", lambda cam, _: outline.SetVector(*cam.GetViewPlaneNormal()))
        ink(outline)
        label = vtkBillboardTextActor3D()
        label.SetInput(r"$\mathcal{D}_"+str(index)+"$")
        label.SetPosition(*(center+[0, -1.18, 0]))
        prop = label.GetTextProperty()
        prop.SetColor(0, 0, 0)
        prop.SetFontSize(60)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        overlay.AddActor(label)

    def arc(points, center, cyan):
        mesh = pv.lines_from_points(points)
        ink(mesh, "#00D4DD" if cyan else INK, 4 if cyan else 3)
        edges = np.arange(len(points)-1)
        distance = np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()
        def update(camera, event):
            front = (points[:-1]-center) @ camera.GetViewPlaneNormal() >= 0
            keep = edges[front | (distance % 0.105 < 0.058)]
            mesh.lines = np.c_[np.full(len(keep), 2), keep, keep+1].ravel()
        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    def dot(point, center):
        actor = ink(pv.Sphere(center=point, radius=0.035))
        def update(camera, event):
            actor.SetVisibility(bool((point-center) @ camera.GetViewPlaneNormal() >= 0))
        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    # 육면체와 삼각기둥에서 앞면의 네 꼭짓점을 먼저 나열한다.
    cube = np.array([[-4.43, -0.73, 0.4], [-3.17, -0.73, 0.4],
                     [-3.17, -0.08, 0.4], [-4.43, -0.08, 0.4]])
    cube = np.vstack((cube, cube+[0.34, 0.51, -0.8]))
    prism = np.array([[2.85, -0.82, 0.42], [3.98, -0.82, 0.42],
                      [3.98, 0.34, 0.42], [2.85, 0.34, 0.42],
                      [3.62, -0.27, -0.53], [3.62, 0.89, -0.53]])
    for vertices in (cube, prism):
        n = len(vertices)
        for i in range(4):
            edge(vertices[[i, (i+1) % 4]])
            back = 4+i if n == 8 else 4+i//2
            edge(vertices[[i, back]], i == 0 if n == 8 else i < 2)
        if n == 8:
            for i in range(4):
                edge(vertices[[4+i, 4+(i+1) % 4]], i in (0, 3))
        else:
            edge(vertices[[4, 5]], True)

    arrow(-2.73, -2.41)
    arrow(2.70, 2.38)
    t = np.linspace(0, 1, 241)
    latitude = np.arccos(0.435)
    for index, offset in enumerate((-1.22, 1.24), 1):
        center = np.array([offset, 0., 0.])
        globe(center, index)
        angles = np.deg2rad([39, 139, 194, 274] if index == 1 else [45, 130, 245, 292])

        def point(a, b):
            q = sphere(a, b)
            if index == 1:
                # 앞뒤 사각형이 겹치지 않도록 분할 전체를 기울인다.
                c, s = np.cos(0.20), np.sin(0.20)
                q = q @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
                q = q @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
            return center + q

        # 앞면은 위도선 위의 네 호로 나눈다.
        for i, a in enumerate(angles):
            b = angles[i+1] if i < 3 else angles[0]+TAU
            arc(point(a+(b-a)*t, latitude), center, False)
            dot(point(a, latitude), center)
            if index == 1:
                # 육면체는 뒷면도 사각형이다.
                arc(point(a+(b-a)*t, -latitude), center, False)
                dot(point(a, -latitude), center)
                arc(point(a+0.12*np.sin(np.pi*t), latitude*(1-2*t)), center, True)
            else:
                # 삼각기둥에서는 두 변씩 뒤쪽의 한 꼭짓점에서 만난다.
                target = np.pi/2 if i < 2 else 3*np.pi/2
                longitude = a+(target-a)*t**3
                if i >= 2:
                    longitude += np.sign(a-target)*0.52*np.sin(np.pi*t)
                arc(point(longitude, latitude-(2.0 if i < 2 else 2.65)*t), center, True)
        if index == 2:
            for a in (np.pi/2, 3*np.pi/2):
                dot(point(a, latitude-(2.0 if a < np.pi else 2.65)), center)
            arc(point(np.pi/2, (latitude-2)*(1-t)+(2.65-latitude-np.pi)*t), center, True)

    target = np.array([-0.22, -0.12, 0.])
    plotter.camera_position = [target+[0, 0, 16], target, (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.48
    plotter.camera.clipping_range = (0.1, 50)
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
