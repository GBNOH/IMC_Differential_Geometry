"""그림 6.13 · 평면, 구면, 의구면 위에 그린 측지삼각형의 내각 합.

PDF 160쪽, 교재 252쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("A zero vector has no unit direction.")
    return v / length


def pseudosphere(u, v):
    """K=-1인 의구면. v>1에서 제1기본형식은 (du²+dv²)/v²이다."""
    return xyz(np.sin(u) / v, -np.cos(u) / v,
               np.arccosh(v) - np.sqrt(v**2 - 1) / v)



def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(2800, 980), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    def line(path):
        mesh = pv.lines_from_points(np.asarray(path, dtype=float))
        plotter.add_mesh(mesh, color="#101010", line_width=4.4, lighting=False)
        return mesh

    def outline(center, t):
        mesh = line(center + 169*xyz(np.cos(t), np.sin(t), 0))

        def update(camera, event):
            view = np.array(camera.GetViewPlaneNormal())
            right = np.cross(camera.GetViewUp(), view)
            if np.linalg.norm(right) > 1e-8:
                right = unit(right)
                up = np.cross(view, right)
                mesh.points = center + 169*(np.cos(t[:,None])*right + np.sin(t[:,None])*up)

        plotter.camera.AddObserver("ModifiedEvent", update)

    def great_circle(path, normals):
        mesh = line(path)
        def update(camera, event):
            front = normals[:-1] @ camera.GetViewPlaneNormal() >= 0
            ids = np.flatnonzero(front | (np.arange(len(front)) % 13 < 7))
            mesh.lines = np.column_stack((np.full(len(ids), 2), ids, ids+1)).ravel()
        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    def fill(points, color):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        plotter.add_mesh(mesh, color=color, lighting=False)

    def label(point, text):
        actor = vtkBillboardTextActor3D()
        actor.SetInput(text)
        actor.SetPosition(*point)
        prop = actor.GetTextProperty()
        prop.SetColor(0, 0, 0)
        prop.SetFontFamilyToTimes()
        prop.SetItalic(text.isalpha())
        prop.SetFontSize(88)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.renderer.AddActor(actor)

    t = np.linspace(0, 2*np.pi, 721)
    s, w = grid((0, 1), (0, 1), 81)

    def triangle(vertices, project, labels, extension, color):
        a, b, c = vertices
        base = (1-w[..., None])*b + w[..., None]*c
        fill(project((1-s[..., None])*a + s[..., None]*base), color)
        angles = []
        for j, vertex in enumerate(vertices):
            def edge(k, end=1):
                v = vertices[k % 3] - vertex
                return project(vertex + np.linspace(0, end, 301)[:, None]*v)

            left, right = edge(j+1), edge(j-1)
            u, v = unit(left[1]-left[0]), unit(right[1]-right[0])
            angles.append(np.arccos(np.clip(u @ v, -1, 1)))
            # 각 변을 따라 같은 거리만큼 이동한 두 점 사이에 각 표시를 그린다.
            def mark(path, k):
                dist = np.linalg.norm(path-path[0], axis=1)
                fraction = np.argmin(abs(dist-16)) / (len(path)-1)
                return fraction*(vertices[k % 3]-vertex)

            f = np.linspace(0, 1, 61)[:, None]
            delta = (1-f)*mark(left, j+1) + f*mark(right, j-1)
            for _ in range(3):
                distance = np.linalg.norm(project(vertex+delta)-left[0], axis=1)
                delta *= (16/distance)[:, None]
            line(project(vertex+delta))
            offset = np.array([*labels[j], 0])
            label(left[0]+offset, "ABC"[j])
            if extension[j] is not None:
                line(left)
                if extension[j]:
                    line(edge(j+1, -extension[j]))
                    direction = vertex - vertices[(j+1) % 3]
                    line(project(vertex - np.linspace(1, 1+extension[j], 61)[:, None]*direction))
        return sum(angles)

    # (1) 기울여 놓은 평면
    def flat(p):
        x, y = np.moveaxis(p, -1, 0)
        return xyz(x, y, 0.65*y)

    line(flat(np.array([[-665,-99], [-305,-99], [-186,142], [-546,142], [-665,-99]])))
    plane_sum = triangle(np.array([[-440,71], [-527,-31], [-352,-31]]), flat,
                         [(8,27), (-21,-1), (24,-1)], [0,0,0], "#caffff")

    # (2) 원점에서 구면으로 방사 투영하면 선분은 대원호가 된다.
    center = np.array([60, 22, 0])
    xy = np.array([[4,72], [-48,-32], [69,-24]])
    corners = np.c_[xy, np.sqrt(169**2 - np.sum(xy**2, axis=1))]
    def globe(p):
        return center + 169*unit(p)
    sphere_sum = triangle(corners, globe, [(-14,37), (-34,-26), (38,-28)],
                          [None,None,0.17], "#aaffff")
    outline(center, t)
    for a, b in zip(corners, corners[1:]):
        x = unit(a)
        y = unit(b - (b @ x)*x)
        circle = np.cos(t[:,None])*x + np.sin(t[:,None])*y
        great_circle(center + 169*circle, circle)

    # (3) 상반평면을 클라인 원판으로 옮기면 측지선이 직선이 된다.
    def horn(u, v):
        x, y, z = np.moveaxis(pseudosphere(u, v), -1, 0)
        h = np.sqrt(1-0.3**2)
        return [488,-105,0] + 169*xyz(x, 0.3*y+h*z, 0.3*z-h*y)

    def inverse(p):
        x, y = np.moveaxis(p, -1, 0)
        return horn(x/(1-y), np.sqrt(1-x*x-y*y)/(1-y))

    line(horn(t, 1.0))
    for sign in (-1,1):
        line(horn(sign*np.pi/2, np.geomspace(1, 9.5, 300)))
    u = np.array([-0.04, -0.44, 0.52])
    v = np.array([2.58, 1.38, 1.38])
    q = u*u + v*v
    klein = np.c_[2*u/(1+q), (q-1)/(1+q)]
    horn_sum = triangle(klein, inverse, [(36,18), (11,-25), (-12,-25)],
                        [0.13,0.14,0.13], "#aaffff")
    if not (np.isclose(plane_sum, np.pi) and horn_sum < np.pi < sphere_sum):
        raise ValueError("측지삼각형의 내각 합을 확인하세요.")
    for j, x in enumerate((-445,60,495), 1):
        label((x,-208,0), f"({j})")

    plotter.camera_position = [(0,0,3500), (0,0,0), (0,1,0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 249
    plotter.camera.clipping_range = (10, 7000)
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
