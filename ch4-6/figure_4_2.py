"""그림 4.2: 단위원판 (u,v) → (u,v,√(1-u²-v²)), 위쪽 반구면.

PDF 10쪽, 교재 102쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
import sys
import vtkmodules.vtkRenderingMatplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.pyvista_tools import add_arrow, add_curve, billboard_label, make_overlay_renderer


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x,y,z), axis=-1)


from modules.pyvista_tools import fix_left_panel


def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(2400,860), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    front = make_overlay_renderer(plotter)
    endpoints = []

    def surface(p, flat):
        mesh = pv.StructuredGrid(*np.moveaxis(p,-1,0))
        if flat:
            plotter.add_mesh(mesh, color="#ccffff", lighting=False)
        else:
            plotter.add_mesh(mesh, scalars=p[...,0].ravel(order="F"), lighting=False,
                             cmap=[f"#{i:02x}ffff" for i in range(255,30,-1)], show_scalar_bar=False)

    def line(path, dashed=False):
        return add_curve(plotter,path,dashed=dashed,width=3.2,front=front)

    def arrow(a,b):
        endpoints.extend([a,b])
        tip = 17*np.linalg.norm(b-a)/np.linalg.norm((b-a)[:2])
        add_arrow(plotter,a,b,tip=tip,radius=5,width=3.2,front=front)

    def dot(p):
        actor = plotter.add_mesh(pv.Sphere(radius=4.6,center=p), color="black",lighting=False)
        front.AddActor(actor)

    def label(p,text):
        formula = text.replace("𝐱",r"\mathbf{x}").replace("−","-")
        billboard_label(plotter,p,"$"+formula+"$",size=53,front=front)

    def outline(center, pole):
        angle = np.linspace(0,np.pi,361)[:,None]
        mesh = line(center+140*xyz(np.cos(angle[:,0]),np.sin(angle[:,0]),0)).mapper.dataset

        def update(camera,event):
            eye = np.asarray(camera.GetViewPlaneNormal())
            side = np.cross(pole,eye)
            if np.linalg.norm(side) > 1e-8:
                side /= np.linalg.norm(side)
                mesh.points = center+140*(np.cos(angle)*side+np.sin(angle)*np.cross(eye,side))

        plotter.camera.AddObserver("ModifiedEvent",update)
        update(plotter.camera,None)

    # 두 그림의 단위 길이는 교재처럼 서로 다르게 잡았다.
    left = np.array([-365., -8., 0.])
    right = np.array([268., -50., 0.])
    t = np.linspace(0, 2*np.pi, 721)
    u, v = 0.42, 0.49

    def circle(radius):
        return xyz(radius*np.cos(t), radius*np.sin(t), 0)

    disk = circle(115)
    surface(left + np.linspace(0, 1, 41)[:,None,None]*disk, True)
    line(left+disk, True)
    arrow(left+[-214,0,0], left+[218,0,0])
    arrow(left+[0,-177,0], left+[0,185,0])
    for x,y,text in [(210,-18,"u"), (-14,179,"v"), (-16,-18,"O"),
                     (127,-19,"1"), (-136,-21,"−1"), (-13,133,"1"), (-23,-135,"−1")]:
        label(left+[x,y,0], text)
    point = left + 115*np.array([u,v,0])
    dot(point)
    label(point+[16,-23,0], "(u,v)")

    s = np.linspace(0,1,101)
    path = xyz(-107+144*s, 65+63*s*(1-s)-4*s, 0)
    line(path[:-16])
    arrow(path[-17],path[-1])
    label((-26,62,0), "𝐱")

    # 시선에 수직인 두 단위벡터로 화면의 가로와 세로를 정한다.
    c, b = np.cos(0.33), np.sin(0.33)
    h, k = 0.21, np.sqrt(1-0.21**2)
    rotation = np.array([[-b,c,0], [-h*c,-h*b,k], [k*c,k*b,h]])

    def image(p):
        return right + 140*(np.asarray(p) @ rotation.T)

    # 위도로 나누면 적도 가까이에서도 삼각형이 길게 늘어나지 않는다.
    phi = np.linspace(0,np.pi/2,101)[:,None]
    hemisphere = xyz(np.cos(phi)*np.cos(t), np.cos(phi)*np.sin(t), np.sin(phi))
    surface(image(hemisphere), False)
    line(image(circle(1)), True)
    outline(right, rotation[:,2])
    for axis, length, name, shift in zip(np.eye(3), (4.12,2.28,1.75), "xyz",
                                          [(-12,0,0),(-6,-19,0),(-16,-4,0)]):
        end = image(length*axis)
        arrow(right, end)
        label(end+shift, name)
    label(right+[2,-17,0], "O")
    label(image([1,0,0])+[3,-20,0], "1")
    label(image([0,1,0])+[16,-14,0], "1")
    foot = image([u,v,0])
    top = image([u,v,np.sqrt(1-u*u-v*v)])
    line(np.linspace(foot,top,97), True)
    dot(foot)
    dot(top)
    label(foot+[0,-23,0], "(x,y)")
    label(top+[0,23,0], "𝐱(u,v)")

    plotter.camera_position = [(0,0,3000),(0,0,0),(0,1,0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 222
    plotter.camera.clipping_range = (1,6000)
    last_view = np.array([0.,0.,1.])

    def fit_axes(camera, event):
        eye = np.array(camera.GetViewPlaneNormal())
        if np.allclose(eye,last_view):
            return
        last_view[:] = eye
        horizontal = np.cross(camera.GetViewUp(),eye)
        if np.linalg.norm(horizontal) < 1e-8:
            return
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(eye,horizontal)
        limits = np.asarray(endpoints[-6:]) - [337,0,0]
        camera.SetParallelScale(max(222, max(abs(limits @ vertical))+32,
                                    (max(abs(limits @ horizontal))+32)*860/1018))

    fix_left_panel(plotter, 54, 337)
    plotter.camera.AddObserver("ModifiedEvent",fit_axes)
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
