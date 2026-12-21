"""그림 4.3. 점 p의 근방을 포함하는 좌표조각 (교재 103쪽, 정의 4.5)."""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.pyvista_tools import (
    add_arrow, add_curve, billboard_label, create_plotter, make_overlay_renderer, show_plotter,
)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def height(x, y):
    # p를 지나는 곡면의 앞쪽은 비스듬히 기울어진 그래프다.
    return 85 + 90*np.tanh((x-y-240)/145)


def chart(u, v):
    x = 140 + 152*u + (72+14*u)*v - 35*v*(1-v)
    y = -64 + 12*u + (145-27*u)*v + (28+45*v)*u*(1-u)
    return xyz(x,y,height(x,y))


def torus():
    # 중심이 서로 다른 두 타원 사이를 한 바퀴 돌면서 앞면과 뒷면을 잇는다.
    t, w = np.meshgrid(np.linspace(0,2*np.pi,361),np.linspace(0,2*np.pi,181))
    c, s = np.cos(t), np.sin(t)
    outer = xyz(345+248*c, 0+86*c+184*s, 0)
    inner = xyz(482+42*c, -13+30*c+27*s, 0)
    xy = inner + (outer-inner)*((1-np.cos(w))/2)[...,None]
    x,y = xy[...,0],xy[...,1]
    z = height(x,y) + 83*(np.sin(np.pi/2*np.clip(np.sin(w)/0.38,-1,1))-1)
    return xyz(x,y,z)


from modules.pyvista_tools import fix_left_panel


def build_figure():
    plotter = create_plotter((2520,940))
    front = make_overlay_renderer(plotter)
    labels = make_overlay_renderer(plotter)
    plotter.render_window.SetNumberOfLayers(3)
    labels.SetLayer(2)

    def line(points, dashed=False):
        add_curve(plotter,points,dashed=dashed,width=3.2,front=front)

    def label(point,text,offset=(0,0)):
        billboard_label(plotter,point,"$"+text+"$",size=58,front=labels,offset=offset)

    def fill(points,color):
        mesh = pv.StructuredGrid(*np.moveaxis(points,-1,0))
        plotter.add_mesh(mesh,color=color,lighting=False)

    origin = np.array([-528,-125,0])
    for end, name, offset in [([-204,-125,0],"u",(-15,-38)),([-528,132,0],"v",(-32,-10))]:
        direction = np.array(end)-origin
        add_arrow(plotter,origin-0.24*direction,end,tip=19,radius=6,width=3)
        label(end,name,offset)

    t = np.linspace(0,1,181)
    u,v = np.meshgrid(t,t)
    domain = xyz(-473+183*u,-42+97*v,0)
    fill(domain,"#caffff")
    label((-314,32,0),"D")
    path = xyz(-141+150*t,11+50*t*(1-t)+5*t,0)
    line(path[:-27])
    add_arrow(plotter,path[-28],path[-1],tip=20,radius=6,width=3)
    label((-72,43,0),r"\mathbf{x}")

    points = torus()
    x,y,z = np.moveaxis(points,-1,0)
    mesh = pv.StructuredGrid(x,y,z).extract_surface(algorithm="dataset_surface").clean(tolerance=1e-7)
    if mesh.n_open_edges or mesh.n_points != mesh.n_cells:
        raise ValueError("윤환면의 이음매와 오일러 지표를 확인하세요.")
    x,y,z = mesh.points.T
    shade = np.exp(-((x-y-410)/85)**2-((x+y-400)/265)**2)
    plotter.add_mesh(mesh,scalars=shade,show_scalar_bar=False,lighting=False,
                     cmap=[f"#{i:02x}{j:02x}{j:02x}" for i,j in zip(
                         np.linspace(203,89,256,dtype=int),np.linspace(255,216,256,dtype=int))])
    label(points[90,20],"M",(65,33))

    patch = chart(u,v)
    sample = patch[::6,::6].reshape(-1,3)
    _, nearest = mesh.find_closest_cell(sample, return_closest_point=True)
    assert np.max(np.linalg.norm(nearest-sample,axis=1)) < 0.25
    for region in (domain,patch):
        for edge in (region[0],region[-1],region[:,0],region[:,-1]):
            line(edge,True)
    label(chart(0.87,1),r"\mathbf{x}(D)",(0,48))

    # 각 방향에서 ||x(u,v)-p|| = ε인 점을 이분법으로 찾는다.
    center = np.array([0.52,0.53])
    p = chart(*center)
    angle = 2*np.pi*t
    directions = np.array([np.cos(angle),np.sin(angle)])
    limit = np.min(np.where(directions>=0,1-center[:,None],center[:,None]) /
                   np.maximum(abs(directions),1e-12),axis=0)
    epsilon = 48
    def radial(r):
        return chart(*(center[:,None]+r*directions))

    assert np.all(np.linalg.norm(radial(limit)-p,axis=1)>epsilon)
    low, high = np.zeros_like(t), limit
    for _ in range(32):
        mid = (low+high)/2
        inside = np.linalg.norm(radial(mid)-p,axis=1)<epsilon
        low,high = np.where(inside,mid,low),np.where(inside,high,mid)
    neighborhood = radial(low)
    assert np.allclose(np.linalg.norm(neighborhood-p,axis=1),epsilon)
    disk = np.stack([radial(f*low) for f in np.linspace(0,1,41)])
    actor = plotter.add_mesh(pv.StructuredGrid(*np.moveaxis(disk,-1,0)),color="#70e2e2",lighting=False)
    front.AddActor(actor)
    line(neighborhood,True)
    front.AddActor(plotter.add_mesh(pv.Sphere(radius=5,center=p),color="black",lighting=False))
    label(p,r"\mathbf{p}",(-10,-38))
    label(p,r"\mathfrak{N}(\mathbf{p})",(-150,-63))

    plotter.camera_position = [(0,0,2600),(0,0,0),(0,1,0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 241
    plotter.camera.clipping_range = (1,5500)
    fix_left_panel(plotter, 25, 345)
    return plotter


if __name__ == "__main__":
    show_plotter(build_figure())
