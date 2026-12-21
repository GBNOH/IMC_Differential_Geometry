"""그림 4.11 · x축 둘레의 회전면과 위도선, 경도선 (교재 118쪽).

x(u,v) = (g(u), h(u)*cos(v), h(u)*sin(v)), 0 <= u <= 1.
PYVISTA_SCREENSHOT으로 PNG 저장 경로를 지정한다.
"""
import os
import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D

SHEAR_X, SHEAR_Y = 0.25, 0.25
VIEW = np.array([SHEAR_X, SHEAR_Y, 1.0])
VIEW /= np.linalg.norm(VIEW)


def g(u):
    return 0.62 + 3.04*np.asarray(u)


def h(u):
    return 1.00 + 1.34*(np.asarray(u)-0.5)**2


def surface_point(u, v):
    u, v = np.broadcast_arrays(u,v)
    return np.stack([g(u),h(u)*np.cos(v),h(u)*np.sin(v)],axis=-1)


save_image = os.environ.get("PYVISTA_SCREENSHOT")
p = pv.Plotter(off_screen=save_image is not None, window_size=(1450, 920))
p.set_background("white")
p.enable_anti_aliasing("ssaa")
target = np.array([1.55, 0.31, 0.0])
p.camera_position = [target + np.array([0,0,30]), target, (0,1,0)]
p.camera.parallel_projection = True
p.camera.SetViewShear(SHEAR_X, SHEAR_Y, 1.0)
p.camera.parallel_scale = 2.38
p.camera.clipping_range = (0.1, 100)

# 보조선과 수식은 같은 시점에서 곡면 위에 겹쳐 그린다.
front = vtkRenderer()
front.SetLayer(1)
front.SetActiveCamera(p.camera)
front.SetPreserveColorBuffer(True)
front.SetPreserveDepthBuffer(False)
front.InteractiveOff()
p.render_window.SetNumberOfLayers(2)
p.render_window.AddRenderer(front)


def curve(points, dashed=False, on_top=True, width=1.4):
    points = np.asarray(points, dtype=float)
    mesh = pv.PolyData()
    mesh.points = points
    i = np.arange(len(points)-1)
    if dashed:
        i = i[(i//6) % 2 == 0]
    mesh.lines = np.c_[np.full(len(i), 2), i, i+1].ravel()
    actor = p.add_mesh(mesh, color="#202020", line_width=width,
                       lighting=False, reset_camera=False)
    if on_top:
        front.AddActor(actor)
    return actor


def label(point, text, size=27):
    actor = vtkBillboardTextActor3D()
    actor.SetPosition(*point)
    actor.SetInput(text)
    prop = actor.GetTextProperty()
    prop.SetFontFamilyToTimes()
    if not text.startswith("$"):
        for font in (os.getenv("FIGURE_FONT"), "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                     "C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
            if font and os.path.isfile(font):
                prop.SetFontFamilyAsString("File")
                prop.SetFontFile(font)
                break
    prop.SetFontSize(size)
    prop.SetColor(0,0,0)
    prop.SetJustificationToCentered()
    prop.SetVerticalJustificationToCentered()
    front.AddActor(actor)


def arrow(start, end, tip=0.12, radius=0.045):
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = end-start
    direction /= np.linalg.norm(direction)
    curve([start, end-tip*direction], width=1.5)
    actor = p.add_mesh(pv.Cone(center=end-tip*direction/2, direction=direction,
                              height=tip, radius=radius, resolution=32),
                       color="black", lighting=False, reset_camera=False)
    front.AddActor(actor)


# 평면곡선 (g(u), h(u), 0)을 x축 둘레로 한 바퀴 돌린다.
u,v = np.meshgrid(np.linspace(0,1,240),np.linspace(0,2*np.pi,240),indexing="ij")
points = surface_point(u,v)
mesh = pv.StructuredGrid(points[...,0],points[...,1],points[...,2])
p.add_mesh(mesh.extract_surface().clean(tolerance=1e-9),color="#91ECEB",
           smooth_shading=True,show_edges=False,ambient=0.81,diffuse=0.72,
           specular=0.08,specular_power=18)

# 오른쪽 원판은 교재에서 끝 단면을 나타내는 보조 도형이다.
r,t = np.meshgrid(np.linspace(0,h(1),50),np.linspace(0,2*np.pi,240),indexing="ij")
cap = pv.StructuredGrid(np.full_like(r,g(1)),r*np.cos(t),r*np.sin(t))
p.add_mesh(cap.extract_surface().clean(tolerance=1e-9),color="#B8FAF8",
           lighting=False,ambient=1,diffuse=0,specular=0)
curve(surface_point(1,np.linspace(0,2*np.pi,600)),width=1.4)


def parallel(u):
    phase = np.arctan2(VIEW[2],VIEW[1])
    a = np.linspace(phase-np.pi/2,phase+np.pi/2,300)
    curve(surface_point(u,a))
    a = np.linspace(phase+np.pi/2,phase+3*np.pi/2,300)
    curve(surface_point(u,a),dashed=True)


U_POINT, V_ANGLE = 0.475, 0.97
parallel(0.0)
parallel(U_POINT)

# 비스듬히 투영했을 때 위아래 윤곽을 이루는 두 경도선.
u_line = np.linspace(0,1,500)
rim = -np.arctan(SHEAR_Y)
curve(surface_point(u_line,rim),width=1.8)
curve(surface_point(u_line,rim+np.pi),width=1.8)

x0,r0 = float(g(U_POINT)),float(h(U_POINT))
center = np.array([x0,0,0])
point = surface_point(U_POINT,V_ANGLE)
curve([center,(x0,r0,0)],width=1.1)
curve([center,point],width=1.1)
a = np.linspace(0,V_ANGLE,80)
curve(np.c_[np.full_like(a,x0),0.24*np.cos(a),0.24*np.sin(a)],width=1.1)
actor=p.add_mesh(pv.Sphere(radius=0.033,center=point),color="black",
                 lighting=False,reset_camera=False)
front.AddActor(actor)
label(point+np.array([-0.43,0.18,0]),r"$\mathbf{x}(u,v)$",30)
label((x0-0.09,0.48,0),r"$v$",27)
label((1.33,1.72,0),r"$(g(u),h(u),0)$",29)

# 반지름 치수선은 글자가 들어갈 자리를 비워 둔다.
dim_x=x0+0.74
curve([(x0,r0,0),(dim_x+0.17,r0,0)],width=1.0)
arrow((dim_x,0.69*r0,0),(dim_x,r0,0),tip=0.10,radius=0.032)
arrow((dim_x,0.31*r0,0),(dim_x,0,0),tip=0.10,radius=0.032)
label((dim_x,r0/2,0),r"$h(u)$",29)

# g(u)는 원점에서 위도선의 중심까지의 x축 방향 거리다.
level = -1.59
mid = x0/2
arrow((mid-0.39,level,0),(0,level,0))
arrow((mid+0.39,level,0),(x0,level,0))
label((mid,level,0),r"$g(u)$",31)
for x in (0,x0):
    curve([(x-0.15,level-0.15,0),(x+0.12,level+0.12,0)],width=1.4)


def callout(start, control, end):
    s=np.linspace(0,1,90)[:,None]
    start,control,end=map(lambda q:np.asarray(q,float),(start,control,end))
    pts=(1-s)**2*start+2*s*(1-s)*control+s*s*end
    curve(pts[:-8],width=1.15)
    arrow(pts[-9],end,tip=0.085,radius=0.026)


# 위도선은 u가 일정한 원이고 경도선은 v가 일정한 곡선이다.
callout((x0+0.52,-1.42,0),(x0+0.51,-0.93,0),surface_point(U_POINT,3.72))
label((x0+0.53,-1.59,0),"위도선",32)
callout((3.94,-1.60,0),(3.42,-1.72,0),surface_point(0.86,rim+np.pi))
label((4.42,-1.61,0),"경도선",32)

# 단면에 가려지는 축은 원판 양쪽 가장자리에서 끊는다.
half_width = SHEAR_X*h(1)/np.hypot(1,SHEAR_Y)
left, right = g(0)-half_width, g(1)-half_width
curve([(0,0,0),(left,0,0)],width=1.6)
curve(np.linspace((left,0,0),(right,0,0),300),dashed=True,width=1.5)
arrow((g(1)+half_width,0,0),(5.05,0,0))
label((4.97,-0.18,0),r"$x$",33)
arrow((0,0,0),(0,2.48,0))
label((-0.19,2.42,0),r"$y$",33)
# z축 방향의 원뿔은 정면에 가깝게 보이므로 화살촉을 화면과 평행하게 둔다.
z_tip = np.array([0., 0., 7.2])
curve([(0,0,0),(0,0,6.86)],width=1.6)
arrow(z_tip + [0.085,0.085,0],z_tip,tip=0.115,radius=0.043)
label((-0.14,-0.04,7.23),r"$z$",33)

if save_image:
    p.show(screenshot=save_image)
else:
    p.show()
