"""Figure (5): hyperbolic paraboloid z = x²/a² - y²/b².

Set PYVISTA_SCREENSHOT to save a PNG instead of opening a window.
"""

import os
import numpy as np
import pyvista as pv
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D


# The reference has +x lower-right and +y upper-right.
azimuth, elevation = np.deg2rad([-48.0, 16.5])
VIEW = np.array([np.cos(elevation)*np.cos(azimuth),
                 np.cos(elevation)*np.sin(azimuth), np.sin(elevation)])
CAMERA_UP = np.array([0.0, 0.0, 1.0])
VIEW = VIEW / np.linalg.norm(VIEW)
RIGHT = np.cross(CAMERA_UP, VIEW)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(VIEW, RIGHT)

save_image = os.environ.get("PYVISTA_SCREENSHOT")
p = pv.Plotter(off_screen=save_image is not None, window_size=(1000, 700))
p.set_background("white")
p.enable_anti_aliasing("ssaa")
p.camera_position = [30.0 * VIEW, (0, 0, 0), CAMERA_UP]
p.camera.parallel_projection = True

# A second rendering layer shares the SAME camera and the SAME world-space
# actors. It makes textbook construction lines visible without moving them.
# In particular, all three coordinate axes really start at (0,0,0), even
# after rotating the view. There are no camera-direction translations.
front = vtkRenderer()
front.SetLayer(1)
front.SetActiveCamera(p.camera)
front.SetPreserveColorBuffer(True)
front.SetPreserveDepthBuffer(False)
front.InteractiveOff()
p.render_window.SetNumberOfLayers(2)
p.render_window.AddRenderer(front)
framing_points = []
surfaces = []


def add_surface(mesh):
    # Weld periodic seams and repeated polar vertices before outlining.
    mesh = mesh.extract_surface().clean(tolerance=1.0e-9)
    surfaces.append(mesh)
    framing_points.append(mesh.points)
    p.add_mesh(mesh, color="#91ECEB", smooth_shading=True, show_edges=False,
               ambient=0.85, diffuse=0.70, specular=0.08, specular_power=18,
               reset_camera=False, render=False)
    outline = vtkPolyDataSilhouette()
    outline.SetInputData(mesh)
    outline.SetCamera(p.camera)
    outline.SetDirectionToSpecifiedVector()
    outline.SetVector(*p.camera.GetViewPlaneNormal())
    # Keep the silhouette correct for both oblique views and mouse rotation.
    p.camera.AddObserver("ModifiedEvent", lambda camera, event, edge=outline:
                         edge.SetVector(*camera.GetViewPlaneNormal()))
    outline.SetEnableFeatureAngle(False)
    outline.SetBorderEdges(False)  # Rims are drawn separately, often dashed.
    p.add_mesh(outline, color="#202020", line_width=1.8, lighting=False,
               reset_camera=False, render=False)


def add_curve(points, dashed=False, keep=None, width=2.0, on_top=True, name=None):
    points = np.asarray(points, dtype=float)
    if keep is None:
        keep = np.ones(len(points), dtype=bool)
    # Only line cells: implicit vertex cells would fill the gaps in dashes.
    mesh = pv.PolyData()
    mesh.points = points if on_top else points + 0.002*VIEW
    cells = []
    for i in range(len(points)-1):
        if keep[i] and keep[i+1] and (not dashed or (i//6) % 2 == 0):
            cells.extend([2, i, i+1])
    if not cells:
        return
    mesh.lines = np.asarray(cells, dtype=np.int64)
    actor = p.add_mesh(mesh, color="#202020", line_width=width,
                       lighting=False, reset_camera=False, render=False,
                       name=name)
    if on_top:
        front.AddActor(actor)


def add_axis(direction, length, label, on_top=True, dashed_until=0.0):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    origin = np.zeros(3)
    end = length * direction
    # Thin line shaft and a small cone keep different axis lengths consistent.
    projected_length = np.linalg.norm([direction @ RIGHT, direction @ UP])
    tip_height = 0.13 / max(projected_length, 0.15)
    shaft_end = end - tip_height * direction
    if dashed_until > 0.0:
        join = dashed_until * direction
        add_curve(np.linspace(origin, join, 160), dashed=True, on_top=on_top)
        add_curve([join, shaft_end], on_top=on_top, name=label+"-axis-shaft")
    else:
        add_curve([origin, shaft_end], on_top=on_top, name=label+"-axis-shaft")
    tip = pv.Cone(center=end-0.5*tip_height*direction, direction=direction,
                  height=tip_height, radius=0.035, resolution=32)
    actor = p.add_mesh(tip, color="black", lighting=False, reset_camera=False,
                       render=False, name=label+"-axis-tip")
    if on_top:
        front.AddActor(actor)
    label_point = end + 0.19 * direction / max(projected_length, 0.15)
    text = vtkBillboardTextActor3D()
    text.SetPosition(*label_point)
    text.SetInput(label)
    prop = text.GetTextProperty()
    prop.SetColor(0, 0, 0)
    prop.SetFontFamilyToTimes()
    prop.SetFontSize(32)
    prop.SetItalic(True)
    prop.SetJustificationToCentered()
    prop.SetVerticalJustificationToCentered()
    p.add_actor(text, name=label+"-axis-label", reset_camera=False, render=False)
    front.AddActor(text)
    framing_points.append(np.array([origin, end, label_point]))


def finish(number):
    # Fit the surface AND the actual arrow tips and labels in the same frame.
    points = np.vstack(framing_points)
    horizontal, vertical = points @ RIGHT, points @ UP
    center_h = 0.5 * (horizontal.min()+horizontal.max())
    center_v = 0.5 * (vertical.min()+vertical.max())
    target = center_h*RIGHT + center_v*UP
    aspect = p.window_size[0] / p.window_size[1]
    scale = max(np.ptp(vertical)/2 + 0.40, (np.ptp(horizontal)/2 + 0.40)/aspect)
    p.camera_position = [target+30.0*VIEW, target, CAMERA_UP]
    p.camera.parallel_projection = True
    p.camera.parallel_scale = scale
    p.camera.clipping_range = (0.1, 100.0)
    p.add_text("("+str(number)+")", position="upper_left", font="times",
               font_size=25, color="black")
    if save_image:
        p.show(screenshot=save_image)
    else:
        p.show()


# 좌표축은 고정하고, 화면에 보일 부분만 잘라낸다.
a, b = 2.25, 1.67
x, t = np.meshgrid(np.linspace(-1.40, 2.43, 261),
                   np.linspace(-1, 1, 301), indexing="ij")
# x마다 앞뒤 경계의 y값을 정하고 그 사이를 채운다.
q = (x / a)**2 - 0.20 * x + 0.05 * (x - 0.51)**2
front_y = -b * np.sqrt(q + 0.75)
back_y = b * np.sqrt(q + 0.21)
y = front_y + (back_y - front_y) * (t + 1) / 2
z = (x / a)**2 - (y / b)**2
add_surface(pv.StructuredGrid(x, y, z))
points = np.stack([x, y, z], axis=-1)
for edge in (points[0], points[-1], points[:, 0], points[:, -1]):
    add_curve(edge, on_top=False)

add_axis((1, 0, 0), 3.75, "x", dashed_until=2.35)
add_axis((0, 1, 0), 4.65, "y", dashed_until=3.25)
add_axis((0, 0, 1), 2.10, "z")
finish(5)
