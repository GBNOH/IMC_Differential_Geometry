"""Reusable PyVista drawing tools for the Chapter 4 surface illustrations.

All points remain in world coordinates. A second renderer can display textbook
construction lines over an opaque surface while sharing its camera. Line meshes
contain only line cells, so vertices do not accidentally fill dashed gaps.
PYVISTA_SCREENSHOT selects off-screen rendering only when a scene is created.
"""

import os
from pathlib import Path

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib  # Register VTK mathematical text.
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D, vtkRenderer

from . import style
from .style import PYVISTA_INK as INK, PYVISTA_SURFACE as SURFACE_COLOR


def create_plotter(window_size=(1200, 800), *, off_screen=None):
    """Create a white, antialiased scene; importing this module opens no window."""
    if off_screen is None and os.environ.get("PYVISTA_SCREENSHOT"):
        off_screen = True
    plotter = pv.Plotter(
        off_screen=off_screen,
        window_size=window_size,
    )
    plotter.set_background(style.BACKGROUND)
    plotter.enable_anti_aliasing("ssaa")
    return plotter


def show_plotter(plotter):
    """Show an interactive scene or save the PNG selected by the environment."""
    screenshot = os.environ.get("PYVISTA_SCREENSHOT")
    if screenshot:
        destination = Path(screenshot).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        plotter.show(screenshot=str(destination))
    else:
        plotter.show()


def make_overlay_renderer(plotter):
    """Add a foreground layer with the same world coordinates and camera."""
    front = vtkRenderer()
    front.SetViewport(*plotter.renderer.GetViewport())
    front.SetLayer(1)
    front.SetActiveCamera(plotter.camera)
    front.SetPreserveColorBuffer(True)
    front.SetPreserveDepthBuffer(False)
    front.InteractiveOff()
    plotter.render_window.SetNumberOfLayers(2)
    plotter.render_window.AddRenderer(front)
    return front


def label_layer(plotter):
    """Keep point labels legible when their anchor lies inside a surface."""
    camera = plotter.camera
    for renderer in plotter.render_window.GetRenderers():
        if renderer.GetLayer() == 1 and renderer.GetActiveCamera() == camera:
            return renderer
    return make_overlay_renderer(plotter)


def _points_array(points):
    """Validate a finite array of Cartesian points without modifying the input."""
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n, 3).")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must be finite.")
    return points


def curve_mesh(points, dashed=False, keep=None, dash_edges=6):
    """Connect selected adjacent points; optionally alternate dashes and gaps.

    An edge is retained only when both endpoints are selected by ``keep``.
    ``dash_edges`` counts edges per dash and per gap, rather than distances.
    """
    points = _points_array(points)
    if dash_edges < 1:
        raise ValueError("dash_edges must be positive.")
    selected = np.ones(len(points), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    if selected.shape != (len(points),):
        raise ValueError("keep must contain one Boolean per point.")
    indices = np.arange(max(0, len(points) - 1))
    indices = indices[selected[indices] & selected[indices + 1]]
    if dashed:
        indices = indices[(indices // dash_edges) % 2 == 0]
    mesh = pv.PolyData()
    mesh.points = points
    if len(indices):
        mesh.lines = np.column_stack((np.full(len(indices), 2), indices, indices + 1)).ravel()
    return mesh


def polyline(points):
    """Return a continuous, open curve containing no implicit vertex cells."""
    return curve_mesh(points)


def dashed_polyline(points, dash_points=5, gap_points=4):
    """Build disconnected polylines using sampled point counts for dash lengths."""
    points = _points_array(points)
    if dash_points < 2 or gap_points < 0:
        raise ValueError("dash_points must be at least 2 and gap_points nonnegative.")
    mesh = pv.PolyData()
    mesh.points = points
    cells = []
    for start in range(0, len(points) - 1, dash_points + gap_points):
        stop = min(start + dash_points, len(points))
        if stop - start >= 2:
            cells.extend([stop - start, *range(start, stop)])
    if cells:
        mesh.lines = np.asarray(cells, dtype=np.int64)
    return mesh


def dashed_segment(start, end, dash_count=10, occupied_fraction=0.56):
    """Draw equally spaced dashes along a straight segment."""
    if dash_count < 1 or not 0.0 < occupied_fraction <= 1.0:
        raise ValueError("dash_count must be positive and occupied_fraction in (0, 1].")
    start, end = _points_array([start, end])
    a = np.arange(dash_count) / dash_count
    b = a + occupied_fraction / dash_count
    points = np.empty((2 * dash_count, 3))
    points[0::2] = start + a[:, None] * (end - start)
    points[1::2] = start + b[:, None] * (end - start)
    mesh = pv.PolyData()
    mesh.points = points
    indices = np.arange(0, 2 * dash_count, 2)
    mesh.lines = np.column_stack((np.full(dash_count, 2), indices, indices + 1)).ravel()
    return mesh


def add_curve(plotter, points, dashed=False, on_top=True, width=style.PYVISTA_CURVE_WIDTH,
              front=None, color=INK, name=None, opacity=1.0):
    """Add a continuous or dashed curve, optionally to the foreground layer."""
    mesh = curve_mesh(points, dashed=dashed)
    if mesh.n_lines == 0:
        return None
    actor = plotter.add_mesh(
        mesh, color=color, line_width=width, lighting=False, opacity=opacity,
        reset_camera=False, render=False, name=name,
    )
    if on_top and front is not None:
        front.AddActor(actor)
    return actor


def add_label(plotter, point, text, size=24, bold=False, italic=False):
    """Place an unboxed Times label at a fixed world-space point."""
    return plotter.add_point_labels(
        _points_array([point]), [text], font_size=size, text_color="black",
        font_family="times", bold=bold, italic=italic, show_points=False,
        shape=None, always_visible=True, reset_camera=False,
    )


def billboard_label(plotter, point, text, size=27, front=None,
                    italic=False, bold=False, name=None, color="black", offset=(0, 0)):
    """Add a centered VTK billboard label, including optional mathematical text."""
    point = _points_array([point])[0]
    actor = vtkBillboardTextActor3D()
    actor.SetPosition(*point)
    actor.SetInput(text)
    actor.SetDisplayOffset(*offset)
    prop = actor.GetTextProperty()
    prop.SetColor(*pv.Color(color).float_rgb)
    prop.SetFontFamilyToTimes()
    prop.SetFontSize(size)
    prop.SetItalic(italic)
    prop.SetBold(bold)
    prop.SetJustificationToCentered()
    prop.SetVerticalJustificationToCentered()
    plotter.add_actor(actor, name=name, reset_camera=False, render=False)
    if front is not None:
        front.AddActor(actor)
    return actor


def add_arrow(plotter, start, end, tip=0.12, radius=0.045, front=None, width=style.PYVISTA_ARROW_WIDTH,
              color=INK, opacity=1.0, *, tip_color=None):
    """Draw a thin shaft and a cone tip, optionally overlaid on the surface."""
    start, end = _points_array([start, end])
    direction = end - start
    length = np.linalg.norm(direction)
    if length == 0.0 or not np.all(np.isfinite([tip, radius])) or tip <= 0.0 or radius <= 0.0:
        raise ValueError("An arrow requires distinct endpoints and a positive tip and radius.")
    direction = direction / length
    add_curve(plotter, [start, end - tip * direction], width=width, front=front, color=color, opacity=opacity)
    actor = plotter.add_mesh(
        pv.Cone(center=end - 0.5 * tip * direction, direction=direction,
                height=tip, radius=radius, resolution=32),
        color=color if tip_color is None else tip_color, opacity=opacity, lighting=False, reset_camera=False, render=False,
    )
    if front is not None:
        front.AddActor(actor)
    return actor


def add_axis(plotter, direction, length, tip_length=0.14, tip_radius=0.05,
             *, width=2.0, color=INK, opacity=1.0):
    """Draw a coordinate arrow from the origin; labels are placed separately."""
    direction = np.array(direction, dtype=float, copy=True)
    norm = np.linalg.norm(direction)
    if direction.shape != (3,) or not np.isfinite(norm) or norm == 0.0:
        raise ValueError("direction must be a finite, nonzero 3-vector.")
    return add_arrow(plotter, np.zeros(3), length * direction / norm,
                     tip=tip_length, radius=tip_radius, width=width, color=color, opacity=opacity)


def add_surface(plotter, mesh, *, color=SURFACE_COLOR, opacity=1.0,
                show_edges=False, edge_color=INK):
    """Draw the surface and keep its silhouette aligned with the camera."""
    mesh = mesh.extract_surface().clean(tolerance=1e-9)
    actor = plotter.add_mesh(
        mesh, color=color, opacity=opacity, smooth_shading=True,
        show_edges=show_edges, edge_color=edge_color, ambient=0.85,
        diffuse=0.70, specular=0.08, specular_power=18,
    )
    outline = vtkPolyDataSilhouette()
    outline.SetInputData(mesh)
    outline.SetCamera(plotter.camera)
    outline.SetDirectionToSpecifiedVector()
    outline.SetVector(*plotter.camera.GetViewPlaneNormal())

    def update_outline(camera, event):
        outline.SetVector(*camera.GetViewPlaneNormal())

    plotter.camera.AddObserver("ModifiedEvent", update_outline)
    outline.SetEnableFeatureAngle(False)
    outline.SetBorderEdges(False)
    plotter.add_mesh(outline, color=INK, line_width=1.8, lighting=False,
                     reset_camera=False, render=False)
    return actor


def frame_camera(renderer, window_size, *, view="oblique"):
    """Fit one panel after its geometry has been drawn."""
    bounds = np.asarray(renderer.bounds).reshape(3, 2)
    center = bounds.mean(axis=1)
    corners = np.array(np.meshgrid(*bounds)).reshape(3, -1).T - center
    if view == "xy":
        eye, up = (0, 0, 1), (0, 1, 0)
        right, vertical = (1, 0, 0), up
    elif view == "oblique":
        eye, up = (1, 0, 0), (0, 0, 1)
        right, vertical = (-0.42, 1, 0), (-0.35, 0, 1)
    elif view == "octant":
        eye = np.array([1., -2., 1.5])
        eye /= np.linalg.norm(eye)
        up = (0, 0, 1)
        right = np.cross(up, eye)
        right /= np.linalg.norm(right)
        vertical = np.cross(eye, right)
    else:
        raise ValueError("view must be 'xy', 'octant' or 'oblique'.")

    x0, y0, x1, y1 = renderer.GetViewport()
    aspect = window_size[0] * (x1 - x0) / (window_size[1] * (y1 - y0))
    extent = max(float(np.ptp(bounds, axis=1).max()), 0.1)
    renderer.camera_position = (center + 10 * extent * np.asarray(eye), center, up)
    camera = renderer.camera
    camera.parallel_projection = True
    if view == "oblique":
        camera.SetViewShear(0.42, 0.35, 1.0)
    else:
        camera.SetViewShear(0, 0, 1.0)
    camera.parallel_scale = 0.67 * max(np.ptp(corners @ vertical),
                                       np.ptp(corners @ right) / aspect, 0.1)
    camera.clipping_range = (0.01 * extent, 30 * extent)


def fix_left_panel(plotter, split, pivot):
    """정의역과 사상 화살표는 고정하고 오른쪽 곡면만 조작한다."""
    window = plotter.render_window
    camera = plotter.camera
    width, height = window.GetSize()
    span = 2*camera.parallel_scale*width/height
    fraction = 0.5 + split/span
    fixed = pv.Camera()
    fixed.DeepCopy(camera)
    fixed.SetPosition(-span*(1-fraction)/2, 0, camera.position[2])
    fixed.SetFocalPoint(-span*(1-fraction)/2, 0, 0)

    # 각 레이어의 표시 순서를 유지해야 점과 라벨이 곡면에 가리지 않는다.
    for renderer in list(window.GetRenderers()):
        if renderer.GetActiveCamera() != camera:
            continue
        still = vtkRenderer()
        still.SetLayer(renderer.GetLayer())
        still.SetBackground(renderer.GetBackground())
        still.SetViewport(0,0,fraction,1)
        still.SetActiveCamera(fixed)
        still.InteractiveOff()
        for actor in list(renderer.GetViewProps()):
            if isinstance(actor, vtkBillboardTextActor3D):
                x = actor.GetPosition()[0]
            else:
                bounds = actor.GetBounds()
                if bounds is None:
                    continue
                x = (bounds[0]+bounds[1])/2
            if x < split:
                renderer.RemoveViewProp(actor)
                still.AddViewProp(actor)
        renderer.SetViewport(fraction,0,1,1)
        window.AddRenderer(still)

    # 회전 중심을 곡면으로 옮기되 초기 화면의 구도는 그대로 둔다.
    camera.SetPosition(pivot,0,camera.position[2])
    camera.SetFocalPoint(pivot,0,0)
    camera.SetWindowCenter((span*fraction-2*pivot)/(span*(1-fraction)),0)
    return fraction


def set_font(prop):
    """Pick an available font for Korean labels, respecting FIGURE_FONT."""
    for filename in (
        os.environ.get("FIGURE_FONT"),
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "C:/Windows/Fonts/malgun.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if filename and Path(filename).is_file():
            prop.SetFontFamilyAsString("File")
            prop.SetFontFile(filename)
            return
    prop.SetFontFamilyToTimes()


def panel_curve_drawer(plotter, framing_points, overlays, *, dash_length=0.13,
                       dash_count=None, foreground_only=False, raise_dashes=False):
    """Bind a curve drawing function to a figure's one-based panels and camera bounds."""
    def add_curve(points, panel=1, color=INK, width=style.PYVISTA_PANEL_WIDTH,
                  dash=None, name="", *, on_top=False):
        plotter.subplot(0, panel - 1)
        points = np.asarray(points, float)
        framing_points[panel - 1].append(points)
        if dash:
            # Equal arc lengths keep dashes uniform even on two-point segments.
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            step = dash_length[panel - 1] if isinstance(dash_length, tuple) else dash_length
            count = dash_count or max(1, round(length[-1] / step))
            distance = np.linspace(0, length[-1], 10 * count + 1)
            points = np.column_stack([np.interp(distance, length, axis) for axis in points.T])

        mesh = curve_mesh(points, dashed=dash, dash_edges=5)
        actor = plotter.add_mesh(
            mesh, color=color, line_width=width, lighting=False,
            reset_camera=False, render=False,
        )
        if foreground_only:
            plotter.renderer.RemoveActor(actor)
        if foreground_only or on_top or (raise_dashes and dash):
            overlays[panel - 1].AddActor(actor)
        return actor

    return add_curve
