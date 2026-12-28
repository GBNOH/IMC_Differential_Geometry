"""Shared coordinate transforms and textbook-style PyVista quadric scenes.

The original six examples use two kinds of parallel projection: an oblique
view with screen coordinates h = y - shear_x*x, v = z - shear_y*x, and an
orthographic view with h = P·right, v = P·up.  A foreground rendering layer
shares the same camera and world coordinates so dashed construction curves
remain legible.  Periodic surfaces are cleaned before their silhouettes are
drawn.  Importing this module does not create a plotter or open a window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

from . import style
from modules.pyvista_tools import (
    billboard_label,
    create_plotter,
    curve_mesh,
    make_overlay_renderer,
)


@dataclass(frozen=True)
class ViewProjection:
    """Camera direction, visibility direction and screen projection vectors."""

    direction: np.ndarray
    view: np.ndarray
    camera_up: np.ndarray
    right: np.ndarray
    up: np.ndarray
    screen_right: np.ndarray
    screen_up: np.ndarray
    shear: tuple[float, float] | None = None


def oblique_projection(shear_x: float = 0.42, shear_y: float = 0.35) -> ViewProjection:
    """Project +x down-left while +y stays horizontal and +z stays vertical."""
    direction = np.array([1.0, 0.0, 0.0])
    camera_up = np.array([0.0, 0.0, 1.0])
    view = np.array([1.0, shear_x, shear_y])
    view /= np.linalg.norm(view)
    return ViewProjection(
        direction=direction,
        view=view,
        camera_up=camera_up,
        right=np.array([-shear_x, 1.0, 0.0]),
        up=np.array([-shear_y, 0.0, 1.0]),
        screen_right=np.array([0.0, 1.0, 0.0]),
        screen_up=camera_up,
        shear=(shear_x, shear_y),
    )


def orthographic_projection(direction, camera_up=(0.0, 0.0, 1.0)) -> ViewProjection:
    """Build orthonormal screen vectors for a parallel camera."""
    view = np.asarray(direction, dtype=float)
    view = view / np.linalg.norm(view)
    camera_up = np.asarray(camera_up, dtype=float)
    right = np.cross(camera_up, view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    return ViewProjection(view, view, camera_up, right, up, right, up)


def cylindrical_grid(radius, theta, z) -> pv.StructuredGrid:
    """Convert broadcastable cylindrical coordinates to a structured surface."""
    radius, theta, z = np.broadcast_arrays(radius, theta, z)
    return pv.StructuredGrid(radius * np.cos(theta), radius * np.sin(theta), z)


def circular_ring(radius: float, height: float, samples: int = 480) -> np.ndarray:
    """Return the closed circle (r*cos(theta), r*sin(theta), height)."""
    theta = np.linspace(0.0, 2.0 * np.pi, samples)
    return np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, height))
    )


class QuadricScene:
    """Common surface, curve, projected-axis and framing operations."""

    def __init__(
        self,
        projection: ViewProjection | None = None,
        window_size: tuple[int, int] = (900, 800),
        *,
        off_screen: bool | None = None,
        silhouettes: bool = True,
        curve_depth_offset: float = 0.0,
    ):
        self.projection = oblique_projection() if projection is None else projection
        self.plotter = create_plotter(window_size=window_size, off_screen=off_screen)
        self.plotter.camera_position = [
            30.0 * self.projection.direction,
            (0.0, 0.0, 0.0),
            self.projection.camera_up,
        ]
        self.plotter.camera.parallel_projection = True
        if self.projection.shear is not None:
            self.plotter.camera.SetViewShear(*self.projection.shear, 1.0)
        self.front = make_overlay_renderer(self.plotter)
        self.framing_points: list[np.ndarray] = []
        self.surfaces: list[pv.PolyData] = []
        self.silhouettes = silhouettes
        self.curve_depth_offset = curve_depth_offset

    def add_surface(self, mesh: pv.DataSet) -> pv.PolyData:
        """Clean a periodic surface and retain its camera-dependent outline."""
        surface = mesh.extract_surface().clean(tolerance=1.0e-9)
        surface_number = len(self.surfaces)
        self.surfaces.append(surface)
        self.framing_points.append(surface.points)
        self.plotter.add_mesh(
            surface,
            color=style.PYVISTA_SURFACE,
            smooth_shading=True,
            show_edges=False,
            ambient=0.85,
            diffuse=0.70,
            specular=0.08,
            specular_power=18,
            reset_camera=False,
            render=False,
            name=f"surface-{surface_number}",
        )
        if self.silhouettes:
            outline = vtkPolyDataSilhouette()
            outline.SetInputData(surface)
            outline.SetCamera(self.plotter.camera)
            outline.SetDirectionToSpecifiedVector()
            outline.SetVector(*self.plotter.camera.GetViewPlaneNormal())

            def update_outline(camera, _event):
                outline.SetVector(*camera.GetViewPlaneNormal())

            self.plotter.camera.AddObserver("ModifiedEvent", update_outline)
            outline.SetEnableFeatureAngle(False)
            # Rims are drawn separately, often as dashed curves.
            outline.SetBorderEdges(False)
            self.plotter.add_mesh(
                outline,
                color=style.PYVISTA_INK,
                line_width=style.PYVISTA_OUTLINE_WIDTH,
                lighting=False,
                reset_camera=False,
                render=False,
                name=f"silhouette-{surface_number}",
            )
        return surface

    def add_curve(
        self,
        points,
        dashed: bool = False,
        keep=None,
        width: float = style.PYVISTA_PANEL_WIDTH,
        on_top: bool = True,
        name: str | None = None,
    ):
        """Draw only the selected line segments; leave true gaps in dashes."""
        points = np.asarray(points, dtype=float)
        if not on_top and self.curve_depth_offset:
            points = points + self.curve_depth_offset * self.projection.view
        mesh = curve_mesh(points, dashed=dashed, keep=keep)
        if mesh.n_lines == 0:
            return None
        actor = self.plotter.add_mesh(
            mesh,
            color=style.PYVISTA_INK,
            line_width=width,
            lighting=False,
            reset_camera=False,
            render=False,
            name=name,
        )
        if on_top:
            self.front.AddActor(actor)
        return actor

    def add_axis(
        self,
        direction,
        length: float,
        label: str,
        on_top: bool = True,
        dashed_until: float = 0.0,
    ):
        """Place an axis at the origin with a projection-aware arrow and label."""
        direction = np.asarray(direction, dtype=float)
        direction = direction / np.linalg.norm(direction)
        origin = np.zeros(3)
        end = length * direction
        projected_length = np.linalg.norm(
            [direction @ self.projection.right, direction @ self.projection.up]
        )
        tip_height = 0.13 / max(projected_length, 0.15)
        shaft_end = end - tip_height * direction
        if dashed_until > 0.0:
            join = dashed_until * direction
            self.add_curve(np.linspace(origin, join, 160), dashed=True, on_top=on_top)
            self.add_curve([join, shaft_end], on_top=on_top, name=f"{label}-axis-shaft")
        else:
            self.add_curve([origin, shaft_end], on_top=on_top, name=f"{label}-axis-shaft")
        tip = pv.Cone(
            center=end - 0.5 * tip_height * direction,
            direction=direction,
            height=tip_height,
            radius=0.035,
            resolution=32,
        )
        actor = self.plotter.add_mesh(
            tip,
            color="black",
            lighting=False,
            reset_camera=False,
            render=False,
            name=f"{label}-axis-tip",
        )
        if on_top:
            self.front.AddActor(actor)
        label_point = end + 0.19 * direction / max(projected_length, 0.15)
        # The original figures keep labels in front even for occluded axes.
        billboard_label(
            self.plotter,
            label_point,
            label,
            size=32,
            front=self.front,
            italic=True,
            name=f"{label}-axis-label",
        )
        self.framing_points.append(np.array([origin, end, label_point]))

    def add_hemisphere_outline(self, sign: float, radius: float, center: float):
        """Update the exact spherical silhouette when the camera rotates."""
        outline = pv.PolyData()
        theta = np.linspace(0.0, 2.0 * np.pi, 1000)

        def update(camera, _event=None):
            normal = np.array(camera.GetViewPlaneNormal())
            normal /= np.linalg.norm(normal)
            right = np.cross(camera.GetViewUp(), normal)
            right /= np.linalg.norm(right)
            up = np.cross(normal, right)
            points = np.array([sign * center, 0.0, 0.0]) + radius * (
                np.cos(theta)[:, None] * right + np.sin(theta)[:, None] * up
            )
            keep = sign * (points[:, 0] - sign * center) <= 1.0e-10
            indices = np.flatnonzero(keep[:-1] & keep[1:])
            outline.points = points
            outline.lines = np.column_stack(
                (np.full(len(indices), 2), indices, indices + 1)
            ).ravel()

        update(self.plotter.camera)
        actor = self.plotter.add_mesh(
            outline,
            color="black",
            line_width=style.PYVISTA_OUTLINE_WIDTH,
            lighting=False,
            reset_camera=False,
            render=False,
        )
        self.front.AddActor(actor)
        self.plotter.camera.AddObserver("ModifiedEvent", update)

    def add_apparent_contour(self, surface: pv.StructuredGrid, normals: np.ndarray):
        """Contour N·view=0 and update it whenever the camera changes."""

        def apparent_contour(camera):
            direction = np.array(camera.GetViewPlaneNormal())
            surface["view_normal"] = normals @ direction
            curve = surface.contour([0.0], scalars="view_normal")
            curve.points += 0.002 * direction
            return curve

        actor = self.plotter.add_mesh(
            apparent_contour(self.plotter.camera),
            color="black",
            line_width=2.0,
            lighting=False,
            reset_camera=False,
            render=False,
            name="apparent-contour",
        )

        def update(camera, _event):
            actor.mapper.SetInputData(apparent_contour(camera))

        self.plotter.camera.AddObserver("ModifiedEvent", update)
        return actor

    def frame(self, number: int) -> pv.Plotter:
        """Fit the surface, actual arrow tips and labels without showing a window."""
        points = np.vstack(self.framing_points)
        horizontal = points @ self.projection.right
        vertical = points @ self.projection.up
        center_h = 0.5 * (horizontal.min() + horizontal.max())
        center_v = 0.5 * (vertical.min() + vertical.max())
        target = (
            center_h * self.projection.screen_right + center_v * self.projection.screen_up
        )
        aspect = self.plotter.window_size[0] / self.plotter.window_size[1]
        scale = max(
            np.ptp(vertical) / 2.0 + 0.40,
            (np.ptp(horizontal) / 2.0 + 0.40) / aspect,
        )
        self.plotter.camera_position = [
            target + 30.0 * self.projection.direction,
            target,
            self.projection.camera_up,
        ]
        self.plotter.camera.parallel_projection = True
        self.plotter.camera.parallel_scale = scale
        self.plotter.camera.clipping_range = (0.1, 100.0)
        self.plotter.add_text(
            f"({number})",
            position="upper_left",
            font="times",
            font_size=25,
            color="black",
        )
        return self.plotter
