"""Shared textbook diagram for the two equivalent paraboloid examples."""

import numpy as np
import pyvista as pv

from .paraboloid_geometry import circular_rim, paraboloid_points
from .pyvista_tools import add_axis, create_plotter, dashed_polyline, polyline


def build_paraboloid_scene(parameter_radius=np.sqrt(2.0), height_scale=1.0,
                           textbook_material=False):
    """Build a circular patch, visible/hidden rim, axes, and coordinate labels.

    ``textbook_material`` retains the saturated cyan material from paraboloid_parameterization.py.
    The default material matches figure_4_1.py.
    """
    if parameter_radius <= 0.0 or height_scale <= 0.0:
        raise ValueError("parameter_radius and height_scale must be positive.")
    r, theta = np.meshgrid(np.linspace(0.0, parameter_radius, 90),
                           np.linspace(0.0, 2.0 * np.pi, 240))
    points = paraboloid_points(r * np.cos(theta), r * np.sin(theta), height_scale)
    surface = pv.StructuredGrid(points[..., 0], points[..., 1], points[..., 2])
    plotter = create_plotter(window_size=(1200, 800))

    if textbook_material:
        plotter.add_mesh(surface, color="cyan", smooth_shading=True,
                         specular=0.5, show_edges=False)
    else:
        plotter.add_mesh(
            surface.extract_surface().clean(tolerance=1e-9), color="#91ECEB",
            smooth_shading=True, show_edges=False, ambient=0.85, diffuse=0.90,
            specular=0.08, specular_power=18, reset_camera=False,
        )

    camera_target = (0.0, 0.0, height_scale)
    camera_position = (5.0, 1.65, height_scale + 1.14)
    phi_camera = np.arctan2(camera_position[1], camera_position[0])
    front_phi = np.linspace(phi_camera - np.pi / 2.0, phi_camera + np.pi / 2.0, 240)
    back_phi = np.linspace(phi_camera + np.pi / 2.0, phi_camera + 3.0 * np.pi / 2.0, 180)
    plotter.add_mesh(polyline(circular_rim(front_phi, parameter_radius, height_scale)),
                     color="#202020", line_width=1.7)
    plotter.add_mesh(dashed_polyline(circular_rim(back_phi, parameter_radius, height_scale)),
                     color="#303030", line_width=1.5)

    # Stylized axis lengths compensate for foreshortening in the source figure.
    add_axis(plotter, (1, 0, 0), 6.4)
    add_axis(plotter, (0, 1, 0), 4.2)
    add_axis(plotter, (0, 0, 1), 3.5 * height_scale)
    label_points = np.array([[6.68, 0.0, -0.06], [0.0, 4.45, -0.05],
                             [0.0, 0.0, 3.72 * height_scale], [0.10, 0.05, -0.14]])
    plotter.add_point_labels(
        label_points, ["x", "y", "z", "O"], italic=True, bold=False,
        font_size=24, text_color="black", font_family="times", show_points=False,
        shape=None, always_visible=True, reset_camera=False,
    )
    plotter.camera_position = [camera_position, camera_target, (0.0, 0.0, 1.0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = max(3.05, 2.70 * height_scale)
    plotter.add_silhouette(surface, color="#202020", line_width=1.4)
    return plotter
