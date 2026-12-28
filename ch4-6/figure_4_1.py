"""그림 4.1. 좌표조각 x(u,v) = (u+v, u-v, u²+v²) (교재 101쪽)."""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.paraboloid_geometry import paraboloid_points
from modules.pyvista_tools import (
    add_arrow, add_curve, billboard_label, create_plotter, make_overlay_renderer, show_plotter,
)

R_MAX = np.sqrt(2.0)
HEIGHT_SCALE = 1.0


def build_figure(off_screen=None):
    plotter = create_plotter((2160, 1680), off_screen=off_screen)
    front = make_overlay_renderer(plotter)
    r, theta = np.meshgrid(np.linspace(0, R_MAX, 121), np.linspace(0, 2*np.pi, 721))
    points = paraboloid_points(r*np.cos(theta), r*np.sin(theta), HEIGHT_SCALE)
    x, y, z = np.moveaxis(points, -1, 0)
    assert np.allclose(z, HEIGHT_SCALE*(x*x+y*y)/2)

    # 교재의 사투영에서 x₂축은 수평이고 x₃축은 수직이다.
    projection = np.array([[-0.33, 0.944, 0], [-0.212, 0, 1], [0.944, 0.33, 0]])
    view_points = points @ projection.T
    mesh = pv.StructuredGrid(*np.moveaxis(view_points, -1, 0))
    shade = -np.tanh(3*view_points[..., 2])*view_points[..., 0]
    plotter.add_mesh(mesh, scalars=shade.ravel(order="F"), show_scalar_bar=False,
                     cmap=[f"#{i:02x}ffff" for i in range(36, 246)], lighting=False)

    rim = add_curve(plotter, view_points[:, -1], width=4.5, front=front).mapper.dataset
    silhouette = add_curve(plotter, view_points[:241, -1], width=4.5, front=front).mapper.dataset

    limits = []
    def update(camera, event):
        view = np.array(camera.GetViewPlaneNormal())
        right = np.cross(camera.GetViewUp(), view)
        if np.linalg.norm(right) < 1e-8:
            return
        right /= np.linalg.norm(right)
        up = np.cross(view, right)
        # 회전할 때만 축 끝의 글자까지 화면 안에 들어오도록 여백을 잡는다.
        if event and not np.allclose(view, limits[0]):
            limits[0] = view
            relative = endpoints - target
            camera.SetParallelScale(max(3.12, max(abs(relative @ up))+0.30,
                                        (max(abs(relative @ right))+0.33)*1680/2160))

        # 시선과 법선이 수직인 점들을 이으면 포물면의 윤곽선이 된다.
        eye = np.linalg.solve(projection, camera.GetViewPlaneNormal())
        horizontal = np.linalg.norm(eye[:2])
        visible = points[:-1,-1,:2] @ eye[:2] >= 0
        ids = np.flatnonzero(visible | (np.arange(len(visible)) % 12 < 6))
        rim.lines = np.column_stack((np.full(len(ids), 2), ids, ids+1)).ravel()
        if horizontal < 1e-8:
            silhouette.lines = np.empty(0, dtype=int)
            return
        direction = eye[:2]/horizontal
        offset = eye[2]/(horizontal*HEIGHT_SCALE)
        half = np.sqrt(max(0, 2*R_MAX**2-offset**2))
        xy = offset*direction + np.linspace(-half, half, 241)[:, None]*[-direction[1], direction[0]]
        silhouette.points = np.c_[xy, HEIGHT_SCALE*np.sum(xy**2, axis=1)/2] @ projection.T
        silhouette.lines = pv.lines_from_points(silhouette.points).lines

    endpoints = []
    for i, (length, offset) in enumerate(zip((8.7, 4.48, 3.60), [(105,-10),(-28,-70),(-86,-24)])):
        end = projection[:, i]*length
        endpoints.append(end)
        add_arrow(plotter, np.zeros(3), end, tip=0.52 if i == 0 else 0.24,
                  radius=0.075, width=4, front=front)
        billboard_label(plotter, end, f"$x_{i+1}$", size=92, offset=offset, front=front)
    billboard_label(plotter, (0,0,0), "$O$", size=94, offset=(27,-70), front=front)

    target = np.array([0.72, 0.81, 0])
    plotter.camera_position = [target+[0,0,30], target, (0,1,0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 3.12
    plotter.camera.clipping_range = (0.1, 80)
    limits.append(np.array(plotter.camera.GetViewPlaneNormal()))
    plotter.camera.AddObserver("ModifiedEvent", update)
    update(plotter.camera, None)
    return plotter


if __name__ == "__main__":
    show_plotter(build_figure())
