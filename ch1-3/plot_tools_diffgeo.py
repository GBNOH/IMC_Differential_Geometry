"""
plot_tools_diffgeo.py

2D 시각화: Plotly
3D 시각화: PyVista

수학적 데이터의 위치와 벡터 크기는 임의로 확대하거나 축소하지 않는다.
시각적 조정은 선 굵기, 화살촉 크기, 라벨 위치 등의 표시 속성으로만 한다.
"""

import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyvista as pv

# PyCharm에서 그림 파일 하나만 실행해도 공통 모듈을 찾을 수 있게 한다.
_project = str(Path(__file__).resolve().parents[1])
if _project not in sys.path:
    sys.path.insert(0, _project)

from modules import pyvista_tools as drawing
from modules.coordinate_axes import (
    _get_subplot_refs_2d, _validate_subplot_args, add_coordinate_axes_2d,
    add_coordinate_axes_3d,
)
from modules.pyvista_tools import INK, SURFACE_COLOR, show_plotter


# =============================================================================
# 공통 보조 함수
# =============================================================================

def _as_point_2d(point, name="point"):
    point = np.asarray(point, dtype=float)

    if point.shape != (2,):
        raise ValueError(f"{name}는 길이가 2인 배열이어야 합니다.")

    return point


def _as_point_3d(point, name="point"):
    point = np.asarray(point, dtype=float)

    if point.shape != (3,):
        raise ValueError(f"{name}는 길이가 3인 배열이어야 합니다.")

    return point


def _as_points_2d(points):
    points = np.asarray(points, dtype=float)

    if points.shape == (2,):
        points = points.reshape(1, 2)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points는 [x, y] 또는 (n, 2) 형태여야 합니다.")

    return points


def _as_points_3d(points):
    points = np.asarray(points, dtype=float)

    if points.shape == (3,):
        points = points.reshape(1, 3)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points는 [x, y, z] 또는 (n, 3) 형태여야 합니다.")

    return points


def _unit_vector_3d(vector):
    vector = _as_point_3d(vector, "vector")
    norm = np.linalg.norm(vector)

    if np.isclose(norm, 0.0):
        raise ValueError("영벡터의 방향은 정의할 수 없습니다.")

    return vector / norm


def _orthonormal_basis_perpendicular_to(axis):
    axis = _unit_vector_3d(axis)

    coordinate_axes = np.eye(3)
    reference = coordinate_axes[np.argmin(np.abs(axis))]

    e1 = np.cross(axis, reference)
    e1 = e1 / np.linalg.norm(e1)

    e2 = np.cross(axis, e1)
    e2 = e2 / np.linalg.norm(e2)

    return e1, e2



def _add_trace_2d(fig, trace, row=None, col=None):
    _validate_subplot_args(row, col)

    if row is None:
        fig.add_trace(trace)
    else:
        fig.add_trace(trace, row=row, col=col)


def _select_subplot_3d(fig, row=None, col=None):
    _validate_subplot_args(row, col)

    if row is not None:
        fig.subplot(row, col)


# =============================================================================
# 2D : Plotly
# =============================================================================

def create_figure_2d(
    title=None,
    *,
    x_title="x",
    y_title="y",
    equal_scale=True,
    show_grid=False,
    shape=None,
    subplot_titles=None,
    horizontal_spacing=None,
    vertical_spacing=None,
):
    if shape is None:
        fig = go.Figure()
        subplot_positions = [(None, None)]
    else:
        if len(shape) != 2:
            raise ValueError("shape은 (rows, cols) 형태여야 합니다.")

        rows, cols = map(int, shape)

        if rows <= 0 or cols <= 0:
            raise ValueError("shape의 rows와 cols는 양수여야 합니다.")

        subplot_kwargs = dict(
            rows=rows,
            cols=cols,
            subplot_titles=subplot_titles,
        )

        if horizontal_spacing is not None:
            subplot_kwargs["horizontal_spacing"] = horizontal_spacing

        if vertical_spacing is not None:
            subplot_kwargs["vertical_spacing"] = vertical_spacing

        fig = make_subplots(**subplot_kwargs)
        subplot_positions = [
            (row, col)
            for row in range(1, rows + 1)
            for col in range(1, cols + 1)
        ]

    fig.update_layout(
        title=title,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    for row, col in subplot_positions:
        if row is None:
            fig.update_xaxes(
                title=x_title,
                showgrid=show_grid,
                zeroline=False,
            )
            fig.update_yaxes(
                title=y_title,
                showgrid=show_grid,
                zeroline=False,
            )

            if equal_scale:
                fig.update_yaxes(scaleanchor="x", scaleratio=1)
        else:
            fig.update_xaxes(
                title=x_title,
                showgrid=show_grid,
                zeroline=False,
                row=row,
                col=col,
            )
            fig.update_yaxes(
                title=y_title,
                showgrid=show_grid,
                zeroline=False,
                row=row,
                col=col,
            )

            if equal_scale:
                xref, _ = _get_subplot_refs_2d(fig, row, col)
                fig.update_yaxes(
                    scaleanchor=xref,
                    scaleratio=1,
                    row=row,
                    col=col,
                )

    return fig



def add_points_2d(
    fig,
    points,
    *,
    name=None,
    color=INK,
    size=6,
    symbol="circle",
    opacity=0.6,
    row=None,
    col=None,
):
    points = _as_points_2d(points)

    if size <= 0:
        raise ValueError("size는 0보다 커야 합니다.")

    if not 0 <= opacity <= 1:
        raise ValueError("opacity는 0 이상 1 이하여야 합니다.")

    trace = go.Scatter(
        x=points[:, 0],
        y=points[:, 1],
        mode="markers",
        name=name,
        marker=dict(
            color=color,
            size=size,
            symbol=symbol,
            opacity=opacity,
        ),
        showlegend=(name is not None),
    )

    _add_trace_2d(fig, trace, row, col)

    return fig



def add_labels_2d(
    fig,
    points,
    labels,
    *,
    color=INK,
    font_size=14,
    xshift=0,
    yshift=0,
    row=None,
    col=None,
):
    points = _as_points_2d(points)
    labels = list(labels)

    if len(labels) != len(points):
        raise ValueError("labels의 개수는 points의 개수와 같아야 합니다.")

    xref, yref = _get_subplot_refs_2d(fig, row, col)

    for point, label in zip(points, labels):
        fig.add_annotation(
            x=point[0],
            y=point[1],
            xref=xref,
            yref=yref,
            text=str(label),
            showarrow=False,
            xshift=xshift,
            yshift=yshift,
            font=dict(
                color=color,
                size=font_size,
            ),
        )

    return fig



def add_curve_2d(
    fig,
    points,
    *,
    name=None,
    color=INK,
    width=2,
    dash="solid",
    opacity=1.0,
    closed=False,
    row=None,
    col=None,
):
    points = _as_points_2d(points)

    if closed and not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])

    trace = go.Scatter(
        x=points[:, 0],
        y=points[:, 1],
        mode="lines",
        name=name,
        opacity=opacity,
        line=dict(
            color=color,
            width=width,
            dash=dash,
        ),
        showlegend=(name is not None),
    )

    _add_trace_2d(fig, trace, row, col)

    return fig



def add_segment_2d(
    fig,
    point1,
    point2,
    *,
    color=INK,
    width=2,
    dash="solid",
    row=None,
    col=None,
):
    point1 = _as_point_2d(point1, "point1")
    point2 = _as_point_2d(point2, "point2")

    return add_curve_2d(
        fig,
        np.array([point1, point2]),
        color=color,
        width=width,
        dash=dash,
        row=row,
        col=col,
    )


def add_arc_2d(
    fig,
    point1,
    point2,
    *,
    height=None,
    height_ratio=0.15,
    label=None,
    label_position=0.5,
    color=INK,
    width=2,
    dash="solid",
    opacity=1.0,
    resolution=100,
    font_size=14,
    row=None,
    col=None,
):
    """
    두 점을 현으로 하는 원호를 그린다.

    height는 현의 중점에서 원호의 중점까지의 부호 있는 거리이다.
    양수이면 point1 -> point2 방향의 왼쪽, 음수이면 오른쪽으로 휜다.
    """
    point1 = _as_point_2d(point1, "point1")
    point2 = _as_point_2d(point2, "point2")

    chord = point2 - point1
    chord_length = np.linalg.norm(chord)

    if np.isclose(chord_length, 0.0):
        raise ValueError("point1과 point2는 서로 달라야 합니다.")

    if resolution < 2:
        raise ValueError("resolution은 2 이상이어야 합니다.")

    if not 0 <= label_position <= 1:
        raise ValueError("label_position은 0 이상 1 이하여야 합니다.")

    tangent = chord / chord_length
    normal = np.array([-tangent[1], tangent[0]])

    if height is None:
        h = height_ratio * chord_length
    else:
        h = float(height)

    if np.isclose(h, 0.0):
        raise ValueError("height는 0이 아니어야 합니다.")

    midpoint = (point1 + point2) / 2

    center_offset = h / 2 - chord_length**2 / (8 * h)
    center = midpoint + center_offset * normal
    radius = np.linalg.norm(point1 - center)

    bulge_point = midpoint + h * normal

    def angle_of(point):
        relative = point - center
        return np.arctan2(
            np.dot(relative, normal),
            np.dot(relative, tangent),
        )

    theta1 = angle_of(point1)
    theta2 = angle_of(point2)
    theta_mid = angle_of(bulge_point)

    ccw_delta = (theta2 - theta1) % (2 * np.pi)
    ccw_mid = (theta_mid - theta1) % (2 * np.pi)

    if ccw_mid <= ccw_delta:
        delta = ccw_delta
    else:
        delta = ccw_delta - 2 * np.pi

    theta = np.linspace(theta1, theta1 + delta, resolution)

    arc_points = (
        center
        + radius * np.cos(theta)[:, None] * tangent
        + radius * np.sin(theta)[:, None] * normal
    )

    add_curve_2d(
        fig,
        arc_points,
        color=color,
        width=width,
        dash=dash,
        opacity=opacity,
        row=row,
        col=col,
    )

    if label is not None:
        label_theta = theta1 + label_position * delta
        label_point = (
            center
            + radius * np.cos(label_theta) * tangent
            + radius * np.sin(label_theta) * normal
        )

        add_labels_2d(
            fig,
            [label_point],
            [label],
            color=color,
            font_size=font_size,
            row=row,
            col=col,
        )

    return fig


def add_vector_2d(
    fig,
    origin,
    vector,
    *,
    name=None,
    color=INK,
    width=3,
    show_magnitude=False,
    font_size=14,
    label_position=0.5,
    row=None,
    col=None,
):
    origin = _as_point_2d(origin, "origin")
    vector = _as_point_2d(vector, "vector")

    vector_length = np.linalg.norm(vector)

    if np.isclose(vector_length, 0.0):
        raise ValueError("영벡터는 화살표로 나타낼 수 없습니다.")

    if not 0 <= label_position <= 1:
        raise ValueError("label_position은 0 이상 1 이하여야 합니다.")

    xref, yref = _get_subplot_refs_2d(fig, row, col)
    end = origin + vector

    fig.add_annotation(
        x=end[0],
        y=end[1],
        ax=origin[0],
        ay=origin[1],
        xref=xref,
        yref=yref,
        axref=xref,
        ayref=yref,
        text="",
        showarrow=True,
        arrowhead=3,
        arrowwidth=width,
        arrowcolor=color,
    )

    label_parts = []

    if name is not None:
        label_parts.append(str(name))

    if show_magnitude:
        label_parts.append(f"{vector_length:g}")

    if label_parts:
        label_point = origin + label_position * vector

        fig.add_annotation(
            x=label_point[0],
            y=label_point[1],
            xref=xref,
            yref=yref,
            text="   ".join(label_parts),
            showarrow=False,
            font=dict(
                color=color,
                size=font_size,
            ),
            yshift=10,
        )

    trace = go.Scatter(
        x=[origin[0], end[0]],
        y=[origin[1], end[1]],
        mode="markers",
        marker=dict(size=1, opacity=0),
        showlegend=False,
        hoverinfo="skip",
    )
    _add_trace_2d(fig, trace, row, col)

    return fig



def add_angle_2d(
    fig,
    origin,
    vector1,
    vector2,
    *,
    radius=None,
    radius_ratio=0.20,
    label=None,
    show_degree=False,
    decimals=1,
    color=INK,
    width=2,
    font_size=14,
    label_scale=1.3,
    show_right_angle=True,
    right_angle_tol=1e-8,
    resolution=100,
    row=None,
    col=None,
):
    origin = _as_point_2d(origin, "origin")
    vector1 = _as_point_2d(vector1, "vector1")
    vector2 = _as_point_2d(vector2, "vector2")

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    if np.isclose(norm1, 0.0) or np.isclose(norm2, 0.0):
        raise ValueError("각을 이루는 벡터는 영벡터일 수 없습니다.")

    e1 = vector1 / norm1
    e2 = vector2 / norm2

    dot = np.clip(np.dot(e1, e2), -1.0, 1.0)
    cross = e1[0] * e2[1] - e1[1] * e2[0]

    signed_angle = np.arctan2(cross, dot)
    theta = abs(signed_angle)

    if np.isclose(theta, 0.0):
        raise ValueError("두 벡터의 방향이 같아 각 표시를 만들 수 없습니다.")

    if np.isclose(theta, np.pi):
        raise ValueError("180도 각 표시는 현재 지원하지 않습니다.")

    if radius is None:
        r = radius_ratio * min(norm1, norm2)
    else:
        r = float(radius)

    if r <= 0:
        raise ValueError("radius는 양수여야 합니다.")

    if show_right_angle and np.isclose(dot, 0.0, atol=right_angle_tol):
        p1 = origin + r * e1
        p2 = origin + r * (e1 + e2)
        p3 = origin + r * e2

        add_curve_2d(
            fig,
            np.array([p1, p2, p3]),
            color=color,
            width=width,
            row=row,
            col=col,
        )

        label_direction = e1 + e2
        label_direction /= np.linalg.norm(label_direction)

    else:
        normal = np.array([-e1[1], e1[0]])
        t = np.linspace(0.0, signed_angle, resolution)

        arc = (
            origin
            + r * np.cos(t)[:, None] * e1
            + r * np.sin(t)[:, None] * normal
        )

        add_curve_2d(
            fig,
            arc,
            color=color,
            width=width,
            row=row,
            col=col,
        )

        middle_angle = signed_angle / 2

        label_direction = (
            np.cos(middle_angle) * e1
            + np.sin(middle_angle) * normal
        )

    text = None
    degree = np.degrees(theta)

    if label is not None and show_degree:
        text = f"{label} = {degree:.{decimals}f}°"
    elif label is not None:
        text = str(label)
    elif show_degree:
        text = f"{degree:.{decimals}f}°"

    if text is not None:
        label_point = origin + label_scale * r * label_direction
        xref, yref = _get_subplot_refs_2d(fig, row, col)

        fig.add_annotation(
            x=label_point[0],
            y=label_point[1],
            xref=xref,
            yref=yref,
            text=text,
            showarrow=False,
            font=dict(
                color=color,
                size=font_size,
            ),
        )

    return theta



def add_parametric_curve_2d(
    fig,
    curve,
    t_min,
    t_max,
    *,
    resolution=400,
    name=None,
    color=INK,
    width=2,
    dash="solid",
    closed=False,
    row=None,
    col=None,
):
    if resolution < 2:
        raise ValueError("resolution은 2 이상이어야 합니다.")

    t_values = np.linspace(float(t_min), float(t_max), resolution)
    points = np.array([curve(t) for t in t_values], dtype=float)

    return add_curve_2d(
        fig,
        points,
        name=name,
        color=color,
        width=width,
        dash=dash,
        closed=closed,
        row=row,
        col=col,
    )



def add_polar_curve_2d(
    fig,
    radius_function,
    theta_min,
    theta_max,
    *,
    resolution=600,
    name=None,
    color=INK,
    width=2,
    dash="solid",
    closed=False,
    row=None,
    col=None,
):
    if resolution < 2:
        raise ValueError("resolution은 2 이상이어야 합니다.")

    theta = np.linspace(float(theta_min), float(theta_max), resolution)
    radius = np.array([radius_function(value) for value in theta], dtype=float)

    points = np.column_stack(
        (
            radius * np.cos(theta),
            radius * np.sin(theta),
        )
    )

    return add_curve_2d(
        fig,
        points,
        name=name,
        color=color,
        width=width,
        dash=dash,
        closed=closed,
        row=row,
        col=col,
    )



def add_filled_region_2d(
    fig,
    boundary_points,
    *,
    fill_color=SURFACE_COLOR,
    line_color=INK,
    line_width=2,
    opacity=0.6,
    name=None,
    row=None,
    col=None,
):
    boundary_points = _as_points_2d(boundary_points)

    if not np.allclose(boundary_points[0], boundary_points[-1]):
        boundary_points = np.vstack(
            [boundary_points, boundary_points[0]]
        )

    trace = go.Scatter(
        x=boundary_points[:, 0],
        y=boundary_points[:, 1],
        mode="lines",
        fill="toself",
        fillcolor=fill_color,
        opacity=opacity,
        line=dict(
            color=line_color,
            width=line_width,
        ),
        name=name,
        showlegend=(name is not None),
    )

    _add_trace_2d(fig, trace, row, col)

    return fig



# =============================================================================
# 3D : PyVista
# =============================================================================

def create_figure_3d(
    *,
    window_size=(900, 700),
    background="white",
    shape=None,
    off_screen=None,
):
    if off_screen is None and os.environ.get("PYVISTA_SCREENSHOT"):
        off_screen = True
    fig = pv.Plotter(shape=shape or (1, 1), window_size=window_size, border=False,
                     off_screen=off_screen)
    fig.set_background(background, all_renderers=True)
    fig.enable_anti_aliasing("ssaa")
    return fig



def frame_figure_3d(fig, *, view="oblique"):
    # 한 그림 안에서 평면도와 공간도를 나란히 볼 때는 시점을 따로 지정한다.
    panels = list(fig.renderers)
    views = [view] * len(panels) if isinstance(view, str) else list(view)
    if len(views) != len(panels):
        raise ValueError("각 패널의 시점을 하나씩 지정하세요.")
    for renderer, direction in zip(panels, views):
        drawing.frame_camera(renderer, fig.window_size, view=direction)
    return fig


def show_figure_3d(fig, *, view="oblique"):
    show_plotter(frame_figure_3d(fig, view=view))


def add_points_3d(
    fig,
    points,
    *,
    color=INK,
    point_size=7,
    opacity=1.0,
    render_points_as_spheres=True,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    points = _as_points_3d(points)

    if point_size <= 0:
        raise ValueError("point_size는 0보다 커야 합니다.")

    if not 0 <= opacity <= 1:
        raise ValueError("opacity는 0 이상 1 이하여야 합니다.")

    fig.add_points(
        points,
        color=color,
        point_size=point_size,
        opacity=opacity,
        render_points_as_spheres=render_points_as_spheres,
    )

    return fig



def add_labels_3d(
    fig,
    points,
    labels,
    *,
    color=INK,
    font_size=16,
    always_visible=True,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    points = _as_points_3d(points)
    labels = list(labels)

    if len(labels) != len(points):
        raise ValueError("labels의 개수는 points의 개수와 같아야 합니다.")

    if always_visible:
        for point, label in zip(points, labels):
            drawing.billboard_label(fig, point, str(label), size=font_size, color=color,
                                    front=drawing.label_layer(fig), offset=(0, 9))
    else:
        fig.add_point_labels(
            points, [str(label) for label in labels], show_points=False, shape=None,
            text_color=color, font_size=font_size, always_visible=False,
        )

    return fig



def add_curve_3d(
    fig,
    points,
    *,
    color=INK,
    line_width=2,
    opacity=1.0,
    closed=False,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    points = _as_points_3d(points)

    if len(points) < 2:
        raise ValueError("곡선을 그리려면 최소 두 점이 필요합니다.")

    if closed and not np.array_equal(points[0], points[-1]):
        points = np.vstack([points, points[0]])
    drawing.add_curve(fig, points, color=color, width=line_width, opacity=opacity)

    return fig



def add_segment_3d(
    fig,
    point1,
    point2,
    *,
    color=INK,
    line_width=2,
    opacity=1.0,
    row=None,
    col=None,
):
    point1 = _as_point_3d(point1, "point1")
    point2 = _as_point_3d(point2, "point2")

    return add_curve_3d(
        fig,
        np.array([point1, point2]),
        color=color,
        line_width=line_width,
        opacity=opacity,
        row=row,
        col=col,
    )



def add_dashed_segment_3d(fig, start, end, *, dash_length=0.12, gap_length=0.08):
    start = _as_point_3d(start)
    end = _as_point_3d(end)
    length = np.linalg.norm(end - start)
    if np.isclose(length, 0):
        raise ValueError("두 점은 서로 달라야 합니다.")
    if dash_length <= 0 or gap_length < 0:
        raise ValueError("점선의 길이는 양수이고 간격은 음이 아니어야 합니다.")

    direction = (end - start) / length
    for s in np.arange(0.0, length, dash_length + gap_length):
        t = min(s + dash_length, length)
        add_segment_3d(fig, start + s * direction, start + t * direction)
    return fig


def add_vector_3d(
    fig,
    origin,
    vector,
    *,
    name=None,
    color=INK,
    text_color=None,
    show_magnitude=False,
    show_endpoint=False,
    opacity=1.0,
    shaft_radius=None,
    tip_radius=None,
    tip_length=0.13,
    font_size=18,
    label_position=1.0,
    label_above=False,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    origin = _as_point_3d(origin, "origin")
    vector = _as_point_3d(vector, "vector")

    vector_length = np.linalg.norm(vector)

    if np.isclose(vector_length, 0.0):
        raise ValueError("영벡터는 화살표로 나타낼 수 없습니다.")

    if shaft_radius is not None and shaft_radius <= 0:
        raise ValueError("shaft_radius는 0보다 커야 합니다.")

    if tip_radius is not None and tip_radius <= 0:
        raise ValueError("tip_radius는 0보다 커야 합니다.")

    if not 0 < tip_length < 1:
        raise ValueError("tip_length는 0과 1 사이여야 합니다.")

    if not 0 <= label_position <= 1:
        raise ValueError("label_position은 0 이상 1 이하여야 합니다.")

    head = min(tip_length, 0.20 * vector_length)
    radius = 0.28 * head if tip_radius is None else tip_radius
    if shaft_radius is None:
        drawing.add_arrow(fig, origin, origin + vector, tip=head, radius=radius,
                          width=2, color=color, opacity=opacity)
    else:
        arrow = pv.Arrow(start=origin, direction=vector, scale="auto",
                         shaft_radius=shaft_radius / vector_length,
                         tip_radius=radius / vector_length, tip_length=head / vector_length)
        fig.add_mesh(arrow, color=color, lighting=False, opacity=opacity)

    if text_color is None:
        text_color = color

    label_parts = []

    if name is not None:
        label_parts.append(str(name))

    if show_magnitude:
        label_parts.append(f"{vector_length:g}")

    if label_parts:
        label_point = origin + label_position * vector

        actor = drawing.billboard_label(fig, label_point, "   ".join(label_parts),
                                        size=font_size, color=text_color,
                                        front=drawing.label_layer(fig))
        if label_above:
            actor.GetTextProperty().SetVerticalJustificationToBottom()
            actor.SetDisplayOffset(0, 7)
        else:
            actor.GetTextProperty().SetVerticalJustificationToTop()
            actor.SetDisplayOffset(0, -7)

    if show_endpoint:
        end = origin + vector
        endpoint_text = f"({end[0]:g}, {end[1]:g}, {end[2]:g})"

        add_labels_3d(fig, [end], [endpoint_text], color=text_color, font_size=font_size)

    return fig



def add_angle_3d(
    fig,
    origin,
    vector1,
    vector2,
    *,
    color=INK,
    line_width=2,
    radius=None,
    radius_ratio=0.20,
    resolution=60,
    label=None,
    show_degree=False,
    decimals=1,
    font_size=18,
    label_scale=1.25,
    show_right_angle=True,
    right_angle_tol=1e-8,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    origin = _as_point_3d(origin, "origin")
    vector1 = _as_point_3d(vector1, "vector1")
    vector2 = _as_point_3d(vector2, "vector2")

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    if np.isclose(norm1, 0.0) or np.isclose(norm2, 0.0):
        raise ValueError("각을 이루는 벡터는 영벡터일 수 없습니다.")

    e1 = vector1 / norm1
    e2 = vector2 / norm2

    cos_theta = np.clip(np.dot(e1, e2), -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if np.isclose(theta, 0.0):
        raise ValueError("두 벡터의 방향이 같아 각 표시를 만들 수 없습니다.")

    if np.isclose(theta, np.pi):
        raise ValueError("180도 각 표시는 현재 지원하지 않습니다.")

    if radius is None:
        r = radius_ratio * min(norm1, norm2)
    else:
        r = float(radius)

    if r <= 0:
        raise ValueError("radius는 양수여야 합니다.")

    if show_right_angle and np.isclose(
        cos_theta,
        0.0,
        atol=right_angle_tol,
    ):
        p1 = origin + r * e1
        p2 = origin + r * (e1 + e2)
        p3 = origin + r * e2

        add_curve_3d(
            fig,
            np.array([p1, p2, p3]),
            color=color,
            line_width=line_width,
        )

        label_direction = e1 + e2
        label_direction /= np.linalg.norm(label_direction)

    else:
        arc_start = origin + r * e1
        arc_end = origin + r * e2

        arc = pv.CircularArc(
            pointa=arc_start,
            pointb=arc_end,
            center=origin,
            resolution=resolution,
        )

        fig.add_mesh(
            arc,
            color=color,
            line_width=line_width,
        )

        label_direction = e1 + e2

        if np.isclose(np.linalg.norm(label_direction), 0.0):
            raise ValueError("각의 이등분선 방향을 계산할 수 없습니다.")

        label_direction /= np.linalg.norm(label_direction)

    degree = np.degrees(theta)
    text = None

    if label is not None and show_degree:
        text = f"{label} = {degree:.{decimals}f}°"
    elif label is not None:
        text = str(label)
    elif show_degree:
        text = f"{degree:.{decimals}f}°"

    if text is not None:
        label_point = origin + label_scale * r * label_direction

        add_labels_3d(
            fig,
            [label_point],
            [text],
            color=color,
            font_size=font_size,
        )

    return theta



def add_frame_3d(
    fig,
    point,
    vector1,
    vector2,
    vector3,
    *,
    names=(None, None, None),
    colors=(INK, INK, INK),
    text_colors=None,
    opacity=1.0,
    shaft_radius=None,
    tip_radius=None,
    tip_length=0.13,
    show_point=False,
    point_color=INK,
    point_size=10,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    point = _as_point_3d(point, "point")
    vectors = [
        _as_point_3d(vector1, "vector1"),
        _as_point_3d(vector2, "vector2"),
        _as_point_3d(vector3, "vector3"),
    ]

    if len(names) != 3:
        raise ValueError("names는 길이가 3이어야 합니다.")

    if len(colors) != 3:
        raise ValueError("colors는 길이가 3이어야 합니다.")

    if text_colors is None:
        text_colors = colors

    if len(text_colors) != 3:
        raise ValueError("text_colors는 길이가 3이어야 합니다.")

    if show_point:
        add_points_3d(
            fig,
            [point],
            color=point_color,
            point_size=point_size,
        )

    for vector, name, color, text_color in zip(
        vectors,
        names,
        colors,
        text_colors,
    ):
        add_vector_3d(
            fig,
            point,
            vector,
            name=name,
            color=color,
            text_color=text_color,
            opacity=opacity,
            shaft_radius=shaft_radius,
            tip_radius=tip_radius,
            tip_length=tip_length,
        )

    return fig



def add_parametric_curve_3d(
    fig,
    curve,
    t_min,
    t_max,
    *,
    resolution=400,
    color=INK,
    line_width=2,
    opacity=1.0,
    closed=False,
    row=None,
    col=None,
):
    if resolution < 2:
        raise ValueError("resolution은 2 이상이어야 합니다.")

    t_values = np.linspace(float(t_min), float(t_max), resolution)
    points = np.array([curve(t) for t in t_values], dtype=float)

    return add_curve_3d(
        fig,
        points,
        color=color,
        line_width=line_width,
        opacity=opacity,
        closed=closed,
        row=row,
        col=col,
    )



def add_surface_3d(
    fig,
    x,
    y,
    z,
    *,
    color=SURFACE_COLOR,
    opacity=1.0,
    show_edges=False,
    edge_color=INK,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError("x, y, z는 같은 shape이어야 합니다.")

    if x.ndim != 2:
        raise ValueError("x, y, z는 2차원 배열이어야 합니다.")

    drawing.add_surface(fig, pv.StructuredGrid(x, y, z), color=color, opacity=opacity,
                        show_edges=show_edges, edge_color=edge_color)
    return fig



def add_parametric_surface_3d(
    fig,
    surface,
    u_range,
    v_range,
    *,
    u_resolution=80,
    v_resolution=80,
    color=SURFACE_COLOR,
    opacity=1.0,
    show_edges=False,
    edge_color=INK,
    row=None,
    col=None,
):
    _select_subplot_3d(fig, row, col)

    if u_resolution < 2 or v_resolution < 2:
        raise ValueError("u_resolution과 v_resolution은 2 이상이어야 합니다.")

    u_values = np.linspace(
        float(u_range[0]),
        float(u_range[1]),
        u_resolution,
    )

    v_values = np.linspace(
        float(v_range[0]),
        float(v_range[1]),
        v_resolution,
    )

    points = np.empty(
        (u_resolution, v_resolution, 3),
        dtype=float,
    )

    for i, u in enumerate(u_values):
        for j, v in enumerate(v_values):
            points[i, j] = surface(u, v)

    return add_surface_3d(
        fig, points[:, :, 0], points[:, :, 1], points[:, :, 2],
        color=color, opacity=opacity, show_edges=show_edges, edge_color=edge_color,
    )


def add_plane_3d(
    fig,
    origin,
    vector1,
    vector2,
    *,
    u_range=(-1.0, 1.0),
    v_range=(-1.0, 1.0),
    color=SURFACE_COLOR,
    opacity=0.5,
    show_edges=False,
    row=None,
    col=None,
):
    origin = _as_point_3d(origin, "origin")
    vector1 = _as_point_3d(vector1, "vector1")
    vector2 = _as_point_3d(vector2, "vector2")

    if np.isclose(np.linalg.norm(vector1), 0.0):
        raise ValueError("vector1은 영벡터일 수 없습니다.")

    if np.isclose(np.linalg.norm(vector2), 0.0):
        raise ValueError("vector2는 영벡터일 수 없습니다.")

    if np.isclose(np.linalg.norm(np.cross(vector1, vector2)), 0.0):
        raise ValueError("vector1과 vector2는 평행할 수 없습니다.")

    def surface(u, v):
        return origin + u * vector1 + v * vector2

    return add_parametric_surface_3d(
        fig,
        surface,
        u_range,
        v_range,
        u_resolution=2,
        v_resolution=2,
        color=color,
        opacity=opacity,
        show_edges=show_edges,
        row=row,
        col=col,
    )



def add_cylinder_3d(
    fig,
    *,
    radius=1.0,
    height=2.0,
    center=(0.0, 0.0, 0.0),
    axis=(0.0, 0.0, 1.0),
    theta_resolution=100,
    height_resolution=40,
    color=SURFACE_COLOR,
    opacity=1.0,
    show_edges=False,
    row=None,
    col=None,
):
    radius = float(radius)
    height = float(height)
    center = _as_point_3d(center, "center")
    axis = _unit_vector_3d(axis)

    if radius <= 0:
        raise ValueError("radius는 양수여야 합니다.")

    if height <= 0:
        raise ValueError("height는 양수여야 합니다.")

    e1, e2 = _orthonormal_basis_perpendicular_to(axis)

    def surface(theta, z):
        radial = np.cos(theta) * e1 + np.sin(theta) * e2
        return center + z * axis + radius * radial

    return add_parametric_surface_3d(
        fig,
        surface,
        (0.0, 2.0 * np.pi),
        (-height / 2.0, height / 2.0),
        u_resolution=theta_resolution,
        v_resolution=height_resolution,
        color=color,
        opacity=opacity,
        show_edges=show_edges,
        row=row,
        col=col,
    )



def add_sphere_3d(
    fig,
    *,
    radius=1.0,
    center=(0.0, 0.0, 0.0),
    theta_resolution=100,
    phi_resolution=60,
    color=SURFACE_COLOR,
    opacity=1.0,
    show_edges=False,
    row=None,
    col=None,
):
    radius = float(radius)
    center = _as_point_3d(center, "center")

    if radius <= 0:
        raise ValueError("radius는 양수여야 합니다.")

    def surface(theta, phi):
        return center + radius * np.array(
            [
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi),
            ]
        )

    return add_parametric_surface_3d(
        fig,
        surface,
        (0.0, 2.0 * np.pi),
        (0.0, np.pi),
        u_resolution=theta_resolution,
        v_resolution=phi_resolution,
        color=color,
        opacity=opacity,
        show_edges=show_edges,
        row=row,
        col=col,
    )



def add_torus_3d(
    fig,
    *,
    major_radius=2.0,
    minor_radius=0.5,
    center=(0.0, 0.0, 0.0),
    axis=(0.0, 0.0, 1.0),
    major_resolution=120,
    minor_resolution=60,
    color=SURFACE_COLOR,
    opacity=1.0,
    show_edges=False,
    row=None,
    col=None,
):
    major_radius = float(major_radius)
    minor_radius = float(minor_radius)
    center = _as_point_3d(center, "center")
    axis = _unit_vector_3d(axis)

    if major_radius <= 0:
        raise ValueError("major_radius는 양수여야 합니다.")

    if minor_radius <= 0:
        raise ValueError("minor_radius는 양수여야 합니다.")

    e1, e2 = _orthonormal_basis_perpendicular_to(axis)

    def surface(theta, phi):
        radial = np.cos(theta) * e1 + np.sin(theta) * e2

        return (
            center
            + (major_radius + minor_radius * np.cos(phi)) * radial
            + minor_radius * np.sin(phi) * axis
        )

    return add_parametric_surface_3d(
        fig,
        surface,
        (0.0, 2.0 * np.pi),
        (0.0, 2.0 * np.pi),
        u_resolution=major_resolution,
        v_resolution=minor_resolution,
        color=color,
        opacity=opacity,
        show_edges=show_edges,
        row=row,
        col=col,
    )

def add_dimension_line_2d(
    fig,
    x0,
    x1,
    y,
    *,
    text,
    guide_y=0.0,
    color=INK,
    width=1,
    tick_height=0.10,
    arrow_length=0.15,
    font_size=16,
    text_yshift=-15,
    row=None,
    col=None,
):
    x0 = float(x0)
    x1 = float(x1)
    y = float(y)

    if np.isclose(x0, x1):
        raise ValueError("치수선의 두 끝점은 서로 달라야 합니다.")

    left = min(x0, x1)
    right = max(x0, x1)

    add_segment_2d(
        fig,
        [left, y],
        [right, y],
        color=color,
        width=width,
        row=row,
        col=col,
    )

    for x in [x0, x1]:
        add_segment_2d(
            fig,
            [x, guide_y],
            [x, y],
            color="gray",
            width=1,
            dash="dot",
            row=row,
            col=col,
        )

        add_segment_2d(
            fig,
            [x, y - tick_height / 2],
            [x, y + tick_height / 2],
            color=color,
            width=width,
            row=row,
            col=col,
        )

    add_vector_2d(
        fig,
        [left + arrow_length, y],
        [-arrow_length, 0],
        color=color,
        width=width,
        row=row,
        col=col,
    )

    add_vector_2d(
        fig,
        [right - arrow_length, y],
        [arrow_length, 0],
        color=color,
        width=width,
        row=row,
        col=col,
    )

    add_labels_2d(
        fig,
        [[(left + right) / 2, y]],
        [text],
        color=color,
        font_size=font_size,
        yshift=text_yshift,
        row=row,
        col=col,
    )

    return fig
