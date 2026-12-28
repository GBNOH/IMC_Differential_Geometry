"""교재 그림에 쓰는 평면 좌표축과 공간 좌표축."""

import numpy as np

# 평면 연습문제는 VTK 없이 Plotly만으로 실행할 수 있다.
from .style import AXIS_WIDTH, PYVISTA_INK as INK


def _validate_subplot_args(row=None, col=None):
    if (row is None) != (col is None):
        raise ValueError("row와 col은 둘 다 지정하거나 둘 다 생략해야 합니다.")


def _get_subplot_refs_2d(fig, row=None, col=None):
    _validate_subplot_args(row, col)

    if row is None:
        return "x", "y"

    subplot = fig.get_subplot(row, col)

    if subplot is None:
        raise ValueError(f"({row}, {col}) 위치에 subplot이 없습니다.")

    xref = subplot.xaxis.plotly_name.replace("axis", "")
    yref = subplot.yaxis.plotly_name.replace("axis", "")

    return xref, yref


def add_coordinate_axes_2d(
    fig,
    x_range,
    y_range,
    *,
    axis_color=INK,
    width=AXIS_WIDTH,
    show_labels=True,
    x_label="x",
    y_label="y",
    row=None,
    col=None,
):
    xmin, xmax = map(float, x_range)
    ymin, ymax = map(float, y_range)

    if not xmin < xmax:
        raise ValueError("x_range는 (최솟값, 최댓값) 순서여야 합니다.")

    if not ymin < ymax:
        raise ValueError("y_range는 (최솟값, 최댓값) 순서여야 합니다.")

    xref, yref = _get_subplot_refs_2d(fig, row, col)

    fig.add_shape(
        type="line",
        x0=xmin,
        y0=0,
        x1=xmax,
        y1=0,
        xref=xref,
        yref=yref,
        line=dict(color=axis_color, width=width),
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=ymin,
        x1=0,
        y1=ymax,
        xref=xref,
        yref=yref,
        line=dict(color=axis_color, width=width),
    )

    fig.add_annotation(
        x=xmax,
        y=0,
        ax=xmax - 0.04 * (xmax - xmin),
        ay=0,
        xref=xref,
        yref=yref,
        axref=xref,
        ayref=yref,
        text="",
        showarrow=True,
        arrowhead=3,
        arrowsize=1,
        arrowwidth=width,
        arrowcolor=axis_color,
    )

    fig.add_annotation(
        x=0,
        y=ymax,
        ax=0,
        ay=ymax - 0.04 * (ymax - ymin),
        xref=xref,
        yref=yref,
        axref=xref,
        ayref=yref,
        text="",
        showarrow=True,
        arrowhead=3,
        arrowsize=1,
        arrowwidth=width,
        arrowcolor=axis_color,
    )

    if show_labels:
        fig.add_annotation(
            x=xmax,
            y=0,
            xref=xref,
            yref=yref,
            text=x_label,
            showarrow=False,
            xshift=12,
            yshift=-10,
            font=dict(color=axis_color),
        )

        fig.add_annotation(
            x=0,
            y=ymax,
            xref=xref,
            yref=yref,
            text=y_label,
            showarrow=False,
            xshift=10,
            yshift=12,
            font=dict(color=axis_color),
        )

    if row is None:
        fig.update_xaxes(range=[xmin, xmax])
        fig.update_yaxes(range=[ymin, ymax])
    else:
        fig.update_xaxes(range=[xmin, xmax], row=row, col=col)
        fig.update_yaxes(range=[ymin, ymax], row=row, col=col)

    return fig


def add_coordinate_axes_3d(
    fig,
    *,
    axis_length=1.0,
    axis_color=INK,
    line_width=AXIS_WIDTH,
    show_labels=True,
    font_size=16,
    positive_only=False,
    opacity=1.0,
    row=None,
    col=None,
    labels=(r"$x$", r"$y$", r"$z$"),
):
    from .pyvista_tools import add_axis, add_curve, billboard_label, label_layer

    _validate_subplot_args(row, col)
    if row is not None:
        fig.subplot(row, col)

    length = float(axis_length)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("axis_length는 양수여야 합니다.")
    if len(labels) != 3:
        raise ValueError("세 좌표축에 붙일 이름을 지정하세요.")

    for direction, label in zip(np.eye(3), labels):
        end = length * direction
        if not positive_only:
            add_curve(fig, [-end, np.zeros(3)], width=line_width,
                      color=axis_color, opacity=opacity)
        tip = min(0.13, 0.20 * length)
        add_axis(fig, direction, length, tip_length=tip, tip_radius=0.28 * tip,
                 color=axis_color, width=line_width, opacity=opacity)
        if show_labels and label:
            billboard_label(fig, 1.08 * end, label, size=font_size, color=axis_color,
                            front=label_layer(fig))
    return fig
