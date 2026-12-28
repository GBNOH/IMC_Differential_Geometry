"""그림 2.4"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def alpha(t):
    return np.array([t + 3, t**2 + 3, 0])


def alpha_xy(t):
    return alpha(t)[:2]


def build_figure():
    fig = ptd.create_figure_2d()

    O = np.array([0, 0, 0])

    P = alpha(0)

    ptd.add_coordinate_axes_2d(fig, (-2, 8), (-1, 20), x_label=r"$x$", y_label=r"$y$")
    ptd.add_parametric_curve_2d(fig, alpha_xy, -4, 4)

    ptd.add_segment_2d(fig, [P[0], 0], P[:2], dash="dot")
    ptd.add_segment_2d(fig, [0, P[1]], P[:2], dash="dot")

    ptd.add_points_2d(fig, [P[:2], alpha_xy(-3)])

    ptd.add_labels_2d(
        fig,
        [[-0.55, -0.5], [3, -0.6], [-0.6, 3], [-0.75, 12], [4.4, 2.55]],
        [r"$O$", r"$3$", r"$3$", r"$12$", r"$(3,3)$"],
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


if __name__ == "__main__":
    build_figure().show()
