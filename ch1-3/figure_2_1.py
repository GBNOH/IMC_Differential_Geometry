"""그림 2.1"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    fig = ptd.create_figure_3d(off_screen=off_screen)

    O = np.array([0, 0, 0])

    p = np.array([0.0, 1.4, 0.8])
    q = np.array([0.0, 1.3, 0.7])

    t = 1.0
    alpha_t = p + t * q

    line_points = np.array([p - 0.4 * q, p + 1.2 * q])

    ptd.add_coordinate_axes_3d(fig, axis_length=3.0, positive_only=True)
    ptd.add_labels_3d(fig, [O], [r"$O$"])
    ptd.add_curve_3d(fig, line_points)
    ptd.add_vector_3d(fig, p, q, color="#ae6142", name=r"$q$")
    ptd.add_points_3d(fig, [p, alpha_t], point_size=12)
    ptd.add_labels_3d(fig, [p, alpha_t], [r"$p$", r"$\alpha(t)$"])

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
