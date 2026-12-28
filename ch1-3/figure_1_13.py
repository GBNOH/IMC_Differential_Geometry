"""
그림 1.13

주면표구장
G_1 = cos(theta) U_1 + sin(theta) U_2
G_2 = -sin(theta) U_1 + cos(theta) U_2
G_3 = U_3
"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    O = np.array([0, 0, 0])

    r = 1.7
    theta = np.pi / 3
    z = 1.45

    p = np.array([r * np.cos(theta), r * np.sin(theta), z])
    q = np.array([r * np.cos(theta), r * np.sin(theta), 0])
    p0 = np.array([0, 0, z])

    U1 = np.array([1, 0, 0])
    U2 = np.array([0, 1, 0])
    U3 = np.array([0, 0, 1])

    G1 = np.cos(theta) * U1 + np.sin(theta) * U2
    G2 = -np.sin(theta) * U1 + np.cos(theta) * U2
    G3 = U3

    fig = ptd.create_figure_3d(off_screen=off_screen)

    ptd.add_points_3d(fig, [O, p])
    ptd.add_vector_3d(fig, p, G1, name=r"$G_1$")
    ptd.add_vector_3d(fig, p, G2, name=r"$G_2$")
    ptd.add_vector_3d(fig, p, G3, name=r"$G_3$")

    ptd.add_segment_3d(fig, O, q)
    ptd.add_segment_3d(fig, q, p, color="gray", opacity=0.6)
    ptd.add_dashed_segment_3d(fig, p0, p, dash_length=0.08, gap_length=0.06)

    ptd.add_labels_3d(fig, [p, 0.5 * q, 0.5 * (q + p)], [r"$p$", r"$r$", r"$z$"])

    ptd.add_angle_3d(fig, O, np.array([1, 0, 0]), q, label=r"$\theta$", radius = 0.5)

    ptd.add_coordinate_axes_3d(fig, axis_length=3, positive_only=True)

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
