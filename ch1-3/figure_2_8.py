"""그림 2.8"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    fig = ptd.create_figure_3d(off_screen=off_screen)

    O = np.array([0, 0, 0])

    a = 2
    b = 1
    c = np.sqrt(a**2 + b**2)

    def beta(s):
        return np.array([
            a * np.cos(s / c),
            a * np.sin(s / c) + 1.5,
            b * s / c + 1,
        ])

    def T(s):
        return np.array([
            -(a / c) * np.sin(s / c),
            (a / c) * np.cos(s / c),
            b / c,
        ])

    def N(s):
        return np.array([
            -np.cos(s / c),
            -np.sin(s / c),
            0,
        ])

    def B(s):
        return np.cross(T(s), N(s))

    s = 0

    P = beta(s)
    T_s = T(s)
    N_s = N(s)
    B_s = B(s)

    ptd.add_coordinate_axes_3d(fig, axis_length=4, positive_only=True)

    ptd.add_parametric_curve_3d(fig, beta, -2.5, 3.0)
    ptd.add_points_3d(fig, [P])

    ptd.add_vector_3d(fig, P, T_s, name=r"$T$")
    ptd.add_vector_3d(fig, P, N_s, name=r"$N$")
    ptd.add_vector_3d(fig, P, B_s, name=r"$B$")

    ptd.add_angle_3d(fig, P, T_s, N_s)
    ptd.add_angle_3d(fig, P, N_s, B_s)
    ptd.add_angle_3d(fig, P, T_s, B_s)

    ptd.add_labels_3d(
        fig,
        [beta(2.5)],
        [r"$\beta$"],
    )

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
