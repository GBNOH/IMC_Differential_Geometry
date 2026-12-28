"""그림 2.9"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    fig = ptd.create_figure_3d(off_screen=off_screen)

    O = np.array([0, 0, 0])
    x = O

    T = np.array([1, 0, 0])
    N = np.array([0, 1, 0])
    B = np.array([0, 0, 1])

    L = 2.0

    ptd.add_plane_3d(fig, x, T, N, u_range=(-L, L), v_range=(-L, L), opacity=0.18)
    ptd.add_plane_3d(fig, x, N, B, u_range=(-L, L), v_range=(-L, L), color="mistyrose", opacity=0.18)
    ptd.add_plane_3d(fig, x, T, B, u_range=(-L, L), v_range=(-L, L), color="lavender", opacity=0.18)

    ptd.add_segment_3d(fig, x - L * T, x + L * T)
    ptd.add_segment_3d(fig, x - L * N, x + L * N)
    ptd.add_segment_3d(fig, x - L * B, x + L * B)

    ptd.add_vector_3d(fig, x, T, name=r"$T$")
    ptd.add_vector_3d(fig, x, N, name=r"$N$")
    ptd.add_vector_3d(fig, x, B, name=r"$B$")

    ptd.add_points_3d(fig, [x], point_size=12)

    ptd.add_labels_3d(
        fig,
        [x, np.array([1.45, -0.55, -0.25]), np.array([0.25, 1.4, -0.22]), np.array([0.15, 0.55, 1.4]), np.array([0.0, -1.25, 1.0]), np.array([1.0, 0.0, -1.25]), np.array([-1.15, 1.0, 0.0])],
        [r"$x$", r"$y=x+tT$", r"$y=x+tN$", r"$y=x+tB$", r"$\langle y-x,\;T\rangle=0$", r"$\langle y-x,\;N\rangle=0$", r"$\langle y-x,\;B\rangle=0$"],
    )

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
