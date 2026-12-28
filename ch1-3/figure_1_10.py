"""
그림 1.10

p = (1, 1, 3), a = (2, 3, 2)일 때
접벡터 a_p를 나타낸다.
"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    O = np.array([0, 0, 0])

    p = np.array([1, 1, 3])
    a = np.array([2, 3, 2])

    p_plus_a = p + a

    fig = ptd.create_figure_3d(off_screen=off_screen)

    ptd.add_vector_3d(fig, p, a, name=r"$a_p$")

    ptd.add_points_3d(fig, [p, p_plus_a])
    ptd.add_labels_3d(
        fig,
        [O, p, p_plus_a],
        [r"$O$", r"$p=(1,1,3)$", r"$p+a=(3,4,5)$"],
    )

    ptd.add_coordinate_axes_3d(fig, axis_length=6, positive_only=True, labels=(r"$x_1$", r"$x_2$", r"$x_3$"))

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
