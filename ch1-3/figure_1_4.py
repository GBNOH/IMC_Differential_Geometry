"""
그림 1.4

점 a를 지나고 u를 방향벡터로 하는 직선
x = a + tu
"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    O = np.array([0, 0, 0])

    a = np.array([0.8, 1.0, 1.4])
    u = np.array([0.3, 0.8, 0.2])

    if np.allclose(u, 0):
        raise ValueError("u는 영벡터일 수 없습니다.")

    t = 1.5
    x = a + t * u

    def alpha(s):
        return a + s * u

    fig = ptd.create_figure_3d(off_screen=off_screen)

    ptd.add_parametric_curve_3d(fig, alpha, -2.5, 3.0)

    ptd.add_vector_3d(fig, O, u, name=r"$u$")
    ptd.add_vector_3d(fig, a, t * u, name=r"$tu=x-a$")

    ptd.add_points_3d(fig, [O, a, x])
    ptd.add_labels_3d(fig, [O, a, x], [r"$O$", r"$a$", r"$x$"])

    ptd.add_coordinate_axes_3d(fig, axis_length=3, positive_only=True, labels=(r"$x_1$", r"$x_2$", r"$x_3$"))

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
