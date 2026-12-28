"""그림 2.5"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    def alpha(t):
        return np.array([0.2 * t**2, t + 5, 2.1 + 0.35 * t + 0.3 * np.sin(4 * t)])

    def alpha_prime(t):
        return np.array([0.4 * t, 1, 0.35 + 1.2 * np.cos(4 * t)])

    fig = ptd.create_figure_3d(window_size=(1180, 580), off_screen=off_screen)

    t = 0.2
    P = alpha(t)
    v = alpha_prime(t)
    a, b = -1.8, 1.8

    ptd.add_segment_3d(fig, [0, a, 0], [0, b, 0])
    ptd.add_points_3d(fig, [[0, t, 0]])
    ptd.add_labels_3d(fig, [[0, a - 0.18, 0], [0, t, -0.27]], [r"$I$", r"$t$"])

    # 구간의 t가 곡선 위의 어느 점에 대응하는지 표시한다.
    s = np.linspace(0, 1, 121)
    mapping = np.column_stack([np.zeros_like(s), t + 4.35 * s, 0.25 + 2 * s * (2 - s)])
    ptd.add_curve_3d(fig, mapping[:-16])
    ptd.add_vector_3d(fig, mapping[-17], mapping[-1] - mapping[-17], tip_length=0.12)

    ptd.add_parametric_curve_3d(fig, alpha, a, b)
    ptd.add_points_3d(fig, [P], point_size=10)
    ptd.add_vector_3d(fig, P, v, name=r"$\alpha'(t)$")
    ptd.add_labels_3d(
        fig,
        [mapping[55], P + [0, 0.25, -0.25]],
        [r"$\alpha$", r"$\alpha(t)$"],
    )

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
