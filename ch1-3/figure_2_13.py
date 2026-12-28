"""그림 2.13 · 단위접벡터의 끝점이 그리는 구면곡선"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def beta(s):
    # T(s)의 각 성분을 적분해 얻은 단위속력곡선이다.
    a, b = 2 / 3, 4 / 3
    return np.array([
        (np.sin(a * s) / a + np.sin(b * s) / b) / 2,
        -(np.cos(a * s) / a + np.cos(b * s) / b) / 2,
        -3 * np.cos(s / 3),
    ])


def T(s):
    return np.array([
        np.cos(s / 3) * np.cos(s),
        np.cos(s / 3) * np.sin(s),
        np.sin(s / 3),
    ])


def gamma_prime(s):
    c, h = np.cos(s / 3), np.sin(s / 3)
    return np.array([
        -h * np.cos(s) / 3 - c * np.sin(s),
        -h * np.sin(s) / 3 + c * np.cos(s),
        c / 3,
    ])


def build_figure(off_screen=None):
    O = np.zeros(3)
    s0 = 0.85
    P = beta(s0)
    Q = T(s0)
    fig = ptd.create_figure_3d(shape=(1, 2), window_size=(1200, 580), off_screen=off_screen)

    fig.subplot(0, 0)
    ptd.add_parametric_curve_3d(fig, beta, -3.5, 3.5)
    ptd.add_points_3d(fig, [P])
    ptd.add_vector_3d(fig, P, Q, name=r"$T(s)$")
    ptd.add_labels_3d(fig, [P, beta(-2.2)], [r"$\beta(s)$", r"$\beta$"])

    # 같은 벡터를 원점으로 옮기면 그 끝점이 γ(s)이다.
    fig.subplot(0, 1)
    ptd.add_sphere_3d(fig, theta_resolution=90, phi_resolution=90, opacity=0.18)
    ptd.add_parametric_curve_3d(fig, T, -3.5, 3.5)
    ptd.add_parametric_curve_3d(fig, lambda t: [np.cos(t), np.sin(t), 0], 0, 2 * np.pi,
                                color="gray", opacity=0.45)
    ptd.add_points_3d(fig, [O, Q])
    ptd.add_vector_3d(fig, O, Q, name=r"$\gamma(s)=T(s)$")
    ptd.add_vector_3d(fig, Q, gamma_prime(s0), name=r"$\gamma'(s)$")
    ptd.add_labels_3d(fig, [O],
                      [r"$O$"])

    return ptd.frame_figure_3d(fig, view="octant")


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
