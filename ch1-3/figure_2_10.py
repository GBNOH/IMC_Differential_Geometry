"""그림 2.10"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def B(s):
    return np.array([0, 0, -1])


def build_figure(off_screen=None):
    fig = ptd.create_figure_3d(off_screen=off_screen)

    O = np.array([0, 0, 0])

    # 포물선 (u²/5, u)의 호장을 적분한 뒤 s에 대응하는 u를 찾는다.
    u_grid = np.linspace(-0.5, 3.1, 4097)
    s_grid = (u_grid * np.hypot(1, 0.4 * u_grid) + np.arcsinh(0.4 * u_grid) / 0.4) / 2

    def beta(s):
        u = np.interp(s, s_grid, u_grid)
        return np.array([0.2 * u**2, u, 0])

    def T(s):
        v = np.array([0.4 * beta(s)[1], 1, 0])
        return v / np.linalg.norm(v)

    def N(s):
        return np.cross(B(s), T(s))

    s = 1.6

    beta_0 = beta(0)
    beta_s = beta(s)

    T_s = T(s)
    N_s = N(s)
    B_s = B(s)

    d = beta_0 - beta_s

    s_values = np.linspace(-0.4, s_grid[-1], 400)
    curve_points = np.array([beta(value) for value in s_values])

    ptd.add_plane_3d(fig, O, [1, 0, 0], [0, 1, 0], u_range=(-0.8, 2.3), v_range=(-0.5, 3.4), opacity=0.18)
    ptd.add_curve_3d(fig, curve_points)
    ptd.add_points_3d(fig, [beta_0, beta_s], point_size=12)

    ptd.add_vector_3d(fig, beta_s, d, color="red", name=r"$\beta(0)-\beta(s)$")
    ptd.add_vector_3d(fig, beta_s, T_s, name=r"$T(s)$")
    ptd.add_vector_3d(fig, beta_s, N_s, name=r"$N(s)$")
    ptd.add_vector_3d(fig, beta_s, B_s, name=r"$B(s)$")

    ptd.add_angle_3d(fig, beta_s, d, B_s, color="red")

    ptd.add_labels_3d(
        fig,
        [beta_0, beta_s, np.array([-0.56, 1.5, 0.23])],
        [r"$\beta(0)$", r"$\beta(s)$", r"$\langle \beta(0)-\beta(s),\,B(s)\rangle=0$"],
    )

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
