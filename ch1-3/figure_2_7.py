"""그림 2.7"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    fig = ptd.create_figure_3d(off_screen=off_screen)

    O = np.array([0, 0, 0])

    def gamma(u):
        return np.array([u, 1.1 * np.sin(1.7 * u), 0])

    def gamma_prime(u):
        return np.array([1, 1.87 * np.cos(1.7 * u), 0])

    def gamma_second(u):
        return np.array([0, -3.179 * np.sin(1.7 * u), 0])

    u_grid = np.linspace(-0.4, 3.8, 4000)
    speed_grid = np.array([np.linalg.norm(gamma_prime(u)) for u in u_grid])

    s_grid = np.zeros_like(u_grid)
    s_grid[1:] = np.cumsum(0.5 * (speed_grid[1:] + speed_grid[:-1]) * np.diff(u_grid))

    def u_of_s(s):
        return np.interp(s, s_grid, u_grid)

    def beta(s):
        return gamma(u_of_s(s))

    def T(s):
        u = u_of_s(s)
        v = gamma_prime(u)
        return v / np.linalg.norm(v)

    def curvature(u):
        v = gamma_prime(u)
        a = gamma_second(u)
        numerator = np.linalg.norm(np.cross(v, a))
        denominator = np.linalg.norm(v) ** 3
        return numerator / denominator

    u0 = 1.1
    s0 = np.interp(u0, u_grid, s_grid)

    P = beta(s0)
    T_s = T(s0)

    N_s = np.array([T_s[1], -T_s[0], 0])
    minus_N_s = -N_s
    T_prime_s = curvature(u0) * N_s

    s_values = np.linspace(s_grid[0], s_grid[-1], 500)
    curve_points = np.array([beta(s) for s in s_values])

    ptd.add_curve_3d(fig, curve_points)
    ptd.add_points_3d(fig, [P], point_size=12)

    ptd.add_vector_3d(fig, P, T_s, shaft_radius=0.008, tip_radius=0.025, name=r"$T(s)$")
    ptd.add_vector_3d(fig, P, N_s, shaft_radius=0.008, tip_radius=0.025, name=r"$N(s)$")
    ptd.add_vector_3d(fig, P, minus_N_s, shaft_radius=0.008, tip_radius=0.025, name=r"$-N(s)$")
    ptd.add_vector_3d(fig, P, T_prime_s, shaft_radius=0.008, tip_radius=0.025, name=r"$T'(s)$")

    ptd.add_angle_3d(fig, P, T_s, N_s)

    ptd.add_labels_3d(
        fig,
        [P + [0, 0.12, 0]],
        [r"$\beta(s)$"],
    )

    return ptd.frame_figure_3d(fig, view="xy")


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
