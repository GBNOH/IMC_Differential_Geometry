"""그림 2.14.2"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def N(t):
    return np.array([-np.cos(t), -np.sin(t), 0])


def build_figure(off_screen=None):
    fig = ptd.create_figure_3d(off_screen=off_screen)

    O = np.array([0, 0, 0])

    a = 2.5
    b = 0.8
    c = np.sqrt(a**2 + b**2)

    u = np.array([0, 0, 1])

    cos_theta = b / c
    sin_theta = a / c

    def alpha(t):
        return np.array([a * np.cos(t), a * np.sin(t), b * t])

    def T(t):
        return np.array([-a * np.sin(t), a * np.cos(t), b]) / c

    def B(t):
        return np.cross(T(t), N(t))

    def cylinder_patch(theta, z):
        return np.array([a * np.cos(theta), a * np.sin(theta), z])

    t0 = 0.9

    P = alpha(t0)
    T_0 = T(t0)
    N_0 = N(t0)
    B_0 = B(t0)

    u_T = cos_theta * T_0
    u_B = sin_theta * B_0

    theta_min = -0.1
    theta_max = 2.0
    z_min = -0.2
    z_max = b * 2.0 + 0.4

    ptd.add_parametric_surface_3d(fig, cylinder_patch, (theta_min, theta_max), (z_min, z_max), opacity=0.2)
    ptd.add_parametric_curve_3d(fig, alpha, 0, 1.9)
    ptd.add_plane_3d(fig, P, T_0, B_0, u_range=(-0.9, 0.9), v_range=(-0.9, 0.9), color="lightgray", opacity=0.18)

    ptd.add_points_3d(fig, [P], point_size=12)
    ptd.add_segment_3d(fig, P - u, P + 1.2 * u, color="gray")

    ptd.add_vector_3d(fig, P, T_0, name=r"$T$")
    ptd.add_vector_3d(fig, P, N_0, name=r"$N$")
    ptd.add_vector_3d(fig, P, B_0, name=r"$B$")
    ptd.add_vector_3d(fig, P, u, color="#ae6142", name=r"$u$", label_above=True)

    ptd.add_vector_3d(fig, P, u_T, color="gray", name=r"$\cos\theta\,T$")
    ptd.add_vector_3d(fig, P + u_T, u_B, color="gray", name=r"$\sin\theta\,B$")
    ptd.add_segment_3d(fig, P + u_B, P + u, color="gray")
    ptd.add_segment_3d(fig, P + u_T, P + u, color="gray")

    ptd.add_angle_3d(fig, P, T_0, u, label=r"$\theta$")
    ptd.add_angle_3d(fig, P, u, N_0, color="#ae6142")

    ptd.add_labels_3d(
        fig,
        [alpha(1.75), P, P + np.array([-0.45, -0.15, 1.55])],
        [r"$\alpha$", r"$\alpha(t_0)$", r"$u=\cos\theta\,T+\sin\theta\,B$"],
    )

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
