"""
그림 1.6

평행하지 않은 두 벡터 u, v와 점 a가 주어졌을 때
a를 지나고 u, v에 평행한 평면

x = a + λu + μv
"""

import numpy as np
import pyvista as pv

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    def add_cone_head(fig, tip, direction, height=0.12, radius=0.04):
        tip = np.asarray(tip, dtype=float)
        direction = np.asarray(direction, dtype=float)

        norm = np.linalg.norm(direction)

        if np.isclose(norm, 0):
            raise ValueError("direction은 영벡터일 수 없습니다.")

        direction = direction / norm
        center = tip - 0.5 * height * direction

        cone = pv.Cone(center=center, direction=direction, height=height, radius=radius)
        fig.add_mesh(cone, color="black", opacity = 0.5)

    a = np.array([0, 0, 0])
    u = np.array([1, 0.4, 0])
    v = np.array([0.4, 1, 0])

    lam = 2.0
    mu = 1.8

    if np.allclose(np.cross(u, v), 0):
        raise ValueError("u와 v는 평행하지 않아야 합니다.")

    U = a + u
    V = a + v
    P = a + lam * u
    Q = a + mu * v
    x = a + lam * u + mu * v

    fig = ptd.create_figure_3d(off_screen=off_screen)

    ptd.add_plane_3d(fig, a, u, v, opacity = 0.35,u_range=(-0.4, 2.5), v_range=(-0.4, 2.3), show_edges=True)

    ptd.add_vector_3d(fig, a, u, name=r"$u$")
    ptd.add_vector_3d(fig, a, v, name=r"$v$")
    ptd.add_vector_3d(fig, a, x - a, name=r"$x-a=\lambda u+\mu v$")

    ptd.add_dashed_segment_3d(fig, U, P)
    ptd.add_dashed_segment_3d(fig, V, Q)
    ptd.add_dashed_segment_3d(fig, P, x)
    ptd.add_dashed_segment_3d(fig, Q, x)

    add_cone_head(fig, P, u)
    add_cone_head(fig, Q, v)

    ptd.add_points_3d(fig, [a, x])
    ptd.add_labels_3d(
        fig,
        [a, x, 0.5 * (U + P), 0.5 * (V + Q)],
        [r"$a$", r"$x$", r"$\lambda u$", r"$\mu v$"],
    )

    return ptd.frame_figure_3d(fig, view="xy")


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
