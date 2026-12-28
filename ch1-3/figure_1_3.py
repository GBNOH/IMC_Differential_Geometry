"""
그림 1.3

a × b ≠ 0이면 {a, b, a × b}는 우수계를 이룬다.
왼쪽은 평행사변형의 넓이, 오른쪽은 외적의 방향을 보여 준다.
"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    a = np.array([2, 0, 0])
    b = np.array([0.8, 1.35, 0])
    O = np.array([0, 0, 0])

    axb = np.cross(a, b)

    if np.allclose(axb, 0):
        raise ValueError("a × b ≠ 0이어야 합니다.")

    P = np.dot(a, b) / np.dot(a, a) * a
    C = a + b
    Q = a + P

    fig = ptd.create_figure_3d(shape=(1, 2), window_size=(1280, 580), off_screen=off_screen)

    fig.subplot(0, 0)
    ptd.add_plane_3d(fig, O, a, b, u_range=(0, 1), v_range=(0, 1), opacity=0.35)
    ptd.add_vector_3d(fig, O, a, name=r"$a$")
    ptd.add_vector_3d(fig, O, b, name=r"$b$")
    ptd.add_angle_3d(fig, O, a, b, label=r"$\theta$", radius=0.45)
    ptd.add_dashed_segment_3d(fig, b, C)
    ptd.add_dashed_segment_3d(fig, a, C)
    ptd.add_segment_3d(fig, a, Q, color="gray", opacity=0.4)
    ptd.add_segment_3d(fig, Q, C)
    ptd.add_angle_3d(fig, Q, a - Q, C - Q, radius=0.12)
    ptd.add_labels_3d(
        fig,
        [(Q + C) / 2 + [0.28, 0, 0]],
        [r"$\|b\|\sin\theta$"],
    )

    fig.subplot(0, 1)
    ptd.add_vector_3d(fig, O, a, name=r"$a$")
    ptd.add_vector_3d(fig, O, b, name=r"$b$")
    ptd.add_vector_3d(fig, O, axb, name=r"$a\times b$")
    ptd.add_angle_3d(fig, O, a, axb, radius=0.2)
    ptd.add_angle_3d(fig, O, b, axb, radius=0.2)

    return ptd.frame_figure_3d(fig, view=("xy", "octant"))


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
