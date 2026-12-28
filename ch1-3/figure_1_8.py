"""그림 1.8 · 점 p에서 시작하는 접벡터"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure(off_screen=None):
    p = np.array([1, 2, 0])
    a = np.array([-1, 1, 1])

    if np.allclose(a, 0):
        raise ValueError("a는 영벡터일 수 없습니다.")

    pa = p + a

    fig = ptd.create_figure_3d(off_screen=off_screen)
    ptd.add_vector_3d(fig, p, a, name=r"$a_p$")
    ptd.add_points_3d(fig, [p])
    ptd.add_labels_3d(fig, [p, pa], [r"$p$", r"$p+a$"])

    return ptd.frame_figure_3d(fig)


if __name__ == "__main__":
    ptd.show_plotter(build_figure())
