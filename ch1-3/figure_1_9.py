"""그림 1.9 · 원점에서 시작하는 위치벡터"""

import numpy as np
import plot_tools_diffgeo as ptd


O = np.array([0, 0, 0])
p = np.array([1, 2, 1])

if np.allclose(p, 0):
    raise ValueError("p는 영벡터일 수 없습니다.")

fig = ptd.create_figure_3d()
ptd.add_coordinate_axes_3d(fig, axis_length=2.6, positive_only=True,
                           labels=(r"$x_1$", r"$x_2$", r"$x_3$"))
ptd.add_vector_3d(fig, O, p, name=r"$p_O$")
ptd.add_points_3d(fig, [O])
ptd.add_labels_3d(fig, [O, p], [r"$O$", r"$p$"])

ptd.show_figure_3d(fig)
