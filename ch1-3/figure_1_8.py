"""그림 1.8 · 점 p에서 시작하는 접벡터"""

import numpy as np
import plot_tools_diffgeo as ptd


p = np.array([1, 2, 0])
a = np.array([-1, 1, 1])

if np.allclose(a, 0):
    raise ValueError("a는 영벡터일 수 없습니다.")

pa = p + a

fig = ptd.create_figure_3d()
ptd.add_vector_3d(fig, p, a, name=r"$a_p$")
ptd.add_points_3d(fig, [p])
ptd.add_labels_3d(fig, [p, pa], [r"$p$", r"$p+a$"])

ptd.show_figure_3d(fig)
