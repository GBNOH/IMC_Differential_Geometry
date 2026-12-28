"""그림 3.6 · 난형선의 접선과 법선을 좌표축으로 잡은 국소 그래프"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure():
    # 타원의 아래쪽 꼭짓점을 원점으로 옮기면 f(0)=f'(0)=0, f''(0)=b/a²이다.
    a, b = 2.0, 1.5

    def alpha(x):
        return np.array([x, b * (1 - np.sqrt(1 - (x / a)**2))])

    fig = ptd.create_figure_2d(equal_scale=True)
    O = np.zeros(2)
    ptd.add_coordinate_axes_2d(fig, (-2.4, 2.5), (-0.3, 1.8))
    ptd.add_parametric_curve_2d(fig, alpha, -1.98, 1.98)
    ptd.add_vector_2d(fig, O, [1, 0])
    ptd.add_vector_2d(fig, O, [0, 1])
    ptd.add_labels_2d(fig, [[-0.12, -0.14], [1.55, 1.3]],
                      [r"$O$", r"$\alpha: y=f(x)$"], font_size=20)
    ptd.add_labels_2d(fig, [[1, 0]], [r"$t$"], yshift=-16, font_size=20)
    ptd.add_labels_2d(fig, [[0, 1]], [r"$n$"], xshift=-16, font_size=20)
    fig.update_xaxes(visible=False, range=[-2.6, 2.8])
    fig.update_yaxes(visible=False, range=[-0.5, 2.1])
    return fig


if __name__ == "__main__":
    build_figure().show()
