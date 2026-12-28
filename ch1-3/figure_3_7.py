"""그림 3.7"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def build_figure():
    fig = ptd.create_figure_2d(equal_scale=True)

    O = np.array([0.0, 0.0])

    # 곡률이 최대인 장축 끝 A와 최소인 단축 끝 B를 잇는 직선을 x축으로 둔다.
    # 타원은 증명에 쓰인 좌표와 진행 방향의 예이며, 나머지 두 정점도 있다.
    major, minor = 1.9, 1.2
    chord = np.hypot(major, minor)
    basis = np.array([[major, -minor], [minor, major]]) / chord
    B = np.array([1.28, 0.0])
    A = B + [chord, 0.0]

    theta = np.linspace(0, 2 * np.pi, 4097)
    speed = np.hypot(major * np.sin(theta), minor * np.cos(theta))
    arc = np.zeros_like(theta)
    arc[1:] = np.cumsum((speed[:-1] + speed[1:]) * np.diff(theta) / 2)
    a = arc[len(theta) // 4]
    length = arc[-1]

    def beta(s):
        t = np.interp(s, arc, theta)
        return B + basis @ np.array([major * np.cos(t), minor * (np.sin(t) - 1)])

    def unit_tangent(s):
        t = np.interp(s, arc, theta)
        v = basis @ np.array([-major * np.sin(t), minor * np.cos(t)])
        return v / np.linalg.norm(v)

    def add_direction_arrow(s):
        ptd.add_vector_2d(fig, beta(s), 0.20 * unit_tangent(s), width=2)

    P = beta(0.45 * a)

    ptd.add_coordinate_axes_2d(fig, (-0.5, 4.4), (-3.0, 1.5))
    ptd.add_parametric_curve_2d(fig, beta, 0, length)
    ptd.add_points_2d(fig, [A, B, P], size=7)

    add_direction_arrow(0.75 * a)
    add_direction_arrow(a + 0.6)

    ptd.add_labels_2d(
        fig,
        [
            O,
            A + [0, -0.16],
            B + [0, -0.16],
            P + [0.37, 0.06],
            P + np.array([0.10, 0.22]),
            beta(0.18 * a),
        ],
        [
            r"$O$",
            r"$A$",
            r"$B$",
            r"$\beta(s)$",
            r"$(x(s),y(s))$",
            r"$\beta$",
        ],
        font_size=20,
    )

    ptd.add_labels_2d(
        fig,
        [
            A + np.array([0.2, 0.18]),
            B + np.array([-0.20, 0.16]),
        ],
        [
            r"$s=0$",
            r"$s=a$",
        ],
        font_size=18,
    )

    fig.update_xaxes(visible=False, range=[-0.7, 4.7])
    fig.update_yaxes(visible=False, range=[-3.2, 1.7])

    fig.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


if __name__ == "__main__":
    build_figure().show()
