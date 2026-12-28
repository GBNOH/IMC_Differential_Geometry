"""
그림 3.4

단순폐곡선을 한 바퀴 돌 때 접선각의 변화를 따라간다.
"""

import numpy as np

if __package__:
    from . import plot_tools_diffgeo as ptd
else:
    import plot_tools_diffgeo as ptd


def curve_segment(p, q, tangent_p, tangent_q):
    # 양 끝의 접선 방향을 고정한 3차 베지에 곡선.
    handle = 0.39 * np.linalg.norm(q - p)
    a = p + handle * tangent_p
    b = q - handle * tangent_q
    t = np.linspace(0, 1, 60)[:, None]
    return (1 - t)**3 * p + 3 * (1 - t)**2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * q


def build_figure():
    # A부터 U까지의 점을 교재 그림에 맞춰 놓았다. 마지막 점 V는 A와 같다.
    points = np.array([
        [-2.0, -2.4], [1.7, 0.0], [-0.6, 1.8], [-3.0, -0.1],
        [-1.5, -1.3], [0.0, 0.4], [-0.6, 0.8], [-1.0, 0.35],
        [-1.2, -0.65], [-2.2, 0.1], [-0.6, 1.1], [0.7, -0.05],
        [-1.8, -1.9], [-3.8, -0.1], [-0.35, 2.55], [2.65, 0.1],
        [2.25, -1.2], [3.15, -1.95], [4.75, -0.6], [-0.1, 3.7],
        [-4.9, -0.2],
    ])

    # 표에 주어진 접선각을 π/2 단위로 썼다.
    quarters = np.array([0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0, -1, -1, 0, 1, 2, 3])
    angles = quarters * np.pi / 2
    tangents = np.column_stack([np.cos(angles), np.sin(angles)])

    fig = ptd.create_figure_2d()
    segments = []
    for i in range(len(points)):
        j = (i + 1) % len(points)
        segments.append(curve_segment(points[i], points[j], tangents[i], tangents[j]))

    ptd.add_curve_2d(fig, np.vstack(segments))
    ptd.add_points_2d(fig, points, size=5, opacity=1)

    labels = ["V = A", *"BCDEFGHIJKLMNOPQRSTU"]
    offsets = [
        (0, -15), (12, 0), (4, 12), (-13, 0), (-6, -12), (11, 3), (0, -12),
        (-12, 0), (0, -12), (-11, 0), (9, 12), (12, 0), (11, -9), (-13, 0),
        (0, 12), (13, 0), (12, 1), (0, -12), (12, 0), (0, 12), (-13, 0),
    ]
    for point, label, (dx, dy) in zip(points, labels, offsets):
        ptd.add_labels_2d(fig, [point], [label], xshift=dx, yshift=dy, font_size=17)

    fig.update_xaxes(visible=False, range=[-5.6, 5.5])
    fig.update_yaxes(visible=False, range=[-3.1, 4.4])
    fig.update_layout(width=800, height=560, margin=dict(l=16, r=16, t=16, b=16))
    return fig


if __name__ == "__main__":
    build_figure().show()
