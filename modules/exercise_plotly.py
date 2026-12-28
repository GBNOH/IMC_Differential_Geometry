"""연습문제 공통 서식. 각 선택지는 하나의 완전한 그림을 나타낸다."""

import numpy as np
import plotly.graph_objects as go

from . import style
from .style import BLUE, RED
from .coordinate_axes import add_coordinate_axes_2d
from .figure_plotly import ACCENT, INK, Drawing, graph, grid


def finish(fig, title, question):
    fig.update_layout(
        template="plotly_white", autosize=True, width=None, height=680,
        font=dict(family=style.EXERCISE_FONT, size=style.FONT_SIZE, color=INK),
        title=dict(text=title, x=0.04, xanchor="left", y=0.97),
        margin=dict(t=109, b=65, l=36, r=36), showlegend=False,
        paper_bgcolor=style.BACKGROUND, plot_bgcolor=style.BACKGROUND,
    )
    fig.add_annotation(x=0, y=-0.07, xref="paper", yref="paper", xanchor="left",
                       text=question, showarrow=False, font=dict(color=ACCENT))
    return fig


def plane(title, question, xr, yr, labels=("x", "y")):
    fig = finish(go.Figure(), title, question)
    add_coordinate_axes_2d(fig, xr, yr, axis_color=INK, x_label=labels[0], y_label=labels[1])
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1, constrain="domain")
    fig.add_annotation(x=0, y=0, text="O", xshift=-12, yshift=-12, showarrow=False)
    return fig


class Choices:
    """평면·공간 활동에서 조건별로 트레이스 묶음을 교체한다."""

    def option(self, label):
        self.options.append((label, len(self.fig.data)))

    def limits(self, mask):
        return {}

    def build(self, active=0):
        if not self.options:
            return self.fig
        common = self.options[0][1]
        buttons = []
        for (label, start), (_, stop) in zip(
            self.options, self.options[1:] + [("", len(self.fig.data))]
        ):
            mask = [i < common or start <= i < stop for i in range(len(self.fig.data))]
            buttons.append(dict(label=label, method="update",
                                args=[dict(visible=mask), self.limits(mask)]))
        style, limits = buttons[active]["args"]
        for key, value in limits.items():
            self.fig.layout[key] = value
        for trace, visible in zip(self.fig.data, style["visible"]):
            trace.visible = visible
        self.fig.update_layout(updatemenus=[dict(
            buttons=buttons, active=active, x=0, y=1.02, xanchor="left",
            yanchor="bottom", direction="down", bgcolor="white",
        )])
        return self.fig

    def chart(self, x, y, name, color=ACCENT, dots=False, xlabel="t"):
        """오른쪽 수치 그래프에 같은 선택지의 값과 현재 점을 표시한다."""
        if isinstance(self, Drawing):
            self.fig.update_scenes(domain_x=[0, 0.58])
        else:
            self.fig.layout.xaxis.domain = [0, 0.55]
        self.fig.update_layout(
            xaxis2=dict(domain=[0.65, 0.98], anchor="y2", title=xlabel),
            yaxis2=dict(domain=[0.2, 0.83], anchor="x2"),
            showlegend=True, legend=dict(x=0.63, y=0.99, orientation="h", font_size=12),
        )
        self.fig.add_scatter(x=x, y=y, xaxis="x2", yaxis="y2", name=name,
                             mode="markers" if dots else "lines", showlegend=not dots,
                             line_color=color, marker=dict(color=color, size=9))


class Flat(Choices):
    def __init__(self, title, question, xr, yr, labels=("x", "y")):
        self.fig = plane(title, question, xr, yr, labels)
        self.options = []

    def line(self, p, color=ACCENT, dash="solid", width=style.CURVE_WIDTH):
        x, y = np.asarray(p).T
        self.fig.add_scatter(x=x, y=y, mode="lines", showlegend=False,
                             line=dict(color=color, dash=dash, width=width))

    def dot(self, p, label="", color=RED):
        self.fig.add_scatter(x=[p[0]], y=[p[1]], mode="markers+text", text=[label],
                             marker=dict(color=color, size=9), showlegend=False,
                             textposition="top center", cliponaxis=False)

    def vector(self, p, v, color=BLUE):
        self.line([p, np.add(p, v)], color)
        self.fig.data[-1].update(mode="lines+markers", marker=dict(
            symbol="arrow", angleref="previous", size=[0, 14], color=color))


class Activity(Choices, Drawing):
    """공통 좌표축 뒤에서 option()부터 다음 option() 전까지를 한 묶음으로 전환한다."""

    def __init__(self, title, question, length=2.0):
        super().__init__(title)
        finish(self.fig, title, question)
        self.options = []
        self.shared_range = bool(length)
        self.fig.update_scenes(camera_eye=dict(zip("xyz", style.EXERCISE_EYE)))
        if length:
            self.frame(length)

    def frame(self, length):
        # 축 이름도 트레이스로 넣어 범위가 다른 선택지에서 함께 전환한다.
        for end, label in zip(np.eye(3) * length, "xyz"):
            self.curve([-end, end], width=style.AXIS_WIDTH)
            self.add(go.Cone(x=[end[0]], y=[end[1]], z=[end[2]],
                             u=[end[0]], v=[end[1]], w=[end[2]], anchor="tip",
                             sizemode="absolute", sizeref=0.08 * length,
                             colorscale=[[0, INK], [1, INK]], showscale=False,
                             hoverinfo="skip"))
            self.text(1.1 * end, label)
        self.text([-0.08 * length, 0.06 * length, 0], "O")

    def arrow(self, p, v, label="", panel=1, color=INK):
        """표시 범위가 큰 그림에서도 화살촉을 벡터 길이에 맞춘다."""
        if np.linalg.norm(v) < 1e-10:
            return
        super().arrow(p, v, label, panel, color)
        self.fig.data[-1].update(sizemode="raw", sizeref=np.linalg.norm(v) * 0.16)

    def curve(self, *args, **kwargs):
        super().curve(*args, **kwargs)
        self.fig.data[-1].showlegend = False

    def vector(self, p, v, label="", color=RED):
        # Drawing.arrow의 고정 주석과 달리 선택지를 바꾸면 이름도 사라진다.
        self.arrow(p, v, color=color)
        if label:
            self.text(np.add(p, 1.13 * np.asarray(v)), label)
            self.fig.data[-1].showlegend = False

    def build(self, active=0):
        if not self.options:
            return self.fig
        # 같은 문항의 도형은 같은 눈금으로 비교한다. 2.1.12의 쌍곡함수
        # 예시처럼 크기가 크게 다른 곡선은 각자 별도의 축 범위를 쓴다.
        self.bounds = []
        for trace in self.fig.data:
            if "z" not in trace:
                trace.showlegend = bool(trace.showlegend)
                self.bounds.append(None)
                continue
            trace.showlegend = False
            coords = [np.asarray(trace[key]) for key in "xyz"]
            self.bounds.append([[a.min(), a.max()] for a in coords])
        self.fig.update_scenes(aspectmode="manual", aspectratio=dict(x=1.48, y=1.48, z=1.48))
        return super().build(active)

    def limits(self, mask):
        box = np.array([b for b, on in zip(self.bounds, mask)
                        if b is not None and (on or self.shared_range)])
        low, high = box[:, :, 0].min(axis=0), box[:, :, 1].max(axis=0)
        half = 0.56 * np.max(high - low)
        return {f"scene.{key}axis.range": [mid - half, mid + half]
                for key, mid in zip("xyz", (low + high) / 2)}

    def patch(self, points, step=8):
        """격자선은 매개화 방향을 보여 준다."""
        self.surface(points, opacity=0.86)
        for family in (points, points.swapaxes(0, 1)):
            for line in family[::step]:
                self.curve(line, color=ACCENT, width=style.AUXILIARY_WIDTH)

    def quadratic(self, a, b):
        u, v = grid(n=49)
        self.patch(graph(u, v, a, b))
        t = np.linspace(-1, 1, 101)
        self.curve(graph(t, 0, a, b), color=RED, width=6)
        self.curve(graph(0, t, a, b), color=BLUE, width=6)
