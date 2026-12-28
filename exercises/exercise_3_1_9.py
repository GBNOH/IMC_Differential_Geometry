"""연습문제 3.1.9 · 극곡선과 내고리"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import RED, plane
from modules.figure_plotly import ACCENT, TAU, run

TITLE = "3.1.9  ·  극곡선과 내고리"
AMPLITUDE = 2
N = 721


def beta(theta, amplitude=None):
    r = 1 - (AMPLITUDE if amplitude is None else amplitude) * np.sin(theta)
    return r * np.cos(theta), r * np.sin(theta)


def build_figure():
    if AMPLITUDE <= 1 or N < 25:
        raise ValueError("내고리를 유지하려면 AMPLITUDE > 1, N ≥ 25로 설정하세요.")
    t = np.linspace(0, TAU, N)
    x, y = beta(t)
    fig = plane(TITLE, "θ를 늘려 보자. r이 음수가 되면 점은 어느 방향에 찍히는가?",
                (x.min() - 0.45, x.max() + 0.45), (y.min() - 0.45, y.max() + 0.8))
    fig.update_layout(margin_b=145)
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color="#c7d6dc", width=2))
    steps = []
    for i in np.linspace(0, N - 1, 25, dtype=int):
        label = f"{t[i]/np.pi:.2f}π"
        args = dict(x=[x[:i+1].tolist(), [0, x[i]]], y=[y[:i+1].tolist(), [0, y[i]]])
        steps.append(dict(method="restyle", label=label, args=[args, [1, 2]]))
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=ACCENT, width=4))
    fig.add_scatter(x=[0, x[-1]], y=[0, y[-1]], mode="lines+markers",
                    line=dict(color=RED, dash="dot"))
    fig.update_layout(sliders=[dict(steps=steps, active=24, y=-0.13,
                                    currentvalue=dict(prefix=f"r = 1 − {AMPLITUDE} sin θ    ·    θ = "))])
    return fig


if __name__ == "__main__":
    run(build_figure, "3.1.9")
