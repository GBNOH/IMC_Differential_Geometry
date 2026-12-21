"""교재 그림용 Plotly 도구. 모든 좌표는 실제 기하 좌표이며 PDF를 삽입하지 않는다.

표면은 청록색, 구성선은 검정, 강조 곡선은 짙은 청록색으로 표시한다.
그림의 개념도에서 수식이 지정되지 않은 곡면은 각 builder에 명시한 모델을 쓴다.
"""
from pathlib import Path
import argparse

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TAU = 2 * np.pi
CYAN = "#83e5e5"
INK = "#202d35"
ACCENT = "#008d98"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("A zero vector has no unit direction.")
    return v / length


def sphere(u, v, r=1):
    """경도 u, 위도 v."""
    return xyz(r*np.cos(v)*np.cos(u), r*np.cos(v)*np.sin(u), r*np.sin(v))


def torus(u, v, R=2, r=.65):
    return xyz((R+r*np.cos(v))*np.cos(u),
               (R+r*np.cos(v))*np.sin(u), r*np.sin(v))


def graph(u, v, a=.25, b=.12):
    return xyz(u, v, a*u*u+b*v*v)


def normal_graph(u, v, a=.25, b=.12):
    return unit(xyz(-2*a*u, -2*b*v, np.ones_like(np.asarray(u))))


class Drawing:
    """동일한 길이 척도를 쓰는 하나 이상의 3차원 패널."""
    def __init__(self, title, panels=("",)):
        self.fig = make_subplots(rows=1, cols=len(panels),
                                 specs=[[{"type": "scene"} for _ in panels]],
                                 subplot_titles=panels, horizontal_spacing=.025)
        self.fig.update_layout(title=dict(text=title, x=.5, xanchor="center"),
                               template="plotly_white", showlegend=False,
                               width=max(950, 480*len(panels)), height=700,
                               margin=dict(l=15, r=15, t=90, b=30),
                               font=dict(family="Arial, sans-serif", size=15))
        for i in range(len(panels)):
            self.fig.update_scenes(
                xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                aspectmode="data", camera=dict(projection=dict(type="orthographic"),
                eye=dict(x=1.6, y=-2.1, z=1.45)), row=1, col=i+1)

    def add(self, trace, panel=1):
        self.fig.add_trace(trace, row=1, col=panel)

    def surface(self, p, panel=1, opacity=.82, color=CYAN, values=None, colorscale=None):
        p = np.asarray(p)
        limit = None if values is None else float(np.max(np.abs(values)))
        self.add(go.Surface(x=p[..., 0], y=p[..., 1], z=p[..., 2],
            surfacecolor=np.zeros(p.shape[:-1]) if values is None else values,
            cmin=None if limit is None else -limit,
            cmax=limit,
            colorscale=colorscale or [[0, color], [1, color]], showscale=False,
            opacity=opacity, hoverinfo="skip", lighting=dict(ambient=.7, diffuse=.75,
            specular=.08, roughness=.85)), panel)

    def curve(self, p, panel=1, color=INK, width=3, dash=None, name=""):
        p = np.asarray(p, dtype=float)
        self.add(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines",
            line=dict(color=color, width=width, dash=dash or "solid"),
            name=name, hoverinfo="name" if name else "skip"), panel)

    def point(self, p, label="", panel=1, color=INK):
        p = np.asarray(p)
        self.add(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers+text",
            marker=dict(size=4, color=color), text=[label], textposition="top center",
            hoverinfo="skip"), panel)

    def text(self, p, label, panel=1):
        p = np.asarray(p)
        self.add(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="text",
                             text=[label], hoverinfo="skip"), panel)

    def arrow(self, p, v, label="", panel=1, color=INK):
        p, v = np.asarray(p, float), np.asarray(v, float)
        length = np.linalg.norm(v)
        if length < 1e-10:
            return
        self.curve([p, p+v], panel, color=color, width=4)
        self.add(go.Cone(x=[p[0]+v[0]], y=[p[1]+v[1]], z=[p[2]+v[2]],
            u=[v[0]/length], v=[v[1]/length], w=[v[2]/length], anchor="tip",
            sizemode="absolute", sizeref=min(.16, length*.2),
            colorscale=[[0, color], [1, color]], showscale=False, hoverinfo="skip"), panel)
        if label:
            # 장면의 주석은 3차원 화살촉을 따라가고 간격은 픽셀 단위로 유지된다.
            scene = self.fig.layout["scene" if panel == 1 else f"scene{panel}"]
            left = label in ("U", "xᵥ", "Δu x_u", "∇_v U") or label.startswith("xᵥ(")
            x, y, z = p + v
            scene.annotations += (dict(x=x, y=y, z=z, text=label, showarrow=False,
                                       xanchor="right" if left else "left",
                                       xshift=-7 if left else 7,
                                       yshift=12 if label.startswith(("xᵤ(", "xᵥ(")) else 0,
                                       font=dict(color=color)),)

    def axes(self, length=1.7, panel=1, labels=("x", "y", "z")):
        for v, label in zip(np.eye(3)*length, labels):
            if label:
                self.arrow(np.zeros(3), v, label, panel)

    def plane(self, origin=(0, 0, 0), e1=(1, 0, 0), e2=(0, 1, 0),
              size=1.4, panel=1, opacity=.25):
        u, v = grid((-size, size), (-size, size), 2)
        p = np.asarray(origin)+u[..., None]*np.asarray(e1)+v[..., None]*np.asarray(e2)
        self.surface(p, panel, opacity)
        self.boundary(p, panel)

    def boundary(self, p, panel=1, dash=None):
        for edge in [p[0], p[-1], p[:, 0], p[:, -1]]:
            self.curve(edge, panel, width=2, dash=dash)

    def fit(self, panel=1, padding=1.25):
        """좁은 패널에서도 잘리지 않게 같은 길이 척도의 정육면체 범위를 사용."""
        scene = "scene" if panel == 1 else f"scene{panel}"
        points = []
        for trace in self.fig.data:
            if trace.scene == scene:
                points.append(np.c_[np.asarray(trace.x).ravel(),
                    np.asarray(trace.y).ravel(), np.asarray(trace.z).ravel()])
        p = np.vstack(points).astype(float)
        low, high = p.min(axis=0), p.max(axis=0)
        center = (low+high)/2
        half = np.max(high-low)*padding/2
        self.fig.update_scenes(aspectmode="cube",
            xaxis_range=[center[0]-half,center[0]+half],
            yaxis_range=[center[1]-half,center[1]+half],
            zaxis_range=[center[2]-half,center[2]+half], row=1,col=panel)

    def mesh(self, f, u_range, v_range, panel=1, n=7):
        """매개변수 방정식으로 계산한 곡면 위의 격자선."""
        t = np.linspace(*u_range, 140)
        s = np.linspace(*v_range, 140)
        for u in np.linspace(*u_range, n):
            self.curve(f(np.full_like(s, u), s), panel, width=1)
        for v in np.linspace(*v_range, n):
            self.curve(f(t, np.full_like(t, v)), panel, width=1)


def run(builder, figure_id):
    parser = argparse.ArgumentParser(description=builder.__doc__)
    parser.add_argument("--html", type=Path, help="대화형 HTML 저장 (브라우저를 열지 않음)")
    parser.add_argument("--png", type=Path, help="PNG 저장 (선택 의존성 kaleido 필요)")
    parser.add_argument("--no-show", action="store_true", help="그림을 만들고 유효성만 검사")
    args = parser.parse_args()
    fig = builder()
    # Plotly 스키마 검증. 파일 출력은 사용자가 요청한 경우에만 수행한다.
    go.Figure(fig.to_plotly_json(), skip_invalid=False)
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(args.html), include_plotlyjs=True)
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(args.png), scale=2)
    if not (args.html or args.png or args.no_show):
        fig.show()
    print(f"그림 {figure_id}: {len(fig.data)} traces")
