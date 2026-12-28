"""5.4 곡면 위의 특수곡선"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "5.4 · 곡면 위의 특수곡선"


def build():
    """초기속도를 (1,1)로 바꾸고 측지선이 직선이 되는지 확인하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p, d = (0, 0), (1, .4)
    s.tangent_vector(p, d, color="royalblue")
    points = s.geodesic(p, d, duration=1)
    print("출발점과 도착점", points[0], points[-1])

    s.steps(p)

    a, b = sp.symbols("a b", real=True)
    uu, uv, vv = s.second
    acc = a**2*uu + 2*a*b*uv + b**2*vv
    J = s.expr.jacobian((u, v))
    q2 = -s.forms[0].inv()*J.T*acc
    dg.explain(s, [("좌표속도 (a,b)에 의한 2계 항 C", acc),
                   ("좌표가속도 · −I⁻¹ Jᵀ C", q2),
                   ("위 가속도와 초기속도로 측지선 방정식을 수치 적분합니다.", None)],
               dict(zip((u, v, a, b), (*p, *d))))

    # 직접 해 보기: 초기속도를 (1,1)로 바꾸고 측지선이 직선이 되는지 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.4")
