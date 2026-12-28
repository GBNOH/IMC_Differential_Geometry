"""5.7 구조방정식"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "5.7 · 구조방정식"


def build():
    """위도를 바꿔 dω₁₂ = -K dA의 두 계수를 비교하세요."""
    X = (sp.cos(u)*sp.cos(v), sp.sin(u)*sp.cos(v), sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (-np.pi/2, np.pi/2), TITLE)
    p = (1, .4)
    s.coordinate_curve(p, "u")
    s.normal_vector(p)
    def omega(u, v):
        return s.connection_form((u, v))

    area = np.linalg.norm(np.cross(*s.basis(p)))
    print("dω₁₂, -K dA", dg.exterior_derivative(omega, p), -s.gaussian_curvature(p)*area)

    s.steps(p)

    # <∂ᵢ e₁,e₂> = <∂ᵢ Xᵤ, N × Xᵤ> / ‖Xᵤ‖²
    dual = s.area_vector.cross(s.xu)
    denom = s.forms[0][0, 0]*sp.sqrt(s.area2)
    P, Q = [sp.trigsimp(w.dot(dual)/denom) for w in s.second[:2]]
    dg.explain(s, [("접속형식의 계수 (P,Q)", sp.Matrix([P, Q])),
                   ("dω₁₂ · ∂Q/∂u − ∂P/∂v", Q.diff(u)-P.diff(v)),
                   ("−K dA의 계수", -s.K*sp.sqrt(s.area2))], dict(zip((u, v), p)))

    # 직접 해 보기: 위도를 바꿔 dω₁₂ = -K dA의 두 계수를 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.7")
