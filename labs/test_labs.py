"""python -m unittest labs.test_labs"""
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import unittest

import numpy as np
from numpy.testing import assert_allclose
import plotly.graph_objects as go
import sympy as sp

import dg


class Lessons(unittest.TestCase):
    def check_formulas(self, fig):
        self.assertTrue(fig._dg_steps)
        self.assertTrue(any("<math" in formula for _, formula, _ in fig._dg_steps))

    def test_practice_templates(self):
        for chapter in range(1, 7):
            with self.subTest(chapter=chapter):
                fig = import_module(f"labs.practice{chapter}").build()
                self.check_formulas(fig)
                self.assertTrue(go.Figure(fig.to_plotly_json()).data)

    def test_all_sections(self):
        for chapter, count in enumerate((5, 5, 2, 8, 7, 4), 1):
            for i in range(1, count+1):
                name = f"labs.ch{chapter}_{i}"
                with self.subTest(name=name), redirect_stdout(StringIO()):
                    fig = import_module(name).build()
                    self.check_formulas(fig)
                    self.assertTrue(go.Figure(fig.to_plotly_json()).data)
                    for trace in fig.data:
                        for axis in "xyz":
                            self.assertTrue(np.isfinite(getattr(trace, axis)).all())

    def test_vectors(self):
        assert_allclose(dg.projection([1, 2, 3], [0, 2, 0]), [0, 2, 0])
        self.assertEqual(dg.wedge([1, 2], [3, 4]), -2)
        self.assertAlmostEqual(dg.exterior_derivative(lambda u, v: (-v, u), (0, 1)), 2)

    def test_curves(self):
        c = dg.curve(lambda t: (np.cos(t), -np.sin(t)), (0, 2*np.pi))
        assert_allclose([c.turning_number(), c.length(), c.total_curvature()],
                        [-1, 2*np.pi, 2*np.pi], atol=2e-6)
        helix = dg.natural_curve(lambda s: 1, lambda s: .4, (0, 5))
        assert_allclose(helix.frame(3)[3:], [1, .4], atol=1e-5)
        line = dg.curve(lambda t: (t, 0), (0, 1))
        self.assertEqual(line.curvature(0), 0)
        with self.assertRaises(ValueError):
            line.frame(0)

    def test_saddle(self):
        s = dg.surface(lambda u, v: (u, v, (u*u-v*v)/2))
        p = (.5, .3)
        d = np.array([1, 2])
        I, II = s.fundamental_forms(p)
        T = s.tangent_vector(p, d)
        self.assertAlmostEqual(T @ T, d @ I @ d)
        assert_allclose(I @ s.shape_operator(p), II, atol=1e-7)
        E = s.principal_directions(p)
        assert_allclose(E @ E.T, np.eye(2), atol=1e-7)
        assert_allclose(s.geodesic((0, 0), (1, 1))[-1], [1, 1, 0], atol=1e-6)

    def test_sphere(self):
        s = dg.surface(dg.sphere, (0, 2*np.pi), (-np.pi/2, np.pi/2))
        with self.assertRaises(ValueError):
            s.normal((0, np.pi/2))
        p = (.2, .4)
        assert_allclose(s.principal_curvatures(p), [-1, -1], atol=1e-6)
        assert_allclose(s.integrate(s.gaussian_curvature), 4*np.pi, atol=1e-5)
        assert_allclose(s.geodesic_curvature(lambda t: (t, .4), 0), np.tan(.4), atol=1e-6)
        value = dg.exterior_derivative(lambda u, v: s.connection_form((u, v)), p)
        assert_allclose(value, -np.cos(.4), atol=1e-5)

    def test_torus(self):
        s = dg.surface(dg.torus, (0, 2*np.pi), (0, 2*np.pi))
        self.assertLess(abs(s.integrate(s.gaussian_curvature)), 1e-5)

    def test_symbolic_curve(self):
        t = dg.t
        c = dg.symbolic_curve((sp.cos(t), sp.sin(t), t), (-2, 2))
        self.assertEqual(c.jet[0], sp.Matrix([-sp.sin(t), sp.cos(t), 1]))
        assert_allclose(c.frame(.7)[3:], [.5, .5], atol=1e-12)
        c.steps(0)
        self.assertIn("성분별 미분 과정", c.fig._dg_steps[1][1])
        straight = dg.symbolic_curve((t, 0, 0), (-1, 1)).steps(0)
        self.assertIn("열률은 정의되지 않습니다", straight.fig._dg_steps[-1][0])

    def test_symbolic_surface(self):
        u, v = dg.u, dg.v
        for sign in (-1, 1):
            s = dg.symbolic_surface((u, v, (u**2+sign*v**2)/2))
            self.assertEqual(s.xv, sp.Matrix([0, 1, sign*v]))
            self.assertEqual(s.K.subs({u: 0, v: 0}), sign)
            self.assertEqual(s.H.subs({u: 0, v: 0}), (1+sign)//2)
            assert_allclose(s.tangent_vector((.5, .5), (1, 1)), [1, 1, (1+sign)/2])
            assert_allclose(s.fig.data[0].z[-1][-1], (1+sign)/2)
        with self.assertRaises(ValueError):
            dg.symbolic_surface((u, v, dg.t))

    def test_symbolic_report(self):
        from dg.report import page
        u, v = dg.u, dg.v
        s = dg.symbolic_surface((u, v, 0)).steps((0, 0))
        html = page(s.fig, "결과 <1>", "직접 해 보기")
        for marker in ("<math", "Plotly.newPlot", "결과 &lt;1&gt;", "성분별 미분 과정"):
            self.assertIn(marker, html)
