"""저장소 루트에서 python -m unittest exercises.test_exercises 로 실행한다."""

import unittest
from ast import literal_eval
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from exercises import exercise_3_1_9 as polar
from exercises import exercise_4_3_5 as level
from exercises import exercise_4_3_6 as quadric
from exercises import exercise_4_4_6 as ruled
from exercises import exercise_4_7_4 as spiral
from exercises import exercise_4_8_9 as gallery
from exercises import exercise_5_5_1 as revolution
from exercises.render_exercises import catalog, review_notes
from exercises import exercise_2_1_10 as arc_length
from exercises import exercise_4_2_4 as tangents
from exercises import exercise_4_4_6 as generators
from exercises import exercise_4_7_2 as indicatrix
from exercises import exercise_6_4_5 as triangle
from exercises import exercise_2_4_1 as curves
from exercises import exercise_4_6_1 as normal_curve
from exercises import exercise_5_1_7 as limits
from exercises import exercise_5_3_4 as orthogonal
from exercises import exercise_6_2_2 as saddle
from exercises import exercise_6_2_3 as integral
from exercises import exercise_6_3_2 as geodesic
from exercises import exercise_6_4_1 as topology
from exercises import exercise_6_4_6 as mesh
from modules.exercise_geometry import ellipsoid, frenet, sphere_circle


class ExerciseTests(unittest.TestCase):
    def test_student_changes(self):
        notes = review_notes()
        self.assertEqual(len(notes), 62)
        for module in catalog():
            key = module.TITLE.split()[0]
            with self.subTest(key=key):
                _, edit, _ = notes.pop(key)
                name, literal = edit.split(" = ")
                if literal.startswith("np.array("):
                    value = np.array(literal_eval(literal[9:-1]))
                else:
                    value = literal_eval(literal)
                self.assertFalse(np.array_equal(value, getattr(module, name)))
                with patch.object(module, name, value), np.errstate(invalid="raise", divide="raise"):
                    fig = module.build_figure()
                    fig.to_json(validate=True)
                    for trace in fig.data:
                        for axis in ("x", "y", "z", "u", "v", "w", "surfacecolor", "intensity"):
                            if axis in trace and trace[axis] is not None:
                                self.assertTrue(np.isfinite(trace[axis]).all(), axis)
        self.assertFalse(notes)

    def test_arc_inverse(self):
        t = np.linspace(-1.25, 1.25, 101)
        for case in (True, False):
            s = arc_length.arc(t, case)
            assert_allclose(arc_length.inverse(s, case), t, atol=1e-14)
        fig = arc_length.build_figure()
        for button in fig.layout.updatemenus[0].buttons:
            if "등호장" in button.label:
                values, = [tr.y for tr, on in zip(fig.data, button.args[0]["visible"])
                           if on and tr.type == "scatter"]
                assert_allclose(values, values[0], rtol=1e-12)
        self.assertEqual(fig.layout.yaxis2.range[0], 0)

    def test_restricted_domains(self):
        with self.assertRaises(ValueError):
            sphere_circle(0, 1)
        with self.assertRaises(ValueError):
            generators.through((2, 1, 0), 0, 1)
        with patch.object(tangents, "SPANS", (0, 1)), self.assertRaises(ValueError):
            tangents.build_figure()
        with self.assertRaises(ValueError):
            ellipsoid(0, 0, (0, 1, 1))

    def test_reference_values(self):
        assert_allclose(indicatrix.radius(np.array([0, np.pi/2]))**-2, [8, 2])
        for angle in np.deg2rad(triangle.ANGLES):
            points = np.array([[1, 0, 0], [np.cos(angle), np.sin(angle), 0], [0, 0, 1]])
            assert_allclose(triangle.excess(points), angle)
        for sign, direction in [(1, [0.6, 0.8, 1]), (-1, [1, 0, 1])]:
            line = generators.through((2, 1, 2), np.array([0, 1]), sign)
            assert_allclose(line[1]-line[0], direction, atol=1e-14)

    def test_catalog_and_controls(self):
        lines = Path(__file__).with_name("README.md").read_text(encoding="utf-8").splitlines()
        selected = {line.split("|")[1].strip() for line in lines if "| A |" in line}
        self.assertEqual(len(selected), 62)
        expected = {
            "1.4.9": 6, "1.5.1": 12, "1.5.3": 2, "1.5.5": 0, "2.1.12": 25,
            "3.1.9": 0, "4.2.5": 4, "4.2.6": 3, "4.3.5": 6, "4.3.6": 6,
            "4.4.6": 3, "4.5.10": 2, "4.5.11": 4, "4.7.4": 9, "4.8.9": 10,
            "5.5.1": 2,
        }
        for module in catalog():
            key = module.TITLE.split()[0]
            with self.subTest(key=key):
                selected.remove(key)
                fig = module.build_figure()
                fig.to_json(validate=True)
                for trace in fig.data:
                    for axis in "xyz":
                        if axis in trace and trace[axis] is not None:
                            self.assertTrue(np.isfinite(trace[axis]).all())
                count = expected.pop(key, None)
                if count is None:
                    count = len(fig.layout.updatemenus[0].buttons)
                    self.assertGreater(count, 1)
                if not count:
                    self.assertEqual(fig.layout.yaxis.scaleanchor, "x")
                    continue
                menu, = fig.layout.updatemenus
                self.assertEqual(len(menu.buttons), count)
                masks = []
                labels = set()
                for button in menu.buttons:
                    self.assertNotIn(button.label, labels)
                    labels.add(button.label)
                    style, layout = button.args
                    mask = style["visible"]
                    self.assertEqual(len(mask), len(fig.data))
                    self.assertTrue(any(mask))
                    if layout:
                        spans = [np.ptp(layout[f"scene.{a}axis.range"]) for a in "xyz"]
                        assert_allclose(spans, spans[0])
                        for tr, on in zip(fig.data, mask):
                            if on and "z" in tr:
                                for axis in "xyz":
                                    lo, hi = layout[f"scene.{axis}axis.range"]
                                    self.assertLessEqual(lo, np.min(tr[axis]))
                                    self.assertGreaterEqual(hi, np.max(tr[axis]))
                    else:
                        self.assertEqual(fig.layout.yaxis.scaleanchor, "x")
                    masks.append(mask)
                self.assertTrue(np.any(masks, axis=0).all())
                self.assertEqual(list(masks[menu.active]), [t.visible for t in fig.data])
        self.assertFalse(expected)
        self.assertFalse(selected)

    def test_frenet(self):
        for _, v, a, j in curves.derivatives(np.linspace(-1, 1, 101)):
            t, n, b, k, tau = frenet(v, a, j)
            assert_allclose(np.cross(t, n), b, atol=1e-12)
            assert_allclose(np.linalg.norm(n, axis=1), 1)
            self.assertTrue((k > 0).all() and np.isfinite(tau).all())

    def test_normal_curvature(self):
        k, n, kn = normal_curve.components(-1)
        assert_allclose(kn, 10/123)
        assert_allclose((k-kn*n) @ n, 0, atol=1e-12)
        angles = np.linspace(0, np.pi, 161)
        assert_allclose(orthogonal.curvature(angles) + orthogonal.curvature(angles+np.pi/2),
                        orthogonal.K1 + orthogonal.K2)

    def test_quotients(self):
        assert_allclose(limits.quotient(np.array([-1e-6, 1e-6]), 45), np.sqrt(0.5))
        assert_allclose(limits.quotient(np.zeros(2), 90), 0)

    def test_visible_disk_triangles(self):
        """화면의 삼각형을 헤론 공식으로 합산해 선택지의 넓이와 대조한다."""
        fig = saddle.build_figure()
        for button in fig.layout.updatemenus[0].buttons:
            with self.subTest(option=button.label):
                traces = [t for t, on in zip(fig.data, button.args[0]["visible"]) if on]
                mesh, = [t for t in traces if t.type == "mesh3d"]
                vertices = np.column_stack((mesh.x, mesh.y, mesh.z))
                faces = vertices[np.column_stack((mesh.i, mesh.j, mesh.k))]
                lengths = np.linalg.norm(faces - np.roll(faces, 1, axis=1), axis=2)
                half = lengths.sum(axis=1)/2
                areas = np.sqrt(half * np.prod(half[:, None] - lengths, axis=1))
                self.assertTrue(np.all(areas > 0))
                marker, = [t for t in traces if t.type == "scatter" and t.mode == "markers"]
                assert_allclose(areas.sum(), marker.y[0], rtol=1e-10)

    def test_area_and_integral(self):
        for c in saddle.RADII:
            exact = 2*np.pi*((1+c*c)**1.5-1)/3
            errors = [abs(saddle.area(saddle.disk(c, n))-exact) for n in saddle.STEPS]
            self.assertLess(errors[-1], errors[0]/10)
        for axes in integral.AXES:
            assert_allclose(integral.total(axes, 128), 4*np.pi, rtol=1e-4)
        _, k, h, _ = ellipsoid(0, 0, (2, 2, 2))
        assert_allclose([k, h], [0.25, 0.5])

    def test_geodesics(self):
        for t in geodesic.TIMES:
            _, b = geodesic.acceleration(t)
            assert_allclose(np.cross(b, [t, -t, 1]), 0, atol=1e-12)
        for h in (-0.5, 0, 0.8):
            p, t, n, r = sphere_circle(0, h)
            assert_allclose([p@n/r, np.cross(p, t)@n/r], [-1, h/r])

    def test_closed_mesh(self):
        for n in topology.DIVISIONS:
            v, e, f = topology.counts(n)
            self.assertEqual(v-e+f, 0)
        for n in mesh.STEPS:
            p, faces = mesh.mesh(n)
            x, y, z = p.T
            assert_allclose(x*x + y**4 + z**6, 1, atol=1e-12, rtol=0)
            pairs = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            _, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
            self.assertTrue((counts == 2).all())
            assert_allclose(mesh.deficits(p, faces).sum(), 4*np.pi, atol=1e-10)

    def test_polar(self):
        assert_allclose(polar.beta(np.array([np.pi/2, 3*np.pi/2])),
                        [[0, 0], [-1, -3]], atol=1e-12)
        steps = polar.build_figure().layout.sliders[0].steps
        self.assertEqual(len(steps[-1].args[0]["x"][0]), polar.N)

    def test_level(self):
        for c in level.VALUES:
            for surface in level.sheets(c):
                x, y, z = surface.T
                assert_allclose(x*y + z*(z-2), c, atol=1e-12)

    def test_quadrics(self):
        for i, (_, patches) in enumerate(quadric.quadrics()):
            for p in patches:
                x, y, z = p.T
                a, b, c = (x/quadric.A)**2, (y/quadric.B)**2, (z/quadric.C)**2
                residual = [a+b+c-1, a+b-c-1, a-b-c-1, a+b-z, a-b-z, a+b-c][i]
                assert_allclose(residual, 0, atol=1e-12)
                if i == 5:
                    self.assertTrue(np.all(c > 0))

    def test_rulings(self):
        for p in ruled.POINTS:
            for sign in (-1, 1):
                assert_allclose(ruled.through(p, p[2], sign), p, atol=1e-12)
                x, y, z = ruled.through(p, np.linspace(-2, 2, 21), sign).T
                assert_allclose(x*x + y*y - z*z, 1)

    def test_helicoid(self):
        x, y, z = spiral.helicoid(1.5, spiral.HEIGHTS).T
        assert_allclose(x*np.sin(z) - y*np.cos(z), 0, atol=1e-12)

    def test_curvatures(self):
        for name, p, h in gallery.surfaces():
            self.assertEqual(h.shape, p.shape[:2])
            if name[0] in "248":
                assert_allclose(h, 0)
        x = np.arange(-2, 3)
        assert_allclose(np.sign(revolution.curvature(x)), [-1, 0, 1, 0, -1])
        _, y, z = revolution.surface(x, 0.7).T
        assert_allclose(y*y + z*z, np.exp(-x*x))
