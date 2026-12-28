"""본문 그림의 실행 규약 검사. 저장소 루트에서 python -m unittest modules.test_figures"""

import inspect
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import plotly.graph_objects as go
import pyvista as pv


class TextbookFigures(unittest.TestCase):
    def test_build_without_display(self):
        root = Path(__file__).resolve().parents[1]
        with (
            patch.object(pv.Plotter, "show", side_effect=AssertionError("unexpected show")),
            patch.object(go.Figure, "show", side_effect=AssertionError("unexpected show")),
        ):
            for chapter in ("ch1-3", "ch4-6"):
                for path in sorted((root / chapter).glob("figure_*.py")):
                    with self.subTest(figure=path.stem):
                        module = import_module(f"{chapter}.{path.stem}")
                        build = module.build_figure
                        params = inspect.signature(build).parameters
                        fig = build(off_screen=True) if "off_screen" in params else build()
                        if isinstance(fig, go.Figure):
                            self.assertTrue(fig.data)
                            fig.to_json(validate=True)
                        else:
                            self.assertIsInstance(fig, pv.Plotter)
                            self.assertIn("off_screen", params)
                            try:
                                self.assertTrue(fig.off_screen)
                                self.assertTrue(fig.actors)
                            finally:
                                fig.close()
