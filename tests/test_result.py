"""共通 Result と catalog API。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from qudas.api import solve, catalog
from qudas.problem import MaxCutProblem
from qudas.result import QdExperimentResult


class TestResult(unittest.TestCase):
    def test_result_roundtrip(self):
        p = MaxCutProblem.from_edge_list([(0, 1)])
        r = solve(p, "classical.exact")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            r.save(path)
            loaded = QdExperimentResult.load(path)
        self.assertEqual(loaded.problem_objective, r.problem_objective)

    def test_catalog(self):
        c = catalog()
        self.assertIn("problems", c)
        self.assertIn("algorithms", c)


if __name__ == "__main__":
    unittest.main()
