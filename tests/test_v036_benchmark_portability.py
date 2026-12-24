"""Phase C (v0.3.6): 環境互換性・統計 Benchmark 信頼性・サイズ依存性・価値計測の検証。"""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from qudas import metrics
from qudas.algorithm.base import AlgorithmSpec
from qudas.algorithm.registry import register_algorithm
from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
from qudas.api import benchmark, compare_experiments, solve
from qudas.application import TSPRouteOptimizationAdapter
from qudas.metrics import compute_optimality_gap, validate_metric_comparison
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import QdComparisonResult, QdExperimentResult, TimingBreakdown


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_c1_python_38_ast_compatibility_across_qudas():
    root = Path(__file__).resolve().parents[1] / "qudas"
    issues = []
    py39_attrs = {"removeprefix", "removesuffix", "cache", "bit_count"}
    py310_plus_typing = {
        "ParamSpec",
        "TypeAlias",
        "Concatenate",
        "TypeGuard",
        "Self",
        "LiteralString",
        "Never",
    }

    for path in sorted(root.rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        has_future = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in ast.walk(tree)
        )
        for node in ast.walk(tree):
            if type(node).__name__ == "Match":
                issues.append((str(path), node.lineno, "match statement"))
            if isinstance(node, ast.Attribute) and node.attr in py39_attrs:
                issues.append((str(path), node.lineno, f".{node.attr}"))
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                for alias in node.names:
                    if alias.name in py310_plus_typing:
                        issues.append((str(path), node.lineno, f"typing.{alias.name}"))
            if not has_future and isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                anns = [
                    a.annotation
                    for a in (
                        node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    )
                    if a.annotation
                ]
                if node.returns:
                    anns.append(node.returns)
                for ann in anns:
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                            issues.append(
                                (str(path), sub.lineno, "PEP604 without future")
                            )
    assert issues == []


def test_c1_core_only_execution_with_optional_sdks_blocked():
    blocked = {
        "qiskit",
        "qiskit_aer",
        "dimod",
        "neal",
        "dwave",
        "amplify",
        "pyqubo",
        "pulp",
        "pandas",
        "networkx",
        "sympy",
        "scipy",
        "sklearn",
        "torch",
    }

    class _BlockOptional:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in blocked:
                raise ImportError(f"Blocked optional dependency in test: {fullname}")

    # すでに import 済みのモジュールを一時隠蔽して遅延 import 経路を確認する
    saved_modules = {
        k: sys.modules.pop(k)
        for k in list(sys.modules.keys())
        if k.split(".")[0] in blocked
    }
    blocker = _BlockOptional()
    sys.meta_path.insert(0, blocker)
    try:
        p = MaxCutProblem.from_edge_list([(0, 1, 2.0), (1, 2, 1.0), (2, 0, 1.5)])
        r_cls = solve(p, ClassicalExact())
        assert r_cls.status == "ok"
        assert r_cls.problem_objective == pytest.approx(3.5)

        r_sa = solve(p, SimulatedAnnealing())
        assert r_sa.status == "error"

        comp = compare_experiments(
            p, algorithms=[ClassicalExact(), SimulatedAnnealing()]
        )
        assert comp.best("problem_objective").algorithm == "classical.exact"

        tsp_ad = TSPRouteOptimizationAdapter()
        tsp_out = tsp_ad.execute(
            {"cities": ["A", "B", "C"], "distances": [[0, 1, 2], [1, 0, 3], [2, 3, 0]]},
            ClassicalExact(),
        )
        assert tsp_out["feasibility"] is True

        from qudas.exchange import import_openqasm

        ir3, rep3 = import_openqasm(
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;",
            version=3,
        )
        assert ir3.num_qubits == 2 and len(ir3.gates) == 4 and rep3.success
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved_modules)


def test_c1_amplify_and_qiskit_coexist_in_supported_range():
    pytest.importorskip("amplify")
    pytest.importorskip("qiskit")
    import amplify
    import qiskit

    assert amplify.__version__
    assert qiskit.__version__


def test_c3_nan_environment_constraints_and_duplicate_seed_warnings():
    fp = "c3_fp_01"
    r_ok1 = QdExperimentResult(
        algorithm="annealing.simulated_annealing",
        backend="neal",
        problem_objective=4.0,
        feasibility=True,
        random_seed=7,
        timing=TimingBreakdown(total_s=0.01),
        sense="maximize",
        provenance={
            "problem_id": "maxcut",
            "problem_fingerprint": fp,
            "constraints_enforced": True,
            "environment": {
                "python_version": "3.10.13",
                "qudas_version": "0.3.6",
                "platform": "Darwin",
            },
        },
    )
    r_ok2 = QdExperimentResult(
        algorithm="annealing.simulated_annealing",
        backend="neal",
        problem_objective=3.0,
        feasibility=True,
        random_seed=7,  # 重複 seed
        timing=TimingBreakdown(total_s=0.02),
        sense="maximize",
        provenance={
            "problem_id": "maxcut",
            "problem_fingerprint": fp,
            "constraints_enforced": False,  # 制約混在
            "environment": {
                "python_version": "3.12.11",
                "qudas_version": "0.3.6",
                "platform": "Linux",
            },
        },
    )
    r_nan = QdExperimentResult(
        algorithm="annealing.simulated_annealing",
        backend="neal",
        problem_objective=float("nan"),
        feasibility=False,
        random_seed=8,
        timing=TimingBreakdown(total_s=0.03),
        sense="maximize",
        provenance={
            "problem_id": "maxcut",
            "problem_fingerprint": fp,
            "constraints_enforced": True,
            "environment": {
                "python_version": "3.10.13",
                "qudas_version": "0.3.6",
                "platform": "Darwin",
            },
        },
    )

    val_check = validate_metric_comparison(
        [r_ok1, r_ok2, r_nan], metrics.problem_objective
    )
    assert val_check["valid"] is True
    assert any(
        "heterogeneous execution environments" in w for w in val_check["warnings"]
    )
    assert any("constrained" in w for w in val_check["warnings"])

    comp = QdComparisonResult([r_ok1, r_ok2, r_nan])
    ranked = comp.compare_metric("problem_objective")
    assert ranked["valid_count"] == 2
    assert ranked["missing_or_error_count"] == 1
    assert comp.best("problem_objective") is r_ok1

    summary = comp.summarize_by_algorithm("problem_objective")
    g = summary["groups"]["annealing.simulated_annealing"]
    assert g["valid_count"] == 2
    assert math.isfinite(g["mean"]) and g["mean"] == pytest.approx(3.5)
    assert g["execution_conditions"]["unique_seed_count"] == 2
    assert g["execution_conditions"]["environment_consistent"] is False
    assert any("duplicate random_seed" in n for n in summary["notes"])

    gap_nan = compute_optimality_gap(r_nan, reference_objective=4.0)
    assert gap_nan["absolute_gap"] is None
    assert gap_nan["relative_gap"] is None


def test_c3_benchmark_size_inference_for_knapsack_and_tsp_and_custom_seed():
    ks_list = [
        KnapsackProblem([10, 20], [1, 2], capacity=2),
        KnapsackProblem([10, 20, 30], [1, 2, 3], capacity=4),
    ]
    bm_ks = benchmark(
        ks_list,
        algorithms=[ClassicalExact(), SimulatedAnnealing(num_reads=8, num_sweeps=50)],
        seeds=[1, 2],
    )
    assert bm_ks.problem_sizes == [2, 3]
    sc_ks = bm_ks.scaling_summary()
    assert sc_ks["sizes"] == [2, 3]
    assert "notes" in sc_ks

    tsp_list = [
        TSPProblem([[0, 1, 2], [1, 0, 3], [2, 3, 0]]),
    ]
    bm_tsp = benchmark(tsp_list, algorithms=[ClassicalExact(), DimodExact()], seeds=[0])
    assert bm_tsp.problem_sizes == [3]

    # カスタム登録 Algorithm の seed 対応判定
    register_algorithm(
        AlgorithmSpec(
            algorithm_id="custom.seeded_v036",
            name="Custom Seeded v036",
            compatible_problems=("maxcut",),
            parameter_schema={
                "type": "object",
                "properties": {"seed": {"type": "integer"}},
            },
        )
    )
    from qudas.result.benchmark import _supports_seed

    assert _supports_seed("custom.seeded_v036") is True


def test_c2_and_c4_measurement_script_v036():
    pytest.importorskip("dimod")
    pytest.importorskip("neal")
    pytest.importorskip("qiskit_aer")
    ex_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "evaluation"
        / "benchmark_value_overhead.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_value_overhead", ex_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rep = mod.evaluate_enterprise_value_metrics_v036()
    em = rep["enterprise_metrics"]
    assert em["user_glue_loc_without_qudas"] > em["user_workflow_loc_with_qudas"]
    assert em["qudas_shared_library_loc_counted_explicitly"] > 0
    assert em["contract_early_error_count"] >= 6
    assert set(em["problems_unified_under_same_3layer_contract"]) == {
        "maxcut",
        "knapsack",
        "tsp",
    }

    recs = rep["size_scaling"]["records"]
    assert len(recs) >= 15
    for rec in recs:
        assert rec["status"] == "ok"
        assert rec["qudas_overhead_s"]["total_non_solver_s"] >= 0.0
        assert rec["peak_traced_kb"] > 0.0
        assert rec["model_json_bytes"] > 0
