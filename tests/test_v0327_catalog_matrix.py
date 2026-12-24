"""v0.3.27 Checkpoint B: Algorithm × Application × Framework 対応マトリクス検証。

`qudas.api.catalog()` のメタデータだけから対応関係を分類し、
分類が実行結果と矛盾しないことを小さな fixture で検証する。

分類規則（詳細: docs/architecture/algorithm-application-sdk-matrix-v0327.md）
---------------------------------------------------------------------------
- Supported                : Application.supported_algorithms ∋ Algorithm
                             かつ Algorithm.compatible_problems ∋ Application.problem_id
                             かつ supported_backends の共通部分が非空（双方宣言・無条件）
- Supported with Conditions: Application.opt_in_algorithms で明示的 opt-in 条件付き
- Partially Supported      : 片側のみの宣言、または双方宣言だが共通 backend が空
- Unsupported              : どちらも宣言なし（実行時は ContractViolationError で拒否されるべき）
- Not Tested               : Supported / Conditions / Partial と宣言されているが、
                             この Suite で未実行（SDK 欠如によるスキップ含む）

「Supported」は実行テスト済み (verification == "pass") でなければならない。
"""

from __future__ import annotations

import importlib.util
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import pytest

from qudas.algorithms import (
    ALGORITHM_CLASS_REGISTRY,
    AmplitudeAmplification,
    ClassicalExact,
    DimodExact,
    FMQA,
    IterativeAmplitudeEstimation,
    QAOA,
    QuantumKernel,
    SimulatedAnnealing,
    VQE,
)
from qudas.api import catalog as _live_catalog
from qudas.application import APPLICATION_ADAPTER_REGISTRY, get_application_adapter
from qudas.applications import (
    BinaryDesignOptimization,
    BooleanFeasibilitySearch,
    FeatureSelection,
    ProbabilityEstimation,
    QuantumKernelClassification,
    QuantumKernelClustering,
    VQEGroundState,
)
from qudas.core.contract import ContractViolationError

SUPPORTED = "Supported"
CONDITIONAL = "Supported with Conditions"
PARTIAL = "Partially Supported"
UNSUPPORTED = "Unsupported"
NOT_TESTED = "Not Tested"
ALL_STATUSES = (SUPPORTED, CONDITIONAL, PARTIAL, UNSUPPORTED, NOT_TESTED)

# backend 名 → 必要 Python モジュール（無ければ実行をスキップ）
BACKEND_MODULES: Dict[str, Tuple[str, ...]] = {
    "numpy_exact": (),
    "random_search": (),
    "dimod_exact": ("dimod",),
    "dwave_neal_sa": ("dimod", "neal"),
    "simulated_annealing": ("dimod", "neal"),
    "qiskit": ("qiskit", "qiskit_aer", "scipy"),
    "pennylane": ("pennylane", "scipy"),
}
# Application 固有の追加モジュール
APP_MODULES: Dict[str, Tuple[str, ...]] = {
    "classification.quantum_kernel": ("sklearn",),
    "clustering.quantum_kernel": ("sklearn",),
}


def _have(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


# ---------------------------------------------------------------------------
# マトリクス構築（catalog メタデータのみから分類）
# ---------------------------------------------------------------------------
def catalog() -> Dict[str, Any]:
    """qudas 同梱（built-in）の Algorithm / Application のみに限定した catalog。

    他テストがグローバル Registry へ登録するユーザー独自クラス（custom.*）は
    マトリクスの対象外とし、テスト実行順序に依存しないようにする。
    """
    cat = _live_catalog()
    out = dict(cat)
    out["algorithm_catalog"] = [
        a
        for a in cat["algorithm_catalog"]
        if ALGORITHM_CLASS_REGISTRY[a["algorithm_id"]].__module__.startswith("qudas.")
    ]
    out["application_catalog"] = [
        a
        for a in cat["application_catalog"]
        if APPLICATION_ADAPTER_REGISTRY[a["adapter_id"]].__module__.startswith("qudas.")
    ]
    return out


def build_matrix() -> List[Dict[str, Any]]:
    cat = catalog()
    algs = {a["algorithm_id"]: a for a in cat["algorithm_catalog"]}
    apps = {a["adapter_id"]: a for a in cat["application_catalog"]}

    rows: List[Dict[str, Any]] = []
    for aid, alg in sorted(algs.items()):
        for pid, app in sorted(apps.items()):
            compat = app["problem_id"] in alg["compatible_problems"]
            conditional_compat = app["problem_id"] in alg.get(
                "conditional_problems", []
            )
            declared = aid in app["supported_algorithms"]
            opt_in = any(str(e).split()[0] == aid for e in app["opt_in_algorithms"])
            backends = sorted(
                set(alg["supported_backends"]) & set(app["supported_backends"])
            )
            cond_text = (alg.get("support_conditions") or {}).get(app["problem_id"])

            notes: List[str] = []
            if declared and compat:
                declared_level = SUPPORTED if backends else PARTIAL
                if not backends:
                    notes.append("no common supported_backends")
            elif opt_in:
                declared_level = CONDITIONAL
                notes.append("opt-in only (see Application.opt_in_algorithms)")
                if cond_text:
                    notes.append(f"condition: {cond_text}")
                if not compat and not conditional_compat:
                    notes.append(
                        f"Algorithm.compatible_problems/conditional_problems omit "
                        f"{app['problem_id']!r} (catalog metadata gap)"
                    )
            elif declared != compat:
                declared_level = PARTIAL
                notes.append("declared on only one side")
            else:
                declared_level = UNSUPPORTED

            frameworks: List[Optional[str]] = backends if backends else [None]
            for fw in frameworks:
                rows.append(
                    {
                        "algorithm": aid,
                        "application": pid,
                        "framework": fw,
                        "declared": declared_level,
                        "notes": list(notes),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# 小さな fixture（Application 入力）と Algorithm ファクトリ
# ---------------------------------------------------------------------------
def _app_inputs() -> Dict[str, Callable[[], Dict[str, Any]]]:
    return {
        "maxcut.network_partition": lambda: {
            "nodes": ["a", "b", "c", "d"],
            "edges": [
                {"u": "a", "v": "b"},
                {"u": "b", "v": "c"},
                {"u": "c", "v": "d"},
                {"u": "d", "v": "a"},
            ],
        },
        "knapsack.resource_allocation": lambda: {
            "items": [
                {"name": "a", "value": 10, "weight": 2},
                {"name": "b", "value": 14, "weight": 3},
            ],
            "capacity": 3,
        },
        "tsp.route_optimization": lambda: {
            "cities": ["A", "B", "C"],
            "distances": [[0, 1, 3], [1, 0, 2], [3, 2, 0]],
        },
        "probability.risk_estimation": lambda: ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.78, "is_event": False},
                {"label": "fault", "probability": 0.22, "is_event": True},
            ],
            domain="failure_probability",
        ).app_input,
        "search.boolean_feasibility": lambda: BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
            name="matrix_cnf",
        ).app_input,
        "vqe.ground_state": lambda: VQEGroundState(
            pauli_terms={"Z": 0.6, "X": 0.8}
        ).app_input,
        "classification.quantum_kernel": lambda: QuantumKernelClassification(
            X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]],
            y_train=[0, 0, 1, 1],
            X_test=[[0.15, 0.18], [2.5, 2.45]],
            y_test=[0, 1],
        ).app_input,
        "clustering.quantum_kernel": lambda: QuantumKernelClustering(
            features=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]], n_clusters=2
        ).app_input,
        "fmqa.design_optimization": lambda: BinaryDesignOptimization(
            variables=["a", "b", "c"],
            evaluator_id="qudas.design.quadratic",
            evaluator_params={"linear": [-2.0, 1.0, -1.5], "constant": 0.5},
        ).app_input,
        "fmqa.feature_selection": lambda: FeatureSelection(
            features=[
                [0.1, 0.8, 0.2],
                [0.2, 0.7, 0.1],
                [0.9, 0.1, 0.8],
                [0.8, 0.2, 0.9],
                [0.3, 0.6, 0.2],
                [0.7, 0.2, 0.8],
            ],
            targets=[0.1, 0.2, 0.9, 0.8, 0.3, 0.7],
            evaluator_id="qudas.fs.ridge_mse",
        ).app_input,
    }


def _make_algorithm(aid: str, framework: Optional[str], app_id: str):
    if aid == "classical.exact":
        return ClassicalExact()
    if aid == "annealing.dimod_exact":
        return DimodExact()
    if aid == "annealing.simulated_annealing":
        return SimulatedAnnealing(num_reads=16, seed=1)
    if aid == "qaoa.qiskit":
        kw: Dict[str, Any] = {}
        if app_id != "maxcut.network_partition":
            kw["problem_scope"] = "general_qubo"  # opt-in 条件
        return QAOA(p=1, shots=64, opt_steps=2, seed=1, backend=framework, **kw)
    if aid == "qae.iterative":
        return IterativeAmplitudeEstimation(
            backend=framework, execution_mode="exact", epsilon=0.05, seed=3
        )
    if aid == "aa.grover":
        return AmplitudeAmplification(backend=framework, execution_mode="exact", seed=3)
    if aid == "vqe.qiskit":
        return VQE(
            backend=framework, ansatz="real_amplitudes", reps=1, max_iter=10, seed=5
        )
    if aid == "quantum_kernel.qiskit":
        return QuantumKernel(
            backend=framework,
            feature_map="angle_ry",
            reps=1,
            execution_mode="exact",
            seed=3,
        )
    if aid == "fmqa.hybrid":
        return FMQA(
            latent_dim=2, initial_samples=4, max_iterations=4, sampler=framework, seed=9
        )
    raise KeyError(aid)


def execute_row(row: Dict[str, Any]) -> str:
    """1 行を実行。'pass' / 'skipped_sdk' を返し、失敗は例外として伝播。"""
    app_id, aid, fw = row["application"], row["algorithm"], row["framework"]
    needed = tuple(BACKEND_MODULES.get(fw, ())) + APP_MODULES.get(app_id, ())
    if not _have(*needed):
        return "skipped_sdk"
    app_input = _app_inputs()[app_id]()
    adapter = get_application_adapter(app_id)
    out = adapter.execute(app_input, _make_algorithm(aid, fw, app_id))
    violations = adapter.validate_output(out, app_input=app_input)
    assert violations == [], f"{aid} x {app_id} x {fw}: {violations}"
    return "pass"


def _row_id(row: Dict[str, Any]) -> str:
    return f"{row['algorithm']}|{row['application']}|{row['framework']}"


MATRIX: List[Dict[str, Any]] = build_matrix()
EXECUTABLE = [r for r in MATRIX if r["declared"] != UNSUPPORTED]


@pytest.fixture(scope="module")
def executed() -> Dict[str, str]:
    """宣言済み行を 1 回ずつ実行し、行 ID → 'pass' | 'skipped_sdk' | 'fail:<msg>'。"""
    results: Dict[str, str] = {}
    for row in EXECUTABLE:
        try:
            results[_row_id(row)] = execute_row(row)
        except Exception as exc:  # noqa: BLE001
            results[_row_id(row)] = f"fail:{type(exc).__name__}: {exc}"[:300]
    return results


def final_status(row: Dict[str, Any], executed_map: Dict[str, str]) -> str:
    if row["declared"] == UNSUPPORTED:
        return UNSUPPORTED
    return row["declared"] if executed_map.get(_row_id(row)) == "pass" else NOT_TESTED


def matrix_summary(executed_map: Dict[str, str]) -> Dict[str, Any]:
    status_counts = Counter(final_status(r, executed_map) for r in MATRIX)
    return {
        "num_algorithms": len({r["algorithm"] for r in MATRIX}),
        "num_applications": len({r["application"] for r in MATRIX}),
        "num_rows": len(MATRIX),
        "by_status": {s: status_counts.get(s, 0) for s in ALL_STATUSES},
        "supported_pairs": sorted(
            {
                (r["algorithm"], r["application"])
                for r in MATRIX
                if r["declared"] == SUPPORTED
            }
        ),
        "conditional_pairs": sorted(
            {
                (r["algorithm"], r["application"])
                for r in MATRIX
                if r["declared"] == CONDITIONAL
            }
        ),
        "catalog_gaps": sorted(
            {
                (r["algorithm"], r["application"], n)
                for r in MATRIX
                for n in r["notes"]
                if "metadata gap" in n
            }
        ),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestMatrixConstruction:
    def test_matrix_is_built_from_catalog_and_non_empty(self):
        cat = catalog()
        n_alg = len(cat["algorithm_catalog"])
        n_app = len(cat["application_catalog"])
        assert (
            n_alg >= 9 and n_app >= 9
        ), "catalog must expose implemented algorithms/applications"
        pairs = {(r["algorithm"], r["application"]) for r in MATRIX}
        assert (
            len(pairs) == n_alg * n_app
        ), "every Algorithm x Application pair must be classified"
        assert all(
            r["declared"] in (SUPPORTED, CONDITIONAL, PARTIAL, UNSUPPORTED)
            for r in MATRIX
        )

    def test_known_classifications(self):
        """主要な既知ペアの分類が catalog 宣言どおりであること。"""
        by_pair = {}
        for r in MATRIX:
            by_pair.setdefault((r["algorithm"], r["application"]), r["declared"])
        assert by_pair[("classical.exact", "maxcut.network_partition")] == SUPPORTED
        assert (
            by_pair[("annealing.simulated_annealing", "tsp.route_optimization")]
            == SUPPORTED
        )
        assert by_pair[("qaoa.qiskit", "maxcut.network_partition")] == SUPPORTED
        assert by_pair[("qaoa.qiskit", "knapsack.resource_allocation")] == CONDITIONAL
        assert by_pair[("qaoa.qiskit", "tsp.route_optimization")] == CONDITIONAL
        assert by_pair[("qae.iterative", "probability.risk_estimation")] == SUPPORTED
        assert by_pair[("aa.grover", "search.boolean_feasibility")] == SUPPORTED
        assert by_pair[("fmqa.hybrid", "fmqa.feature_selection")] == SUPPORTED
        assert (
            by_pair[("classical.exact", "probability.risk_estimation")] == UNSUPPORTED
        )
        assert by_pair[("aa.grover", "knapsack.resource_allocation")] == UNSUPPORTED

    def test_frameworks_are_catalog_backend_intersections(self):
        cat = catalog()
        algs = {
            a["algorithm_id"]: set(a["supported_backends"])
            for a in cat["algorithm_catalog"]
        }
        apps = {
            a["adapter_id"]: set(a["supported_backends"])
            for a in cat["application_catalog"]
        }
        for r in MATRIX:
            if r["framework"] is not None:
                assert r["framework"] in algs[r["algorithm"]] & apps[r["application"]]


class TestCatalogHonesty:
    """カタログ宣言が未テスト／条件付き組合せを無条件サポートと主張しないこと。"""

    def test_supported_algorithms_are_mutually_declared(self):
        cat = catalog()
        algs = {a["algorithm_id"]: a for a in cat["algorithm_catalog"]}
        for app in cat["application_catalog"]:
            for aid in app["supported_algorithms"]:
                assert aid in algs, f"{app['adapter_id']} lists unknown algorithm {aid}"
                assert app["problem_id"] in algs[aid]["compatible_problems"], (
                    f"{app['adapter_id']} claims unconditional support for {aid} "
                    f"but Algorithm.compatible_problems={algs[aid]['compatible_problems']}"
                )

    def test_opt_in_algorithms_are_not_listed_as_unconditional(self):
        cat = catalog()
        for app in cat["application_catalog"]:
            opt_ids = {str(e).split()[0] for e in app["opt_in_algorithms"]}
            assert not (opt_ids & set(app["supported_algorithms"])), app["adapter_id"]
            for entry in app["opt_in_algorithms"]:
                assert (
                    "(" in entry
                ), f"opt-in entry must state its condition explicitly: {entry!r}"

    def test_default_algorithm_is_supported(self):
        for app in catalog()["application_catalog"]:
            assert app["default_algorithm"] in app["supported_algorithms"], app[
                "adapter_id"
            ]

    def test_every_supported_row_has_an_executable_fixture(self):
        """Supported を宣言する行は必ずテスト fixture が存在する（未テスト宣言の防止）。"""
        fixtures = _app_inputs()
        for r in EXECUTABLE:
            assert r["application"] in fixtures, f"no fixture for {r['application']}"
            if r["framework"] is not None:
                assert (
                    r["framework"] in BACKEND_MODULES
                ), f"unknown framework {r['framework']}"
            _make_algorithm_probe(r)

    def test_unimplemented_items_not_exposed_as_algorithms(self):
        cat = catalog()
        algo_ids = {a["algorithm_id"] for a in cat["algorithm_catalog"]}
        for item in cat["partial_or_unimplemented"]:
            assert item["implementation_status"] in ("partial", "unimplemented")
            assert item["id"] not in algo_ids

    def test_qaoa_conditional_problems_reconciled(self):
        """F-01: opt-in 先は conditional_problems + support_conditions で明示され、gap ではない。"""
        cat = catalog()
        qaoa = next(
            a for a in cat["algorithm_catalog"] if a["algorithm_id"] == "qaoa.qiskit"
        )
        assert "maxcut" in qaoa["compatible_problems"]
        assert "knapsack" not in qaoa["compatible_problems"]
        assert "tsp" not in qaoa["compatible_problems"]
        assert "knapsack" in qaoa["conditional_problems"]
        assert "tsp" in qaoa["conditional_problems"]
        assert "knapsack" in qaoa["support_conditions"]
        assert "tsp" in qaoa["support_conditions"]
        assert "problem_scope='general_qubo'" in qaoa["support_conditions"]["knapsack"]
        gaps = matrix_summary({})["catalog_gaps"]
        assert gaps == [], f"catalog gaps must be empty after F-01 fix, got {gaps}"

    def test_opt_in_targets_are_in_conditional_problems(self):
        """Application.opt_in の Problem は Algorithm.conditional_problems に含まれる。"""
        cat = catalog()
        algs = {a["algorithm_id"]: a for a in cat["algorithm_catalog"]}
        for app in cat["application_catalog"]:
            for entry in app["opt_in_algorithms"]:
                aid = str(entry).split()[0]
                assert aid in algs, f"unknown opt-in algorithm {aid}"
                assert app["problem_id"] in algs[aid]["conditional_problems"], (
                    f"{app['adapter_id']} opt-in {aid} for problem {app['problem_id']} "
                    f"but conditional_problems={algs[aid]['conditional_problems']}"
                )
                assert app["problem_id"] not in algs[aid]["compatible_problems"], (
                    f"opt-in problem {app['problem_id']} must not be unconditional "
                    f"compatible_problems for {aid}"
                )


def _make_algorithm_probe(row: Dict[str, Any]) -> None:
    """Algorithm ファクトリが各行を構築できること（SDK 実行はしない）。"""
    if row["framework"] is None:
        pytest.fail(f"declared row without framework: {_row_id(row)}")
    assert (
        _make_algorithm(row["algorithm"], row["framework"], row["application"])
        is not None
    )


class TestMatrixExecution:
    @pytest.mark.parametrize("row", EXECUTABLE, ids=_row_id)
    def test_declared_row_executes(self, row, executed):
        result = executed[_row_id(row)]
        if result == "skipped_sdk":
            pytest.skip(f"optional SDK missing for {_row_id(row)}")
        assert result == "pass", result

    def test_supported_rows_are_all_tested(self, executed):
        """無条件 Supported 行は必ず pass（未テスト・失敗は許さない。SDK 欠如のみ Not Tested）。"""
        for row in MATRIX:
            if row["declared"] != SUPPORTED:
                continue
            result = executed[_row_id(row)]
            assert not result.startswith("fail"), f"{_row_id(row)}: {result}"
            if result == "skipped_sdk":
                assert final_status(row, executed) == NOT_TESTED
            else:
                assert final_status(row, executed) == SUPPORTED

    def test_conditional_rows_execute_only_with_documented_condition(self, executed):
        """Conditions 行: 条件（problem_scope='general_qubo'）付きで成功し、無条件実行は拒否される。"""
        pytest.importorskip("pennylane")
        adapter = get_application_adapter("knapsack.resource_allocation")
        app_input = _app_inputs()["knapsack.resource_allocation"]()
        # 条件なし QAOA は ContractViolationError
        with pytest.raises(ContractViolationError):
            adapter.execute(
                app_input, QAOA(p=1, shots=32, opt_steps=1, seed=1, backend="pennylane")
            )
        for r in MATRIX:
            if r["declared"] == CONDITIONAL and executed[_row_id(r)] == "pass":
                assert final_status(r, executed) == CONDITIONAL

    def test_unsupported_pairs_rejected_with_contract_violation(self):
        """Unsupported ペアは黙って成功せず ContractViolationError で拒否される。"""
        checked = 0
        for r in MATRIX:
            if r["declared"] != UNSUPPORTED:
                continue
            app_id = r["application"]
            if not _have(*APP_MODULES.get(app_id, ())):
                continue
            aid = r["algorithm"]
            alg = ALGORITHM_CLASS_REGISTRY[aid]()
            app_input = _app_inputs()[app_id]()
            adapter = get_application_adapter(app_id)
            with pytest.raises(ContractViolationError):
                adapter.execute(app_input, alg)
            checked += 1
        assert checked > 20, "expected broad coverage of Unsupported pairs"

    def test_matrix_summary_dict(self, executed):
        summary = matrix_summary(executed)
        assert summary, "summary must be non-empty"
        assert summary["num_rows"] == len(MATRIX) > 0
        assert sum(summary["by_status"].values()) == len(MATRIX)
        assert set(summary["by_status"]) == set(ALL_STATUSES)
        assert summary["by_status"][SUPPORTED] > 0
        assert summary["by_status"][CONDITIONAL] > 0
        assert summary["by_status"][UNSUPPORTED] > 0
        # 実行失敗行が Supported として数えられていないこと
        assert not [k for k, v in executed.items() if v.startswith("fail")]
        assert ("classical.exact", "maxcut.network_partition") in summary[
            "supported_pairs"
        ]
