"""Checkpoint 3: Metrics 共通仕様・意味制約・拡張性のテスト。"""

from __future__ import annotations

import pytest

from qudas import metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import compare_experiments, solve
from qudas.metrics import (
    MetricDirection,
    MetricSpec,
    evaluate_metrics,
    get_metric,
    register_metric,
    unregister_metric,
    validate_metric_comparison,
)
from qudas.problem import MaxCutProblem, TSPProblem
from qudas.result import (
    QdComparisonResult,
    QdExperimentResult,
    ResourceInfo,
    TimingBreakdown,
)


def test_required_builtin_metrics_exposed_as_typed_specs():
    required = [
        metrics.problem_objective,
        metrics.total_time,
        metrics.feasibility,
        metrics.minimized_energy,
        metrics.num_qubits,
        metrics.gate_count,
        metrics.circuit_depth,
        metrics.shots,
    ]
    for m in required:
        assert isinstance(m, MetricSpec)
        assert get_metric(m.metric_id) is m


def test_problem_objective_and_minimized_energy_are_distinct():
    problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    res = solve(problem, DimodExact())

    # MaxCut の最適カット値は +2.0、QUBO 最小化エネルギーは -2.0
    assert metrics.problem_objective.extract(res) == 2.0
    assert metrics.minimized_energy.extract(res) == -2.0
    assert metrics.problem_objective.effective_direction("maximize") == "maximize"
    assert metrics.minimized_energy.effective_direction("maximize") == "minimize"


def test_missing_metrics_never_coerced_to_zero():
    problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    res_classical = solve(problem, ClassicalExact())

    # 古典解にはゲート資源・QPU 時間・最小化エネルギーが存在しない -> None のまま
    assert metrics.num_qubits.extract(res_classical) is None
    assert metrics.gate_count.extract(res_classical) is None
    assert metrics.circuit_depth.extract(res_classical) is None
    assert metrics.shots.extract(res_classical) is None
    assert metrics.qpu_time.extract(res_classical) is None
    assert metrics.minimized_energy.extract(res_classical) is None
    # total_time は計測されている
    assert metrics.total_time.extract(res_classical) is not None
    assert metrics.total_time.extract(res_classical) >= 0.0


def test_total_time_and_qpu_time_are_separate():
    res = QdExperimentResult(
        problem_objective=2.0,
        timing=TimingBreakdown(total_s=1.25, qpu_s=None),
        backend="qiskit_aer",
        algorithm="qaoa.qiskit",
    )
    assert metrics.total_time.extract(res) == 1.25
    assert metrics.qpu_time.extract(res) is None


def test_maximize_vs_minimize_sense_ranking():
    # 最大化問題 (MaxCut): 大きい方が best
    r_low = QdExperimentResult(
        algorithm="alg_low",
        problem_objective=1.0,
        sense="maximize",
        timing=TimingBreakdown(total_s=0.1),
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp1"},
    )
    r_high = QdExperimentResult(
        algorithm="alg_high",
        problem_objective=3.0,
        sense="maximize",
        timing=TimingBreakdown(total_s=0.2),
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp1"},
    )
    comp_max = QdComparisonResult([r_low, r_high])
    assert comp_max.best(metrics.problem_objective).algorithm == "alg_high"
    # total_time は常に小さい方が best
    assert comp_max.best(metrics.total_time).algorithm == "alg_low"

    # 最小化問題 (TSP): 小さい方が best
    t_long = QdExperimentResult(
        algorithm="tsp_long",
        problem_objective=10.0,
        sense="minimize",
        provenance={"problem_id": "tsp", "problem_fingerprint": "fp2"},
    )
    t_short = QdExperimentResult(
        algorithm="tsp_short",
        problem_objective=4.0,
        sense="minimize",
        provenance={"problem_id": "tsp", "problem_fingerprint": "fp2"},
    )
    comp_min = QdComparisonResult([t_long, t_short])
    assert comp_min.best(metrics.problem_objective).algorithm == "tsp_short"


def test_cross_paradigm_gate_metric_warns_and_marks_inapplicable():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    pytest.importorskip("qiskit_aer")
    comp = compare_experiments(
        p,
        algorithms=[
            ClassicalExact(),
            DimodExact(),
            QAOA(p=1, shots=64, opt_steps=2, seed=1),
        ],
    )
    report = comp.compare_metric(metrics.num_qubits)
    assert report["validation"]["warnings"]
    by_alg = {e["algorithm"]: e for e in report["entries"]}
    assert by_alg["classical.exact"]["applicable"] is False
    assert by_alg["classical.exact"]["value"] is None
    assert by_alg["annealing.dimod_exact"]["applicable"] is False
    assert by_alg["annealing.dimod_exact"]["value"] is None
    assert by_alg["qaoa.qiskit"]["applicable"] is True
    assert by_alg["qaoa.qiskit"]["value"] == 3


def test_comparison_detects_mismatched_problems_and_mixed_senses():
    mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    tsp = TSPProblem([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    r_mc = solve(mc, ClassicalExact())
    r_tsp = solve(tsp, ClassicalExact())

    validation = validate_metric_comparison([r_mc, r_tsp], metrics.problem_objective)
    assert validation["valid"] is False
    assert validation["comparable"] is False
    assert any("sense" in e.lower() for e in validation["errors"])
    assert any("problem" in e.lower() for e in validation["errors"])

    # 同じ MaxCut でも異なるインスタンスなら fingerprint 不一致を検出
    mc2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3)])
    r_mc2 = solve(mc2, ClassicalExact())
    val2 = validate_metric_comparison([r_mc, r_mc2], metrics.problem_objective)
    assert val2["valid"] is False
    assert any("problem_fingerprint" in e for e in val2["errors"])


def test_error_result_handling_in_metrics_and_comparison():
    r_ok = QdExperimentResult(
        algorithm="classical.exact",
        problem_objective=2.0,
        feasibility=True,
        timing=TimingBreakdown(total_s=0.01),
        sense="maximize",
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp"},
    )
    r_err = QdExperimentResult(
        status="error",
        message="backend unavailable",
        algorithm="qaoa.qiskit",
        sense="maximize",
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp"},
    )
    assert metrics.problem_objective.extract(r_err) is None
    assert metrics.feasibility.extract(r_err) is None

    comp = QdComparisonResult([r_err, r_ok])
    assert comp.best(metrics.problem_objective).algorithm == "classical.exact"
    report = comp.compare_metric(metrics.problem_objective)
    assert report["valid_count"] == 1
    assert report["missing_or_error_count"] == 1
    assert report["ranked"][0]["algorithm"] == "classical.exact"
    assert report["ranked"][1]["status"] == "error"


def test_custom_metric_registration_and_evaluation():
    custom = MetricSpec(
        metric_id="custom.obj_per_sec",
        display_name="Objective per Second",
        description="problem_objective / total_time",
        value_type="float",
        unit="1/s",
        direction=MetricDirection.MAXIMIZE,
        extractor=lambda r: (
            r.problem_objective / r.timing.total_s
            if r.problem_objective is not None
            and r.timing.total_s is not None
            and r.timing.total_s > 0
            else None
        ),
    )
    register_metric(custom, overwrite=True)
    try:
        res = QdExperimentResult(
            problem_objective=4.0,
            timing=TimingBreakdown(total_s=2.0),
        )
        vals = evaluate_metrics(res, [metrics.problem_objective, "custom.obj_per_sec"])
        assert vals["problem_objective"] == 4.0
        assert vals["custom.obj_per_sec"] == pytest.approx(2.0)
    finally:
        unregister_metric("custom.obj_per_sec")
