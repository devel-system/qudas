"""Checkpoint 4: 統計 Benchmark / Metrics / Visualization の検証。"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pytest

from qudas import metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import benchmark, solve
from qudas.metrics import compute_optimality_gap
from qudas.problem import MaxCutProblem
from qudas.result import (
    QdBenchmarkResult,
    QdComparisonResult,
    QdExperimentResult,
    ResourceInfo,
    TimingBreakdown,
    infer_convergence_guarantee,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_new_timing_and_resource_metrics_and_no_qpu_guessing():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    r_cls = solve(p, ClassicalExact())
    r_ann = solve(p, DimodExact())
    r_gate = solve(p, QAOA(p=1, shots=64, opt_steps=2, seed=1))

    assert metrics.num_variables.extract(r_cls) == 3
    assert metrics.classical_optimize_time.extract(r_cls) is not None
    assert metrics.qpu_time.extract(r_cls) is None

    assert metrics.anneal_time.extract(r_ann) is not None
    assert metrics.num_reads.extract(r_ann) >= 1
    assert metrics.qpu_time.extract(r_ann) is None  # 推測値を入れない

    # AerSimulator はシミュレータであり実機 QPU 時間を持たない -> qpu_s は None のまま
    assert metrics.qpu_time.extract(r_gate) is None
    assert metrics.num_qubits.extract(r_gate) == 3
    assert metrics.gate_count.extract(r_gate) > 0
    assert metrics.circuit_depth.extract(r_gate) > 0
    assert metrics.shots.extract(r_gate) == 64


def test_summarize_by_algorithm_stats_ci_and_error_isolation():
    fp = "same_problem_fp_001"
    results = [
        # Exact 1 trial -> std=None, ci_95=None, small_sample_warning=True
        QdExperimentResult(
            algorithm="classical.exact",
            backend="classical",
            problem_objective=4.0,
            feasibility=True,
            timing=TimingBreakdown(total_s=0.001),
            sense="maximize",
            provenance={"problem_id": "maxcut", "problem_fingerprint": fp},
        ),
        # QAOA 4 valid trials + 1 error trial
        QdExperimentResult(
            algorithm="qaoa.qiskit",
            backend="qiskit_aer",
            problem_objective=4.0,
            feasibility=True,
            random_seed=0,
            timing=TimingBreakdown(total_s=0.10),
            resources=ResourceInfo(
                num_qubits=4, gate_count=20, circuit_depth=8, shots=64
            ),
            sense="maximize",
            provenance={"problem_id": "maxcut", "problem_fingerprint": fp},
        ),
        QdExperimentResult(
            algorithm="qaoa.qiskit",
            backend="qiskit_aer",
            problem_objective=3.0,
            feasibility=True,
            random_seed=1,
            timing=TimingBreakdown(total_s=0.12),
            resources=ResourceInfo(
                num_qubits=4, gate_count=20, circuit_depth=8, shots=64
            ),
            sense="maximize",
            provenance={"problem_id": "maxcut", "problem_fingerprint": fp},
        ),
        QdExperimentResult(
            algorithm="qaoa.qiskit",
            backend="qiskit_aer",
            problem_objective=2.0,
            feasibility=True,
            random_seed=2,
            timing=TimingBreakdown(total_s=0.11),
            resources=ResourceInfo(
                num_qubits=4, gate_count=20, circuit_depth=8, shots=64
            ),
            sense="maximize",
            provenance={"problem_id": "maxcut", "problem_fingerprint": fp},
        ),
        QdExperimentResult(
            algorithm="qaoa.qiskit",
            backend="qiskit_aer",
            problem_objective=3.0,
            feasibility=False,
            random_seed=3,
            timing=TimingBreakdown(total_s=0.13),
            resources=ResourceInfo(
                num_qubits=4, gate_count=20, circuit_depth=8, shots=64
            ),
            sense="maximize",
            provenance={"problem_id": "maxcut", "problem_fingerprint": fp},
        ),
        QdExperimentResult(
            status="error",
            message="simulated error",
            algorithm="qaoa.qiskit",
            backend="qiskit_aer",
            random_seed=4,
            sense="maximize",
            provenance={"problem_id": "maxcut", "problem_fingerprint": fp},
        ),
    ]

    comp = QdComparisonResult(results)
    summary = comp.summarize_by_algorithm(
        "problem_objective", reference_algorithm="classical.exact"
    )
    groups = summary["groups"]

    g_exact = groups["classical.exact"]
    assert g_exact["convergence_guarantee"] == "exact_deterministic"
    assert g_exact["std"] is None
    assert g_exact["ci_95"] is None
    assert g_exact["small_sample_warning"] is True

    g_qaoa = groups["qaoa.qiskit"]
    assert g_qaoa["convergence_guarantee"] == "stochastic_variational_heuristic"
    assert g_qaoa["num_trials"] == 5
    assert g_qaoa["num_ok"] == 4
    assert g_qaoa["num_failed"] == 1
    assert g_qaoa["execution_success_rate"] == pytest.approx(0.8)
    # 3 out of 5 total trials were feasible
    assert g_qaoa["feasible_rate"] == pytest.approx(0.6)
    assert g_qaoa["feasible_rate_among_ok"] == pytest.approx(0.75)
    # mean/std exclude the error trial (never coerced to 0!)
    assert g_qaoa["mean"] == pytest.approx(3.0)
    assert g_qaoa["best"] == pytest.approx(4.0)
    assert g_qaoa["worst"] == pytest.approx(2.0)
    assert g_qaoa["std"] == pytest.approx(0.81649658, rel=1e-5)
    assert g_qaoa["ci_95"] is not None
    assert g_qaoa["ci_95"][0] < 3.0 < g_qaoa["ci_95"][1]
    assert g_qaoa["small_sample_warning"] is True  # valid_count=4 < 5
    assert g_qaoa["optimality_gap"]["mean"] == pytest.approx(1.0)
    assert g_qaoa["optimality_gap"]["best"] == pytest.approx(0.0)
    assert g_qaoa["optimality_gap"]["worst"] == pytest.approx(2.0)

    # 収束保証区分と小標本注意が notes に含まれる
    assert any("convergence guarantees" in n for n in summary["notes"])
    assert any("fewer than" in n for n in summary["notes"])


def test_fingerprint_mismatch_rejected_in_benchmark_stats_and_gap():
    p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3)])
    r1 = solve(p1, ClassicalExact())
    r2 = solve(p2, DimodExact())

    comp = QdComparisonResult([r1, r2])
    with pytest.raises(ValueError, match="problem_fingerprint"):
        comp.summarize_by_algorithm("problem_objective", strict=True)

    with pytest.raises(ValueError, match="problem_fingerprint"):
        compute_optimality_gap(r2, reference_result=r1)


def test_scaling_benchmark_and_visualizations(tmp_path):
    problems = [
        MaxCutProblem.from_edge_list([(i, (i + 1) % n) for i in range(n)])
        for n in (3, 4, 5)
    ]
    bm = benchmark(
        problems,
        algorithms=[
            ClassicalExact(),
            DimodExact(),
            QAOA(p=1, shots=64, opt_steps=3),
        ],
        seeds=[10, 20, 30],
    )
    assert isinstance(bm, QdBenchmarkResult)
    # データの重複コピーではなく QdComparisonResult を保持
    assert len(bm.comparisons) == 3
    assert bm.problem_sizes == [3, 4, 5]

    scaling = bm.scaling_summary()
    assert scaling["sizes"] == [3, 4, 5]
    assert set(scaling["series"].keys()) == {
        "classical.exact",
        "annealing.dimod_exact",
        "qaoa.qiskit",
    }
    for pt in scaling["series"]["classical.exact"]:
        assert pt["gate_resources"] is None
        assert pt["annealing_resources"] is None
        assert pt["qpu_time_mean"] is None
        assert pt["optimality_gap"]["mean"] == pytest.approx(0.0)
    for pt in scaling["series"]["annealing.dimod_exact"]:
        assert pt["gate_resources"] is None
        assert pt["annealing_resources"]["num_reads_mean"] >= 1
    for pt in scaling["series"]["qaoa.qiskit"]:
        assert pt["annealing_resources"] is None
        assert pt["gate_resources"]["num_qubits_mean"] == pt["problem_size"]
        assert pt["qpu_time_mean"] is None

    # 可視化: 1) Distribution, 2) Algorithm Comparison, 3) Scaling (objective & gap)
    comp0 = bm.comparisons[1]
    p_dist = tmp_path / "dist.png"
    fig_dist = comp0.visualize_distribution(show=False, save_path=p_dist)
    assert (
        isinstance(fig_dist, Figure) and p_dist.exists() and p_dist.stat().st_size > 0
    )

    p_bench = tmp_path / "bench.png"
    fig_bench = comp0.visualize_benchmark(show=False, save_path=p_bench)
    assert (
        isinstance(fig_bench, Figure)
        and p_bench.exists()
        and p_bench.stat().st_size > 0
    )

    p_scale_obj = tmp_path / "scaling_obj.png"
    fig_scale_obj = bm.visualize_scaling(show=False, save_path=p_scale_obj)
    assert (
        isinstance(fig_scale_obj, Figure)
        and p_scale_obj.exists()
        and p_scale_obj.stat().st_size > 0
    )

    p_scale_gap = tmp_path / "scaling_gap.png"
    fig_scale_gap = bm.visualize_scaling(
        quality_metric="optimality_gap", show=False, save_path=p_scale_gap
    )
    assert (
        isinstance(fig_scale_gap, Figure)
        and p_scale_gap.exists()
        and p_scale_gap.stat().st_size > 0
    )
