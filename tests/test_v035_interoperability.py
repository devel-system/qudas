"""Qudas v0.3.5 (Phase B): TSP Application Adapter, SimulatedAnnealing, SDK 相互運用, Provider メタデータ境界のテスト。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import math
from types import SimpleNamespace

import pytest

from qudas.algorithms import (
    ClassicalExact,
    DimodExact,
    QAOA,
    QdAlgorithm,
    SimulatedAnnealing,
)
from qudas.annealing import (
    QdAnnealingBlock,
    QdAnnealingExecutor,
    QdAnnealingIR,
    QdAnnealingInput,
)
from qudas.api import benchmark, catalog, compare_experiments, solve
from qudas.application import (
    ApplicationValidationError,
    TSPRouteOptimizationAdapter,
    canonicalize_tour,
    get_application_adapter,
    is_symmetric_distances,
    tours_equivalent,
)
from qudas.core.contract import ContractViolationError
from qudas.exchange import (
    check_conversion,
    export_openqasm3,
    import_openqasm,
    port_gate,
    safe_convert,
    verify_annealing_equivalence,
    verify_measurement_probabilities,
    verify_unitary_equivalence,
)
from qudas.model import ConversionError, ConversionKind
from qudas.pipeline import QdPipelineModel, TypedPipeline
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import (
    ProviderJobMetadata,
    QdExperimentResult,
    apply_provider_metadata,
    infer_convergence_guarantee,
    normalize_provider_metadata,
)

# ---------------------------------------------------------------------------
# B1: 第三の Application Adapter (TSP)
# ---------------------------------------------------------------------------


def test_tsp_application_adapter_symmetric_asymmetric_and_canonicalization():
    # 対称・非対称および回転・反転同値性の確認
    sym_dist = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    asym_dist = [[0, 1, 10], [5, 0, 2], [2, 8, 0]]
    assert is_symmetric_distances(sym_dist) is True
    assert is_symmetric_distances(asym_dist) is False

    assert tours_equivalent(["A", "B", "C"], ["B", "C", "A"], symmetric=False) is True
    assert tours_equivalent(["A", "B", "C"], ["A", "C", "B"], symmetric=False) is False
    assert tours_equivalent(["A", "B", "C"], ["A", "C", "B"], symmetric=True) is True
    assert canonicalize_tour(["B", "C", "A"], start="A") == ["A", "B", "C"]
    assert canonicalize_tour(["A", "C", "B"], start="A", allow_reverse=True) == [
        "A",
        "B",
        "C",
    ]

    adapter = get_application_adapter("tsp.route_optimization")
    assert isinstance(adapter, TSPRouteOptimizationAdapter)

    # 非対称距離行列で ClassicalExact / DimodExact / SimulatedAnnealing が同一出力スキーマを返す
    app_asym = {
        "cities": ["Tokyo", "Nagoya", "Osaka"],
        "distances": asym_dist,
    }
    res_cls = adapter.execute(app_asym, ClassicalExact())
    res_dim = adapter.execute(app_asym, DimodExact())
    res_sa = adapter.execute(
        app_asym, SimulatedAnnealing(num_reads=150, num_sweeps=500, seed=42)
    )
    for out in (res_cls, res_dim, res_sa):
        assert out["adapter_id"] == "tsp.route_optimization"
        assert out["is_symmetric"] is False
        assert out["is_valid_tour"] is True
        assert out["feasibility"] is True
        assert out["evaluation"]["objective_consistent"] is True
        assert out["total_distance"] == pytest.approx(
            out["evaluation"]["independent_total_distance"]
        )
        assert len(out["cycle_edges"]) == 3

    # Tokyo(0)->Nagoya(1)->Osaka(2)->Tokyo(0): 1 + 2 + 2 = 5 < reverse (10+8+5=23)
    assert res_cls["total_distance"] == pytest.approx(5.0)
    assert res_dim["total_distance"] == pytest.approx(5.0)
    assert res_cls["evaluation"]["optimality_certified"] is True
    assert res_sa["evaluation"]["optimality_certified"] is False

    # 座標のみ入力（ユークリッド距離自動生成）
    coord_in = {
        "cities": [
            {"name": "S", "x": 0.0, "y": 0.0},
            {"name": "E", "x": 3.0, "y": 0.0},
            {"name": "N", "x": 0.0, "y": 4.0},
        ]
    }
    coord_out = adapter.execute(coord_in, ClassicalExact())
    assert coord_out["is_symmetric"] is True
    assert coord_out["total_distance"] == pytest.approx(12.0)

    # catalog への掲載確認
    cat_ids = [item["adapter_id"] for item in catalog()["application_adapters"]]
    assert "tsp.route_optimization" in cat_ids


def test_tsp_constraints_post_hoc_vs_constrained_and_feasibility_analysis(tmp_path):
    app_in = {
        "cities": ["A", "B", "C", "D"],
        "distances": [
            [0.0, 1.0, 5.0, 2.0],
            [1.0, 0.0, 1.0, 5.0],
            [5.0, 1.0, 0.0, 1.0],
            [2.0, 5.0, 1.0, 0.0],
        ],
        "constraints": {
            "start_city": "C",
            "forbidden_edges": [["A", "B"]],
            "max_total_distance": 15.0,
        },
    }
    # post_hoc では A->B が選ばれて違反になる可能性があるが、constrained では禁則辺・始点を回避して解く
    ad_cons = TSPRouteOptimizationAdapter(constraint_mode="constrained")
    out_cons = ad_cons.execute(app_in, ClassicalExact())
    assert out_cons["feasibility"] is True
    assert out_cons["route"][0] == "C"
    assert out_cons["constraint_checks"]["enforcement_mode"] == "in_problem_constraints"
    assert not any(e["from"] == "A" and e["to"] == "B" for e in out_cons["cycle_edges"])

    # 構造的実行不可能ケース: A から出辺がなくなる forbidden_edges
    infeasible_in = {
        "cities": ["A", "B", "C"],
        "distances": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
        "constraints": {"forbidden_edges": [["A", "B"], ["A", "C"]]},
    }
    out_inf = ad_cons.execute(infeasible_in, ClassicalExact())
    assert out_inf["feasibility"] is False
    assert (
        out_inf["feasibility_status"]
        == "solver_no_feasible_solution_found_problem_infeasible"
    )
    assert out_inf["constraint_checks"]["problem_structurally_feasible"] is False
    assert out_inf["total_distance"] is None

    # 大規模 TSP (n=9 > 8) で必要条件のみ通過した場合は structurally_feasible=None（未検証）
    n_large = 9
    names_9 = [f"C{i}" for i in range(n_large)]
    dist_9 = [[0.0 if i == j else 1.0 for j in range(n_large)] for i in range(n_large)]
    fa_9 = TSPRouteOptimizationAdapter.analyze_problem_feasibility(
        names_9, dist_9, {"max_total_distance": 9.0, "forbidden_edges": [["C0", "C1"]]}
    )
    assert fa_9["structurally_feasible"] is None
    assert fa_9["proof_scope"] == "necessary_bound_passed_unverified"

    # 無効巡回路のデコード: duplicate / incomplete でも壊れず invalid_tour 扱い
    prob = ad_cons.to_problem(app_in)
    bad_res = QdExperimentResult(
        solution={"assignment": {v: 0 for v in prob.variables}},
        problem_objective=None,
        feasibility=False,
        algorithm="dummy",
        sense="minimize",
    )
    bad_out = ad_cons.from_result(bad_res, app_input=app_in, problem=prob)
    assert bad_out["is_valid_tour"] is False
    assert bad_out["total_distance"] is None
    assert bad_out["feasibility"] is False
    assert bad_out["feasibility_status"] == "invalid_tour"

    # TypedPipeline / QdPipelineModel の保存・復元（既存機構を再利用、TSP専用Runtimeは作らない）
    model = ad_cons.build_pipeline_model(
        SimulatedAnnealing(num_reads=120, num_sweeps=400, seed=7)
    )
    path = tmp_path / "tsp_pipe.json"
    model.save(path)
    loaded = QdPipelineModel.load(path)
    pipe_out = loaded.run(app_in)
    assert pipe_out["adapter_id"] == "tsp.route_optimization"
    assert "route" in pipe_out

    # 不正入力拒否
    with pytest.raises(ApplicationValidationError):
        ad_cons.to_problem({"cities": ["only_one"], "distances": [[0]]})
    with pytest.raises(ApplicationValidationError):
        ad_cons.to_problem(
            {
                "cities": ["A", "B", "C"],
                "distances": [[0, -1, 1], [1, 0, 1], [1, 1, 0]],
            }
        )


# ---------------------------------------------------------------------------
# B2: SimulatedAnnealing と Algorithm 安定化
# ---------------------------------------------------------------------------


def test_simulated_annealing_algorithm_class_and_runner(tmp_path):
    sig = inspect.signature(SimulatedAnnealing.__init__)
    for pname in ("num_reads", "num_sweeps", "beta_range", "seed"):
        assert pname in sig.parameters
        assert sig.parameters[pname].annotation is not inspect.Parameter.empty

    with pytest.raises(ValueError):
        SimulatedAnnealing(num_reads=0)
    with pytest.raises(ValueError):
        SimulatedAnnealing(num_sweeps=0)
    with pytest.raises(ValueError):
        SimulatedAnnealing(beta_range=(5.0, 1.0))
    with pytest.raises(TypeError):
        SimulatedAnnealing(seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SimulatedAnnealing.validate_parameters({"token": "secret"})

    sa = SimulatedAnnealing(
        num_reads=60, num_sweeps=300, beta_range=(0.1, 4.0), seed=123
    )
    path = tmp_path / "sa_alg.json"
    sa.save(path)
    restored = QdAlgorithm.load(path)
    assert isinstance(restored, SimulatedAnnealing)
    assert restored == sa
    assert restored.beta_range == (0.1, 4.0)

    # MaxCut / Knapsack / TSP すべてで実行でき、同一 seed で決定的に再現する
    mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    r1 = solve(mc, sa)
    r2 = solve(
        mc,
        SimulatedAnnealing(
            num_reads=60, num_sweeps=300, beta_range=(0.1, 4.0), seed=123
        ),
    )
    assert r1.status == "ok"
    assert r1.problem_objective == pytest.approx(2.0)
    assert r1.problem_objective == r2.problem_objective
    assert r1.resources.num_reads == 60
    assert r1.timing.qpu_s is None
    assert r1.sampling_distribution is not None
    assert infer_convergence_guarantee(r1) == "stochastic_annealing_heuristic"

    # QdAnnealingExecutor(provider="neal") 単体確認
    ir = QdAnnealingIR(qubo=mc.to_model("qubo"), offset=mc.constant)
    exec_out = QdAnnealingExecutor(
        provider="neal",
        provider_config={"num_reads": 20, "num_sweeps": 100, "seed": 5},
    ).run(QdAnnealingInput(blocks=[QdAnnealingBlock(qubo=ir, label="block0")]))
    assert exec_out.results["block0"]["device"] == "neal"
    assert exec_out.results["block0"]["num_reads"] == 20

    # 比較・Benchmark 連携確認（収束保証区分と seed 伝播）
    comp = compare_experiments(mc, [ClassicalExact(), DimodExact(), sa])
    summary = comp.summarize_by_algorithm("problem_objective", small_sample_threshold=5)
    assert (
        summary["groups"]["classical.exact"]["convergence_guarantee"]
        == "exact_deterministic"
    )
    assert (
        summary["groups"]["annealing.simulated_annealing"]["convergence_guarantee"]
        == "stochastic_annealing_heuristic"
    )

    bm = benchmark(
        mc,
        [ClassicalExact(), SimulatedAnnealing(num_reads=40, num_sweeps=200)],
        seeds=(0, 1),
    )
    sc = bm.scaling_summary()
    assert (
        len(
            sc["by_size"][0]["algorithms"]["annealing.simulated_annealing"][
                "execution_conditions"
            ]["seeds"]
        )
        == 2
    )

    # QAOA の runner パラメータ境界と非対応 Problem 拒否
    with pytest.raises(ValueError):
        solve(mc, "qaoa.qiskit", p=0)
    with pytest.raises(ContractViolationError):
        solve(TSPProblem([[0, 1], [1, 0]]), QAOA(p=1, shots=64, opt_steps=1))


# ---------------------------------------------------------------------------
# B3: SDK 相互運用性拡大 (OpenQASM3 + Annealing Graph)
# ---------------------------------------------------------------------------


def test_openqasm3_subset_import_export_and_semantic_equivalence():
    qasm3 = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
rx(pi / 2) q[1];
cx q[0], q[1];
c[1] = measure q[0];
c[0] = measure q[1];
"""
    # safe_convert は allow_approximate=False で明示拒否、True で成功する
    with pytest.raises(ConversionError, match="APPROXIMATE"):
        safe_convert(qasm3, "openqasm3", "qd_algorithm_ir", allow_approximate=False)

    ir, rep_in = import_openqasm(qasm3, version=3)
    assert rep_in.success is True
    assert rep_in.kind == ConversionKind.APPROXIMATE
    assert len(ir.gates) == 5

    # 古典ビット交差配線 c[1]=measure q[0], c[0]=measure q[1] が保持されている
    qc, _ = port_gate(ir, "qd_algorithm_ir", "qiskit"), None
    # port_gate returns (obj, report)
    qc_obj, rep_qc = qc
    assert rep_qc.success is True
    prob_chk = verify_measurement_probabilities(ir, qc_obj, mode="exact")
    assert prob_chk.passed, prob_chk.message

    # OpenQASM3 エクスポート → 再インポートの往復（ユニタリ回路）
    from qudas.gate import QdAlgorithmIR, QdGateIR

    unitary_ir = QdAlgorithmIR(
        [
            QdGateIR("h", [0]),
            QdGateIR("rz", [0], params=[0.5]),
            QdGateIR("cx", [1], controls=[0]),
        ],
        num_qubits=2,
    )
    qasm3_out, rep_exp = export_openqasm3(unitary_ir)
    assert rep_exp.success is True
    assert "OPENQASM 3" in qasm3_out
    ir_back, _ = import_openqasm(qasm3_out, version=3)
    unit_chk = verify_unitary_equivalence(unitary_ir, ir_back)
    assert unit_chk.passed, unit_chk.message

    # 動的制御 / reset は UNSUPPORTED で拒否
    with pytest.raises(ConversionError) as exc_info:
        import_openqasm("OPENQASM 3.0;\nqubit q;\nreset q;\n", version=3)
    assert exc_info.value.report.kind == ConversionKind.UNSUPPORTED


def test_annealing_sdk_interoperability_and_coimport_safety():
    # Amplify / Qiskit 同一プロセス安全性と双方向変換（定数項保存含む）
    amplify = pytest.importorskip("amplify")
    pyqubo = pytest.importorskip("pyqubo")
    pulp = pytest.importorskip("pulp")
    sympy = pytest.importorskip("sympy")
    pytest.importorskip("qiskit")

    ir = QdAnnealingIR(
        qubo={("x0", "x0"): -2.0, ("x0", "x1"): 3.0, ("x1", "x1"): 1.5},
        offset=4.25,
    )

    # 1. Amplify <-> annealing_ir (完全保存) と amplify -> qubo (定数項欠落時拒否)
    poly, rep_a = safe_convert(ir, "annealing_ir", "amplify")
    assert rep_a.kind == ConversionKind.LOSSLESS
    ir_from_a, rep_a_back = safe_convert(poly, "amplify", "annealing_ir")
    assert rep_a_back.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_from_a, "annealing_ir"
    ).passed

    with pytest.raises(ConversionError, match="constant"):
        safe_convert(poly, "amplify", "qubo", allow_constant_shift=False)
    qubo_a, rep_aq = safe_convert(poly, "amplify", "qubo", allow_constant_shift=True)
    assert rep_aq.kind == ConversionKind.APPROXIMATE
    assert rep_aq.details["constant_offset_dropped"] == pytest.approx(4.25)
    assert verify_annealing_equivalence(
        poly, "amplify", qubo_a, "qubo", allow_constant_shift=True
    ).passed

    # 2. PyQUBO <-> annealing_ir
    bx0, bx1 = pyqubo.Binary("x0"), pyqubo.Binary("x1")
    pq_expr = -2.0 * bx0 + 3.0 * bx0 * bx1 + 1.5 * bx1 + 4.25
    ir_from_pq, rep_pq = safe_convert(pq_expr, "pyqubo", "annealing_ir")
    assert rep_pq.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(
        pq_expr, "pyqubo", ir_from_pq, "annealing_ir"
    ).passed
    pq_back, rep_pq2 = safe_convert(ir, "annealing_ir", "pyqubo")
    assert rep_pq2.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(ir, "annealing_ir", pq_back, "pyqubo").passed

    # 3. SymPy <-> annealing_ir
    sx0, sx1 = sympy.symbols("x0 x1")
    sym_expr = -2 * sx0 + 3 * sx0 * sx1 + 1.5 * sx1 + 4.25
    ir_from_sym, rep_sym = safe_convert(sym_expr, "sympy", "annealing_ir")
    assert rep_sym.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(
        sym_expr, "sympy", ir_from_sym, "annealing_ir"
    ).passed
    sym_back, rep_sym2 = safe_convert(ir, "annealing_ir", "sympy")
    assert rep_sym2.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(ir, "annealing_ir", sym_back, "sympy").passed

    # 4. PuLP <-> annealing_ir (線形 + 定数項、二次項は明示拒否)
    lin_ir = QdAnnealingIR(qubo={("x0", "x0"): 2.0, ("x1", "x1"): -1.0}, offset=3.5)
    assert check_conversion("annealing_ir", "pulp").kind == ConversionKind.PROBLEM_LEVEL
    lp_prob, rep_lp = safe_convert(
        lin_ir, "annealing_ir", "pulp", allow_problem_level=True
    )
    assert rep_lp.success
    ir_from_lp, rep_lp_back = safe_convert(lp_prob, "pulp", "annealing_ir")
    assert rep_lp_back.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(
        lin_ir, "annealing_ir", ir_from_lp, "annealing_ir"
    ).passed
    with pytest.raises(ValueError, match="pulp"):
        safe_convert(ir, "annealing_ir", "pulp", allow_problem_level=True)


# ---------------------------------------------------------------------------
# B4: 実 Provider メタデータ境界（通信・認証なし）
# ---------------------------------------------------------------------------


def test_provider_metadata_boundary_ibm_amplify_and_missing_fields():
    # IBM Quantum 風 Job モック（qpu_time / queue_time が未提供なら None のまま補完しない）
    class _MockIBMBackend:
        name = "ibm_fez_fixture"
        num_qubits = 156
        simulator = False

    class _MockIBMJob:
        def job_id(self):
            return "job-ibm-001"

        def backend(self):
            return _MockIBMBackend()

        def status(self):
            return "DONE"

        def creation_date(self):
            return datetime(2026, 11, 28, 1, 0, 0, tzinfo=timezone.utc)

        def metrics(self):
            return {
                "timestamps": {
                    "created": "2026-11-28T01:00:00+00:00",
                    "running": "2026-11-28T01:00:12+00:00",
                    "finished": "2026-11-28T01:00:15+00:00",
                },
                "usage": {"quantum_seconds": 2.75},
            }

        def shots(self):
            return 1024

        metadata = {"token": "must_be_redacted", "calibration_id": "cal-7"}

    ibm_meta = normalize_provider_metadata(_MockIBMJob(), provider="ibm_quantum")
    assert isinstance(ibm_meta, ProviderJobMetadata)
    assert ibm_meta.backend_name == "ibm_fez_fixture"
    assert ibm_meta.job_id == "job-ibm-001"
    assert ibm_meta.execution_status == "DONE"
    assert ibm_meta.qpu_time_s == pytest.approx(2.75)
    # queue_time_s は未提供なので timestamps から推測補完しない（None を維持）
    assert ibm_meta.queue_time_s is None
    assert ibm_meta.shots == 1024
    assert ibm_meta.device_info["num_qubits"] == 156
    assert ibm_meta.raw_metadata["object_metadata"]["token"] == "<redacted>"

    base_res = QdExperimentResult(
        solution={"x0": 1},
        objective_value=1.0,
        problem_objective=1.0,
        feasibility=True,
        algorithm="qaoa.qiskit",
        sense="maximize",
    )
    enriched = apply_provider_metadata(base_res, _MockIBMJob(), provider="ibm_quantum")
    assert enriched.backend == "ibm_fez_fixture"
    assert enriched.timing.qpu_s == pytest.approx(2.75)
    assert enriched.timing.queue_wait_s is None
    assert enriched.resources.shots == 1024
    assert enriched.provenance["provider_metadata"]["job_id"] == "job-ibm-001"

    # Fixstars Amplify 風 Fixture + 失敗ステータス伝播
    amp_fixture = {
        "provider": "amplify",
        "backend_name": "FixstarsAmplifyAE",
        "job_id": "amp-job-99",
        "execution_status": "FAILED",
        "num_reads": 32,
        "timing": {"queue_ms": 250.0},
        "error_message": "time limit exceeded",
        "api_key": "should-not-leak",
    }
    amp_meta = normalize_provider_metadata(amp_fixture)
    assert amp_meta.queue_time_s == pytest.approx(0.25)
    assert amp_meta.qpu_time_s is None
    assert amp_meta.num_reads == 32
    assert amp_meta.execution_status == "ERROR"
    assert amp_meta.raw_metadata["api_key"] == "<redacted>"

    err_res = apply_provider_metadata(base_res, amp_fixture)
    assert err_res.status == "error"
    assert err_res.message == "time limit exceeded"
    assert err_res.timing.queue_wait_s == pytest.approx(0.25)
    assert err_res.timing.qpu_s is None
    assert err_res.resources.num_reads == 32

    # 未知メタデータ欠損時に勝手な推測補完しない
    minimal = normalize_provider_metadata({"provider": "custom_mock"})
    assert minimal.qpu_time_s is None
    assert minimal.queue_time_s is None
    assert minimal.shots is None
    assert minimal.num_reads is None
    assert minimal.submitted_at is None
