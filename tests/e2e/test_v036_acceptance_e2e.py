"""Phase D (v0.3.6): 3階層 I/O 総合 Acceptance Test (D1 〜 D10)。"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pytest

from qudas import metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA, SimulatedAnnealing
from qudas.api import benchmark, compare_experiments, solve
from qudas.application import (
    ApplicationAdapter,
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    TSPRouteOptimizationAdapter,
)
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
)
from qudas.exchange import (
    import_openqasm,
    normalize_framework_output,
    safe_convert,
    verify_annealing_equivalence,
    verify_framework_output_contract,
    verify_measurement_objective_correspondence,
)
from qudas.model import (
    ConversionError,
    ConversionKind,
    QdModelEnvelope,
    verify_result_reproducibility,
)
from qudas.pipeline import QdPipelineModel, TypedPipeline
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.registry import ComponentRegistry
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import (
    QdComparisonResult,
    QdExperimentResult,
    normalize_provider_metadata,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_d1_d2_application_reuse_and_algorithm_swap_across_three_domains():
    """D1 (Application 再利用) & D2 (Algorithm 交換・共通 Schema 維持)."""
    mc_ad = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")
    mc_in = {
        "nodes": ["n0", "n1", "n2", "n3"],
        "edges": [
            {"u": "n0", "v": "n1", "weight": 2.0},
            {"u": "n1", "v": "n2", "weight": 2.0},
            {"u": "n2", "v": "n3", "weight": 2.0},
            {"u": "n3", "v": "n0", "weight": 2.0},
        ],
        "constraints": {"min_group_size": 2},
    }
    mc_algs = [
        ClassicalExact(),
        DimodExact(),
        SimulatedAnnealing(num_reads=32, seed=1),
        QAOA(p=1, shots=64, opt_steps=3, seed=1),
    ]
    mc_outs = [mc_ad.execute(mc_in, a) for a in mc_algs]
    for o in mc_outs:
        assert mc_ad.validate_output(o, app_input=mc_in) == []
        assert o["evaluation"]["objective_consistent"] is True

    ks_ad = KnapsackResourceAllocationAdapter(constraint_mode="constrained")
    ks_in = {
        "items": [
            {"name": "a", "value": 10, "weight": 2},
            {"name": "b", "value": 14, "weight": 3},
        ],
        "capacity": 3,
    }
    for a in (ClassicalExact(), DimodExact(), SimulatedAnnealing(num_reads=32, seed=2)):
        o = ks_ad.execute(ks_in, a)
        assert ks_ad.validate_output(o, app_input=ks_in) == []
        assert o["evaluation"]["objective_consistent"] is True

    tsp_ad = TSPRouteOptimizationAdapter(constraint_mode="constrained")
    tsp_in = {
        "cities": ["Sapporo", "Sendai", "Tokyo"],
        "distances": [[0.0, 4.0, 8.0], [4.0, 0.0, 3.0], [8.0, 3.0, 0.0]],
        "constraints": {"start_city": "Sapporo"},
    }
    for a in (
        ClassicalExact(),
        DimodExact(),
        SimulatedAnnealing(num_reads=64, num_sweeps=300, seed=3),
    ):
        o = tsp_ad.execute(tsp_in, a)
        assert tsp_ad.validate_output(o, app_input=tsp_in) == []
        assert o["route"][0] == "Sapporo"
        assert o["total_distance"] == pytest.approx(15.0)


def test_d3_framework_exchange_semantics_and_explicit_rejection():
    """D3 (Framework 交換の意味保存・非対応変換の明示拒否)."""
    tsp = TSPProblem([[0, 2, 5], [2, 0, 3], [5, 3, 0]])
    ir = tsp.to_model("annealing_ir")
    assert ir.offset != 0.0

    # 定数項保持あり -> lossless 変換成功
    bqm, rep_bqm = safe_convert(ir, "annealing_ir", "dimod_bqm")
    assert rep_bqm.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(ir, "annealing_ir", bqm, "dimod_bqm").passed

    # 定数項欠落 qubo -> allow_constant_shift=False で明示拒否、許可時は APPROXIMATE
    with pytest.raises(ConversionError):
        safe_convert(ir, "annealing_ir", "qubo")
    qubo, rep_qubo = safe_convert(ir, "annealing_ir", "qubo", allow_constant_shift=True)
    assert rep_qubo.kind == ConversionKind.APPROXIMATE
    assert rep_qubo.details["energy_lossless"] is False

    # OpenQASM2 -> Qiskit -> QdAlgorithmIR
    ir2, rep2 = import_openqasm(
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0], q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];",
        version=2,
    )
    assert rep2.success and ir2.num_qubits == 2

    # OpenQASM3 動的制御・QIR・Gate<->Annealing は明示拒否
    with pytest.raises(ConversionError):
        import_openqasm("OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) x q;", version=3)
    with pytest.raises(ConversionError):
        safe_convert(ir, "annealing_ir", "qiskit")


def test_d4_d5_pipeline_contracts_and_model_exchange_across_domains(tmp_path):
    """D4 (構築時・実行時 Contract 検証) & D5 (Model 保存・復元・互換性)."""
    reg = ComponentRegistry()

    class StepA(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(
                layer=IOLayer.APPLICATION, data_kind="app_in", python_types=(dict,)
            ),
            DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="state",
                unit="radians",
                python_types=(dict,),
            ),
        )

        def optimize(self, X=None, y=None):
            return {"theta": 0.5}

    class StepBadUnit(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="state",
                unit="energy",
                python_types=(dict,),
            ),
            DataContract(
                layer=IOLayer.ALGORITHM, data_kind="out", python_types=(dict,)
            ),
        )

        def optimize(self, X=None, y=None):
            return X

    reg.register("d4.a", cls=StepA)
    reg.register("d4.bad", cls=StepBadUnit)
    tp = TypedPipeline("d4_contract_check", registry=reg)
    tp.add_step("a", "d4.a").add_step("b", "d4.bad").connect("a", "b")
    val = tp.validate()
    assert not val.valid
    with pytest.raises(ContractViolationError):
        tp.run({})

    # 3 問題すべてで QdPipelineModel 保存→読込→再現性検証
    cases = [
        (
            MaxCutNetworkPartitionAdapter(),
            {
                "nodes": ["u", "v", "w"],
                "edges": [{"u": "u", "v": "v"}, {"v": "w", "u": "v"}],
            },
        ),
        (
            KnapsackResourceAllocationAdapter(),
            {
                "items": [
                    {"name": "x", "value": 8, "weight": 2},
                    {"name": "y", "value": 5, "weight": 1},
                ],
                "capacity": 2,
            },
        ),
        (
            TSPRouteOptimizationAdapter(),
            {"cities": ["A", "B", "C"], "distances": [[0, 1, 3], [1, 0, 2], [3, 2, 0]]},
        ),
    ]
    for idx, (ad, inp) in enumerate(cases):
        m = ad.build_pipeline_model(DimodExact())
        ref = m.run(inp)
        fp = tmp_path / f"d5_{idx}.json"
        m.save(fp)
        reloaded = QdPipelineModel.load(fp)
        assert reloaded.validate() == []
        rep = reloaded.verify_reproducibility(inp, reference_result=ref)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproducibility"] == "exact"

    # 不整合 Schema バージョンは拒否
    with pytest.raises(ValueError, match="Unsupported schema major version"):
        QdModelEnvelope.from_json(
            json.dumps(
                {"schema_version": "3.0.0", "model_type": "pipeline", "payload": {}}
            )
        )


def test_d6_d7_d8_normalization_metrics_visualization_and_reproducibility(tmp_path):
    """D6 (Result 正規化) & D7 (Metrics・Visualization) & D8 (再現性の4区分)."""
    p = MaxCutProblem.from_edge_list([(0, 1, 2.0), (1, 2, 2.0), (2, 0, 2.0)])
    r_cls1 = solve(p, ClassicalExact())
    r_cls2 = solve(p, ClassicalExact())
    assert verify_result_reproducibility(r_cls1, r_cls2)["reproducibility"] == "exact"

    # 数値的再現性 (atol/rtol 内)
    r_num = QdExperimentResult.from_dict(r_cls1.to_dict())
    r_num.problem_objective = float(r_cls1.problem_objective) + 1e-9
    assert (
        verify_result_reproducibility(r_cls1, r_num, atol=1e-6)["reproducibility"]
        == "numerical"
    )

    # 統計的再現性 (QAOA 複数試行群と異 seed 候補の統計許容判定)
    qaoa_a = [
        solve(p, QAOA(p=1, shots=64, opt_steps=3, seed=s)) for s in (1, 2, 3, 4, 5)
    ]
    cand_qaoa = QdExperimentResult.from_dict(qaoa_a[0].to_dict())
    cand_qaoa.solution = {k: 1 - v for k, v in cand_qaoa.solution.items()}
    cand_qaoa.problem_objective = float(cand_qaoa.problem_objective) + 0.01
    assert (
        verify_result_reproducibility(
            qaoa_a[0], cand_qaoa, statistical_trials=qaoa_a, atol=1e-6
        )["reproducibility"]
        == "statistical"
    )

    # 実 Provider メタデータ境界（未計測 qpu_s は推測せず None）
    r_sa = solve(p, SimulatedAnnealing(num_reads=32, seed=42))
    assert r_sa.timing.qpu_s is None
    prov = normalize_provider_metadata(
        {"backend_name": "ibm_mock", "job_id": "job-1", "status": "DONE", "shots": 128}
    )
    assert prov.qpu_time_s is None and prov.queue_time_s is None

    # Benchmark & 可視化
    bm = benchmark(
        [p, MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0)])],
        algorithms=[
            ClassicalExact(),
            SimulatedAnnealing(num_reads=32),
            QAOA(p=1, shots=64, opt_steps=2),
        ],
        seeds=[10, 20],
    )
    scaling = bm.scaling_summary()
    assert scaling["sizes"] == [3, 4]
    fig_path = tmp_path / "d7_scaling.png"
    fig = bm.visualize_scaling(show=False, save_path=fig_path)
    assert isinstance(fig, Figure) and fig_path.exists() and fig_path.stat().st_size > 0


def test_d9_hybrid_iterative_vqe_and_fmqa_like_pipelines():
    """D9 (VQE風・FMQA風ハイブリッド反復 Pipeline の境界・状態分離; 正式 VQE/FMQA 実装とは区別)."""
    from qudas.annealing import (
        QdAnnealingBlock,
        QdAnnealingExecutor,
        QdAnnealingIR,
        QdAnnealingInput,
    )
    from qudas.core.contract import make_annealing_input_contract

    reg = ComponentRegistry()
    state_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="vqe_like_state",
        python_types=(dict,),
        unit="radians",
        schema={"type": "object", "required": ["theta", "steps"]},
    )

    class EvalStep(OptimizerStep):
        io_contract = StepIOContract(state_c, state_c)

        def optimize(self, X=None, y=None):
            theta = float(X["theta"])
            energy = math.cos(theta)
            self.get_context()["energy"] = energy
            return {"theta": theta, "steps": list(X["steps"]) + [energy]}

    class UpdateStep(OptimizerStep):
        io_contract = StepIOContract(state_c, state_c)

        def __init__(self, lr: float = 0.6) -> None:
            super().__init__()
            self.lr = float(lr)

        def optimize(self, X=None, y=None):
            theta = float(X["theta"])
            return {
                "theta": theta + self.lr * math.sin(theta),
                "steps": list(X["steps"]),
            }

    reg.register("d9.eval", cls=EvalStep)
    reg.register("d9.upd", cls=UpdateStep)
    vqe_like = TypedPipeline("vqe_like_d9", registry=reg)
    vqe_like.add_step("eval", "d9.eval").add_step(
        "upd", "d9.upd", parameters={"lr": 0.6}
    )
    vqe_like.connect("eval", "upd")
    vqe_like.set_loop(
        iterations=6,
        max_iterations=6,
        terminate_when={"path": "context.energy", "op": "le", "value": -0.95},
    )

    init_payload = {"theta": 0.6, "steps": []}
    out_a = vqe_like.run(init_payload)
    out_b = vqe_like.run(init_payload)
    assert init_payload["steps"] == []  # 入力非破壊
    assert out_a == out_b
    assert out_a["steps"][-1] <= -0.90

    # FMQA風 (Algorithm <-> Framework 境界)
    ann_in = QdAnnealingInput(
        [QdAnnealingBlock(QdAnnealingIR({("x0", "x0"): -1.0, ("x1", "x1"): 1.0}))]
    )
    make_annealing_input_contract().assert_valid(ann_in)
    ann_out = QdAnnealingExecutor(
        provider="neal", provider_config={"num_reads": 16, "seed": 42}
    ).run(ann_in)
    norm = normalize_framework_output(
        ann_out, variables=["x0", "x1"], algorithm="fmqa.surrogate_sample"
    )
    assert norm.solution == {"x0": 1, "x1": 0}


def test_d10_enterprise_value_measurability():
    """D10 (開発工数・コード変更量・移植性・契約検出の検証可能性)."""
    ex_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "evaluation"
        / "benchmark_value_overhead.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_value_overhead", ex_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rep = mod.evaluate_enterprise_value_metrics_v036()
    assert rep["enterprise_metrics"]["contract_early_error_count"] >= 6
    assert (
        rep["enterprise_metrics"]["user_workflow_loc_with_qudas"]
        < rep["enterprise_metrics"]["user_glue_loc_without_qudas"]
    )
