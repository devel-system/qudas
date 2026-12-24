"""v0.3.4 Phase A (A1-A5): Contract 厳密化・Runtime 隔離・意味保存・制約健全性の回帰テスト。"""

from __future__ import annotations

import numpy as np
import pytest

from qudas.algorithms import ClassicalExact
from qudas.annealing import QdAnnealingIR, QdAnnealingInput
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
)
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    check_contract_compatibility,
    make_annealing_input_contract,
    make_experiment_result_contract,
    make_gate_input_contract,
    make_qubo_contract,
)
from qudas.exchange import (
    convert,
    safe_convert,
    verify_annealing_equivalence,
)
from qudas.gate import QdGateBlock, QdGateExecutor, QdGateIR, QdGateInput
from qudas.model.conversion import ConversionError
from qudas.model.schema import ConversionKind
from qudas.pipeline import (
    ControlFlowSpec,
    QdPipeline,
    QdPipelineModel,
    TypedPipeline,
)
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.builtins import ApplicationDecodeStep, ApplicationEncodeStep
from qudas.pipeline.registry import ComponentRegistry
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import QdExperimentResult

# ---------------------------------------------------------------------
# A2: 3階層 I/O Contract の厳密化（NaN/Inf・単位・変数順序・互換経路）
# ---------------------------------------------------------------------


def test_contract_rejects_nan_inf_and_invalid_experiment_result():
    vec_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_vec",
        python_types=(list, np.ndarray),
        dtype="float",
        ndim=1,
    )
    assert vec_c.validate([0.1, 0.2]) == []
    assert any("Non-finite" in v for v in vec_c.validate([0.1, float("nan")]))
    assert any("Non-finite" in v for v in vec_c.validate(np.array([1.0, np.inf])))

    # allow_nan=True 明示時は許可し、schema roundtrip でも保持される
    vec_nan = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_vec",
        python_types=(list,),
        dtype="float",
        allow_nan=True,
    )
    assert vec_nan.validate([0.1, float("nan")]) == []
    restored = DataContract.from_schema_dict(vec_nan.to_schema_dict())
    assert restored.allow_nan is True
    assert restored.validate([0.1, float("nan")]) == []

    # QdExperimentResult の NaN / 不正 status / sense 拒否
    res_c = make_experiment_result_contract()
    assert any(
        "finite" in v
        for v in res_c.validate(QdExperimentResult(problem_objective=float("nan")))
    )
    assert any(
        "finite" in v
        for v in res_c.validate(QdExperimentResult(minimized_energy=float("-inf")))
    )
    assert any(
        "status" in v
        for v in res_c.validate(QdExperimentResult(status="unknown_status"))
    )
    assert any("sense" in v for v in res_c.validate(QdExperimentResult(sense="both")))


def test_contract_compatibility_checks_semantics_even_with_conversion_path():
    # unit 不一致は qubo -> ising の変換経路があっても拒否
    c_qubo = make_qubo_contract(unit="kcal", variable_order=("x0", "x1"))
    c_ising_unit = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="ising_model",
        python_types=(dict,),
        unit="joules",
        bit_order="variable_keyed",
        conversion_format="ising",
    )
    rep_unit = check_contract_compatibility(c_qubo, c_ising_unit, allow_conversion=True)
    assert not rep_unit.compatible
    assert any("Unit mismatch" in e for e in rep_unit.errors)

    # explicit variable_order 不一致も拒否
    c_ising_vars = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="ising_model",
        python_types=(dict,),
        unit="kcal",
        bit_order="variable_keyed",
        variable_order=("x1", "x0"),
        conversion_format="ising",
    )
    rep_vars = check_contract_compatibility(c_qubo, c_ising_vars, allow_conversion=True)
    assert not rep_vars.compatible
    assert any("Variable order mismatch" in e for e in rep_vars.errors)

    # preserve_energy=True の場合、定数項を持てない plain qubo への変換は拒否
    c_ir = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="annealing_ir",
        conversion_format="annealing_ir",
        semantics={"preserve_energy": True},
    )
    c_plain_qubo = make_qubo_contract()
    rep_exact = check_contract_compatibility(c_ir, c_plain_qubo, allow_conversion=True)
    assert not rep_exact.compatible
    assert any("Exact energy preservation" in e for e in rep_exact.errors)


def test_framework_input_contracts_support_conversion_graph():
    # make_gate_input_contract / make_annealing_input_contract の conversion_format 整合
    reg = ComponentRegistry()

    class QuboSource(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(layer=IOLayer.ALGORITHM, data_kind="any", allow_none=True),
            make_qubo_contract(),
        )

        def optimize(self, X=None, y=None):
            return {("x0", "x0"): 1.0, ("x0", "x1"): -2.0}

    class AnnSink(OptimizerStep):
        io_contract = StepIOContract(
            make_annealing_input_contract(),
            DataContract(
                layer=IOLayer.FRAMEWORK, data_kind="block_count", python_types=(int,)
            ),
        )

        def optimize(self, X=None, y=None):
            assert isinstance(X, QdAnnealingInput)
            return len(X.blocks)

    reg.register("v034.qubo_src", cls=QuboSource)
    reg.register("v034.ann_sink", cls=AnnSink)
    tp = TypedPipeline("qubo_to_ann_in", registry=reg)
    tp.add_step("s1", "v034.qubo_src")
    tp.add_step("s2", "v034.ann_sink")
    tp.connect("s1", "s2", allow_conversion=True)
    assert tp.validate().valid
    assert tp.run(None) == 1


# ---------------------------------------------------------------------
# A3: TypedPipeline & AdvancedPipelineRuntime 強化
# ---------------------------------------------------------------------


def test_runtime_parallel_list_payload_isolation_and_branch_join(tmp_path):
    from qudas.pipeline.builtins import PassthroughStep

    reg = ComponentRegistry()
    reg.register("qudas.passthrough", cls=PassthroughStep)

    class MutatingListStep(OptimizerStep):
        def __init__(self, item=1, mutate_key="tag", **kwargs):
            super().__init__()
            self.item = item
            self.mutate_key = mutate_key

        def optimize(self, X=None, y=None):
            ctx = self.get_context()
            ctx.setdefault("shared_list", []).append(self.mutate_key)
            if isinstance(X, dict) and isinstance(X.get("items"), list):
                X["items"].append(self.mutate_key)
            return [self.item, self.item + 10]

    reg.register("v034.mut_list", cls=MutatingListStep)

    # Parallel で各ブランチが list を返しても、_ParallelJoinInput により正しく list-of-lists / dict に束ねられる
    par = TypedPipeline("par_list_isolation", registry=reg)
    par.add_step("b1", "v034.mut_list", parameters={"item": 1, "mutate_key": "A"})
    par.add_step("b2", "v034.mut_list", parameters={"item": 2, "mutate_key": "B"})
    par.add_step("j", "qudas.passthrough", metadata={"role": "join", "join": "dict"})
    par.set_parallel([["b1"], ["b2"]], join="j")
    par.model.context["shared_list"] = ["init"]

    payload = {"items": ["seed"]}
    out_seq = par.run(payload, parallel_workers=0)
    assert out_seq == {"0": [1, 11], "1": [2, 12]}
    # 親モデル context や入力 payload のミューテーション隔離
    assert par.model.context["shared_list"] == ["init"]
    assert payload["items"] == ["seed"]

    out_thr = par.run(payload, parallel_workers=2)
    assert out_thr == {"0": [1, 11], "1": [2, 12]}
    assert par.model.context["shared_list"] == ["init"]

    # 単一アクティブ Branch が list を返し join="dict" に入る場合も _ParallelJoinInput と誤認しないこと
    br_dag = QdPipelineModel(
        name="dag_branch_list", control_flow=ControlFlowSpec(kind="graph")
    )
    br_dag.add_node(
        "br",
        "qudas.passthrough",
        metadata={
            "role": "branch",
            "condition": {"path": "context.pick_true", "equals": True},
        },
    )
    br_dag.add_node("t", "v034.mut_list", parameters={"item": 5, "mutate_key": "T"})
    br_dag.add_node("f", "v034.mut_list", parameters={"item": 9, "mutate_key": "F"})
    br_dag.add_node("j", "qudas.passthrough", metadata={"role": "join", "join": "dict"})
    br_dag.add_edge("br", "t", label="true")
    br_dag.add_edge("br", "f", label="false")
    br_dag.add_edge("t", "j")
    br_dag.add_edge("f", "j")
    br_dag.context["pick_true"] = True
    out_dag = br_dag.run({"items": []}, registry=reg)
    # 選択されなかった "f" の値は混入せず、"t" のみが join に入る
    assert out_dag == {"t": [5, 15]}

    # 空 false_nodes (no-op パス) の branch 制御フロー
    br_noop = QdPipelineModel(
        name="branch_noop_false",
        control_flow=ControlFlowSpec(
            kind="branch",
            details={
                "condition": {"path": "value.flag", "equals": True},
                "true_nodes": ["t"],
                "false_nodes": [],
                "join": "j",
            },
        ),
    )
    br_noop.add_node("t", "v034.mut_list", parameters={"item": 7})
    br_noop.add_node(
        "j", "qudas.passthrough", metadata={"role": "join", "join": "last"}
    )
    assert br_noop.run({"flag": False, "items": []}, registry=reg) == {
        "flag": False,
        "items": [],
    }


def test_subpipeline_validation_and_qdpipeline_application_to_model(tmp_path):
    # Sub-pipeline 内の循環や未登録 type_id を親 model.validate() が検出する
    bad_sub = QdPipelineModel(name="bad_sub")
    bad_sub.add_node("a", "does.not.exist.step")
    outer = QdPipelineModel(name="outer")
    outer.add_node("sub", "qudas.subpipeline", parameters={"model": bad_sub.to_dict()})
    errs = outer.validate()
    assert any("does.not.exist.step" in e for e in errs)

    # TypedPipeline に ApplicationEncodeStep / ClassicalExact / ApplicationDecodeStep を組んで save/load/run
    tp = TypedPipeline(name="app_pipe_roundtrip")
    tp.add_step(
        "encode",
        "qudas.application.encode",
        parameters={
            "adapter_id": "maxcut.network_partition",
            "adapter_params": {"constraint_mode": "constrained"},
        },
    )
    tp.add_step("solve", ClassicalExact())
    tp.add_step(
        "decode",
        "qudas.application.decode",
        parameters={
            "adapter_id": "maxcut.network_partition",
            "adapter_params": {"constraint_mode": "constrained"},
        },
    )
    tp.connect("encode", "solve")
    tp.connect("solve", "decode")
    path = tmp_path / "app_pipe.json"
    tp.save(path)
    loaded = QdPipelineModel.load(path)
    app_in = {
        "nodes": ["gw", "db", "api", "cache"],
        "edges": [
            {"u": "gw", "v": "db", "weight": 3.0},
            {"u": "gw", "v": "api", "weight": 2.0},
            {"u": "api", "v": "cache", "weight": 1.5},
            {"u": "db", "v": "cache", "weight": 2.5},
        ],
        "constraints": {"must_group_together": [["gw", "db"]], "min_group_size": 2},
    }
    out = loaded.run(app_in)
    assert out["feasibility"] is True
    assert out["cut_value"] == pytest.approx(4.5)
    assert out["constraint_checks"]["enforcement_mode"] == "in_problem_constraints"

    # QdPipeline + QdAlgorithm の to_model() / save() / load() / run() も互換維持される
    qdp = QdPipeline([("solve", ClassicalExact())])
    qdp_model = qdp.to_model(name="qdp_alg")
    qdp_path = tmp_path / "qdp_alg.json"
    qdp_model.save(qdp_path)
    qdp_loaded = QdPipelineModel.load(qdp_path)
    res = qdp_loaded.run(MaxCutProblem.from_edge_list([(0, 1), (1, 2)]))
    assert res["solve"].problem_objective == pytest.approx(2.0)

    # QdPipeline に ApplicationEncodeStep 単体を入れた場合も adapter_id が to_model() で欠落せず直列化される
    enc_only = QdPipeline(
        [
            (
                "encode",
                ApplicationEncodeStep(
                    "maxcut.network_partition",
                    adapter_params={"constraint_mode": "constrained"},
                ),
            )
        ]
    )
    enc_model = enc_only.to_model(name="enc_only")
    assert enc_model.nodes[0].parameters["adapter_id"] == "maxcut.network_partition"


def test_algorithm_reuse_and_loop_feedback_model_consistency():
    alg = ClassicalExact()
    p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (0, 3)])
    r1 = alg.run(p1)
    r2 = alg.run(p2)
    assert r1.problem_objective == pytest.approx(2.0)
    assert r2.problem_objective == pytest.approx(4.0)
    assert r1.provenance["problem_fingerprint"] != r2.provenance["problem_fingerprint"]

    # loop_feedback=True を持つ QdPipelineModel.run() も AdvancedPipelineRuntime で正しく反復フィードバックする
    tp = TypedPipeline(name="loop_consistent")
    tp.add_step("s", "qudas.test.typed.vector_scale", parameters={"scale": 2.0})
    tp.set_loop(iterations=3, max_iterations=5, loop_feedback=True)
    assert tp.model.needs_advanced_runtime() is True
    assert tp.model.run([1.0, 2.0, 3.0]) == [4.0, 8.0, 12.0] or tp.model.run(
        [1.0, 2.0, 3.0]
    ) == [8.0, 16.0, 24.0]
    assert tp.model.run([1.0, 2.0, 3.0]) == [8.0, 16.0, 24.0]


# ---------------------------------------------------------------------
# A4: 定数項欠落の LOSSLESS 誤分類防止・IR・Gate・TSP 定数項
# ---------------------------------------------------------------------


def test_constant_offset_drop_is_not_marked_lossless_and_safe_convert_blocks():
    ir_zero = QdAnnealingIR(qubo={("x0", "x0"): 1.5, ("x0", "x1"): -2.0}, offset=0.0)
    q_zero, rep_zero = safe_convert(ir_zero, "annealing_ir", "qubo")
    assert rep_zero.kind == ConversionKind.LOSSLESS
    assert rep_zero.details["semantic_equivalence"] == "exact_energy"
    assert rep_zero.details["energy_lossless"] is True

    ir_shift = QdAnnealingIR(qubo={("x0", "x0"): 1.5, ("x0", "x1"): -2.0}, offset=3.25)
    # convert() は実行できるが、LOSSLESS ではなく APPROXIMATE (constant_shift_only) と記録する
    q_shift, rep_shift = convert(ir_shift, "annealing_ir", "qubo")
    assert rep_shift.kind == ConversionKind.APPROXIMATE
    assert rep_shift.details["semantic_equivalence"] == "constant_shift_only"
    assert rep_shift.details["energy_lossless"] is False
    assert rep_shift.details["argmin_preserved"] is True
    assert rep_shift.details["constant_offset_dropped"] == pytest.approx(3.25)

    # safe_convert() は定数項欠落時に無条件実行を拒否し、明示 opt-in のみ許可する
    with pytest.raises(ConversionError, match="constant-dropping"):
        safe_convert(ir_shift, "annealing_ir", "qubo")

    q_opt1, rep_opt1 = safe_convert(
        ir_shift, "annealing_ir", "qubo", allow_constant_shift=True
    )
    assert rep_opt1.kind == ConversionKind.APPROXIMATE
    assert q_opt1 == q_shift

    # PyQUBO で定数項が生じるケースも追跡されること
    pyqubo = pytest.importorskip("pyqubo")
    x0 = pyqubo.Binary("x0")
    expr = (x0 - 1) ** 2  # = -x0 + 1 (offset = 1)
    with pytest.raises(ConversionError, match="constant-dropping"):
        safe_convert(expr, "pyqubo", "qubo")
    _, rep_pq = safe_convert(expr, "pyqubo", "qubo", allow_constant_shift=True)
    assert rep_pq.kind == ConversionKind.APPROXIMATE
    assert rep_pq.details["constant_offset_dropped"] == pytest.approx(1.0)


def test_annealing_ir_pow_and_gate_executor_multimeasure_and_tsp_constant():
    ir = QdAnnealingIR(qubo={("x0", "x0"): 2.0}, offset=1.0)
    ir0 = ir**0
    assert ir0.qubo == {}
    assert ir0.offset == pytest.approx(1.0)
    with pytest.raises(ValueError):
        _ = ir**-1
    with pytest.raises(TypeError):
        _ = ir**True  # type: ignore[operator]
    with pytest.raises(ValueError):
        QdAnnealingIR().from_array(np.array([1.0, 2.0]))

    # QdGateExecutor multi-qubit measure without explicit clbits
    pytest.importorskip("qiskit")
    block = QdGateBlock(
        gates=[
            QdGateIR(gate="x", targets=[1]),
            QdGateIR(gate="measure", targets=[0, 1]),
        ],
        num_qubits=2,
        label="multi_m",
    )
    out = QdGateExecutor(
        provider="qiskit", provider_config={"shots": 64, "seed_simulator": 7}
    ).run(QdGateInput(blocks=[block]))
    # q1=1, q0=0 -> little_endian "10"
    assert set(out.results["multi_m"]["counts"].keys()) == {"10"}

    # TSPProblem の定数項が 2*n*P として保持され、実行可能巡回路で evaluate_energy == tour_length
    tsp = TSPProblem(distances=[[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    bf = tsp.classical_brute_force()
    assign = bf["solution"]["assignment"]
    assert tsp.evaluate_energy(assign) == pytest.approx(bf["objective"])
    ir_tsp = tsp.to_model("annealing_ir")
    bqm_tsp = tsp.to_model("dimod_bqm")
    assert verify_annealing_equivalence(
        ir_tsp, "annealing_ir", bqm_tsp, "dimod_bqm"
    ).passed


# ---------------------------------------------------------------------
# A5: 制約最適化の実行可能性判定の健全性（n > 14 での未検証・上界区別）
# ---------------------------------------------------------------------


def test_constraint_feasibility_soundness_for_large_instances():
    # K_16: 16頂点完全グラフ (edge weight=1), max edge sum=120, true max cut=64
    nodes = [f"n{i}" for i in range(16)]
    edges = [(nodes[i], nodes[j], 1.0) for i in range(16) for j in range(i + 1, 16)]
    adapter = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")

    # (a) 必要上界すら満たさない min_cut_weight=150 -> 健全に実行不可能と判定
    info_impossible = adapter.analyze_problem_feasibility(
        nodes, edges, {"min_cut_weight": 150.0}
    )
    assert info_impossible["structurally_feasible"] is False
    assert info_impossible["proof_scope"] == "necessary_bound_violated"

    # (b) 必要上界は通過するが n>14 で厳密検証未実施 (min_cut_weight=100 <= 120) -> None (未検証)
    info_unverified = adapter.analyze_problem_feasibility(
        nodes, edges, {"min_cut_weight": 100.0}
    )
    assert info_unverified["structurally_feasible"] is None
    assert info_unverified["proof_scope"] == "necessary_bound_passed_unverified"

    # Solver が違反解を返したとき、不完全検査で「構造的に実行不可能」と断定しないこと
    prob = adapter.to_problem(
        {"nodes": nodes, "edges": edges, "constraints": {"min_cut_weight": 100.0}}
    )
    bad_res = QdExperimentResult(
        solution={f"x{n}": 0 for n in nodes},
        objective_value=0.0,
        problem_objective=0.0,
        feasibility=False,
        algorithm="mock",
        backend="mock",
    )
    out = adapter.from_result(
        bad_res,
        app_input={
            "nodes": nodes,
            "edges": edges,
            "constraints": {"min_cut_weight": 100.0},
        },
        problem=prob,
    )
    assert out["feasibility"] is False
    assert out["constraint_checks"]["problem_structurally_feasible"] is None
    assert (
        out["constraint_checks"]["feasibility_status"]
        == "solver_no_feasible_solution_found_feasibility_unverified"
    )

    # Knapsack n=16: max_items=2, min_total_value=50 で上界=30 -> 健全に実行不可能
    ks_adapter = KnapsackResourceAllocationAdapter(constraint_mode="constrained")
    items16 = [
        {"name": f"it{i}", "value": 15 if i < 2 else 5, "weight": 2} for i in range(16)
    ]
    ks_imp = ks_adapter.analyze_problem_feasibility(
        items16, capacity=20, constraints={"max_items": 2, "min_total_value": 50}
    )
    assert ks_imp["structurally_feasible"] is False

    # 上界は通るが厳密判定不能 (n=16, min_total_value=10) -> None (未検証)
    ks_unv = ks_adapter.analyze_problem_feasibility(
        items16, capacity=20, constraints={"min_total_value": 10}
    )
    assert ks_unv["structurally_feasible"] is None
    assert ks_unv["proof_scope"] == "necessary_bound_passed_unverified"
