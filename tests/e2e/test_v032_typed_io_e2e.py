"""Qudas v0.3.2 Typed Pipeline / Application I/O / 3階層統合 E2E 検証。

E2E-A: MaxCut Application (3階層一気通貫・複数アルゴリズム切替・独立再評価)
E2E-B: Typed Pipeline (型/形状/意味/変換/Branch/Join/Loop/Sub-Pipeline/Parallel)
E2E-C: Pipeline Exchange (JSON 保存/復元/Contract検証/環境互換/秘密・未登録コード拒否)
E2E-D: ハイブリッド反復 (VQE風ゲート反復・FMQA風アニーリング反復の決定的ローカル検証)
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import numpy as np
import pytest

from qudas import (
    QdAnnealingBlock,
    QdAnnealingExecutor,
    QdAnnealingIR,
    QdAnnealingInput,
    QdGateBlock,
    QdGateExecutor,
    QdGateIR,
    QdGateInput,
    QdPipeline,
    QdPipelineModel,
)
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.application import MaxCutNetworkPartitionAdapter, get_application_adapter
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    make_annealing_input_contract,
    make_annealing_output_contract,
    make_artifact_contract,
    make_gate_input_contract,
    make_gate_output_contract,
)
from qudas.exchange import bitstring_to_assignment, normalize_framework_output
from qudas.pipeline import (
    AdvancedPipelineRuntime,
    ComponentRegistry,
    ControlFlowSpec,
    TypedPipeline,
    TypedStep,
    default_registry,
)
from qudas.pipeline.artifacts import ArtifactBase, ClassicalArtifact, QuantumArtifact
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.blocks.classical_block import ClassicalBlock
from qudas.pipeline.blocks.quantum_block import QuantumBlock
from qudas.model.schema import ConversionKind
from qudas.pipeline.converter import ArtifactConverterRegistry
from qudas.problem import KnapsackProblem, MaxCutProblem
from qudas.result.common import QdExperimentResult


def _isolated_registry() -> ComponentRegistry:
    reg = ComponentRegistry()
    reg._factories.update(default_registry._factories)
    reg._classes.update(default_registry._classes)
    return reg


# =====================================================================
# E2E-A: MaxCut Application
# =====================================================================


def test_e2e_a_maxcut_application_multi_algorithm_and_independent_reeval():
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = {
        "nodes": ["core", "edgeA", "edgeB", "edgeC"],
        "edges": [
            {"u": "core", "v": "edgeA", "weight": 3.0},
            {"u": "core", "v": "edgeB", "weight": 2.0},
            {"u": "edgeA", "v": "edgeC", "weight": 2.0},
            {"u": "edgeB", "v": "edgeC", "weight": 3.0},
        ],
        "constraints": {
            "min_cut_weight": 8.0,
            "min_group_size": 2,
            "must_separate": [["core", "edgeA"], ["edgeB", "edgeC"]],
            "must_group_together": [["core", "edgeC"]],
        },
    }

    # Application Input -> Problem（既存 MaxCutProblem を再利用）
    problem = adapter.to_problem(app_input)
    assert isinstance(problem, MaxCutProblem)
    assert problem.variables == ["xcore", "xedgeA", "xedgeB", "xedgeC"]

    algorithms = [
        ClassicalExact(),
        DimodExact(),
    ]
    try:
        import qiskit_aer  # noqa: F401

        algorithms.append(QAOA(p=1, shots=512, opt_steps=8, seed=42))
    except ImportError:
        pass

    outputs: List[Dict[str, Any]] = []
    for alg in algorithms:
        out = adapter.execute(app_input, alg)
        adapter.assert_valid_output(out, app_input=app_input, problem=problem)
        outputs.append(out)

        # 独立再評価：エッジ重みの合計・変数対応・制約充足
        assign = out["assignment"]
        assert set(assign.keys()) == {"core", "edgeA", "edgeB", "edgeC"}
        recomputed_cut = 0.0
        for e in app_input["edges"]:
            if assign[e["u"]] != assign[e["v"]]:
                recomputed_cut += e["weight"]
        assert out["cut_value"] == pytest.approx(recomputed_cut)

        # Problem 自身との独立検算
        var_assign = {f"x{n}": assign[str(n)] for n in app_input["nodes"]}
        assert problem.evaluate(var_assign) == pytest.approx(out["cut_value"])

        # Application Output は SDK 固有表現（bitstring/QuantumCircuit/SampleSet）を持たない
        raw_text = json.dumps(out)
        assert "counts" not in out
        assert "samples" not in out
        assert "QuantumCircuit" not in raw_text

    # ClassicalExact と DimodExact はともに最適カット値 10.0 を得て制約全充足
    assert outputs[0]["cut_value"] == pytest.approx(10.0)
    assert outputs[1]["cut_value"] == pytest.approx(10.0)
    assert outputs[0]["feasibility"] is True
    assert outputs[1]["feasibility"] is True
    assert set(outputs[0].keys()) == set(outputs[1].keys())

    # 制約違反ケース（満たせない min_cut_weight を設定すると feasibility=False で報告）
    hard_input = dict(app_input)
    hard_input["constraints"] = {"min_cut_weight": 999.0}
    hard_out = adapter.execute(hard_input, ClassicalExact())
    adapter.assert_valid_output(hard_out, app_input=hard_input)
    assert hard_out["feasibility"] is False
    assert hard_out["constraint_checks"]["violations"]


# =====================================================================
# E2E-B: Typed Pipeline (型/形状/意味/変換/制御フロー網羅)
# =====================================================================


def test_e2e_b_typed_pipeline_mismatches_and_conversions():
    reg = _isolated_registry()

    class VecProd(OptimizerStep):
        io_contract = StepIOContract(
            input_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="vector",
                python_types=(list,),
                shape=(2,),
                dtype="float",
                unit="radians",
            ),
            output_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="vector",
                python_types=(list,),
                shape=(2,),
                dtype="float",
                unit="radians",
            ),
        )

        def optimize(self, X=None, y=None):
            return [float(v) * 2.0 for v in X]

    class VecCons3(OptimizerStep):
        io_contract = StepIOContract(
            input_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="vector",
                python_types=(list,),
                shape=(3,),
                dtype="float",
                unit="radians",
            ),
            output_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="scalar",
                python_types=(float,),
                unit="energy",
            ),
        )

        def optimize(self, X=None, y=None):
            return float(sum(X))

    class EnergyVecCons(OptimizerStep):
        io_contract = StepIOContract(
            input_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="vector",
                python_types=(list,),
                shape=(2,),
                dtype="float",
                unit="energy",
            ),
            output_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="scalar",
                python_types=(float,),
                unit="energy",
            ),
        )

        def optimize(self, X=None, y=None):
            return float(sum(X))

    class GateInputPass(OptimizerStep):
        io_contract = StepIOContract(
            input_contract=make_gate_input_contract(bit_order="little_endian"),
            output_contract=make_gate_input_contract(bit_order="little_endian"),
        )

        def optimize(self, X=None, y=None):
            return X

    class AnnealingInputCons(OptimizerStep):
        io_contract = StepIOContract(
            input_contract=make_annealing_input_contract(),
            output_contract=make_annealing_output_contract(),
        )

        def optimize(self, X=None, y=None):
            raise AssertionError("Should never execute unsupported cross-paradigm edge")

    reg.register("test.vec_prod", cls=VecProd)
    reg.register("test.vec_cons3", cls=VecCons3)
    reg.register("test.energy_vec_cons", cls=EnergyVecCons)
    reg.register("test.gate_pass", cls=GateInputPass)
    reg.register("test.ann_cons", cls=AnnealingInputCons)

    # 1. 正常な Step 接続
    ok_pipe = TypedPipeline("ok_vec", registry=reg)
    ok_pipe.add_step("p1", "test.vec_prod")
    ok_pipe.add_step("p2", "test.vec_prod")
    ok_pipe.connect("p1", "p2")
    assert ok_pipe.validate().valid
    assert ok_pipe.run([1.0, 2.0]) == [4.0, 8.0]

    # 実行時の形状不一致も拒否
    with pytest.raises(ContractViolationError):
        ok_pipe.run([1.0, 2.0, 3.0])

    # 2. 形状不一致 (shape=(2,) -> shape=(3,))
    bad_shape = TypedPipeline("bad_shape", registry=reg)
    bad_shape.add_step("p1", "test.vec_prod")
    bad_shape.add_step("c3", "test.vec_cons3")
    bad_shape.connect("p1", "c3")
    rep_shape = bad_shape.validate()
    assert not rep_shape.valid
    assert any("Shape mismatch" in e for e in rep_shape.errors)

    # 3. 意味不一致 (unit="radians" vs unit="energy", bit_order="little_endian" vs "big_endian")
    bad_unit = TypedPipeline("bad_unit", registry=reg)
    bad_unit.add_step("p1", "test.vec_prod")
    bad_unit.add_step("ce", "test.energy_vec_cons")
    bad_unit.connect("p1", "ce")
    rep_unit = bad_unit.validate()
    assert not rep_unit.valid
    assert any("Unit mismatch" in e for e in rep_unit.errors)

    bad_bit = TypedPipeline("bad_bit_order", registry=reg)
    bad_bit.add_step("g_le", "test.gate_pass")
    bad_bit.add_step(
        "g_be",
        "qudas.passthrough",
        input_contract=make_gate_input_contract(bit_order="big_endian"),
        output_contract=make_gate_input_contract(bit_order="big_endian"),
    )
    bad_bit.connect("g_le", "g_be")
    rep_bit = bad_bit.validate()
    assert not rep_bit.valid
    assert any("Bit order mismatch" in e for e in rep_bit.errors)

    # 4. 型不一致 (vector -> MaxCutProblem)
    bad_type = TypedPipeline("bad_type", registry=reg)
    bad_type.add_step("p1", "test.vec_prod")
    bad_type.add_step("solve", "qudas.algorithm.classical_exact")
    bad_type.connect("p1", "solve")
    rep_type = bad_type.validate()
    assert not rep_type.valid
    assert any(
        "Data kind mismatch" in e or "Type mismatch" in e for e in rep_type.errors
    )

    # 5. Unsupported 変換 (gate_input <-> annealing_input)
    bad_conv = TypedPipeline("bad_conv", registry=reg)
    bad_conv.add_step("g", "test.gate_pass")
    bad_conv.add_step("a", "test.ann_cons")
    bad_conv.connect("g", "a", allow_conversion=True)
    rep_conv = bad_conv.validate()
    assert not rep_conv.valid
    assert any("Unsupported" in e for e in rep_conv.errors)

    # 6. Approximate Artifact 変換は無条件自動適用不可
    class ApproxSourceArt(ArtifactBase):
        pass

    class ApproxTargetArt(ArtifactBase):
        pass

    ArtifactConverterRegistry.register(
        ApproxSourceArt,
        ApproxTargetArt,
        lambda a: ApproxTargetArt(data=a.data, metadata=dict(a.metadata)),
        kind=ConversionKind.APPROXIMATE,
        overwrite=True,
    )
    try:
        c_src = make_artifact_contract("approx_src", artifact_type=ApproxSourceArt)
        c_tgt = make_artifact_contract("approx_tgt", artifact_type=ApproxTargetArt)
        approx_pipe = TypedPipeline("approx", registry=reg)
        approx_pipe.add_step(
            "s1",
            "qudas.passthrough",
            input_contract=c_src,
            output_contract=c_src,
        )
        approx_pipe.add_step(
            "s2",
            "qudas.passthrough",
            input_contract=c_tgt,
            output_contract=c_tgt,
        )
        approx_pipe.connect("s1", "s2", allow_conversion=True, allow_approximate=False)
        rep_approx = approx_pipe.validate()
        assert not rep_approx.valid
        assert any("approximate" in e.lower() for e in rep_approx.errors)

        # allow_approximate=True を明示すれば許可される
        approx_ok = TypedPipeline("approx_ok", registry=reg, allow_approximate=True)
        approx_ok.add_step(
            "s1",
            "qudas.passthrough",
            input_contract=c_src,
            output_contract=c_src,
        )
        approx_ok.add_step(
            "s2",
            "qudas.passthrough",
            input_contract=c_tgt,
            output_contract=c_tgt,
        )
        approx_ok.connect("s1", "s2", allow_conversion=True, allow_approximate=True)
        assert approx_ok.validate().valid
        res_approx = approx_ok.run(ApproxSourceArt(data={"x": 1}))
        assert isinstance(res_approx, ApproxTargetArt)
    finally:
        ArtifactConverterRegistry.unregister(ApproxSourceArt, ApproxTargetArt)


def test_e2e_b_control_flow_branch_join_loop_subpipeline_parallel():
    reg = _isolated_registry()
    mc_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="optimization_problem",
        python_types=(MaxCutProblem,),
        compatible_problem_ids=("maxcut",),
    )
    res_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="experiment_result",
        python_types=(QdExperimentResult,),
    )

    # 1. Diamond Branch -> (true / false) -> Join in graph mode (fix verification)
    br_graph = TypedPipeline("diamond_branch", registry=reg)
    br_graph.add_step(
        "br",
        "qudas.passthrough",
        input_contract=mc_c,
        output_contract=mc_c,
        metadata={
            "role": "branch",
            "condition": {"path": "context.use_dimod", "equals": True},
        },
    )
    br_graph.add_step(
        "t",
        "qudas.algorithm.annealing_dimod",
        input_contract=mc_c,
        output_contract=res_c,
    )
    br_graph.add_step(
        "f",
        "qudas.algorithm.classical_exact",
        input_contract=mc_c,
        output_contract=res_c,
    )
    br_graph.add_step(
        "j",
        "qudas.passthrough",
        input_contract=res_c,
        output_contract=res_c,
        metadata={"role": "join", "join": "last"},
    )
    br_graph.connect("br", "t", label="true")
    br_graph.connect("br", "f", label="false")
    br_graph.connect("t", "j")
    br_graph.connect("f", "j")
    assert br_graph.validate().valid

    prob = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    br_graph.model.context["use_dimod"] = True
    out_true = br_graph.run(prob)
    assert isinstance(out_true, QdExperimentResult)
    assert out_true.algorithm == "annealing.dimod_exact"
    assert out_true.problem_objective == pytest.approx(2.0)

    br_graph.model.context["use_dimod"] = False
    out_false = br_graph.run(prob)
    assert out_false.algorithm == "classical.exact"
    assert out_false.problem_objective == pytest.approx(2.0)

    # 2. Sub-Pipeline（外側・内側の契約整合と不整合検出）
    inner = TypedPipeline(
        "inner_solve", registry=reg, input_contract=mc_c, output_contract=res_c
    )
    inner.add_step("solve", "qudas.algorithm.classical_exact")

    outer = TypedPipeline("outer", registry=reg, input_contract=mc_c)
    outer.add_subpipeline("sub", inner, input_contract=mc_c, output_contract=res_c)
    outer.add_step(
        "dec",
        "qudas.application.decode",
        parameters={"adapter_id": "maxcut.network_partition"},
    )
    outer.connect("sub", "dec")
    assert outer.validate().valid
    outer.model.context["problem"] = prob
    outer.model.context["application_input"] = {
        "nodes": [0, 1, 2],
        "edges": [(0, 1), (1, 2), (2, 0)],
    }
    sub_out = outer.run(prob)
    assert sub_out["cut_value"] == pytest.approx(2.0)

    # 境界契約が矛盾する Sub-Pipeline は拒否
    bad_outer = TypedPipeline("bad_outer", registry=reg)
    bad_outer.add_subpipeline(
        "sub",
        inner,
        input_contract=DataContract(layer=IOLayer.APPLICATION, data_kind="wrong_kind"),
    )
    assert not bad_outer.validate().valid

    # 3. Parallel + Join (list)
    par = TypedPipeline("par_compare", registry=reg, input_contract=mc_c)
    par.add_step("c", "qudas.algorithm.classical_exact")
    par.add_step("d", "qudas.algorithm.annealing_dimod")
    par.add_step(
        "join_list",
        "qudas.passthrough",
        input_contract=DataContract(
            layer=IOLayer.ALGORITHM, data_kind="joined_list", python_types=(list,)
        ),
        metadata={"role": "join", "join": "list"},
    )
    par.set_parallel([["c"], ["d"]], join="join_list")
    assert par.validate().valid
    par_out = par.run(prob, parallel_workers=2)
    assert len(par_out) == 2
    assert all(r.problem_objective == pytest.approx(2.0) for r in par_out)

    # Parallel join 契約不整合 (join="list" なのに dict を期待)
    bad_par = TypedPipeline("bad_par_join", registry=reg, input_contract=mc_c)
    bad_par.add_step("c", "qudas.algorithm.classical_exact")
    bad_par.add_step("d", "qudas.algorithm.annealing_dimod")
    bad_par.add_step(
        "join_bad",
        "qudas.passthrough",
        input_contract=DataContract(
            layer=IOLayer.ALGORITHM, data_kind="joined_dict", python_types=(dict,)
        ),
        metadata={"role": "join", "join": "list"},
    )
    bad_par.set_parallel([["c"], ["d"]], join="join_bad")
    assert not bad_par.validate().valid

    # 4. Loop フィードバック契約検証（適合 / 不適合）
    int_c = DataContract(
        layer=IOLayer.ALGORITHM, data_kind="counter", python_types=(int,)
    )
    str_c = DataContract(layer=IOLayer.ALGORITHM, data_kind="text", python_types=(str,))

    class Inc(OptimizerStep):
        io_contract = StepIOContract(int_c, int_c)

        def optimize(self, X=None, y=None):
            return int(X) + 1

    class IntToStr(OptimizerStep):
        io_contract = StepIOContract(int_c, str_c)

        def optimize(self, X=None, y=None):
            return str(X)

    reg.register("test.inc", cls=Inc)
    reg.register("test.int2str", cls=IntToStr)

    loop_ok = TypedPipeline("loop_ok", registry=reg)
    loop_ok.add_step("inc1", "test.inc")
    loop_ok.add_step("inc2", "test.inc")
    loop_ok.connect("inc1", "inc2")
    loop_ok.set_loop(
        iterations=10,
        max_iterations=3,
        terminate_when={"path": "value", "op": "ge", "value": 10},
    )
    assert loop_ok.validate().valid
    assert loop_ok.run(0) == 6

    loop_bad = TypedPipeline("loop_bad", registry=reg)
    loop_bad.add_step("inc", "test.inc")
    loop_bad.add_step("to_str", "test.int2str")
    loop_bad.connect("inc", "to_str")
    loop_bad.set_loop(iterations=3)
    rep_loop_bad = loop_bad.validate()
    assert not rep_loop_bad.valid
    assert any("Loop feedback mismatch" in e for e in rep_loop_bad.errors)


# =====================================================================
# E2E-C: Pipeline Exchange (Checkpoint 4)
# =====================================================================


def test_e2e_c_pipeline_exchange_save_reload_validate_and_security(tmp_path):
    adapter = get_application_adapter("maxcut.network_partition")
    app_input = {
        "nodes": [0, 1, 2, 3],
        "edges": [(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0), (3, 0, 2.0)],
        "constraints": {"min_group_size": 2},
    }

    # Pattern A: 3階層 Pipeline Model の JSON 保存 -> 別環境想定でロード -> 検証 -> 実行
    model = adapter.build_pipeline_model(DimodExact())
    assert model.validate() == []
    assert model.validate_contracts().valid
    assert "qudas_version" in model.execution_requirements
    assert model.backend_capabilities["algorithm_id"] == "annealing.dimod_exact"

    path_3layer = tmp_path / "maxcut_3layer_pipeline.json"
    model.save(path_3layer)

    raw_json = json.loads(path_3layer.read_text(encoding="utf-8"))
    assert raw_json["model_type"] == "pipeline"
    assert (
        raw_json["payload"]["input_schema"]["x-qudas-contract"]["layer"]
        == "application"
    )
    assert (
        raw_json["payload"]["output_schema"]["x-qudas-contract"]["layer"]
        == "application"
    )

    loaded = QdPipelineModel.load(path_3layer)
    assert loaded.validate() == []
    assert loaded.validate_contracts().valid
    env_check = loaded.check_environment_compatibility()
    assert env_check["compatible"] is True
    assert env_check["missing_components"] == []
    assert env_check["missing_algorithms"] == []
    assert env_check["missing_adapters"] == []

    expected_out = model.run(app_input)
    restored_out = loaded.run(app_input)
    assert restored_out["cut_value"] == expected_out["cut_value"] == pytest.approx(8.0)
    assert restored_out["groups"] == expected_out["groups"]
    adapter.assert_valid_output(restored_out, app_input=app_input)

    # Pattern B (Checkpoint 4 手順 1-7):
    # 型付き Algorithm Pipeline を保存 -> JSON 復元 -> Contract/Component/Algorithm 解決
    # -> Problem 入力実行 -> 共通 QdExperimentResult 取得 -> Application Output 復元
    alg_pipe = QdPipeline([("solver", DimodExact())])
    alg_model = alg_pipe.to_model(name="dimod_typed_model")
    path_alg = tmp_path / "alg_typed_pipeline.json"
    alg_model.save(path_alg)

    loaded_alg = QdPipelineModel.load(path_alg)
    assert loaded_alg.validate() == []
    assert loaded_alg.validate_contracts().valid
    assert loaded_alg.check_environment_compatibility()["compatible"] is True

    problem = adapter.to_problem(app_input)
    alg_results = loaded_alg.run(problem, mode="optimize")
    common_result = alg_results["solver"]
    assert isinstance(common_result, QdExperimentResult)
    app_out_from_common = adapter.from_result(
        common_result, app_input=app_input, problem=problem
    )
    assert app_out_from_common["cut_value"] == pytest.approx(8.0)
    assert app_out_from_common["feasibility"] is True

    # 異環境互換性エラー検出（存在しない Python 要件 / 依存）
    incompat = QdPipelineModel.load(path_3layer)
    incompat.execution_requirements["python"] = ">=99.0"
    incompat.dependencies.append("nonexistent_qpu_sdk")
    incompat_rep = incompat.check_environment_compatibility()
    assert incompat_rep["compatible"] is False
    assert "nonexistent_qpu_sdk" in incompat_rep["missing_dependencies"]
    assert incompat_rep["incompatible_requirements"]

    # 未登録コード・任意実行の拒否
    tampered = json.loads(path_3layer.read_text(encoding="utf-8"))
    tampered["payload"]["nodes"][1]["type_id"] = "evil.arbitrary.python_exec"
    tampered_path = tmp_path / "tampered_unregistered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    loaded_tampered = QdPipelineModel.load(tampered_path)
    assert any("Unregistered" in e for e in loaded_tampered.validate())
    with pytest.raises(ValueError):
        loaded_tampered.materialize()
    with pytest.raises(RuntimeError):
        loaded_tampered.run(app_input)

    # 秘密情報の保存拒否およびロード後検証での拒否
    secret_model = adapter.build_pipeline_model(ClassicalExact())
    secret_model.parameters["api_key"] = "do-not-save-me"
    with pytest.raises(ValueError, match="secret"):
        secret_model.save(tmp_path / "secret.json")

    tampered_sec = json.loads(path_3layer.read_text(encoding="utf-8"))
    tampered_sec["payload"]["nodes"][0]["parameters"]["token"] = "leaked-token"
    sec_path = tmp_path / "tampered_secret.json"
    sec_path.write_text(json.dumps(tampered_sec), encoding="utf-8")
    loaded_sec = QdPipelineModel.load(sec_path)
    assert any("secret" in e or "token" in e for e in loaded_sec.validate())
    with pytest.raises(ValueError):
        loaded_sec.materialize()
    with pytest.raises(RuntimeError):
        loaded_sec.run(app_input)


# =====================================================================
# E2E-D: ハイブリッド反復 (VQE風 & FMQA風)
# =====================================================================


def test_e2e_d_hybrid_vqe_loop_with_typed_contracts():
    """VQE風ハイブリッド反復: 古典パラメータ <-> ゲート量子回路評価 (1-qubit <Z> = cos(theta))."""
    reg = _isolated_registry()

    param_contract = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="vqe_state",
        python_types=(dict,),
        role="variational_params",
        unit="radians",
        bit_order="little_endian",
        schema={
            "type": "object",
            "required": ["theta", "history"],
            "properties": {
                "theta": {"type": "number"},
                "history": {"type": "array"},
            },
        },
    )
    eval_contract = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="vqe_eval",
        python_types=(dict,),
        role="quantum_expectation",
        unit="energy",
        bit_order="little_endian",
        schema={
            "type": "object",
            "required": ["theta", "energy", "counts", "history"],
            "properties": {
                "theta": {"type": "number"},
                "energy": {"type": "number"},
                "counts": {"type": "object"},
                "history": {"type": "array"},
            },
        },
    )

    try:
        import qiskit_aer  # noqa: F401

        has_aer = True
    except ImportError:
        has_aer = False

    class VQEQuantumEvalStep(OptimizerStep):
        io_contract = StepIOContract(param_contract, eval_contract)

        def optimize(self, X=None, y=None):
            theta = float(X["theta"])
            block = QdGateBlock(
                gates=[QdGateIR("ry", targets=[0], params=[theta])],
                num_qubits=1,
                label="vqe_ry",
            )
            gate_in = QdGateInput(blocks=[block])
            make_gate_input_contract(bit_order="little_endian").assert_valid(gate_in)

            if has_aer:
                executor = QdGateExecutor(
                    provider="qiskit",
                    provider_config={"shots": 512, "seed_simulator": 42},
                )
                gate_out = executor.run(gate_in)
                make_gate_output_contract(bit_order="little_endian").assert_valid(
                    gate_out
                )
                counts = gate_out.results["vqe_ry"]["counts"]
                shots = sum(counts.values())
                exp_z = (
                    sum((1 if b[-1] == "0" else -1) * c for b, c in counts.items())
                    / shots
                )
            else:
                # qiskit_aer 不在環境でも決定的なボルン確率で Gate Output 形式を再現
                p0 = math.cos(theta / 2.0) ** 2
                n0 = int(round(512 * p0))
                counts = {"0": n0, "1": 512 - n0}
                exp_z = (n0 - (512 - n0)) / 512.0

            ctx = self.get_context() if hasattr(self, "get_context") else {}
            ctx["last_energy"] = exp_z
            history = list(X["history"]) + [{"theta": theta, "energy": exp_z}]
            return {
                "theta": theta,
                "energy": float(exp_z),
                "counts": counts,
                "history": history,
            }

    class VQEClassicalUpdateStep(OptimizerStep):
        io_contract = StepIOContract(eval_contract, param_contract)

        def __init__(self, lr: float = 0.6) -> None:
            super().__init__()
            self.lr = float(lr)

        def optimize(self, X=None, y=None):
            theta = float(X["theta"])
            # <Z>(theta) = cos(theta) の勾配 d/dtheta cos(theta) = -sin(theta)
            grad = -math.sin(theta)
            new_theta = theta - self.lr * grad
            return {
                "theta": float(new_theta),
                "history": list(X["history"]),
            }

    reg.register("test.vqe_q_eval", cls=VQEQuantumEvalStep)
    reg.register("test.vqe_c_update", cls=VQEClassicalUpdateStep)

    vqe_pipe = TypedPipeline("vqe_hybrid", registry=reg)
    vqe_pipe.add_step("quantum_eval", "test.vqe_q_eval")
    vqe_pipe.add_step("classical_update", "test.vqe_c_update", parameters={"lr": 0.7})
    vqe_pipe.connect("quantum_eval", "classical_update")
    vqe_pipe.set_loop(
        iterations=8,
        max_iterations=8,
        terminate_when={"path": "context.last_energy", "op": "le", "value": -0.95},
    )

    rep = vqe_pipe.validate()
    assert rep.valid, rep.errors
    assert rep.control_flow_checks["loop_feedback_compatible"] is True

    # 初期 theta=0.8 (cos(0.8) ≈ +0.7) -> 反復で pi 方向へ進み <Z> が -1 付近へ低下
    final_state = vqe_pipe.run({"theta": 0.8, "history": []})
    energies = [entry["energy"] for entry in final_state["history"]]
    assert len(energies) >= 2
    assert energies[-1] < energies[0]
    assert energies[-1] < -0.90

    # ArtifactConverterRegistry + QdPipeline (BaseBlock) を使った VQE 1サイクルの型付き変換も確認
    def q_to_c(art: QuantumArtifact) -> ClassicalArtifact:
        counts = art.data.results["vqe_ry"]["counts"]
        shots = sum(counts.values())
        exp_z = sum((1 if b[-1] == "0" else -1) * c for b, c in counts.items()) / shots
        return ClassicalArtifact(data=float(exp_z), metadata={"unit": "energy"})

    ArtifactConverterRegistry.register(
        QuantumArtifact,
        ClassicalArtifact,
        q_to_c,
        kind=ConversionKind.LOSSLESS,
        overwrite=True,
    )
    try:
        q_block = QuantumBlock(
            QdGateInput(
                blocks=[
                    QdGateBlock(
                        gates=[QdGateIR("ry", targets=[0], params=[math.pi])],
                        num_qubits=1,
                        label="vqe_ry",
                    )
                ]
            ),
            lambda: QdGateExecutor(
                provider="qiskit" if has_aer else "default",
                provider_config={"shots": 256, "seed_simulator": 42},
            ),
        )
        c_block = ClassicalBlock(lambda e: float(e) * 1.0)
        seq_pipe = QdPipeline([("q", q_block), ("c", c_block)])
        assert seq_pipe.validate_contracts().valid
        seq_res = seq_pipe.optimize(QuantumArtifact(data=None))
        assert isinstance(seq_res["c"], ClassicalArtifact)
    finally:
        ArtifactConverterRegistry.unregister(QuantumArtifact, ClassicalArtifact)


def test_e2e_d_hybrid_fmqa_loop_with_annealing_executor():
    """FMQA風ハイブリッド反復: 代理QUBO構築 -> QdAnnealingExecutor -> ブラックボックス評価 -> 更新。"""
    reg = _isolated_registry()

    dataset_contract = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="fmqa_dataset",
        python_types=(dict,),
        role="surrogate_dataset",
        bit_order="variable_keyed",
        schema={
            "type": "object",
            "required": ["X", "y", "variables", "best_y"],
            "properties": {
                "X": {"type": "array"},
                "y": {"type": "array"},
                "variables": {"type": "array"},
                "best_y": {"type": "number"},
            },
        },
    )
    qubo_payload_contract = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="fmqa_qubo_step",
        python_types=(dict,),
        role="annealing_ir_payload",
        unit="energy",
        bit_order="variable_keyed",
    )
    ann_out_contract = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="fmqa_anneal_result",
        python_types=(dict,),
        role="annealing_candidate",
        bit_order="variable_keyed",
    )

    # 未知ブラックボックス関数: 最適解 x = [1, 0, 1] で最小値 0.0
    def blackbox(vec: List[int]) -> float:
        target = [1, 0, 1]
        return float(sum((int(a) - int(b)) ** 2 for a, b in zip(vec, target)))

    class SurrogateFitAndQuboStep(OptimizerStep):
        io_contract = StepIOContract(dataset_contract, qubo_payload_contract)

        def optimize(self, X=None, y=None):
            X_mat = np.asarray(X["X"], dtype=float)
            y_vec = np.asarray(X["y"], dtype=float)
            vars_list = list(X["variables"])
            d = len(vars_list)

            # QUBO 基底設計行列 [x_0, ..., x_{d-1}, x_i*x_j (i<j), 1] を最小二乗で適合
            cols = [X_mat[:, i] for i in range(d)]
            pairs = []
            for i in range(d):
                for j in range(i + 1, d):
                    cols.append(X_mat[:, i] * X_mat[:, j])
                    pairs.append((i, j))
            cols.append(np.ones(len(X_mat)))
            phi = np.column_stack(cols)
            lam = 1e-4
            coef = np.linalg.solve(
                phi.T @ phi + lam * np.eye(phi.shape[1]), phi.T @ y_vec
            )

            qubo: Dict[tuple, float] = {}
            for i in range(d):
                qubo[(vars_list[i], vars_list[i])] = float(coef[i])
            for idx, (i, j) in enumerate(pairs):
                qubo[(vars_list[i], vars_list[j])] = float(coef[d + idx])
            offset = float(coef[-1])

            ir = QdAnnealingIR(qubo=qubo, offset=offset)
            return {
                "ir": ir,
                "dataset": dict(X),
            }

    class AnnealingSolveStep(OptimizerStep):
        io_contract = StepIOContract(qubo_payload_contract, ann_out_contract)

        def optimize(self, X=None, y=None):
            ir: QdAnnealingIR = X["ir"]
            ann_in = QdAnnealingInput(blocks=[QdAnnealingBlock(ir, label="fmqa")])
            make_annealing_input_contract().assert_valid(ann_in)
            ann_out = QdAnnealingExecutor(provider="dimod").run(ann_in)
            norm = normalize_framework_output(
                ann_out, variables=X["dataset"]["variables"], algorithm="fmqa.dimod"
            )
            return {
                "candidate": dict(norm.solution),
                "surrogate_energy": norm.minimized_energy,
                "dataset": dict(X["dataset"]),
            }

    class BlackboxUpdateStep(OptimizerStep):
        io_contract = StepIOContract(ann_out_contract, dataset_contract)

        def optimize(self, X=None, y=None):
            ds = dict(X["dataset"])
            vars_list = list(ds["variables"])
            cand = X["candidate"]
            vec = [int(cand[v]) for v in vars_list]

            # 既探索ベクトルなら 1 bit 決定的に反転して多様化
            existing = {tuple(int(b) for b in row) for row in ds["X"]}
            if tuple(vec) in existing:
                for i in range(len(vec)):
                    flipped = list(vec)
                    flipped[i] = 1 - flipped[i]
                    if tuple(flipped) not in existing:
                        vec = flipped
                        break

            val = blackbox(vec)
            new_X = list(ds["X"]) + [vec]
            new_y = list(ds["y"]) + [val]
            best_y = float(min(new_y))

            ctx = self.get_context() if hasattr(self, "get_context") else {}
            ctx["best_y"] = best_y
            return {
                "X": new_X,
                "y": new_y,
                "variables": vars_list,
                "best_y": best_y,
            }

    reg.register("test.fmqa_fit", cls=SurrogateFitAndQuboStep)
    reg.register("test.fmqa_anneal", cls=AnnealingSolveStep)
    reg.register("test.fmqa_update", cls=BlackboxUpdateStep)

    fmqa_pipe = TypedPipeline("fmqa_hybrid", registry=reg)
    fmqa_pipe.add_step("fit_qubo", "test.fmqa_fit")
    fmqa_pipe.add_step("anneal", "test.fmqa_anneal")
    fmqa_pipe.add_step("eval_update", "test.fmqa_update")
    fmqa_pipe.connect("fit_qubo", "anneal")
    fmqa_pipe.connect("anneal", "eval_update")
    fmqa_pipe.set_loop(
        iterations=6,
        max_iterations=6,
        terminate_when={"path": "context.best_y", "op": "le", "value": 0.0},
    )

    rep = fmqa_pipe.validate()
    assert rep.valid, rep.errors
    assert rep.control_flow_checks["loop_feedback_compatible"] is True

    init_X = [
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 0],
        [1, 1, 0],
    ]
    init_y = [blackbox(row) for row in init_X]
    init_best = min(init_y)  # 1.0
    final_ds = fmqa_pipe.run(
        {
            "X": init_X,
            "y": init_y,
            "variables": ["x0", "x1", "x2"],
            "best_y": init_best,
        }
    )
    assert len(final_ds["X"]) > len(init_X)
    assert final_ds["best_y"] <= init_best
    assert final_ds["best_y"] == pytest.approx(0.0)
