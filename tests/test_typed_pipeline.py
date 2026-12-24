"""Checkpoint 1: Typed Pipeline / DAG検証 / 制御フロー / 安全変換の単体・結合テスト。"""

from __future__ import annotations

import pytest

from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    make_artifact_contract,
    make_experiment_result_contract,
    make_ising_contract,
    make_problem_input_contract,
    make_qubo_contract,
)
from qudas.model.graph import ConversionGraph
from qudas.model.schema import ConversionKind
from qudas.pipeline import (
    ControlFlowSpec,
    QdPipeline,
    QdPipelineModel,
    TypedPipeline,
    TypedStep,
    default_registry,
    register_builtin,
)
from qudas.pipeline.artifacts import ArtifactBase, ClassicalArtifact, QuantumArtifact
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.blocks.base_block import BaseBlock
from qudas.pipeline.converter import ArtifactConverterRegistry
from qudas.problem import KnapsackProblem, MaxCutProblem
from qudas.result import QdExperimentResult


class _CustomQuantumArtifact(ArtifactBase):
    pass


class _CustomClassicalArtifact(ArtifactBase):
    pass


class _ApproxArtifact(ArtifactBase):
    pass


@register_builtin("qudas.test.typed.vector_scale")
class _VectorScaleStep(OptimizerStep):
    io_contract = StepIOContract(
        input_contract=DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="state_vector",
            python_types=(list,),
            shape=(3,),
            ndim=1,
            dtype="float",
            unit="rad",
            bit_order="little_endian",
        ),
        output_contract=DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="state_vector",
            python_types=(list,),
            shape=(3,),
            ndim=1,
            dtype="float",
            unit="rad",
            bit_order="little_endian",
        ),
    )

    def __init__(self, scale: float = 2.0, **kwargs):
        super().__init__()
        self.scale = float(scale)

    def optimize(self, X=None, y=None):
        return [float(v) * self.scale for v in X]


@register_builtin("qudas.test.typed.qubo_producer")
class _QuboProducerStep(OptimizerStep):
    io_contract = StepIOContract(
        input_contract=make_problem_input_contract(["maxcut"]),
        output_contract=make_qubo_contract(),
    )

    def optimize(self, X=None, y=None):
        return X.to_model("qubo")


@register_builtin("qudas.test.typed.ising_consumer")
class _IsingConsumerStep(OptimizerStep):
    io_contract = StepIOContract(
        input_contract=make_ising_contract(),
        output_contract=DataContract(
            layer=IOLayer.FRAMEWORK,
            data_kind="ising_summary",
            python_types=(dict,),
            role="summary",
        ),
    )

    def optimize(self, X=None, y=None):
        return {"num_linear": len(X["linear"]), "offset": X["offset"]}


@register_builtin("qudas.test.typed.extract_obj")
class _ExtractObjectiveStep(OptimizerStep):
    io_contract = StepIOContract(
        input_contract=make_experiment_result_contract(),
        output_contract=DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="scalar_metric",
            python_types=(float, int),
            dtype="number",
            role="objective",
        ),
    )

    def optimize(self, X=None, y=None):
        return float(X.problem_objective)


@register_builtin("qudas.test.typed.join_objectives")
class _JoinObjectivesStep(OptimizerStep):
    io_contract = StepIOContract(
        input_contract=DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="joined_list",
            python_types=(list,),
            shape=(2,),
            ndim=1,
        ),
        output_contract=DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="best_objective",
            python_types=(float,),
            dtype="float",
        ),
    )

    def optimize(self, X=None, y=None):
        return float(max(r.problem_objective for r in X))


def test_typed_pipeline_sequential_and_json_roundtrip(tmp_path):
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

    tp = TypedPipeline(name="maxcut_typed_seq")
    tp.add_step("solve", "qudas.algorithm.classical_exact")
    tp.add_step("score", "qudas.test.typed.extract_obj")
    tp.connect("solve", "score")

    report = tp.validate()
    assert report.valid, report.errors
    assert tp.run(p) == 2.0

    # JSON 保存・復元後も Contract が維持され再実行可能
    path = tmp_path / "typed_seq.json"
    tp.save(path)
    reloaded = TypedPipeline.load(path)
    assert reloaded.validate().valid
    assert reloaded.run(p) == 2.0


def test_typed_pipeline_detects_type_shape_unit_bit_order_and_schema_mismatches():
    # 1. 型不一致: ClassicalExact (output=QdExperimentResult) -> ClassicalExact (input=OptimizationProblem)
    bad_type = TypedPipeline(name="bad_type")
    bad_type.add_step("s1", "qudas.algorithm.classical_exact")
    bad_type.add_step("s2", "qudas.algorithm.classical_exact")
    bad_type.connect("s1", "s2")
    rep_type = bad_type.validate()
    assert not rep_type.valid
    assert any("Incompatible edge" in e for e in rep_type.errors)
    with pytest.raises(ContractViolationError):
        bad_type.run(MaxCutProblem.from_edge_list([(0, 1)]))

    # 2. 形状不一致: shape=(2,) -> shape=(3,)
    c_shape2 = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="state_vector",
        python_types=(list,),
        shape=(2,),
        ndim=1,
        dtype="float",
        unit="rad",
        bit_order="little_endian",
    )
    bad_shape = TypedPipeline(name="bad_shape")
    bad_shape.add_step(
        "p",
        "qudas.passthrough",
        input_contract=c_shape2,
        output_contract=c_shape2,
    )
    bad_shape.add_step("v", "qudas.test.typed.vector_scale")
    bad_shape.connect("p", "v")
    rep_shape = bad_shape.validate()
    assert not rep_shape.valid
    assert any("Shape" in e for e in rep_shape.errors)

    # 3. 単位・ビット順序不一致
    c_deg = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="state_vector",
        python_types=(list,),
        shape=(3,),
        ndim=1,
        dtype="float",
        unit="deg",
        bit_order="big_endian",
    )
    bad_sem = TypedPipeline(name="bad_sem")
    bad_sem.add_step(
        "p", "qudas.passthrough", input_contract=c_deg, output_contract=c_deg
    )
    bad_sem.add_step("v", "qudas.test.typed.vector_scale")
    bad_sem.connect("p", "v")
    rep_sem = bad_sem.validate()
    assert not rep_sem.valid
    assert any("Unit mismatch" in e for e in rep_sem.errors)
    assert any("Bit order mismatch" in e for e in rep_sem.errors)

    # 4. スキーマバージョン不一致
    c_v2 = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="state_vector",
        python_types=(list,),
        shape=(3,),
        ndim=1,
        dtype="float",
        unit="rad",
        bit_order="little_endian",
        schema_version="2.0.0",
    )
    bad_ver = TypedPipeline(name="bad_ver")
    bad_ver.add_step(
        "p", "qudas.passthrough", input_contract=c_v2, output_contract=c_v2
    )
    bad_ver.add_step("v", "qudas.test.typed.vector_scale")
    bad_ver.connect("p", "v")
    assert not bad_ver.validate().valid


def test_runtime_input_and_output_contract_enforcement():
    # 実行時: QAOA へ Knapsack を渡すと ContractViolationError
    tp = TypedPipeline(name="qaoa_only")
    tp.add_step(
        "qaoa", "qudas.algorithm.qaoa_qiskit", parameters={"shots": 32, "opt_steps": 1}
    )
    ks = KnapsackProblem(values=[10, 20], weights=[1, 2], capacity=2)
    with pytest.raises(ContractViolationError):
        tp.run(ks)

    # QdPipeline + TypedStep の実行時検証（入力・出力）
    in_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_list",
        python_types=(list,),
        shape=(2,),
        dtype="float",
    )
    out_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_list",
        python_types=(list,),
        shape=(2,),
        dtype="float",
    )
    bad_step = TypedStep(
        lambda x: [1.0, 2.0, 3.0],  # 出力 shape 違反
        StepIOContract(input_contract=in_c, output_contract=out_c),
        name="bad_out_step",
    )
    pipe = QdPipeline([("bad_out", bad_step)])
    with pytest.raises(ContractViolationError):
        pipe.optimize([0.5, 0.5])


def test_conversion_graph_safe_edge_conversion_and_unsupported_rejection():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])

    # allow_conversion=False (既定) では QUBO -> Ising 変換を暗黙適用しない
    no_conv = TypedPipeline(name="qubo_to_ising_no_conv")
    no_conv.add_step("q", "qudas.test.typed.qubo_producer")
    no_conv.add_step("i", "qudas.test.typed.ising_consumer")
    no_conv.connect("q", "i", allow_conversion=False)
    assert not no_conv.validate().valid

    # allow_conversion=True で LOSSLESS 変換 (qubo -> ising) が自動適用される
    with_conv = TypedPipeline(name="qubo_to_ising_ok")
    with_conv.add_step("q", "qudas.test.typed.qubo_producer")
    with_conv.add_step("i", "qudas.test.typed.ising_consumer")
    with_conv.connect("q", "i", allow_conversion=True)
    rep = with_conv.validate()
    assert rep.valid, rep.errors
    res = with_conv.run(p)
    assert res["num_linear"] == 3

    # gate <-> annealing (UNSUPPORTED) は allow_conversion=True でも必ず拒否
    from qudas.core.contract import (
        make_annealing_input_contract,
        make_gate_input_contract,
    )

    unsup = TypedPipeline(name="gate_to_annealing_unsup")
    unsup.add_step(
        "g",
        "qudas.passthrough",
        input_contract=make_gate_input_contract(),
        output_contract=make_gate_input_contract(),
    )
    unsup.add_step(
        "a",
        "qudas.passthrough",
        input_contract=make_annealing_input_contract(),
        output_contract=make_annealing_input_contract(),
    )
    unsup.connect("g", "a", allow_conversion=True)
    rep_unsup = unsup.validate()
    assert not rep_unsup.valid
    assert any("Unsupported" in e for e in rep_unsup.errors)

    # ConversionGraph.safe_convert が APPROXIMATE を無条件適用しないことを検証
    g = ConversionGraph()
    g.register("fmt_a", "fmt_b", ConversionKind.APPROXIMATE, converter=lambda x: x)
    from qudas.model.conversion import ConversionError

    with pytest.raises(ConversionError):
        g.safe_convert({"x": 1}, "fmt_a", "fmt_b")
    val, rep_ok = g.safe_convert({"x": 1}, "fmt_a", "fmt_b", allow_approximate=True)
    assert rep_ok.success and val == {"x": 1}


def test_artifact_converter_safe_convert_and_block_protection():
    ArtifactConverterRegistry.register(
        _CustomQuantumArtifact,
        _CustomClassicalArtifact,
        lambda a: _CustomClassicalArtifact(data={"value": float(a.data["raw"])}),
        kind=ConversionKind.LOSSLESS,
        name="custom_q_to_c",
    )
    ArtifactConverterRegistry.register(
        _CustomQuantumArtifact,
        _ApproxArtifact,
        lambda a: _ApproxArtifact(data={"approx": 0.0}),
        kind=ConversionKind.APPROXIMATE,
        name="custom_approx",
    )
    try:
        # 重複登録の曖昧性防止 (overwrite=False)
        with pytest.raises(ValueError, match="Ambiguous"):
            ArtifactConverterRegistry.register(
                _CustomQuantumArtifact,
                _CustomClassicalArtifact,
                lambda a: a,
                overwrite=False,
            )

        class _ClassicalBlock(BaseBlock):
            expected_input_type = _CustomClassicalArtifact

            def run(self, artifact):
                return _CustomClassicalArtifact(
                    data={"doubled": artifact.data["value"] * 2}
                )

        class _ApproxBlock(BaseBlock):
            expected_input_type = _ApproxArtifact

            def run(self, artifact):
                return artifact

        q_art = _CustomQuantumArtifact(data={"raw": 3.5})

        # LOSSLESS 変換付き Block は動作
        pipe_ok = QdPipeline([("blk", _ClassicalBlock())])
        out = pipe_ok.optimize(q_art)
        assert out["blk"].data["doubled"] == 7.0

        # APPROXIMATE 変換は無条件適用されない
        with pytest.raises(ContractViolationError):
            ArtifactConverterRegistry.safe_convert(q_art, _ApproxArtifact)
        pipe_approx = QdPipeline([("blk", _ApproxBlock())])
        with pytest.raises(ContractViolationError):
            pipe_approx.optimize(q_art)
        # allow_approximate=True を明示すれば実行可能
        converted = ArtifactConverterRegistry.safe_convert(
            q_art, _ApproxArtifact, allow_approximate=True
        )
        assert isinstance(converted, _ApproxArtifact)
    finally:
        ArtifactConverterRegistry.unregister(
            _CustomQuantumArtifact, _CustomClassicalArtifact
        )
        ArtifactConverterRegistry.unregister(_CustomQuantumArtifact, _ApproxArtifact)


def test_typed_control_flows_branch_parallel_subpipeline_and_loop():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

    # 1. Parallel + Join
    par = TypedPipeline(name="par_maxcut")
    par.add_step("c", "qudas.algorithm.classical_exact")
    par.add_step("d", "qudas.algorithm.annealing_dimod")
    par.add_step(
        "join",
        "qudas.test.typed.join_objectives",
        metadata={"role": "join", "join": "list"},
    )
    par.set_parallel([["c"], ["d"]], join="join")
    assert par.validate().valid
    assert par.run(p) == 2.0

    # Parallel Join 型不整合の検出（join='list' なのに float 契約）
    bad_par = TypedPipeline(name="bad_par")
    bad_par.add_step("c", "qudas.algorithm.classical_exact")
    bad_par.add_step("d", "qudas.algorithm.annealing_dimod")
    bad_par.add_step(
        "join",
        "qudas.passthrough",
        metadata={"role": "join", "join": "list"},
        input_contract=DataContract(
            layer=IOLayer.ALGORITHM, data_kind="scalar", python_types=(float,)
        ),
    )
    bad_par.set_parallel([["c"], ["d"]], join="join")
    assert not bad_par.validate().valid

    # 2. Branch + Join(last)
    br = TypedPipeline(name="br_maxcut")
    br.add_step("c", "qudas.algorithm.classical_exact")
    br.add_step("d", "qudas.algorithm.annealing_dimod")
    br.add_step(
        "j",
        "qudas.passthrough",
        metadata={"role": "join", "join": "last"},
    )
    br.set_branch(
        condition={"path": "context.use_classical", "equals": True},
        true_nodes=["c"],
        false_nodes=["d"],
        join="j",
    )
    br.model.context["use_classical"] = True
    assert br.validate().valid
    out_br = br.run(p)
    assert isinstance(out_br, QdExperimentResult)
    assert out_br.problem_objective == 2.0

    # 3. Sub-Pipeline 境界検証（正常 & 境界不整合）
    sub = TypedPipeline(
        name="sub_solver",
        input_contract=make_problem_input_contract(["maxcut"]),
        output_contract=make_experiment_result_contract(),
    )
    sub.add_step("solve", "qudas.algorithm.classical_exact")

    outer = TypedPipeline(name="outer_sub")
    outer.add_subpipeline("sub", sub)
    outer.add_step("score", "qudas.test.typed.extract_obj")
    outer.connect("sub", "score")
    assert outer.validate().valid
    assert outer.run(p) == 2.0

    bad_outer = TypedPipeline(name="bad_sub_boundary")
    bad_outer.add_subpipeline(
        "sub",
        sub,
        output_contract=DataContract(
            layer=IOLayer.ALGORITHM, data_kind="scalar", python_types=(float,)
        ),
    )
    assert not bad_outer.validate().valid

    # 4. Loop フィードバック互換検証（正常 vs 不整合）
    loop_ok = TypedPipeline(name="loop_ok")
    loop_ok.add_step("v1", "qudas.test.typed.vector_scale", parameters={"scale": 2.0})
    loop_ok.set_loop(iterations=3, max_iterations=5, loop_feedback=True)
    assert loop_ok.validate().valid
    assert loop_ok.run([1.0, 2.0, 3.0]) == [8.0, 16.0, 24.0]

    loop_bad = TypedPipeline(name="loop_bad")
    loop_bad.add_step("solve", "qudas.algorithm.classical_exact")
    loop_bad.set_loop(iterations=2, max_iterations=3, loop_feedback=True)
    rep_loop_bad = loop_bad.validate()
    assert not rep_loop_bad.valid
    assert any("Loop feedback mismatch" in e for e in rep_loop_bad.errors)


def test_untyped_steps_remain_backward_compatible_unless_strict():
    m = QdPipelineModel(name="untyped_legacy")
    m.add_node("a", "qudas.passthrough")
    m.add_node("b", "qudas.algorithm.classical_exact")
    m.add_edge("a", "b")
    assert m.validate_contracts(strict=False).valid
    assert not m.validate_contracts(strict=True).valid

    # 未型付け QdPipeline は従来どおり実行可能
    pipe = QdPipeline([("p", default_registry.create("qudas.passthrough"))])
    assert pipe.validate_contracts(strict=False).valid
    assert (
        not QdPipeline(
            [
                ("p", default_registry.create("qudas.passthrough")),
                ("s", default_registry.create("qudas.algorithm.classical_exact")),
            ]
        )
        .validate_contracts(strict=True)
        .valid
    )
