"""Checkpoint 3: Framework I/O 整合性（定数項・符号・変数順・ビット順・正規化・意味保存）の検証。"""

from __future__ import annotations

import pytest

from qudas import (
    QdAnnealingBlock,
    QdAnnealingExecutor,
    QdAnnealingIR,
    QdAnnealingInput,
    QdAnnealingOutput,
    QdGateBlock,
    QdGateExecutor,
    QdGateIR,
    QdGateInput,
    QdGateOutput,
    QdPipelineModel,
)
from qudas.algorithms import DimodExact
from qudas.api import solve
from qudas.core.contract import (
    ContractViolationError,
    make_annealing_input_contract,
    make_annealing_output_contract,
    make_gate_input_contract,
    make_gate_output_contract,
)
from qudas.exchange import (
    bitstring_to_assignment,
    check_conversion,
    convert,
    normalize_framework_output,
    verify_framework_output_contract,
    verify_ising_energy,
    verify_measurement_objective_correspondence,
    verify_pipeline_types,
    verify_qubo_energy,
    verify_qubo_equivalence,
)
from qudas.model.conversion import ConversionError
from qudas.problem import KnapsackProblem, MaxCutProblem


def test_qubo_constant_offset_preserved_across_ir_dimod_ising_and_runner():
    # KnapsackProblem のペナルティ定数 P*C^2 が落ちずに保持されることを検証
    ks = KnapsackProblem(values=[10, 15, 20], weights=[2, 3, 4], capacity=5)
    expected_const = ks.penalty * (ks.capacity**2)
    assert ks.constant == pytest.approx(expected_const)

    ir = ks.to_model("annealing_ir")
    assert isinstance(ir, QdAnnealingIR)
    assert ir.offset == pytest.approx(expected_const)

    bqm = ks.to_model("dimod_bqm")
    assert float(bqm.offset) == pytest.approx(expected_const)

    # IR <-> BQM <-> Ising の意味保存（定数項・エネルギー一致）
    ir_back = QdAnnealingIR().from_dimod_bqm(bqm)
    assert ir_back.offset == pytest.approx(expected_const)

    ising, rep1 = convert(ir, "annealing_ir", "ising")
    assert rep1.success
    assert ising["vartype"] == "SPIN"
    ir_from_ising, rep2 = convert(ising, "ising", "annealing_ir")
    assert rep2.success
    assert verify_qubo_equivalence(
        ir.qubo,
        ir_from_ising.qubo,
        constant_a=ir.offset,
        constant_b=ir_from_ising.offset,
    ).passed

    # 同一最適解で QUBO エネルギーと Ising エネルギー・最小化結果が一致
    res = solve(ks, DimodExact())
    assert res.problem_objective == pytest.approx(25.0)
    assert res.minimized_energy == pytest.approx(-25.0)
    assert res.provenance["constant_offset"] == pytest.approx(expected_const)
    assert res.provenance["bit_order"] == "variable_keyed"
    assert res.resources.shots is not None and res.resources.shots >= 1

    # QdAnnealingExecutor 直接実行でも offset を保持
    exec_out = QdAnnealingExecutor(provider="dimod").run(
        QdAnnealingInput(blocks=[QdAnnealingBlock(ir, label="block0")])
    )
    assert exec_out.results["block0"]["energy"] == pytest.approx(-25.0)
    assert exec_out.results["block0"]["bit_order"] == "variable_keyed"
    assert exec_out.results["block0"]["num_reads"] >= 1


def test_qubo_sign_maxcut_vs_minimize_energy():
    mc = MaxCutProblem.from_edge_list([(0, 1, 2.0), (1, 2, 3.0)])
    assert mc.sense == "maximize"
    sol = {"x0": 0, "x1": 1, "x2": 0}
    # カット重み = 2 + 3 = 5.0、QUBO エネルギー = -5.0
    assert mc.evaluate(sol) == pytest.approx(5.0)
    assert mc.evaluate_energy(sol) == pytest.approx(-5.0)
    assert verify_qubo_energy(
        mc.to_model("qubo"), sol, -5.0, constant=mc.constant
    ).passed

    ising, _ = convert(mc.to_model("qubo"), "qubo", "ising")
    spin_assign = {k: (1 if v == 1 else -1) for k, v in sol.items()}
    assert verify_ising_energy(
        ising["linear"], ising["quadratic"], ising["offset"], spin_assign, -5.0
    ).passed


def test_bit_order_variable_order_and_measurement_objective_correspondence():
    # 非対称グラフ（重み差あり）で little_endian vs big_endian の違いを明確検証
    mc = MaxCutProblem.from_edge_list([(0, 1, 5.0), (1, 2, 1.0)], nodes=[0, 1, 2])
    assert mc.variables == ["x0", "x1", "x2"]

    # little_endian "010" -> x0=0, x1=1, x2=0 -> cut=(0,1)+(1,2)=6.0
    a_le = bitstring_to_assignment("010", mc.variables, bit_order="little_endian")
    assert a_le == {"x0": 0, "x1": 1, "x2": 0}
    assert mc.evaluate(a_le) == pytest.approx(6.0)

    # little_endian "001" -> x0=1, x1=0, x2=0 -> cut=(0,1)=5.0
    a_le_001 = bitstring_to_assignment("001", mc.variables, bit_order="little_endian")
    assert a_le_001 == {"x0": 1, "x1": 0, "x2": 0}
    assert mc.evaluate(a_le_001) == pytest.approx(5.0)

    # big_endian "001" -> x0=0, x1=0, x2=1 -> cut=(1,2)=1.0
    a_be_001 = bitstring_to_assignment("001", mc.variables, bit_order="big_endian")
    assert a_be_001 == {"x0": 0, "x1": 0, "x2": 1}
    assert mc.evaluate(a_be_001) == pytest.approx(1.0)

    counts = {"001": 75, "010": 25}
    # 期待値 (little_endian): 0.75*5.0 + 0.25*6.0 = 5.25
    corr_le = verify_measurement_objective_correspondence(
        counts, mc, bit_order="little_endian", expected_expectation=5.25
    )
    assert corr_le.passed, corr_le.message
    assert corr_le.details["top_objective"] == pytest.approx(5.0)

    # 誤って big_endian を期待値 5.25 と比較すると不一致を検出
    corr_wrong = verify_measurement_objective_correspondence(
        counts, mc, bit_order="big_endian", expected_expectation=5.25
    )
    assert not corr_wrong.passed


def test_normalize_gate_and_annealing_framework_outputs():
    mc = MaxCutProblem.from_edge_list([(0, 1, 5.0), (1, 2, 1.0)], nodes=[0, 1, 2])

    gate_out = QdGateOutput(
        {
            "block0": {
                "counts": {"010": 80, "001": 20},
                "shots": 100,
                "bit_order": "little_endian",
                "device": "qiskit_aer",
            }
        }
    )
    assert verify_framework_output_contract(gate_out, bit_order="little_endian").passed
    assert not verify_framework_output_contract(gate_out, bit_order="big_endian").passed

    norm_gate = normalize_framework_output(
        gate_out, problem=mc, algorithm="qaoa.qiskit", elapsed_s=0.05
    )
    assert norm_gate.solution == {"x0": 0, "x1": 1, "x2": 0}
    assert norm_gate.problem_objective == pytest.approx(6.0)
    assert norm_gate.resources.num_qubits == 3
    assert norm_gate.resources.shots == 100
    assert norm_gate.timing.total_s == pytest.approx(0.05)
    assert norm_gate.provenance["bit_order"] == "little_endian"
    assert norm_gate.provenance["variable_order"] == ["x0", "x1", "x2"]

    # Annealing Executor からの正規化
    ir = mc.to_model("annealing_ir")
    ann_out = QdAnnealingExecutor(provider="dimod").run(
        QdAnnealingInput(blocks=[QdAnnealingBlock(ir, label="block0")])
    )
    assert verify_framework_output_contract(ann_out).passed
    norm_ann = normalize_framework_output(
        ann_out, problem=mc, algorithm="annealing.dimod_exact", elapsed_s=0.02
    )
    assert norm_ann.problem_objective == pytest.approx(6.0)
    assert norm_ann.minimized_energy == pytest.approx(-6.0)
    assert norm_ann.resources.shots >= 1
    assert norm_ann.provenance["bit_order"] == "variable_keyed"

    # 不正ビット順序 Contract 違反の検出
    bad_gate = QdGateOutput(
        {"block0": {"counts": {"01": 10}, "bit_order": "big_endian"}}
    )
    with pytest.raises(ContractViolationError):
        normalize_framework_output(bad_gate, bit_order="little_endian")


def test_framework_input_contracts_and_unsupported_conversions():
    gate_in = QdGateInput(
        blocks=[
            QdGateBlock(
                label="b0", gates=[QdGateIR(gate="h", targets=[0])], num_qubits=1
            )
        ]
    )
    ann_in = QdAnnealingInput(
        blocks=[QdAnnealingBlock({("x0", "x0"): 1.0}, label="b0")]
    )

    assert make_gate_input_contract().validate(gate_in) == []
    assert make_annealing_input_contract().validate(ann_in) == []
    assert make_gate_input_contract().validate(ann_in)  # cross-paradigm 拒否

    # Executor 出力も Framework Output Contract を満たす
    gate_out = QdGateExecutor(provider="default").run(gate_in)
    assert make_gate_output_contract().validate(gate_out) == []
    assert gate_out.results["b0"]["bit_order"] == "little_endian"
    assert gate_out.results["b0"]["shots"] >= 1

    # Unsupported 変換拒否
    assert not check_conversion("gate", "annealing").success
    assert not check_conversion("qir", "qd_algorithm_ir").success
    with pytest.raises(ConversionError):
        convert(gate_in, "gate", "annealing")

    # verify_pipeline_types が型不一致 DAG も検出
    bad_m = QdPipelineModel(name="bad_dag")
    bad_m.add_node("s1", "qudas.algorithm.classical_exact")
    bad_m.add_node("s2", "qudas.algorithm.classical_exact")
    bad_m.add_edge("s1", "s2")
    assert not verify_pipeline_types(bad_m).passed
