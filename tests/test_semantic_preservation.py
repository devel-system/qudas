"""Checkpoint 2: 形式変換と意味保存の体系的検証（2^n 全列挙・Gate 回路・ConversionGraph）。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from qudas.annealing import (
    QdAnnealingBlock,
    QdAnnealingExecutor,
    QdAnnealingIR,
    QdAnnealingInput,
)
from qudas.exchange import (
    bitstring_to_assignment,
    check_conversion,
    convert,
    export_openqasm2,
    export_qiskit,
    import_openqasm,
    import_qiskit_circuit,
    port_annealing,
    verify_annealing_equivalence,
    verify_ising_energy,
    verify_measurement_probabilities,
    verify_qubo_energy,
    verify_qubo_equivalence,
    verify_unitary_equivalence,
)
from qudas.gate import QdAlgorithmIR, QdGateBlock, QdGateExecutor, QdGateIR, QdGateInput
from qudas.model.conversion import ConversionError
from qudas.model.graph import ConversionGraph, get_default_graph
from qudas.model.schema import ConversionKind
from qudas.problem import KnapsackProblem, MaxCutProblem

# =====================================================================
# 2.1 QUBO / Ising / dimod / Annealing IR (全 2^n 割当列挙による意味保存検証)
# =====================================================================


def test_annealing_exhaustive_2n_qubo_ising_dimod_ir_roundtrip():
    """対角・非対角・正負係数・定数項を含むモデルの全 2^n 割当でのエネルギー保存を検証。"""
    dimod = pytest.importorskip("dimod")

    qubo = {
        ("a", "a"): -2.5,
        ("b", "b"): 1.75,
        ("c", "c"): -0.5,
        ("a", "b"): 3.25,
        ("b", "c"): -1.5,
        ("a", "c"): 0.8,
    }
    offset = 4.5
    ir = QdAnnealingIR(qubo=qubo, offset=offset)

    # IR -> dimod_bqm -> IR
    bqm, rep_bqm = convert(ir, "annealing_ir", "dimod_bqm")
    assert rep_bqm.success and rep_bqm.kind == ConversionKind.LOSSLESS
    ir_from_bqm = QdAnnealingIR().from_dimod_bqm(bqm)
    assert verify_annealing_equivalence(ir, "annealing_ir", bqm, "dimod_bqm").passed
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_from_bqm, "annealing_ir"
    ).passed

    # IR -> Ising -> IR (定数項・正負係数・エネルギー値すべて一致)
    ising, rep_ising = convert(ir, "annealing_ir", "ising")
    assert rep_ising.success and rep_ising.kind == ConversionKind.LOSSLESS
    assert ising["vartype"] == "SPIN"
    ir_back, rep_back = convert(ising, "ising", "annealing_ir")
    assert rep_back.success and rep_back.kind == ConversionKind.LOSSLESS

    res_ir_ising = verify_annealing_equivalence(ir, "annealing_ir", ising, "ising")
    assert res_ir_ising.passed, res_ir_ising.message
    assert res_ir_ising.details["num_assignments_checked"] == 8  # 2^3

    res_roundtrip = verify_annealing_equivalence(
        ir, "annealing_ir", ir_back, "annealing_ir"
    )
    assert res_roundtrip.passed, res_roundtrip.message

    # SPIN-vartype dimod BQM からの from_dimod_bqm も意味を保存する
    spin_bqm = bqm.change_vartype(dimod.SPIN, inplace=False)
    ir_from_spin = QdAnnealingIR().from_dimod_bqm(spin_bqm)
    res_spin = verify_annealing_equivalence(
        spin_bqm, "dimod_bqm", ir_from_spin, "annealing_ir"
    )
    assert res_spin.passed, res_spin.message

    # IR <-> annealing_input (Framework 入力)
    ann_in, rep_in = convert(ir, "annealing_ir", "annealing_input")
    assert rep_in.success and rep_in.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ann_in, "annealing_input"
    ).passed
    ir_from_in, rep_out = convert(ann_in, "annealing_input", "annealing_ir")
    assert rep_out.success
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_from_in, "annealing_ir"
    ).passed


def test_asymmetric_qubo_and_off_diagonal_counting_rule():
    """非対称行列 / 重複非対角項 (u,v)+(v,u) の和規約 E(x)=x^T Q x + c を検証。"""
    dimod = pytest.importorskip("dimod")

    A = np.array(
        [
            [1.5, 2.0, -1.0],
            [3.0, -2.0, 0.5],
            [0.0, 1.5, 0.75],
        ]
    )
    ir = QdAnnealingIR().from_array(A)
    assert verify_annealing_equivalence(A, "array", ir, "annealing_ir").passed
    assert verify_annealing_equivalence(A, "array", ir.to_array(), "array").passed

    # dict で (x0, x1) と (x1, x0) が両方与えられた場合も和が保存される
    asym_dict = {
        ("x0", "x0"): 1.0,
        ("x0", "x1"): 2.0,
        ("x1", "x0"): 3.5,
        ("x1", "x1"): -0.5,
    }
    ir_asym = QdAnnealingIR(qubo=asym_dict, offset=2.0)
    canon = ir_asym.canonicalize()
    assert canon.qubo[("x0", "x1")] == pytest.approx(5.5)
    assert ("x1", "x0") not in canon.qubo

    bqm = ir_asym.to_dimod_bqm()
    assert verify_annealing_equivalence(
        ir_asym, "annealing_ir", bqm, "dimod_bqm"
    ).passed
    assert verify_annealing_equivalence(
        ir_asym, "annealing_ir", canon, "annealing_ir"
    ).passed

    # NetworkX への変換でも重複辺が上書きではなく加算されること
    G = ir_asym.to_networkx()
    assert G["x0"]["x1"]["weight"] == pytest.approx(5.5)

    # dimod_to_qubo でも和が保持されること
    bqm_from_plain = dimod.BinaryQuadraticModel(
        {"x0": 1.0, "x1": -0.5}, {("x0", "x1"): 5.5}, 0.0, vartype="BINARY"
    )
    plain_qubo, _ = convert(bqm_from_plain, "dimod_bqm", "qubo")
    assert verify_annealing_equivalence(
        bqm_from_plain, "dimod_bqm", plain_qubo, "qubo"
    ).passed


def test_constant_offset_normalization_and_sdk_conversions(tmp_path):
    """SDK (Amplify/PyQUBO/SymPy/PuLP/JSON) 変換と、plain qubo dict への定数差正規化を検証。"""
    amplify = pytest.importorskip("amplify")
    pyqubo = pytest.importorskip("pyqubo")
    sympy = pytest.importorskip("sympy")
    pulp = pytest.importorskip("pulp")

    ir = QdAnnealingIR(
        qubo={
            ("x0", "x0"): -3.0,
            ("x10", "x10"): 1.5,
            ("x0", "x10"): 2.0,
            ("x10", "x2"): -1.25,
        },
        offset=6.25,
    )

    # Amplify round-trip (offset 込み)
    amp_poly = ir.to_amplify()
    assert verify_annealing_equivalence(ir, "annealing_ir", amp_poly, "amplify").passed
    ir_amp = QdAnnealingIR().from_amplify(amp_poly)
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_amp, "annealing_ir"
    ).passed

    # PyQUBO round-trip (offset 込み)
    pq_expr = ir.to_pyqubo()
    assert verify_annealing_equivalence(ir, "annealing_ir", pq_expr, "pyqubo").passed
    ir_pq = QdAnnealingIR().from_pyqubo(pq_expr)
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_pq, "annealing_ir"
    ).passed

    # SymPy round-trip (offset 込み・展開・べき乗 x^2=x 込み)
    sym_expr = ir.to_sympy()
    assert verify_annealing_equivalence(ir, "annealing_ir", sym_expr, "sympy").passed
    ir_sym = QdAnnealingIR().from_sympy(sym_expr)
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_sym, "annealing_ir"
    ).passed

    # JSON round-trip (offset 込み)
    json_prefix = str(tmp_path / "ir_test")
    ir.to_json(json_prefix)
    ir_json = QdAnnealingIR().from_json(f"{json_prefix}.json")
    assert verify_annealing_equivalence(
        ir, "annealing_ir", ir_json, "annealing_ir"
    ).passed

    # PuLP round-trip (線形 + 定数項)
    ir_lin = QdAnnealingIR(qubo={("x0", "x0"): 2.0, ("x2", "x2"): -1.5}, offset=3.25)
    lp = ir_lin.to_pulp()
    ir_lp = QdAnnealingIR().from_pulp(lp)
    assert verify_annealing_equivalence(ir_lin, "annealing_ir", lp, "pulp").passed
    assert verify_annealing_equivalence(
        ir_lin, "annealing_ir", ir_lp, "annealing_ir"
    ).passed

    # 定数項を含む Ising -> plain qubo dict への変換では定数差が明示報告され、argmin は保存される
    ising = {
        "linear": {"x0": 1.0, "x1": -0.5},
        "quadratic": {("x0", "x1"): 0.25},
        "offset": 5.0,
        "vartype": "SPIN",
    }
    plain_qubo, rep = convert(ising, "ising", "qubo")
    assert rep.success
    assert "constant_offset_dropped" in rep.details
    expected_dropped = 5.0 - (1.0 - 0.5) + 0.25  # 4.75
    assert rep.details["constant_offset_dropped"] == pytest.approx(expected_dropped)

    # allow_constant_shift=False では定数差を検出して失敗し、True では完全一致を検証する
    exact_chk = verify_annealing_equivalence(
        ising, "ising", plain_qubo, "qubo", allow_constant_shift=False
    )
    assert not exact_chk.passed
    norm_chk = verify_annealing_equivalence(
        ising, "ising", plain_qubo, "qubo", allow_constant_shift=True
    )
    assert norm_chk.passed
    assert norm_chk.details["constant_delta"] == pytest.approx(expected_dropped)
    assert norm_chk.details["argmin_match"] is True


def test_variable_ordering_and_knapsack_multi_hop_roundtrip():
    """変数順序（文字列ソート vs 問題変数順）と Knapsack ペナルティ定数込み多段経路検証。"""
    ks = KnapsackProblem(values=[6, 5, 4], weights=[2, 3, 2], capacity=4)
    ir = ks.to_model("annealing_ir")
    # 5 variables (x0,x1,x2,s0,s1,s2 -> 6 vars, 2^6=64 assignments)
    ising, rep1 = convert(ir, "annealing_ir", "ising")
    bqm, rep2 = convert(ir, "annealing_ir", "dimod_bqm")
    assert rep1.success and rep2.success

    chk1 = verify_annealing_equivalence(ir, "annealing_ir", ising, "ising")
    chk2 = verify_annealing_equivalence(ising, "ising", bqm, "dimod_bqm")
    assert chk1.passed and chk1.details["num_assignments_checked"] == 1 << len(
        ks.variables
    )
    assert chk2.passed

    # QdAnnealingExecutor (dimod) のエネルギーは ir.evaluate(sol) と一致
    ann_in, _ = convert(ir, "annealing_ir", "annealing_input")
    out = QdAnnealingExecutor(provider="dimod").run(ann_in)
    sol = out.results["block0"]["solution"]
    assert out.results["block0"]["energy"] == pytest.approx(ir.evaluate(sol))


# =====================================================================
# 2.2 Gate / Qiskit / OpenQASM 検証
# =====================================================================


def test_gate_clbit_mapping_parameters_unitary_and_shot_distributions():
    """回路構造・古典ビット配線・パラメータ・ユニタリ（位相許容）・測定確率（理論 & shots）を検証。"""
    qiskit = pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit

    # 1. 非対称な古典ビット配線 (q0 -> c1, q1 -> c0) とパラメータ付きゲート
    qc = QuantumCircuit(2, 2)
    qc.rx(0.75, 0)
    qc.rz(1.1, 0)
    qc.cx(0, 1)
    qc.p(0.4, 1)
    qc.measure(0, 1)
    qc.measure(1, 0)

    ir, rep = import_qiskit_circuit(qc)
    assert rep.success
    # Qiskit 2.x でも回転角パラメータが欠落せず保持される
    rx_gates = [g for g in ir.gates if g.gate == "rx"]
    assert len(rx_gates) == 1 and rx_gates[0].params[0] == pytest.approx(0.75)

    qc_roundtrip, rep2 = export_qiskit(ir)
    assert rep2.success

    # 測定確率 (clbit 配線含む exact + sampled 両方)
    prob_both = verify_measurement_probabilities(
        qc, qc_roundtrip, shots=4096, seed=42, atol=0.05, mode="both"
    )
    assert prob_both.passed, prob_both.message
    assert prob_both.details["exact_max_diff"] == pytest.approx(0.0, abs=1e-9)
    assert prob_both.details["clbit_map_a"] == {1: 0, 0: 1}
    assert prob_both.details["clbit_map_b"] == {1: 0, 0: 1}

    # 古典ビット配線を逆にした回路とは測定分布が一致しないことを検出（以前は strip して誤通過していた）
    qc_swapped = QuantumCircuit(2, 2)
    qc_swapped.rx(0.75, 0)
    qc_swapped.rz(1.1, 0)
    # 状態が非対称になるよう q1 に X をかけて q0=superpos, q1=|1> の反対を作る
    qc_asym = QuantumCircuit(2, 2)
    qc_asym.x(1)
    qc_asym.measure(0, 1)  # c1 = 0, c0 = 1 -> "01"
    qc_asym.measure(1, 0)

    qc_asym_rev = QuantumCircuit(2, 2)
    qc_asym_rev.x(1)
    qc_asym_rev.measure(0, 0)  # c0 = 0, c1 = 1 -> "10"
    qc_asym_rev.measure(1, 1)

    diff_check = verify_measurement_probabilities(
        qc_asym, qc_asym_rev, atol=1e-6, mode="exact"
    )
    assert not diff_check.passed
    assert diff_check.details["exact_max_diff"] == pytest.approx(1.0)

    # 2. ユニタリ同値性（グローバル位相を許容 vs 厳格）
    u_a = QuantumCircuit(1)
    u_a.h(0)
    u_a.rz(0.5, 0)
    u_b = QuantumCircuit(1)
    u_b.h(0)
    u_b.rz(0.5, 0)
    u_b.global_phase = math.pi / 3.0

    assert verify_unitary_equivalence(u_a, u_b, ignore_global_phase=True).passed
    assert not verify_unitary_equivalence(u_a, u_b, ignore_global_phase=False).passed

    # 3. OpenQASM2 Round-trip (非自明な clbit mapping 含む)
    qasm2_str, rep_qasm = export_openqasm2(ir)
    assert rep_qasm.success
    ir_from_qasm, rep_imp = import_openqasm(qasm2_str, version=2)
    assert rep_imp.success
    assert verify_measurement_probabilities(
        qc, ir_from_qasm, mode="exact", atol=1e-9
    ).passed

    # 4. QdGateExecutor も clbit 配線を尊重して実行できること (q0=0, q1=1, measure(0,1), measure(1,0) -> "01")
    block = QdGateBlock(
        gates=QdAlgorithmIR.from_qasm(qc_asym).gates, num_qubits=2, label="clbit_test"
    )
    exec_out = QdGateExecutor(
        provider="qiskit", provider_config={"shots": 128, "seed_simulator": 42}
    ).run(QdGateInput(blocks=[block]))
    assert set(exec_out.results["clbit_test"]["counts"].keys()) == {"01"}


def test_gate_executor_rejects_unsupported_gate_without_silent_fallback():
    """Qiskit 導入済み環境で未対応ゲートを渡した場合、無言で別回路にフォールバックしないこと。"""
    pytest.importorskip("qiskit")
    block = QdGateBlock(
        gates=[QdGateIR(gate="nonexistent_gate", targets=[0])],
        num_qubits=1,
        label="bad",
    )
    with pytest.raises(ValueError, match="Unsupported gate"):
        QdGateExecutor(provider="qiskit").run(QdGateInput(blocks=[block]))


# =====================================================================
# 2.3 Conversion Graph 分類と安全制約
# =====================================================================


def test_conversion_graph_preserves_kinds_and_rejects_unsafe_paths():
    graph = get_default_graph()
    from qudas.exchange.capabilities import ensure_graph_initialized

    ensure_graph_initialized(graph)

    # Approximate (openqasm3 -> qd_algorithm_ir) は safe_convert で暗黙実行を拒否
    qasm3 = """
OPENQASM 3;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
"""
    rep_q3 = check_conversion("openqasm3", "qd_algorithm_ir")
    assert rep_q3.success
    assert rep_q3.kind == ConversionKind.APPROXIMATE

    with pytest.raises(ConversionError, match="APPROXIMATE"):
        graph.safe_convert(
            qasm3, "openqasm3", "qd_algorithm_ir", allow_approximate=False
        )

    # 明示許可時は安全フィルタを通過し、qiskit_qasm3_import があれば成功、無ければ UNSUPPORTED 報告
    try:
        ir_q3, rep_ok = graph.safe_convert(
            qasm3, "openqasm3", "qd_algorithm_ir", allow_approximate=True
        )
        assert rep_ok.success
        assert rep_ok.kind == ConversionKind.APPROXIMATE
        assert len(ir_q3.gates) == 2
    except ConversionError as exc:
        assert exc.report is not None
        assert exc.report.kind == ConversionKind.UNSUPPORTED

    # 独立した ConversionGraph で APPROXIMATE が暗黙 LOSSLESS 扱いされないことも検証
    g_custom = ConversionGraph()
    g_custom.register(
        "fmt_a", "fmt_b", ConversionKind.LOSSLESS, converter=lambda x: dict(x)
    )
    g_custom.register(
        "fmt_b",
        "fmt_c",
        ConversionKind.APPROXIMATE,
        converter=lambda x: {**x, "approx": True},
    )
    assert g_custom.can_convert("fmt_a", "fmt_c").kind == ConversionKind.APPROXIMATE
    with pytest.raises(ConversionError, match="APPROXIMATE"):
        g_custom.safe_convert({"v": 1}, "fmt_a", "fmt_c", allow_approximate=False)
    out_c, rep_c = g_custom.safe_convert(
        {"v": 1}, "fmt_a", "fmt_c", allow_approximate=True
    )
    assert out_c == {"v": 1, "approx": True}
    assert rep_c.kind == ConversionKind.APPROXIMATE

    # Problem Level (problem -> qubo) は allow_problem_level=False で拒否
    mc = MaxCutProblem.from_edge_list([(0, 1)])
    with pytest.raises(ConversionError, match="PROBLEM_LEVEL"):
        graph.safe_convert(mc, "problem", "qubo", allow_problem_level=False)

    q_out, rep_prob = graph.safe_convert(
        mc, "problem", "qubo", allow_problem_level=True
    )
    assert rep_prob.kind == ConversionKind.PROBLEM_LEVEL
    assert verify_qubo_equivalence(mc.to_model("qubo"), q_out).passed

    # Unsupported (gate <-> annealing / qir) は常に拒否
    for src, tgt in [
        ("gate", "annealing"),
        ("annealing", "gate"),
        ("qir", "qd_algorithm_ir"),
        ("gate_input", "annealing_input"),
    ]:
        rep = check_conversion(src, tgt)
        assert not rep.success
        assert rep.kind == ConversionKind.UNSUPPORTED
        with pytest.raises(ConversionError):
            graph.safe_convert(
                {}, src, tgt, allow_approximate=True, allow_problem_level=True
            )
