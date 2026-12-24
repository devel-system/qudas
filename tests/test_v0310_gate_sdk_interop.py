"""Phase E (v0.3.10): Gate SDK 相互運用 (Qiskit <-> QdAlgorithmIR <-> PennyLane) の E2E 意味保存検証。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qudas.algorithms import QuantumKernel, VQE
from qudas.applications import QuantumKernelClustering, VQEGroundState
from qudas.exchange.capabilities import ensure_graph_initialized
from qudas.model.conversion import ConversionKind
from qudas.exchange.pennylane_io import (
    ir_to_pennylane_tape,
    pennylane_tape_to_ir,
    run_ir_counts_pennylane,
    simulate_ir_statevector_pennylane,
)
from qudas.gate.block import QdGateBlock
from qudas.gate.executor import QdGateExecutor
from qudas.gate.gate_ir import QdGateIR
from qudas.gate.input import QdGateInput
from qudas.gate.ir import QdAlgorithmIR
from qudas.problem import HamiltonianProblem, QuantumKernelProblem

pennylane = pytest.importorskip("pennylane")


class TestGateSDKSemanticEquivalence:
    def test_statevector_exact_equivalence_qiskit_vs_pennylane_non_symmetric_circuit(
        self,
    ):
        """非対称な 3-qubit パラメータ付きエンタングル回路で Qiskit と PennyLane の状態ベクトルが厳密一致すること。"""
        from qiskit.quantum_info import Statevector

        ir = QdAlgorithmIR(
            gates=[
                QdGateIR("h", targets=[0]),
                QdGateIR("rx", targets=[1], params=[0.73]),
                QdGateIR("ry", targets=[2], params=[1.19]),
                QdGateIR("rz", targets=[0], params=[0.41]),
                QdGateIR("s", targets=[1]),
                QdGateIR("tdg", targets=[2]),
                QdGateIR("cx", controls=[0], targets=[1]),
                QdGateIR("cz", controls=[1], targets=[2]),
                QdGateIR("cy", controls=[2], targets=[0]),
                QdGateIR("u", targets=[1], params=[0.5, 0.3, 0.9]),
                QdGateIR("p", targets=[0], params=[0.27]),
                QdGateIR("sdg", targets=[0]),
                QdGateIR("t", targets=[1]),
                QdGateIR("sx", targets=[2]),
                QdGateIR("swap", targets=[0, 2]),
            ],
            num_qubits=3,
        )
        sv_qk = np.asarray(
            Statevector.from_instruction(ir.to_qiskit()).data, dtype=complex
        )
        sv_pl = simulate_ir_statevector_pennylane(ir)

        assert sv_qk.shape == sv_pl.shape == (8,)
        # 確率分布が厳密一致し、グローバル位相を除いた状態忠実度 |<qk|pl>|^2 == 1.0
        np.testing.assert_allclose(np.abs(sv_qk) ** 2, np.abs(sv_pl) ** 2, atol=1e-11)
        fidelity = float(np.abs(np.vdot(sv_qk, sv_pl)) ** 2)
        assert math.isclose(fidelity, 1.0, abs_tol=1e-11)

    def test_conversion_graph_roundtrip_qiskit_ir_pennylane_and_reject_unsupported(
        self,
    ):
        from qiskit.quantum_info import Statevector

        graph = ensure_graph_initialized()
        ir = QdAlgorithmIR(
            gates=[
                QdGateIR("h", targets=[0]),
                QdGateIR("ry", targets=[1], params=[0.85]),
                QdGateIR("cx", controls=[0], targets=[1]),
                QdGateIR("rz", targets=[1], params=[0.6]),
            ],
            num_qubits=2,
        )
        qc_orig = ir.to_qiskit()
        sv_orig = np.asarray(Statevector.from_instruction(qc_orig).data, dtype=complex)

        # qiskit -> qd_algorithm_ir -> pennylane_tape
        tape, rep1 = graph.convert(qc_orig, "qiskit", "pennylane_tape")
        assert rep1.kind == ConversionKind.LOSSLESS

        # pennylane_tape -> qd_algorithm_ir -> qiskit
        qc_rt, rep2 = graph.convert(tape, "pennylane_tape", "qiskit")
        assert rep2.kind == ConversionKind.LOSSLESS

        sv_rt = np.asarray(Statevector.from_instruction(qc_rt).data, dtype=complex)
        fidelity = float(np.abs(np.vdot(sv_orig, sv_rt)) ** 2)
        assert math.isclose(fidelity, 1.0, abs_tol=1e-11)

        # 非対応命令（barrier / 未知ゲート / 中間測定）は暗黙無視せず明示拒否
        bad_barrier = QdAlgorithmIR(
            gates=[QdGateIR("h", targets=[0]), QdGateIR("barrier", targets=[0])],
            num_qubits=1,
        )
        with pytest.raises(ValueError, match="barrier"):
            ir_to_pennylane_tape(bad_barrier)

        bad_mid_meas = QdAlgorithmIR(
            gates=[
                QdGateIR("h", targets=[0]),
                QdGateIR("measure", targets=[0], clbits=[0]),
                QdGateIR("x", targets=[0]),
            ],
            num_qubits=1,
            num_clbits=1,
        )
        with pytest.raises(ValueError, match="Mid-circuit measurement"):
            ir_to_pennylane_tape(bad_mid_meas)

        bad_unknown = QdAlgorithmIR(
            gates=[QdGateIR("my_custom_gate", targets=[0])], num_qubits=1
        )
        with pytest.raises(ValueError, match="Unsupported gate"):
            ir_to_pennylane_tape(bad_unknown)

    def test_gate_executor_qiskit_and_pennylane_bit_order_and_split_execution(self):
        """非対称状態 (q0=1, q1=0, q2=0 -> little_endian '001') が両 SDK で一致すること。"""
        blk_asym = QdGateBlock(
            gates=[
                QdGateIR("x", targets=[0]),
                QdGateIR("measure", targets=[0], clbits=[0]),
                QdGateIR("measure", targets=[1], clbits=[1]),
                QdGateIR("measure", targets=[2], clbits=[2]),
            ],
            num_qubits=3,
            label="asym_state",
        )
        inp = QdGateInput(blocks=[blk_asym])
        out_qk = QdGateExecutor(
            provider="qiskit", provider_config={"shots": 200, "seed_simulator": 42}
        ).run(inp)
        out_pl = QdGateExecutor(
            provider="pennylane", provider_config={"shots": 200, "seed": 42}
        ).run(inp)

        assert out_qk.results["asym_state"]["bit_order"] == "little_endian"
        assert out_pl.results["asym_state"]["bit_order"] == "little_endian"
        assert out_qk.results["asym_state"]["counts"] == {"001": 200}
        assert out_pl.results["asym_state"]["counts"] == {"001": 200}

        # run_split で Qiskit ブロックと PennyLane ブロックを同一 Executor で混在実行
        blk_bell = QdGateBlock(
            gates=[
                QdGateIR("h", targets=[0]),
                QdGateIR("cx", controls=[0], targets=[1]),
            ],
            num_qubits=2,
            label="bell_pl",
        )
        split_inp = QdGateInput(blocks=[blk_asym, blk_bell])
        exec_split = QdGateExecutor(
            provider_map={"asym_state": "qiskit", "bell_pl": "pennylane"},
            provider_config_map={
                "asym_state": {"shots": 100, "seed_simulator": 1},
                "bell_pl": {"shots": 400, "seed": 1},
            },
        )
        split_out = exec_split.run_split(split_inp)
        assert split_out.results["asym_state"]["counts"] == {"001": 100}
        bell_counts = split_out.results["bell_pl"]["counts"]
        assert set(bell_counts.keys()).issubset({"00", "11"})
        assert sum(bell_counts.values()) == 400


class TestApplicationPortabilityAcrossGateSDKs:
    def test_vqe_application_identical_across_qiskit_and_pennylane(self):
        app = VQEGroundState(
            pauli_terms={"IZ": 0.4, "ZI": -0.4, "ZZ": -0.1, "XX": 0.25, "YY": 0.25},
            system_name="2q_portable_vqe",
        )
        out_qk = app.solve(
            VQE(
                ansatz="two_local",
                reps=1,
                optimizer="powell",
                expectation_mode="exact",
                max_iter=60,
                seed=42,
                backend="qiskit",
            )
        )
        out_pl = app.solve(
            VQE(
                ansatz="two_local",
                reps=1,
                optimizer="powell",
                expectation_mode="exact",
                max_iter=60,
                seed=42,
                backend="pennylane",
            )
        )
        assert math.isclose(
            out_qk["estimated_ground_energy"],
            out_pl["estimated_ground_energy"],
            abs_tol=1e-6,
        )
        assert (
            abs(out_pl["estimated_ground_energy"] - out_pl["exact_ground_energy"])
            < 0.02
        )
        assert out_qk["evaluation"]["backend"] == "qiskit_statevector"
        assert out_pl["evaluation"]["backend"] == "pennylane_exact"

        # shots モードでも PennyLane で動作
        out_pl_sh = app.solve(
            VQE(
                ansatz="ry_cnot",
                reps=1,
                optimizer="cobyla",
                expectation_mode="shots",
                shots=256,
                max_iter=10,
                seed=7,
                backend="pennylane",
            )
        )
        assert out_pl_sh["evaluation"]["backend"] == "pennylane_shots"
        assert out_pl_sh["evaluation"]["resources"]["shots"] == 256

    def test_quantum_kernel_clustering_application_identical_across_qiskit_and_pennylane(
        self,
    ):
        app = QuantumKernelClustering(
            features=[[0.1, 0.2], [0.2, 0.1], [5.0, 5.1], [5.1, 4.9]],
            sample_ids=["p0", "p1", "p2", "p3"],
            n_clusters=2,
            clustering_method="spectral",
            random_state=0,
        )
        out_qk = app.solve(
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="exact",
                backend="qiskit",
            )
        )
        out_pl = app.solve(
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="exact",
                backend="pennylane",
            )
        )

        np.testing.assert_allclose(
            np.asarray(out_qk["kernel_matrix"]),
            np.asarray(out_pl["kernel_matrix"]),
            atol=1e-11,
        )
        assert out_qk["cluster_labels"] == out_pl["cluster_labels"]
        assert out_pl["evaluation"]["backend"] == "pennylane_exact"

        # shots モードでも PennyLane で近似一致
        out_pl_sh = app.solve(
            QuantumKernel(
                feature_map="angle_ry",
                reps=1,
                execution_mode="shots",
                shots=1024,
                enforce_psd=True,
                seed=42,
                backend="pennylane",
            )
        )
        assert out_pl_sh["kernel_diagnostics"]["is_psd"] is True
        assert out_pl_sh["evaluation"]["backend"] == "pennylane_shots"
