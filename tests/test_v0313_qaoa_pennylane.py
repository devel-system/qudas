"""Qudas v0.3.13 (B1-B3): QAOA Qiskit / PennyLane SDK 非依存実装と数学的同値性検証。"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from qudas.algorithms import QAOA
from qudas.algorithms.qaoa import (
    build_qaoa_ir,
    exact_qaoa_statevector_reference,
    ising_diagonal_energies,
    ising_energy_from_bitstring,
    qubo_to_ising_hamiltonian,
)
from qudas.api import solve
from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane
from qudas.gate.executor import QdGateExecutor
from qudas.gate.ir import QdAlgorithmIR
from qudas.problem import BinaryOptimizationProblem, KnapsackProblem, MaxCutProblem


def _strip_global_phase(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=complex).ravel()
    idx = int(np.argmax(np.abs(arr)))
    if abs(arr[idx]) > 1e-12:
        arr = arr * np.exp(-1j * np.angle(arr[idx]))
    return arr


def _qiskit_statevector(ir: QdAlgorithmIR) -> np.ndarray:
    from qiskit.quantum_info import Statevector

    qc = ir.to_qiskit()
    return np.asarray(Statevector.from_instruction(qc).data, dtype=complex)


class TestB3QuboIsingAndHamiltonianEquivalence:
    def test_qubo_to_ising_exact_for_all_bitstrings_including_constant_and_linear(self):
        # E(x) = 3.5 - 2.0 x0 + 4.5 x1 + 1.25 x2 + 3.0 x0 x1 - 5.5 x1 x2 + 2.0 x0 x2
        variables = ["x0", "x1", "x2"]
        qubo = {
            ("x0", "x0"): -2.0,
            ("x1", "x1"): 4.5,
            ("x2", "x2"): 1.25,
            ("x0", "x1"): 3.0,
            ("x1", "x2"): -5.5,
            ("x0", "x2"): 2.0,
        }
        offset = 3.5
        ising = qubo_to_ising_hamiltonian(qubo, variables, constant=offset)
        diag = ising_diagonal_energies(ising)

        for idx in range(1 << 3):
            # little-endian: q=0 は bitstring 最下位（右端）
            bits = format(idx, "03b")
            x = {
                "x0": int(bits[-1]),
                "x1": int(bits[-2]),
                "x2": int(bits[-3]),
            }
            expected_qubo = (
                offset
                - 2.0 * x["x0"]
                + 4.5 * x["x1"]
                + 1.25 * x["x2"]
                + 3.0 * x["x0"] * x["x1"]
                - 5.5 * x["x1"] * x["x2"]
                + 2.0 * x["x0"] * x["x2"]
            )
            e_bits = ising_energy_from_bitstring(bits, ising)
            assert e_bits == pytest.approx(expected_qubo, abs=1e-12)
            assert diag[idx] == pytest.approx(expected_qubo, abs=1e-12)

    def test_knapsack_qubo_ising_matches_evaluate_qubo_for_all_states(self):
        ks = KnapsackProblem(values=[3.0, 4.0], weights=[2.0, 1.0], capacity=2.0)
        ising = qubo_to_ising_hamiltonian(ks.qubo, ks.variables, constant=ks.constant)
        n = len(ks.variables)
        for idx in range(1 << n):
            bits = format(idx, f"0{n}b")
            sol = {ks.variables[q]: int(bits[n - 1 - q]) for q in range(n)}
            e_qubo_direct = ks.constant + sum(
                float(c) * sol[u] * sol[v] for (u, v), c in ks.qubo.items()
            )
            e_energy = ks.evaluate_energy(sol)
            e_ising = ising_energy_from_bitstring(bits, ising)
            assert e_ising == pytest.approx(e_qubo_direct, abs=1e-10)
            assert e_ising == pytest.approx(e_energy, abs=1e-10)

    def test_build_qaoa_ir_preserves_initial_state_and_layer_order(self):
        mc = MaxCutProblem.from_edge_list([(0, 1, 1.5), (1, 2, 2.0)])
        ising = qubo_to_ising_hamiltonian(mc.qubo, mc.variables, constant=mc.constant)
        ir = build_qaoa_ir(
            ising, gamma=[0.3, 0.7], beta=[0.2, 0.5], include_measurements=True
        )
        ops = [g.gate for g in ir.gates]
        n = 3
        # 先頭 n 個は |+>^n 準備の h
        assert ops[:n] == ["h", "h", "h"]
        # 2層構成で、各層末に rx が n 個、回路末尾に measure が n 個
        assert ops[-n:] == ["measure", "measure", "measure"]
        # 各層内に rx が 3 つずつ、cx は 2*2=4 ずつ出現する
        body_ops = ops[n:-n]
        assert body_ops.count("rx") == 2 * n
        assert body_ops.count("cx") == 2 * (2 * len(ising["J"]))
        assert body_ops.index("rx") > body_ops.index("cx")


class TestB3IndependentStatevectorAndExpectationParity:
    @pytest.mark.parametrize("p", [1, 2, 3])
    def test_three_way_statevector_and_expectation_parity_maxcut_and_general_qubo(
        self, p
    ):
        pytest.importorskip("qiskit")
        pytest.importorskip("pennylane")

        # 1-body h_i != 0 と 2-body J_ij != 0 と constant != 0 の一般 QUBO
        gen = BinaryOptimizationProblem(
            variables=["a", "b", "c"],
            qubo={
                ("a", "a"): -1.25,
                ("b", "b"): 2.1,
                ("c", "c"): -0.7,
                ("a", "b"): 1.8,
                ("b", "c"): -1.4,
            },
            constant=2.5,
            sense="minimize",
        )
        mc = MaxCutProblem.from_edge_list([(0, 1, 1.0), (1, 2, 2.5), (2, 0, 0.75)])

        rng = np.random.default_rng(100 + p)
        gamma = (rng.random(p) * 1.3 + 0.1).tolist()
        beta = (rng.random(p) * 0.9 + 0.05).tolist()

        for prob in (mc, gen):
            ising = qubo_to_ising_hamiltonian(
                prob.qubo, prob.variables, constant=prob.constant
            )
            ir = build_qaoa_ir(ising, gamma, beta, include_measurements=False)

            sv_ref = exact_qaoa_statevector_reference(ising, gamma, beta)
            sv_qk = _qiskit_statevector(ir)
            sv_pl = simulate_ir_statevector_pennylane(ir)

            # グローバル位相を除き状態ベクトルが一致
            np.testing.assert_allclose(
                _strip_global_phase(sv_qk),
                _strip_global_phase(sv_ref),
                atol=1e-11,
            )
            np.testing.assert_allclose(
                _strip_global_phase(sv_pl),
                _strip_global_phase(sv_ref),
                atol=1e-11,
            )

            # 測定確率分布は全 2^n 状態で厳密一致
            p_ref = np.abs(sv_ref) ** 2
            p_qk = np.abs(sv_qk) ** 2
            p_pl = np.abs(sv_pl) ** 2
            np.testing.assert_allclose(p_qk, p_ref, atol=1e-12)
            np.testing.assert_allclose(p_pl, p_ref, atol=1e-12)

            # 期待値 <H_C> も 3 者で一致
            diag = ising_diagonal_energies(ising)
            exp_ref = float(np.dot(p_ref, diag))
            exp_qk = float(np.dot(p_qk, diag))
            exp_pl = float(np.dot(p_pl, diag))
            assert exp_qk == pytest.approx(exp_ref, abs=1e-11)
            assert exp_pl == pytest.approx(exp_ref, abs=1e-11)

    def test_executor_sampling_matches_exact_bitstring_distribution_both_sdks(self):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        # 非対称 1-body QUBO でビット順序の左右反転バグがないことも検証
        prob = BinaryOptimizationProblem(
            variables=["q0", "q1", "q2"],
            qubo={
                ("q0", "q0"): -4.0,
                ("q1", "q1"): 3.0,
                ("q2", "q2"): 1.0,
                ("q0", "q1"): 0.5,
            },
            sense="minimize",
        )
        ising = qubo_to_ising_hamiltonian(prob.qubo, prob.variables, constant=0.0)
        gamma = [0.65]
        beta = [0.42]
        sv_ref = exact_qaoa_statevector_reference(ising, gamma, beta)
        p_ref = np.abs(sv_ref) ** 2
        diag = ising_diagonal_energies(ising)
        exp_ref = float(np.dot(p_ref, diag))

        from qudas.gate.block import QdGateBlock
        from qudas.gate.input import QdGateInput

        ir_meas = build_qaoa_ir(ising, gamma, beta, include_measurements=True)
        n_q = int(ir_meas.num_qubits or 3)
        gin = QdGateInput(
            blocks=[QdGateBlock(gates=ir_meas.gates, num_qubits=n_q, label="block0")]
        )
        shots = 4096
        out_qk = QdGateExecutor(
            provider="qiskit", provider_config={"shots": shots, "seed_simulator": 11}
        ).run(gin)
        out_pl = QdGateExecutor(
            provider="pennylane", provider_config={"shots": shots, "seed": 11}
        ).run(gin)

        counts_qk = out_qk.results["block0"]["counts"]
        counts_pl = out_pl.results["block0"]["counts"]
        assert sum(counts_qk.values()) == shots
        assert sum(counts_pl.values()) == shots

        # 各状態の経験確率が厳密分布と整合（L1 距離が小さい）
        l1_qk = sum(
            abs(counts_qk.get(format(i, "03b"), 0) / shots - float(p_ref[i]))
            for i in range(8)
        )
        l1_pl = sum(
            abs(counts_pl.get(format(i, "03b"), 0) / shots - float(p_ref[i]))
            for i in range(8)
        )
        assert l1_qk < 0.08
        assert l1_pl < 0.08

        exp_qk_shots = sum(
            ising_energy_from_bitstring(b, ising) * c / shots
            for b, c in counts_qk.items()
        )
        exp_pl_shots = sum(
            ising_energy_from_bitstring(b, ising) * c / shots
            for b, c in counts_pl.items()
        )
        assert abs(exp_qk_shots - exp_ref) < 0.25
        assert abs(exp_pl_shots - exp_ref) < 0.25


class TestB1B2B5QAOABackendsOptimizersAndReproducibility:
    @pytest.mark.parametrize(
        "optimizer", ["finite_diff", "cobyla", "powell", "nelder-mead", "spsa"]
    )
    def test_exact_mode_matches_between_qiskit_and_pennylane_all_optimizers(
        self, optimizer
    ):
        pytest.importorskip("qiskit")
        pytest.importorskip("pennylane")

        mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        init = [0.4, 0.35]
        alg_qk = QAOA(
            p=1,
            shots=256,
            opt_steps=12,
            seed=42,
            backend="qiskit",
            expectation_mode="exact",
            optimizer=optimizer,
            init_params=init,
        )
        alg_pl = QAOA(
            p=1,
            shots=256,
            opt_steps=12,
            seed=42,
            backend="pennylane",
            expectation_mode="exact",
            optimizer=optimizer,
            init_params=init,
        )
        r_qk = solve(mc, alg_qk)
        r_pl = solve(mc, alg_pl)

        assert r_qk.status == "ok" and r_pl.status == "ok"
        assert r_qk.backend == "qiskit_statevector"
        assert r_pl.backend == "pennylane_exact"
        assert r_qk.problem_objective == pytest.approx(2.0)
        assert r_pl.problem_objective == pytest.approx(2.0)
        np.testing.assert_allclose(
            r_qk.raw["final_gamma"], r_pl.raw["final_gamma"], atol=1e-6
        )
        np.testing.assert_allclose(
            r_qk.raw["final_beta"], r_pl.raw["final_beta"], atol=1e-6
        )
        assert r_qk.raw["final_expectation_energy"] == pytest.approx(
            r_pl.raw["final_expectation_energy"], abs=1e-6
        )
        assert r_qk.resources.gate_count > 0
        assert r_pl.resources.gate_count > 0
        assert (
            r_qk.resources.circuit_depth is not None
            and r_qk.resources.circuit_depth > 0
        )
        assert (
            r_pl.resources.circuit_depth is not None
            and r_pl.resources.circuit_depth > 0
        )
        # exact モードでは擬似 shots counts を捏造しない
        assert r_qk.sampling_distribution is None
        assert r_pl.sampling_distribution is None
        assert r_qk.resources.shots is None
        assert r_pl.resources.shots is None

    def test_shots_mode_deterministic_reproducibility_and_convergence_across_sdks(self):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0)])
        init = [0.5, 0.9, 0.3, 0.4]

        alg_pl1 = QAOA(
            p=2,
            shots=1024,
            opt_steps=8,
            seed=123,
            backend="pennylane",
            expectation_mode="shots",
            optimizer="finite_diff",
            init_params=init,
        )
        alg_pl2 = QAOA(
            p=2,
            shots=1024,
            opt_steps=8,
            seed=123,
            backend="pennylane",
            expectation_mode="shots",
            optimizer="finite_diff",
            init_params=init,
        )
        r_pl1 = solve(mc, alg_pl1)
        r_pl2 = solve(mc, alg_pl2)
        assert r_pl1.sampling_distribution == r_pl2.sampling_distribution
        assert r_pl1.raw["final_expectation_energy"] == pytest.approx(
            r_pl2.raw["final_expectation_energy"], abs=1e-12
        )
        assert r_pl1.problem_objective == 4.0

        r_qk = solve(
            mc,
            QAOA(
                p=2,
                shots=1024,
                opt_steps=8,
                seed=123,
                backend="qiskit",
                expectation_mode="shots",
                optimizer="finite_diff",
                init_params=init,
            ),
        )
        assert r_qk.problem_objective == 4.0
        assert (
            abs(
                r_qk.raw["final_expectation_energy"]
                - r_pl1.raw["final_expectation_energy"]
            )
            < 0.6
        )
        assert (
            r_qk.sampling_distribution is not None
            and sum(r_qk.sampling_distribution.values()) == 1024
        )
        assert (
            r_pl1.sampling_distribution is not None
            and sum(r_pl1.sampling_distribution.values()) == 1024
        )

    def test_pennylane_provenance_has_zero_qiskit_leak_and_vice_versa(self):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
        r_pl = solve(
            mc,
            QAOA(p=1, shots=128, opt_steps=3, seed=7, backend="pennylane"),
        )
        r_qk = solve(
            mc,
            QAOA(p=1, shots=128, opt_steps=3, seed=7, backend="qiskit"),
        )

        # algorithm_id / package は後方互換 ID "qaoa.qiskit" を維持する一方、
        # backend / framework / dependency / conversion provenance は厳格に分離する
        alg_pl = QAOA(p=1, shots=128, opt_steps=3, seed=7, backend="pennylane")
        assert "qiskit" not in alg_pl.required_dependencies
        assert "qiskit-aer" not in alg_pl.required_dependencies
        assert "pennylane" in alg_pl.required_dependencies
        assert alg_pl.backend_requirements == ("gate", "pennylane")

        assert r_pl.provenance["algorithm_id"] == "qaoa.qiskit"
        filtered_prov = {
            k: v
            for k, v in r_pl.provenance.items()
            if k not in ("algorithm_id", "package", "environment")
        }
        pl_non_id = {
            "backend": r_pl.backend,
            "provenance": filtered_prov,
            "raw": r_pl.raw,
        }
        pl_dump = json.dumps(pl_non_id, ensure_ascii=False).lower()
        assert "qiskit" not in pl_dump
        assert "aer" not in pl_dump
        assert r_pl.provenance["framework"] == "pennylane"
        assert "pennylane" in r_pl.provenance["environment"]["packages"]

        qk_non_id = {
            "backend": r_qk.backend,
            "provenance": {
                k: v
                for k, v in r_qk.provenance.items()
                if k not in ("algorithm_id", "package", "environment")
            },
            "raw": r_qk.raw,
        }
        qk_dump = json.dumps(qk_non_id, ensure_ascii=False).lower()
        assert "pennylane" not in qk_dump
        assert r_qk.provenance["framework"] == "qiskit"

    def test_parameter_validation_errors(self):
        with pytest.raises(ValueError, match="backend"):
            QAOA(backend="cirq")
        with pytest.raises(ValueError, match="expectation_mode"):
            QAOA(expectation_mode="analytic")
        with pytest.raises(ValueError, match="optimizer"):
            QAOA(optimizer="adam")
        with pytest.raises(ValueError, match="init_params"):
            QAOA(p=2, init_params=[0.1, 0.2])
        with pytest.raises(TypeError, match="init_params"):
            QAOA(p=1, init_params=[True, 0.2])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="problem_scope"):
            QAOA(problem_scope="all")
        with pytest.raises(ValueError, match="max_qubits"):
            QAOA(max_qubits=0)
