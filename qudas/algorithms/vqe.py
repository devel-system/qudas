"""変分量子固有値ソルバー VQE (`VQE`, algorithm_id="vqe.qiskit")。

既存の `QdAlgorithm` / `AlgorithmSpec` / `AlgorithmPackage` / `QdAlgorithmIR` /
`QdGateInput` / `QdGateOutput` / `QdGateExecutor` / `QdExperimentResult` へ統合する。

注意:
- VQE は変分原理に基づくヒューリスティックであり、一般のハミルトニアンに対する
  大域最適性（厳密な基底エネルギー到達）は無条件には保証されない。
- 小規模ハミルトニアンでは `HamiltonianProblem.exact_ground_state()` による
  独立な固有値計算と比較し、差 (`gap_to_exact`) を明示記録する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qudas.algorithm.registry import register_algorithm
from qudas.algorithm.runners import (
    _build_runner_provenance,
    _to_json_native,
    register_runner,
)
from qudas.gate.block import QdGateBlock
from qudas.gate.gate_ir import QdGateIR
from qudas.gate.input import QdGateInput
from qudas.gate.ir import QdAlgorithmIR
from qudas.gate.output import QdGateOutput
from qudas.problem.hamiltonian import HamiltonianProblem
from qudas.result.common import QdExperimentResult, ResourceInfo, Timer, TimingBreakdown

from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_int,
    register_algorithm_class,
)

SUPPORTED_ANSATZ = ("ry_cnot", "real_amplitudes", "two_local")
SUPPORTED_OPTIMIZERS = ("cobyla", "powell", "nelder-mead", "bfgs", "spsa")
SUPPORTED_EXPECTATION_MODES = ("exact", "shots")


def num_ansatz_parameters(
    num_qubits: int, *, ansatz: str = "two_local", reps: int = 2
) -> int:
    """Ansatz に必要な変分パラメータ数を返す。"""
    if ansatz in ("ry_cnot", "real_amplitudes"):
        return num_qubits * (reps + 1)
    if ansatz == "two_local":
        return 2 * num_qubits * (reps + 1)
    raise ValueError(
        f"Unsupported ansatz: {ansatz!r} (expected one of {SUPPORTED_ANSATZ})"
    )


def build_vqe_ansatz_ir(
    num_qubits: int,
    params: Sequence[float],
    *,
    ansatz: str = "two_local",
    reps: int = 2,
) -> QdAlgorithmIR:
    """SDK 非依存の ``QdAlgorithmIR`` として VQE Ansatz 回路を構築する。"""
    expected = num_ansatz_parameters(num_qubits, ansatz=ansatz, reps=reps)
    if len(params) != expected:
        raise ValueError(
            f"Ansatz {ansatz!r} (n={num_qubits}, reps={reps}) expects {expected} params, got {len(params)}"
        )

    gates: List[QdGateIR] = []
    idx = 0
    for layer in range(reps + 1):
        for q in range(num_qubits):
            gates.append(QdGateIR("ry", targets=[q], params=[float(params[idx])]))
            idx += 1
            if ansatz == "two_local":
                gates.append(QdGateIR("rz", targets=[q], params=[float(params[idx])]))
                idx += 1
        if layer < reps and num_qubits > 1:
            for q in range(num_qubits - 1):
                gates.append(QdGateIR("cx", controls=[q], targets=[q + 1]))

    return QdAlgorithmIR(gates=gates, num_qubits=num_qubits)


def _basis_rotation_gates_for_pauli(q0_left_pauli: str) -> List[QdGateIR]:
    """Pauli 文字列 (qubit 0 が左) を Z 基底測定へ回転するゲート列を返す。"""
    rot: List[QdGateIR] = []
    for q, ch in enumerate(q0_left_pauli):
        if ch == "X":
            rot.append(QdGateIR("h", targets=[q]))
        elif ch == "Y":
            rot.append(QdGateIR("sdg", targets=[q]))
            rot.append(QdGateIR("h", targets=[q]))
    return rot


def _pauli_expectation_from_counts(counts: Dict[str, int], q0_left_pauli: str) -> float:
    """little-endian 測定ビット列カウントから Pauli 積の期待値を算出する。"""
    total = sum(int(c) for c in counts.values())
    if total <= 0:
        return 0.0
    n = len(q0_left_pauli)
    active_qubits = [q for q, ch in enumerate(q0_left_pauli) if ch != "I"]
    if not active_qubits:
        return 1.0
    acc = 0.0
    for raw_bits, cnt in counts.items():
        bits = str(raw_bits).replace(" ", "")
        parity = 0
        for q in active_qubits:
            # little-endian: qubit 0 は右端 bits[-1]
            bit_char = bits[n - 1 - q] if q < len(bits) else "0"
            if bit_char == "1":
                parity ^= 1
        eig = -1.0 if parity else 1.0
        acc += eig * int(cnt)
    return float(acc / total)


def _run_spsa(
    cost_fn,
    x0: np.ndarray,
    *,
    max_iter: int,
    rng: np.random.Generator,
    a: float = 0.25,
    c: float = 0.12,
    alpha: float = 0.602,
    gamma: float = 0.101,
) -> Tuple[np.ndarray, float]:
    """Simultaneous Perturbation Stochastic Approximation (SPSA) 最適化器。"""
    x = x0.astype(float).copy()
    best_x = x.copy()
    best_val = float(cost_fn(x))
    A = 0.1 * max_iter
    for k in range(max_iter):
        ak = a / ((k + 1 + A) ** alpha)
        ck = c / ((k + 1) ** gamma)
        delta = rng.choice([-1.0, 1.0], size=x.shape)
        val_plus = float(cost_fn(x + ck * delta))
        val_minus = float(cost_fn(x - ck * delta))
        ghat = (val_plus - val_minus) / (2.0 * ck * delta)
        x = x - ak * ghat
        cur_val = float(cost_fn(x))
        if cur_val < best_val:
            best_val = cur_val
            best_x = x.copy()
    return best_x, best_val


def _evaluate_circuit_expectation_exact(
    ir: QdAlgorithmIR,
    problem: HamiltonianProblem,
    *,
    backend: str = "qiskit",
    qiskit_op: Any = None,
    dense_matrix: Optional[np.ndarray] = None,
) -> float:
    if backend == "qiskit":
        from qiskit.quantum_info import Statevector

        qc = ir.to_qiskit()
        sv = Statevector.from_instruction(qc)
        if qiskit_op is not None:
            return float(np.real(sv.expectation_value(qiskit_op)))
        mat = dense_matrix if dense_matrix is not None else problem.to_matrix()
        return float(np.real(np.vdot(sv.data, mat @ sv.data)))
    if backend == "pennylane":
        from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane

        sv_data = simulate_ir_statevector_pennylane(ir)
        mat = dense_matrix if dense_matrix is not None else problem.to_matrix()
        return float(np.real(np.vdot(sv_data, mat @ sv_data)))
    raise ValueError(f"Unsupported VQE backend: {backend!r}")


def _evaluate_circuit_expectation_shots(
    ir: QdAlgorithmIR,
    problem: HamiltonianProblem,
    *,
    shots: int,
    seed: Optional[int],
    backend: str = "qiskit",
) -> Tuple[float, int, Dict[str, int]]:
    """Pauli 項ごとの基底回転＋測定回路を実行して期待値を推定する。"""
    n = problem.num_qubits
    terms = problem.q0_left_terms()
    energy = 0.0
    circuits_run = 0
    z_counts: Dict[str, int] = {}

    if backend == "qiskit":
        from qudas.gate.executor import QdGateExecutor
    elif backend == "pennylane":
        from qudas.exchange.pennylane_io import run_ir_counts_pennylane
    else:
        raise ValueError(f"Unsupported VQE backend: {backend!r}")

    # 同一の非恒等測定基底 (X/Y/Z の配置) は同じ回路実行結果を共有できる
    basis_groups: Dict[str, List[Tuple[str, float]]] = {}
    for pstr, coeff in terms:
        if all(ch == "I" for ch in pstr):
            energy += float(coeff)
            continue
        basis_key = "".join("Z" if ch == "I" else ch for ch in pstr)
        basis_groups.setdefault(basis_key, []).append((pstr, float(coeff)))

    for g_idx, (basis_key, group_terms) in enumerate(basis_groups.items()):
        rot = _basis_rotation_gates_for_pauli(basis_key)
        meas = [QdGateIR("measure", targets=[q], clbits=[q]) for q in range(n)]
        full_gates = list(ir.gates) + rot + meas
        run_seed = (int(seed) + g_idx * 97) if seed is not None else None

        if backend == "qiskit":
            block = QdGateBlock(gates=full_gates, num_qubits=n, label="vqe_term")
            inp = QdGateInput(blocks=[block])
            cfg: Dict[str, Any] = {"shots": int(shots)}
            if run_seed is not None:
                cfg["seed_simulator"] = run_seed
            executor = QdGateExecutor(provider="qiskit", provider_config=cfg)
            out = executor.run(inp)
            counts = dict(out.results["vqe_term"].get("counts") or {})
        else:
            term_ir = QdAlgorithmIR(gates=full_gates, num_qubits=n, num_clbits=n)
            counts = run_ir_counts_pennylane(term_ir, shots=int(shots), seed=run_seed)

        circuits_run += 1
        if basis_key == "Z" * n:
            z_counts = counts
        for pstr, coeff in group_terms:
            energy += coeff * _pauli_expectation_from_counts(counts, pstr)

    return float(energy), circuits_run, z_counts


@register_runner("vqe.qiskit")
def run_vqe(
    problem: Any, params: Dict[str, Any], package: Any = None
) -> QdExperimentResult:
    """VQE 実行 Runner（exact / shots 両モード対応・収束履歴・独立固有値検算付き）。"""
    if (
        not isinstance(problem, HamiltonianProblem)
        or getattr(problem, "problem_id", None) != "hamiltonian"
    ):
        raise ValueError(
            f"vqe.qiskit requires HamiltonianProblem (problem_id='hamiltonian'), got {type(problem).__name__}"
        )
    prob_errors = problem.validate()
    if prob_errors:
        raise ValueError("Invalid HamiltonianProblem: " + "; ".join(prob_errors))

    timer = Timer()
    ansatz = str(params.get("ansatz", "two_local"))
    reps = int(params.get("reps", 2))
    optimizer = str(params.get("optimizer", "cobyla")).lower()
    expectation_mode = str(params.get("expectation_mode", "exact")).lower()
    shots = int(params.get("shots", 1024))
    max_iter = int(params.get("max_iter", 80))
    seed = params.get("seed", None)
    backend = str(params.get("backend", "qiskit")).lower()

    try:
        from scipy.optimize import minimize

        if backend == "qiskit":
            import qiskit  # noqa: F401

            if expectation_mode == "shots":
                import qiskit_aer  # noqa: F401
        elif backend == "pennylane":
            import pennylane  # noqa: F401
    except ImportError as exc:
        return QdExperimentResult(
            status="error",
            message=f"Required dependency unavailable for VQE ({backend}/{expectation_mode}): {exc}",
            algorithm="vqe.qiskit",
            backend=backend,
            parameters=dict(params),
            random_seed=seed,
            sense="minimize",
            provenance=_build_runner_provenance(
                problem=problem,
                package=package,
                algorithm_id="vqe.qiskit",
                params=params,
                backend=backend,
                backend_capabilities={"paradigm": "gate", "requires_qpu": False},
                conversion_path=["hamiltonian_problem", f"vqe:{backend}"],
                conversion_kind="problem_level",
                dependencies=("qiskit", "scipy"),
                extra={"failure_info": {"status": "error", "message": str(exc)}},
            ),
        )

    n = problem.num_qubits
    n_params = num_ansatz_parameters(n, ansatz=ansatz, reps=reps)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-math.pi, math.pi, size=n_params)

    qiskit_op = problem.to_qiskit_op() if backend == "qiskit" else None
    dense_mat = problem.to_matrix() if n <= 10 else None

    history: List[Dict[str, Any]] = []
    eval_counter = {"evals": 0, "circuits": 0}
    last_z_counts: Dict[str, int] = {}

    def cost_fn(theta: np.ndarray) -> float:
        eval_idx = eval_counter["evals"]
        eval_counter["evals"] += 1
        ir = build_vqe_ansatz_ir(n, theta, ansatz=ansatz, reps=reps)
        if expectation_mode == "exact":
            val = _evaluate_circuit_expectation_exact(
                ir,
                problem,
                backend=backend,
                qiskit_op=qiskit_op,
                dense_matrix=dense_mat,
            )
            eval_counter["circuits"] += 1
        else:
            step_seed = (int(seed) + eval_idx * 1009) if seed is not None else None
            val, n_circ, zc = _evaluate_circuit_expectation_shots(
                ir,
                problem,
                shots=shots,
                seed=step_seed,
                backend=backend,
            )
            eval_counter["circuits"] += n_circ
            if zc:
                last_z_counts.clear()
                last_z_counts.update(zc)
        history.append({"iteration": eval_idx, "energy": float(val)})
        return float(val)

    if optimizer == "spsa":
        opt_theta, opt_energy = _run_spsa(cost_fn, x0, max_iter=max_iter, rng=rng)
        opt_success = True
        opt_message = "SPSA completed max_iter steps"
    else:
        method_map = {
            "cobyla": "COBYLA",
            "powell": "Powell",
            "nelder-mead": "Nelder-Mead",
            "bfgs": "BFGS",
        }
        scipy_method = method_map[optimizer]
        options: Dict[str, Any] = {"maxiter": max_iter}
        if scipy_method == "Nelder-Mead":
            options["maxfev"] = max_iter * max(4, n_params + 1)
        res_opt = minimize(cost_fn, x0, method=scipy_method, options=options)
        opt_theta = np.asarray(res_opt.x, dtype=float)
        opt_energy = float(res_opt.fun)
        opt_success = bool(getattr(res_opt, "success", True))
        opt_message = str(getattr(res_opt, "message", ""))

    # 最適パラメータでの最終回路 & 正確な状態ベクトル評価（比較参考値）
    best_ir = build_vqe_ansatz_ir(n, opt_theta, ansatz=ansatz, reps=reps)
    exact_eval_at_opt: Optional[float] = None
    gate_count = len(best_ir.gates)
    circuit_depth: Optional[int] = None
    if backend == "qiskit":
        qc_best = best_ir.to_qiskit()
        gate_count = int(qc_best.size())
        circuit_depth = int(qc_best.depth())
        exact_eval_at_opt = _evaluate_circuit_expectation_exact(
            best_ir,
            problem,
            backend="qiskit",
            qiskit_op=qiskit_op,
            dense_matrix=dense_mat,
        )
    elif backend == "pennylane":
        circuit_depth = reps + 1
        exact_eval_at_opt = _evaluate_circuit_expectation_exact(
            best_ir, problem, backend="pennylane", dense_matrix=dense_mat
        )

    # 小規模ハミルトニアンでは独立固有値計算で真の基底エネルギーと比較
    exact_ground_energy: Optional[float] = None
    gap_to_exact: Optional[float] = None
    if n <= 10:
        gs = problem.exact_ground_state()
        exact_ground_energy = float(gs["ground_energy"])
        gap_to_exact = float(opt_energy - exact_ground_energy)

    # Z 基底での最終測定（shots モードで未取得なら1回取得）
    if expectation_mode == "shots" and not last_z_counts:
        meas_gates = list(best_ir.gates) + [
            QdGateIR("measure", targets=[q], clbits=[q]) for q in range(n)
        ]
        if backend == "qiskit":
            from qudas.gate.executor import QdGateExecutor

            cfg = {"shots": shots}
            if seed is not None:
                cfg["seed_simulator"] = int(seed) + 99991
            g_out = QdGateExecutor(provider="qiskit", provider_config=cfg).run(
                QdGateInput(
                    blocks=[
                        QdGateBlock(gates=meas_gates, num_qubits=n, label="vqe_final")
                    ]
                )
            )
            last_z_counts = dict(g_out.results["vqe_final"].get("counts") or {})

    gate_output_dict = {}
    if last_z_counts:
        gate_out = QdGateOutput(
            {
                "vqe_final": {
                    "counts": dict(last_z_counts),
                    "shots": shots,
                    "bit_order": "little_endian",
                    "device": f"{backend}_{expectation_mode}",
                }
            }
        )
        gate_output_dict = _to_json_native(gate_out.to_dict())

    elapsed = timer.elapsed()
    backend_label = (
        f"qiskit_{'statevector' if expectation_mode == 'exact' else 'aer'}"
        if backend == "qiskit"
        else f"{backend}_{expectation_mode}"
    )

    eff_params = {
        "ansatz": ansatz,
        "reps": reps,
        "optimizer": optimizer,
        "expectation_mode": expectation_mode,
        "shots": shots,
        "max_iter": max_iter,
        "seed": seed,
        "backend": backend,
    }
    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="vqe.qiskit",
        params=eff_params,
        backend=backend_label,
        backend_capabilities={
            "paradigm": "gate",
            "simulator": True,
            "requires_qpu": False,
            "num_qubits": n,
            "expectation_mode": expectation_mode,
            "sdk": backend,
        },
        conversion_path=[
            "hamiltonian_problem",
            f"ansatz:{ansatz}",
            "qd_algorithm_ir",
            backend_label,
        ],
        conversion_kind="problem_level",
        dependencies=(
            ("qiskit", "scipy", "numpy")
            if backend == "qiskit"
            else (backend, "scipy", "numpy")
        ),
        verification_results={
            "exact_ground_energy": exact_ground_energy,
            "gap_to_exact": gap_to_exact,
            "exact_energy_at_optimal_params": exact_eval_at_opt,
            "global_optimality_guaranteed": False,
        },
        extra={
            "convergence_guarantee": "variational_heuristic_no_global_guarantee",
            "variational_principle_note": (
                "VQE provides a variational upper bound (up to shot noise in shots mode) "
                "and does NOT guarantee convergence to the global ground state."
            ),
            "bit_order": "little_endian",
            "optimizer_converged": opt_success,
            "optimizer_message": opt_message,
        },
    )

    solution_payload = {
        "ground_energy": float(opt_energy),
        "optimal_parameters": [float(v) for v in opt_theta],
        "exact_ground_energy": exact_ground_energy,
        "gap_to_exact": gap_to_exact,
        "exact_energy_at_optimal_params": exact_eval_at_opt,
        "num_evaluations": eval_counter["evals"],
        "num_circuits_executed": eval_counter["circuits"],
        "global_optimality_guaranteed": False,
    }

    return QdExperimentResult(
        solution=solution_payload,
        objective_value=float(opt_energy),
        problem_objective=float(opt_energy),
        minimized_energy=float(opt_energy),
        feasibility=True,
        sampling_distribution=last_z_counts or None,
        timing=TimingBreakdown(
            total_s=elapsed,
            classical_optimize_s=elapsed,
            qpu_s=None,
        ),
        backend=backend_label,
        algorithm="vqe.qiskit",
        parameters=eff_params,
        random_seed=seed,
        resources=ResourceInfo(
            num_qubits=n,
            num_variables=n_params,
            shots=(shots if expectation_mode == "shots" else None),
            gate_count=gate_count,
            circuit_depth=circuit_depth,
            extra={
                "num_evaluations": eval_counter["evals"],
                "num_circuits_executed": eval_counter["circuits"],
                "expectation_mode": expectation_mode,
                "ansatz": ansatz,
                "reps": reps,
            },
        ),
        sense="minimize",
        message=(
            f"VQE finished ({expectation_mode}, optimizer={optimizer}, evals={eval_counter['evals']}); "
            "variational estimate without global optimality guarantee."
        ),
        provenance=prov,
        raw={
            "convergence_history": history,
            "exact_ground_energy": exact_ground_energy,
            "gap_to_exact": gap_to_exact,
            "exact_energy_at_optimal_params": exact_eval_at_opt,
            "ansatz_ir": {
                "num_qubits": best_ir.num_qubits,
                "num_gates": len(best_ir.gates),
                "gates": [
                    {
                        "gate": g.gate,
                        "targets": list(g.targets),
                        "controls": list(g.controls),
                        "params": [float(p) for p in g.params],
                    }
                    for g in best_ir.gates
                ],
            },
            **({"gate_output": gate_output_dict} if gate_output_dict else {}),
        },
    )


@register_algorithm_class
class VQE(QdAlgorithm):
    """変分量子固有値ソルバー（Variational Quantum Eigensolver, ``vqe.qiskit``）。

    ``HamiltonianProblem`` を受け取り、Ansatz 回路と古典最適化器による
    量子・古典ハイブリッド反復で基底状態エネルギーを推定する。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` で主に読むキー:

    - ``ground_energy`` / ``optimal_parameters``
    - ``exact_ground_energy`` / ``gap_to_exact`` （参照可能な場合）
    - ``global_optimality_guaranteed``

    推定エネルギーは ``problem_objective`` にも入る。

    Examples
    --------
    >>> from qudas.algorithms import VQE  # doctest: +SKIP
    >>> from qudas.problem import HamiltonianProblem  # doctest: +SKIP
    >>> problem = HamiltonianProblem({"Z": 1.0, "X": 0.5})  # doctest: +SKIP
    >>> result = VQE(  # doctest: +SKIP
    ...     ansatz="two_local", reps=1, expectation_mode="exact",
    ...     max_iter=20, seed=0, backend="qiskit",
    ... ).run(problem)
    >>> result.status, round(result.problem_objective, 2)  # doctest: +SKIP
    ('ok', -1.12)
    """

    algorithm_id = "vqe.qiskit"
    name = "Variational Quantum Eigensolver (VQE)"
    version = "0.1.0"
    description = (
        "Variational Quantum Eigensolver for Pauli Hamiltonians supporting "
        "exact statevector and shot-based expectation estimation."
    )
    category = "variational_gate"
    compatible_problems = ("hamiltonian",)
    required_dependencies = ("qiskit", "scipy")
    required_dependencies_by_backend = {
        "qiskit": ("qiskit", "scipy"),
        "pennylane": ("pennylane", "scipy"),
    }
    backend_requirements = ("gate", "qiskit")
    required_problem_attrs = ("validate", "to_dict", "q0_left_terms")
    problem_data_kind = "hamiltonian_problem"
    io_semantics = {"bit_order": "little_endian", "objective_sense": "minimize"}
    pipeline_step_type_id = "qudas.algorithm.runner"

    _ALLOWED_KEYS = frozenset(
        {
            "ansatz",
            "reps",
            "optimizer",
            "expectation_mode",
            "shots",
            "max_iter",
            "seed",
            "backend",
        }
    )

    def __init__(
        self,
        ansatz: str = "two_local",
        reps: int = 2,
        optimizer: str = "cobyla",
        expectation_mode: str = "exact",
        shots: int = 1024,
        max_iter: int = 80,
        seed: Optional[int] = None,
        backend: str = "qiskit",
    ) -> None:
        super().__init__(
            ansatz=ansatz,
            reps=reps,
            optimizer=optimizer,
            expectation_mode=expectation_mode,
            shots=shots,
            max_iter=max_iter,
            seed=seed,
            backend=backend,
        )
        if self.backend == "pennylane":
            self.required_dependencies = ("pennylane", "scipy")
            self.backend_requirements = ("gate", "pennylane")

    @property
    def ansatz(self) -> str:
        return str(self._parameters["ansatz"])

    @property
    def reps(self) -> int:
        return int(self._parameters["reps"])

    @property
    def optimizer(self) -> str:
        return str(self._parameters["optimizer"])

    @property
    def expectation_mode(self) -> str:
        return str(self._parameters["expectation_mode"])

    @property
    def shots(self) -> int:
        return int(self._parameters["shots"])

    @property
    def max_iter(self) -> int:
        return int(self._parameters["max_iter"])

    @property
    def seed(self) -> Optional[int]:
        return self._parameters["seed"]

    @property
    def backend(self) -> str:
        return str(self._parameters["backend"])

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"VQE received unknown parameters: {unknown} (allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        ansatz = str(params.get("ansatz", "two_local"))
        if ansatz not in SUPPORTED_ANSATZ:
            raise ValueError(
                f"ansatz must be one of {SUPPORTED_ANSATZ}, got {ansatz!r}"
            )
        reps = _check_positive_int("reps", params.get("reps", 2))
        optimizer = str(params.get("optimizer", "cobyla")).lower()
        if optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {SUPPORTED_OPTIMIZERS}, got {optimizer!r}"
            )
        expectation_mode = str(params.get("expectation_mode", "exact")).lower()
        if expectation_mode not in SUPPORTED_EXPECTATION_MODES:
            raise ValueError(
                f"expectation_mode must be one of {SUPPORTED_EXPECTATION_MODES}, got {expectation_mode!r}"
            )
        shots = _check_positive_int("shots", params.get("shots", 1024))
        max_iter = _check_positive_int("max_iter", params.get("max_iter", 80))
        seed = _check_optional_seed(params.get("seed", None))
        backend = str(params.get("backend", "qiskit")).lower()
        if backend not in ("qiskit", "pennylane"):
            raise ValueError(
                f"backend must be 'qiskit' or 'pennylane', got {backend!r}"
            )
        return {
            "ansatz": ansatz,
            "reps": reps,
            "optimizer": optimizer,
            "expectation_mode": expectation_mode,
            "shots": shots,
            "max_iter": max_iter,
            "seed": seed,
            "backend": backend,
        }


# AlgorithmSpec をグローバル Registry へ登録
VQE_SPEC = register_algorithm(
    VQE.build_spec(
        default_parameters={
            "ansatz": "two_local",
            "reps": 2,
            "optimizer": "cobyla",
            "expectation_mode": "exact",
            "shots": 1024,
            "max_iter": 80,
            "seed": None,
            "backend": "qiskit",
        }
    )
)

__all__ = [
    "VQE",
    "VQE_SPEC",
    "SUPPORTED_ANSATZ",
    "SUPPORTED_OPTIMIZERS",
    "SUPPORTED_EXPECTATION_MODES",
    "build_vqe_ansatz_ir",
    "num_ansatz_parameters",
    "run_vqe",
]
