"""SDK 非依存 QAOA エンジン（Qiskit / PennyLane 両バックエンド共通）。

数学的定式化:
    初期状態 ``|+>^n`` に対し、コストハミルトニアン ``H_C`` とミキサ
    ``H_M = sum_i X_i`` の交互時間発展を適用する::

        |gamma, beta> = prod_{l=1..p}
            exp(-i * beta_l * H_M) * exp(-i * gamma_l * H_C) |+>^n

    ここでバイナリ QUBO（最小化エネルギー
    ``E(x) = offset + sum_i a_i x_i + sum_{i<j} b_{ij} x_i x_j``）
    に対して変数変換 ``x_i = (1 - Z_i) / 2`` を適用し、厳密な Ising 表現::

        H_C = ising_offset + sum_i h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j

    を構成する。Qiskit・PennyLane 双方とも同一の ``QdAlgorithmIR`` 回路を経由して
    シミュレーション（状態ベクトル厳密期待値 / 有限ショット測定）を実行し、
    little-endian 規約で統一された ``QdExperimentResult`` を返す。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qudas.algorithm.runners import (
    _build_runner_provenance,
    _problem_provenance,
    _to_json_native,
)
from qudas.exchange.normalize import bitstring_to_assignment
from qudas.gate.block import QdGateBlock
from qudas.gate.gate_ir import QdGateIR
from qudas.gate.input import QdGateInput
from qudas.gate.ir import QdAlgorithmIR
from qudas.gate.output import QdGateOutput
from qudas.model.provenance import collect_execution_environment
from qudas.result.common import QdExperimentResult, ResourceInfo, Timer, TimingBreakdown

SUPPORTED_QAOA_BACKENDS: Tuple[str, ...] = ("qiskit", "pennylane")
SUPPORTED_QAOA_OPTIMIZERS: Tuple[str, ...] = (
    "finite_diff",
    "cobyla",
    "powell",
    "nelder-mead",
    "spsa",
)
SUPPORTED_QAOA_EXPECTATION_MODES: Tuple[str, ...] = ("shots", "exact")
SUPPORTED_QAOA_PROBLEM_SCOPES: Tuple[str, ...] = ("maxcut", "general_qubo")


def qubo_to_ising_hamiltonian(
    qubo: Dict[Tuple[Any, Any], float],
    variables: Sequence[str],
    offset: float = 0.0,
    *,
    constant: Optional[float] = None,
) -> Dict[str, Any]:
    """QUBO (x in {0, 1}^n) を ``x_i = (1 - Z_i) / 2`` で厳密に Ising 表現へ変換する。"""
    eff_offset = float(constant) if constant is not None else float(offset)
    var_list = [str(v) for v in variables]
    if not var_list:
        raise ValueError("QAOA requires at least 1 variable")
    var_to_idx = {v: i for i, v in enumerate(var_list)}
    n = len(var_list)

    linear: Dict[int, float] = {}
    quadratic: Dict[Tuple[int, int], float] = {}
    for (u, v), raw_coeff in qubo.items():
        coeff = float(raw_coeff)
        if abs(coeff) <= 0.0:
            continue
        su, sv = str(u), str(v)
        if su not in var_to_idx or sv not in var_to_idx:
            raise ValueError(f"QUBO key {(u, v)!r} references unknown variable")
        iu, iv = var_to_idx[su], var_to_idx[sv]
        if iu == iv:
            linear[iu] = linear.get(iu, 0.0) + coeff
        else:
            pair = (iu, iv) if iu < iv else (iv, iu)
            quadratic[pair] = quadratic.get(pair, 0.0) + coeff

    ising_offset = eff_offset
    h: Dict[int, float] = {}
    J: Dict[Tuple[int, int], float] = {}

    for i, a_i in linear.items():
        if abs(a_i) <= 1e-15:
            continue
        ising_offset += 0.5 * a_i
        h[i] = h.get(i, 0.0) - 0.5 * a_i

    for (i, j), b_ij in quadratic.items():
        if abs(b_ij) <= 1e-15:
            continue
        ising_offset += 0.25 * b_ij
        h[i] = h.get(i, 0.0) - 0.25 * b_ij
        h[j] = h.get(j, 0.0) - 0.25 * b_ij
        J[(i, j)] = J.get((i, j), 0.0) + 0.25 * b_ij

    h_clean = {i: float(val) for i, val in sorted(h.items()) if abs(val) > 1e-15}
    J_clean = {pair: float(val) for pair, val in sorted(J.items()) if abs(val) > 1e-15}

    return {
        "variables": var_list,
        "var_to_idx": var_to_idx,
        "num_qubits": n,
        "h": h_clean,
        "J": J_clean,
        "ising_offset": float(ising_offset),
        "qubo_offset": float(eff_offset),
        "qubo_linear": linear,
        "qubo_quadratic": quadratic,
    }


def ising_energy_from_bitstring(
    bits: str,
    ising: Dict[str, Any],
    *,
    bit_order: str = "little_endian",
) -> float:
    """ビット列（既定 little-endian）に対する Ising コストハミルトニアン固有値 E_C(z) を計算。"""
    n = int(ising["num_qubits"])
    clean = str(bits).replace(" ", "")
    if bit_order == "little_endian":
        # bits[n - 1 - q] が量子ビット q の値
        z_vals = [1.0 if (clean[n - 1 - q] == "0") else -1.0 for q in range(n)]
    elif bit_order == "big_endian":
        z_vals = [1.0 if (clean[q] == "0") else -1.0 for q in range(n)]
    else:
        raise ValueError(f"Unsupported bit_order: {bit_order!r}")

    energy = float(ising["ising_offset"])
    for q, hi in ising["h"].items():
        energy += hi * z_vals[q]
    for (i, j), jij in ising["J"].items():
        energy += jij * z_vals[i] * z_vals[j]
    return float(energy)


def ising_diagonal_energies(ising: Dict[str, Any]) -> np.ndarray:
    """little-endian 基底インデックス 0..(2^n - 1) に対する厳密 H_C 固有値ベクトル。"""
    n = int(ising["num_qubits"])
    dim = 1 << n
    energies = np.full(dim, float(ising["ising_offset"]), dtype=float)
    states = np.arange(dim, dtype=np.int64)
    z_by_q = {q: np.where(((states >> q) & 1) == 0, 1.0, -1.0) for q in range(n)}
    for q, hi in ising["h"].items():
        energies += hi * z_by_q[q]
    for (i, j), jij in ising["J"].items():
        energies += jij * z_by_q[i] * z_by_q[j]
    return energies


def build_qaoa_ir(
    ising: Dict[str, Any],
    gamma: Sequence[float],
    beta: Sequence[float],
    *,
    include_measurements: bool = False,
) -> QdAlgorithmIR:
    """SDK 非依存 ``QdAlgorithmIR`` として QAOA 回路を生成する。

    演算子適用順序:
        1. ``|+>^n`` 準備 (全量子ビットに ``h``)
        2. 各層 ``l = 0..p-1`` に対し ``exp(-i gamma[l] H_C)`` → ``exp(-i beta[l] H_M)``
    """
    if len(gamma) != len(beta):
        raise ValueError(
            f"gamma and beta must have equal length p, got {len(gamma)} and {len(beta)}"
        )
    p = len(gamma)
    n = int(ising["num_qubits"])
    h_terms: Dict[int, float] = ising["h"]
    J_terms: Dict[Tuple[int, int], float] = ising["J"]

    gates: List[QdGateIR] = [QdGateIR("h", targets=[q]) for q in range(n)]
    for layer in range(p):
        g = float(gamma[layer])
        b = float(beta[layer])
        # exp(-i * g * h_q * Z_q) = R_Z(2 * g * h_q)
        for q, h_q in h_terms.items():
            gates.append(QdGateIR("rz", targets=[q], params=[2.0 * g * h_q]))
        # exp(-i * g * J_ij * Z_i Z_j) = CNOT(i,j) R_Z(2 * g * J_ij)@j CNOT(i,j)
        for (i, j), j_ij in J_terms.items():
            gates.append(QdGateIR("cx", controls=[i], targets=[j]))
            gates.append(QdGateIR("rz", targets=[j], params=[2.0 * g * j_ij]))
            gates.append(QdGateIR("cx", controls=[i], targets=[j]))
        # exp(-i * b * X_q) = R_X(2 * b)
        for q in range(n):
            gates.append(QdGateIR("rx", targets=[q], params=[2.0 * b]))

    if include_measurements:
        for q in range(n):
            gates.append(QdGateIR("measure", targets=[q], clbits=[q]))

    return QdAlgorithmIR(
        gates=gates,
        num_qubits=n,
        num_clbits=(n if include_measurements else None),
    )


def exact_qaoa_statevector_reference(
    ising: Dict[str, Any],
    gamma: Sequence[float],
    beta: Sequence[float],
) -> np.ndarray:
    """ゲート分解から独立した厳密行列積による little-endian QAOA 状態ベクトル。"""
    n = int(ising["num_qubits"])
    dim = 1 << n
    diag_hc = ising_diagonal_energies(ising)
    # 初期状態 |+>^{\otimes n}
    psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=complex)

    for g, b in zip(gamma, beta):
        # Cost evolution exp(-i * gamma * H_C)（グローバル位相込み厳密定義）
        psi = np.exp(-1j * float(g) * diag_hc) * psi
        # Mixer evolution exp(-i * beta * sum_q X_q) = \otimes_q (cos(b) I - i sin(b) X)
        cb = math.cos(float(b))
        sb = -1j * math.sin(float(b))
        tensor = psi.reshape([2] * n)
        for q in range(n):
            # little-endian では軸 (n - 1 - q) が量子ビット q に対応
            axis = n - 1 - q
            t_moved = np.moveaxis(tensor, axis, 0)
            s0 = t_moved[0]
            s1 = t_moved[1]
            new0 = cb * s0 + sb * s1
            new1 = sb * s0 + cb * s1
            t_updated = np.stack([new0, new1], axis=0)
            tensor = np.moveaxis(t_updated, 0, axis)
        psi = tensor.reshape(dim)
    return np.ascontiguousarray(psi, dtype=complex)


def _extract_circuit_resources(
    ir: QdAlgorithmIR, backend: str
) -> Tuple[int, Optional[int]]:
    if backend == "qiskit":
        qc = ir.to_qiskit()
        return int(qc.size()), int(qc.depth())
    if backend == "pennylane":
        from qudas.exchange.pennylane_io import ir_to_pennylane_tape

        tape = ir_to_pennylane_tape(ir)
        depth = None
        try:
            depth = int(tape.graph.get_depth())
        except Exception:  # noqa: BLE001
            depth = None
        return int(len(tape.operations)), depth
    return len(ir.gates), None


def _simulate_qaoa_statevector(ir: QdAlgorithmIR, backend: str) -> np.ndarray:
    if backend == "qiskit":
        from qiskit.quantum_info import Statevector

        qc = ir.to_qiskit()
        return np.asarray(Statevector.from_instruction(qc).data, dtype=complex)
    if backend == "pennylane":
        from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane

        return np.asarray(simulate_ir_statevector_pennylane(ir), dtype=complex)
    raise ValueError(f"Unsupported QAOA backend: {backend!r}")


def _run_qaoa_shots(
    ir_meas: QdAlgorithmIR,
    *,
    backend: str,
    shots: int,
    seed: Optional[int],
) -> Dict[str, int]:
    n = int(ir_meas.num_qubits or 0)
    if backend == "qiskit":
        from qudas.gate.executor import QdGateExecutor

        cfg: Dict[str, Any] = {"shots": int(shots)}
        if seed is not None:
            cfg["seed_simulator"] = int(seed)
        block = QdGateBlock(gates=ir_meas.gates, num_qubits=n, label="block0")
        out = QdGateExecutor(provider="qiskit", provider_config=cfg).run(
            QdGateInput(blocks=[block])
        )
        block_res = out.results["block0"]
        if "fallback" in str(block_res.get("device", "")):
            raise RuntimeError("Qiskit Aer unavailable (refusing naive fallback)")
        return {str(k): int(v) for k, v in (block_res.get("counts") or {}).items()}
    if backend == "pennylane":
        from qudas.gate.executor import QdGateExecutor

        cfg = {"shots": int(shots)}
        if seed is not None:
            cfg["seed"] = int(seed)
        block = QdGateBlock(gates=ir_meas.gates, num_qubits=n, label="block0")
        out = QdGateExecutor(provider="pennylane", provider_config=cfg).run(
            QdGateInput(blocks=[block])
        )
        return {
            str(k): int(v)
            for k, v in (out.results["block0"].get("counts") or {}).items()
        }
    raise ValueError(f"Unsupported QAOA backend: {backend!r}")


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


def _problem_energy_evaluator(problem: Any, ising: Dict[str, Any]):
    if hasattr(problem, "evaluate_energy"):

        def _eval_sol(sol: Dict[str, int]) -> float:
            return float(problem.evaluate_energy(sol))

        return _eval_sol

    def _eval_bits_fallback(sol: Dict[str, int]) -> float:
        var_names = ising["variables"]
        bits = "".join(str(int(sol.get(v, 0))) for v in reversed(var_names))
        return ising_energy_from_bitstring(bits, ising, bit_order="little_endian")

    return _eval_bits_fallback


def _select_best_solution_from_distribution(
    problem: Any,
    var_names: Sequence[str],
    probs_by_bits: Dict[str, float],
    *,
    constraints_enforced: bool,
) -> Tuple[Dict[str, int], Dict[str, Any], bool]:
    """観測ビット列分布から問題規約・制約に整合する最良解を選抜する。"""
    sense = str(getattr(problem, "sense", "maximize")).lower()
    ordered_bits = [
        bits
        for bits, _ in sorted(
            probs_by_bits.items(), key=lambda kv: (-float(kv[1]), str(kv[0]))
        )
    ]
    if not ordered_bits:
        raise ValueError("Empty measurement/state probability distribution")

    top_bits = ordered_bits[0]
    top_sol = bitstring_to_assignment(top_bits, var_names, bit_order="little_endian")
    top_reeval = (
        problem.reevaluate(top_sol)
        if hasattr(problem, "reevaluate")
        else {
            "solution": top_sol,
            "objective": float(problem.evaluate(top_sol)),
            "feasible": True,
        }
    )

    if not constraints_enforced or bool(top_reeval.get("feasible", True)):
        return top_sol, top_reeval, bool(top_reeval.get("feasible", True))

    # 制約強制問題では観測されたサンプルのうち制約充足する最良目的値の候補を探索
    best_feas_sol: Optional[Dict[str, int]] = None
    best_feas_reeval: Optional[Dict[str, Any]] = None
    best_feas_obj = float("-inf") if sense == "maximize" else float("inf")

    for bits_cand in ordered_bits:
        cand_sol = bitstring_to_assignment(
            bits_cand, var_names, bit_order="little_endian"
        )
        cand_reeval = (
            problem.reevaluate(cand_sol)
            if hasattr(problem, "reevaluate")
            else {
                "solution": cand_sol,
                "objective": float(problem.evaluate(cand_sol)),
                "feasible": True,
            }
        )
        if not cand_reeval.get("feasible", False):
            continue
        raw_obj = cand_reeval.get("objective")
        if raw_obj is None or not math.isfinite(float(raw_obj)):
            continue
        obj_val = float(raw_obj)
        better = (
            (obj_val > best_feas_obj)
            if sense == "maximize"
            else (obj_val < best_feas_obj)
        )
        if better:
            best_feas_obj = obj_val
            best_feas_sol = cand_sol
            best_feas_reeval = cand_reeval

    if best_feas_sol is not None and best_feas_reeval is not None:
        return best_feas_sol, best_feas_reeval, True
    return top_sol, top_reeval, False


def _validate_qaoa_problem_compatibility(
    problem: Any,
    *,
    problem_scope: str,
    max_qubits: int,
) -> None:
    pid = getattr(problem, "problem_id", None)
    if problem_scope == "maxcut":
        if pid != "maxcut":
            raise ValueError(
                f"Problem {pid!r} is not compatible with QAOA(problem_scope='maxcut') "
                "(allowed=['maxcut'])"
            )
    elif problem_scope == "general_qubo":
        allowed = ("maxcut", "knapsack", "tsp", "binary_optimization")
        if pid not in allowed:
            raise ValueError(
                f"Problem {pid!r} is not compatible with QAOA(problem_scope='general_qubo') "
                f"(allowed={list(allowed)})"
            )
        if not hasattr(problem, "to_model") or not hasattr(problem, "reevaluate"):
            raise ValueError(
                f"Problem {pid!r} must implement to_model('qubo') and reevaluate() for QAOA"
            )
    else:
        raise ValueError(
            f"Unsupported problem_scope={problem_scope!r} (expected {SUPPORTED_QAOA_PROBLEM_SCOPES})"
        )

    variables = list(getattr(problem, "variables", [])) or (
        [f"x{n}" for n in getattr(problem, "nodes", [])]
    )
    n_qubits = len(variables)
    if n_qubits < 1:
        raise ValueError("QAOA problem must have at least 1 binary variable")
    if pid == "tsp" and int(getattr(problem, "n", 0)) > 3 and n_qubits > max_qubits:
        raise ValueError(
            f"TSP with n={getattr(problem, 'n', '?')} cities requires {n_qubits} qubits "
            f"(exceeds max_qubits={max_qubits}); QAOA currently restricts TSP to small instances "
            f"within max_qubits."
        )
    if n_qubits > max_qubits:
        raise ValueError(
            f"Problem {pid!r} requires {n_qubits} qubits, exceeding QAOA max_qubits={max_qubits}"
        )


def _resolve_effective_max_qubits(
    max_qubits: Any,
    *,
    problem_scope: str,
    expectation_mode: str,
) -> int:
    if max_qubits is None:
        if problem_scope == "general_qubo" or expectation_mode == "exact":
            return 12
        return 16
    if (
        isinstance(max_qubits, bool)
        or not isinstance(max_qubits, int)
        or max_qubits < 1
    ):
        raise ValueError(
            f"QAOA parameter 'max_qubits' must be int >= 1 or None, got {max_qubits!r}"
        )
    return int(max_qubits)


def run_qaoa(
    problem: Any, params: Dict[str, Any], package: Any = None
) -> QdExperimentResult:
    """Qiskit / PennyLane 両対応 QAOA 共通 Runner。"""
    timer = Timer()

    p = params.get("p", 1)
    shots = params.get("shots", 512)
    reps = params.get("opt_steps", 20)
    lr = params.get("lr", 0.4)
    seed = params.get("seed", None)
    backend = str(params.get("backend", "qiskit")).lower()
    expectation_mode = str(params.get("expectation_mode", "shots")).lower()
    optimizer = str(params.get("optimizer", "finite_diff")).lower()
    raw_init = params.get("init_params", None)
    problem_scope = str(params.get("problem_scope", "maxcut")).lower()
    raw_max_qubits = params.get("max_qubits", None)

    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError(f"QAOA parameter 'p' must be int >= 1, got {p!r}")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError(f"QAOA parameter 'shots' must be int >= 1, got {shots!r}")
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError(f"QAOA parameter 'opt_steps' must be int >= 1, got {reps!r}")
    if (
        isinstance(lr, bool)
        or not isinstance(lr, (int, float))
        or not math.isfinite(float(lr))
        or float(lr) <= 0.0
    ):
        raise ValueError(f"QAOA parameter 'lr' must be finite float > 0, got {lr!r}")
    lr = float(lr)
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(
                f"QAOA parameter 'seed' must be int >= 0 or None, got {seed!r}"
            )
    if backend not in SUPPORTED_QAOA_BACKENDS:
        raise ValueError(
            f"QAOA backend must be one of {SUPPORTED_QAOA_BACKENDS}, got {backend!r}"
        )
    if expectation_mode not in SUPPORTED_QAOA_EXPECTATION_MODES:
        raise ValueError(
            f"QAOA expectation_mode must be one of {SUPPORTED_QAOA_EXPECTATION_MODES}, got {expectation_mode!r}"
        )
    if optimizer not in SUPPORTED_QAOA_OPTIMIZERS:
        raise ValueError(
            f"QAOA optimizer must be one of {SUPPORTED_QAOA_OPTIMIZERS}, got {optimizer!r}"
        )
    max_qubits = _resolve_effective_max_qubits(
        raw_max_qubits,
        problem_scope=problem_scope,
        expectation_mode=expectation_mode,
    )

    _validate_qaoa_problem_compatibility(
        problem, problem_scope=problem_scope, max_qubits=max_qubits
    )

    init_params_norm: Optional[List[float]] = None
    if raw_init is not None:
        if not isinstance(raw_init, (list, tuple, np.ndarray)):
            raise TypeError(
                "QAOA parameter 'init_params' must be a sequence of floats or None"
            )
        init_params_norm = [float(v) for v in raw_init]
        if len(init_params_norm) != 2 * p:
            raise ValueError(
                f"init_params length must be 2*p={2 * p}, got {len(init_params_norm)}"
            )
        if not all(math.isfinite(v) for v in init_params_norm):
            raise ValueError("init_params entries must be finite floats")

    eff_params: Dict[str, Any] = {
        "p": p,
        "shots": shots,
        "opt_steps": reps,
        "lr": lr,
        "seed": seed,
        "backend": backend,
        "expectation_mode": expectation_mode,
        "optimizer": optimizer,
        "init_params": init_params_norm,
        "problem_scope": problem_scope,
        "max_qubits": (int(raw_max_qubits) if raw_max_qubits is not None else None),
    }

    req_deps: Tuple[str, ...]
    if backend == "qiskit":
        req_deps = (
            ("qiskit", "qiskit-aer", "numpy")
            if expectation_mode == "shots"
            else ("qiskit", "numpy")
        )
    else:
        req_deps = ("pennylane", "numpy")
    if optimizer in ("cobyla", "powell", "nelder-mead"):
        req_deps = req_deps + ("scipy",)

    try:
        if backend == "qiskit":
            import qiskit  # noqa: F401

            if expectation_mode == "shots":
                import qiskit_aer  # noqa: F401
        else:
            import pennylane  # noqa: F401

        if optimizer in ("cobyla", "powell", "nelder-mead"):
            from scipy.optimize import minimize  # noqa: F401
    except ImportError as exc:
        return QdExperimentResult(
            status="error",
            message=f"Required dependency unavailable for QAOA ({backend}/{expectation_mode}): {exc}",
            algorithm="qaoa.qiskit",
            backend=backend,
            parameters=eff_params,
            random_seed=seed,
            sense=str(getattr(problem, "sense", "maximize")),
            provenance={
                **_problem_provenance(problem),
                "algorithm_id": "qaoa.qiskit",
                "backend": backend,
                "sdk": backend,
                "environment": collect_execution_environment(req_deps),
                "failure_info": {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            },
        )

    var_names = list(getattr(problem, "variables", [])) or [
        f"x{node}" for node in problem.nodes
    ]
    qubo = problem.to_model("qubo")
    const_offset = float(getattr(problem, "constant", 0.0))
    ising = qubo_to_ising_hamiltonian(qubo, var_names, offset=const_offset)
    n = int(ising["num_qubits"])
    diag_energies = (
        ising_diagonal_energies(ising)
        if (expectation_mode == "exact" or n <= 16)
        else None
    )
    sense = str(getattr(problem, "sense", "maximize")).lower()
    energy_of_sol = _problem_energy_evaluator(problem, ising)

    rng = np.random.default_rng(seed)
    if init_params_norm is not None:
        theta0 = np.asarray(init_params_norm, dtype=float)
    else:
        theta0 = np.concatenate([rng.random(p) * np.pi, rng.random(p) * np.pi])

    history: List[Dict[str, Any]] = []
    eval_counter = {"evals": 0, "circuits": 0}
    last_counts: Dict[str, int] = {}
    last_ir_unitary: Optional[QdAlgorithmIR] = None

    def expected_energy_from_counts(counts: Dict[str, int]) -> float:
        total = sum(int(c) for c in counts.values())
        if total <= 0:
            return float("inf")
        acc = 0.0
        for bits, c in counts.items():
            sol = bitstring_to_assignment(bits, var_names, bit_order="little_endian")
            acc += energy_of_sol(sol) * int(c)
        return float(acc / total)

    def evaluate_theta(theta: Sequence[float], step_seed: Optional[int]) -> float:
        nonlocal last_ir_unitary
        g = theta[:p]
        b = theta[p:]
        ir_unitary = build_qaoa_ir(ising, g, b, include_measurements=False)
        last_ir_unitary = ir_unitary
        eval_counter["circuits"] += 1
        if expectation_mode == "exact":
            sv = _simulate_qaoa_statevector(ir_unitary, backend)
            probs = np.real(np.conj(sv) * sv)
            return float(np.dot(probs, diag_energies))
        ir_meas = build_qaoa_ir(ising, g, b, include_measurements=True)
        counts = _run_qaoa_shots(ir_meas, backend=backend, shots=shots, seed=step_seed)
        last_counts.clear()
        last_counts.update(counts)
        return expected_energy_from_counts(counts)

    if optimizer == "finite_diff":
        theta = theta0.copy()
        best_theta = theta.copy()
        best_energy = float("inf")
        best_step_counts: Dict[str, int] = {}
        eps = 1e-1
        for step_idx in range(reps):
            step_seed = (int(seed) + step_idx * 1000) if seed is not None else None
            energy = evaluate_theta(theta, step_seed)
            eval_counter["evals"] += 1
            step_counts_snapshot = dict(last_counts)
            history.append(
                {
                    "iteration": step_idx,
                    "energy": float(energy),
                    "objective_estimate": float(
                        -energy if sense == "maximize" else energy
                    ),
                }
            )
            if energy < best_energy:
                best_energy = float(energy)
                best_theta = theta.copy()
                if step_counts_snapshot:
                    best_step_counts = step_counts_snapshot

            grad = np.zeros(2 * p, dtype=float)
            for idx_p in range(2 * p):
                t2 = theta.copy()
                t2[idx_p] += eps
                sub_seed = (
                    (int(step_seed) + 1 + idx_p) if step_seed is not None else None
                )
                e2 = evaluate_theta(t2, sub_seed)
                grad[idx_p] = (e2 - energy) / eps
            theta = theta - lr * grad
        opt_theta = best_theta
        opt_energy = best_energy
        opt_success = True
        opt_message = f"finite_diff completed {reps} iterations"
        if expectation_mode == "shots" and best_step_counts:
            last_counts = best_step_counts
    else:

        def _obj(theta_vec: np.ndarray) -> float:
            idx_eval = eval_counter["evals"]
            eval_counter["evals"] += 1
            s_seed = (int(seed) + idx_eval * 1009) if seed is not None else None
            val = evaluate_theta(theta_vec, s_seed)
            history.append(
                {
                    "iteration": idx_eval,
                    "energy": float(val),
                    "objective_estimate": float(-val if sense == "maximize" else val),
                }
            )
            return float(val)

        if optimizer == "spsa":
            opt_theta, opt_energy = _run_spsa(_obj, theta0, max_iter=reps, rng=rng)
            opt_success = True
            opt_message = f"SPSA completed {reps} iterations"
        else:
            from scipy.optimize import minimize

            method_map = {
                "cobyla": "COBYLA",
                "powell": "Powell",
                "nelder-mead": "Nelder-Mead",
            }
            scipy_method = method_map[optimizer]
            options: Dict[str, Any] = {"maxiter": reps}
            if scipy_method == "Nelder-Mead":
                options["maxfev"] = reps * max(4, 2 * p + 1)
            res_opt = minimize(_obj, theta0, method=scipy_method, options=options)
            opt_theta = np.asarray(res_opt.x, dtype=float)
            opt_energy = float(res_opt.fun)
            opt_success = bool(getattr(res_opt, "success", True))
            opt_message = str(getattr(res_opt, "message", ""))

    # 最適パラメータでの最終回路構築・厳密エネルギー & 分布評価
    opt_gamma = opt_theta[:p]
    opt_beta = opt_theta[p:]
    best_ir = build_qaoa_ir(ising, opt_gamma, opt_beta, include_measurements=False)
    gate_count, circuit_depth = _extract_circuit_resources(best_ir, backend)

    exact_energy_at_opt: Optional[float] = None
    probs_vec: Optional[np.ndarray] = None
    if expectation_mode == "exact" or n <= 12:
        sv_best = _simulate_qaoa_statevector(best_ir, backend)
        probs_vec = np.real(np.conj(sv_best) * sv_best)
        assert diag_energies is not None
        exact_energy_at_opt = float(np.dot(probs_vec, diag_energies))

    # 最終サンプル分布取得
    final_counts: Optional[Dict[str, int]] = None
    if expectation_mode == "shots":
        if optimizer == "finite_diff" and last_counts:
            # 既存互換: finite_diff 時は最良ステップで得られたカウントを最終サンプリング分布としても利用
            final_counts = dict(last_counts)
        else:
            final_seed = (int(seed) + 99991) if seed is not None else None
            ir_final_meas = build_qaoa_ir(
                ising, opt_gamma, opt_beta, include_measurements=True
            )
            final_counts = _run_qaoa_shots(
                ir_final_meas, backend=backend, shots=shots, seed=final_seed
            )
        total_c = sum(final_counts.values())
        probs_by_bits = {b: c / total_c for b, c in final_counts.items()}
    else:
        assert probs_vec is not None
        probs_by_bits = {
            format(idx, f"0{n}b"): float(pr)
            for idx, pr in enumerate(probs_vec)
            if float(pr) > 1e-12
        }

    # 問題に応じた制約強制判定（Knapsack / TSP は基本ハード制約、MaxCut は enforce_constraints に従う）
    has_hard_problem_constraints = getattr(problem, "problem_id", None) in (
        "knapsack",
        "tsp",
    )
    constraints_enforced = bool(
        getattr(problem, "enforce_constraints", False) or has_hard_problem_constraints
    )

    best_sol, reeval, feasible_sample_found = _select_best_solution_from_distribution(
        problem,
        var_names,
        probs_by_bits,
        constraints_enforced=constraints_enforced,
    )
    raw_obj = reeval.get("objective")
    safe_obj = (
        float(raw_obj)
        if raw_obj is not None and math.isfinite(float(raw_obj))
        else None
    )
    final_feas = bool(reeval.get("feasible", True))
    sol_energy = float(energy_of_sol(best_sol))

    # 既存 QdGateOutput 形式（shots 時のみ実測定分布を保持）
    gate_output_dict: Dict[str, Any] = {}
    backend_label = (
        f"qiskit_{'statevector' if expectation_mode == 'exact' else 'aer'}"
        if backend == "qiskit"
        else f"pennylane_{expectation_mode}"
    )
    if final_counts is not None:
        gate_out = QdGateOutput(
            {
                "block0": {
                    "solution": dict(best_sol),
                    "counts": dict(final_counts),
                    "shots": shots,
                    "bit_order": "little_endian",
                    "device": backend_label,
                }
            }
        )
        gate_output_dict = _to_json_native(gate_out.to_dict())

    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="qaoa.qiskit",
        params=eff_params,
        backend=backend_label,
        backend_capabilities={
            "paradigm": "gate",
            "simulator": True,
            "requires_qpu": False,
            "num_qubits": n,
            "expectation_mode": expectation_mode,
            "sdk": backend,
            "max_qubits_supported": max_qubits,
        },
        conversion_path=[
            "problem",
            "ising_hamiltonian",
            "qd_algorithm_ir",
            backend_label,
        ],
        conversion_kind="problem_level",
        dependencies=req_deps,
        verification_results={
            "reevaluated": True,
            "feasible": final_feas,
            "feasible_sample_found": feasible_sample_found,
            "exact_energy_at_optimal_params": exact_energy_at_opt,
            "global_optimality_guaranteed": False,
        },
        extra={
            "framework": backend,
            "sdk": backend,
            "expectation_mode": expectation_mode,
            "optimizer": optimizer,
            "optimizer_converged": opt_success,
            "optimizer_message": opt_message,
            "initial_parameters": [float(v) for v in theta0],
            "optimal_parameters": [float(v) for v in opt_theta],
            "final_gamma": [float(v) for v in opt_gamma],
            "final_beta": [float(v) for v in opt_beta],
            "ising_offset": float(ising["ising_offset"]),
            "num_ising_terms": int(len(ising["h"]) + len(ising["J"])),
            "bit_order": "little_endian",
            "variable_order": list(var_names),
            "problem_scope": problem_scope,
            "constraints_enforced": constraints_enforced,
            "feasible_sample_found": feasible_sample_found,
        },
    )

    final_exp_energy = (
        float(
            sum(
                ising_energy_from_bitstring(b, ising) * pr
                for b, pr in probs_by_bits.items()
            )
        )
        if expectation_mode == "shots"
        else exact_energy_at_opt
    )

    elapsed = timer.elapsed()
    return QdExperimentResult(
        solution=_to_json_native(best_sol),
        objective_value=safe_obj,
        problem_objective=safe_obj,
        minimized_energy=sol_energy if math.isfinite(sol_energy) else None,
        feasibility=final_feas,
        sampling_distribution=final_counts,
        timing=TimingBreakdown(
            total_s=elapsed,
            classical_optimize_s=elapsed,
            qpu_s=None,
        ),
        backend=backend_label,
        algorithm="qaoa.qiskit",
        parameters=eff_params,
        random_seed=seed,
        resources=ResourceInfo(
            num_qubits=n,
            num_variables=len(var_names),
            shots=(shots if expectation_mode == "shots" else None),
            gate_count=gate_count,
            circuit_depth=circuit_depth,
            extra={
                "num_evaluations": eval_counter["evals"],
                "num_circuits_executed": eval_counter["circuits"],
                "expectation_mode": expectation_mode,
                "optimizer": optimizer,
                "sdk": backend,
            },
        ),
        sense=sense,
        message=(
            f"QAOA finished (sdk={backend}, mode={expectation_mode}, optimizer={optimizer}); "
            "variational heuristic without global optimality guarantee."
        ),
        provenance=prov,
        raw={
            "convergence_history": history,
            "exact_energy_at_optimal_params": exact_energy_at_opt,
            "final_expectation_energy": final_exp_energy,
            "optimal_parameters": [float(v) for v in opt_theta],
            "final_gamma": [float(v) for v in opt_gamma],
            "final_beta": [float(v) for v in opt_beta],
            **({"gate_output": gate_output_dict} if gate_output_dict else {}),
            **(
                {
                    "state_probabilities": {
                        k: float(v)
                        for k, v in sorted(
                            probs_by_bits.items(), key=lambda kv: kv[1], reverse=True
                        )[: min(16, len(probs_by_bits))]
                    }
                }
                if expectation_mode == "exact"
                else {}
            ),
        },
    )


__all__ = [
    "SUPPORTED_QAOA_BACKENDS",
    "SUPPORTED_QAOA_OPTIMIZERS",
    "SUPPORTED_QAOA_EXPECTATION_MODES",
    "SUPPORTED_QAOA_PROBLEM_SCOPES",
    "qubo_to_ising_hamiltonian",
    "ising_energy_from_bitstring",
    "ising_diagonal_energies",
    "build_qaoa_ir",
    "exact_qaoa_statevector_reference",
    "run_qaoa",
]
