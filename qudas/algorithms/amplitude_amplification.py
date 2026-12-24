"""振幅増幅 / Grover 探索 Amplitude Amplification (``aa.grover``)。

参考文献:
    Brassard, Høyer, Mosca, Tapp, "Quantum Amplitude Amplification and Estimation",
    Contemporary Mathematics 305 (2002).
    Grover, "A fast quantum mechanical algorithm for database search", STOC (1996).

数学的モデル:
    A |0> = sqrt(1 - a) |psi_0>|0> + sqrt(a) |psi_1>|1>,   a = M / N = sin^2(theta)
    P(marked | Q^k A |0>) = sin^2((2k + 1) * theta)

    Q = A S_0 A^dagger S_chi は ``qudas.algorithms.amplitude_estimation`` の
    ``build_grover_operator_circuit`` / ``build_grover_operator_ir`` をそのまま再利用する。
    状態レジスタ (n 量子ビット) のみを測定して解候補を得る（IQAE の統計コアは変更しない）。

注意点:
- 1 回の Grover 回路の oracle 適用回数は A 内の 1 回 + Q 内の A / A^dagger 各 1 回で ``2k + 1``
  （目的フラグ量子ビット方式）であり、位相 oracle 直接実装の ``k`` 回とは異なる。
- 解集合 (marked states) は呼び出し側が明示列挙して渡す。古典全探索で oracle を構築した場合、
  量子優位性は主張できない。結果の ``provenance`` / ``raw`` に古典比較値と注意書きを併記する。
- M = 0 (解なし) は ``status="ok"``, ``found=False`` として返す。Grover 法自体は M = 0 を証明できない。
- ``solution_count="unknown"`` は BBHT（Boyer–Brassard–Høyer–Tapp）で未知 M 探索を行う。
  期待クエリ $O(\\sqrt{N/M})$ は理想 Oracle モデルの評価であり、Oracle 構築コストを含まない。
  予算内未発見を不可能性の証明とは扱わない（``docs/architecture/bbht-unknown-solution-count.md``）。
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from qudas.algorithm.registry import register_algorithm
from qudas.algorithm.runners import (
    _build_runner_provenance,
    _to_json_native,
    register_runner,
)
from qudas.gate.block import QdGateBlock
from qudas.gate.executor import QdGateExecutor
from qudas.gate.input import QdGateInput
from qudas.gate.ir import QdGateIR
from qudas.gate.output import QdGateOutput
from qudas.problem.amplitude import _compute_ir_depth
from qudas.problem.grover import GroverSearchProblem
from qudas.result.common import QdExperimentResult, ResourceInfo, Timer, TimingBreakdown
from qudas.result.provider import ProviderJobMetadata, normalize_provider_metadata

from .amplitude_estimation import (
    build_grover_operator_circuit,
    build_grover_operator_ir,
    build_grover_power_circuit,
    build_grover_power_ir,
)
from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_int,
    register_algorithm_class,
)

MAX_GROVER_ITERATIONS = 4096


def _bitstring(state: int, n: int) -> str:
    return format(int(state), f"0{n}b")


def _measure_search_qiskit(
    problem: GroverSearchProblem,
    a_circuit: Any,
    q_circuit: Any,
    k: int,
    *,
    shots: int,
    execution_mode: str,
    seed: Optional[int],
) -> Tuple[Dict[int, float], Optional[Dict[int, int]], int, int, float]:
    """Q^k A |0> を実行し (状態確率 or 経験確率, counts, gate_count, depth, 目的フラグ P(1)) を返す。"""
    n = problem.num_state_qubits
    obj_q = problem.objective_qubit
    qc = build_grover_power_circuit(
        a_circuit, q_circuit, k, obj_q, measure_objective=False
    )
    if execution_mode == "exact":
        from qiskit.quantum_info import Statevector

        sv = Statevector.from_instruction(qc)
        probs = [float(p) for p in sv.probabilities(list(range(n)))]
        p_obj = float(sv.probabilities([obj_q])[1])
        dist = {i: p for i, p in enumerate(probs) if p > 1e-15}
        return dist, None, int(qc.size()), int(qc.depth()), p_obj

    from qiskit import ClassicalRegister, transpile
    from qiskit_aer import AerSimulator

    qc.add_register(ClassicalRegister(n, "c"))
    qc.measure(list(range(n)), list(range(n)))
    sim = AerSimulator()
    run_kwargs: Dict[str, Any] = {"shots": int(shots)}
    if seed is not None:
        run_kwargs["seed_simulator"] = int(seed)
    raw_counts = dict(sim.run(transpile(qc, sim), **run_kwargs).result().get_counts())
    counts = {int(key.replace(" ", ""), 2): int(v) for key, v in raw_counts.items()}
    dist = {i: c / float(shots) for i, c in counts.items()}
    p_obj = float("nan")
    return dist, counts, int(qc.size()), int(qc.depth()), p_obj


def _measure_search_pennylane(
    problem: GroverSearchProblem,
    a_ir: Any,
    q_ir: Any,
    k: int,
    *,
    shots: int,
    execution_mode: str,
    seed: Optional[int],
) -> Tuple[
    Dict[int, float], Optional[Dict[int, int]], int, int, float, ProviderJobMetadata
]:
    n = problem.num_state_qubits
    obj_q = problem.objective_qubit
    n_total = problem.num_qubits
    if execution_mode == "exact":
        import numpy as np

        from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane

        ir_k = build_grover_power_ir(a_ir, q_ir, k, obj_q, measure_objective=False)
        sv = simulate_ir_statevector_pennylane(ir_k)
        mask = (1 << n) - 1
        probs: Dict[int, float] = {}
        p_obj = 0.0
        for idx in range(len(sv)):
            p = float(np.abs(sv[idx]) ** 2)
            probs[idx & mask] = probs.get(idx & mask, 0.0) + p
            if (idx >> obj_q) & 1:
                p_obj += p
        dist = {i: p for i, p in probs.items() if p > 1e-15}
        meta = ProviderJobMetadata(
            provider="pennylane",
            backend_name="pennylane.default_qubit",
            execution_status="DONE",
            shots=None,
            device_info={"mode": "statevector", "num_qubits": n_total},
        )
        return dist, None, len(ir_k.gates), _compute_ir_depth(ir_k), p_obj, meta

    ir_k = build_grover_power_ir(a_ir, q_ir, k, obj_q, measure_objective=False)
    ir_k.gates.extend(
        QdGateIR(gate="measure", targets=[q], clbits=[q]) for q in range(n)
    )
    provider_cfg: Dict[str, Any] = {"shots": int(shots)}
    if seed is not None:
        provider_cfg["seed"] = int(seed)
    executor = QdGateExecutor(provider="pennylane", provider_config=provider_cfg)
    gate_out = executor.run(
        QdGateInput(
            blocks=[
                QdGateBlock(gates=ir_k.gates, num_qubits=n_total, label="aa_grover")
            ]
        )
    )
    blk = gate_out.to_dict()["aa_grover"]
    counts = {
        int(str(key), 2): int(v) for key, v in dict(blk.get("counts", {})).items()
    }
    dist = {i: c / float(shots) for i, c in counts.items()}
    raw_meta = (
        blk.get("metadata")
        if isinstance(blk.get("metadata"), dict)
        else {
            "provider": "pennylane",
            "backend_name": "pennylane.default_qubit",
            "execution_status": "DONE",
            "shots": shots,
        }
    )
    meta = normalize_provider_metadata(raw_meta, provider="pennylane")
    return dist, counts, len(ir_k.gates), _compute_ir_depth(ir_k), float("nan"), meta


def _error_result(
    problem: Any,
    package: Any,
    params: Dict[str, Any],
    *,
    backend: str,
    backend_label: str,
    deps: Tuple[str, ...],
    exc: Exception,
) -> QdExperimentResult:
    return QdExperimentResult(
        status="error",
        message=f"Required dependency unavailable for aa.grover (backend={backend!r}): {exc}",
        algorithm="aa.grover",
        backend=backend_label,
        parameters=dict(params),
        random_seed=params.get("seed"),
        sense="maximize",
        provenance=_build_runner_provenance(
            problem=problem,
            package=package,
            algorithm_id="aa.grover",
            params=params,
            backend=backend_label,
            backend_capabilities={"paradigm": "gate", "requires_qpu": False},
            conversion_path=["grover_search_problem", "aa.grover"],
            conversion_kind="problem_level",
            dependencies=deps,
            extra={"failure_info": {"status": "error", "message": str(exc)}},
        ),
    )


def _sample_state_from_dist(
    dist: Dict[int, float], rng: random.Random
) -> Optional[int]:
    if not dist:
        return None
    items = sorted(dist.items())
    total = sum(float(p) for _, p in items)
    if total <= 0:
        return items[0][0]
    u = rng.random() * total
    acc = 0.0
    for state, p in items:
        acc += float(p)
        if u <= acc:
            return int(state)
    return int(items[-1][0])


def _bbht_search(
    problem: GroverSearchProblem,
    *,
    backend: str,
    execution_mode: str,
    shots: int,
    seed: Optional[int],
    max_oracle_queries: int,
    bbht_lambda: float,
    a_obj: Any,
    q_obj: Any,
    cost_info: Dict[str, Any],
    q_gate_count: int,
    q_depth: int,
) -> Dict[str, Any]:
    """BBHT 未知 M 探索。戻り値は solution / resources 用の辞書。"""
    rng = random.Random(seed)
    n_states = problem.num_states
    sqrt_n = math.sqrt(float(n_states))
    m = 1.0
    lam = float(bbht_lambda)
    # 構造化 Oracle では marked リストに依存せず problem.is_marked (CNF 評価) で検証する
    use_predicate = bool(getattr(problem, "_feasibility_predicate", None)) or (
        str(getattr(problem, "oracle_synthesis", "")) == "reversible_cnf"
    )
    marked = set(problem.marked_states) if not use_predicate else set()
    total_oracle = 0
    total_circuits = 0
    history: List[Dict[str, Any]] = []
    max_gate = 0
    max_depth = 0
    last_dist: Dict[int, float] = {}
    last_counts: Optional[Dict[int, int]] = None
    last_p_obj = float("nan")

    def _is_solution(state: Optional[int]) -> bool:
        if state is None:
            return False
        if use_predicate:
            return bool(problem.is_marked(int(state)))
        return int(state) in marked

    def _success_mass(dist_map: Dict[int, float]) -> float:
        if not dist_map:
            return 0.0
        if use_predicate:
            # 分布に現れた状態のみ古典検証（合成時の全列挙ではない）
            return float(
                sum(p for s, p in dist_map.items() if problem.is_marked(int(s)))
            )
        return float(sum(p for s, p in dist_map.items() if s in marked))

    # BBHT は原則 1 測定/試行。shots モードでも試行あたり 1 shot を基本とする。
    trial_shots = 1 if execution_mode == "shots" else 1

    while total_oracle < int(max_oracle_queries):
        j_hi = max(1, int(math.floor(m)))
        j = int(rng.randrange(0, j_hi))
        apps = 2 * j + 1
        if total_oracle + apps > int(max_oracle_queries) and total_oracle > 0:
            break
        if backend == "qiskit":
            dist, counts, g_cnt, depth, p_obj = _measure_search_qiskit(
                problem,
                a_obj,
                q_obj,
                j,
                shots=trial_shots,
                execution_mode=execution_mode,
                seed=None if seed is None else int(seed) + total_circuits + 1,
            )
        else:
            dist, counts, g_cnt, depth, p_obj, _meta = _measure_search_pennylane(
                problem,
                a_obj,
                q_obj,
                j,
                shots=trial_shots,
                execution_mode=execution_mode,
                seed=None if seed is None else int(seed) + total_circuits + 1,
            )
        total_oracle += apps
        total_circuits += 1
        max_gate = max(max_gate, int(g_cnt))
        max_depth = max(max_depth, int(depth))
        last_dist, last_counts, last_p_obj = dist, counts, p_obj

        if execution_mode == "exact":
            candidate = _sample_state_from_dist(dist, rng)
        elif counts:
            # 1 shot
            candidate = next(iter(counts.keys()))
        else:
            candidate = _sample_state_from_dist(dist, rng)

        verified = _is_solution(candidate)
        history.append(
            {
                "trial": total_circuits,
                "j": j,
                "m": float(m),
                "oracle_applications": apps,
                "candidate": candidate,
                "verified": verified,
            }
        )
        if verified:
            success_p = _success_mass(dist)
            return {
                "found": True,
                "outcome": "solution_found",
                "candidate": candidate,
                "history": history,
                "total_oracle_applications": total_oracle,
                "num_circuits": total_circuits,
                "final_m": float(m),
                "dist": dist,
                "counts": counts,
                "p_obj": p_obj,
                "success_probability": success_p,
                "max_gate_count": max_gate,
                "max_circuit_depth": max_depth,
                "j_last": j,
            }
        m = min(lam * m, sqrt_n)

    success_p = _success_mass(last_dist)
    return {
        "found": False,
        "outcome": "not_found_within_budget",
        "candidate": None,
        "history": history,
        "total_oracle_applications": total_oracle,
        "num_circuits": total_circuits,
        "final_m": float(m),
        "dist": last_dist,
        "counts": last_counts,
        "p_obj": last_p_obj,
        "success_probability": success_p,
        "max_gate_count": max_gate,
        "max_circuit_depth": max_depth,
        "j_last": None,
        "note": (
            "Search exhausted max_oracle_queries without a verified solution. "
            "This does NOT prove that no solution exists (especially when M=0)."
        ),
    }


@register_runner("aa.grover")
def run_amplitude_amplification(
    problem: Any,
    params: Dict[str, Any],
    package: Any = None,
) -> QdExperimentResult:
    """Grover 探索 / 振幅増幅 Runner（Qiskit / PennyLane 共通アルゴリズム本体）。"""
    if (
        not isinstance(problem, GroverSearchProblem)
        or getattr(problem, "problem_id", None) != "grover_search"
    ):
        raise ValueError(
            "aa.grover requires GroverSearchProblem "
            f"(problem_id='grover_search'), got {type(problem).__name__}"
        )
    prob_errors = problem.validate()
    if prob_errors:
        raise ValueError("Invalid GroverSearchProblem: " + "; ".join(prob_errors))

    timer = Timer()
    backend = str(params.get("backend", "qiskit")).lower()
    if backend not in ("qiskit", "pennylane"):
        raise ValueError(
            f"Unsupported aa.grover backend {backend!r}; expected 'qiskit' or 'pennylane'"
        )
    execution_mode = str(params.get("execution_mode", "shots")).lower()
    if execution_mode not in ("shots", "exact"):
        raise ValueError(
            f"execution_mode must be 'shots' or 'exact', got {execution_mode!r}"
        )
    shots = int(params.get("shots", 1024))
    seed = params.get("seed", None)
    solution_count = str(params.get("solution_count", "known")).lower()
    if solution_count not in ("known", "unknown"):
        raise ValueError(
            f"solution_count must be 'known' or 'unknown', got {solution_count!r}"
        )
    k_opt = problem.optimal_iterations()
    requested_k = params.get("iterations", None)
    oracle_synth = str(
        params.get("oracle_synthesis")
        or getattr(problem, "oracle_synthesis", "truth_table")
    ).lower()
    if (
        solution_count == "known"
        and requested_k is None
        and oracle_synth == "reversible_cnf"
        and not getattr(problem, "marked_count_known", True)
    ):
        raise ValueError(
            "oracle_synthesis='reversible_cnf' with solution_count='known' requires "
            "either explicit 'iterations', or a known marked_count on the problem, "
            "or solution_count='unknown' (BBHT)."
        )
    k = k_opt if requested_k is None else int(requested_k)
    if k < 0:
        raise ValueError(f"iterations must be >= 0, got {k}")

    n = problem.num_state_qubits
    structural = oracle_synth == "reversible_cnf"
    if backend == "qiskit":
        req_deps: Tuple[str, ...] = (
            ("qiskit",) if execution_mode == "exact" else ("qiskit", "qiskit-aer")
        )
        backend_label = (
            "qiskit_statevector" if execution_mode == "exact" else "qiskit_aer"
        )
        try:
            import qiskit  # noqa: F401

            if execution_mode == "shots":
                import qiskit_aer  # noqa: F401
        except ImportError as exc:
            return _error_result(
                problem,
                package,
                params,
                backend=backend,
                backend_label=backend_label,
                deps=req_deps,
                exc=exc,
            )
    else:
        req_deps = ("pennylane",)
        backend_label = (
            "pennylane_exact" if execution_mode == "exact" else "pennylane_shots"
        )
        try:
            import pennylane  # noqa: F401
        except ImportError as exc:
            return _error_result(
                problem,
                package,
                params,
                backend=backend,
                backend_label=backend_label,
                deps=req_deps,
                exc=exc,
            )

    # 合成方式・資源予算を Problem へ反映（既存 Problem 属性を破壊せず上書き）
    synth_strategy = params.get("synthesis_strategy", None)
    if synth_strategy is not None:
        problem.synthesis_strategy = str(synth_strategy).strip().lower()
        if (
            getattr(problem, "oracle_synthesis", "") == "reversible_cnf"
            and problem.boolean_oracle_spec is not None
        ):
            from qudas.application.oracle_resource import estimate_layout_for_strategy

            layout = estimate_layout_for_strategy(
                problem.boolean_oracle_spec, problem.synthesis_strategy
            )
            problem._structural_layout = {
                "num_ancilla": int(layout["num_ancilla"]),
                "objective_qubit": int(layout["objective_qubit"]),
                "total_qubits": int(layout["total_qubits"]),
            }
    res_budget = params.get("resource_budget", None)
    if res_budget is not None:
        problem.resource_budget = dict(res_budget)

    obj_q = problem.objective_qubit
    try:
        if backend == "qiskit":
            a_circuit, cost_info = problem.build_state_preparation_circuit()
            # 合成後に objective が変わる場合がある
            obj_q = problem.objective_qubit
            q_circuit = build_grover_operator_circuit(a_circuit, obj_q)
            q_gate_count, q_depth = int(q_circuit.size()), int(q_circuit.depth())
            a_obj, q_obj = a_circuit, q_circuit
        else:
            a_ir, cost_info = problem.build_state_preparation_ir(backend="pennylane")
            obj_q = problem.objective_qubit
            q_ir = build_grover_operator_ir(a_ir, obj_q, backend="pennylane")
            q_gate_count, q_depth = len(q_ir.gates), _compute_ir_depth(q_ir)
            a_obj, q_obj = a_ir, q_ir
    except Exception as exc:
        from qudas.application.oracle_resource import ResourceBudgetExceeded

        if isinstance(exc, ResourceBudgetExceeded):
            return QdExperimentResult(
                status="error",
                message=f"Resource budget exceeded during oracle synthesis: {exc}",
                algorithm="aa.grover",
                backend=backend_label,
                parameters=dict(params),
                random_seed=params.get("seed"),
                sense="maximize",
                provenance=_build_runner_provenance(
                    problem=problem,
                    package=package,
                    algorithm_id="aa.grover",
                    params=params,
                    backend=backend_label,
                    backend_capabilities={"paradigm": "gate", "requires_qpu": False},
                    conversion_path=["grover_search_problem", "aa.grover"],
                    conversion_kind="problem_level",
                    dependencies=req_deps,
                    extra={
                        "outcome": "resource_budget_exceeded",
                        "budget_details": getattr(exc, "details", {}),
                    },
                ),
                raw={
                    "outcome": "resource_budget_exceeded",
                    "budget_details": getattr(exc, "details", {}),
                    "cost_caveat": (
                        "Circuit was not executed because compilation exceeded the resource budget. "
                        "This is not an UNSAT proof."
                    ),
                },
            )
        raise

    if solution_count == "unknown":
        max_q = int(
            params.get(
                "max_oracle_queries", max(8, int(4 * math.sqrt(problem.num_states)))
            )
        )
        if max_q < 1:
            raise ValueError(f"max_oracle_queries must be >= 1, got {max_q}")
        bbht_lambda = float(params.get("bbht_lambda", 6.0 / 5.0))
        if bbht_lambda <= 1.0:
            raise ValueError(f"bbht_lambda must be > 1, got {bbht_lambda}")
        bbht = _bbht_search(
            problem,
            backend=backend,
            execution_mode=execution_mode,
            shots=shots,
            seed=seed if seed is None else int(seed),
            max_oracle_queries=max_q,
            bbht_lambda=bbht_lambda,
            a_obj=a_obj,
            q_obj=q_obj,
            cost_info=cost_info,
            q_gate_count=q_gate_count,
            q_depth=q_depth,
        )
        marked = set(problem.marked_states)
        candidate = bbht["candidate"]
        found = bool(bbht["found"])
        dist = bbht["dist"] or {}
        counts = bbht["counts"]
        success_probability = float(bbht["success_probability"])
        theory_p = None  # BBHT は固定 k の理論式を単一値として主張しない
        abs_err_theory = None
        k = bbht.get("j_last")
        if structural:
            observed_marked = sorted(s for s in dist if problem.is_marked(int(s)))
        else:
            observed_marked = sorted(s for s in dist if s in marked)
        oracle_apps_total = int(bbht["total_oracle_applications"])
        classical_q = problem.classical_expected_queries()
        classical_comparison = {
            "method": "classical_uniform_random_guessing",
            "expected_oracle_queries_for_one_solution": classical_q,
            "success_probability_with_same_oracle_applications": None,
            "oracle_applications_total_bbht": oracle_apps_total,
            "classical_brute_force_evaluations_to_build_oracle": (
                0 if structural else problem.num_states
            ),
            "oracle_synthesis": oracle_synth,
            "quantum_advantage_claimed": False,
            "ideal_query_complexity_note": (
                "O(sqrt(N/M)) is an ideal-oracle expected-query bound for M>=1; "
                "it excludes gate complexity of each oracle call and (for truth-table) "
                "classical oracle-construction cost."
            ),
        }
        elapsed = timer.elapsed()
        n = problem.num_state_qubits
        solution_payload: Dict[str, Any] = {
            "found": found,
            "outcome": bbht["outcome"],
            "search_mode": "bbht",
            "solution_count": "unknown",
            "candidate_state": candidate,
            "candidate_bits": (
                problem.index_to_bits(candidate) if candidate is not None else None
            ),
            "candidate_bitstring": (
                _bitstring(candidate, n) if candidate is not None else None
            ),
            "marked_states_observed": observed_marked,
            "success_probability": success_probability,
            "theoretical_success_probability": theory_p,
            "absolute_error_vs_theory": abs_err_theory,
            "iterations": k,
            "optimal_iterations": k_opt,
            "bbht": {
                "lambda": bbht_lambda,
                "max_oracle_queries": max_q,
                "final_m": bbht["final_m"],
                "num_circuits": bbht["num_circuits"],
                "total_oracle_applications": oracle_apps_total,
                "history": bbht["history"],
                "note": bbht.get("note"),
            },
            "num_states": problem.num_states,
            "num_marked": problem.num_marked,
            "theta": problem.theta,
            "probability_kind": (
                "statevector_exact"
                if execution_mode == "exact"
                else "empirical_frequency"
            ),
            "candidate_rule": "BBHT random-j measurement; classically verified against marked set",
            "does_not_prove_unsatisfiability": True,
        }
        sampling = (
            {_bitstring(s, n): int(c) for s, c in sorted((counts or {}).items())}
            if counts is not None
            else {_bitstring(s, n): float(p) for s, p in sorted(dist.items())}
        )
        eff_params = {
            "backend": backend,
            "iterations": None,
            "execution_mode": execution_mode,
            "shots": shots,
            "seed": seed,
            "solution_count": "unknown",
            "max_oracle_queries": max_q,
            "bbht_lambda": bbht_lambda,
        }
        meta = ProviderJobMetadata(
            provider=backend,
            backend_name=backend_label,
            execution_status="DONE",
            shots=None if execution_mode == "exact" else bbht["num_circuits"],
            device_info={
                "mode": execution_mode,
                "num_qubits": problem.num_qubits,
                "search": "bbht",
            },
        )
        gate_out = QdGateOutput(
            {
                "aa_grover_bbht": {
                    "counts": dict(sampling) if counts is not None else {},
                    "shots": (
                        None if execution_mode == "exact" else bbht["num_circuits"]
                    ),
                    "bit_order": "little_endian",
                    "device": backend_label,
                    "metadata": meta.to_dict(),
                }
            }
        )
        if structural:
            cost_caveat = (
                "BBHT unknown-M search with structurally synthesized CNF oracle "
                "(no classical 2^n enumeration during oracle construction). "
                "Ideal O(sqrt(N/M)) query bounds exclude per-call gate complexity. "
                "Not finding a solution within budget does not prove unsatisfiability."
            )
        else:
            cost_caveat = (
                "BBHT unknown-M search. Marked states were still enumerated to build the oracle "
                "(classical cost up to N); ideal O(sqrt(N/M)) query bounds exclude that cost. "
                "Not finding a solution within budget does not prove unsatisfiability."
            )
        sdk_circuit_provenance = {
            "backend": backend,
            "decomposition_sdk": cost_info.get("decomposition_sdk", backend),
            "gate_basis": cost_info.get("gate_basis", []),
            "state_prep_gate_count": cost_info["state_prep_gate_count"],
            "state_prep_depth": cost_info["state_prep_depth"],
            "oracle_gate_count": cost_info["oracle_gate_count"],
            "oracle_depth": cost_info["oracle_depth"],
            "grover_operator_gate_count": q_gate_count,
            "grover_operator_depth": q_depth,
            "max_circuit_gate_count": bbht["max_gate_count"],
            "max_circuit_depth": bbht["max_circuit_depth"],
        }
        prov = _build_runner_provenance(
            problem=problem,
            package=package,
            algorithm_id="aa.grover",
            params=eff_params,
            backend=backend_label,
            backend_capabilities={
                "paradigm": "gate",
                "sdk": backend,
                "simulator": True,
                "requires_qpu": False,
                "num_qubits": problem.num_qubits,
                "execution_mode": execution_mode,
                "search_mode": "bbht",
            },
            conversion_path=[
                "grover_search_problem",
                "state_prep+oracle",
                "bbht",
                backend_label,
            ],
            conversion_kind="problem_level",
            dependencies=req_deps,
            verification_results={
                "classically_verified_marked": found,
                "num_marked": problem.num_marked,
                "outcome": bbht["outcome"],
            },
            extra={
                "cost_caveat": cost_caveat,
                "quantum_advantage_claimed": False,
                "state_prep_cost": cost_info,
                "sdk_circuit_provenance": sdk_circuit_provenance,
                "provider_job_metadata": meta.to_dict(),
                "bbht_doc": "docs/architecture/bbht-unknown-solution-count.md",
            },
        )
        status_note = (
            f"BBHT unknown-M, outcome={bbht['outcome']}, "
            f"oracle_apps={oracle_apps_total}/{max_q}, circuits={bbht['num_circuits']}"
        )
        return QdExperimentResult(
            solution=solution_payload,
            objective_value=success_probability,
            problem_objective=success_probability,
            feasibility=found,
            sampling_distribution=sampling,
            timing=TimingBreakdown(total_s=elapsed, qpu_s=None),
            backend=backend_label,
            algorithm="aa.grover",
            parameters=eff_params,
            random_seed=seed,
            resources=ResourceInfo(
                num_qubits=problem.num_qubits,
                shots=None if execution_mode == "exact" else bbht["num_circuits"],
                gate_count=bbht["max_gate_count"],
                circuit_depth=bbht["max_circuit_depth"],
                extra={
                    "backend": backend,
                    "search_mode": "bbht",
                    "num_circuits_executed": bbht["num_circuits"],
                    "total_oracle_applications": oracle_apps_total,
                    "grover_operator_gate_count": q_gate_count,
                    "grover_operator_depth": q_depth,
                    "state_prep_gate_count": cost_info["state_prep_gate_count"],
                    "state_prep_depth": cost_info["state_prep_depth"],
                    "oracle_gate_count": cost_info["oracle_gate_count"],
                    "oracle_depth": cost_info["oracle_depth"],
                    "oracle_construction_classical_evaluations": (
                        0 if structural else problem.num_states
                    ),
                    "oracle_synthesis": oracle_synth,
                    "num_ancilla_qubits": getattr(problem, "num_ancilla", 0),
                },
            ),
            sense="maximize",
            message=f"Grover-BBHT ({backend}, {execution_mode}) {status_note}; found={found}.",
            provenance=prov,
            raw={
                "cost_info": cost_info,
                "sdk_circuit_provenance": sdk_circuit_provenance,
                "classical_comparison": classical_comparison,
                "state_distribution": {
                    _bitstring(s, n): float(p) for s, p in sorted(dist.items())
                },
                "marked_states": sorted(marked) if not structural else observed_marked,
                "cost_caveat": cost_caveat,
                "bbht": bbht,
                "oracle_synthesis": oracle_synth,
                "gate_output": _to_json_native(gate_out.to_dict()),
            },
        )

    # ---- known-M path (既存) ----
    if backend == "qiskit":
        dist, counts, g_cnt, depth, p_obj = _measure_search_qiskit(
            problem,
            a_obj,
            q_obj,
            k,
            shots=shots,
            execution_mode=execution_mode,
            seed=seed,
        )
        meta = ProviderJobMetadata(
            provider="qiskit",
            backend_name=(
                "qiskit.statevector"
                if execution_mode == "exact"
                else "qiskit.aer_simulator"
            ),
            execution_status="DONE",
            shots=None if execution_mode == "exact" else shots,
            device_info={"mode": execution_mode, "num_qubits": problem.num_qubits},
        )
    else:
        dist, counts, g_cnt, depth, p_obj, meta = _measure_search_pennylane(
            problem,
            a_obj,
            q_obj,
            k,
            shots=shots,
            execution_mode=execution_mode,
            seed=seed,
        )

    marked = set(problem.marked_states)
    if structural and getattr(problem, "_feasibility_predicate", None) is not None:
        success_probability = float(
            sum(p for s, p in dist.items() if problem.is_marked(int(s)))
        )
    else:
        success_probability = float(sum(p for s, p in dist.items() if s in marked))
    if getattr(problem, "marked_count_known", True):
        theory_p = problem.theoretical_success_probability(k)
        abs_err_theory = abs(success_probability - theory_p)
    else:
        theory_p = None
        abs_err_theory = None

    # 解候補: 最頻（最確）状態。確率差 1e-12 以内の同率候補は等確率の測定結果とみなし、
    # 解集合の要素を優先し、次に最小インデックスを選ぶ（候補は常に古典 oracle で再検証する）。
    def _sol(s: int) -> bool:
        if structural and getattr(problem, "_feasibility_predicate", None) is not None:
            return bool(problem.is_marked(int(s)))
        return int(s) in marked

    candidate: Optional[int] = None
    if dist:
        top = max(dist.values())
        tied = sorted(s for s, p in dist.items() if p >= top - 1e-12)
        candidate = next((s for s in tied if _sol(s)), tied[0])
    found = bool(candidate is not None and _sol(candidate))
    observed_marked = sorted(s for s in dist if _sol(s))

    oracle_apps_per_circuit = 2 * k + 1
    classical_q = problem.classical_expected_queries()
    classical_same_budget: Optional[float] = None
    if getattr(problem, "marked_count_known", True) and problem.num_marked > 0:
        classical_same_budget = float(
            1.0 - (1.0 - problem.marked_fraction) ** oracle_apps_per_circuit
        )
    classical_comparison = {
        "method": "classical_uniform_random_guessing",
        "expected_oracle_queries_for_one_solution": classical_q,
        "success_probability_with_same_oracle_applications": classical_same_budget,
        "oracle_applications_per_grover_circuit": oracle_apps_per_circuit,
        "classical_brute_force_evaluations_to_build_oracle": (
            0 if structural else problem.num_states
        ),
        "oracle_synthesis": oracle_synth,
        "quantum_advantage_claimed": False,
    }

    elapsed = timer.elapsed()
    total_shots = shots if execution_mode == "shots" else None
    solution_payload: Dict[str, Any] = {
        "found": found,
        "candidate_state": candidate,
        "candidate_bits": (
            problem.index_to_bits(candidate) if candidate is not None else None
        ),
        "candidate_bitstring": (
            _bitstring(candidate, n) if candidate is not None else None
        ),
        "marked_states_observed": observed_marked,
        "success_probability": success_probability,
        "theoretical_success_probability": theory_p,
        "absolute_error_vs_theory": abs_err_theory,
        "iterations": k,
        "optimal_iterations": k_opt,
        "num_states": problem.num_states,
        "num_marked": problem.num_marked,
        "theta": problem.theta,
        "probability_kind": (
            "statevector_exact" if execution_mode == "exact" else "empirical_frequency"
        ),
        "candidate_rule": "most_probable_state; ties -> marked first, then lowest index; classically verified",
    }
    if execution_mode == "exact":
        solution_payload["objective_qubit_probability"] = p_obj

    sampling = (
        {_bitstring(s, n): int(c) for s, c in sorted((counts or {}).items())}
        if counts is not None
        else {_bitstring(s, n): float(p) for s, p in sorted(dist.items())}
    )

    eff_params = {
        "backend": backend,
        "iterations": requested_k if requested_k is None else int(requested_k),
        "execution_mode": execution_mode,
        "shots": shots,
        "seed": seed,
    }
    gate_out = QdGateOutput(
        {
            "aa_grover_final": {
                "counts": dict(sampling) if counts is not None else {},
                "shots": total_shots,
                "bit_order": "little_endian",
                "device": backend_label,
                "metadata": meta.to_dict(),
            }
        }
    )

    sdk_circuit_provenance = {
        "backend": backend,
        "decomposition_sdk": cost_info.get("decomposition_sdk", backend),
        "gate_basis": cost_info.get("gate_basis", []),
        "state_prep_gate_count": cost_info["state_prep_gate_count"],
        "state_prep_depth": cost_info["state_prep_depth"],
        "oracle_gate_count": cost_info["oracle_gate_count"],
        "oracle_depth": cost_info["oracle_depth"],
        "grover_operator_gate_count": q_gate_count,
        "grover_operator_depth": q_depth,
        "max_circuit_gate_count": g_cnt,
        "max_circuit_depth": depth,
    }
    if structural:
        cost_caveat = (
            "Oracle was synthesized structurally from CNF (no classical 2^n enumeration during "
            "construction). Small-scale simulator runs do not demonstrate quantum advantage. "
            "Oracle applications per circuit are 2k+1 in the flag-qubit construction; "
            "query complexity is distinct from per-call gate complexity."
        )
    else:
        cost_caveat = (
            "Marked states were enumerated explicitly to build the oracle (classical cost up to N "
            "evaluations); small-scale simulator runs do not demonstrate quantum advantage. "
            "Oracle applications per circuit are 2k+1 in the flag-qubit construction."
        )
    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="aa.grover",
        params=eff_params,
        backend=backend_label,
        backend_capabilities={
            "paradigm": "gate",
            "sdk": backend,
            "simulator": True,
            "requires_qpu": False,
            "num_qubits": problem.num_qubits,
            "execution_mode": execution_mode,
            "oracle_synthesis": oracle_synth,
        },
        conversion_path=[
            "grover_search_problem",
            "state_prep+oracle",
            "amplitude_amplification",
            backend_label,
        ],
        conversion_kind="problem_level",
        dependencies=req_deps,
        verification_results={
            "theoretical_success_probability": theory_p,
            "absolute_error_vs_theory": abs_err_theory,
            "classically_verified_marked": found,
            "num_marked": (
                problem.num_marked
                if getattr(problem, "marked_count_known", True)
                else None
            ),
        },
        extra={
            "cost_caveat": cost_caveat,
            "quantum_advantage_claimed": False,
            "state_prep_cost": cost_info,
            "sdk_circuit_provenance": sdk_circuit_provenance,
            "provider_job_metadata": meta.to_dict(),
            "oracle_synthesis": oracle_synth,
        },
    )

    if not getattr(problem, "marked_count_known", True):
        status_note = f"M=unknown, N={problem.num_states}, synthesis={oracle_synth}"
    elif problem.num_marked == 0:
        status_note = "M=0: no marked state exists, nothing to amplify (found=False)"
    elif problem.num_marked == problem.num_states:
        status_note = "M=N: every state is marked (trivial search)"
    else:
        status_note = f"M={problem.num_marked}, N={problem.num_states}"
    theory_txt = f"{theory_p:.6f}" if theory_p is not None else "n/a"
    return QdExperimentResult(
        solution=solution_payload,
        objective_value=success_probability,
        problem_objective=success_probability,
        feasibility=found,
        sampling_distribution=sampling,
        timing=TimingBreakdown(total_s=elapsed, qpu_s=None),
        backend=backend_label,
        algorithm="aa.grover",
        parameters=eff_params,
        random_seed=seed,
        resources=ResourceInfo(
            num_qubits=problem.num_qubits,
            shots=total_shots,
            gate_count=g_cnt,
            circuit_depth=depth,
            extra={
                "backend": backend,
                "grover_iterations": k,
                "oracle_applications_per_circuit": oracle_apps_per_circuit,
                "total_oracle_applications": (
                    oracle_apps_per_circuit * shots
                    if execution_mode == "shots"
                    else oracle_apps_per_circuit
                ),
                "grover_operator_gate_count": q_gate_count,
                "grover_operator_depth": q_depth,
                "state_prep_gate_count": cost_info["state_prep_gate_count"],
                "state_prep_depth": cost_info["state_prep_depth"],
                "oracle_gate_count": cost_info["oracle_gate_count"],
                "oracle_depth": cost_info["oracle_depth"],
                "oracle_synthesis": oracle_synth,
                "num_ancilla_qubits": getattr(problem, "num_ancilla", 0),
                "oracle_construction_classical_evaluations": (
                    0 if structural else problem.num_states
                ),
            },
        ),
        sense="maximize",
        message=(
            f"Grover ({backend}, {execution_mode}) k={k} (k_opt={k_opt}), {status_note}: "
            f"P_success={success_probability:.6f} (theory {theory_txt}), "
            f"candidate={solution_payload['candidate_bitstring']}, found={found}."
        ),
        provenance=prov,
        raw={
            "cost_info": cost_info,
            "sdk_circuit_provenance": sdk_circuit_provenance,
            "classical_comparison": classical_comparison,
            "state_distribution": {
                _bitstring(s, n): float(p) for s, p in sorted(dist.items())
            },
            "marked_states": sorted(marked),
            "cost_caveat": cost_caveat,
            "gate_output": _to_json_native(gate_out.to_dict()),
        },
    )


@register_algorithm_class
class AmplitudeAmplification(QdAlgorithm):
    """Grover 探索 / 振幅増幅 (``aa.grover``)。

    ``GroverSearchProblem`` の解集合に対し ``Q^k A |0>`` を実行し、
    ``P_k = sin^2((2k + 1) * theta)`` で解の存在確率を増幅する。
    ``iterations=None`` では解数 M が既知であることを利用して最適 k を自動選択する。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` で主に読むキー:

    - ``found`` / ``candidate_bitstring`` / ``candidate_bits``
    - ``success_probability`` / ``iterations`` / ``optimal_iterations``

    Examples
    --------
    >>> from qudas.algorithms import AmplitudeAmplification  # doctest: +SKIP
    >>> from qudas.problem import GroverSearchProblem  # doctest: +SKIP
    >>> problem = GroverSearchProblem(2, [1, 3])  # doctest: +SKIP
    >>> result = AmplitudeAmplification(  # doctest: +SKIP
    ...     execution_mode="exact", backend="qiskit", seed=0
    ... ).run(problem)
    >>> result.solution["found"], result.solution["candidate_bitstring"]  # doctest: +SKIP
    (True, '01')
    """

    algorithm_id = "aa.grover"
    name = "Grover Search / Amplitude Amplification"
    version = "0.2.0"
    description = (
        "Grover search / amplitude amplification over an explicit marked-state oracle "
        "(Brassard-Hoyer-Mosca-Tapp); solution_count='unknown' enables BBHT. "
        "Reuses the IQAE Grover operator builders."
    )
    category = "amplitude_amplification"
    compatible_problems = ("grover_search",)
    required_dependencies = ("qiskit", "qiskit-aer")
    required_dependencies_by_backend = {
        "qiskit": ("qiskit", "qiskit-aer"),
        "pennylane": ("pennylane",),
    }
    backend_requirements = ("gate", "qiskit")
    required_problem_attrs = (
        "validate",
        "build_state_preparation_circuit",
        "marked_states",
    )
    problem_data_kind = "grover_search_problem"
    io_semantics = {
        "bit_order": "little_endian",
        "task": "amplitude_amplification_search",
    }
    pipeline_step_type_id = "qudas.algorithm.runner"

    _ALLOWED_KEYS = frozenset(
        {
            "backend",
            "iterations",
            "execution_mode",
            "shots",
            "seed",
            "solution_count",
            "max_oracle_queries",
            "bbht_lambda",
            "oracle_synthesis",
            "synthesis_strategy",
            "resource_budget",
        }
    )

    def __init__(
        self,
        iterations: Optional[int] = None,
        shots: int = 1024,
        execution_mode: str = "shots",
        seed: Optional[int] = None,
        backend: str = "qiskit",
        solution_count: str = "known",
        max_oracle_queries: Optional[int] = None,
        bbht_lambda: float = 6.0 / 5.0,
        oracle_synthesis: Optional[str] = None,
        synthesis_strategy: Optional[str] = None,
        resource_budget: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            backend=backend,
            iterations=iterations,
            execution_mode=execution_mode,
            shots=shots,
            seed=seed,
            solution_count=solution_count,
            max_oracle_queries=max_oracle_queries,
            bbht_lambda=bbht_lambda,
            oracle_synthesis=oracle_synthesis,
            synthesis_strategy=synthesis_strategy,
            resource_budget=resource_budget,
        )
        if self.backend == "pennylane":
            self.required_dependencies = ("pennylane",)
            self.backend_requirements = ("gate", "pennylane")

    @property
    def backend(self) -> str:
        return str(self._parameters["backend"])

    @property
    def iterations(self) -> Optional[int]:
        return self._parameters["iterations"]

    @property
    def execution_mode(self) -> str:
        return str(self._parameters["execution_mode"])

    @property
    def shots(self) -> int:
        return int(self._parameters["shots"])

    @property
    def seed(self) -> Optional[int]:
        return self._parameters["seed"]

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"AmplitudeAmplification received unknown parameters: {unknown} "
                f"(allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        backend = str(params.get("backend", "qiskit")).lower()
        if backend not in ("qiskit", "pennylane"):
            raise ValueError(
                f"backend must be 'qiskit' or 'pennylane', got {backend!r}"
            )
        iterations = params.get("iterations", None)
        if iterations is not None:
            if isinstance(iterations, bool) or not isinstance(iterations, int):
                raise TypeError(
                    f"iterations must be an int or None, got {type(iterations).__name__}"
                )
            if iterations < 0 or iterations > MAX_GROVER_ITERATIONS:
                raise ValueError(
                    f"iterations must be in [0, {MAX_GROVER_ITERATIONS}], got {iterations}"
                )
        execution_mode = str(params.get("execution_mode", "shots")).lower()
        if execution_mode not in ("shots", "exact"):
            raise ValueError(
                f"execution_mode must be 'shots' or 'exact', got {execution_mode!r}"
            )
        shots = _check_positive_int("shots", params.get("shots", 1024))
        seed = _check_optional_seed(params.get("seed", None))
        solution_count = str(params.get("solution_count", "known")).lower()
        if solution_count not in ("known", "unknown"):
            raise ValueError(
                f"solution_count must be 'known' or 'unknown', got {solution_count!r}"
            )
        max_oracle_queries = params.get("max_oracle_queries", None)
        if max_oracle_queries is not None:
            max_oracle_queries = _check_positive_int(
                "max_oracle_queries", max_oracle_queries
            )
        bbht_lambda = float(params.get("bbht_lambda", 6.0 / 5.0))
        if not math.isfinite(bbht_lambda) or bbht_lambda <= 1.0:
            raise ValueError(
                f"bbht_lambda must be a finite float > 1, got {bbht_lambda!r}"
            )
        oracle_synthesis = params.get("oracle_synthesis", None)
        if oracle_synthesis is not None:
            oracle_synthesis = str(oracle_synthesis).strip().lower()
            if oracle_synthesis not in ("truth_table", "reversible_cnf"):
                raise ValueError(
                    "oracle_synthesis must be 'truth_table', 'reversible_cnf', or None; "
                    f"got {oracle_synthesis!r}"
                )
        synthesis_strategy = params.get("synthesis_strategy", None)
        if synthesis_strategy is not None:
            from qudas.application.oracle_resource import (
                SUPPORTED_SYNTHESIS_STRATEGIES,
                normalize_synthesis_strategy,
            )

            synthesis_strategy = normalize_synthesis_strategy(synthesis_strategy)
            if synthesis_strategy not in SUPPORTED_SYNTHESIS_STRATEGIES:
                raise ValueError(
                    f"synthesis_strategy must be one of {SUPPORTED_SYNTHESIS_STRATEGIES}"
                )
        resource_budget = params.get("resource_budget", None)
        if resource_budget is not None:
            if not isinstance(resource_budget, dict):
                raise TypeError("resource_budget must be a dict or None")
            from qudas.application.oracle_resource import ResourceBudget

            # 検証のみ（正規化済み dict を保持）
            resource_budget = ResourceBudget.from_dict(resource_budget).to_dict()
        return {
            "backend": backend,
            "iterations": iterations,
            "execution_mode": execution_mode,
            "shots": shots,
            "seed": seed,
            "solution_count": solution_count,
            "max_oracle_queries": max_oracle_queries,
            "bbht_lambda": bbht_lambda,
            "oracle_synthesis": oracle_synthesis,
            "synthesis_strategy": synthesis_strategy,
            "resource_budget": resource_budget,
        }


AA_GROVER_SPEC = register_algorithm(
    AmplitudeAmplification.build_spec(
        default_parameters={
            "backend": "qiskit",
            "iterations": None,
            "execution_mode": "shots",
            "shots": 1024,
            "seed": None,
            "solution_count": "known",
            "max_oracle_queries": None,
            "bbht_lambda": 6.0 / 5.0,
            "oracle_synthesis": None,
            "synthesis_strategy": None,
            "resource_budget": None,
        }
    )
)

__all__ = [
    "AmplitudeAmplification",
    "AA_GROVER_SPEC",
    "MAX_GROVER_ITERATIONS",
    "run_amplitude_amplification",
]
