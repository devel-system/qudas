"""Algorithm 実行ディスパッチ（登録 runner）。"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, Optional

from qudas.model.provenance import collect_execution_environment, sanitize_parameters
from qudas.model.schema import SCHEMA_VERSION
from qudas.result.common import QdExperimentResult, Timer, TimingBreakdown, ResourceInfo

RunnerFn = Callable[..., QdExperimentResult]
_RUNNERS: Dict[str, RunnerFn] = {}


def _to_json_native(obj: Any) -> Any:
    """numpy スカラー等を含むネスト構造を JSON 互換ネイティブ型へ正規化する。"""
    if isinstance(obj, dict):
        return {str(k): _to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_native(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            return obj
    return obj


def _problem_provenance(problem: Any) -> Dict[str, Any]:
    """比較・再現性追跡に使う Problem 識別情報を抽出する。"""
    info: Dict[str, Any] = {}
    pid = getattr(problem, "problem_id", None)
    if pid is not None:
        info["problem_id"] = str(pid)
    if hasattr(problem, "variables"):
        info["num_variables"] = len(getattr(problem, "variables", []))
    if callable(getattr(problem, "to_dict", None)):
        try:
            serialized = json.dumps(
                _to_json_native(problem.to_dict()),
                sort_keys=True,
                default=str,
            )
            info["problem_fingerprint"] = hashlib.sha256(
                serialized.encode("utf-8")
            ).hexdigest()[:16]
        except Exception:  # noqa: BLE001
            pass
    return info


def _build_runner_provenance(
    *,
    problem: Any,
    package: Any,
    algorithm_id: str,
    params: Dict[str, Any],
    backend: str,
    backend_capabilities: Dict[str, Any],
    conversion_path: list,
    conversion_kind: str,
    dependencies: tuple = (),
    verification_results: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    env = collect_execution_environment(dependencies)
    prov: Dict[str, Any] = {
        "package": getattr(package, "algorithm_id", None),
        "algorithm_id": algorithm_id,
        "parameters": sanitize_parameters(params),
        "qudas_version": env["qudas_version"],
        "schema_version": SCHEMA_VERSION,
        "contract_schema_version": env["contract_schema_version"],
        "environment": env,
        "backend": backend,
        "backend_capabilities": dict(backend_capabilities),
        "conversion_path": list(conversion_path),
        "conversion_kind": conversion_kind,
        "verification_results": dict(verification_results or {}),
        **_problem_provenance(problem),
    }
    if extra:
        prov.update(extra)
    return prov


def register_runner(runner_id: str):
    def deco(fn: RunnerFn) -> RunnerFn:
        _RUNNERS[runner_id] = fn
        return fn

    return deco


def has_runner(runner_id: str) -> bool:
    return runner_id in _RUNNERS


def run_algorithm(
    runner_id: str,
    problem: Any,
    params: Dict[str, Any],
    package: Any = None,
) -> QdExperimentResult:
    if runner_id not in _RUNNERS:
        raise KeyError(
            f"No runner for {runner_id!r}. Available: {sorted(_RUNNERS)}"
        )
    return _RUNNERS[runner_id](problem, params, package=package)


def _ensure_compatible(problem: Any, compatible: list) -> None:
    pid = getattr(problem, "problem_id", None)
    if compatible and pid not in compatible and "*" not in compatible:
        raise ValueError(
            f"Problem {pid!r} is not compatible with this algorithm "
            f"(allowed={compatible})"
        )


@register_runner("classical.exact")
def run_classical_exact(problem, params, package=None) -> QdExperimentResult:
    _ensure_compatible(problem, ["maxcut", "knapsack", "tsp", "binary_optimization"])
    timer = Timer()
    if not hasattr(problem, "classical_brute_force"):
        raise TypeError("problem does not support classical_brute_force")
    out = problem.classical_brute_force()
    sol = out["solution"]
    obj = out.get("objective", problem.evaluate(sol))
    cons = (
        problem.evaluate_constraints(sol)
        if hasattr(problem, "evaluate_constraints")
        else {"feasible": out.get("feasible", True)}
    )
    feas = bool(cons.get("feasible", out.get("feasible", True))) and bool(out.get("feasible", True))
    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="classical.exact",
        params=params,
        backend="classical",
        backend_capabilities={"paradigm": "classical", "exact": True, "requires_qpu": False},
        conversion_path=["problem", "classical_brute_force"],
        conversion_kind="none",
        verification_results={"reevaluated": True, "feasible": feas},
        extra={
            "constraints_enforced": bool(getattr(problem, "enforce_constraints", False)),
            "problem_structurally_infeasible": bool(
                out.get("problem_structurally_infeasible", False)
            ),
        },
    )
    return QdExperimentResult(
        solution=sol,
        objective_value=obj,
        problem_objective=obj,
        feasibility=feas,
        timing=TimingBreakdown(total_s=timer.elapsed(), classical_optimize_s=timer.elapsed()),
        backend="classical",
        algorithm="classical.exact",
        parameters=dict(params),
        resources=ResourceInfo(num_variables=len(getattr(problem, "variables", []))),
        sense=getattr(problem, "sense", "maximize"),
        provenance=prov,
    )


@register_runner("annealing.dimod_exact")
def run_annealing_dimod(problem, params, package=None) -> QdExperimentResult:
    _ensure_compatible(problem, ["maxcut", "knapsack", "tsp", "binary_optimization", "*"])
    timer = Timer()
    try:
        from qudas.annealing import QdAnnealingIR, QdAnnealingInput, QdAnnealingBlock, QdAnnealingExecutor
    except Exception as exc:  # pragma: no cover
        return QdExperimentResult(
            status="error",
            message=f"annealing stack unavailable: {exc}",
            algorithm="annealing.dimod_exact",
            backend="dimod",
            sense=getattr(problem, "sense", "maximize"),
            provenance={
                **_problem_provenance(problem),
                "environment": collect_execution_environment(("dimod",)),
                "failure_info": {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            },
        )

    qubo = problem.to_model("qubo")
    const_offset = float(getattr(problem, "constant", 0.0))
    ir = QdAnnealingIR(qubo=qubo, offset=const_offset)
    block = QdAnnealingBlock(qubo=ir, label="block0")
    inp = QdAnnealingInput(blocks=[block])
    executor = QdAnnealingExecutor(provider="dimod")
    raw_out = executor.run(inp)
    block_res = raw_out.results.get("block0") or next(iter(raw_out.results.values()))
    raw_sol = block_res.get("solution", {})
    energy = block_res.get("energy")
    num_reads = block_res.get("num_reads")
    reeval = problem.reevaluate(raw_sol)

    constraints_enforced = bool(getattr(problem, "enforce_constraints", False))
    feasible_sample_selected = bool(reeval["feasible"])
    if constraints_enforced and not reeval["feasible"] and getattr(problem, "constraints", None):
        try:
            import dimod

            bqm = ir.to_dimod_bqm()
            sampleset = dimod.ExactSolver().sample(bqm)
            for row in sampleset.data(["sample", "energy"]):
                cand_reeval = problem.reevaluate(dict(row.sample))
                if cand_reeval["feasible"]:
                    reeval = cand_reeval
                    energy = float(row.energy)
                    feasible_sample_selected = True
                    break
        except Exception:  # noqa: BLE001
            pass

    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="annealing.dimod_exact",
        params=params,
        backend="dimod.ExactSolver",
        backend_capabilities={"paradigm": "annealing", "exact_qubo": True, "requires_qpu": False},
        conversion_path=["problem", "qubo", "annealing_ir", "dimod_bqm"],
        conversion_kind="lossless",
        dependencies=("dimod",),
        verification_results={
            "reevaluated": True,
            "feasible": bool(reeval["feasible"]),
            "feasible_sample_found": feasible_sample_selected,
        },
        extra={
            "bit_order": str(block_res.get("bit_order") or "variable_keyed"),
            "variable_order": list(getattr(problem, "variables", [])),
            "constant_offset": const_offset,
            "constraints_enforced": constraints_enforced,
            "feasible_sample_found": feasible_sample_selected,
        },
    )
    return QdExperimentResult(
        solution=_to_json_native(reeval["solution"]),
        objective_value=float(reeval["objective"]),
        problem_objective=float(reeval["objective"]),
        minimized_energy=float(energy) if energy is not None else None,
        feasibility=bool(reeval["feasible"]),
        timing=TimingBreakdown(total_s=timer.elapsed(), anneal_s=timer.elapsed()),
        backend="dimod.ExactSolver",
        algorithm="annealing.dimod_exact",
        parameters=dict(params),
        resources=ResourceInfo(
            num_variables=len(getattr(problem, "variables", [])),
            shots=int(num_reads) if num_reads is not None else None,
            num_reads=int(num_reads) if num_reads is not None else None,
        ),
        sense=getattr(problem, "sense", "maximize"),
        raw={
            "annealing_output": _to_json_native(raw_out.to_dict())
            if hasattr(raw_out, "to_dict")
            else {}
        },
        provenance=prov,
    )


@register_runner("qaoa.qiskit")
def run_qaoa_qiskit(problem, params, package=None) -> QdExperimentResult:
    """簡易 QAOA（MaxCut 向け）。論文の完全再現ではないサンプル実装。"""
    _ensure_compatible(problem, ["maxcut"])
    timer = Timer()
    try:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        import numpy as np
    except ImportError as exc:
        return QdExperimentResult(
            status="error",
            message=f"qiskit/qiskit-aer required for QAOA: {exc}",
            algorithm="qaoa.qiskit",
            backend="qiskit",
            sense=getattr(problem, "sense", "maximize"),
            provenance={
                **_problem_provenance(problem),
                "environment": collect_execution_environment(("qiskit", "qiskit-aer")),
                "failure_info": {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            },
        )

    if getattr(problem, "problem_id", None) != "maxcut":
        raise ValueError("qaoa.qiskit sample runner currently supports MaxCut only")

    p = int(params.get("p", 1))
    shots = int(params.get("shots", 512))
    seed = params.get("seed")
    reps = int(params.get("opt_steps", 30))
    lr = float(params.get("lr", 0.4))

    n = len(problem.nodes)
    edges = problem.edges

    def build_circuit(gamma, beta) -> QuantumCircuit:
        qc = QuantumCircuit(n, n)
        for i in range(n):
            qc.h(i)
        for layer in range(p):
            g = float(gamma[layer])
            b = float(beta[layer])
            for u, v, w in edges:
                # ZZ interaction for MaxCut cost
                qi = list(problem.nodes).index(u)
                qj = list(problem.nodes).index(v)
                qc.cx(qi, qj)
                qc.rz(2.0 * g * w, qj)
                qc.cx(qi, qj)
            for i in range(n):
                qc.rx(2.0 * b, i)
        qc.measure(range(n), range(n))
        return qc

    from qudas.exchange.normalize import bitstring_to_assignment

    var_names = [f"x{node}" for node in problem.nodes]

    def bitstring_to_sol(bits: str) -> Dict[str, int]:
        # Qiskit little-endian: bits[-1] is qubit 0
        return bitstring_to_assignment(bits, var_names, bit_order="little_endian")

    def expected_cut(counts) -> float:
        total = sum(counts.values())
        acc = 0.0
        for bits, c in counts.items():
            sol = bitstring_to_sol(bits)
            acc += problem.cut_value(sol) * c / total
        return acc

    rng = np.random.default_rng(seed)
    gamma = rng.random(p) * np.pi
    beta = rng.random(p) * np.pi
    sim = AerSimulator()

    best_obj = float("-inf")
    best_sol = None
    best_counts = None
    best_qc = None

    for step_idx in range(reps):
        step_seed = (int(seed) + step_idx * 1000) if seed is not None else None
        qc = build_circuit(gamma, beta)
        job = sim.run(qc, shots=shots, seed_simulator=step_seed)
        counts = job.result().get_counts()
        obj = expected_cut(counts)
        # 数値微分の簡易更新
        eps = 1e-1
        grad_g = np.zeros(p)
        grad_b = np.zeros(p)
        for i in range(p):
            g2 = gamma.copy()
            g2[i] += eps
            s_g = (int(step_seed) + 1 + 2 * i) if step_seed is not None else None
            c2 = sim.run(build_circuit(g2, beta), shots=shots, seed_simulator=s_g).result().get_counts()
            grad_g[i] = (expected_cut(c2) - obj) / eps
            b2 = beta.copy()
            b2[i] += eps
            s_b = (int(step_seed) + 2 + 2 * i) if step_seed is not None else None
            c3 = sim.run(build_circuit(gamma, b2), shots=shots, seed_simulator=s_b).result().get_counts()
            grad_b[i] = (expected_cut(c3) - obj) / eps
        gamma = gamma + lr * grad_g
        beta = beta + lr * grad_b
        if obj > best_obj:
            best_obj = obj
            best_counts = {str(k): int(v) for k, v in counts.items()}
            best_qc = qc
            # 最頻ビット列
            top = max(counts.items(), key=lambda kv: kv[1])[0]
            best_sol = bitstring_to_sol(top)

    # 最終解を問題目的で再評価（制約違反もチェック）
    assert best_sol is not None
    reeval = problem.reevaluate(best_sol) if hasattr(problem, "reevaluate") else {
        "solution": best_sol,
        "objective": float(problem.evaluate(best_sol)),
        "feasible": True,
    }
    constraints_enforced = bool(getattr(problem, "enforce_constraints", False))
    feasible_sample_found = bool(reeval.get("feasible", True))
    if constraints_enforced and not feasible_sample_found and best_counts:
        # 測定されたサンプル群のうち制約を満たす最良サンプルを探索
        best_feas_sol = None
        best_feas_obj = float("-inf")
        for bits_cand, _cnt in sorted(best_counts.items(), key=lambda kv: kv[1], reverse=True):
            cand_sol = bitstring_to_sol(bits_cand)
            cand_reeval = problem.reevaluate(cand_sol)
            if cand_reeval.get("feasible", False) and float(cand_reeval["objective"]) > best_feas_obj:
                best_feas_obj = float(cand_reeval["objective"])
                best_feas_sol = cand_sol
                reeval = cand_reeval
        if best_feas_sol is not None:
            best_sol = best_feas_sol
            feasible_sample_found = True

    final_obj = float(reeval["objective"])
    final_feas = bool(reeval.get("feasible", True))
    gate_count = int(best_qc.size()) if best_qc is not None else n + p * (3 * len(edges) + n)
    circuit_depth = int(best_qc.depth()) if best_qc is not None else None

    # 既存 QdGateOutput 形式で保持（visualize 委譲・JSON 保存両対応）
    from qudas.gate.output import QdGateOutput

    gate_out = QdGateOutput(
        {
            "block0": {
                "solution": dict(best_sol),
                "counts": dict(best_counts or {}),
                "shots": shots,
                "bit_order": "little_endian",
                "device": "qiskit_aer",
            }
        }
    )

    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="qaoa.qiskit",
        params={"p": p, "shots": shots, "seed": seed, "opt_steps": reps, "lr": lr},
        backend="qiskit_aer",
        backend_capabilities={
            "paradigm": "gate",
            "simulator": True,
            "requires_qpu": False,
            "num_qubits": n,
        },
        conversion_path=["problem", "gate_circuit:qaoa", "qiskit_aer"],
        conversion_kind="problem_level",
        dependencies=("qiskit", "qiskit-aer", "numpy"),
        verification_results={
            "reevaluated": True,
            "feasible": final_feas,
            "feasible_sample_found": feasible_sample_found,
        },
        extra={
            "note": "educational/sample",
            "bit_order": "little_endian",
            "variable_order": list(var_names),
            "constraints_enforced": constraints_enforced,
            "feasible_sample_found": feasible_sample_found,
        },
    )

    return QdExperimentResult(
        solution=best_sol,
        objective_value=final_obj,
        problem_objective=final_obj,
        feasibility=final_feas,
        sampling_distribution=best_counts,
        timing=TimingBreakdown(
            total_s=timer.elapsed(),
            classical_optimize_s=timer.elapsed(),
            qpu_s=None,
        ),
        backend="qiskit_aer",
        algorithm="qaoa.qiskit",
        parameters={"p": p, "shots": shots, "seed": seed, "opt_steps": reps, "lr": lr},
        random_seed=seed,
        resources=ResourceInfo(
            num_qubits=n,
            num_variables=len(getattr(problem, "variables", [])) or n,
            shots=shots,
            gate_count=gate_count,
            circuit_depth=circuit_depth,
        ),
        sense="maximize",
        message=(
            "Sample QAOA implementation for MaxCut; "
            "not a faithful reproduction of a specific paper."
        ),
        provenance=prov,
        raw={"gate_output": _to_json_native(gate_out.to_dict())},
    )
