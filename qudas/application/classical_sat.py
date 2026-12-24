"""古典 Boolean 充足 Baseline（構造化 Oracle との公平比較用）。

- ``brute_force``: 小規模向け全探索（明示的に 2^n）
- ``dpll_like``: 単純な単位伝播 + 分岐（外部 SAT ソルバ非依存の軽量実装）

高度な CDCL SAT ソルバと総当りを同一視しない。量子優位性は主張しない。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .boolean_oracle_spec import BooleanOracleSpec


def _eval_clause(clause: Sequence[int], assign: Dict[int, int]) -> Optional[bool]:
    """True=充足, False=矛盾確定, None=未決定。"""
    unknown = False
    for lit in clause:
        v = abs(int(lit))
        if v not in assign:
            unknown = True
            continue
        val = assign[v]
        sat = (val == 1) if lit > 0 else (val == 0)
        if sat:
            return True
    return None if unknown else False


def brute_force_sat(spec: BooleanOracleSpec) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n = spec.num_variables
    solutions: List[List[int]] = []
    evals = 0
    for idx in range(1 << n):
        bits = [(idx >> q) & 1 for q in range(n)]
        evals += 1
        if spec.evaluate(bits):
            solutions.append(bits)
    elapsed = time.perf_counter() - t0
    found = len(solutions) > 0
    return {
        "method": "brute_force",
        "found": found,
        "satisfiable": found,
        "num_solutions": len(solutions),
        "assignment_bits": list(solutions[0]) if found else None,
        "assignment": (
            {nm: int(b) for nm, b in zip(spec.variable_order, solutions[0])}
            if found
            else None
        ),
        "evaluations": evals,
        "elapsed_s": elapsed,
        "proves_unsatisfiability": not found,
        "note": "Exhaustive 2^n classical search; suitable only for small n.",
    }


def _dpll(
    clauses: List[List[int]],
    n: int,
    assign: Dict[int, int],
    stats: Dict[str, int],
) -> Optional[Dict[int, int]]:
    stats["nodes"] += 1
    # unit propagation
    changed = True
    while changed:
        changed = False
        for clause in clauses:
            st = _eval_clause(clause, assign)
            if st is False:
                return None
            if st is True:
                continue
            unset = [lit for lit in clause if abs(int(lit)) not in assign]
            if len(unset) == 1:
                lit = unset[0]
                assign[abs(lit)] = 1 if lit > 0 else 0
                stats["unit_props"] += 1
                changed = True
    if all(_eval_clause(c, assign) is True for c in clauses):
        return dict(assign)
    # choose next var
    for v in range(1, n + 1):
        if v not in assign:
            for bit in (0, 1):
                trial = dict(assign)
                trial[v] = bit
                stats["branches"] += 1
                res = _dpll(clauses, n, trial, stats)
                if res is not None:
                    return res
            return None
    return dict(assign)


def dpll_sat(spec: BooleanOracleSpec) -> Dict[str, Any]:
    t0 = time.perf_counter()
    stats = {"nodes": 0, "unit_props": 0, "branches": 0}
    if not spec.clauses:
        elapsed = time.perf_counter() - t0
        bits = [0] * spec.num_variables
        return {
            "method": "dpll_like",
            "found": True,
            "satisfiable": True,
            "num_solutions": None,
            "assignment_bits": bits,
            "assignment": {nm: 0 for nm in spec.variable_order},
            "evaluations": stats,
            "elapsed_s": elapsed,
            "proves_unsatisfiability": False,
            "note": "Empty CNF is trivially satisfiable.",
        }
    res = _dpll([list(c) for c in spec.clauses], spec.num_variables, {}, stats)
    elapsed = time.perf_counter() - t0
    if res is None:
        return {
            "method": "dpll_like",
            "found": False,
            "satisfiable": False,
            "num_solutions": 0,
            "assignment_bits": None,
            "assignment": None,
            "evaluations": stats,
            "elapsed_s": elapsed,
            "proves_unsatisfiability": True,
            "note": "Lightweight DPLL-style search (not a modern CDCL solver).",
        }
    bits = [int(res.get(i + 1, 0)) for i in range(spec.num_variables)]
    # fill unset with 0
    return {
        "method": "dpll_like",
        "found": True,
        "satisfiable": True,
        "num_solutions": None,
        "assignment_bits": bits,
        "assignment": {nm: int(b) for nm, b in zip(spec.variable_order, bits)},
        "evaluations": stats,
        "elapsed_s": elapsed,
        "proves_unsatisfiability": False,
        "note": "Lightweight DPLL-style search (not a modern CDCL solver).",
    }


def classical_sat_baseline(
    spec: BooleanOracleSpec,
    *,
    method: str = "auto",
) -> Dict[str, Any]:
    """``auto``: n<=12 なら brute_force、それ以外は dpll_like。"""
    m = str(method).lower()
    if m == "auto":
        m = "brute_force" if spec.num_variables <= 12 else "dpll_like"
    if m == "brute_force":
        return brute_force_sat(spec)
    if m in ("dpll", "dpll_like"):
        return dpll_sat(spec)
    raise ValueError(f"Unknown classical SAT method {method!r}")


def compare_quantum_and_classical(
    *,
    quantum_output: Dict[str, Any],
    classical: Dict[str, Any],
) -> Dict[str, Any]:
    q_found = bool(quantum_output.get("found"))
    c_found = bool(classical.get("found"))
    q_assign = quantum_output.get("assignment")
    agreement = None
    if (
        q_found
        and c_found
        and q_assign is not None
        and classical.get("assignment") is not None
    ):
        agreement = dict(q_assign) == dict(classical["assignment"]) or (
            # 解が複数ある場合、量子の解が古典的に充足していれば一致扱い
            bool(quantum_output.get("is_feasible"))
        )
    return {
        "quantum_found": q_found,
        "classical_found": c_found,
        "classical_method": classical.get("method"),
        "assignment_agreement_or_feasible": agreement,
        "classical_elapsed_s": classical.get("elapsed_s"),
        "quantum_oracle_queries": (quantum_output.get("cost_breakdown") or {}).get(
            "total_oracle_applications"
        ),
        "quantum_circuit_depth": (quantum_output.get("cost_breakdown") or {}).get(
            "max_circuit_depth"
        ),
        "quantum_gate_count": (quantum_output.get("cost_breakdown") or {}).get(
            "max_gate_count"
        ),
        "quantum_ancilla": (quantum_output.get("cost_breakdown") or {}).get(
            "num_ancilla_qubits"
        ),
        "oracle_synthesis": quantum_output.get("oracle_synthesis"),
        "quantum_advantage_claimed": False,
        "note": (
            "Comparison reports automation / shared I/O value; "
            "simulator wall time being slower than classical SAT is expected and reported as-is."
        ),
    }


__all__ = [
    "brute_force_sat",
    "dpll_sat",
    "classical_sat_baseline",
    "compare_quantum_and_classical",
]
