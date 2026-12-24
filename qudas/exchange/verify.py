"""変換の意味保存検証。

測定・条件分岐を含むプログラムにユニタリ比較だけを適用しない。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import math


@dataclass
class SemanticCheckResult:
    name: str
    passed: bool
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _allclose(a, b, atol: float = 1e-6, rtol: float = 1e-5) -> bool:
    try:
        import numpy as np

        return bool(np.allclose(a, b, atol=atol, rtol=rtol))
    except Exception:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) <= atol + rtol * abs(float(b))
        return a == b


def verify_qubo_equivalence(
    qubo_a: Dict[Tuple[Any, Any], float],
    qubo_b: Dict[Tuple[Any, Any], float],
    *,
    constant_a: float = 0.0,
    constant_b: float = 0.0,
    atol: float = 1e-8,
) -> SemanticCheckResult:
    """QUBO 係数と定数項の一致。キーは正規化して比較。"""

    def norm(q: Dict) -> Dict[Tuple[str, str], float]:
        out: Dict[Tuple[str, str], float] = {}
        for (i, j), v in q.items():
            a, b = str(i), str(j)
            key = (a, a) if a == b else ((a, b) if a <= b else (b, a))
            out[key] = out.get(key, 0.0) + float(v)
        # ゼロ除去
        return {k: v for k, v in out.items() if abs(v) > atol}

    na, nb = norm(qubo_a), norm(qubo_b)
    keys = set(na) | set(nb)
    mismatches = []
    for k in sorted(keys):
        va, vb = na.get(k, 0.0), nb.get(k, 0.0)
        if abs(va - vb) > atol:
            mismatches.append({"key": list(k), "a": va, "b": vb})
    const_ok = abs(float(constant_a) - float(constant_b)) <= atol
    passed = not mismatches and const_ok
    return SemanticCheckResult(
        name="qubo_equivalence",
        passed=passed,
        message="ok" if passed else f"{len(mismatches)} coeff mismatches",
        details={
            "mismatches": mismatches,
            "constant_a": constant_a,
            "constant_b": constant_b,
            "constant_ok": const_ok,
        },
    )


def verify_ising_energy(
    linear: Dict[Any, float],
    quadratic: Dict[Tuple[Any, Any], float],
    offset: float,
    assignment: Dict[Any, int],
    expected_energy: float,
    *,
    atol: float = 1e-8,
) -> SemanticCheckResult:
    """Ising エネルギー E = offset + Σ h_i s_i + Σ J_ij s_i s_j。s∈{±1}。"""
    energy = float(offset)
    for i, h in linear.items():
        s = assignment.get(i, assignment.get(str(i), 0))
        # BINARY 誤混入を拒否しないが SPIN を期待
        if s in (0, 1):
            s = 1 if int(s) == 1 else -1
        energy += float(h) * float(s)
    for (i, j), J in quadratic.items():
        si = assignment.get(i, assignment.get(str(i), 0))
        sj = assignment.get(j, assignment.get(str(j), 0))
        if si in (0, 1):
            si = 1 if int(si) == 1 else -1
        if sj in (0, 1):
            sj = 1 if int(sj) == 1 else -1
        energy += float(J) * float(si) * float(sj)
    passed = abs(energy - float(expected_energy)) <= atol
    return SemanticCheckResult(
        name="ising_energy",
        passed=passed,
        message="ok" if passed else f"energy {energy} != {expected_energy}",
        details={"energy": energy, "expected": expected_energy},
    )


def verify_qubo_energy(
    qubo: Dict[Tuple[Any, Any], float],
    assignment: Dict[Any, int],
    expected_energy: float,
    *,
    constant: float = 0.0,
    atol: float = 1e-8,
) -> SemanticCheckResult:
    energy = float(constant)
    for (i, j), coeff in qubo.items():
        xi = int(assignment.get(i, assignment.get(str(i), 0)))
        xj = int(assignment.get(j, assignment.get(str(j), 0)))
        energy += float(coeff) * xi * xj
    passed = abs(energy - float(expected_energy)) <= atol
    return SemanticCheckResult(
        name="qubo_energy",
        passed=passed,
        message="ok" if passed else f"energy {energy} != {expected_energy}",
        details={"energy": energy, "expected": expected_energy},
    )


def _circuit_has_measure(circuit_or_ir: Any) -> bool:
    if hasattr(circuit_or_ir, "gates"):
        return any(getattr(g, "gate", "") == "measure" for g in circuit_or_ir.gates)
    data = getattr(circuit_or_ir, "data", None)
    if data is None:
        return False
    for item in data:
        inst = item[0] if isinstance(item, tuple) else getattr(item, "operation", item)
        name = getattr(inst, "name", "")
        if name == "measure":
            return True
    return False


def verify_unitary_equivalence(
    circuit_a: Any,
    circuit_b: Any,
    *,
    atol: float = 1e-6,
    ignore_global_phase: bool = True,
) -> SemanticCheckResult:
    """ユニタリ同値性。測定を含む場合は適用せず失敗メッセージを返す。"""
    if _circuit_has_measure(circuit_a) or _circuit_has_measure(circuit_b):
        return SemanticCheckResult(
            name="unitary_equivalence",
            passed=False,
            message="Circuits contain measurements; use verify_measurement_probabilities",
            details={"skipped": True},
        )
    try:
        import numpy as np
        from qiskit.quantum_info import Operator
    except ImportError as exc:
        return SemanticCheckResult(
            name="unitary_equivalence",
            passed=False,
            message=f"qiskit/numpy required: {exc}",
        )

    # IR → qiskit
    def to_qc(obj):
        if hasattr(obj, "to_qiskit"):
            return obj.to_qiskit()
        return obj

    ua = Operator(to_qc(circuit_a)).data
    ub = Operator(to_qc(circuit_b)).data
    if ua.shape != ub.shape:
        return SemanticCheckResult(
            name="unitary_equivalence",
            passed=False,
            message=f"shape mismatch {ua.shape} vs {ub.shape}",
        )

    if ignore_global_phase:
        # U† V ≈ e^{iφ} I
        prod = ua.conj().T @ ub
        # 対角成分の位相を推定
        diag = np.diag(prod)
        # ゼロ回避
        nz = diag[np.abs(diag) > atol]
        if len(nz) == 0:
            phase = 1.0 + 0j
        else:
            phase = nz[0] / abs(nz[0])
        aligned = prod / phase
        passed = bool(np.allclose(aligned, np.eye(aligned.shape[0]), atol=atol))
        return SemanticCheckResult(
            name="unitary_equivalence",
            passed=passed,
            message="ok (global phase ignored)" if passed else "unitaries differ",
            details={"ignore_global_phase": True},
        )

    passed = bool(np.allclose(ua, ub, atol=atol))
    return SemanticCheckResult(
        name="unitary_equivalence",
        passed=passed,
        message="ok" if passed else "unitaries differ",
        details={"ignore_global_phase": False},
    )


def verify_measurement_probabilities(
    circuit_a: Any,
    circuit_b: Any,
    *,
    shots: int = 4096,
    seed: int = 42,
    atol: float = 0.05,
    mode: str = "exact",
) -> SemanticCheckResult:
    """測定確率分布の同値性を検証する（古典ビット対応・shots 有限標本誤差対応）。

    Parameters
    ----------
    mode : str, default="exact"
        - ``"exact"``: 古典ビット写像を反映した理論確率分布を比較する。
        - ``"sampled"``: ``shots`` / ``seed`` に基づく有限標本分布同士を比較する。
        - ``"both"``: 理論確率分布の一致と有限標本分布の整合（有限標本誤差）を両方検証する。
    """
    if mode not in ("exact", "sampled", "both"):
        raise ValueError(
            f"Unsupported mode={mode!r}; expected 'exact', 'sampled', or 'both'"
        )
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
    except ImportError as exc:
        return SemanticCheckResult(
            name="measurement_probabilities",
            passed=False,
            message=f"qiskit required: {exc}",
        )

    def to_qc(obj):
        if hasattr(obj, "to_qiskit"):
            return obj.to_qiskit()
        return obj

    def exact_probs(qc) -> Tuple[Dict[str, float], Dict[int, int]]:
        # measure / barrier を除いたユニタリ部分から状態ベクトル確率を算出し、
        # 古典ビット配線（measure(q, c)）に従って確率分布を写像する。
        qc2 = qc.copy()
        unitary_qc = QuantumCircuit(qc2.num_qubits)
        meas_pairs: List[Tuple[int, int]] = []
        for item in qc2.data:
            inst = item[0] if isinstance(item, tuple) else item.operation
            qargs = item[1] if isinstance(item, tuple) else item.qubits
            cargs = item[2] if isinstance(item, tuple) else item.clbits
            name = getattr(inst, "name", "")
            if name == "measure":
                for q, c in zip(qargs, cargs):
                    meas_pairs.append((qc2.qubits.index(q), qc2.clbits.index(c)))
                continue
            if name == "barrier":
                continue
            unitary_qc.append(
                inst, [unitary_qc.qubits[qc2.qubits.index(q)] for q in qargs]
            )

        sv = Statevector.from_instruction(unitary_qc)
        sv_probs = sv.probabilities_dict()
        if not meas_pairs:
            return {k: float(v) for k, v in sv_probs.items()}, {}

        num_q = qc2.num_qubits
        num_c = qc2.num_clbits
        mapped: Dict[str, float] = {}
        for qbits, prob in sv_probs.items():
            c_chars = ["0"] * num_c
            for qi, ci in meas_pairs:
                c_chars[num_c - 1 - ci] = qbits[num_q - 1 - qi]
            ckey = "".join(c_chars)
            mapped[ckey] = mapped.get(ckey, 0.0) + float(prob)
        return mapped, {ci: qi for qi, ci in meas_pairs}

    def sampled_probs(qc, run_seed: int) -> Dict[str, float]:
        qc_run = qc.copy()
        if not _circuit_has_measure(qc_run):
            qc_run.measure_all()
        try:
            from qiskit.primitives import StatevectorSampler

            sampler = StatevectorSampler(seed=run_seed)
            pub_res = sampler.run([qc_run], shots=int(shots)).result()[0]
            counts = pub_res.join_data().get_counts()
        except Exception:
            from qiskit_aer import AerSimulator

            sim = AerSimulator()
            counts = (
                sim.run(qc_run, shots=int(shots), seed_simulator=run_seed)
                .result()
                .get_counts()
            )
        total = max(sum(counts.values()), 1)
        return {
            str(k).replace(" ", ""): float(v) / float(total) for k, v in counts.items()
        }

    def dist_metrics(pa: Dict[str, float], pb: Dict[str, float]) -> Tuple[float, float]:
        keys = set(pa) | set(pb)
        max_d = 0.0
        l1 = 0.0
        for k in keys:
            diff = abs(pa.get(k, 0.0) - pb.get(k, 0.0))
            if diff > max_d:
                max_d = diff
            l1 += diff
        return max_d, 0.5 * l1

    qca, qcb = to_qc(circuit_a), to_qc(circuit_b)
    pa_exact, clbit_map_a = exact_probs(qca)
    pb_exact, clbit_map_b = exact_probs(qcb)
    exact_max_diff, exact_tvd = dist_metrics(pa_exact, pb_exact)

    expected_shot_se = 0.5 / math.sqrt(max(int(shots), 1))
    details: Dict[str, Any] = {
        "mode": mode,
        "max_diff": exact_max_diff,
        "exact_max_diff": exact_max_diff,
        "exact_tvd": exact_tvd,
        "atol": atol,
        "shots": int(shots),
        "seed": seed,
        "expected_shot_se": expected_shot_se,
        "clbit_map_a": clbit_map_a,
        "clbit_map_b": clbit_map_b,
    }

    if mode == "exact":
        passed = exact_max_diff <= atol
        msg = "ok" if passed else f"exact_max_diff={exact_max_diff}"
        return SemanticCheckResult(
            name="measurement_probabilities",
            passed=passed,
            message=msg,
            details=details,
        )

    pa_samp = sampled_probs(qca, seed)
    pb_samp = sampled_probs(qcb, seed + 1 if seed is not None else 43)
    samp_max_diff, samp_tvd = dist_metrics(pa_samp, pb_samp)
    details["sampled_max_diff"] = samp_max_diff
    details["sampled_tvd"] = samp_tvd
    details["sampled_probs_a"] = pa_samp
    details["sampled_probs_b"] = pb_samp

    if mode == "sampled":
        details["max_diff"] = samp_max_diff
        passed = samp_max_diff <= atol
        msg = "ok" if passed else f"sampled_max_diff={samp_max_diff}"
    else:  # mode == "both"
        passed = exact_max_diff <= atol and samp_max_diff <= atol
        msg = (
            "ok"
            if passed
            else f"exact_max_diff={exact_max_diff}, sampled_max_diff={samp_max_diff}"
        )

    return SemanticCheckResult(
        name="measurement_probabilities",
        passed=passed,
        message=msg,
        details=details,
    )


def _extract_model_variables_and_eval(
    model: Any,
    fmt: str,
    variables: Optional[Sequence[Any]] = None,
):
    """形式非依存で変数一覧と E(assignment) 評価関数を構築する（独立検算用）。"""
    fmt_l = fmt.lower()

    if fmt_l == "qubo":
        qdict = dict(model)
        inferred = sorted({k for pair in qdict for k in pair}, key=str)
        vars_out = list(variables) if variables is not None else inferred

        def eval_fn(assign: Dict[Any, int]) -> float:
            e = 0.0
            for (i, j), coeff in qdict.items():
                xi = int(assign.get(i, assign.get(str(i), 0)))
                xj = int(assign.get(j, assign.get(str(j), 0)))
                e += float(coeff) * xi * xj
            return float(e)

        return vars_out, eval_fn

    if fmt_l == "annealing_ir":
        qdict = dict(model.qubo)
        offset = float(getattr(model, "offset", 0.0))
        inferred = sorted({k for pair in qdict for k in pair}, key=str)
        vars_out = list(variables) if variables is not None else inferred

        def eval_fn(assign: Dict[Any, int]) -> float:
            e = offset
            for key, coeff in qdict.items():
                prod = 1
                for k in key:
                    prod *= int(assign.get(k, assign.get(str(k), 0)))
                e += float(coeff) * prod
            return float(e)

        return vars_out, eval_fn

    if fmt_l == "annealing_input":
        blk = model.block
        ir = blk.qubo
        if hasattr(ir, "qubo"):
            return _extract_model_variables_and_eval(
                ir, "annealing_ir", variables=variables
            )
        return _extract_model_variables_and_eval(dict(ir), "qubo", variables=variables)

    if fmt_l == "dimod_bqm":
        import dimod

        inferred = sorted(list(model.variables), key=str)
        vars_out = list(variables) if variables is not None else inferred

        def eval_fn(assign: Dict[Any, int]) -> float:
            sample = {}
            for v in model.variables:
                bval = int(assign.get(v, assign.get(str(v), 0)))
                if model.vartype == dimod.SPIN:
                    sample[v] = 1 if bval == 1 else -1
                else:
                    sample[v] = bval
            return float(model.energy(sample))

        return vars_out, eval_fn

    if fmt_l == "ising":
        linear = dict(model.get("linear") or {})
        quadratic = dict(model.get("quadratic") or {})
        offset = float(model.get("offset") or 0.0)
        var_set = set(linear.keys())
        for u, v in quadratic:
            var_set.add(u)
            var_set.add(v)
        vars_out = (
            list(variables) if variables is not None else sorted(var_set, key=str)
        )

        def eval_fn(assign: Dict[Any, int]) -> float:
            e = offset
            for i, h in linear.items():
                xi = int(assign.get(i, assign.get(str(i), 0)))
                si = 1 if xi == 1 else -1
                e += float(h) * si
            for (i, j), J in quadratic.items():
                xi = int(assign.get(i, assign.get(str(i), 0)))
                xj = int(assign.get(j, assign.get(str(j), 0)))
                si = 1 if xi == 1 else -1
                sj = 1 if xj == 1 else -1
                e += float(J) * si * sj
            return float(e)

        return vars_out, eval_fn

    if fmt_l == "amplify":
        poly = model.objective if hasattr(model, "objective") else model
        p_vars = list(poly.variables)
        p_dict = poly.as_dict()
        vars_out = (
            list(variables) if variables is not None else [v.name for v in p_vars]
        )

        def eval_fn(assign: Dict[Any, int]) -> float:
            e = 0.0
            for idx_tuple, coeff in p_dict.items():
                prod = 1
                for idx in idx_tuple:
                    vname = p_vars[idx].name
                    prod *= int(assign.get(vname, assign.get(str(vname), 0)))
                e += float(coeff) * prod
            return float(e)

        return vars_out, eval_fn

    if fmt_l == "pyqubo":
        compiled = model.compile() if hasattr(model, "compile") else model
        qdict, offset = compiled.to_qubo()
        var_set = sorted({k for pair in qdict for k in pair}, key=str)
        vars_out = list(variables) if variables is not None else var_set

        def eval_fn(assign: Dict[Any, int]) -> float:
            sample = {
                str(v): int(assign.get(v, assign.get(str(v), 0))) for v in var_set
            }
            return float(compiled.energy(sample, vartype="BINARY"))

        return vars_out, eval_fn

    if fmt_l == "sympy":
        import sympy

        syms = sorted(list(model.free_symbols), key=str)
        vars_out = list(variables) if variables is not None else [str(s) for s in syms]

        def eval_fn(assign: Dict[Any, int]) -> float:
            subs = {s: int(assign.get(str(s), 0)) for s in syms}
            return float(model.subs(subs))

        return vars_out, eval_fn

    if fmt_l == "array":
        import numpy as np

        arr = np.asarray(model, dtype=float)
        n = arr.shape[0]
        vars_out = (
            list(variables) if variables is not None else [f"q_{i}" for i in range(n)]
        )

        def eval_fn(assign: Dict[Any, int]) -> float:
            xv = np.array(
                [int(assign.get(v, assign.get(str(v), 0))) for v in vars_out],
                dtype=float,
            )
            return float(xv @ arr @ xv)

        return vars_out, eval_fn

    if fmt_l == "pandas":
        vars_out = list(variables) if variables is not None else list(model.index)

        def eval_fn(assign: Dict[Any, int]) -> float:
            e = 0.0
            for r in model.index:
                xr = int(assign.get(r, assign.get(str(r), 0)))
                for c in model.columns:
                    xc = int(assign.get(c, assign.get(str(c), 0)))
                    e += float(model.loc[r, c]) * xr * xc
            return float(e)

        return vars_out, eval_fn

    if fmt_l == "pulp":
        obj_dict = {d["name"]: float(d["value"]) for d in model.objective.to_dict()}
        const = float(getattr(model.objective, "constant", 0.0) or 0.0)
        vars_out = (
            list(variables)
            if variables is not None
            else sorted(obj_dict.keys(), key=str)
        )

        def eval_fn(assign: Dict[Any, int]) -> float:
            return const + sum(
                coeff * int(assign.get(vname, assign.get(str(vname), 0)))
                for vname, coeff in obj_dict.items()
            )

        return vars_out, eval_fn

    raise ValueError(f"Unsupported annealing model format: {fmt!r}")


def verify_annealing_equivalence(
    model_a: Any,
    fmt_a: str,
    model_b: Any,
    fmt_b: str,
    *,
    variables: Optional[Sequence[Any]] = None,
    allow_constant_shift: bool = False,
    atol: float = 1e-8,
    max_vars: int = 12,
) -> SemanticCheckResult:
    """全 2^n ビット割当てを列挙し、異なるモデル形式間のエネルギー保存・最適集合一致を独立検証する。

    - ``allow_constant_shift=False``: 全 2^n 割当てで ``|E_a(x) - E_b(x)| <= atol`` を要求する。
    - ``allow_constant_shift=True``: 全 2^n 割当てで定数差 ``delta = E_a(x) - E_b(x)`` が一定
      （かつ最適解集合 argmin が一致）であることを検証する。
    """
    vars_a, eval_a = _extract_model_variables_and_eval(
        model_a, fmt_a, variables=variables
    )
    vars_b, eval_b = _extract_model_variables_and_eval(
        model_b, fmt_b, variables=variables
    )

    all_vars = (
        list(variables)
        if variables is not None
        else sorted({str(v) for v in vars_a} | {str(v) for v in vars_b})
    )
    n = len(all_vars)
    if n > max_vars:
        raise ValueError(f"Exhaustive enumeration requires n <= {max_vars}, got n={n}")

    energies_a: List[float] = []
    energies_b: List[float] = []
    diffs: List[float] = []
    assignments: List[Dict[str, int]] = []

    for mask in range(1 << n):
        assign = {str(all_vars[i]): (mask >> i) & 1 for i in range(n)}
        ea = eval_a(assign)
        eb = eval_b(assign)
        assignments.append(assign)
        energies_a.append(ea)
        energies_b.append(eb)
        diffs.append(ea - eb)

    if not energies_a:
        ea0, eb0 = eval_a({}), eval_b({})
        delta0 = ea0 - eb0
        ok = (abs(delta0) <= atol) if not allow_constant_shift else True
        return SemanticCheckResult(
            name="annealing_equivalence",
            passed=ok,
            message="ok" if ok else f"constant mismatch {ea0} != {eb0}",
            details={
                "num_variables": 0,
                "num_assignments_checked": 1,
                "constant_delta": delta0,
                "allow_constant_shift": allow_constant_shift,
                "argmin_match": True,
            },
        )

    min_a = min(energies_a)
    min_b = min(energies_b)
    argmin_a = {i for i, e in enumerate(energies_a) if abs(e - min_a) <= atol}
    argmin_b = {i for i, e in enumerate(energies_b) if abs(e - min_b) <= atol}
    argmin_match = argmin_a == argmin_b

    baseline_delta = diffs[0]
    mismatches = []
    if allow_constant_shift:
        for idx, (ea, eb, d) in enumerate(zip(energies_a, energies_b, diffs)):
            if abs(d - baseline_delta) > atol:
                mismatches.append(
                    {"assignment": assignments[idx], "ea": ea, "eb": eb, "diff": d}
                )
        max_abs_diff = max(abs(d - baseline_delta) for d in diffs)
        passed = not mismatches and argmin_match
    else:
        for idx, (ea, eb, d) in enumerate(zip(energies_a, energies_b, diffs)):
            if abs(d) > atol:
                mismatches.append(
                    {"assignment": assignments[idx], "ea": ea, "eb": eb, "diff": d}
                )
        max_abs_diff = max(abs(d) for d in diffs)
        passed = not mismatches

    msg = "ok"
    if not passed:
        if mismatches:
            msg = (
                f"{len(mismatches)}/{len(assignments)} assignments differ "
                f"(max_dev={max_abs_diff:.3e}, delta0={baseline_delta:.3e})"
            )
        elif not argmin_match:
            msg = "argmin sets differ despite energy shift"

    return SemanticCheckResult(
        name="annealing_equivalence",
        passed=passed,
        message=msg,
        details={
            "fmt_a": fmt_a,
            "fmt_b": fmt_b,
            "variables": [str(v) for v in all_vars],
            "num_variables": n,
            "num_assignments_checked": len(assignments),
            "allow_constant_shift": allow_constant_shift,
            "constant_delta": baseline_delta,
            "max_deviation": max_abs_diff,
            "min_energy_a": min_a,
            "min_energy_b": min_b,
            "argmin_match": argmin_match,
            "mismatches": mismatches[:5],
        },
    )


def verify_pipeline_types(
    model: Any,
    registry: Any = None,
    *,
    strict: bool = False,
) -> SemanticCheckResult:
    """Pipeline Model の type_id 解決、入出力スキーマ、および Contract/DAG 互換性を検証する。"""
    errors: List[str] = []
    if registry is None:
        from qudas.pipeline.registry import default_registry

        registry = default_registry
    for n in getattr(model, "nodes", []):
        if getattr(n, "type_id", None) != "qudas.subpipeline" and not registry.has(
            n.type_id
        ):
            errors.append(f"unregistered type_id={n.type_id}")
        # 演算メタ
        meta = getattr(n, "metadata", {}) or {}
        if "op_version" in meta and not isinstance(meta["op_version"], str):
            errors.append(f"node {n.id}: op_version must be str")
    if getattr(model, "input_schema", None) is not None and not isinstance(
        model.input_schema, dict
    ):
        errors.append("input_schema must be dict")
    if getattr(model, "output_schema", None) is not None and not isinstance(
        model.output_schema, dict
    ):
        errors.append("output_schema must be dict")

    if hasattr(model, "validate_contracts"):
        report = model.validate_contracts(registry=registry, strict=strict)
        errors.extend(report.errors)

    return SemanticCheckResult(
        name="pipeline_types",
        passed=not errors,
        message="ok" if not errors else "; ".join(errors),
        details={"errors": errors},
    )


def verify_measurement_objective_correspondence(
    counts: Dict[str, int],
    problem: Any,
    *,
    bit_order: str = "little_endian",
    expected_expectation: Optional[float] = None,
    atol: float = 1e-6,
) -> SemanticCheckResult:
    """測定ビット列の分布と Problem 目的関数値の対応（bit_order 含む）を独立検算する。"""
    from qudas.exchange.normalize import bitstring_to_assignment

    if not counts:
        return SemanticCheckResult(
            name="measurement_objective_correspondence",
            passed=False,
            message="counts must be non-empty",
        )
    variables = list(getattr(problem, "variables", []))
    if not variables:
        return SemanticCheckResult(
            name="measurement_objective_correspondence",
            passed=False,
            message="problem has no variables",
        )

    total = sum(int(c) for c in counts.values())
    if total <= 0:
        return SemanticCheckResult(
            name="measurement_objective_correspondence",
            passed=False,
            message="total counts must be > 0",
        )

    weighted_obj = 0.0
    per_bitstring: Dict[str, float] = {}
    try:
        for bits, c in counts.items():
            assign = bitstring_to_assignment(bits, variables, bit_order=bit_order)
            obj = float(problem.evaluate(assign))
            per_bitstring[str(bits)] = obj
            weighted_obj += obj * (int(c) / float(total))
    except Exception as exc:  # noqa: BLE001
        return SemanticCheckResult(
            name="measurement_objective_correspondence",
            passed=False,
            message=f"Failed to decode/evaluate counts: {exc}",
        )

    top_bits = max(counts.items(), key=lambda kv: kv[1])[0]
    top_assign = bitstring_to_assignment(top_bits, variables, bit_order=bit_order)
    top_obj = float(problem.evaluate(top_assign))

    passed = True
    msg = "ok"
    if expected_expectation is not None:
        if abs(weighted_obj - float(expected_expectation)) > atol:
            passed = False
            msg = (
                f"expected value {weighted_obj} != expected_expectation "
                f"{expected_expectation}"
            )

    return SemanticCheckResult(
        name="measurement_objective_correspondence",
        passed=passed,
        message=msg,
        details={
            "bit_order": bit_order,
            "variable_order": variables,
            "weighted_objective": weighted_obj,
            "top_bitstring": str(top_bits),
            "top_objective": top_obj,
            "per_bitstring_objectives": per_bitstring,
        },
    )


def verify_framework_output_contract(
    framework_output: Any,
    *,
    bit_order: Optional[str] = None,
) -> SemanticCheckResult:
    """`QdGateOutput` / `QdAnnealingOutput` が Framework Output Contract を満たすか検証する。"""
    from qudas.annealing.output import QdAnnealingOutput
    from qudas.core.contract import (
        make_annealing_output_contract,
        make_gate_output_contract,
    )
    from qudas.gate.output import QdGateOutput

    if isinstance(framework_output, QdGateOutput):
        contract = make_gate_output_contract(bit_order=bit_order or "little_endian")
        violations = contract.validate(framework_output)
        if not framework_output.results:
            violations.append("QdGateOutput.results is empty")
        else:
            for lbl, block in framework_output.results.items():
                if not isinstance(block, dict):
                    violations.append(f"block {lbl!r} must be dict")
                    continue
                if "counts" not in block and "solution" not in block:
                    violations.append(f"block {lbl!r} missing 'counts' or 'solution'")
                bo = block.get("bit_order")
                if bit_order and bo and bo != bit_order:
                    violations.append(
                        f"block {lbl!r} bit_order={bo!r} != expected {bit_order!r}"
                    )
        return SemanticCheckResult(
            name="framework_output_contract",
            passed=not violations,
            message="ok" if not violations else "; ".join(violations),
            details={"violations": violations, "layer": "framework", "kind": "gate"},
        )

    if isinstance(framework_output, QdAnnealingOutput):
        contract = make_annealing_output_contract()
        violations = contract.validate(framework_output)
        if not framework_output.results:
            violations.append("QdAnnealingOutput.results is empty")
        else:
            for lbl, block in framework_output.results.items():
                if not isinstance(block, dict):
                    violations.append(f"block {lbl!r} must be dict")
                    continue
                if "solution" not in block or "energy" not in block:
                    violations.append(f"block {lbl!r} missing 'solution' or 'energy'")
        return SemanticCheckResult(
            name="framework_output_contract",
            passed=not violations,
            message="ok" if not violations else "; ".join(violations),
            details={
                "violations": violations,
                "layer": "framework",
                "kind": "annealing",
            },
        )

    return SemanticCheckResult(
        name="framework_output_contract",
        passed=False,
        message=f"Unsupported framework output type: {type(framework_output).__name__}",
    )
