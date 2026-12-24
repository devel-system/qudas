"""Framework Output (`QdGateOutput` / `QdAnnealingOutput`) の正規化ユーティリティ。

ビット順序・変数順序・QUBO定数項・shots/実行時間/計算資源を統一仕様へ正規化し、
Problem Library (`reevaluate()`) と連携して `QdExperimentResult` へ変換する。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union

from qudas.annealing.output import QdAnnealingOutput
from qudas.core.contract import (
    ContractViolationError,
    make_annealing_output_contract,
    make_gate_output_contract,
)
from qudas.gate.output import QdGateOutput
from qudas.result.common import QdExperimentResult, ResourceInfo, TimingBreakdown


def bitstring_to_assignment(
    bitstring: str,
    variables: Sequence[str],
    *,
    bit_order: str = "little_endian",
) -> Dict[str, int]:
    """ビット列を `bit_order` に従って変数割り当て辞書へデコードする。

    - ``little_endian`` (Qiskit 標準): ``bitstring[-1]`` が ``variables[0]``
    - ``big_endian``: ``bitstring[0]`` が ``variables[0]``
    """
    cleaned = str(bitstring).replace(" ", "")
    if len(cleaned) != len(variables):
        raise ValueError(
            f"Bitstring length {len(cleaned)} does not match variables length {len(variables)}"
        )
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"Invalid binary bitstring: {bitstring!r}")

    if bit_order == "little_endian":
        ordered = cleaned[::-1]
    elif bit_order == "big_endian":
        ordered = cleaned
    else:
        raise ValueError(
            f"Unsupported bit_order={bit_order!r}; expected 'little_endian' or 'big_endian'"
        )
    return {str(var): int(ordered[idx]) for idx, var in enumerate(variables)}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            return obj
    return obj


def normalize_framework_output(
    framework_output: Union[QdGateOutput, QdAnnealingOutput],
    *,
    problem: Any = None,
    block_label: Optional[str] = None,
    variables: Optional[Sequence[str]] = None,
    bit_order: Optional[str] = None,
    algorithm: Optional[str] = None,
    elapsed_s: Optional[float] = None,
    parameters: Optional[Dict[str, Any]] = None,
    validate_contract: bool = True,
) -> QdExperimentResult:
    """Framework 出力 (`QdGateOutput` / `QdAnnealingOutput`) を
    共通 `QdExperimentResult` へ正規化する。
    """
    if isinstance(framework_output, QdGateOutput):
        results_map = framework_output.results or {}
        if not results_map:
            raise ContractViolationError(
                "QdGateOutput has empty results",
                violations=["empty results"],
                context="framework:gate_output",
            )
        lbl = block_label or next(iter(results_map))
        if lbl not in results_map:
            raise KeyError(f"Block label {lbl!r} not found in QdGateOutput")
        block_res = dict(results_map[lbl])
        eff_bit_order = bit_order or str(block_res.get("bit_order") or "little_endian")
        if validate_contract:
            make_gate_output_contract(bit_order=eff_bit_order).assert_valid(
                framework_output, context="framework:gate_output"
            )
            if (
                bit_order is not None
                and block_res.get("bit_order")
                and block_res["bit_order"] != bit_order
            ):
                raise ContractViolationError(
                    f"[framework:gate_output] Bit order mismatch: expected {bit_order!r}, "
                    f"got {block_res['bit_order']!r}",
                    violations=[
                        f"block {lbl!r} bit_order={block_res['bit_order']!r} != expected {bit_order!r}"
                    ],
                    context="framework:gate_output",
                )

        counts_raw = block_res.get("counts") or {}
        counts = {str(k): int(v) for k, v in counts_raw.items()}
        shots = block_res.get("shots")
        if shots is None and counts:
            shots = int(sum(counts.values()))

        var_list = (
            list(variables)
            if variables is not None
            else (
                list(getattr(problem, "variables", [])) if problem is not None else []
            )
        )
        raw_sol = block_res.get("solution")
        if raw_sol is None and counts:
            top_bits = max(counts.items(), key=lambda kv: kv[1])[0]
            cleaned_len = len(str(top_bits).replace(" ", ""))
            if not var_list:
                var_list = [f"x{i}" for i in range(cleaned_len)]
            raw_sol = bitstring_to_assignment(
                top_bits, var_list, bit_order=eff_bit_order
            )

        reeval = (
            problem.reevaluate(raw_sol)
            if (problem is not None and raw_sol is not None)
            else None
        )
        final_sol = _json_safe(reeval["solution"] if reeval else (raw_sol or {}))
        obj_val = (
            float(reeval["objective"])
            if reeval is not None
            else (
                float(block_res["expectation_value"])
                if block_res.get("expectation_value") is not None
                else None
            )
        )
        feas = bool(reeval.get("feasible", True)) if reeval is not None else True

        n_qubits = (
            len(var_list)
            if var_list
            else (len(next(iter(counts)).replace(" ", "")) if counts else None)
        )
        prov: Dict[str, Any] = {
            "bit_order": eff_bit_order,
            "variable_order": var_list,
            "framework_type": "gate",
            "block_label": lbl,
        }
        if problem is not None:
            from qudas.algorithm.runners import _problem_provenance

            prov.update(_problem_provenance(problem))

        return QdExperimentResult(
            solution=final_sol,
            objective_value=obj_val,
            problem_objective=obj_val,
            feasibility=feas,
            sampling_distribution=counts or None,
            timing=TimingBreakdown(
                total_s=elapsed_s,
                qpu_s=block_res.get("qpu_s"),
            ),
            backend=block_res.get("device"),
            algorithm=algorithm,
            parameters=dict(parameters or {}),
            resources=ResourceInfo(
                num_qubits=n_qubits,
                shots=int(shots) if shots is not None else None,
                num_variables=len(var_list) if var_list else n_qubits,
            ),
            sense=(
                getattr(problem, "sense", "maximize")
                if problem is not None
                else "maximize"
            ),
            raw={"gate_output": _json_safe(framework_output.to_dict())},
            provenance=prov,
        )

    if isinstance(framework_output, QdAnnealingOutput):
        if validate_contract:
            make_annealing_output_contract().assert_valid(
                framework_output, context="framework:annealing_output"
            )
        results_map = framework_output.results or {}
        if not results_map:
            raise ContractViolationError(
                "QdAnnealingOutput has empty results",
                violations=["empty results"],
                context="framework:annealing_output",
            )
        lbl = block_label or next(iter(results_map))
        if lbl not in results_map:
            raise KeyError(f"Block label {lbl!r} not found in QdAnnealingOutput")
        block_res = dict(results_map[lbl])
        raw_sol = dict(block_res.get("solution") or {})
        energy = block_res.get("energy")
        num_reads = block_res.get("num_reads")
        if num_reads is None and isinstance(block_res.get("energies"), list):
            num_reads = len(block_res["energies"])

        var_list = (
            list(variables)
            if variables is not None
            else (
                list(getattr(problem, "variables", []))
                if problem is not None
                else sorted(str(k) for k in raw_sol)
            )
        )
        reeval = problem.reevaluate(raw_sol) if problem is not None else None
        final_sol = _json_safe(reeval["solution"] if reeval else raw_sol)
        obj_val = (
            float(reeval["objective"])
            if reeval is not None
            else (float(energy) if energy is not None else None)
        )
        feas = bool(reeval.get("feasible", True)) if reeval is not None else True

        prov = {
            "bit_order": str(block_res.get("bit_order") or "variable_keyed"),
            "variable_order": var_list,
            "constant_offset": (
                float(getattr(problem, "constant", 0.0)) if problem is not None else 0.0
            ),
            "framework_type": "annealing",
            "block_label": lbl,
        }
        if problem is not None:
            from qudas.algorithm.runners import _problem_provenance

            prov.update(_problem_provenance(problem))

        return QdExperimentResult(
            solution=final_sol,
            objective_value=obj_val,
            problem_objective=obj_val,
            minimized_energy=float(energy) if energy is not None else None,
            feasibility=feas,
            timing=TimingBreakdown(
                total_s=elapsed_s,
                anneal_s=elapsed_s,
            ),
            backend=block_res.get("device"),
            algorithm=algorithm,
            parameters=dict(parameters or {}),
            resources=ResourceInfo(
                num_variables=len(var_list),
                shots=int(num_reads) if num_reads is not None else None,
            ),
            sense=(
                getattr(problem, "sense", "minimize")
                if problem is not None
                else "minimize"
            ),
            raw={"annealing_output": _json_safe(framework_output.to_dict())},
            provenance=prov,
        )

    raise TypeError(
        f"Expected QdGateOutput or QdAnnealingOutput, got {type(framework_output).__name__}"
    )


__all__ = [
    "bitstring_to_assignment",
    "normalize_framework_output",
]
