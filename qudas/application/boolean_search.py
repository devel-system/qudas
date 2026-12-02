"""Boolean 充足可能性・実行可能解探索 Application Adapter (`search.boolean_feasibility`) およびファサード。

対象例:
- CNF 充足割当の探索 (``oracle_spec={"kind": "cnf", ...}``)
- 基数・線形しきい値制約を満たす 0/1 割当の探索 (``kind="cardinality" | "linear_threshold"``)
- Boolean 式 AST・パリティ・真理値表で記述した実行可能性条件の探索

設計上の注意:
- 内部では共通 ``GroverSearchProblem`` + ``AmplitudeAmplification`` (``aa.grover``) + 共通 Pipeline を再利用する。
- oracle は宣言的 JSON 仕様 / 登録済み ID（Pipeline JSON 保存可）または実行時 Callable
  （インメモリ専用・JSON 保存は拒否）で与える。pickle / eval / exec は使用しない。
- oracle 構築のために 2^n 通りを古典的に全探索するため、量子優位性は主張しない
  （出力の ``quantum_advantage_claimed`` は常に False）。
- 解なし (M = 0) は ``found=False`` として返却する。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.algorithms.amplitude_amplification import AmplitudeAmplification
from qudas.algorithms.base import QdAlgorithm
from qudas.problem.grover import MAX_GROVER_STATE_QUBITS, GroverSearchProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    COMMON_EVALUATION_REQUIRED,
    ApplicationAdapter,
    ApplicationValidationError,
    build_common_evaluation,
    register_application_adapter,
)
from .boolean_oracles import (
    assert_boolean_oracle_serializable_input,
    enumerate_marked_states,
    resolve_boolean_oracle,
)

_MAX_LISTED_ASSIGNMENTS = 16


@register_application_adapter("search.boolean_feasibility")
class BooleanFeasibilitySearchAdapter(ApplicationAdapter):
    """Boolean 条件を満たす 0/1 割当を Grover 探索 (振幅増幅) で探す Application Adapter。"""

    adapter_id: str = "search.boolean_feasibility"
    problem_id: str = "grover_search"
    schema_version: str = "1.0.0"
    category: str = "search"
    problem_data_kind: str = "grover_search_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "validate",
        "build_state_preparation_circuit",
        "marked_states",
    )
    default_algorithm: str = "aa.grover"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["num_variables"],
            "properties": {
                "name": {"type": "string"},
                "num_variables": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_GROVER_STATE_QUBITS,
                },
                "variable_names": {"type": "array", "items": {"type": "string"}},
                "oracle_spec": {"type": "object"},
                "oracle_id": {"type": "string"},
                "oracle_params": {"type": "object"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "name",
                "num_variables",
                "variable_names",
                "num_states",
                "num_marked",
                "found",
                "assignment",
                "assignment_bits",
                "is_feasible",
                "iterations",
                "success_probability",
                "theoretical_success_probability",
                "oracle_provenance",
                "oracle_construction",
                "classical_comparison",
                "cost_breakdown",
                "quantum_advantage_claimed",
                "notes",
                "evaluation",
            ],
            "properties": {
                "name": {"type": "string"},
                "num_variables": {"type": "integer"},
                "variable_names": {"type": "array"},
                "num_states": {"type": "integer"},
                "num_marked": {"type": "integer"},
                "found": {"type": "boolean"},
                "assignment": {"type": ["object", "null"]},
                "assignment_bits": {"type": ["array", "null"]},
                "candidate_bits": {"type": ["array", "null"]},
                "is_feasible": {"type": "boolean"},
                "iterations": {"type": ["integer", "null"]},
                "optimal_iterations": {"type": "integer"},
                "success_probability": {"type": "number"},
                "theoretical_success_probability": {"type": ["number", "null"]},
                "search_mode": {"type": "string"},
                "outcome": {"type": ["string", "null"]},
                "bbht": {"type": ["object", "null"]},
                "does_not_prove_unsatisfiability": {"type": "boolean"},
                "probability_kind": {"type": "string"},
                "marked_assignments_sample": {"type": "array"},
                "oracle_provenance": {"type": "object"},
                "oracle_construction": {"type": "object"},
                "classical_comparison": {"type": ["object", "null"]},
                "cost_breakdown": {"type": "object"},
                "quantum_advantage_claimed": {"type": "boolean"},
                "notes": {"type": "array"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    # ---- 入力検証 ---------------------------------------------------------
    def _variable_names(self, app_input: Dict[str, Any]) -> List[str]:
        n = int(app_input["num_variables"])
        raw = app_input.get("variable_names")
        return [str(v) for v in raw] if raw is not None else [f"x{i}" for i in range(n)]

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        n = app_input.get("num_variables")
        if isinstance(n, bool) or not isinstance(n, int):
            return ["num_variables must be int"]
        if n < 1 or n > MAX_GROVER_STATE_QUBITS:
            errors.append(f"num_variables must be in [1, {MAX_GROVER_STATE_QUBITS}], got {n}")
            return errors
        names = self._variable_names(app_input)
        if len(names) != n:
            errors.append(f"variable_names length ({len(names)}) != num_variables ({n})")
        if len(set(names)) != len(names):
            errors.append("variable_names must be unique")
        if app_input.get("oracle_params") is not None and app_input.get("oracle_id") is None:
            errors.append("'oracle_params' requires 'oracle_id'")
        try:
            resolve_boolean_oracle(app_input, n)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
        return errors

    def _validate_business_output(
        self,
        app_output: Dict[str, Any],
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[Any] = None,
    ) -> List[str]:
        errors: List[str] = []
        if app_output.get("found") and not app_output.get("is_feasible"):
            errors.append("found=True requires is_feasible=True (classical oracle verification)")
        if app_output.get("found") and app_output.get("assignment") is None:
            errors.append("found=True requires a non-null assignment")
        if app_output.get("quantum_advantage_claimed"):
            errors.append("quantum_advantage_claimed must be False")
        return errors

    # ---- 変換 -------------------------------------------------------------
    def _build_problem(self, app_input: Dict[str, Any]) -> GroverSearchProblem:  # type: ignore[override]
        n = int(app_input["num_variables"])
        names = self._variable_names(app_input)
        predicate, oracle_prov = resolve_boolean_oracle(app_input, n)
        try:
            marked = enumerate_marked_states(predicate, n)
        except ValueError as exc:
            raise ApplicationValidationError(
                f"Invalid oracle for {self.adapter_id!r}: {exc}",
                violations=[str(exc)],
                context=f"application:{self.adapter_id}:oracle",
            ) from exc
        oracle_construction = {
            "method": "classical_exhaustive_enumeration",
            "num_classical_oracle_evaluations": 1 << n,
            "num_marked": len(marked),
            "note": (
                "The marked-state list was built by evaluating all 2^n assignments classically; "
                "the Grover circuit therefore does not demonstrate a quantum advantage."
            ),
        }
        return GroverSearchProblem(
            num_state_qubits=n,
            marked_states=marked,
            variable_names=names,
            name=str(app_input.get("name", "boolean_feasibility_search")),
            metadata={
                "application_id": self.adapter_id,
                "oracle_provenance": dict(oracle_prov),
                "oracle_construction": oracle_construction,
            },
        )

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: GroverSearchProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        raw = result.raw or {}
        extra_res = result.resources.extra or {}
        cost_info = dict(raw.get("cost_info") or {})
        names = list(problem.variable_names)

        cand_state = sol.get("candidate_state")
        candidate_bits = list(sol["candidate_bits"]) if sol.get("candidate_bits") is not None else None
        # 古典 oracle による最終検証（Grover の測定結果は常に再検証する）
        found = bool(cand_state is not None and problem.is_marked(int(cand_state)))
        assignment = (
            {nm: int(b) for nm, b in zip(names, candidate_bits)}
            if found and candidate_bits is not None
            else None
        )
        sample = [
            {nm: int((s >> j) & 1) for j, nm in enumerate(names)}
            for s in sorted(set(problem.marked_states))[:_MAX_LISTED_ASSIGNMENTS]
        ]
        oracle_prov = dict(problem.metadata.get("oracle_provenance") or {})
        oracle_construction = dict(problem.metadata.get("oracle_construction") or {})

        notes = [
            "Oracle was built by classical exhaustive enumeration; no quantum advantage is claimed.",
            "Grover candidate is always re-verified by the classical oracle (is_feasible).",
        ]
        if problem.num_marked == 0:
            notes.append("M=0: no feasible assignment exists; Grover cannot prove unsatisfiability.")
        elif problem.num_marked == problem.num_states:
            notes.append("M=N: every assignment is feasible (trivial search).")

        cost_breakdown = {
            "num_qubits": result.resources.num_qubits,
            "total_shots": result.resources.shots,
            "grover_iterations": extra_res.get("grover_iterations"),
            "oracle_applications_per_circuit": extra_res.get("oracle_applications_per_circuit"),
            "total_oracle_applications": extra_res.get("total_oracle_applications"),
            "max_circuit_depth": result.resources.circuit_depth,
            "max_gate_count": result.resources.gate_count,
            "state_prep_gate_count": cost_info.get("state_prep_gate_count", extra_res.get("state_prep_gate_count")),
            "state_prep_depth": cost_info.get("state_prep_depth", extra_res.get("state_prep_depth")),
            "oracle_gate_count": cost_info.get("oracle_gate_count", extra_res.get("oracle_gate_count")),
            "oracle_depth": cost_info.get("oracle_depth", extra_res.get("oracle_depth")),
            "grover_operator_gate_count": extra_res.get("grover_operator_gate_count"),
            "grover_operator_depth": extra_res.get("grover_operator_depth"),
            "decomposition_sdk": cost_info.get("decomposition_sdk"),
            "gate_basis": cost_info.get("gate_basis"),
            "classical_oracle_evaluations_for_construction": oracle_construction.get(
                "num_classical_oracle_evaluations"
            ),
        }
        return {
            "name": problem.name,
            "num_variables": problem.num_state_qubits,
            "variable_names": names,
            "num_states": problem.num_states,
            "num_marked": problem.num_marked,
            "found": found,
            "assignment": assignment,
            "assignment_bits": list(candidate_bits) if found and candidate_bits is not None else None,
            "candidate_bits": candidate_bits,
            "is_feasible": found,
            "iterations": (
                None if sol.get("iterations") is None else int(sol.get("iterations", 0))
            ),
            "optimal_iterations": int(sol.get("optimal_iterations", 0)),
            "success_probability": float(sol.get("success_probability", 0.0)),
            "theoretical_success_probability": (
                None
                if sol.get("theoretical_success_probability") is None
                else float(sol.get("theoretical_success_probability"))
            ),
            "search_mode": sol.get("search_mode", "known"),
            "outcome": sol.get("outcome"),
            "bbht": sol.get("bbht"),
            "does_not_prove_unsatisfiability": bool(
                sol.get("does_not_prove_unsatisfiability", problem.num_marked == 0)
            ),
            "probability_kind": str(sol.get("probability_kind", "")),
            "marked_assignments_sample": sample,
            "oracle_provenance": oracle_prov,
            "oracle_construction": oracle_construction,
            "classical_comparison": raw.get("classical_comparison"),
            "cost_breakdown": cost_breakdown,
            "quantum_advantage_claimed": False,
            "notes": notes,
            "evaluation": build_common_evaluation(result),
        }


class BooleanFeasibilitySearch:
    """Boolean 実行可能性条件から開始できる高レベル Application クラス。

    内部では ``BooleanFeasibilitySearchAdapter`` と共通 ``AmplitudeAmplification`` /
    ``QdPipelineModel`` を再利用し、独立した実行基盤を持たない。
    """

    def __init__(
        self,
        num_variables: Optional[int] = None,
        *,
        variable_names: Optional[Sequence[str]] = None,
        oracle_spec: Optional[Dict[str, Any]] = None,
        oracle_id: Optional[str] = None,
        oracle_params: Optional[Dict[str, Any]] = None,
        oracle: Optional[Any] = None,
        name: str = "boolean_feasibility_search",
    ) -> None:
        self.adapter = BooleanFeasibilitySearchAdapter()
        if num_variables is None:
            if variable_names is None:
                raise ApplicationValidationError(
                    "Provide 'num_variables' or 'variable_names'",
                    violations=["missing num_variables / variable_names"],
                )
            num_variables = len(variable_names)
        payload: Dict[str, Any] = {"name": str(name), "num_variables": num_variables}
        if variable_names is not None:
            payload["variable_names"] = [str(v) for v in variable_names]
        if oracle_spec is not None:
            payload["oracle_spec"] = dict(oracle_spec)
        if oracle_id is not None:
            payload["oracle_id"] = str(oracle_id)
        if oracle_params is not None:
            payload["oracle_params"] = dict(oracle_params)
        if oracle is not None:
            payload["oracle"] = oracle
        self.app_input: Dict[str, Any] = payload
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> GroverSearchProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        try:
            assert_boolean_oracle_serializable_input(self.app_input)
        except Exception as exc:  # noqa: BLE001
            raise ApplicationValidationError(str(exc), violations=[str(exc)]) from exc

        eff_alg = (
            algorithm
            if algorithm is not None
            else AmplitudeAmplification(**algorithm_params)
            if algorithm_params
            else "aa.grover"
        )
        pm = self.adapter.build_pipeline_model(eff_alg)
        req_oids: List[str] = []
        if self.app_input.get("oracle_id") is not None:
            req_oids.append(str(self.app_input["oracle_id"]))
        pm.execution_requirements["required_oracle_ids"] = req_oids
        pm.execution_requirements["oracle_serializable"] = True
        return pm

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """共通 3 階層 Pipeline (Application -> Problem -> Algorithm -> Application Output) で実行する。"""
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = (
                AmplitudeAmplification(**params) if params else AmplitudeAmplification()
            )
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)


__all__ = [
    "BooleanFeasibilitySearchAdapter",
    "BooleanFeasibilitySearch",
]
