"""Boolean 充足可能性・実行可能解探索 Application Adapter (`search.boolean_feasibility`) およびファサード。

対象例:
- CNF 充足割当の探索 (``oracle_spec={"kind": "cnf", ...}``)
- 基数・線形しきい値制約を満たす 0/1 割当の探索 (``kind="cardinality" | "linear_threshold"``)
- Boolean 式 AST・パリティ・真理値表で記述した実行可能性条件の探索

設計上の注意:
- 内部では共通 ``GroverSearchProblem`` + ``AmplitudeAmplification`` (``aa.grover``) + 共通 Pipeline を再利用する。
- oracle は宣言的 JSON 仕様 / 登録済み ID（Pipeline JSON 保存可）または実行時 Callable
  （インメモリ専用・JSON 保存は拒否）で与える。pickle / eval / exec は使用しない。
- ``oracle_synthesis="truth_table"`` (既定): 2^n 古典列挙で marked states を構築。量子優位性は主張しない。
- ``oracle_synthesis="reversible_cnf"``: CNF 構造から可逆 Oracle を合成（合成時の全列挙なし）。
- 解なし / 予算内未発見は ``found=False``。後者を不可能性の証明とは扱わない。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.algorithms.amplitude_amplification import AmplitudeAmplification
from qudas.algorithms.base import QdAlgorithm
from qudas.problem.grover import (
    MAX_GROVER_STATE_QUBITS,
    ORACLE_SYNTHESIS_REVERSIBLE_CNF,
    ORACLE_SYNTHESIS_TRUTH_TABLE,
    SUPPORTED_ORACLE_SYNTHESIS,
    GroverSearchProblem,
)
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    COMMON_EVALUATION_REQUIRED,
    ApplicationAdapter,
    ApplicationValidationError,
    build_common_evaluation,
    register_application_adapter,
)
from .boolean_oracle_spec import (
    BooleanOracleSpec,
    build_boolean_oracle_spec_from_app_input,
)
from .boolean_oracles import (
    assert_boolean_oracle_serializable_input,
    enumerate_marked_states,
    resolve_boolean_oracle,
)
from .classical_sat import classical_sat_baseline, compare_quantum_and_classical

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
                "boolean_oracle_spec": {"type": "object"},
                "oracle_synthesis": {
                    "type": "string",
                    "enum": list(SUPPORTED_ORACLE_SYNTHESIS),
                },
                "constraints": {"type": "array"},
                "variable_order": {"type": "array", "items": {"type": "string"}},
                "marked_count": {"type": ["integer", "null"]},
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
                "num_marked": {"type": ["integer", "null"]},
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
                "oracle_synthesis": {"type": "string"},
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

    def _oracle_synthesis(self, app_input: Dict[str, Any]) -> str:
        raw = app_input.get("oracle_synthesis", ORACLE_SYNTHESIS_TRUTH_TABLE)
        synth = str(raw or ORACLE_SYNTHESIS_TRUTH_TABLE).strip().lower()
        if synth not in SUPPORTED_ORACLE_SYNTHESIS:
            raise ApplicationValidationError(
                f"oracle_synthesis must be one of {SUPPORTED_ORACLE_SYNTHESIS}, got {synth!r}",
                violations=[f"invalid oracle_synthesis={synth!r}"],
            )
        return synth

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        n = app_input.get("num_variables")
        if isinstance(n, bool) or not isinstance(n, int):
            return ["num_variables must be int"]
        if n < 1 or n > MAX_GROVER_STATE_QUBITS:
            errors.append(
                f"num_variables must be in [1, {MAX_GROVER_STATE_QUBITS}], got {n}"
            )
            return errors
        names = self._variable_names(app_input)
        if len(names) != n:
            errors.append(
                f"variable_names length ({len(names)}) != num_variables ({n})"
            )
        if len(set(names)) != len(names):
            errors.append("variable_names must be unique")
        if (
            app_input.get("oracle_params") is not None
            and app_input.get("oracle_id") is None
        ):
            errors.append("'oracle_params' requires 'oracle_id'")
        try:
            synth = (
                str(app_input.get("oracle_synthesis", ORACLE_SYNTHESIS_TRUTH_TABLE))
                .strip()
                .lower()
            )
            if synth not in SUPPORTED_ORACLE_SYNTHESIS:
                errors.append(
                    f"oracle_synthesis must be one of {SUPPORTED_ORACLE_SYNTHESIS}, got {synth!r}"
                )
                return errors
            if synth == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
                build_boolean_oracle_spec_from_app_input(app_input)
            else:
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
            errors.append(
                "found=True requires is_feasible=True (classical oracle verification)"
            )
        if app_output.get("found") and app_output.get("assignment") is None:
            errors.append("found=True requires a non-null assignment")
        if app_output.get("quantum_advantage_claimed"):
            errors.append("quantum_advantage_claimed must be False")
        return errors

    # ---- 変換 -------------------------------------------------------------
    def _build_problem(self, app_input: Dict[str, Any]) -> GroverSearchProblem:  # type: ignore[override]
        n = int(app_input["num_variables"])
        names = self._variable_names(app_input)
        synth = self._oracle_synthesis(app_input)

        if synth == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
            try:
                bos: BooleanOracleSpec = build_boolean_oracle_spec_from_app_input(
                    app_input
                )
                bos.assert_valid()
                bos.estimate_resources()
            except Exception as exc:  # noqa: BLE001
                raise ApplicationValidationError(
                    f"Invalid BooleanOracleSpec for {self.adapter_id!r}: {exc}",
                    violations=[str(exc)],
                    context=f"application:{self.adapter_id}:boolean_oracle_spec",
                ) from exc
            marked_count = app_input.get("marked_count")
            synthesis_strategy = (
                str(
                    app_input.get("synthesis_strategy")
                    or (bos.compilation_options or {}).get("synthesis_strategy")
                    or "standard"
                )
                .strip()
                .lower()
            )
            resource_budget = app_input.get("resource_budget")
            if resource_budget is None:
                resource_budget = (bos.compilation_options or {}).get("resource_budget")
            from .oracle_resource import estimate_layout_for_strategy

            layout = estimate_layout_for_strategy(bos, synthesis_strategy)
            oracle_construction = {
                "method": "reversible_cnf_structural",
                "num_classical_oracle_evaluations": 0,
                "num_marked": int(marked_count) if marked_count is not None else None,
                "marked_count_known": marked_count is not None,
                "num_clauses": bos.num_clauses,
                "num_literals": bos.num_literals,
                "ancilla_qubits": layout["num_ancilla"],
                "synthesis_strategy": synthesis_strategy,
                "resource_estimate": dict(bos.resource_requirements),
                "note": (
                    "Oracle circuit is synthesized from CNF structure without enumerating "
                    "all 2^n assignments. Query complexity is distinct from gate complexity."
                ),
            }
            oracle_prov = {
                "mode": "boolean_oracle_spec",
                "serializable": True,
                "oracle_id": None,
                "spec_kind": "cnf",
                "persistence_policy": "boolean_oracle_spec_json",
                "oracle_synthesis": ORACLE_SYNTHESIS_REVERSIBLE_CNF,
                "synthesis_strategy": synthesis_strategy,
            }
            return GroverSearchProblem(
                num_state_qubits=n,
                marked_states=[],
                variable_names=list(bos.variable_order),
                name=str(app_input.get("name", "boolean_feasibility_search")),
                metadata={
                    "application_id": self.adapter_id,
                    "oracle_provenance": dict(oracle_prov),
                    "oracle_construction": oracle_construction,
                    "marked_count_known": marked_count is not None,
                    "marked_count": marked_count,
                    "synthesis_strategy": synthesis_strategy,
                    "resource_budget": (
                        dict(resource_budget)
                        if isinstance(resource_budget, dict)
                        else None
                    ),
                },
                oracle_synthesis=ORACLE_SYNTHESIS_REVERSIBLE_CNF,
                boolean_oracle_spec=bos,
                feasibility_predicate=bos.evaluate,
                marked_count=int(marked_count) if marked_count is not None else None,
                synthesis_strategy=synthesis_strategy,
                resource_budget=(
                    dict(resource_budget) if isinstance(resource_budget, dict) else None
                ),
            )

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
            oracle_synthesis=ORACLE_SYNTHESIS_TRUTH_TABLE,
            feasibility_predicate=predicate,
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
        candidate_bits = (
            list(sol["candidate_bits"])
            if sol.get("candidate_bits") is not None
            else None
        )
        # 古典 oracle による最終検証（Grover の測定結果は常に再検証する）
        found = bool(cand_state is not None and problem.is_marked(int(cand_state)))
        assignment = (
            {nm: int(b) for nm, b in zip(names, candidate_bits)}
            if found and candidate_bits is not None
            else None
        )
        if problem.marked_states:
            sample = [
                {nm: int((s >> j) & 1) for j, nm in enumerate(names)}
                for s in sorted(set(problem.marked_states))[:_MAX_LISTED_ASSIGNMENTS]
            ]
        else:
            sample = [assignment] if assignment is not None else []
        oracle_prov = dict(problem.metadata.get("oracle_provenance") or {})
        oracle_construction = dict(problem.metadata.get("oracle_construction") or {})
        synth = str(getattr(problem, "oracle_synthesis", ORACLE_SYNTHESIS_TRUTH_TABLE))

        if synth == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
            notes = [
                "Oracle was synthesized structurally from CNF without 2^n enumeration during construction.",
                "Grover candidate is always re-verified by the classical CNF evaluator (is_feasible).",
                "Oracle query complexity is reported separately from per-call gate/circuit resources.",
            ]
        else:
            notes = [
                "Oracle was built by classical exhaustive enumeration; no quantum advantage is claimed.",
                "Grover candidate is always re-verified by the classical oracle (is_feasible).",
            ]
        if getattr(problem, "marked_count_known", True) and problem.num_marked == 0:
            notes.append(
                "M=0: no feasible assignment exists; Grover cannot prove unsatisfiability."
            )
        elif (
            getattr(problem, "marked_count_known", True)
            and problem.num_marked == problem.num_states
        ):
            notes.append("M=N: every assignment is feasible (trivial search).")
        if sol.get("outcome") == "not_found_within_budget":
            notes.append(
                "Not found within budget does not prove unsatisfiability "
                "(does_not_prove_unsatisfiability=True)."
            )

        cost_breakdown = {
            "num_qubits": result.resources.num_qubits,
            "num_ancilla_qubits": getattr(problem, "num_ancilla", 0),
            "total_shots": result.resources.shots,
            "grover_iterations": extra_res.get("grover_iterations"),
            "oracle_applications_per_circuit": extra_res.get(
                "oracle_applications_per_circuit"
            ),
            "total_oracle_applications": extra_res.get("total_oracle_applications"),
            "max_circuit_depth": result.resources.circuit_depth,
            "max_gate_count": result.resources.gate_count,
            "state_prep_gate_count": cost_info.get(
                "state_prep_gate_count", extra_res.get("state_prep_gate_count")
            ),
            "state_prep_depth": cost_info.get(
                "state_prep_depth", extra_res.get("state_prep_depth")
            ),
            "oracle_gate_count": cost_info.get(
                "oracle_gate_count", extra_res.get("oracle_gate_count")
            ),
            "oracle_depth": cost_info.get(
                "oracle_depth", extra_res.get("oracle_depth")
            ),
            "grover_operator_gate_count": extra_res.get("grover_operator_gate_count"),
            "grover_operator_depth": extra_res.get("grover_operator_depth"),
            "decomposition_sdk": cost_info.get("decomposition_sdk"),
            "gate_basis": cost_info.get("gate_basis"),
            "oracle_synthesis": synth,
            "classical_oracle_evaluations_for_construction": oracle_construction.get(
                "num_classical_oracle_evaluations"
            ),
            "oracle_build_time_s": cost_info.get("oracle_build_time_s"),
            "multi_controlled_gate_count": cost_info.get("multi_controlled_gate_count"),
        }
        num_marked_out: Any
        if getattr(problem, "marked_count_known", True):
            num_marked_out = problem.num_marked
        else:
            num_marked_out = None
        return {
            "name": problem.name,
            "num_variables": problem.num_state_qubits,
            "variable_names": names,
            "num_states": problem.num_states,
            "num_marked": num_marked_out,
            "found": found,
            "assignment": assignment,
            "assignment_bits": (
                list(candidate_bits) if found and candidate_bits is not None else None
            ),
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
                sol.get(
                    "does_not_prove_unsatisfiability",
                    (
                        True
                        if not getattr(problem, "marked_count_known", True)
                        else problem.num_marked == 0
                    ),
                )
            ),
            "probability_kind": str(sol.get("probability_kind", "")),
            "marked_assignments_sample": sample,
            "oracle_provenance": oracle_prov,
            "oracle_construction": oracle_construction,
            "oracle_synthesis": synth,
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

    Examples
    --------
    古典 Baseline のみ（コア依存で実行可能）:

    >>> from qudas.applications import BooleanFeasibilitySearch
    >>> app = BooleanFeasibilitySearch(
    ...     num_variables=3,
    ...     oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
    ... )
    >>> classical = app.solve_classical(method="brute_force")
    >>> classical["found"], classical["assignment"]
    (True, {'x0': 0, 'x1': 1, 'x2': 0})

    量子経路（Gate SDK が必要）:

    >>> out = app.solve(backend="pennylane", execution_mode="exact", seed=42)  # doctest: +SKIP
    >>> out["found"], out["assignment"]  # doctest: +SKIP
    (True, {'x0': 0, 'x1': 1, 'x2': 0})
    """

    def __init__(
        self,
        num_variables: Optional[int] = None,
        *,
        variable_names: Optional[Sequence[str]] = None,
        items: Optional[Sequence[str]] = None,
        oracle_spec: Optional[Dict[str, Any]] = None,
        oracle_id: Optional[str] = None,
        oracle_params: Optional[Dict[str, Any]] = None,
        oracle: Optional[Any] = None,
        boolean_oracle_spec: Optional[Dict[str, Any]] = None,
        oracle_synthesis: str = ORACLE_SYNTHESIS_TRUTH_TABLE,
        constraints: Optional[Sequence[Dict[str, Any]]] = None,
        variable_order: Optional[Sequence[str]] = None,
        marked_count: Optional[int] = None,
        clauses: Optional[Sequence[Sequence[int]]] = None,
        classical_baseline: Union[bool, str] = False,
        synthesis_strategy: Optional[str] = None,
        resource_budget: Optional[Dict[str, Any]] = None,
        cardinality_synthesis: Optional[str] = None,
        comparator_strategy: Optional[str] = None,
        name: str = "boolean_feasibility_search",
    ) -> None:
        self.adapter = BooleanFeasibilitySearchAdapter()
        # 業務 DSL: items + constraints → BooleanOracleSpec（CNF 手書き不要）
        if (
            items is not None
            and boolean_oracle_spec is None
            and oracle_spec is None
            and oracle_id is None
        ):
            from .business_constraints import business_input_to_app_input

            biz = business_input_to_app_input(
                {
                    "items": items,
                    "constraints": constraints or [],
                    "clauses": clauses,
                    "name": name,
                    "oracle_synthesis": (
                        oracle_synthesis
                        if oracle_synthesis != ORACLE_SYNTHESIS_TRUTH_TABLE
                        else ORACLE_SYNTHESIS_REVERSIBLE_CNF
                    ),
                    "synthesis_strategy": synthesis_strategy,
                    "resource_budget": resource_budget,
                    "cardinality_synthesis": cardinality_synthesis,
                    "comparator_strategy": comparator_strategy,
                    "marked_count": marked_count,
                    "classical_baseline": classical_baseline,
                }
            )
            self.app_input = biz
            self.adapter.assert_valid_input(self.app_input)
            return

        if num_variables is None:
            names = variable_names if variable_names is not None else items
            if names is None:
                raise ApplicationValidationError(
                    "Provide 'num_variables', 'variable_names', or 'items'",
                    violations=["missing num_variables / variable_names / items"],
                )
            num_variables = len(names)
            if variable_names is None:
                variable_names = list(names)
        payload: Dict[str, Any] = {
            "name": str(name),
            "num_variables": num_variables,
            "oracle_synthesis": str(oracle_synthesis),
        }
        if synthesis_strategy is not None:
            payload["synthesis_strategy"] = str(synthesis_strategy)
        if resource_budget is not None:
            payload["resource_budget"] = dict(resource_budget)
        if cardinality_synthesis is not None:
            payload["cardinality_synthesis"] = str(cardinality_synthesis)
        if variable_names is not None:
            payload["variable_names"] = [str(v) for v in variable_names]
        if variable_order is not None:
            payload["variable_order"] = [str(v) for v in variable_order]
        if oracle_spec is not None:
            payload["oracle_spec"] = dict(oracle_spec)
        if oracle_id is not None:
            payload["oracle_id"] = str(oracle_id)
        if oracle_params is not None:
            payload["oracle_params"] = dict(oracle_params)
        if oracle is not None:
            payload["oracle"] = oracle
        if boolean_oracle_spec is not None:
            payload["boolean_oracle_spec"] = dict(boolean_oracle_spec)
        if constraints is not None:
            payload["constraints"] = [dict(c) for c in constraints]
        if clauses is not None:
            payload["clauses"] = [list(c) for c in clauses]
        if marked_count is not None:
            payload["marked_count"] = int(marked_count)
        if classical_baseline:
            payload["classical_baseline"] = (
                True if classical_baseline is True else str(classical_baseline)
            )
        self.app_input: Dict[str, Any] = payload
        self.adapter.assert_valid_input(self.app_input)

    @classmethod
    def from_business(cls, data: Dict[str, Any]) -> "BooleanFeasibilitySearch":
        """業務制約 dict（items / constraints）から Application を構築する。"""
        from .business_constraints import business_input_to_app_input

        payload = business_input_to_app_input(data)
        obj = cls.__new__(cls)
        obj.adapter = BooleanFeasibilitySearchAdapter()
        obj.app_input = payload
        obj.adapter.assert_valid_input(obj.app_input)
        return obj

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
            else (
                AmplitudeAmplification(**algorithm_params)
                if algorithm_params
                else "aa.grover"
            )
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
        algorithm: Union[QdAlgorithm, str, Dict[str, Any], None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """共通 3 階層 Pipeline (Application -> Problem -> Algorithm -> Application Output) で実行する。

        ``algorithm`` に業務制約 dict（``items`` / ``constraints``）を渡した場合は、
        一時的に Business DSL 入力へ切り替えて解く。

        Parameters
        ----------
        algorithm :
            ``AmplitudeAmplification`` / 文字列 ID / Business DSL dict / ``None``。
        **params :
            ``algorithm is None`` のとき ``AmplitudeAmplification(**params)`` に渡る
            （例: ``backend`` / ``execution_mode`` / ``seed`` / ``solution_count``）。
            Algorithm を明示した場合は ``adapter.execute(..., **params)`` へ転送する。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``found`` / ``assignment`` / ``assignment_bits``
            - ``is_feasible`` / ``success_probability``
            - ``classical_comparison`` / ``cost_breakdown``
            - ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> from qudas.applications import BooleanFeasibilitySearch
        >>> app = BooleanFeasibilitySearch(
        ...     num_variables=3,
        ...     oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
        ... )
        >>> classical = app.solve_classical(method="brute_force")
        >>> classical["found"], classical["assignment"]
        (True, {'x0': 0, 'x1': 1, 'x2': 0})

        Gate SDK 経路（kwargs が Algorithm 構築に使われる）:

        >>> out = app.solve(  # doctest: +SKIP
        ...     backend="pennylane", execution_mode="exact", seed=42
        ... )
        >>> out["found"], out["assignment"]  # doctest: +SKIP
        (True, {'x0': 0, 'x1': 1, 'x2': 0})
        """
        if isinstance(algorithm, dict) and (
            "items" in algorithm
            or "constraints" in algorithm
            or "business_constraints" in algorithm
        ):
            return self.from_business(algorithm).solve(**params)
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = (
                AmplitudeAmplification(**params) if params else AmplitudeAmplification()
            )
            out = self.adapter.execute(self.app_input, algorithm=alg_obj)
        else:
            out = self.adapter.execute(self.app_input, algorithm=algorithm, **params)
        return self._attach_classical_baseline(out)

    def solve_classical(
        self,
        method: str = "auto",
    ) -> Dict[str, Any]:
        """同一制約を古典 Baseline のみで解く（量子回路は構築しない）。"""
        try:
            bos = build_boolean_oracle_spec_from_app_input(self.app_input)
        except Exception as exc:  # noqa: BLE001
            # CNF 以外の declarative oracle は predicate 全探索
            import time as _time

            n = int(self.app_input["num_variables"])
            predicate, _prov = resolve_boolean_oracle(self.app_input, n)
            names = self.adapter._variable_names(self.app_input)
            t0 = _time.perf_counter()
            sols = []
            for idx in range(1 << n):
                bits = [(idx >> j) & 1 for j in range(n)]
                if predicate(bits):
                    sols.append(bits)
            elapsed = _time.perf_counter() - t0
            found = bool(sols)
            return {
                "name": self.app_input.get("name"),
                "found": found,
                "is_feasible": found,
                "assignment": (
                    {nm: int(b) for nm, b in zip(names, sols[0])} if found else None
                ),
                "assignment_bits": list(sols[0]) if found else None,
                "classical_baseline": {
                    "method": "brute_force_predicate",
                    "found": found,
                    "satisfiable": found,
                    "num_solutions": len(sols),
                    "elapsed_s": elapsed,
                    "proves_unsatisfiability": not found,
                    "note": str(exc),
                },
                "oracle_synthesis": "classical_only",
                "quantum_advantage_claimed": False,
            }
        baseline = classical_sat_baseline(bos, method=method)
        return {
            "name": self.app_input.get("name"),
            "found": baseline["found"],
            "is_feasible": baseline["found"],
            "assignment": baseline.get("assignment"),
            "assignment_bits": baseline.get("assignment_bits"),
            "num_marked": baseline.get("num_solutions"),
            "classical_baseline": baseline,
            "oracle_synthesis": "classical_only",
            "quantum_advantage_claimed": False,
            "does_not_prove_unsatisfiability": not bool(
                baseline.get("proves_unsatisfiability")
            ),
            "boolean_oracle_spec": bos.to_dict(),
        }

    def _attach_classical_baseline(self, out: Dict[str, Any]) -> Dict[str, Any]:
        flag = self.app_input.get("classical_baseline")
        if not flag:
            return out
        method = "auto" if flag is True else str(flag)
        try:
            bos = build_boolean_oracle_spec_from_app_input(self.app_input)
        except Exception:
            return out
        classical = classical_sat_baseline(bos, method=method)
        out = dict(out)
        out["classical_baseline"] = classical
        out["quantum_classical_comparison"] = compare_quantum_and_classical(
            quantum_output=out, classical=classical
        )
        return out


__all__ = [
    "BooleanFeasibilitySearchAdapter",
    "BooleanFeasibilitySearch",
]
