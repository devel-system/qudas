"""Application I/O 層: Knapsack リソース配分 Adapter。

既存の ``KnapsackProblem`` と共通 ``ApplicationAdapter`` 契約を再利用し、
Application 層（items / capacity / business constraints / selected_items）と
Algorithm 層（KnapsackProblem / QdExperimentResult）を分離する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from qudas.problem.knapsack import KnapsackProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    ApplicationAdapter,
    build_common_evaluation,
    register_application_adapter,
)


def _item_name(item: Dict[str, Any]) -> str:
    if "name" in item:
        return str(item["name"])
    if "id" in item:
        return str(item["id"])
    raise KeyError("item must contain 'name' or 'id'")


@register_application_adapter("knapsack.resource_allocation")
class KnapsackResourceAllocationAdapter(ApplicationAdapter):
    """0-1 Knapsack によるリソース配分・案件選択アプリケーション Adapter。

    Parameters
    ----------
    constraint_mode : str, default="post_hoc"
        ``capacity`` 制約は常に ``KnapsackProblem`` 内で強制される。
        追加業務制約 (``min_total_value``, ``max_items``, ``required_items``,
        ``excluded_items``) の扱いを選択する:

        - ``"post_hoc"``: 解取得後に追加業務制約を検査・報告する。
        - ``"constrained"``: 追加業務制約を問題モデル・探索へ組み込む。

    Examples
    --------
    >>> from qudas.application import KnapsackResourceAllocationAdapter
    >>> adapter = KnapsackResourceAllocationAdapter()
    >>> app_input = {
    ...     "items": [
    ...         {"id": "i1", "weight": 2, "value": 3},
    ...         {"id": "i2", "weight": 3, "value": 4},
    ...         {"id": "i3", "weight": 4, "value": 5},
    ...     ],
    ...     "capacity": 5,
    ... }
    >>> out = adapter.execute(app_input, "classical.exact")
    >>> sorted(out["selected_items"]), out["total_value"]
    (['i1', 'i2'], 7.0)
    """

    adapter_id = "knapsack.resource_allocation"
    problem_id = "knapsack"
    schema_version = "1.0.0"

    def __init__(self, *, constraint_mode: str = "post_hoc") -> None:
        if constraint_mode not in ("post_hoc", "constrained"):
            raise ValueError(
                f"constraint_mode must be 'post_hoc' or 'constrained', got {constraint_mode!r}"
            )
        self.constraint_mode = constraint_mode

    def get_adapter_parameters(self) -> Dict[str, Any]:
        return {"constraint_mode": self.constraint_mode}

    def execute(
        self,
        app_input: Dict[str, Any],
        algorithm: Union[str, Any] = "classical.exact",
        *,
        constraint_mode: Optional[str] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """アイテムと容量から資源割当を解く。

        ``constraint_mode`` は呼び出し単位で上書きでき、残り ``**params`` は Algorithm へ転送する。

        Returns
        -------
        dict
            ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``selected_items`` / ``assignment``
            - ``total_value`` / ``total_weight`` / ``capacity_remaining``
            - ``feasibility`` / ``constraint_checks``
            - ``evaluation`` … 再評価・algorithm / backend / timing など

            完全な必須キー一覧は ``self.output_schema``。

        Examples
        --------
        >>> from qudas.application import KnapsackResourceAllocationAdapter
        >>> adapter = KnapsackResourceAllocationAdapter()
        >>> app_input = {
        ...     "items": [
        ...         {"id": "i1", "weight": 2, "value": 3},
        ...         {"id": "i2", "weight": 3, "value": 4},
        ...     ],
        ...     "capacity": 5,
        ... }
        >>> out = adapter.execute(app_input, "classical.exact")
        >>> out["total_value"], sorted(out["selected_items"])
        (7.0, ['i1', 'i2'])
        """
        if constraint_mode is not None and constraint_mode != self.constraint_mode:
            tmp = KnapsackResourceAllocationAdapter(constraint_mode=constraint_mode)
            return tmp.execute(app_input, algorithm, **params)
        return super().execute(app_input, algorithm, **params)

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["items", "capacity"],
            "properties": {
                "items": {"type": "array", "minItems": 1},
                "capacity": {"type": "number", "minimum": 0},
                "constraints": {
                    "type": "object",
                    "properties": {
                        "min_total_value": {"type": "number"},
                        "max_items": {"type": "integer", "minimum": 0},
                        "required_items": {"type": "array"},
                        "excluded_items": {"type": "array"},
                    },
                },
                "metadata": {"type": "object"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "adapter_id",
                "schema_version",
                "selected_items",
                "assignment",
                "total_value",
                "total_weight",
                "capacity_remaining",
                "feasibility",
                "constraint_checks",
                "evaluation",
            ],
            "properties": {
                "adapter_id": {"type": "string"},
                "schema_version": {"type": "string"},
                "selected_items": {"type": "array"},
                "assignment": {"type": "object"},
                "total_value": {"type": "number"},
                "total_weight": {"type": "number"},
                "capacity_remaining": {"type": "number"},
                "feasibility": {"type": "boolean"},
                "constraint_checks": {
                    "type": "object",
                    "required": ["feasible", "checks", "violations"],
                },
                "evaluation": {
                    "type": "object",
                    "required": [
                        "reported_objective",
                        "reevaluated_total_value",
                        "independent_total_value",
                        "objective_consistent",
                        "algorithm",
                        "backend",
                        "timing",
                        "resources",
                    ],
                    "properties": {
                        "reported_objective": {"type": "number"},
                        "reevaluated_total_value": {"type": "number"},
                        "independent_total_value": {"type": "number"},
                        "independent_total_weight": {"type": "number"},
                        "objective_consistent": {"type": "boolean"},
                        "is_valid_constrained_solution": {"type": "boolean"},
                        "constrained_optimal_certified": {"type": "boolean"},
                        **COMMON_EVALUATION_PROPERTIES,
                    },
                },
            },
        }

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        items = app_input.get("items") or []
        names: List[str] = []
        seen: set = set()
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"items[{idx}] must be an object")
                continue
            if "name" not in item and "id" not in item:
                errors.append(f"items[{idx}] must have 'name' or 'id'")
                continue
            name = _item_name(item)
            if not name:
                errors.append(f"items[{idx}] name/id must be non-empty")
            if name in seen:
                errors.append(f"Duplicate item identifier: {name!r}")
            seen.add(name)
            names.append(name)

            for field in ("value", "weight"):
                if (
                    field not in item
                    or isinstance(item[field], bool)
                    or not isinstance(item[field], (int, float))
                ):
                    errors.append(f"items[{idx}].{field} must be a number")
                else:
                    val = float(item[field])
                    if not math.isfinite(val):
                        errors.append(f"items[{idx}].{field} must be finite")
                    elif field == "weight" and val < 0:
                        errors.append(f"items[{idx}].weight must be >= 0")

        cap = app_input.get("capacity")
        if (
            isinstance(cap, bool)
            or not isinstance(cap, (int, float))
            or not math.isfinite(float(cap))
        ):
            errors.append("capacity must be a finite number")
        elif float(cap) < 0:
            errors.append("capacity must be >= 0")
        elif abs(float(cap) - round(float(cap))) > 1e-9:
            errors.append("capacity must be an integer for slack-bit QUBO encoding")

        cons = app_input.get("constraints") or {}
        if not isinstance(cons, dict):
            errors.append("constraints must be a dict")
            return errors

        req_items = cons.get("required_items") or []
        exc_items = cons.get("excluded_items") or []
        for nm in req_items:
            if str(nm) not in seen:
                errors.append(
                    f"constraints.required_items references unknown item {nm!r}"
                )
        for nm in exc_items:
            if str(nm) not in seen:
                errors.append(
                    f"constraints.excluded_items references unknown item {nm!r}"
                )
        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> KnapsackProblem:
        items = list(app_input["items"])
        names = [_item_name(item) for item in items]
        name_to_idx = {nm: idx for idx, nm in enumerate(names)}
        values = [float(item["value"]) for item in items]
        weights = [float(item["weight"]) for item in items]
        capacity = float(app_input["capacity"])
        constraints = dict(app_input.get("constraints") or {})
        enforce = self.constraint_mode == "constrained"

        biz: Dict[str, Any] = {}
        if enforce and constraints:
            if constraints.get("required_items"):
                biz["required_indices"] = [
                    name_to_idx[str(nm)] for nm in constraints["required_items"]
                ]
            if constraints.get("excluded_items"):
                biz["excluded_indices"] = [
                    name_to_idx[str(nm)] for nm in constraints["excluded_items"]
                ]
            if constraints.get("max_items") is not None:
                biz["max_items"] = int(constraints["max_items"])
            if constraints.get("min_total_value") is not None:
                biz["min_total_value"] = float(constraints["min_total_value"])

        problem = KnapsackProblem(
            values=values,
            weights=weights,
            capacity=capacity,
            business_constraints=biz if enforce else None,
            enforce_constraints=enforce,
        )
        problem.metadata = {
            **dict(problem.metadata or {}),
            **dict(app_input.get("metadata") or {}),
            "application": {
                "adapter_id": self.adapter_id,
                "item_names": names,
                "constraints": constraints,
                "constraint_mode": self.constraint_mode,
                "constraint_enforcement": (
                    "in_problem_constraints"
                    if enforce
                    else (
                        "capacity_in_problem_business_post_hoc"
                        if constraints
                        else "capacity_only_in_problem"
                    )
                ),
            },
        }
        return problem

    @staticmethod
    def analyze_problem_feasibility(
        items: List[Dict[str, Any]],
        capacity: float,
        constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        conflicts: List[str] = []
        names = [_item_name(it) for it in items]
        name_to_idx = {nm: idx for idx, nm in enumerate(names)}
        values = [float(it["value"]) for it in items]
        weights = [float(it["weight"]) for it in items]

        req_set = {
            str(x)
            for x in (constraints.get("required_items") or [])
            if str(x) in name_to_idx
        }
        exc_set = {
            str(x)
            for x in (constraints.get("excluded_items") or [])
            if str(x) in name_to_idx
        }
        both = req_set & exc_set
        if both:
            conflicts.append(
                f"items cannot be both required and excluded: {sorted(both)}"
            )

        req_weight = sum(weights[name_to_idx[nm]] for nm in req_set)
        if req_weight > float(capacity) + 1e-9:
            conflicts.append(
                f"required_items weight ({req_weight}) exceeds capacity ({float(capacity)})"
            )

        max_items = constraints.get("max_items")
        if max_items is not None and len(req_set) > int(max_items):
            conflicts.append(
                f"number of required_items ({len(req_set)}) exceeds max_items ({int(max_items)})"
            )

        min_val = constraints.get("min_total_value")
        if min_val is not None:
            ub_val = sum(
                values[i]
                for i, nm in enumerate(names)
                if nm not in exc_set and (values[i] > 0 or nm in req_set)
            )
            if max_items is not None:
                req_sum = sum(values[name_to_idx[nm]] for nm in req_set)
                rem_slots = max(0, int(max_items) - len(req_set))
                cand_pos = sorted(
                    (
                        values[i]
                        for i, nm in enumerate(names)
                        if nm not in exc_set and nm not in req_set and values[i] > 0
                    ),
                    reverse=True,
                )
                ub_val = min(ub_val, req_sum + sum(cand_pos[:rem_slots]))
            if ub_val < float(min_val) - 1e-9:
                conflicts.append(
                    f"min_total_value ({float(min_val)}) exceeds upper bound ({ub_val})"
                )

        proof_scope = "exact"
        if conflicts:
            proof_scope = "necessary_bound_violated" if len(items) > 14 else "exact"
        elif len(items) <= 14:
            biz: Dict[str, Any] = {}
            if req_set:
                biz["required_indices"] = [name_to_idx[nm] for nm in req_set]
            if exc_set:
                biz["excluded_indices"] = [name_to_idx[nm] for nm in exc_set]
            if max_items is not None:
                biz["max_items"] = int(max_items)
            if min_val is not None:
                biz["min_total_value"] = float(min_val)
            tmp = KnapsackProblem(
                values=values,
                weights=weights,
                capacity=float(capacity),
                business_constraints=biz,
                enforce_constraints=True,
            )
            bf = tmp.classical_brute_force()
            if not bf.get("feasible", False):
                conflicts.append(
                    "no subset satisfies capacity and all business constraints simultaneously"
                )
            proof_scope = "exact"
        else:
            # len(items) > 14: 空集合が実行可能（required なし・min_total_value なし・capacity >= 0）なら厳密に実行可能
            if not req_set and min_val is None and float(capacity) >= -1e-9:
                proof_scope = "exact"
            else:
                proof_scope = "necessary_bound_passed_unverified"

        if conflicts:
            structurally_feasible: Optional[bool] = False
            reason = "; ".join(dict.fromkeys(conflicts))
        elif proof_scope == "necessary_bound_passed_unverified":
            structurally_feasible = None
            reason = "necessary bounds passed, but exact feasibility is unverified for n > 14"
        else:
            structurally_feasible = True
            reason = "ok"
        return {
            "structurally_feasible": structurally_feasible,
            "proof_scope": proof_scope,
            "conflicts": list(dict.fromkeys(conflicts)),
            "reason": reason,
        }

    def _evaluate_business_constraints(
        self,
        assignment: Dict[str, int],
        total_value: float,
        total_weight: float,
        capacity: float,
        constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []
        violations: List[str] = []

        cap_ok = total_weight <= capacity + 1e-9
        checks.append(
            {
                "name": "capacity",
                "passed": cap_ok,
                "required_max": capacity,
                "actual": total_weight,
            }
        )
        if not cap_ok:
            violations.append(f"total_weight {total_weight} > capacity {capacity}")

        if constraints.get("min_total_value") is not None:
            req_val = float(constraints["min_total_value"])
            passed = total_value >= req_val - 1e-9
            checks.append(
                {
                    "name": "min_total_value",
                    "passed": passed,
                    "required": req_val,
                    "actual": total_value,
                }
            )
            if not passed:
                violations.append(
                    f"total_value {total_value} < min_total_value {req_val}"
                )

        if constraints.get("max_items") is not None:
            max_cnt = int(constraints["max_items"])
            cnt = sum(1 for v in assignment.values() if int(v) == 1)
            passed = cnt <= max_cnt
            checks.append(
                {
                    "name": "max_items",
                    "passed": passed,
                    "required_max": max_cnt,
                    "actual": cnt,
                }
            )
            if not passed:
                violations.append(f"selected count {cnt} > max_items {max_cnt}")

        for nm in constraints.get("required_items") or []:
            nms = str(nm)
            passed = int(assignment.get(nms, 0)) == 1
            checks.append(
                {"name": f"required_item[{nms}]", "item": nms, "passed": passed}
            )
            if not passed:
                violations.append(f"required item {nms!r} was not selected")

        for nm in constraints.get("excluded_items") or []:
            nms = str(nm)
            passed = int(assignment.get(nms, 0)) == 0
            checks.append(
                {"name": f"excluded_item[{nms}]", "item": nms, "passed": passed}
            )
            if not passed:
                violations.append(f"excluded item {nms!r} was selected")

        return {
            "feasible": len(violations) == 0,
            "checks": checks,
            "violations": violations,
        }

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: KnapsackProblem,
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not isinstance(problem, KnapsackProblem):
            raise TypeError(f"Expected KnapsackProblem, got {type(problem).__name__}")

        reeval = problem.reevaluate(result.solution)
        decoded = dict(reeval["solution"])
        selected_indices = list(decoded.get("selected_items") or [])

        app_meta = dict((problem.metadata or {}).get("application") or {})
        item_names = list(
            app_meta.get("item_names") or [f"item_{i}" for i in range(problem.n)]
        )

        selected_names = [item_names[i] for i in selected_indices]
        assignment = {
            item_names[i]: int((decoded.get("assignment") or {}).get(f"x{i}", 0))
            for i in range(problem.n)
        }

        # 独立検算
        indep_value = sum(problem.values[i] for i in selected_indices)
        indep_weight = sum(problem.weights[i] for i in selected_indices)
        total_value = float(reeval["objective"])
        total_weight = float(decoded.get("total_weight", indep_weight))

        constraints: Dict[str, Any] = {}
        if app_input and isinstance(app_input.get("constraints"), dict):
            constraints = dict(app_input["constraints"])
        elif isinstance(app_meta.get("constraints"), dict):
            constraints = dict(app_meta["constraints"])

        items_list = (
            list(app_input["items"])
            if app_input and "items" in app_input
            else [
                {
                    "name": item_names[i],
                    "value": problem.values[i],
                    "weight": problem.weights[i],
                }
                for i in range(problem.n)
            ]
        )
        feas_info = self.analyze_problem_feasibility(
            items_list, problem.capacity, constraints
        )
        biz_cons = self._evaluate_business_constraints(
            assignment, indep_value, indep_weight, problem.capacity, constraints
        )

        overall_feasible = (
            bool(reeval.get("feasible", True))
            and (result.feasibility is not False)
            and bool(biz_cons["feasible"])
        )
        raw_struct = feas_info["structurally_feasible"]
        if overall_feasible:
            structurally_feasible: Optional[bool] = True
            feasibility_status = "feasible"
            proof_scope = "witness"
        elif raw_struct is False:
            structurally_feasible = False
            feasibility_status = "problem_structurally_infeasible"
            proof_scope = str(feas_info.get("proof_scope") or "exact")
        elif raw_struct is None:
            structurally_feasible = None
            feasibility_status = (
                "solver_no_feasible_solution_found_feasibility_unverified"
            )
            proof_scope = str(
                feas_info.get("proof_scope") or "necessary_bound_passed_unverified"
            )
        else:
            structurally_feasible = True
            feasibility_status = "solver_no_feasible_solution_found"
            proof_scope = str(feas_info.get("proof_scope") or "exact")

        enforced = bool(getattr(problem, "enforce_constraints", False))
        if enforced:
            enforcement_mode = "in_problem_constraints"
        elif constraints:
            enforcement_mode = "capacity_in_problem_business_post_hoc"
        else:
            enforcement_mode = "capacity_only_in_problem"

        integer_qubo_weights = (
            all(abs(w - round(w)) <= 1e-9 for w in problem.weights)
            and abs(problem.capacity - round(problem.capacity)) <= 1e-9
        )
        if result.algorithm == "classical.exact":
            is_exact_alg = True
        elif result.algorithm == "annealing.dimod_exact":
            is_exact_alg = integer_qubo_weights
        else:
            is_exact_alg = False
        constrained_optimal_certified = bool(overall_feasible and is_exact_alg)

        reported_obj = (
            float(result.problem_objective)
            if result.problem_objective is not None
            else (
                float(result.objective_value)
                if result.objective_value is not None
                else total_value
            )
        )

        violations = list(biz_cons["violations"])
        for v in reeval.get("constraints", {}).get("violations") or []:
            vs = str(v)
            if vs not in violations:
                violations.append(vs)
        if structurally_feasible is False:
            for cmsg in feas_info["conflicts"]:
                if cmsg not in violations:
                    violations.append(cmsg)

        return {
            "adapter_id": self.adapter_id,
            "schema_version": self.schema_version,
            "selected_items": selected_names,
            "assignment": assignment,
            "total_value": indep_value,
            "total_weight": indep_weight,
            "capacity_remaining": float(problem.capacity - indep_weight),
            "feasibility": overall_feasible,
            "constraint_checks": {
                "feasible": overall_feasible,
                "enforcement_mode": enforcement_mode,
                "problem_structurally_feasible": structurally_feasible,
                "feasibility_status": feasibility_status,
                "feasibility_proof_scope": proof_scope,
                "structural_conflicts": list(feas_info["conflicts"]),
                "checks": biz_cons["checks"],
                "violations": violations,
            },
            "evaluation": {
                "reported_objective": reported_obj,
                "reevaluated_total_value": total_value,
                "independent_total_value": indep_value,
                "independent_total_weight": indep_weight,
                "objective_consistent": (
                    abs(reported_obj - total_value) <= 1e-6
                    and abs(indep_value - total_value) <= 1e-6
                ),
                "is_valid_constrained_solution": overall_feasible,
                "constrained_optimal_certified": constrained_optimal_certified,
                **build_common_evaluation(result),
            },
        }

    def _validate_business_output(
        self,
        app_output: Dict[str, Any],
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[KnapsackProblem] = None,
    ) -> List[str]:
        errors: List[str] = []
        selected = app_output.get("selected_items") or []
        assignment = app_output.get("assignment") or {}
        if len(selected) != len(set(selected)):
            errors.append("selected_items contains duplicates")
        for nm in selected:
            if nm not in assignment or int(assignment[nm]) != 1:
                errors.append(f"selected_items and assignment disagree on {nm!r}")
        if app_input and "items" in app_input:
            expected = {_item_name(it) for it in app_input["items"]}
            if set(assignment.keys()) != expected:
                errors.append(
                    f"assignment keys {sorted(assignment.keys())} do not match input items {sorted(expected)}"
                )
        ev = app_output.get("evaluation") or {}
        if ev.get("objective_consistent") is False:
            errors.append(
                f"Reported objective {ev.get('reported_objective')} disagrees with "
                f"independent_total_value {ev.get('independent_total_value')}"
            )
        return errors


__all__ = ["KnapsackResourceAllocationAdapter"]
