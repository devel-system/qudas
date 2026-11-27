"""MaxCut ネットワーク分割アプリケーション Adapter。

業務データ（頂点・辺・重み・分割制約）を既存の `MaxCutProblem` へ変換し、
Algorithm の実行結果 (`QdExperimentResult`) を SDK 非依存の業務出力
（分割グループ・カット値・制約充足・再評価情報）へ復元する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from qudas.problem.maxcut import MaxCutProblem
from qudas.result.common import QdExperimentResult

from .base import ApplicationAdapter, register_application_adapter


def _parse_edge(edge: Any, idx: int) -> Tuple[Any, Any, float]:
    if isinstance(edge, dict):
        if "u" not in edge or "v" not in edge:
            raise ValueError(f"edges[{idx}] dict must contain 'u' and 'v'")
        u, v = edge["u"], edge["v"]
        w = edge.get("weight", 1.0)
    elif isinstance(edge, (list, tuple)) and len(edge) in (2, 3):
        u, v = edge[0], edge[1]
        w = edge[2] if len(edge) == 3 else 1.0
    else:
        raise ValueError(
            f"edges[{idx}] must be dict{{u, v, weight?}} or (u, v[, weight])"
        )
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)):
        raise ValueError(f"edges[{idx}] weight must be a finite number, got {w!r}")
    return u, v, float(w)


@register_application_adapter("maxcut.network_partition")
class MaxCutNetworkPartitionAdapter(ApplicationAdapter):
    """MaxCut による 2 グループ・ネットワーク分割アプリケーション Adapter。"""

    adapter_id = "maxcut.network_partition"
    problem_id = "maxcut"
    schema_version = "1.0.0"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "title": "MaxCutNetworkPartitionInput",
            "required": ["nodes", "edges"],
            "properties": {
                "nodes": {
                    "type": "array",
                    "minItems": 1,
                },
                "edges": {
                    "type": "array",
                },
                "constraints": {
                    "type": "object",
                    "properties": {
                        "min_cut_weight": {"type": "number", "minimum": 0},
                        "min_group_size": {"type": "integer", "minimum": 0},
                        "must_separate": {"type": "array"},
                        "must_group_together": {"type": "array"},
                        "pinned_groups": {"type": "object"},
                    },
                },
                "metadata": {"type": "object"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "title": "MaxCutNetworkPartitionOutput",
            "required": [
                "adapter_id",
                "schema_version",
                "groups",
                "assignment",
                "cut_value",
                "cut_edges",
                "feasibility",
                "constraint_checks",
                "evaluation",
            ],
            "properties": {
                "adapter_id": {"type": "string"},
                "schema_version": {"type": "string"},
                "groups": {
                    "type": "object",
                    "required": ["group_a", "group_b"],
                    "properties": {
                        "group_a": {"type": "array"},
                        "group_b": {"type": "array"},
                    },
                },
                "assignment": {"type": "object"},
                "cut_value": {"type": "number"},
                "cut_edges": {"type": "array"},
                "feasibility": {"type": "boolean"},
                "constraint_checks": {
                    "type": "object",
                    "required": ["feasible", "checks", "violations"],
                    "properties": {
                        "feasible": {"type": "boolean"},
                        "checks": {"type": "array"},
                        "violations": {"type": "array"},
                    },
                },
                "evaluation": {
                    "type": "object",
                    "required": [
                        "reported_objective",
                        "reevaluated_cut_value",
                        "objective_consistent",
                        "algorithm",
                        "backend",
                        "timing",
                        "resources",
                    ],
                    "properties": {
                        "reported_objective": {"type": "number"},
                        "reevaluated_cut_value": {"type": "number"},
                        "objective_consistent": {"type": "boolean"},
                        "algorithm": {"type": ["string", "null"]},
                        "backend": {"type": ["string", "null"]},
                        "timing": {"type": "object"},
                        "resources": {"type": "object"},
                    },
                },
            },
        }

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        nodes = app_input.get("nodes") or []
        edges = app_input.get("edges") or []

        # 頂点検証（一意・型安全・非空）
        seen_nodes = set()
        seen_node_strs = set()
        for idx, n in enumerate(nodes):
            if n is None or isinstance(n, bool) or not isinstance(n, (str, int)):
                errors.append(
                    f"nodes[{idx}] must be str or int (non-bool), got {type(n).__name__}"
                )
                continue
            if n in seen_nodes or str(n) in seen_node_strs:
                errors.append(f"Duplicate node identifier: {n!r}")
            seen_nodes.add(n)
            seen_node_strs.add(str(n))

        # 辺検証（自己ループ・未知頂点・重み）
        for idx, edge in enumerate(edges):
            try:
                u, v, _ = _parse_edge(edge, idx)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if u not in seen_nodes:
                errors.append(f"edges[{idx}] references unknown node u={u!r}")
            if v not in seen_nodes:
                errors.append(f"edges[{idx}] references unknown node v={v!r}")
            if u == v:
                errors.append(f"edges[{idx}] contains self-loop on node {u!r}")

        # 業務条件検証
        cons = app_input.get("constraints") or {}
        if not isinstance(cons, dict):
            errors.append("constraints must be a dict")
            return errors

        min_group = cons.get("min_group_size")
        if min_group is not None:
            if isinstance(min_group, bool) or not isinstance(min_group, int) or min_group < 0:
                errors.append("constraints.min_group_size must be non-negative int")
            elif 2 * min_group > len(nodes):
                errors.append(
                    f"constraints.min_group_size={min_group} is infeasible for {len(nodes)} nodes"
                )

        min_cut = cons.get("min_cut_weight")
        if min_cut is not None:
            if isinstance(min_cut, bool) or not isinstance(min_cut, (int, float)) or not math.isfinite(float(min_cut)):
                errors.append("constraints.min_cut_weight must be a finite number")

        sep_pairs = set()
        for idx, pair in enumerate(cons.get("must_separate") or []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(f"constraints.must_separate[{idx}] must be 2-element pair")
                continue
            u, v = pair[0], pair[1]
            if u not in seen_nodes or v not in seen_nodes:
                errors.append(f"constraints.must_separate[{idx}] references unknown node {pair!r}")
                continue
            if u == v:
                errors.append(f"constraints.must_separate[{idx}] cannot separate node {u!r} from itself")
                continue
            sep_pairs.add(frozenset((str(u), str(v))))

        tog_pairs = set()
        for idx, pair in enumerate(cons.get("must_group_together") or []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(f"constraints.must_group_together[{idx}] must be 2-element pair")
                continue
            u, v = pair[0], pair[1]
            if u not in seen_nodes or v not in seen_nodes:
                errors.append(f"constraints.must_group_together[{idx}] references unknown node {pair!r}")
                continue
            key = frozenset((str(u), str(v)))
            if key in sep_pairs:
                errors.append(
                    f"Contradictory constraints on pair {pair!r}: in both must_separate and must_group_together"
                )
            tog_pairs.add(key)

        pinned = cons.get("pinned_groups") or {}
        if not isinstance(pinned, dict):
            errors.append("constraints.pinned_groups must be a dict")
        else:
            pinned_str: Dict[str, int] = {}
            for k, grp in pinned.items():
                if str(k) not in seen_node_strs:
                    errors.append(f"constraints.pinned_groups references unknown node {k!r}")
                    continue
                if isinstance(grp, bool) or grp not in (0, 1):
                    errors.append(
                        f"constraints.pinned_groups[{k!r}] must be 0 or 1, got {grp!r}"
                    )
                    continue
                pinned_str[str(k)] = int(grp)

            for pair in sep_pairs:
                if len(pair) == 2:
                    a, b = tuple(pair)
                    if a in pinned_str and b in pinned_str and pinned_str[a] == pinned_str[b]:
                        errors.append(
                            f"Contradictory constraints: pinned_groups places ({a}, {b}) "
                            "in same group despite must_separate"
                        )
            for pair in tog_pairs:
                if len(pair) == 2:
                    a, b = tuple(pair)
                    if a in pinned_str and b in pinned_str and pinned_str[a] != pinned_str[b]:
                        errors.append(
                            f"Contradictory constraints: pinned_groups places ({a}, {b}) "
                            "in different groups despite must_group_together"
                        )

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> MaxCutProblem:
        nodes = list(app_input["nodes"])
        parsed_edges = [
            _parse_edge(edge, idx) for idx, edge in enumerate(app_input.get("edges") or [])
        ]
        # 既存の MaxCutProblem.from_edge_list を再利用（QUBO 変換の重複実装を行わない）
        problem = MaxCutProblem.from_edge_list(parsed_edges, nodes=nodes)
        problem.metadata = {
            **dict(problem.metadata or {}),
            **dict(app_input.get("metadata") or {}),
            "application": {
                "adapter_id": self.adapter_id,
                "constraints": dict(app_input.get("constraints") or {}),
            },
        }
        return problem

    def _evaluate_business_constraints(
        self,
        node_assignment: Dict[str, int],
        cut_val: float,
        constraints: Dict[str, Any],
        nodes: List[Any],
    ) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []
        violations: List[str] = []

        if "min_cut_weight" in constraints and constraints["min_cut_weight"] is not None:
            req = float(constraints["min_cut_weight"])
            passed = cut_val >= req - 1e-9
            checks.append(
                {"name": "min_cut_weight", "passed": passed, "required": req, "actual": cut_val}
            )
            if not passed:
                violations.append(f"cut_value {cut_val} < min_cut_weight {req}")

        if "min_group_size" in constraints and constraints["min_group_size"] is not None:
            req_sz = int(constraints["min_group_size"])
            sz_a = sum(1 for n in nodes if node_assignment[str(n)] == 0)
            sz_b = sum(1 for n in nodes if node_assignment[str(n)] == 1)
            passed = sz_a >= req_sz and sz_b >= req_sz
            checks.append(
                {
                    "name": "min_group_size",
                    "passed": passed,
                    "required": req_sz,
                    "actual": {"group_a": sz_a, "group_b": sz_b},
                }
            )
            if not passed:
                violations.append(
                    f"group sizes ({sz_a}, {sz_b}) < min_group_size {req_sz}"
                )

        for idx, pair in enumerate(constraints.get("must_separate") or []):
            u, v = pair[0], pair[1]
            passed = node_assignment[str(u)] != node_assignment[str(v)]
            checks.append({"name": f"must_separate[{idx}]", "pair": [u, v], "passed": passed})
            if not passed:
                violations.append(f"nodes ({u!r}, {v!r}) were not separated")

        for idx, pair in enumerate(constraints.get("must_group_together") or []):
            u, v = pair[0], pair[1]
            passed = node_assignment[str(u)] == node_assignment[str(v)]
            checks.append(
                {"name": f"must_group_together[{idx}]", "pair": [u, v], "passed": passed}
            )
            if not passed:
                violations.append(f"nodes ({u!r}, {v!r}) were not grouped together")

        for k, grp in (constraints.get("pinned_groups") or {}).items():
            passed = node_assignment[str(k)] == int(grp)
            checks.append(
                {"name": f"pinned_group[{k}]", "node": k, "expected": int(grp), "passed": passed}
            )
            if not passed:
                violations.append(
                    f"node {k!r} assigned to {node_assignment[str(k)]}, expected {int(grp)}"
                )

        return {
            "feasible": len(violations) == 0,
            "checks": checks,
            "violations": violations,
        }

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: MaxCutProblem,
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not isinstance(problem, MaxCutProblem):
            raise TypeError(f"Expected MaxCutProblem, got {type(problem).__name__}")

        # 既存 Problem Library の reevaluate() / decode() を再利用
        reeval = problem.reevaluate(result.solution)
        decoded: Dict[str, int] = dict(reeval["solution"])
        cut_val = float(reeval["objective"])

        group_a: List[Any] = []
        group_b: List[Any] = []
        assignment: Dict[str, int] = {}
        for node in problem.nodes:
            var_key = f"x{node}"
            bit = int(decoded.get(var_key, 0))
            assignment[str(node)] = bit
            if bit == 0:
                group_a.append(node)
            else:
                group_b.append(node)

        cut_edges: List[Dict[str, Any]] = []
        for u, v, w in problem.edges:
            if assignment[str(u)] != assignment[str(v)]:
                cut_edges.append({"u": u, "v": v, "weight": float(w)})

        constraints: Dict[str, Any] = {}
        if app_input and isinstance(app_input.get("constraints"), dict):
            constraints = dict(app_input["constraints"])
        elif isinstance((problem.metadata or {}).get("application"), dict):
            constraints = dict(problem.metadata["application"].get("constraints") or {})

        biz_cons = self._evaluate_business_constraints(
            assignment, cut_val, constraints, list(problem.nodes)
        )
        overall_feasible = (
            bool(reeval.get("feasible", True))
            and bool(result.feasibility)
            and bool(biz_cons["feasible"])
        )

        reported_obj = (
            float(result.problem_objective)
            if result.problem_objective is not None
            else (float(result.objective_value) if result.objective_value is not None else cut_val)
        )

        return {
            "adapter_id": self.adapter_id,
            "schema_version": self.schema_version,
            "groups": {
                "group_a": group_a,
                "group_b": group_b,
            },
            "assignment": assignment,
            "cut_value": cut_val,
            "cut_edges": cut_edges,
            "feasibility": overall_feasible,
            "constraint_checks": {
                "feasible": overall_feasible,
                "checks": biz_cons["checks"],
                "violations": biz_cons["violations"]
                + [str(v) for v in (reeval.get("constraints", {}).get("violations") or [])],
            },
            "evaluation": {
                "reported_objective": reported_obj,
                "reevaluated_cut_value": cut_val,
                "objective_consistent": abs(reported_obj - cut_val) <= 1e-6,
                "algorithm": result.algorithm,
                "backend": result.backend,
                "timing": result.timing.to_dict(),
                "resources": result.resources.to_dict(),
            },
        }

    def _validate_business_output(
        self,
        app_output: Dict[str, Any],
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[MaxCutProblem] = None,
    ) -> List[str]:
        errors: List[str] = []
        groups = app_output.get("groups") or {}
        ga = groups.get("group_a") or []
        gb = groups.get("group_b") or []

        ga_set = {str(n) for n in ga}
        gb_set = {str(n) for n in gb}
        overlap = ga_set & gb_set
        if overlap:
            errors.append(f"Partition groups overlap on nodes: {sorted(overlap)}")

        expected_nodes: Optional[List[Any]] = None
        if problem is not None:
            expected_nodes = list(problem.nodes)
        elif app_input is not None and "nodes" in app_input:
            expected_nodes = list(app_input["nodes"])

        if expected_nodes is not None:
            exp_set = {str(n) for n in expected_nodes}
            actual_set = ga_set | gb_set
            if actual_set != exp_set:
                errors.append(
                    f"Partition nodes {sorted(actual_set)} do not match input nodes {sorted(exp_set)}"
                )

        ev = app_output.get("evaluation") or {}
        if ev.get("objective_consistent") is False:
            errors.append(
                f"Reported objective {ev.get('reported_objective')} disagrees with "
                f"reevaluated cut_value {ev.get('reevaluated_cut_value')}"
            )
        return errors


__all__ = ["MaxCutNetworkPartitionAdapter"]
