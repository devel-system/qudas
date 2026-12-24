"""Application I/O 層: TSP 巡回経路最適化 Adapter。

既存の ``TSPProblem`` と共通 ``ApplicationAdapter`` 契約を再利用し、
Application 層（cities / distances / business constraints / route / cycle_edges）と
Algorithm 層（TSPProblem / QdExperimentResult）を分離する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.problem.tsp import TSPProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    ApplicationAdapter,
    build_common_evaluation,
    register_application_adapter,
)


def _city_name(city: Any, idx: int) -> str:
    if isinstance(city, dict):
        if "name" in city:
            return str(city["name"])
        if "id" in city:
            return str(city["id"])
        raise KeyError(f"cities[{idx}] dict must contain 'name' or 'id'")
    return str(city)


def is_symmetric_distances(
    distances: Sequence[Sequence[float]], tol: float = 1e-9
) -> bool:
    """距離行列が対称行列か判定する。"""
    n = len(distances)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(float(distances[i][j]) - float(distances[j][i])) > tol:
                return False
    return True


def canonicalize_tour(
    route: Sequence[Any],
    *,
    start: Optional[Any] = None,
    allow_reverse: bool = False,
) -> List[Any]:
    """巡回路の回転・反転同値性を考慮して正規化する。

    - 任意の巡回路で開始位置の巡回回転は同値。
    - 反転（逆順巡回）は距離行列が対称（``allow_reverse=True``）な場合のみ同値。
    """
    items = list(route)
    if not items:
        return []
    if start is not None and start in items:
        anchor_pos = items.index(start)
    else:
        anchor = min(items, key=lambda x: str(x))
        anchor_pos = items.index(anchor)
    rotated = items[anchor_pos:] + items[:anchor_pos]
    if allow_reverse and len(rotated) > 2:
        rev = [rotated[0]] + list(reversed(rotated[1:]))
        if [str(x) for x in rev] < [str(x) for x in rotated]:
            return rev
    return rotated


def tours_equivalent(
    route_a: Sequence[Any],
    route_b: Sequence[Any],
    *,
    symmetric: bool = False,
) -> bool:
    """2つの巡回路が（対称/非対称の下で）同値か判定する。"""
    if len(route_a) != len(route_b) or not route_a:
        return list(route_a) == list(route_b)
    if len(set(route_a)) != len(route_a) or set(route_a) != set(route_b):
        return False
    anchor = route_a[0]
    rot_a = canonicalize_tour(route_a, start=anchor, allow_reverse=False)
    rot_b = canonicalize_tour(route_b, start=anchor, allow_reverse=False)
    if rot_a == rot_b:
        return True
    if symmetric:
        rev_b = [rot_b[0]] + list(reversed(rot_b[1:]))
        return rot_a == rev_b
    return False


def _parse_edge_item(item: Any) -> Tuple[str, str]:
    if isinstance(item, dict):
        if "from" in item and "to" in item:
            return str(item["from"]), str(item["to"])
        if "u" in item and "v" in item:
            return str(item["u"]), str(item["v"])
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return str(item[0]), str(item[1])
    raise ValueError(f"Invalid forbidden edge specification: {item!r}")


def _extract_cities_and_distances(
    app_input: Dict[str, Any],
) -> Tuple[List[str], List[List[float]]]:
    raw_cities = app_input.get("cities")
    raw_dist = app_input.get("distances")

    if raw_dist is not None:
        n = len(raw_dist)
        distances = [[float(raw_dist[i][j]) for j in range(n)] for i in range(n)]
        if raw_cities is not None:
            names = [_city_name(c, i) for i, c in enumerate(raw_cities)]
        else:
            names = [f"city_{i}" for i in range(n)]
        return names, distances

    if raw_cities is not None:
        names = [_city_name(c, i) for i, c in enumerate(raw_cities)]
        coords = [(float(c["x"]), float(c["y"])) for c in raw_cities]
        n = len(coords)
        distances = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    distances[i][j] = math.hypot(
                        coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]
                    )
        return names, distances

    raise ValueError(
        "TSP application input requires 'distances' or coordinate 'cities'"
    )


@register_application_adapter("tsp.route_optimization")
class TSPRouteOptimizationAdapter(ApplicationAdapter):
    """TSP による巡回ルート最適化アプリケーション Adapter。

    Parameters
    ----------
    constraint_mode : str, default="post_hoc"
        基本の巡回制約（全都市1回訪問・各時刻1都市）は常に ``TSPProblem`` に含まれる。
        追加業務制約 (``start_city``, ``max_total_distance``, ``forbidden_edges``) の扱い:

        - ``"post_hoc"``: 解取得後に追加業務制約を評価・報告する。
        - ``"constrained"``: 追加業務制約を問題モデル・探索へ組み込む。

    Examples
    --------
    >>> from qudas.application import TSPRouteOptimizationAdapter
    >>> adapter = TSPRouteOptimizationAdapter()
    >>> app_input = {
    ...     "cities": ["A", "B", "C"],
    ...     "distances": [[0, 1, 2], [1, 0, 1], [2, 1, 0]],
    ... }
    >>> out = adapter.execute(app_input, "classical.exact")
    >>> out["is_valid_tour"], out["total_distance"]
    (True, 4.0)
    """

    adapter_id = "tsp.route_optimization"
    problem_id = "tsp"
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
        """都市と距離行列から巡回経路を解く。

        ``constraint_mode`` は呼び出し単位で上書きでき、残り ``**params`` は Algorithm へ転送する。

        Returns
        -------
        dict
            ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``route`` / ``canonical_route`` / ``cycle_edges``
            - ``assignment`` / ``total_distance``
            - ``is_valid_tour`` / ``is_symmetric``
            - ``feasibility`` / ``constraint_checks``
            - ``evaluation`` … 再評価・algorithm / backend / timing など

            完全な必須キー一覧は ``self.output_schema``。

        Examples
        --------
        >>> from qudas.application import TSPRouteOptimizationAdapter
        >>> adapter = TSPRouteOptimizationAdapter()
        >>> app_input = {
        ...     "cities": ["A", "B", "C"],
        ...     "distances": [[0, 1, 2], [1, 0, 1], [2, 1, 0]],
        ... }
        >>> out = adapter.execute(app_input, "classical.exact")
        >>> out["is_valid_tour"], out["total_distance"]
        (True, 4.0)
        """
        if constraint_mode is not None and constraint_mode != self.constraint_mode:
            tmp = TSPRouteOptimizationAdapter(constraint_mode=constraint_mode)
            return tmp.execute(app_input, algorithm, **params)
        return super().execute(app_input, algorithm, **params)

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "minProperties": 1,
            "anyOf": [
                {"required": ["cities"]},
                {"required": ["distances"]},
            ],
            "properties": {
                "cities": {"type": "array", "minItems": 2},
                "distances": {"type": "array", "minItems": 2},
                "constraints": {
                    "type": "object",
                    "properties": {
                        "start_city": {"type": "string"},
                        "max_total_distance": {"type": "number", "minimum": 0},
                        "forbidden_edges": {"type": "array"},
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
                "route",
                "canonical_route",
                "cycle_edges",
                "assignment",
                "total_distance",
                "is_valid_tour",
                "is_symmetric",
                "feasibility",
                "constraint_checks",
                "evaluation",
            ],
            "properties": {
                "adapter_id": {"type": "string"},
                "schema_version": {"type": "string"},
                "route": {"type": "array"},
                "canonical_route": {"type": "array"},
                "cycle_edges": {"type": "array"},
                "assignment": {"type": "object"},
                "total_distance": {"type": ["number", "null"]},
                "is_valid_tour": {"type": "boolean"},
                "is_symmetric": {"type": "boolean"},
                "feasibility": {"type": "boolean"},
                "constraint_checks": {
                    "type": "object",
                    "required": ["feasible", "checks", "violations"],
                },
                "evaluation": {
                    "type": "object",
                    "required": [
                        "reported_objective",
                        "reevaluated_total_distance",
                        "independent_total_distance",
                        "objective_consistent",
                        "algorithm",
                        "backend",
                        "timing",
                        "resources",
                    ],
                    "properties": {
                        "reported_objective": {"type": ["number", "null"]},
                        "reevaluated_total_distance": {"type": ["number", "null"]},
                        "independent_total_distance": {"type": ["number", "null"]},
                        "objective_consistent": {"type": "boolean"},
                        **COMMON_EVALUATION_PROPERTIES,
                        "minimized_energy": {"type": ["number", "null"]},
                        "optimality_certified": {"type": "boolean"},
                    },
                },
            },
        }

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        raw_cities = app_input.get("cities")
        raw_dist = app_input.get("distances")

        if raw_cities is None and raw_dist is None:
            return ["TSP input requires 'cities' or 'distances'"]

        city_names: Optional[List[str]] = None
        if raw_cities is not None:
            if not isinstance(raw_cities, list) or len(raw_cities) < 2:
                errors.append("cities must be a list of at least 2 cities")
            else:
                names: List[str] = []
                seen = set()
                for idx, c in enumerate(raw_cities):
                    if isinstance(c, dict):
                        if "name" not in c and "id" not in c:
                            errors.append(
                                f"cities[{idx}] dict must have 'name' or 'id'"
                            )
                            continue
                        nm = _city_name(c, idx)
                        if raw_dist is None:
                            for coord in ("x", "y"):
                                if (
                                    coord not in c
                                    or isinstance(c[coord], bool)
                                    or not isinstance(c[coord], (int, float))
                                ):
                                    errors.append(
                                        f"cities[{idx}].{coord} must be a finite number when 'distances' is omitted"
                                    )
                                elif not math.isfinite(float(c[coord])):
                                    errors.append(
                                        f"cities[{idx}].{coord} must be finite"
                                    )
                    elif isinstance(c, str):
                        nm = c
                        if raw_dist is None:
                            errors.append(
                                "distances matrix is required when cities are specified as strings"
                            )
                            break
                    else:
                        errors.append(f"cities[{idx}] must be str or dict")
                        continue
                    if not nm:
                        errors.append(f"cities[{idx}] name must be non-empty")
                    if nm in seen:
                        errors.append(f"Duplicate city identifier: {nm!r}")
                    seen.add(nm)
                    names.append(nm)
                city_names = names

        if raw_dist is not None:
            if not isinstance(raw_dist, list) or len(raw_dist) < 2:
                errors.append("distances must be a square matrix of size >= 2")
            else:
                n = len(raw_dist)
                if city_names is not None and len(city_names) != n:
                    errors.append(
                        f"cities count ({len(city_names)}) does not match distances dimension ({n})"
                    )
                for i, row in enumerate(raw_dist):
                    if not isinstance(row, list) or len(row) != n:
                        errors.append(f"distances[{i}] must have length {n}")
                        continue
                    for j, v in enumerate(row):
                        if isinstance(v, bool) or not isinstance(v, (int, float)):
                            errors.append(f"distances[{i}][{j}] must be a number")
                        elif not math.isfinite(float(v)):
                            errors.append(f"distances[{i}][{j}] must be finite")
                        elif float(v) < 0:
                            errors.append(f"distances[{i}][{j}] must be >= 0")

        cons = app_input.get("constraints") or {}
        if not isinstance(cons, dict):
            errors.append("constraints must be a dict")
            return errors

        if city_names is None and raw_dist is not None and isinstance(raw_dist, list):
            city_names = [f"city_{i}" for i in range(len(raw_dist))]

        known = set(city_names or [])
        if cons.get("start_city") is not None:
            sc = str(cons["start_city"])
            if known and sc not in known:
                errors.append(f"constraints.start_city references unknown city {sc!r}")

        if cons.get("max_total_distance") is not None:
            mtd = cons["max_total_distance"]
            if (
                isinstance(mtd, bool)
                or not isinstance(mtd, (int, float))
                or not math.isfinite(float(mtd))
            ):
                errors.append("constraints.max_total_distance must be a finite number")
            elif float(mtd) < 0:
                errors.append("constraints.max_total_distance must be >= 0")

        for edge_raw in cons.get("forbidden_edges") or []:
            try:
                u, v = _parse_edge_item(edge_raw)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if known and (u not in known or v not in known):
                errors.append(
                    f"constraints.forbidden_edges references unknown city: {(u, v)}"
                )
            if u == v:
                errors.append(
                    f"constraints.forbidden_edges self-loop is redundant/invalid: {(u, v)}"
                )

        return errors

    @staticmethod
    def analyze_problem_feasibility(
        city_names: Sequence[str],
        distances: Sequence[Sequence[float]],
        constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        n = len(city_names)
        name_to_idx = {str(nm): i for i, nm in enumerate(city_names)}
        conflicts: List[str] = []

        forbidden_pairs: set = set()
        for raw_e in constraints.get("forbidden_edges") or []:
            u, v = _parse_edge_item(raw_e)
            if u in name_to_idx and v in name_to_idx:
                forbidden_pairs.add((name_to_idx[u], name_to_idx[v]))

        # 必要条件 1: 各都市から少なくとも 1 本の出辺と 1 本の入辺が残っていること
        min_out_sum = 0.0
        for i in range(n):
            allowed_out = [
                float(distances[i][j])
                for j in range(n)
                if j != i and (i, j) not in forbidden_pairs
            ]
            allowed_in = [
                j for j in range(n) if j != i and (j, i) not in forbidden_pairs
            ]
            if not allowed_out:
                conflicts.append(f"city {city_names[i]!r} has no allowed outgoing edge")
            else:
                min_out_sum += min(allowed_out)
            if not allowed_in:
                conflicts.append(f"city {city_names[i]!r} has no allowed incoming edge")

        # 必要条件 2: 出辺最小和が max_total_distance を超えないこと
        max_dist = constraints.get("max_total_distance")
        if max_dist is not None and not conflicts:
            if min_out_sum > float(max_dist) + 1e-9:
                conflicts.append(
                    f"max_total_distance ({float(max_dist)}) is below minimum outgoing edge sum ({min_out_sum})"
                )

        proof_scope = "exact"
        if conflicts:
            proof_scope = "necessary_bound_violated" if n > 8 else "exact"
        elif n <= 8:
            biz: Dict[str, Any] = {}
            if (
                constraints.get("start_city") is not None
                and str(constraints["start_city"]) in name_to_idx
            ):
                biz["start_city"] = name_to_idx[str(constraints["start_city"])]
            if forbidden_pairs:
                biz["forbidden_edges"] = sorted(forbidden_pairs)
            if max_dist is not None:
                biz["max_total_distance"] = float(max_dist)
            tmp = TSPProblem(
                distances=distances,
                business_constraints=biz,
                enforce_constraints=True,
            )
            bf = tmp.classical_brute_force()
            if not bf.get("feasible", False):
                conflicts.append(
                    "no valid tour satisfies all TSP business constraints simultaneously"
                )
            proof_scope = "exact"
        else:
            if not forbidden_pairs and max_dist is None:
                proof_scope = "exact"
            else:
                proof_scope = "necessary_bound_passed_unverified"

        if conflicts:
            structurally_feasible: Optional[bool] = False
            reason = "; ".join(dict.fromkeys(conflicts))
        elif proof_scope == "necessary_bound_passed_unverified":
            structurally_feasible = None
            reason = "necessary bounds passed, but exact tour feasibility is unverified for n > 8"
        else:
            structurally_feasible = True
            reason = "ok"

        return {
            "structurally_feasible": structurally_feasible,
            "proof_scope": proof_scope,
            "conflicts": list(dict.fromkeys(conflicts)),
            "reason": reason,
        }

    def _build_problem(self, app_input: Dict[str, Any]) -> TSPProblem:
        city_names, distances = _extract_cities_and_distances(app_input)
        name_to_idx = {nm: idx for idx, nm in enumerate(city_names)}
        constraints = dict(app_input.get("constraints") or {})
        enforce = self.constraint_mode == "constrained"

        biz: Dict[str, Any] = {}
        if enforce and constraints:
            if constraints.get("start_city") is not None:
                biz["start_city"] = name_to_idx[str(constraints["start_city"])]
            if constraints.get("forbidden_edges"):
                edges_idx = []
                for raw_e in constraints["forbidden_edges"]:
                    u, v = _parse_edge_item(raw_e)
                    edges_idx.append([name_to_idx[u], name_to_idx[v]])
                biz["forbidden_edges"] = edges_idx
            if constraints.get("max_total_distance") is not None:
                biz["max_total_distance"] = float(constraints["max_total_distance"])

        problem = TSPProblem(
            distances=distances,
            business_constraints=biz if enforce else None,
            enforce_constraints=enforce,
        )
        problem.metadata = {
            **dict(problem.metadata or {}),
            **dict(app_input.get("metadata") or {}),
            "application": {
                "adapter_id": self.adapter_id,
                "city_names": city_names,
                "constraints": constraints,
                "constraint_mode": self.constraint_mode,
                "is_symmetric": is_symmetric_distances(distances),
                "constraint_enforcement": (
                    "in_problem_constraints"
                    if enforce
                    else (
                        "tour_in_problem_business_post_hoc"
                        if constraints
                        else "tour_only_in_problem"
                    )
                ),
            },
        }
        return problem

    def _evaluate_business_constraints(
        self,
        route_indices: Sequence[Any],
        is_valid_tour: bool,
        total_distance: Optional[float],
        city_names: Sequence[str],
        constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = [
            {
                "name": "valid_hamiltonian_tour",
                "passed": bool(is_valid_tour),
            }
        ]
        violations: List[str] = []
        if not is_valid_tour:
            violations.append(
                "solution does not represent a valid Hamiltonian tour visiting every city once"
            )

        if constraints.get("start_city") is not None:
            sc = str(constraints["start_city"])
            actual_start = (
                city_names[int(route_indices[0])]
                if is_valid_tour and route_indices
                else None
            )
            passed = bool(is_valid_tour and actual_start == sc)
            checks.append(
                {
                    "name": "start_city",
                    "passed": passed,
                    "required": sc,
                    "actual": actual_start,
                }
            )
            if not passed:
                violations.append(f"start_city expected {sc!r}, got {actual_start!r}")

        if constraints.get("max_total_distance") is not None:
            bound = float(constraints["max_total_distance"])
            passed = bool(
                is_valid_tour
                and total_distance is not None
                and total_distance <= bound + 1e-9
            )
            checks.append(
                {
                    "name": "max_total_distance",
                    "passed": passed,
                    "required_max": bound,
                    "actual": total_distance,
                }
            )
            if not passed:
                violations.append(
                    f"total_distance {total_distance} exceeds max_total_distance {bound}"
                )

        if constraints.get("forbidden_edges"):
            forbidden_set = {
                _parse_edge_item(e) for e in constraints["forbidden_edges"]
            }
            traversed: List[Tuple[str, str]] = []
            if is_valid_tour and len(route_indices) == len(city_names):
                n = len(city_names)
                for t in range(n):
                    u_nm = city_names[int(route_indices[t])]
                    v_nm = city_names[int(route_indices[(t + 1) % n])]
                    traversed.append((u_nm, v_nm))
            hit = [list(e) for e in traversed if e in forbidden_set]
            passed = bool(is_valid_tour and not hit)
            checks.append(
                {
                    "name": "forbidden_edges",
                    "passed": passed,
                    "forbidden": [list(e) for e in sorted(forbidden_set)],
                    "violated": hit,
                }
            )
            if not passed and is_valid_tour:
                violations.append(f"tour uses forbidden edges: {hit}")

        return {
            "feasible": len(violations) == 0,
            "checks": checks,
            "violations": violations,
        }

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: TSPProblem,
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not isinstance(problem, TSPProblem):
            raise TypeError(f"Expected TSPProblem, got {type(problem).__name__}")

        reeval = problem.reevaluate(result.solution)
        decoded = dict(reeval["solution"])
        raw_tour = list(decoded.get("tour") or [])
        valid_tour = problem.is_valid_tour(raw_tour)

        app_meta = dict((problem.metadata or {}).get("application") or {})
        city_names = list(
            app_meta.get("city_names") or [f"city_{i}" for i in range(problem.n)]
        )
        symmetric = bool(
            app_meta.get("is_symmetric", is_symmetric_distances(problem.distances))
        )

        constraints: Dict[str, Any] = {}
        if app_input and isinstance(app_input.get("constraints"), dict):
            constraints = dict(app_input["constraints"])
        elif isinstance(app_meta.get("constraints"), dict):
            constraints = dict(app_meta["constraints"])

        route_indices: List[Any] = list(raw_tour)

        if valid_tour:
            route = [city_names[int(i)] for i in route_indices]
            anchor = (
                str(constraints["start_city"])
                if constraints.get("start_city") in city_names
                else None
            )
            canonical_route = canonicalize_tour(
                route,
                start=anchor,
                allow_reverse=(symmetric and anchor is None),
            )
            cycle_edges: List[Dict[str, Any]] = []
            indep_dist = 0.0
            for t in range(problem.n):
                i = int(route_indices[t])
                j = int(route_indices[(t + 1) % problem.n])
                d = float(problem.distances[i][j])
                indep_dist += d
                cycle_edges.append(
                    {
                        "from": city_names[i],
                        "to": city_names[j],
                        "distance": d,
                    }
                )
            reeval_dist: Optional[float] = (
                float(reeval["objective"])
                if math.isfinite(float(reeval["objective"]))
                else None
            )
            total_distance: Optional[float] = float(indep_dist)
        else:
            route = [
                (
                    city_names[int(i)]
                    if isinstance(i, int) and 0 <= i < problem.n
                    else None
                )
                for i in route_indices
            ]
            canonical_route = []
            cycle_edges = []
            reeval_dist = None
            total_distance = None

        raw_assign = dict(decoded.get("assignment") or {})
        assignment = {str(k): int(v) for k, v in raw_assign.items()}

        feas_analysis = self.analyze_problem_feasibility(
            city_names, problem.distances, constraints
        )
        biz_checks = self._evaluate_business_constraints(
            route_indices if valid_tour else [],
            valid_tour,
            total_distance,
            city_names,
            constraints,
        )

        # 独立距離行列があれば再検算の一致確認
        reported_obj = result.problem_objective
        if reported_obj is not None and not math.isfinite(float(reported_obj)):
            reported_obj = None
        if total_distance is not None:
            consistent = (
                reported_obj is not None
                and abs(float(reported_obj) - float(total_distance)) <= 1e-6
                and reeval_dist is not None
                and abs(float(reeval_dist) - float(total_distance)) <= 1e-6
            )
        else:
            consistent = reported_obj is None

        overall_feas = bool(biz_checks["feasible"] and valid_tour)
        structurally_feasible = feas_analysis["structurally_feasible"]
        proof_scope = feas_analysis.get("proof_scope", "exact")
        if overall_feas:
            structurally_feasible = True
            proof_scope = "exact"
            feas_status = "feasible"
        elif self.constraint_mode == "constrained" and structurally_feasible is False:
            feas_status = "solver_no_feasible_solution_found_problem_infeasible"
        elif self.constraint_mode == "constrained" and structurally_feasible is None:
            feas_status = "solver_no_feasible_solution_found_feasibility_unverified"
        elif not valid_tour:
            feas_status = "invalid_tour"
        elif self.constraint_mode == "post_hoc":
            feas_status = "infeasible_post_hoc_constraints"
        else:
            feas_status = "solver_no_feasible_solution_found"

        alg_name = str(result.algorithm or "")
        optimality_certified = bool(
            overall_feas
            and alg_name in ("classical.exact", "annealing.dimod_exact")
            and (self.constraint_mode == "constrained" or not constraints)
        )

        return {
            "adapter_id": self.adapter_id,
            "schema_version": self.schema_version,
            "problem_id": self.problem_id,
            "constraint_mode": self.constraint_mode,
            "route": route,
            "canonical_route": canonical_route,
            "cycle_edges": cycle_edges,
            "assignment": assignment,
            "total_distance": total_distance,
            "is_valid_tour": valid_tour,
            "is_symmetric": symmetric,
            "feasibility": overall_feas,
            "feasibility_status": feas_status,
            "constraint_checks": {
                **biz_checks,
                "enforcement_mode": (
                    "in_problem_constraints"
                    if self.constraint_mode == "constrained"
                    else ("post_hoc_evaluation_only" if constraints else "none")
                ),
                "problem_structurally_feasible": structurally_feasible,
                "problem_feasibility_proof_scope": proof_scope,
                "feasibility_reason": feas_analysis["reason"],
            },
            "evaluation": {
                "reported_objective": reported_obj,
                "reevaluated_total_distance": reeval_dist,
                "independent_total_distance": total_distance,
                "objective_consistent": bool(consistent),
                **build_common_evaluation(result),
                "minimized_energy": result.minimized_energy,
                "optimality_certified": optimality_certified,
            },
        }


__all__ = [
    "TSPRouteOptimizationAdapter",
    "canonicalize_tour",
    "is_symmetric_distances",
    "tours_equivalent",
]
