"""TSP（巡回セールスマン問題）— Binary one-hot 定式化。

都市数 n に対し変数 x_{i,t} ∈ {0,1}: 時刻 t に都市 i を訪れる。
制約:
  - 各時刻ちょうど 1 都市
  - 各都市ちょうど 1 回訪問
目的（最小化）:
  Σ_{i,j,t} d(i,j) x_{i,t} x_{j,t+1}  （t+1 は mod n）

小規模（n<=8 程度の brute force）向け。Amplify 問題数競争はしない。
"""

from __future__ import annotations

from itertools import permutations
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .binary import BinaryOptimizationProblem
from .registry import register_problem


def _var(i: int, t: int) -> str:
    return f"x_{i}_{t}"


@register_problem("tsp")
class TSPProblem(BinaryOptimizationProblem):
    problem_id = "tsp"
    sense = "minimize"

    def __init__(
        self,
        distances: Sequence[Sequence[float]],
        penalty: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        business_constraints: Optional[Dict[str, Any]] = None,
        enforce_constraints: bool = False,
    ) -> None:
        n = len(distances)
        if n < 2:
            raise ValueError("TSP requires at least 2 cities")
        for row in distances:
            if len(row) != n:
                raise ValueError("distances must be a square matrix")
        self.n = n
        self.distances = [[float(distances[i][j]) for j in range(n)] for i in range(n)]
        self.business_constraints: Dict[str, Any] = dict(business_constraints or {})
        self.enforce_constraints = bool(enforce_constraints)
        max_d = max(self.distances[i][j] for i in range(n) for j in range(n) if i != j)
        self.penalty = float(penalty if penalty is not None else (max_d * n + 1.0) * 10)
        variables, qubo, constraints, constant = self._build()
        super().__init__(
            variables=variables,
            qubo=qubo,
            constraints=constraints,
            metadata=metadata or {},
            sense="minimize",
            constant=constant,
        )

    def _build(
        self,
    ) -> Tuple[List[str], Dict[Tuple[str, str], float], List[Dict[str, Any]], float]:
        n = self.n
        variables = [_var(i, t) for i in range(n) for t in range(n)]
        qubo: Dict[Tuple[str, str], float] = {}
        constraints: List[Dict[str, Any]] = []
        P = self.penalty
        constant = 0.0

        def add(a: str, b: str, coeff: float) -> None:
            if a == b:
                key = (a, a)
            else:
                key = (a, b) if a <= b else (b, a)
            qubo[key] = qubo.get(key, 0.0) + coeff

        # 目的: 巡回距離
        for t in range(n):
            t2 = (t + 1) % n
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    add(_var(i, t), _var(j, t2), self.distances[i][j])

        def add_eq_penalty(vars_: List[str], bound: float = 1.0) -> None:
            nonlocal constant
            # P (Σ x - bound)^2 = P (Σ (1 - 2*bound) x_i + 2 Σ_{i<j} x_i x_j + bound^2)
            for i, vi in enumerate(vars_):
                add(vi, vi, P * (1.0 - 2.0 * bound))
                for vj in vars_[i + 1 :]:
                    add(vi, vj, 2.0 * P)
            constant += P * (bound**2)

        for t in range(n):
            weights = {_var(i, t): 1.0 for i in range(n)}
            constraints.append(
                {
                    "kind": "linear_eq",
                    "name": f"one_city_time_{t}",
                    "weights": weights,
                    "bound": 1.0,
                }
            )
            add_eq_penalty([_var(i, t) for i in range(n)], 1.0)

        for i in range(n):
            weights = {_var(i, t): 1.0 for t in range(n)}
            constraints.append(
                {
                    "kind": "linear_eq",
                    "name": f"visit_once_city_{i}",
                    "weights": weights,
                    "bound": 1.0,
                }
            )
            add_eq_penalty([_var(i, t) for t in range(n)], 1.0)

        if self.enforce_constraints and self.business_constraints:
            start_city = self.business_constraints.get("start_city")
            if start_city is not None:
                sc = int(start_city)
                if 0 <= sc < n:
                    # P (1 - x_{sc, 0})^2 = -P x_{sc, 0} + P
                    add(_var(sc, 0), _var(sc, 0), -P)
                    constant += P
                    constraints.append(
                        {
                            "kind": "linear_eq",
                            "name": f"start_city_{sc}",
                            "weights": {_var(sc, 0): 1.0},
                            "bound": 1.0,
                        }
                    )
            for edge in self.business_constraints.get("forbidden_edges") or []:
                if isinstance(edge, (list, tuple)) and len(edge) == 2:
                    u, v = int(edge[0]), int(edge[1])
                    if 0 <= u < n and 0 <= v < n and u != v:
                        for t in range(n):
                            t2 = (t + 1) % n
                            add(_var(u, t), _var(v, t2), P)
                        constraints.append(
                            {
                                "kind": "forbidden_edge",
                                "name": f"forbidden_edge_{u}_{v}",
                                "edge": [u, v],
                            }
                        )
            if self.business_constraints.get("max_total_distance") is not None:
                constraints.append(
                    {
                        "kind": "max_total_distance",
                        "name": "max_total_distance",
                        "bound": float(self.business_constraints["max_total_distance"]),
                    }
                )

        return variables, qubo, constraints, float(constant)

    def is_valid_tour(self, tour: Any) -> bool:
        if not isinstance(tour, (list, tuple)) or len(tour) != self.n:
            return False
        seen = set()
        for city in tour:
            if isinstance(city, bool) or not isinstance(city, int):
                return False
            if city < 0 or city >= self.n or city in seen:
                return False
            seen.add(city)
        return len(seen) == self.n

    def tour_length(self, tour: Sequence[int]) -> float:
        if len(tour) != self.n:
            raise ValueError("tour length must equal number of cities")
        total = 0.0
        for t in range(self.n):
            i, j = int(tour[t]), int(tour[(t + 1) % self.n])
            total += self.distances[i][j]
        return float(total)

    def decode(self, raw_solution: Any) -> Dict[str, Any]:
        if isinstance(raw_solution, dict) and "assignment" in raw_solution:
            raw_solution = raw_solution["assignment"]
        elif (
            isinstance(raw_solution, dict)
            and "tour" in raw_solution
            and self.is_valid_tour(raw_solution["tour"])
        ):
            assignment = {v: 0 for v in self.variables}
            for t, city in enumerate(raw_solution["tour"]):
                assignment[_var(int(city), t)] = 1
            return {
                "assignment": assignment,
                "tour": [int(c) for c in raw_solution["tour"]],
            }
        assignment = super().decode(raw_solution)
        tour = []
        for t in range(self.n):
            cities = [
                i for i in range(self.n) if int(assignment.get(_var(i, t), 0)) == 1
            ]
            tour.append(cities[0] if len(cities) == 1 else None)
        return {"assignment": assignment, "tour": tour}

    def evaluate(self, solution: Any) -> float:
        if isinstance(solution, dict) and "tour" in solution:
            tour = solution["tour"]
            if not self.is_valid_tour(tour):
                return float("inf")
            return self.tour_length(tour)
        if isinstance(solution, (list, tuple)):
            if not self.is_valid_tour(solution):
                return float("inf")
            return self.tour_length(solution)
        decoded = self.decode(solution) if isinstance(solution, dict) else solution
        return self.evaluate(decoded)

    def evaluate_constraints(self, solution: Any) -> Dict[str, Any]:
        if isinstance(solution, dict) and "assignment" in solution:
            assignment = dict(solution["assignment"])
            tour = solution.get("tour")
        elif isinstance(solution, dict) and "tour" in solution:
            tour = solution["tour"]
            if self.is_valid_tour(tour):
                assignment = {v: 0 for v in self.variables}
                for t, city in enumerate(tour):
                    assignment[_var(int(city), t)] = 1
            else:
                return {
                    "feasible": False,
                    "violations": [{"constraint": "invalid_tour"}],
                }
        else:
            assignment = super().decode(solution) if isinstance(solution, dict) else {}
            tour = None

        res = super().evaluate_constraints(assignment)
        violations = list(res.get("violations") or [])
        if tour is None:
            decoded_tour = []
            for t in range(self.n):
                cities = [
                    i for i in range(self.n) if int(assignment.get(_var(i, t), 0)) == 1
                ]
                decoded_tour.append(cities[0] if len(cities) == 1 else None)
            tour = decoded_tour

        for c in self.constraints:
            kind = c.get("kind")
            if kind == "forbidden_edge":
                u, v = int(c["edge"][0]), int(c["edge"][1])
                for t in range(self.n):
                    t2 = (t + 1) % self.n
                    if (
                        int(assignment.get(_var(u, t), 0)) == 1
                        and int(assignment.get(_var(v, t2), 0)) == 1
                    ):
                        violations.append(
                            {
                                "constraint": c.get("name", "forbidden_edge"),
                                "edge": [u, v],
                                "step": t,
                            }
                        )
                        break
            elif kind == "max_total_distance":
                bound = float(c.get("bound", 0.0))
                if not self.is_valid_tour(tour):
                    violations.append(
                        {
                            "constraint": c.get("name", "max_total_distance"),
                            "value": None,
                            "bound": bound,
                        }
                    )
                else:
                    dist_val = self.tour_length(tour)
                    if dist_val > bound + 1e-9:
                        violations.append(
                            {
                                "constraint": c.get("name", "max_total_distance"),
                                "value": dist_val,
                                "bound": bound,
                            }
                        )

        return {"feasible": len(violations) == 0, "violations": violations}

    def classical_brute_force(self) -> Dict[str, Any]:
        """出発固定 (n-1)! の厳密全探索。n>9 は拒否。"""
        if self.n > 9:
            raise ValueError("classical_brute_force supports at most 9 cities")
        start_city = 0
        if (
            self.enforce_constraints
            and self.business_constraints.get("start_city") is not None
        ):
            start_city = int(self.business_constraints["start_city"])
        cities = [c for c in range(self.n) if c != start_city]
        best = float("inf")
        best_tour = None
        for perm in permutations(cities):
            tour = [start_city] + list(perm)
            if self.enforce_constraints and self.constraints:
                if not self.evaluate_constraints({"tour": tour})["feasible"]:
                    continue
            length = self.tour_length(tour)
            if length < best:
                best = length
                best_tour = tour
        if best_tour is None:
            return {
                "solution": {"assignment": {v: 0 for v in self.variables}, "tour": []},
                "objective": float("inf"),
                "feasible": False,
                "problem_structurally_infeasible": True,
            }
        assignment = {v: 0 for v in self.variables}
        for t, city in enumerate(best_tour):
            assignment[_var(city, t)] = 1
        return {
            "solution": {"assignment": assignment, "tour": best_tour},
            "objective": best,
            "feasible": True,
        }

    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({"distances": self.distances, "penalty": self.penalty, "n": self.n})
        if self.business_constraints or self.enforce_constraints:
            base["business_constraints"] = self.business_constraints
            base["enforce_constraints"] = self.enforce_constraints
        return base

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TSPProblem":
        return cls(
            distances=data["distances"],
            penalty=data.get("penalty"),
            metadata=data.get("metadata"),
            business_constraints=data.get("business_constraints"),
            enforce_constraints=bool(data.get("enforce_constraints", False)),
        )

    @classmethod
    def from_cities(
        cls, coords: Sequence[Tuple[float, float]], **kwargs: Any
    ) -> "TSPProblem":
        """ユークリッド距離行列を構築。"""
        import math

        n = len(coords)
        dist = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                dist[i][j] = math.hypot(dx, dy)
        return cls(
            distances=dist,
            metadata={**(kwargs.pop("metadata", {}) or {}), "coords": list(coords)},
            **kwargs,
        )
