"""MaxCut 問題。

カット重み C(x) = Σ_{(u,v)∈E} w_uv (x_u + x_v - 2 x_u x_v) を **最大化**。
QUBO 最小化エネルギーは H = -C(x)（定数項は含めない／offset は別管理）。

変数順序: ノードをソートした順で x{node}。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .binary import BinaryOptimizationProblem
from .registry import register_problem


def _edge_weight(data: dict) -> float:
    return float(data.get("weight", 1.0))


@register_problem("maxcut")
class MaxCutProblem(BinaryOptimizationProblem):
    """グラフの MaxCut。"""

    problem_id = "maxcut"
    sense = "maximize"

    def __init__(
        self,
        nodes: Sequence[Any],
        edges: Sequence[Tuple[Any, Any, float]],
        metadata: Optional[Dict[str, Any]] = None,
        *,
        business_constraints: Optional[Dict[str, Any]] = None,
        enforce_constraints: bool = False,
    ) -> None:
        self.nodes = list(nodes)
        self.edges = [(u, v, float(w)) for u, v, w in edges]
        self.business_constraints: Dict[str, Any] = dict(business_constraints or {})
        self.enforce_constraints: bool = bool(enforce_constraints)
        variables = [f"x{n}" for n in self.nodes]
        qubo, constant = self._build_qubo_with_constraints(
            self.nodes,
            self.edges,
            self.business_constraints if self.enforce_constraints else {},
        )
        constraints_list = self._build_constraint_specs(self.business_constraints)
        super().__init__(
            variables=variables,
            qubo=qubo,
            constraints=constraints_list,
            metadata=metadata or {},
            sense="maximize",
            constant=constant,
        )

    @staticmethod
    def _build_constraint_specs(biz: Dict[str, Any]) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        if not biz:
            return specs
        if biz.get("min_cut_weight") is not None:
            specs.append(
                {
                    "kind": "min_cut_weight",
                    "name": "min_cut_weight",
                    "bound": float(biz["min_cut_weight"]),
                }
            )
        if biz.get("min_group_size") is not None:
            specs.append(
                {
                    "kind": "min_group_size",
                    "name": "min_group_size",
                    "bound": int(biz["min_group_size"]),
                }
            )
        for idx, pair in enumerate(biz.get("must_separate") or []):
            specs.append(
                {
                    "kind": "must_separate",
                    "name": f"must_separate[{idx}]",
                    "pair": list(pair),
                }
            )
        for idx, pair in enumerate(biz.get("must_group_together") or []):
            specs.append(
                {
                    "kind": "must_group_together",
                    "name": f"must_group_together[{idx}]",
                    "pair": list(pair),
                }
            )
        for node, grp in (biz.get("pinned_groups") or {}).items():
            specs.append(
                {
                    "kind": "pinned_group",
                    "name": f"pinned_group[{node}]",
                    "node": node,
                    "group": int(grp),
                }
            )
        return specs

    @staticmethod
    def _build_qubo(
        nodes: Sequence[Any], edges: Sequence[Tuple[Any, Any, float]]
    ) -> Dict[Tuple[str, str], float]:
        """H = -Σ w (x_u + x_v - 2 x_u x_v) = Σ w (2 x_u x_v - x_u - x_v)."""
        qubo: Dict[Tuple[str, str], float] = {}

        def add(i: str, j: str, coeff: float) -> None:
            key = (i, j) if i <= j else (j, i)
            # 対角は (i,i) のまま
            if i == j:
                key = (i, i)
            qubo[key] = qubo.get(key, 0.0) + coeff

        for u, v, w in edges:
            xu, xv = f"x{u}", f"x{v}"
            add(xu, xu, -w)
            add(xv, xv, -w)
            # 二次項 2w x_u x_v。キーを正規化
            a, b = (xu, xv) if xu <= xv else (xv, xu)
            qubo[(a, b)] = qubo.get((a, b), 0.0) + 2.0 * w
        return qubo

    @classmethod
    def _build_qubo_with_constraints(
        cls,
        nodes: Sequence[Any],
        edges: Sequence[Tuple[Any, Any, float]],
        biz: Dict[str, Any],
    ) -> Tuple[Dict[Tuple[str, str], float], float]:
        qubo = cls._build_qubo(nodes, edges)
        constant = 0.0
        if not biz:
            return qubo, constant

        def add(i: str, j: str, coeff: float) -> None:
            key = (i, i) if i == j else ((i, j) if i <= j else (j, i))
            qubo[key] = qubo.get(key, 0.0) + coeff

        P = (sum(abs(w) for _, _, w in edges) + 1.0) * 10.0

        # pinned_groups: P (x_u - g)^2 = P (1 - 2g) x_u + P g
        for node, grp in (biz.get("pinned_groups") or {}).items():
            xu = f"x{node}"
            g = int(grp)
            add(xu, xu, P * (1.0 - 2.0 * g))
            constant += P * g

        # must_group_together: P (x_u - x_v)^2 = P (x_u + x_v - 2 x_u x_v)
        for pair in biz.get("must_group_together") or []:
            xu, xv = f"x{pair[0]}", f"x{pair[1]}"
            add(xu, xu, P)
            add(xv, xv, P)
            add(xu, xv, -2.0 * P)

        # must_separate: P (x_u + x_v - 1)^2 = P (1 - x_u - x_v + 2 x_u x_v)
        for pair in biz.get("must_separate") or []:
            xu, xv = f"x{pair[0]}", f"x{pair[1]}"
            add(xu, xu, -P)
            add(xv, xv, -P)
            add(xu, xv, 2.0 * P)
            constant += P

        return qubo, constant

    @classmethod
    def from_edge_list(
        cls,
        edges: Iterable[Tuple],
        nodes: Optional[Sequence[Any]] = None,
        *,
        business_constraints: Optional[Dict[str, Any]] = None,
        enforce_constraints: bool = False,
    ) -> "MaxCutProblem":
        parsed: List[Tuple[Any, Any, float]] = []
        node_set = set(nodes or [])
        for e in edges:
            if len(e) == 2:
                u, v = e[0], e[1]
                w = 1.0
            else:
                u, v, w = e[0], e[1], e[2]
            parsed.append((u, v, float(w)))
            node_set.add(u)
            node_set.add(v)
        ordered = (
            list(nodes) if nodes is not None else sorted(node_set, key=lambda x: str(x))
        )
        return cls(
            nodes=ordered,
            edges=parsed,
            business_constraints=business_constraints,
            enforce_constraints=enforce_constraints,
        )

    @classmethod
    def from_networkx(cls, graph: Any) -> "MaxCutProblem":
        """NetworkX Graph（重み属性 weight 対応）。"""
        try:
            import networkx as nx  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "networkx is required for from_networkx; pip install networkx"
            ) from exc
        nodes = list(graph.nodes())
        edges = []
        for u, v, data in graph.edges(data=True):
            edges.append((u, v, _edge_weight(data)))
        return cls(nodes=nodes, edges=edges, metadata={"source": "networkx"})

    def cut_value(self, assignment: Dict[str, int]) -> float:
        """カット重み和（最大化目的）。"""
        total = 0.0
        for u, v, w in self.edges:
            if int(assignment.get(f"x{u}", 0)) != int(assignment.get(f"x{v}", 0)):
                total += w
        return float(total)

    def evaluate(self, solution: Any) -> float:
        if not isinstance(solution, dict):
            raise TypeError("solution must be dict")
        return self.cut_value(solution)

    def evaluate_constraints(self, solution: Any) -> Dict[str, Any]:
        if not self.business_constraints:
            return super().evaluate_constraints(solution)
        violations: List[Any] = []
        biz = self.business_constraints
        cut_val = self.cut_value(solution)
        if biz.get("min_cut_weight") is not None:
            req = float(biz["min_cut_weight"])
            if cut_val < req - 1e-9:
                violations.append(f"cut_value {cut_val} < min_cut_weight {req}")
        if biz.get("min_group_size") is not None:
            req_sz = int(biz["min_group_size"])
            sz_a = sum(1 for n in self.nodes if int(solution.get(f"x{n}", 0)) == 0)
            sz_b = sum(1 for n in self.nodes if int(solution.get(f"x{n}", 0)) == 1)
            if sz_a < req_sz or sz_b < req_sz:
                violations.append(
                    f"group sizes ({sz_a}, {sz_b}) < min_group_size {req_sz}"
                )
        for pair in biz.get("must_separate") or []:
            u, v = pair[0], pair[1]
            if int(solution.get(f"x{u}", 0)) == int(solution.get(f"x{v}", 0)):
                violations.append(f"nodes ({u!r}, {v!r}) were not separated")
        for pair in biz.get("must_group_together") or []:
            u, v = pair[0], pair[1]
            if int(solution.get(f"x{u}", 0)) != int(solution.get(f"x{v}", 0)):
                violations.append(f"nodes ({u!r}, {v!r}) were not grouped together")
        for node, grp in (biz.get("pinned_groups") or {}).items():
            if int(solution.get(f"x{node}", 0)) != int(grp):
                violations.append(
                    f"node {node!r} assigned to {int(solution.get(f'x{node}', 0))}, expected {int(grp)}"
                )
        return {"feasible": len(violations) == 0, "violations": violations}

    def classical_brute_force(self) -> Dict[str, Any]:
        """小規模厳密解（2^n）。n>20 は拒否。"""
        n = len(self.nodes)
        if n > 20:
            raise ValueError("classical_brute_force supports at most 20 nodes")
        best_val = float("-inf")
        best_sol: Dict[str, int] = {}
        fallback_val = float("-inf")
        fallback_sol: Dict[str, int] = {}
        enforce = self.enforce_constraints and bool(
            self.business_constraints or self.constraints
        )

        for mask in range(1 << n):
            sol = {f"x{self.nodes[i]}": (mask >> i) & 1 for i in range(n)}
            val = self.cut_value(sol)
            if val > fallback_val:
                fallback_val = val
                fallback_sol = sol
            if enforce and not self.evaluate_constraints(sol)["feasible"]:
                continue
            if val > best_val:
                best_val = val
                best_sol = sol

        if enforce and not best_sol:
            return {
                "solution": fallback_sol,
                "objective": fallback_val,
                "feasible": False,
                "problem_structurally_infeasible": True,
            }
        return {"solution": best_sol, "objective": best_val, "feasible": True}

    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update(
            {
                "nodes": list(self.nodes),
                "edges": [{"u": u, "v": v, "weight": w} for u, v, w in self.edges],
                "business_constraints": dict(self.business_constraints),
                "enforce_constraints": self.enforce_constraints,
            }
        )
        return base

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MaxCutProblem":
        if "nodes" in data and "edges" in data:
            edges = [(e["u"], e["v"], e.get("weight", 1.0)) for e in data["edges"]]
            return cls(
                nodes=data["nodes"],
                edges=edges,
                metadata=data.get("metadata"),
                business_constraints=data.get("business_constraints"),
                enforce_constraints=bool(data.get("enforce_constraints", False)),
            )
        raise ValueError("MaxCutProblem.from_dict requires nodes and edges")
