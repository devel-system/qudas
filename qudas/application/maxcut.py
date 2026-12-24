"""MaxCut ネットワーク分割アプリケーション Adapter。

業務データ（頂点・辺・重み・分割制約）を既存の `MaxCutProblem` へ変換し、
Algorithm の実行結果 (`QdExperimentResult`) を SDK 非依存の業務出力
（分割グループ・カット値・制約充足・再評価情報）へ復元する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from qudas.problem.maxcut import MaxCutProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    ApplicationAdapter,
    build_common_evaluation,
    register_application_adapter,
)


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
    if (
        isinstance(w, bool)
        or not isinstance(w, (int, float))
        or not math.isfinite(float(w))
    ):
        raise ValueError(f"edges[{idx}] weight must be a finite number, got {w!r}")
    return u, v, float(w)


@register_application_adapter("maxcut.network_partition")
class MaxCutNetworkPartitionAdapter(ApplicationAdapter):
    """MaxCut による 2 グループ・ネットワーク分割アプリケーション Adapter。

    Parameters
    ----------
    constraint_mode : str, default="post_hoc"
        - ``"post_hoc"``: 既存の無制約 `MaxCutProblem` を解き、解取得後に
          業務制約を評価する（制約は最適化問題の内部では強制されない）。
        - ``"constrained"``: 業務制約を `MaxCutProblem` に組み込み
          （構造制約の QUBO ペナルティ化、厳密探索の実行可能領域制限、
          サンプルからの実行可能解選択）、制約充足解を探索する。

    Examples
    --------
    >>> from qudas.application import MaxCutNetworkPartitionAdapter
    >>> adapter = MaxCutNetworkPartitionAdapter()
    >>> app_input = {
    ...     "nodes": ["a", "b", "c"],
    ...     "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}, {"u": "c", "v": "a"}],
    ... }
    >>> out = adapter.execute(app_input, "classical.exact")
    >>> out["cut_value"]
    2.0
    """

    adapter_id = "maxcut.network_partition"
    problem_id = "maxcut"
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
        """業務グラフ入力を解き、分割グループとカット値を返す。

        Parameters
        ----------
        app_input :
            ``nodes`` / ``edges`` （任意で ``constraints``）を含む dict。
        algorithm :
            文字列 ID または ``QdAlgorithm``。既定は ``"classical.exact"``。
        constraint_mode :
            呼び出し時だけ ``post_hoc`` / ``constrained`` を上書きする。
        **params :
            Algorithm へ転送（例: QAOA の ``backend`` / ``p`` / ``seed``）。

        Returns
        -------
        dict
            ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``groups`` … ``group_a`` / ``group_b``
            - ``assignment`` … 頂点 → 0/1
            - ``cut_value`` / ``cut_edges``
            - ``feasibility`` / ``constraint_checks``
            - ``evaluation`` … 再評価・algorithm / backend / timing など

            完全な必須キー一覧は ``self.output_schema``。

        Examples
        --------
        >>> from qudas.application import MaxCutNetworkPartitionAdapter
        >>> adapter = MaxCutNetworkPartitionAdapter()
        >>> app_input = {
        ...     "nodes": ["a", "b", "c"],
        ...     "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}],
        ... }
        >>> out = adapter.execute(
        ...     app_input, "classical.exact", constraint_mode="post_hoc"
        ... )
        >>> out["cut_value"], out["groups"]
        (2.0, {'group_a': ['a', 'c'], 'group_b': ['b']})

        Gate SDK が必要な QAOA 例:

        >>> out_qaoa = adapter.execute(  # doctest: +SKIP
        ...     app_input, "qaoa.qiskit", backend="pennylane", p=1, seed=0
        ... )
        >>> out_qaoa["cut_value"]  # doctest: +SKIP
        """
        if constraint_mode is not None and constraint_mode != self.constraint_mode:
            tmp = MaxCutNetworkPartitionAdapter(constraint_mode=constraint_mode)
            return tmp.execute(app_input, algorithm, **params)
        return super().execute(app_input, algorithm, **params)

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
            if (
                isinstance(min_group, bool)
                or not isinstance(min_group, int)
                or min_group < 0
            ):
                errors.append("constraints.min_group_size must be non-negative int")
            elif 2 * min_group > len(nodes):
                errors.append(
                    f"constraints.min_group_size={min_group} is infeasible for {len(nodes)} nodes"
                )

        min_cut = cons.get("min_cut_weight")
        if min_cut is not None:
            if (
                isinstance(min_cut, bool)
                or not isinstance(min_cut, (int, float))
                or not math.isfinite(float(min_cut))
            ):
                errors.append("constraints.min_cut_weight must be a finite number")

        sep_pairs = set()
        for idx, pair in enumerate(cons.get("must_separate") or []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(
                    f"constraints.must_separate[{idx}] must be 2-element pair"
                )
                continue
            u, v = pair[0], pair[1]
            if u not in seen_nodes or v not in seen_nodes:
                errors.append(
                    f"constraints.must_separate[{idx}] references unknown node {pair!r}"
                )
                continue
            if u == v:
                errors.append(
                    f"constraints.must_separate[{idx}] cannot separate node {u!r} from itself"
                )
                continue
            sep_pairs.add(frozenset((str(u), str(v))))

        tog_pairs = set()
        for idx, pair in enumerate(cons.get("must_group_together") or []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(
                    f"constraints.must_group_together[{idx}] must be 2-element pair"
                )
                continue
            u, v = pair[0], pair[1]
            if u not in seen_nodes or v not in seen_nodes:
                errors.append(
                    f"constraints.must_group_together[{idx}] references unknown node {pair!r}"
                )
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
                    errors.append(
                        f"constraints.pinned_groups references unknown node {k!r}"
                    )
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
                    if (
                        a in pinned_str
                        and b in pinned_str
                        and pinned_str[a] == pinned_str[b]
                    ):
                        errors.append(
                            f"Contradictory constraints: pinned_groups places ({a}, {b}) "
                            "in same group despite must_separate"
                        )
            for pair in tog_pairs:
                if len(pair) == 2:
                    a, b = tuple(pair)
                    if (
                        a in pinned_str
                        and b in pinned_str
                        and pinned_str[a] != pinned_str[b]
                    ):
                        errors.append(
                            f"Contradictory constraints: pinned_groups places ({a}, {b}) "
                            "in different groups despite must_group_together"
                        )

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> MaxCutProblem:
        nodes = list(app_input["nodes"])
        parsed_edges = [
            _parse_edge(edge, idx)
            for idx, edge in enumerate(app_input.get("edges") or [])
        ]
        constraints = dict(app_input.get("constraints") or {})
        enforce = self.constraint_mode == "constrained"
        # 既存の MaxCutProblem.from_edge_list を再利用（QUBO 変換の重複実装を行わない）
        problem = MaxCutProblem.from_edge_list(
            parsed_edges,
            nodes=nodes,
            business_constraints=constraints if enforce else None,
            enforce_constraints=enforce,
        )
        problem.metadata = {
            **dict(problem.metadata or {}),
            **dict(app_input.get("metadata") or {}),
            "application": {
                "adapter_id": self.adapter_id,
                "constraints": constraints,
                "constraint_mode": self.constraint_mode,
                "constraint_enforcement": (
                    "in_problem_constraints" if enforce else "post_hoc_evaluation_only"
                ),
            },
        }
        return problem

    @staticmethod
    def analyze_problem_feasibility(
        nodes: List[Any],
        edges: List[Tuple[Any, Any, float]],
        constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        """業務制約の同時充足可能性（問題自体の構造的実行可能性）を独立判定する。"""
        if not constraints:
            return {"structurally_feasible": True, "conflicts": [], "reason": "ok"}

        conflicts: List[str] = []
        node_strs = [str(n) for n in nodes]
        n_nodes = len(node_strs)
        node_set = set(node_strs)

        # Union-Find for must_group_together
        parent = {s: s for s in node_strs}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for pair in constraints.get("must_group_together") or []:
            u, v = str(pair[0]), str(pair[1])
            if u in node_set and v in node_set:
                union(u, v)

        comp_sizes: Dict[str, int] = {}
        for s in node_strs:
            r = find(s)
            comp_sizes[r] = comp_sizes.get(r, 0) + 1

        # pinned_groups per component
        comp_pinned: Dict[str, int] = {}
        for k, grp in (constraints.get("pinned_groups") or {}).items():
            ks = str(k)
            if ks not in node_set:
                continue
            r = find(ks)
            g = int(grp)
            if r in comp_pinned and comp_pinned[r] != g:
                conflicts.append(
                    f"pinned_groups conflict via must_group_together on component of {ks!r}"
                )
            else:
                comp_pinned[r] = g

        # Component graph for must_separate (2-coloring check)
        comp_adj: Dict[str, set] = {r: set() for r in comp_sizes}
        for pair in constraints.get("must_separate") or []:
            u, v = str(pair[0]), str(pair[1])
            if u not in node_set or v not in node_set:
                continue
            ru, rv = find(u), find(v)
            if ru == rv:
                conflicts.append(
                    f"must_separate ({u!r}, {v!r}) contradicts must_group_together"
                )
            else:
                comp_adj[ru].add(rv)
                comp_adj[rv].add(ru)

        # Bipartite 2-coloring of component graph
        comp_color: Dict[str, Optional[int]] = {}
        comp_cc: Dict[str, int] = {}
        free_components: List[Tuple[int, int]] = []
        fixed_a = 0
        fixed_b = 0
        cc_idx = 0

        from collections import deque

        for root in comp_sizes:
            if root in comp_color:
                continue
            # BFS connected component of components
            cc_idx += 1
            queue = deque([root])
            comp_color[root] = 0
            comp_cc[root] = cc_idx
            cc_nodes = [root]
            bipartite_ok = True
            while queue:
                cur = queue.popleft()
                for nxt in comp_adj[cur]:
                    if nxt not in comp_color:
                        comp_color[nxt] = 1 - comp_color[cur]  # type: ignore[operator]
                        comp_cc[nxt] = cc_idx
                        cc_nodes.append(nxt)
                        queue.append(nxt)
                    elif comp_color[nxt] == comp_color[cur]:
                        bipartite_ok = False
                        conflicts.append(
                            "must_separate constraints form an odd cycle (not 2-partitionable)"
                        )
                        break
                if not bipartite_ok:
                    break

            if not bipartite_ok:
                continue

            # Check pinned consistency within this connected component
            side0_sz = sum(comp_sizes[r] for r in cc_nodes if comp_color[r] == 0)
            side1_sz = sum(comp_sizes[r] for r in cc_nodes if comp_color[r] == 1)
            orientations_possible = []
            for flip in (0, 1):
                ok = True
                for r in cc_nodes:
                    if r in comp_pinned:
                        assigned = comp_color[r] ^ flip  # type: ignore[operator]
                        if assigned != comp_pinned[r]:
                            ok = False
                            break
                if ok:
                    orientations_possible.append(flip)

            if not orientations_possible:
                conflicts.append(
                    "pinned_groups and must_separate/must_group_together cannot be satisfied together"
                )
            elif len(orientations_possible) == 1:
                flip = orientations_possible[0]
                if flip == 0:
                    fixed_a += side0_sz
                    fixed_b += side1_sz
                else:
                    fixed_a += side1_sz
                    fixed_b += side0_sz
            else:
                free_components.append((side0_sz, side1_sz))

        # Check min_group_size feasibility via DP over free components
        min_group = constraints.get("min_group_size")
        if min_group is not None and not conflicts:
            req_sz = int(min_group)
            if 2 * req_sz > n_nodes:
                conflicts.append(
                    f"min_group_size={req_sz} impossible for {n_nodes} nodes"
                )
            else:
                possible_a = {fixed_a}
                for s0, s1 in free_components:
                    possible_a = {a + s0 for a in possible_a} | {
                        a + s1 for a in possible_a
                    }
                if not any(req_sz <= a <= n_nodes - req_sz for a in possible_a):
                    conflicts.append(
                        f"min_group_size={req_sz} cannot be satisfied under forced grouping/pinning constraints"
                    )

        # Check min_cut_weight upper bound & exact small-n check
        min_cut = constraints.get("min_cut_weight")
        proof_scope = "exact"
        if min_cut is not None and not conflicts:
            req_cut = float(min_cut)
            # 健全な必要条件上界: 同一グループ強制辺を除外し、分離強制された負辺は加算
            max_ub = 0.0
            for u, v, w in edges:
                ru, rv = find(str(u)), find(str(v))
                if ru == rv:
                    continue
                if ru in comp_pinned and rv in comp_pinned:
                    if comp_pinned[ru] == comp_pinned[rv]:
                        continue
                    # 異なるグループに固定された辺は必ずカットされる
                    max_ub += w
                    continue
                if ru in comp_cc and rv in comp_cc and comp_cc[ru] == comp_cc[rv]:
                    if comp_color.get(ru) == comp_color.get(rv):
                        continue
                    # 同一連結成分で異色なら必ず分離される
                    max_ub += w
                    continue
                if w > 0:
                    max_ub += w
            if max_ub < req_cut - 1e-9:
                conflicts.append(
                    f"min_cut_weight={req_cut} exceeds maximum achievable cut weight ({max_ub})"
                )
                proof_scope = "necessary_bound_violated"
            elif n_nodes <= 14:
                # Exact check on small graphs
                tmp_prob = MaxCutProblem(
                    nodes=nodes,
                    edges=edges,
                    business_constraints=constraints,
                    enforce_constraints=True,
                )
                bf = tmp_prob.classical_brute_force()
                if not bf.get("feasible", False):
                    conflicts.append(
                        f"no partition achieves min_cut_weight={req_cut} while satisfying structural constraints"
                    )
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
        node_assignment: Dict[str, int],
        cut_val: float,
        constraints: Dict[str, Any],
        nodes: List[Any],
    ) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []
        violations: List[str] = []

        if (
            "min_cut_weight" in constraints
            and constraints["min_cut_weight"] is not None
        ):
            req = float(constraints["min_cut_weight"])
            passed = cut_val >= req - 1e-9
            checks.append(
                {
                    "name": "min_cut_weight",
                    "passed": passed,
                    "required": req,
                    "actual": cut_val,
                }
            )
            if not passed:
                violations.append(f"cut_value {cut_val} < min_cut_weight {req}")

        if (
            "min_group_size" in constraints
            and constraints["min_group_size"] is not None
        ):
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
            checks.append(
                {"name": f"must_separate[{idx}]", "pair": [u, v], "passed": passed}
            )
            if not passed:
                violations.append(f"nodes ({u!r}, {v!r}) were not separated")

        for idx, pair in enumerate(constraints.get("must_group_together") or []):
            u, v = pair[0], pair[1]
            passed = node_assignment[str(u)] == node_assignment[str(v)]
            checks.append(
                {
                    "name": f"must_group_together[{idx}]",
                    "pair": [u, v],
                    "passed": passed,
                }
            )
            if not passed:
                violations.append(f"nodes ({u!r}, {v!r}) were not grouped together")

        for k, grp in (constraints.get("pinned_groups") or {}).items():
            passed = node_assignment[str(k)] == int(grp)
            checks.append(
                {
                    "name": f"pinned_group[{k}]",
                    "node": k,
                    "expected": int(grp),
                    "passed": passed,
                }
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
        feas_info = self.analyze_problem_feasibility(
            list(problem.nodes), list(problem.edges), constraints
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
        enforcement_mode = (
            "in_problem_constraints" if enforced else "post_hoc_evaluation_only"
        )
        is_exact_alg = result.algorithm in ("classical.exact", "annealing.dimod_exact")
        constrained_optimal_certified = bool(overall_feasible and is_exact_alg)

        reported_obj = (
            float(result.problem_objective)
            if result.problem_objective is not None
            else (
                float(result.objective_value)
                if result.objective_value is not None
                else cut_val
            )
        )

        # 既存の cut_edges と独立再計算の整合性
        recomputed_cut = sum(float(e["weight"]) for e in cut_edges)
        violations = biz_cons["violations"] + [
            str(v) for v in (reeval.get("constraints", {}).get("violations") or [])
        ]
        if structurally_feasible is False:
            for cmsg in feas_info["conflicts"]:
                if cmsg not in violations:
                    violations.append(cmsg)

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
                "reevaluated_cut_value": cut_val,
                "independent_cut_value": recomputed_cut,
                "objective_consistent": (
                    abs(reported_obj - cut_val) <= 1e-6
                    and abs(recomputed_cut - cut_val) <= 1e-6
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
