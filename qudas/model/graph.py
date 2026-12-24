"""Conversion Graph: 形式ノードと変換エッジによる経路探索。

ArtifactConverterRegistry（Pipeline Artifact 専用）とは責務を分離する。
既存 exchange.capabilities の宣言と同期して利用する。
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .conversion import ConversionError, ConversionReport
from .schema import ConversionKind

ConverterFn = Callable[[Any], Any]
LossInspectorFn = Callable[[Any, Any], List[Dict[str, Any]]]


_KIND_RANK = {
    ConversionKind.LOSSLESS: 0,
    ConversionKind.PROBLEM_LEVEL: 1,
    ConversionKind.APPROXIMATE: 2,
    ConversionKind.UNSUPPORTED: 3,
}


def weakest_kind(kinds: Iterable[ConversionKind]) -> ConversionKind:
    """経路全体の kind = 構成エッジの最弱。"""
    worst = ConversionKind.LOSSLESS
    for k in kinds:
        if isinstance(k, str):
            k = ConversionKind(k)
        if _KIND_RANK[k] > _KIND_RANK[worst]:
            worst = k
    return worst


def _extract_qubo_dropped_constant(obj: Any, source_fmt: str) -> float:
    """``source_fmt`` オブジェクトを定数項を持たない ``qubo`` dict へ射影する際に落ちる定数項を返す。"""
    src = source_fmt.lower()
    if src == "annealing_ir":
        return float(getattr(obj, "offset", 0.0) or 0.0)
    if src == "dimod_bqm":
        vt = str(getattr(getattr(obj, "vartype", None), "name", "")).upper()
        if vt == "SPIN":
            c0 = float(getattr(obj, "offset", 0.0) or 0.0)
            h_sum = sum(float(v) for v in (getattr(obj, "linear", None) or {}).values())
            j_sum = sum(
                float(v) for v in (getattr(obj, "quadratic", None) or {}).values()
            )
            return c0 - h_sum + j_sum
        return float(getattr(obj, "offset", 0.0) or 0.0)
    if src == "ising" and isinstance(obj, dict):
        c0 = float(obj.get("offset") or 0.0)
        h_sum = sum(float(v) for v in (obj.get("linear") or {}).values())
        j_sum = sum(float(v) for v in (obj.get("quadratic") or {}).values())
        return c0 - h_sum + j_sum
    if src == "pyqubo":
        try:
            compiled_pq = obj.compile() if hasattr(obj, "compile") else obj
            bqm_pq = compiled_pq.to_bqm()
            vt_pq = str(getattr(getattr(bqm_pq, "vartype", None), "name", "")).upper()
            if vt_pq == "SPIN":
                c0 = float(getattr(bqm_pq, "offset", 0.0) or 0.0)
                h_sum = sum(
                    float(v) for v in (getattr(bqm_pq, "linear", None) or {}).values()
                )
                j_sum = sum(
                    float(v)
                    for v in (getattr(bqm_pq, "quadratic", None) or {}).values()
                )
                return c0 - h_sum + j_sum
            return float(getattr(bqm_pq, "offset", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0
    if src == "amplify" and hasattr(obj, "as_dict"):
        try:
            return float(obj.as_dict().get((), 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0
    if src == "sympy":
        try:
            import sympy  # type: ignore

            if isinstance(obj, sympy.core.expr.Expr):
                cdict = sympy.expand(obj).as_coefficients_dict()
                return float(cdict.get(1, 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0
    if src == "pulp":
        try:
            return float(
                getattr(getattr(obj, "objective", None), "constant", 0.0) or 0.0
            )
        except Exception:  # noqa: BLE001
            return 0.0
    return 0.0


def _extract_variable_names(obj: Any, fmt: str) -> Optional[set]:
    """既知のアニーリングモデルから変数名集合を抽出する（変数欠落検知用）。"""
    f = fmt.lower()
    try:
        if f == "qubo" and isinstance(obj, dict):
            return {str(k) for pair in obj for k in pair}
        if f == "annealing_ir" and hasattr(obj, "qubo"):
            return {str(k) for pair in obj.qubo for k in pair}
        if f == "dimod_bqm" and hasattr(obj, "variables"):
            return {str(v) for v in obj.variables}
        if f == "ising" and isinstance(obj, dict):
            vs = {str(k) for k in (obj.get("linear") or {})}
            for u, v in obj.get("quadratic") or {}:
                vs.add(str(u))
                vs.add(str(v))
            return vs
    except Exception:  # noqa: BLE001
        return None
    return None


def _count_gate_measurements(obj: Any, fmt: str) -> Optional[int]:
    """既知のゲート回路オブジェクトから測定命令数を取得する（測定情報欠落検知用）。"""
    f = fmt.lower()
    try:
        if f == "qd_algorithm_ir" and hasattr(obj, "gates"):
            return sum(1 for g in obj.gates if getattr(g, "gate", "") == "measure")
        if f == "qiskit" and hasattr(obj, "data"):
            cnt = 0
            for item in obj.data:
                inst = (
                    item[0]
                    if isinstance(item, tuple)
                    else getattr(item, "operation", item)
                )
                if getattr(inst, "name", "") == "measure":
                    cnt += 1
            return cnt
    except Exception:  # noqa: BLE001
        return None
    return None


@dataclass
class ConversionEdge:
    source: str
    target: str
    kind: ConversionKind
    converter: Optional[ConverterFn] = None
    notes: str = ""
    available: bool = True
    edge_id: Optional[str] = None
    may_drop_constant: bool = False
    loss_inspector: Optional[LossInspectorFn] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "kind": (
                self.kind.value if isinstance(self.kind, ConversionKind) else self.kind
            ),
            "notes": self.notes,
            "available": self.available,
            "edge_id": self.edge_id,
            "has_converter": self.converter is not None,
            "may_drop_constant": self.may_drop_constant,
        }


@dataclass
class ConversionPath:
    formats: List[str]
    edges: List[ConversionEdge]
    kind: ConversionKind

    @property
    def has_potential_loss(self) -> bool:
        return any(e.may_drop_constant for e in self.edges)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "formats": list(self.formats),
            "kind": self.kind.value,
            "declared_kind": self.kind.value,
            "edges": [e.to_dict() for e in self.edges],
            "hops": max(0, len(self.formats) - 1),
            "has_potential_loss": self.has_potential_loss,
        }


@dataclass
class ConversionGraph:
    """形式間変換グラフ。"""

    _edges: Dict[Tuple[str, str], ConversionEdge] = field(default_factory=dict)
    _adj: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))

    def register(
        self,
        source: str,
        target: str,
        kind: ConversionKind,
        converter: Optional[ConverterFn] = None,
        notes: str = "",
        available: bool = True,
        edge_id: Optional[str] = None,
        overwrite: bool = False,
        may_drop_constant: Optional[bool] = None,
        loss_inspector: Optional[LossInspectorFn] = None,
    ) -> None:
        source_l, target_l = source.lower(), target.lower()
        key = (source_l, target_l)
        if key in self._edges and not overwrite:
            raise ValueError(f"Conversion already registered: {source_l} -> {target_l}")
        if isinstance(kind, str):
            kind = ConversionKind(kind)
        if may_drop_constant is None:
            may_drop_constant = target_l == "qubo" and source_l in (
                "annealing_ir",
                "dimod_bqm",
                "ising",
                "pyqubo",
                "amplify",
                "sympy",
                "pulp",
            )
        edge = ConversionEdge(
            source=source_l,
            target=target_l,
            kind=kind,
            converter=converter,
            notes=notes,
            available=available,
            edge_id=edge_id or f"{source_l}->{target_l}",
            may_drop_constant=bool(may_drop_constant),
            loss_inspector=loss_inspector,
        )
        if key not in self._edges:
            self._adj[source_l].append(target_l)
        self._edges[key] = edge

    def unregister(self, source: str, target: str) -> None:
        key = (source.lower(), target.lower())
        edge = self._edges.pop(key, None)
        if edge and edge.target in self._adj.get(edge.source, []):
            self._adj[edge.source] = [
                t for t in self._adj[edge.source] if t != edge.target
            ]

    def has_edge(self, source: str, target: str) -> bool:
        return (source.lower(), target.lower()) in self._edges

    def get_edge(self, source: str, target: str) -> Optional[ConversionEdge]:
        return self._edges.get((source.lower(), target.lower()))

    def formats(self) -> List[str]:
        nodes = set()
        for s, t in self._edges:
            nodes.add(s)
            nodes.add(t)
        return sorted(nodes)

    def list_edges(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self._edges.values()]

    def can_convert(self, source: str, target: str) -> ConversionReport:
        paths = self.find_paths(source, target, max_paths=1)
        if not paths:
            return ConversionReport.unsupported(
                source.lower(),
                target.lower(),
                "No conversion path in ConversionGraph",
            )
        path = paths[0]
        if path.kind == ConversionKind.UNSUPPORTED:
            return ConversionReport.unsupported(
                source.lower(),
                target.lower(),
                "Path contains unsupported edge",
                constraints=[e.notes for e in path.edges],
            )
        unavailable = [e for e in path.edges if not e.available]
        if unavailable:
            return ConversionReport.unsupported(
                source.lower(),
                target.lower(),
                "Path contains unavailable conversion",
                constraints=[e.notes for e in unavailable],
            )
        details = path.to_dict()
        details["path_kind"] = path.kind.value
        details["exact_energy_preserved"] = (
            path.kind == ConversionKind.LOSSLESS and not path.has_potential_loss
        )
        details["optimal_solution_preserved"] = path.kind == ConversionKind.LOSSLESS
        return ConversionReport(
            kind=path.kind,
            source=source.lower(),
            target=target.lower(),
            success=True,
            message=f"path={' -> '.join(path.formats)}",
            details=details,
        )

    def find_paths(
        self,
        source: str,
        target: str,
        *,
        max_hops: int = 6,
        max_paths: int = 8,
        allow_unavailable: bool = False,
    ) -> List[ConversionPath]:
        """BFS で短い経路を列挙（安全な経路を取りこぼさないよう十分に収集してから整列）。"""
        source_l, target_l = source.lower(), target.lower()
        if source_l == target_l:
            return [
                ConversionPath(
                    formats=[source_l],
                    edges=[],
                    kind=ConversionKind.LOSSLESS,
                )
            ]

        collect_limit = max(int(max_paths) * 8, 64)
        paths: List[ConversionPath] = []
        queue: deque = deque([(source_l, [source_l], [])])
        while queue and len(paths) < collect_limit:
            node, node_path, edge_path = queue.popleft()
            if len(node_path) - 1 >= max_hops:
                continue
            for nxt in self._adj.get(node, []):
                if nxt in node_path:
                    continue
                edge = self._edges[(node, nxt)]
                if not allow_unavailable and (
                    not edge.available or edge.kind == ConversionKind.UNSUPPORTED
                ):
                    continue
                new_nodes = node_path + [nxt]
                new_edges = edge_path + [edge]
                if nxt == target_l:
                    paths.append(
                        ConversionPath(
                            formats=new_nodes,
                            edges=new_edges,
                            kind=weakest_kind(e.kind for e in new_edges),
                        )
                    )
                    if len(paths) >= collect_limit:
                        break
                else:
                    queue.append((nxt, new_nodes, new_edges))
        # 短い経路・より lossless・定数項欠落リスクの低い経路を優先
        paths.sort(
            key=lambda p: (
                len(p.formats),
                _KIND_RANK[p.kind],
                1 if p.has_potential_loss else 0,
            )
        )
        return paths[:max_paths]

    def select_path(
        self,
        source: str,
        target: str,
        prefer: str = "shortest",
    ) -> Optional[ConversionPath]:
        paths = self.find_paths(source, target, max_paths=32)
        if not paths:
            return None
        if prefer == "lossless":
            exact_lossless = [
                p
                for p in paths
                if p.kind == ConversionKind.LOSSLESS and not p.has_potential_loss
            ]
            if exact_lossless:
                return exact_lossless[0]
            lossless = [p for p in paths if p.kind == ConversionKind.LOSSLESS]
            return lossless[0] if lossless else paths[0]
        return paths[0]

    def convert(
        self,
        obj: Any,
        source: str,
        target: str,
        *,
        prefer: str = "shortest",
    ) -> Tuple[Any, ConversionReport]:
        path = self.select_path(source, target, prefer=prefer)
        if path is None:
            report = ConversionReport.unsupported(
                source.lower(), target.lower(), "No conversion path"
            )
            raise ConversionError(report.message, report)
        if path.kind == ConversionKind.UNSUPPORTED:
            report = ConversionReport.unsupported(
                source.lower(), target.lower(), "Unsupported conversion path"
            )
            raise ConversionError(report.message, report)

        current = obj
        net_dropped_constant: float = 0.0
        abs_dropped_constant: float = 0.0
        constant_shifts: List[Dict[str, Any]] = []
        losses: List[Dict[str, Any]] = []
        edge_records: List[Dict[str, Any]] = []
        edge_runtime_kinds: List[ConversionKind] = []
        has_measurement_loss = False
        has_variable_loss = False

        for idx, edge in enumerate(path.edges):
            if not edge.available:
                report = ConversionReport.unsupported(
                    edge.source, edge.target, edge.notes or "unavailable"
                )
                raise ConversionError(report.message, report)
            if edge.converter is None:
                report = ConversionReport(
                    kind=edge.kind,
                    source=edge.source,
                    target=edge.target,
                    success=False,
                    message=f"No callable converter for {edge.source} -> {edge.target}",
                )
                raise ConversionError(report.message, report)

            before_obj = current
            edge_losses: List[Dict[str, Any]] = []
            edge_dropped: float = 0.0

            if edge.target == "qubo":
                edge_dropped = _extract_qubo_dropped_constant(before_obj, edge.source)

            after_obj = edge.converter(before_obj)

            # カスタム loss_inspector が登録されている場合は検査結果を取り込む
            if edge.loss_inspector is not None:
                inspected = edge.loss_inspector(before_obj, after_obj) or []
                for item in inspected:
                    loss_entry = dict(item)
                    loss_entry.setdefault("edge", f"{edge.source}->{edge.target}")
                    loss_entry.setdefault("edge_index", idx)
                    loss_entry.setdefault("source", edge.source)
                    loss_entry.setdefault("target", edge.target)
                    if loss_entry.get("loss_type") == "constant_offset":
                        amt = float(loss_entry.get("amount", 0.0) or 0.0)
                        if abs(edge_dropped) <= 1e-9 and abs(amt) > 1e-9:
                            edge_dropped = amt
                        continue
                    edge_losses.append(loss_entry)

            # 定数項欠落の記録（非ゼロのみ。ゼロは完全保存として区別する）
            if abs(edge_dropped) > 1e-9:
                sign_label = "subtracted" if edge_dropped > 0 else "added"
                norm_rule = (
                    f"E_{edge.target}(x) = E_{edge.source}(x) - ({float(edge_dropped)})"
                )
                shift_rec = {
                    "edge": f"{edge.source}->{edge.target}",
                    "edge_index": idx,
                    "source": edge.source,
                    "target": edge.target,
                    "dropped_constant": float(edge_dropped),
                    "energy_shift": float(-edge_dropped),
                    "sign": sign_label,
                    "normalization_rule": norm_rule,
                }
                constant_shifts.append(shift_rec)
                net_dropped_constant += float(edge_dropped)
                abs_dropped_constant += abs(float(edge_dropped))
                edge_losses.append(
                    {
                        "loss_type": "constant_offset",
                        "edge": f"{edge.source}->{edge.target}",
                        "edge_index": idx,
                        "source": edge.source,
                        "target": edge.target,
                        "amount": float(edge_dropped),
                        "energy_shift": float(-edge_dropped),
                        "sign": sign_label,
                        "normalization_rule": norm_rule,
                    }
                )

            # 変数欠落チェック（同一ドメインのアニーリング表現間）
            before_vars = _extract_variable_names(before_obj, edge.source)
            after_vars = _extract_variable_names(after_obj, edge.target)
            if before_vars is not None and after_vars is not None:
                missing_vars = sorted(before_vars - after_vars)
                if missing_vars:
                    has_variable_loss = True
                    edge_losses.append(
                        {
                            "loss_type": "variable_dropped",
                            "edge": f"{edge.source}->{edge.target}",
                            "edge_index": idx,
                            "source": edge.source,
                            "target": edge.target,
                            "dropped_variables": missing_vars,
                        }
                    )

            # 測定命令欠落チェック（ゲート表現間）
            before_meas = _count_gate_measurements(before_obj, edge.source)
            after_meas = _count_gate_measurements(after_obj, edge.target)
            if (
                before_meas is not None
                and after_meas is not None
                and after_meas < before_meas
            ):
                has_measurement_loss = True
                edge_losses.append(
                    {
                        "loss_type": "measurement_dropped",
                        "edge": f"{edge.source}->{edge.target}",
                        "edge_index": idx,
                        "source": edge.source,
                        "target": edge.target,
                        "before_measurements": before_meas,
                        "after_measurements": after_meas,
                    }
                )

            if edge.kind == ConversionKind.APPROXIMATE:
                edge_losses.append(
                    {
                        "loss_type": "approximate_edge",
                        "edge": f"{edge.source}->{edge.target}",
                        "edge_index": idx,
                        "source": edge.source,
                        "target": edge.target,
                        "notes": edge.notes,
                    }
                )
            elif edge.kind == ConversionKind.PROBLEM_LEVEL:
                edge_losses.append(
                    {
                        "loss_type": "problem_level_edge",
                        "edge": f"{edge.source}->{edge.target}",
                        "edge_index": idx,
                        "source": edge.source,
                        "target": edge.target,
                        "notes": edge.notes,
                    }
                )

            # エッジ単位の実行時区分
            edge_has_shift = abs(edge_dropped) > 1e-9
            edge_has_meas_drop = any(
                l.get("loss_type") == "measurement_dropped" for l in edge_losses
            )
            edge_runtime_kind = edge.kind
            if edge.kind == ConversionKind.LOSSLESS and (
                edge_has_shift or edge_has_meas_drop
            ):
                edge_runtime_kind = ConversionKind.APPROXIMATE

            if edge.kind == ConversionKind.APPROXIMATE or edge_has_meas_drop:
                edge_sem = "approximate"
                edge_energy_ok = False
                edge_argmin_ok = False
            elif edge.kind == ConversionKind.PROBLEM_LEVEL:
                edge_sem = "problem_level"
                edge_energy_ok = False
                edge_argmin_ok = False
            elif edge_has_shift:
                edge_sem = "constant_shift_only"
                edge_energy_ok = False
                edge_argmin_ok = True
            else:
                edge_sem = "exact_energy"
                edge_energy_ok = True
                edge_argmin_ok = True

            edge_runtime_kinds.append(edge_runtime_kind)
            losses.extend(edge_losses)
            edge_records.append(
                {
                    **edge.to_dict(),
                    "edge_index": idx,
                    "declared_kind": edge.kind.value,
                    "runtime_kind": edge_runtime_kind.value,
                    "semantic_equivalence": edge_sem,
                    "energy_preserved": edge_energy_ok,
                    "argmin_preserved": edge_argmin_ok,
                    "constant_offset_dropped": float(edge_dropped),
                    "losses": edge_losses,
                }
            )
            current = after_obj

        details = path.to_dict()
        details["edges"] = edge_records
        details["declared_kind"] = path.kind.value
        details["losses"] = losses
        details["constant_shifts"] = constant_shifts

        constraints: List[str] = []
        has_constant_shift = len(constant_shifts) > 0
        net_shift_nonzero = abs(net_dropped_constant) > 1e-9
        shifts_canceled = has_constant_shift and not net_shift_nonzero
        has_general_approx = (
            any(e.kind == ConversionKind.APPROXIMATE for e in path.edges)
            or has_measurement_loss
        )
        has_problem_level = any(
            e.kind == ConversionKind.PROBLEM_LEVEL for e in path.edges
        )
        has_intermediate_loss = any(
            int(l.get("edge_index", len(path.edges) - 1)) < len(path.edges) - 1
            for l in losses
        )

        # 経路全体の区分と意味保存の合成（格上げ禁止・相殺の隠蔽禁止）
        report_kind = weakest_kind([path.kind, *edge_runtime_kinds])
        if has_general_approx:
            report_kind = ConversionKind.APPROXIMATE
            semantic_eq = "approximate"
            energy_lossless = False
            argmin_preserved = False
        elif has_problem_level:
            report_kind = ConversionKind.PROBLEM_LEVEL
            semantic_eq = "problem_level"
            energy_lossless = False
            argmin_preserved = False
        elif has_constant_shift:
            # 定数シフトのみ: 最適解 (argmin) は保存されるが絶対エネルギー値は保存しない
            # 既存 API 互換のため kind は APPROXIMATE としつつ semantic_equivalence="constant_shift_only" で明確に区別
            if report_kind == ConversionKind.LOSSLESS:
                report_kind = ConversionKind.APPROXIMATE
            semantic_eq = "constant_shift_only"
            energy_lossless = False
            argmin_preserved = True
        elif report_kind == ConversionKind.LOSSLESS:
            semantic_eq = "exact_energy"
            energy_lossless = True
            argmin_preserved = True
        else:
            semantic_eq = "approximate"
            energy_lossless = False
            argmin_preserved = False

        details["kind"] = report_kind.value
        details["path_kind"] = report_kind.value
        details["semantic_equivalence"] = semantic_eq
        details["energy_lossless"] = energy_lossless
        details["exact_energy_preserved"] = energy_lossless
        details["argmin_preserved"] = argmin_preserved
        details["optimal_solution_preserved"] = argmin_preserved
        details["has_general_approximate"] = has_general_approx
        details["has_intermediate_loss"] = has_intermediate_loss
        details["has_variable_loss"] = has_variable_loss
        details["has_measurement_loss"] = has_measurement_loss

        if has_constant_shift:
            details["constant_offset_dropped"] = float(net_dropped_constant)
            details["cumulative_abs_constant_shift"] = float(abs_dropped_constant)
            details["total_energy_shift"] = float(-net_dropped_constant)
            details["constant_shift_positions"] = [
                s["edge_index"] for s in constant_shifts
            ]
            details["constant_shifts_canceled"] = shifts_canceled
            details["normalization_rule"] = (
                "constant_offset_subtracted: E_target(x) = E_source(x) - constant_offset"
            )
            shift_edges = ", ".join(s["edge"] for s in constant_shifts)
            constraints.append(
                f"constant_offset={net_dropped_constant} dropped across [{shift_edges}]; "
                "use annealing_ir/dimod_bqm to preserve exact energy"
            )
            if shifts_canceled:
                constraints.append(
                    f"multiple non-zero constant shifts canceled in net sum "
                    f"(cumulative_abs={abs_dropped_constant}); intermediate energy loss occurred"
                )
        if has_measurement_loss:
            constraints.append(
                "measurement operations were dropped along conversion path"
            )

        report = ConversionReport(
            kind=report_kind,
            source=source.lower(),
            target=target.lower(),
            success=True,
            message=f"Converted via {' -> '.join(path.formats)}",
            constraints=constraints,
            details=details,
        )
        return current, report

    def safe_convert(
        self,
        obj: Any,
        source: str,
        target: str,
        *,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
        allow_constant_shift: bool = False,
        prefer: str = "lossless",
    ) -> Tuple[Any, ConversionReport]:
        """曖昧変換・情報損失変換を無条件に適用しない安全版 ``convert``。

        - ``UNSUPPORTED`` は常に ``ConversionError``
        - ``APPROXIMATE``（一般近似）は ``allow_approximate=True`` でのみ許可
        - ``PROBLEM_LEVEL`` は ``allow_problem_level=True`` または ``allow_approximate=True`` でのみ許可
        - 定数項を欠落させる変換（最終ターゲットが ``qubo`` の場合だけでなく、
          多段経路の途中で ``qubo`` 等を経由して定数項が欠落する場合も含む）は
          ``allow_constant_shift=True`` または ``allow_approximate=True`` でのみ許可
          （定数差ゼロかつ中間損失なしなら無条件許可）
        """
        path = self.select_path(source, target, prefer=prefer)
        if path is None:
            report = ConversionReport.unsupported(
                source.lower(), target.lower(), "No conversion path"
            )
            raise ConversionError(report.message, report)
        if path.kind == ConversionKind.UNSUPPORTED:
            report = ConversionReport.unsupported(
                source.lower(), target.lower(), "Unsupported conversion path"
            )
            raise ConversionError(report.message, report)
        if path.kind == ConversionKind.APPROXIMATE and not allow_approximate:
            report = ConversionReport(
                kind=path.kind,
                source=source.lower(),
                target=target.lower(),
                success=False,
                message=(
                    f"Refusing automatic APPROXIMATE conversion {source} -> {target} "
                    "without allow_approximate=True"
                ),
            )
            raise ConversionError(report.message, report)
        if path.kind == ConversionKind.PROBLEM_LEVEL and not (
            allow_problem_level or allow_approximate
        ):
            report = ConversionReport(
                kind=path.kind,
                source=source.lower(),
                target=target.lower(),
                success=False,
                message=(
                    f"Refusing automatic PROBLEM_LEVEL conversion {source} -> {target} "
                    "without allow_problem_level=True"
                ),
            )
            raise ConversionError(report.message, report)
        converted, report = self.convert(obj, source, target, prefer=prefer)

        # 実行時に一般近似（測定欠落等）が発生した場合は allow_approximate=True のみ許可
        if report.details.get("has_general_approximate") and not allow_approximate:
            fail_report = ConversionReport(
                kind=report.kind,
                source=source.lower(),
                target=target.lower(),
                success=False,
                message=(
                    f"Refusing lossy conversion {source} -> {target} "
                    f"(semantic_equivalence={report.semantic_equivalence}) "
                    "without allow_approximate=True"
                ),
                constraints=list(report.constraints),
                details=dict(report.details),
            )
            raise ConversionError(fail_report.message, fail_report)

        # 経路の途中または終端で定数項シフトが発生した場合は明示 opt-in 必須
        has_shift = report.details.get(
            "semantic_equivalence"
        ) == "constant_shift_only" or bool(report.details.get("constant_shifts"))
        if has_shift and not (allow_approximate or allow_constant_shift):
            dropped = report.details.get("constant_offset_dropped")
            fail_report = ConversionReport(
                kind=report.kind,
                source=source.lower(),
                target=target.lower(),
                success=False,
                message=(
                    f"Refusing constant-dropping conversion {source} -> {target} "
                    f"(path={' -> '.join(path.formats)}, "
                    f"constant_offset_dropped={dropped}) without "
                    "allow_constant_shift=True or allow_approximate=True"
                ),
                constraints=list(report.constraints),
                details=dict(report.details),
            )
            raise ConversionError(fail_report.message, fail_report)
        return converted, report


# プロセス共通グラフ（capabilities と同期）
default_conversion_graph = ConversionGraph()


def get_default_graph() -> ConversionGraph:
    return default_conversion_graph
