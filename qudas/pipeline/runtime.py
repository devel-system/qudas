"""Advanced Pipeline Runtime。

QdPipeline（Stable 逐次オーケストレータ）とは分離し、
QdPipelineModel の Branch / Join / Sub-Pipeline / Parallel / Loop を解釈する。

分散 Scheduler は実装しない。Parallel は同一プロセス内の論理並列
（任意で ThreadPool）に限定する。
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    check_contract_compatibility,
)
from qudas.model.conversion import ConversionError
from qudas.model.graph import get_default_graph
from qudas.pipeline.artifacts import ArtifactBase
from qudas.pipeline.converter import ArtifactConverterRegistry
from qudas.pipeline.registry import ComponentRegistry, default_registry
from qudas.pipeline.typed import resolve_node_contracts


class PipelineRuntimeError(RuntimeError):
    """Advanced runtime 実行時エラー。"""


@dataclass
class RuntimeState:
    """実行中状態（永続化しない）。"""

    values: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, Any] = field(default_factory=dict)
    branch_choices: Dict[str, str] = field(default_factory=dict)
    iteration: int = 0
    conversion_history: List[Dict[str, Any]] = field(default_factory=list)


def _eval_condition(condition: Dict[str, Any], state: RuntimeState, value: Any) -> bool:
    """単純な条件評価（任意コード実行は禁止）。

    サポート:
      {"path": "context.flag"} -> bool(context['flag'])
      {"path": "value"} -> bool(value)
      {"path": "context.x", "equals": ...}
      {"path": "context.x", "op": "lt"|"le"|"gt"|"ge"|"eq"|"ne", "value": ...}
    """
    path = condition.get("path", "value")
    if path == "value":
        current = value
    elif path.startswith("context."):
        key = path.split(".", 1)[1]
        current = state.context.get(key)
    elif path.startswith("results."):
        key = path.split(".", 1)[1]
        current = state.results.get(key)
    else:
        current = state.values.get(path, value)

    if "equals" in condition:
        return current == condition["equals"]
    op = condition.get("op")
    if op is None:
        return bool(current)
    rhs = condition.get("value")
    if op == "eq":
        return current == rhs
    if op == "ne":
        return current != rhs
    if op == "lt":
        return current < rhs
    if op == "le":
        return current <= rhs
    if op == "gt":
        return current > rhs
    if op == "ge":
        return current >= rhs
    raise PipelineRuntimeError(f"Unsupported condition op: {op}")


class AdvancedPipelineRuntime:
    """QdPipelineModel 向け高度実行エンジン（型付き Contract 検証・安全変換対応）。"""

    SUPPORTED_KINDS = {
        "sequential",
        "loop",
        "branch",
        "join",
        "parallel",
        "graph",
    }

    def __init__(
        self,
        model: Any,
        registry: Optional[ComponentRegistry] = None,
        *,
        parallel_workers: int = 0,
        max_iterations: Optional[int] = None,
        strict_contracts: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
    ) -> None:
        self.model = model
        self.registry = registry or default_registry
        self.parallel_workers = int(parallel_workers)
        self.strict_contracts = bool(strict_contracts)
        self.allow_approximate = bool(allow_approximate)
        self.allow_problem_level = bool(allow_problem_level)
        self._active_conversion_history: List[Dict[str, Any]] = []
        # Loop 安全性: model.control_flow.iterations と max_iterations の小さい方
        cf = model.control_flow
        declared = int(getattr(cf, "iterations", 1) or 1)
        hard_cap = int(
            max_iterations
            if max_iterations is not None
            else (cf.details or {}).get("max_iterations", max(declared, 1))
        )
        if hard_cap < 1:
            raise ValueError("max_iterations must be >= 1")
        self.max_iterations = hard_cap
        self.iterations = min(declared, hard_cap) if cf.kind == "loop" else 1
        if cf.kind == "loop" and declared > hard_cap:
            # 明示ループでも安全上限を適用
            self.iterations = hard_cap

    def validate(self) -> List[str]:
        errors: List[str] = []
        kind = self.model.control_flow.kind
        if kind not in self.SUPPORTED_KINDS:
            errors.append(f"Unsupported control_flow.kind={kind!r}")
        errors.extend(self.model.validate(self.registry))
        # model.validate が古い schema-only を返す場合に備えフィルタ
        errors = [e for e in errors if "schema-only" not in e]
        return errors

    def validate_contracts(self):
        return self.model.validate_contracts(
            registry=self.registry,
            strict=self.strict_contracts,
            allow_approximate=self.allow_approximate,
            allow_problem_level=self.allow_problem_level,
        )

    def run(
        self,
        X: Any = None,
        y: Any = None,
        mode: str = "optimize",
    ) -> Any:
        errs = self.validate()
        hard = [
            e
            for e in errs
            if "Unregistered" in e
            or "cycle" in e
            or "no nodes" in e
            or "Unsupported control_flow" in e
            or "Refusing" in e
            or "Sub-pipeline" in e
        ]
        if hard:
            raise PipelineRuntimeError("Invalid pipeline model: " + "; ".join(hard))

        contract_report = self.validate_contracts()
        if not contract_report.valid:
            raise ContractViolationError(
                "Pipeline contract validation failed: "
                + "; ".join(contract_report.errors),
                violations=contract_report.errors,
            )

        # 入口 schema の実行時検証（明示設定がある場合のみ）
        if getattr(self.model, "input_schema", None) is not None and X is not None:
            entry_c = DataContract.from_schema_dict(self.model.input_schema)
            entry_c.assert_valid(X, context=f"pipeline:{self.model.name}:input")

        state = RuntimeState(
            values={"__input__": X, "__y__": y},
            context=dict(self.model.context or {}),
        )
        self._active_conversion_history = state.conversion_history
        if X is not None:
            state.context.setdefault("X", X)
        kind = self.model.control_flow.kind

        last: Any = X
        loops = self.iterations if kind == "loop" else 1
        for i in range(loops):
            state.iteration = i
            if kind == "branch":
                last = self._run_branch(state, X if i == 0 else last, y, mode)
            elif kind == "parallel":
                last = self._run_parallel(state, X if i == 0 else last, y, mode)
            elif kind in ("graph", "join", "sequential", "loop"):
                last = self._run_graph(state, X if i == 0 else last, y, mode)
            else:  # pragma: no cover
                raise PipelineRuntimeError(f"Unhandled kind: {kind}")
            # loop 終了条件（任意）
            term = (self.model.control_flow.details or {}).get("terminate_when")
            if term and _eval_condition(term, state, last):
                break

        if (
            mode != "fit"
            and getattr(self.model, "output_schema", None) is not None
        ):
            exit_c = DataContract.from_schema_dict(self.model.output_schema)
            exit_c.assert_valid(last, context=f"pipeline:{self.model.name}:output")

        if state.conversion_history and hasattr(last, "provenance") and isinstance(
            getattr(last, "provenance", None), dict
        ):
            last.provenance["pipeline_conversions"] = list(state.conversion_history)

        state.results["__final__"] = last
        self.last_state = state
        return last

    # ---- helpers -----------------------------------------------------
    def _node_map(self):
        return {n.id: n for n in self.model.nodes}

    def _adj(self) -> Dict[str, List[Tuple[str, Optional[str]]]]:
        adj: Dict[str, List[Tuple[str, Optional[str]]]] = {n.id: [] for n in self.model.nodes}
        for e in self.model.edges:
            adj[e.source].append((e.target, e.label))
        return adj

    def _predecessors(self) -> Dict[str, List[Tuple[str, Optional[str]]]]:
        pred: Dict[str, List[Tuple[str, Optional[str]]]] = {
            n.id: [] for n in self.model.nodes
        }
        for e in self.model.edges:
            pred[e.target].append((e.source, e.label))
        return pred

    def _find_edge(self, source_id: str, target_id: str):
        for e in self.model.edges:
            if e.source == source_id and e.target == target_id:
                return e
        return None

    def _apply_edge_conversion(
        self,
        source_id: str,
        target_id: str,
        value: Any,
    ) -> Any:
        node_map = self._node_map()
        src_node = node_map.get(source_id)
        tgt_node = node_map.get(target_id)
        if src_node is None or tgt_node is None:
            return value
        tgt_meta = tgt_node.metadata or {}
        if tgt_meta.get("role") == "join" and tgt_meta.get("join", "dict") in ("list", "dict"):
            return value

        _, src_out, _ = resolve_node_contracts(
            src_node, self.registry, global_params=self.model.parameters
        )
        tgt_in, _, _ = resolve_node_contracts(
            tgt_node, self.registry, global_params=self.model.parameters
        )
        if src_out is None or tgt_in is None:
            return value

        edge = self._find_edge(source_id, target_id)
        allow_conv = bool(edge.allow_conversion) if edge is not None else False
        allow_approx = bool(
            (edge.allow_approximate if edge is not None else False) or self.allow_approximate
        )
        allow_prob = bool(
            (edge.allow_problem_level if edge is not None else False)
            or self.allow_problem_level
        )

        compat = check_contract_compatibility(
            src_out,
            tgt_in,
            allow_approximate=allow_approx,
            allow_problem_level=allow_prob,
            allow_conversion=allow_conv,
        )
        if not compat.compatible:
            raise ContractViolationError(
                f"Runtime edge compatibility error {source_id!r} -> {target_id!r}: "
                + "; ".join(compat.errors),
                violations=compat.errors,
            )
        if not compat.requires_conversion:
            return value

        if compat.conversion_mechanism == "artifact_registry":
            if tgt_in.artifact_type is None:
                raise ContractViolationError(
                    f"Edge {source_id!r} -> {target_id!r} requires artifact_type on target contract"
                )
            tgt_cls = (
                ArtifactBase
                if tgt_in.artifact_type == "ArtifactBase"
                else tgt_in.artifact_type
            )
            if isinstance(tgt_cls, str):
                from qudas.pipeline.artifacts import ClassicalArtifact, QuantumArtifact

                tgt_cls = {
                    "ArtifactBase": ArtifactBase,
                    "QuantumArtifact": QuantumArtifact,
                    "ClassicalArtifact": ClassicalArtifact,
                }.get(tgt_cls, ArtifactBase)
            converted_art = ArtifactConverterRegistry.safe_convert(
                value,
                tgt_cls,
                allow_approximate=allow_approx,
                target_contract=tgt_in,
            )
            self._active_conversion_history.append(
                {
                    "source": source_id,
                    "target": target_id,
                    "mechanism": "artifact_registry",
                    "target_artifact": getattr(tgt_cls, "__name__", str(tgt_cls)),
                    "conversion_kind": getattr(
                        compat.conversion_kind, "value", compat.conversion_kind
                    ),
                }
            )
            return converted_art

        if compat.conversion_mechanism == "conversion_graph":
            from qudas.exchange.capabilities import ensure_graph_initialized

            ensure_graph_initialized()
            graph = get_default_graph()
            try:
                converted, conv_report = graph.safe_convert(
                    value,
                    src_out.conversion_format or "",
                    tgt_in.conversion_format or "",
                    allow_approximate=allow_approx,
                    allow_problem_level=allow_prob,
                )
            except ConversionError as exc:
                raise ContractViolationError(
                    f"Conversion failed on edge {source_id!r} -> {target_id!r}: {exc}"
                ) from exc
            rep_details = getattr(conv_report, "details", {}) or {}
            self._active_conversion_history.append(
                {
                    "source": source_id,
                    "target": target_id,
                    "mechanism": "conversion_graph",
                    "source_format": src_out.conversion_format,
                    "target_format": tgt_in.conversion_format,
                    "conversion_kind": conv_report.kind.value if conv_report else None,
                    "path": list(
                        rep_details.get("path")
                        or [src_out.conversion_format, tgt_in.conversion_format]
                    ),
                }
            )
            return converted

        return value

    def _create_instance(self, node) -> Any:
        params = dict(self.model.parameters or {})
        params.update(node.parameters or {})
        # 認証情報キーを拒否
        for banned in ("token", "api_key", "password", "secret"):
            if banned in params:
                raise PipelineRuntimeError(
                    f"Refusing to materialize secrets in node {node.id}: {banned}"
                )
        if node.type_id == "qudas.subpipeline":
            return params  # 特殊扱い
        return self.registry.create(node.type_id, params)

    def _execute_node(
        self,
        node,
        value: Any,
        y: Any,
        mode: str,
        state: RuntimeState,
    ) -> Any:
        meta = node.metadata or {}
        role = meta.get("role")

        node_in_contract, node_out_contract, _ = resolve_node_contracts(
            node, self.registry, global_params=self.model.parameters
        )

        # 実行時入力 Contract 検証（join ノードの集計前は除く）
        if node_in_contract is not None and role != "join":
            candidate = value
            if (
                candidate is None
                and node.type_id.startswith("qudas.algorithm.")
                and "problem" in state.context
            ):
                candidate = state.context["problem"]
            node_in_contract.assert_valid(
                candidate, context=f"node:{node.id}:input"
            )

        if node.type_id == "qudas.subpipeline" or role == "subpipeline":
            out = self._run_subpipeline(node, value, y, mode, state)
            if mode != "fit" and node_out_contract is not None:
                node_out_contract.assert_valid(out, context=f"node:{node.id}:output")
            return out

        if role == "branch":
            # 条件ノード: 値はそのまま通し、選択を記録
            cond = meta.get("condition") or (self.model.control_flow.details or {}).get(
                "condition"
            )
            if not cond:
                raise PipelineRuntimeError(f"Branch node {node.id} missing condition")
            choice = "true" if _eval_condition(cond, state, value) else "false"
            state.branch_choices[node.id] = choice
            state.results[node.id] = value
            state.values[f"{node.id}.__choice__"] = choice
            return value

        if role == "join":
            strategy = meta.get("join", "dict")
            if isinstance(value, list) and strategy in ("list", "dict", "last"):
                aggregated: Any = (
                    value if strategy != "last" else (value[-1] if value else None)
                )
                if strategy == "dict":
                    aggregated = {str(i): v for i, v in enumerate(value)}
            else:
                pred = self._predecessors().get(node.id, [])
                merged = {
                    src: state.results.get(src, state.values.get(src))
                    for src, _ in pred
                }
                if strategy == "list":
                    aggregated = [merged[s] for s, _ in pred]
                elif strategy == "last":
                    aggregated = value
                else:
                    aggregated = merged

            if node_in_contract is not None:
                node_in_contract.assert_valid(
                    aggregated, context=f"node:{node.id}:input"
                )
            if node.type_id == "qudas.passthrough":
                if mode != "fit" and node_out_contract is not None:
                    node_out_contract.assert_valid(
                        aggregated, context=f"node:{node.id}:output"
                    )
                state.results[node.id] = aggregated
                state.values[node.id] = aggregated
                return aggregated
            value = aggregated

        inst = self._create_instance(node)
        # context 共有
        if hasattr(inst, "set_context"):
            inst.set_context(state.context)
        elif hasattr(inst, "global_params"):
            inst.global_params = state.context

        out = value
        if mode == "fit" and hasattr(inst, "fit"):
            inst.fit(value, y)
            out = inst
        elif mode == "predict" and hasattr(inst, "predict"):
            out = inst.predict(value)
        elif hasattr(inst, "optimize"):
            out = inst.optimize(value, y)
        elif hasattr(inst, "transform"):
            out = inst.transform(value)
        elif callable(inst):
            out = inst(value)
        else:
            raise PipelineRuntimeError(
                f"Component {node.type_id} has no fit/optimize/predict/transform"
            )

        # 実行時出力 Contract 検証
        if mode != "fit" and node_out_contract is not None:
            if isinstance(out, ArtifactBase) and getattr(out, "contract", None) is None:
                out.contract = node_out_contract
            node_out_contract.assert_valid(out, context=f"node:{node.id}:output")

        state.results[node.id] = out
        state.values[node.id] = out
        if meta.get("store_as"):
            state.context[meta["store_as"]] = out
        return out

    def _run_subpipeline(self, node, value, y, mode, state: RuntimeState):
        params = dict(self.model.parameters or {})
        params.update(node.parameters or {})
        nested = params.get("model") or params.get("pipeline_model")
        if nested is None:
            raise PipelineRuntimeError(f"Sub-pipeline node {node.id} requires parameters.model")
        from qudas.pipeline.model import QdPipelineModel

        if isinstance(nested, QdPipelineModel):
            sub_model = nested
        elif isinstance(nested, dict):
            if "payload" in nested and nested.get("model_type") == "pipeline":
                sub_model = QdPipelineModel.from_dict(nested["payload"])
            elif "model_type" in nested:
                from qudas.model.envelope import QdModelEnvelope

                sub_model = QdPipelineModel.from_envelope(QdModelEnvelope.from_dict(nested))
            else:
                sub_model = QdPipelineModel.from_dict(nested)
        else:
            raise PipelineRuntimeError("Sub-pipeline model must be dict or QdPipelineModel")

        sub_model = QdPipelineModel.from_dict(sub_model.to_dict())
        sub_model.context = {**state.context, **(sub_model.context or {})}
        rt = AdvancedPipelineRuntime(
            sub_model,
            registry=self.registry,
            parallel_workers=self.parallel_workers,
            strict_contracts=self.strict_contracts,
            allow_approximate=self.allow_approximate,
            allow_problem_level=self.allow_problem_level,
        )
        out = rt.run(value, y, mode=mode)
        state.results[node.id] = out
        return out

    def _run_graph(self, state: RuntimeState, X: Any, y: Any, mode: str) -> Any:
        """DAG 実行（Branch ラベル縁と安全なエッジ変換を考慮）。"""
        if not self.model.edges:
            last = X
            for idx, n in enumerate(self.model.nodes):
                if idx > 0:
                    last = self._apply_edge_conversion(
                        self.model.nodes[idx - 1].id, n.id, last
                    )
                last = self._execute_node(n, last, y, mode, state)
            return last

        node_map = self._node_map()
        adj = self._adj()
        pred = self._predecessors()
        indeg = {nid: 0 for nid in node_map}
        for e in self.model.edges:
            indeg[e.target] += 1

        ready = [nid for nid, d in indeg.items() if d == 0]
        done: Set[str] = set()
        skipped: Set[str] = set()
        dead_edges: Set[Tuple[str, str]] = set()
        last = X
        incoming_values: Dict[str, Any] = {nid: X for nid in ready}

        while ready:
            batch = list(ready)
            ready = []
            if self.model.control_flow.kind == "parallel" and len(batch) > 1:
                results_batch = self._parallel_map(
                    batch, node_map, incoming_values, y, mode, state
                )
            else:
                results_batch = {}
                for nid in batch:
                    node = node_map[nid]
                    inval = incoming_values.get(nid, last)
                    results_batch[nid] = self._execute_node(node, inval, y, mode, state)

            for nid, out in results_batch.items():
                done.add(nid)
                last = out
                for tgt, label in adj.get(nid, []):
                    meta = node_map[nid].metadata or {}
                    if nid in state.branch_choices:
                        choice = state.branch_choices[nid]
                        if label is not None and label != choice:
                            dead_edges.add((nid, tgt))
                            self._mark_unreachable(tgt, adj, pred, skipped, done, dead_edges)
                            continue
                    elif meta.get("role") == "branch" and label is not None:
                        choice = state.branch_choices.get(nid)
                        if choice and label != choice:
                            dead_edges.add((nid, tgt))
                            self._mark_unreachable(tgt, adj, pred, skipped, done, dead_edges)
                            continue

                    if tgt in skipped:
                        continue
                    preds = pred[tgt]
                    if not preds:
                        continue
                    unresolved = [
                        p
                        for p, _ in preds
                        if p not in done and p not in skipped and (p, tgt) not in dead_edges
                    ]
                    if unresolved:
                        incoming_values[tgt] = out
                        continue
                    active = [
                        (p, lbl)
                        for p, lbl in preds
                        if p in done and p not in skipped and (p, tgt) not in dead_edges
                    ]
                    if not active:
                        skipped.add(tgt)
                        continue
                    if len(active) == 1:
                        src_id = active[0][0]
                        raw_val = state.results.get(src_id, out)
                        incoming_values[tgt] = self._apply_edge_conversion(
                            src_id, tgt, raw_val
                        )
                    else:
                        incoming_values[tgt] = {
                            p: state.results.get(p) for p, _ in active
                        }
                    if tgt not in done and tgt not in ready:
                        ready.append(tgt)

        return last

    def _mark_unreachable(
        self,
        start: str,
        adj,
        pred,
        skipped: Set[str],
        done: Set[str],
        dead_edges: Set[Tuple[str, str]],
    ):
        stack = [start]
        while stack:
            u = stack.pop()
            if u in skipped or u in done:
                continue
            preds = pred.get(u, [])
            if preds and not all(
                p in skipped or (p, u) in dead_edges for p, _ in preds
            ):
                continue
            skipped.add(u)
            for v, _ in adj.get(u, []):
                dead_edges.add((u, v))
                stack.append(v)

    def _parallel_map(self, batch, node_map, incoming_values, y, mode, state):
        workers = self.parallel_workers
        if workers <= 0:
            out = {}
            local_states = []
            for nid in batch:
                st = RuntimeState(
                    values=dict(state.values),
                    context=dict(state.context),
                    results=dict(state.results),
                    branch_choices=dict(state.branch_choices),
                    iteration=state.iteration,
                )
                node = node_map[nid]
                inval = incoming_values.get(nid)
                result = self._execute_node(node, inval, y, mode, st)
                local_states.append((nid, result, st))
            for nid, result, st in local_states:
                state.results[nid] = st.results.get(nid, result)
                state.values[nid] = result
                out[nid] = result
            return out

        def job(nid):
            st = RuntimeState(
                values=dict(state.values),
                context=copy.deepcopy(state.context),
                results=dict(state.results),
                iteration=state.iteration,
            )
            node = node_map[nid]
            inval = incoming_values.get(nid)
            result = self._execute_node(node, inval, y, mode, st)
            return nid, result, st.results.get(nid, result)

        out = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(job, nid) for nid in batch]
            for fut in as_completed(futs):
                nid, result, stored = fut.result()
                state.results[nid] = stored
                state.values[nid] = result
                out[nid] = result
        return out

    def _run_branch(self, state: RuntimeState, X: Any, y: Any, mode: str) -> Any:
        """control_flow.kind=branch 専用: details で true/false パスを指定可能。"""
        details = self.model.control_flow.details or {}
        if any((n.metadata or {}).get("role") == "branch" for n in self.model.nodes):
            return self._run_graph(state, X, y, mode)

        cond = details.get("condition") or {"path": "value"}
        choice = "true" if _eval_condition(cond, state, X) else "false"
        state.branch_choices["__root__"] = choice
        true_nodes = details.get("true_nodes") or []
        false_nodes = details.get("false_nodes") or []
        selected = true_nodes if choice == "true" else false_nodes
        node_map = self._node_map()
        last = X
        if selected:
            for idx, nid in enumerate(selected):
                if idx > 0:
                    last = self._apply_edge_conversion(selected[idx - 1], nid, last)
                last = self._execute_node(node_map[nid], last, y, mode, state)
        else:
            return self._run_graph(state, X, y, mode)
        join_id = details.get("join")
        if join_id:
            if selected:
                last = self._apply_edge_conversion(selected[-1], join_id, last)
            last = self._execute_node(node_map[join_id], last, y, mode, state)
        return last

    def _run_parallel(self, state: RuntimeState, X: Any, y: Any, mode: str) -> Any:
        details = self.model.control_flow.details or {}
        branches = details.get("branches")
        if not branches:
            return self._run_graph(state, X, y, mode)
        node_map = self._node_map()
        results = {}

        def run_branch(idx, node_ids):
            st = RuntimeState(
                values=dict(state.values),
                context=copy.deepcopy(state.context),
                results={},
                iteration=state.iteration,
            )
            last = X
            for pos, nid in enumerate(node_ids):
                if pos > 0:
                    last = self._apply_edge_conversion(node_ids[pos - 1], nid, last)
                last = self._execute_node(node_map[nid], last, y, mode, st)
            return idx, last, st.results

        if self.parallel_workers > 0:
            with ThreadPoolExecutor(max_workers=self.parallel_workers) as ex:
                futs = [
                    ex.submit(run_branch, i, br) for i, br in enumerate(branches)
                ]
                for fut in as_completed(futs):
                    idx, last, res = fut.result()
                    results[idx] = last
                    state.results.update({f"branch{idx}.{k}": v for k, v in res.items()})
        else:
            for i, br in enumerate(branches):
                idx, last, res = run_branch(i, br)
                results[idx] = last
                state.results.update({f"branch{idx}.{k}": v for k, v in res.items()})

        join_id = details.get("join")
        merged = [results[i] for i in range(len(branches))]
        if join_id:
            return self._execute_node(node_map[join_id], merged, y, mode, state)
        return merged
