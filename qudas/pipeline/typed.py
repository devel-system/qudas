"""Typed Pipeline: DAG 契約検証・制御フロー I/O 整合・型付きオーケストレーション。

既存の `QdPipeline` / `QdPipelineModel` / `AdvancedPipelineRuntime` /
`ArtifactConverterRegistry` / `ConversionGraph` を重複実装せず、
契約定義・静的DAG検証・安全な変換経路判定を統合する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
    Union,
)

from qudas.core.contract import (
    ContractCompatibilityReport,
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    check_contract_compatibility,
    make_experiment_result_contract,
)

from .artifacts import ArtifactBase
from .base import QdBaseStep
from .model import ControlFlowSpec, QdPipelineEdge, QdPipelineModel, QdPipelineNode
from .registry import ComponentRegistry, default_registry

if TYPE_CHECKING:
    from .pipeline import QdPipeline

_ALLOWED_CONDITION_OPS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})


def _validate_condition_spec(cond: Any, context: str) -> List[str]:
    errors: List[str] = []
    if not isinstance(cond, dict):
        return [
            f"{context}: condition must be a declarative dict, got {type(cond).__name__}"
        ]
    op = cond.get("op")
    if op is not None and op not in _ALLOWED_CONDITION_OPS:
        errors.append(
            f"{context}: unsupported condition op={op!r} "
            f"(allowed={sorted(_ALLOWED_CONDITION_OPS)})"
        )
    return errors


def _extract_subpipeline_model(
    node: QdPipelineNode, global_params: Optional[Dict[str, Any]] = None
) -> Optional[QdPipelineModel]:
    params = dict(global_params or {})
    params.update(node.parameters or {})
    nested = params.get("model") or params.get("pipeline_model")
    if nested is None:
        return None
    if isinstance(nested, QdPipelineModel):
        return nested
    if isinstance(nested, dict):
        if "payload" in nested and nested.get("model_type") == "pipeline":
            return QdPipelineModel.from_dict(nested["payload"])
        if "model_type" in nested:
            from qudas.model.envelope import QdModelEnvelope

            return QdPipelineModel.from_envelope(QdModelEnvelope.from_dict(nested))
        return QdPipelineModel.from_dict(nested)
    return None


def resolve_step_io_contract(step_instance: Any) -> Optional[StepIOContract]:
    """実行時 Step インスタンスから `StepIOContract` を解決する（未指定なら None）。"""
    if step_instance is None:
        return None
    io_c = getattr(step_instance, "io_contract", None)
    if isinstance(io_c, StepIOContract):
        return io_c
    if callable(getattr(step_instance, "get_io_contract", None)):
        res = step_instance.get_io_contract()
        if isinstance(res, StepIOContract):
            return res
    in_c = getattr(step_instance, "_contract", None)
    if isinstance(in_c, DataContract):
        out_c = getattr(step_instance, "_output_contract", None)
        if not isinstance(out_c, DataContract):
            out_c = make_experiment_result_contract()
        return StepIOContract(input_contract=in_c, output_contract=out_c)

    # BaseBlock は expected_input_type (QuantumArtifact / ClassicalArtifact) を持つ
    from .blocks.base_block import BaseBlock

    if isinstance(step_instance, BaseBlock):
        exp = getattr(step_instance, "expected_input_type", None) or ArtifactBase
        art_name = exp.__name__
        return StepIOContract(
            input_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="artifact",
                python_types=(exp,),
                artifact_type=exp,
                role="block_input",
            ),
            output_contract=DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="artifact",
                python_types=(exp,),
                artifact_type=exp,
                role="block_output",
                semantics={"artifact_type": art_name},
            ),
        )
    return None


def resolve_node_contracts(
    node: QdPipelineNode,
    registry: Optional[ComponentRegistry] = None,
    *,
    global_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[DataContract], Optional[DataContract], List[str]]:
    """`QdPipelineNode` の有効な (input_contract, output_contract, errors) を解決する。"""
    registry = registry or default_registry
    errors: List[str] = []

    in_c: Optional[DataContract] = node.input_contract
    out_c: Optional[DataContract] = node.output_contract

    # Sub-pipeline ノードの場合、埋め込みモデルの境界スキーマを参照
    if (
        node.type_id == "qudas.subpipeline"
        or (node.metadata or {}).get("role") == "subpipeline"
    ):
        sub_model = _extract_subpipeline_model(node, global_params)
        if sub_model is not None:
            sub_in: Optional[DataContract] = (
                DataContract.from_schema_dict(sub_model.input_schema)
                if isinstance(sub_model.input_schema, dict)
                else None
            )
            sub_out: Optional[DataContract] = (
                DataContract.from_schema_dict(sub_model.output_schema)
                if isinstance(sub_model.output_schema, dict)
                else None
            )
            if sub_in is None and sub_model.nodes:
                entry_id = (
                    sub_model.ordered_node_ids()[0] if not sub_model.edges else None
                )
                if entry_id is None:
                    indeg = {n.id: 0 for n in sub_model.nodes}
                    for e in sub_model.edges:
                        indeg[e.target] = indeg.get(e.target, 0) + 1
                    entries = [n for n in sub_model.nodes if indeg.get(n.id, 0) == 0]
                    if len(entries) == 1:
                        entry_id = entries[0].id
                if entry_id is not None:
                    entry_node = next(n for n in sub_model.nodes if n.id == entry_id)
                    sub_in, _, _ = resolve_node_contracts(
                        entry_node, registry, global_params=sub_model.parameters
                    )
            if sub_out is None and sub_model.nodes:
                exit_id = (
                    sub_model.ordered_node_ids()[-1] if not sub_model.edges else None
                )
                if exit_id is None:
                    outdeg = {n.id: 0 for n in sub_model.nodes}
                    for e in sub_model.edges:
                        outdeg[e.source] = outdeg.get(e.source, 0) + 1
                    exits = [n for n in sub_model.nodes if outdeg.get(n.id, 0) == 0]
                    if len(exits) == 1:
                        exit_id = exits[0].id
                if exit_id is not None:
                    exit_node = next(n for n in sub_model.nodes if n.id == exit_id)
                    _, sub_out, _ = resolve_node_contracts(
                        exit_node, registry, global_params=sub_model.parameters
                    )

            if in_c is not None and sub_in is not None:
                compat = check_contract_compatibility(
                    in_c, sub_in, allow_conversion=False
                )
                if not compat.compatible:
                    errors.extend(
                        f"Sub-pipeline {node.id!r} input contract mismatch with inner model: {err}"
                        for err in compat.errors
                    )
            if out_c is not None and sub_out is not None:
                compat = check_contract_compatibility(
                    sub_out, out_c, allow_conversion=False
                )
                if not compat.compatible:
                    errors.extend(
                        f"Sub-pipeline {node.id!r} output contract mismatch with inner model: {err}"
                        for err in compat.errors
                    )
            in_c = in_c or sub_in
            out_c = out_c or sub_out
        return in_c, out_c, errors

    # ComponentRegistry から組み込み Contract を解決
    if not isinstance(node.type_id, str):
        errors.append(
            f"Node {node.id!r} has non-string type_id: {type(node.type_id).__name__}"
        )
        return in_c, out_c, errors
    comp_cls = (
        registry._classes.get(node.type_id) if hasattr(registry, "_classes") else None
    )
    comp_contract: Optional[StepIOContract] = None
    if comp_cls is not None:
        merged_params = dict(global_params or {})
        merged_params.update(node.parameters or {})
        if callable(getattr(comp_cls, "resolve_io_contract", None)):
            comp_contract = comp_cls.resolve_io_contract(merged_params)
        elif isinstance(getattr(comp_cls, "io_contract", None), StepIOContract):
            comp_contract = getattr(comp_cls, "io_contract")
        elif isinstance(getattr(comp_cls, "_contract", None), DataContract):
            comp_contract = StepIOContract(
                input_contract=getattr(comp_cls, "_contract"),
                output_contract=getattr(comp_cls, "_output_contract", None)
                or make_experiment_result_contract(),
            )

    if comp_contract is not None:
        if in_c is not None:
            compat_in = check_contract_compatibility(
                in_c, comp_contract.input_contract, allow_conversion=False
            )
            if not compat_in.compatible:
                errors.extend(
                    f"Node {node.id!r} declared input_contract violates component contract: {err}"
                    for err in compat_in.errors
                )
        else:
            in_c = comp_contract.input_contract

        if out_c is not None:
            compat_out = check_contract_compatibility(
                comp_contract.output_contract, out_c, allow_conversion=False
            )
            if not compat_out.compatible:
                errors.extend(
                    f"Node {node.id!r} declared output_contract violates component contract: {err}"
                    for err in compat_out.errors
                )
        else:
            out_c = comp_contract.output_contract

    return in_c, out_c, errors


@dataclass
class EdgeValidationIssue:
    source: str
    target: str
    compatible: bool
    untyped: bool = False
    compatibility: Optional[ContractCompatibilityReport] = None
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "compatible": self.compatible,
            "untyped": self.untyped,
            "compatibility": (
                self.compatibility.to_dict() if self.compatibility else None
            ),
            "message": self.message,
        }


@dataclass
class PipelineContractReport:
    """Pipeline 全体の型・意味・制御フロー検証レポート。"""

    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    edge_reports: List[EdgeValidationIssue] = field(default_factory=list)
    control_flow_checks: Dict[str, Any] = field(default_factory=dict)
    node_contracts: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "edge_reports": [e.to_dict() for e in self.edge_reports],
            "control_flow_checks": dict(self.control_flow_checks),
            "node_contracts": dict(self.node_contracts),
        }


def _join_effective_output_contract(
    join_node: Optional[QdPipelineNode],
    explicit_out: Optional[DataContract],
    strategy: str,
    branch_outputs: Sequence[Optional[DataContract]],
) -> Optional[DataContract]:
    if explicit_out is not None:
        return explicit_out
    if strategy == "list":
        return DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="joined_list",
            python_types=(list,),
            shape=(len(branch_outputs),) if branch_outputs else None,
            ndim=1,
            role="joined_outputs",
        )
    if strategy == "dict":
        return DataContract(
            layer=IOLayer.ALGORITHM,
            data_kind="joined_dict",
            python_types=(dict,),
            role="joined_outputs",
        )
    # strategy == "last": ブランチ先が出力契約を共有している場合は継承
    non_none = [c for c in branch_outputs if c is not None]
    if len(non_none) == 1:
        return non_none[0]
    if len(non_none) > 1:
        first = non_none[0]
        if all(
            check_contract_compatibility(c, first, allow_conversion=False).compatible
            for c in non_none[1:]
        ):
            return first
    return None


def validate_pipeline_model_contracts(
    model: QdPipelineModel,
    registry: Optional[ComponentRegistry] = None,
    *,
    strict: bool = False,
    allow_approximate: bool = False,
    allow_problem_level: bool = False,
) -> PipelineContractReport:
    """`QdPipelineModel` 全体の型・意味・変換経路・制御フロー契約を検証する。"""
    registry = registry or default_registry
    errors: List[str] = []
    warnings: List[str] = []
    edge_reports: List[EdgeValidationIssue] = []
    cf_checks: Dict[str, Any] = {"kind": model.control_flow.kind}

    node_map = {n.id: n for n in model.nodes}
    resolved_in: Dict[str, Optional[DataContract]] = {}
    resolved_out: Dict[str, Optional[DataContract]] = {}
    node_summary: Dict[str, Dict[str, Any]] = {}

    for node in model.nodes:
        in_c, out_c, n_errs = resolve_node_contracts(
            node, registry, global_params=model.parameters
        )
        errors.extend(n_errs)
        resolved_in[node.id] = in_c
        resolved_out[node.id] = out_c
        node_summary[node.id] = {
            "has_input_contract": in_c is not None,
            "has_output_contract": out_c is not None,
            "role": (node.metadata or {}).get("role"),
        }

        # Sub-pipeline の再帰検証
        if (
            node.type_id == "qudas.subpipeline"
            or (node.metadata or {}).get("role") == "subpipeline"
        ):
            sub_model = _extract_subpipeline_model(node, model.parameters)
            if sub_model is not None:
                sub_report = validate_pipeline_model_contracts(
                    sub_model,
                    registry=registry,
                    strict=strict,
                    allow_approximate=allow_approximate,
                    allow_problem_level=allow_problem_level,
                )
                errors.extend(
                    f"[subpipeline:{node.id}] {err}" for err in sub_report.errors
                )
                warnings.extend(
                    f"[subpipeline:{node.id}] {w}" for w in sub_report.warnings
                )

    # Branch ノードの passthrough 伝播と条件検査
    for node in model.nodes:
        meta = node.metadata or {}
        if meta.get("role") == "branch":
            cond = meta.get("condition") or (model.control_flow.details or {}).get(
                "condition"
            )
            if cond is None:
                errors.append(f"Branch node {node.id!r} missing condition")
            else:
                errors.extend(_validate_condition_spec(cond, f"branch:{node.id}"))

    # 制御フロー種別ごとの暗黙エッジ構築
    cf = model.control_flow
    details = cf.details or {}
    effective_edges: List[QdPipelineEdge] = list(model.edges)

    if (
        not effective_edges
        and cf.kind in ("sequential", "loop")
        and len(model.nodes) > 1
    ):
        for idx in range(len(model.nodes) - 1):
            effective_edges.append(
                QdPipelineEdge(
                    source=model.nodes[idx].id,
                    target=model.nodes[idx + 1].id,
                )
            )

    if cf.kind == "branch" and not model.edges:
        cond = details.get("condition")
        if cond is not None:
            errors.extend(_validate_condition_spec(cond, "control_flow.branch"))
        true_nodes = list(details.get("true_nodes") or [])
        false_nodes = list(details.get("false_nodes") or [])
        join_id = details.get("join")

        for path_name, path_nodes in (("true", true_nodes), ("false", false_nodes)):
            for nid in path_nodes:
                if nid not in node_map:
                    errors.append(
                        f"Branch {path_name}_nodes references unknown node {nid!r}"
                    )
            for idx in range(len(path_nodes) - 1):
                if path_nodes[idx] in node_map and path_nodes[idx + 1] in node_map:
                    effective_edges.append(
                        QdPipelineEdge(
                            source=path_nodes[idx], target=path_nodes[idx + 1]
                        )
                    )
            if (
                join_id
                and path_nodes
                and join_id in node_map
                and path_nodes[-1] in node_map
            ):
                effective_edges.append(
                    QdPipelineEdge(source=path_nodes[-1], target=join_id)
                )

        # モデル入口スキーマ → 各ブランチ先頭ノードの契約整合
        if model.input_schema is not None:
            entry_c = DataContract.from_schema_dict(model.input_schema)
            for path_name, path_nodes in (("true", true_nodes), ("false", false_nodes)):
                if path_nodes and path_nodes[0] in resolved_in:
                    head_in = resolved_in[path_nodes[0]]
                    if head_in is not None:
                        compat = check_contract_compatibility(
                            entry_c,
                            head_in,
                            allow_approximate=allow_approximate,
                            allow_problem_level=allow_problem_level,
                            allow_conversion=False,
                        )
                        if not compat.compatible:
                            errors.extend(
                                f"[branch.{path_name} entry -> {path_nodes[0]}] {err}"
                                for err in compat.errors
                            )
        elif true_nodes and false_nodes:
            # 同一入力 X が両ブランチへ入るため、先頭入力契約が互いに矛盾しないことを検査
            t_head = resolved_in.get(true_nodes[0])
            f_head = resolved_in.get(false_nodes[0])
            if t_head is not None and f_head is not None:
                c_tf = check_contract_compatibility(
                    t_head, f_head, allow_conversion=False
                )
                c_ft = check_contract_compatibility(
                    f_head, t_head, allow_conversion=False
                )
                if not c_tf.compatible and not c_ft.compatible:
                    warnings.append(
                        f"Branch paths {true_nodes[0]!r} and {false_nodes[0]!r} have distinct input contracts"
                    )

        # Join 出力の解決
        if join_id and join_id in node_map:
            j_node = node_map[join_id]
            j_strategy = (j_node.metadata or {}).get("join", "dict")
            tail_outs = [
                resolved_out.get(p[-1])
                for p in (true_nodes, false_nodes)
                if p and p[-1] in node_map
            ]
            resolved_out[join_id] = _join_effective_output_contract(
                j_node, resolved_out.get(join_id), j_strategy, tail_outs
            )
            if (
                j_strategy == "last"
                and len([o for o in tail_outs if o is not None]) == 2
            ):
                o_t, o_f = tail_outs[0], tail_outs[1]
                assert o_t is not None and o_f is not None
                if (
                    not check_contract_compatibility(
                        o_t, o_f, allow_conversion=False
                    ).compatible
                    and not check_contract_compatibility(
                        o_f, o_t, allow_conversion=False
                    ).compatible
                ):
                    errors.append(
                        f"Branch join(last) node {join_id!r}: true/false branch outputs are incompatible"
                    )

    if cf.kind == "parallel" and details.get("branches"):
        branches = list(details.get("branches") or [])
        join_id = details.get("join")
        branch_head_ins: List[Optional[DataContract]] = []
        branch_tail_outs: List[Optional[DataContract]] = []

        for b_idx, br in enumerate(branches):
            if not br:
                errors.append(f"Parallel branch[{b_idx}] must not be empty")
                continue
            for nid in br:
                if nid not in node_map:
                    errors.append(
                        f"Parallel branch[{b_idx}] references unknown node {nid!r}"
                    )
            for idx in range(len(br) - 1):
                if br[idx] in node_map and br[idx + 1] in node_map:
                    edge_pair = (br[idx], br[idx + 1])
                    if not any(
                        (e.source, e.target) == edge_pair for e in effective_edges
                    ):
                        effective_edges.append(
                            QdPipelineEdge(source=br[idx], target=br[idx + 1])
                        )
            if join_id and join_id in node_map and br[-1] in node_map:
                if not any(
                    (e.source, e.target) == (br[-1], join_id) for e in effective_edges
                ):
                    effective_edges.append(
                        QdPipelineEdge(source=br[-1], target=join_id)
                    )
            if br[0] in node_map:
                branch_head_ins.append(resolved_in.get(br[0]))
            if br[-1] in node_map:
                branch_tail_outs.append(resolved_out.get(br[-1]))

        if model.input_schema is not None:
            entry_c = DataContract.from_schema_dict(model.input_schema)
            for b_idx, br in enumerate(branches):
                if br and br[0] in resolved_in and resolved_in[br[0]] is not None:
                    compat = check_contract_compatibility(
                        entry_c,
                        resolved_in[br[0]],  # type: ignore[arg-type]
                        allow_approximate=allow_approximate,
                        allow_problem_level=allow_problem_level,
                        allow_conversion=False,
                    )
                    if not compat.compatible:
                        errors.extend(
                            f"[parallel branch[{b_idx}] entry -> {br[0]}] {err}"
                            for err in compat.errors
                        )
        if join_id:
            if join_id not in node_map:
                errors.append(f"Parallel join node {join_id!r} missing")
            else:
                j_node = node_map[join_id]
                j_strategy = (j_node.metadata or {}).get("join", "dict")
                j_in = resolved_in.get(join_id)
                if j_in is not None:
                    if (
                        j_strategy == "list"
                        and j_in.python_types
                        and list not in j_in.python_types
                    ):
                        errors.append(
                            f"Parallel join node {join_id!r} has join='list' but input_contract expects {j_in.python_type_names}"
                        )
                    if (
                        j_strategy == "dict"
                        and j_in.python_types
                        and dict not in j_in.python_types
                    ):
                        errors.append(
                            f"Parallel join node {join_id!r} has join='dict' but input_contract expects {j_in.python_type_names}"
                        )
                    if j_strategy == "last":
                        for b_idx, t_out in enumerate(branch_tail_outs):
                            if t_out is not None:
                                compat = check_contract_compatibility(
                                    t_out, j_in, allow_conversion=False
                                )
                                if not compat.compatible:
                                    errors.extend(
                                        f"[parallel branch[{b_idx}] -> join {join_id}] {err}"
                                        for err in compat.errors
                                    )
                resolved_out[join_id] = _join_effective_output_contract(
                    j_node, resolved_out.get(join_id), j_strategy, branch_tail_outs
                )

    # DAG エッジ検証（トポロジカル順で branch passthrough / join 伝播）
    # グラフ構造の前任・後続を計算
    preds_map: Dict[str, List[QdPipelineEdge]] = {n.id: [] for n in model.nodes}
    for e in effective_edges:
        if e.target in preds_map and e.source in node_map:
            preds_map[e.target].append(e)

    try:
        order = model.ordered_node_ids() if model.edges else [n.id for n in model.nodes]
    except ValueError:
        order = [n.id for n in model.nodes]

    for nid in order:
        node = node_map.get(nid)
        if node is None:
            continue
        meta = node.metadata or {}
        role = meta.get("role")
        in_edges = preds_map.get(nid, [])

        # branch ノードが入力 Contract を持たず上流から受ける場合、上流出力を透過伝播
        if role == "branch" and resolved_out.get(nid) is None and len(in_edges) == 1:
            up_out = resolved_out.get(in_edges[0].source)
            if up_out is not None:
                resolved_out[nid] = up_out

        # join ノードまたは複数前任ノードの合流判定
        if len(in_edges) > 1 and role != "join":
            # branch の反対側ではなく複数アクティブ前任の場合、runtime は dict を渡す
            non_branch_sources = [
                e
                for e in in_edges
                if (node_map[e.source].metadata or {}).get("role") != "branch"
            ]
            # 同じ branch ノード由来でない合流
            tgt_in = resolved_in.get(nid)
            if len(non_branch_sources) > 1 and tgt_in is not None:
                if tgt_in.python_types and dict not in tgt_in.python_types:
                    errors.append(
                        f"Node {nid!r} receives dict from multiple predecessors "
                        f"{[e.source for e in non_branch_sources]} (or add metadata role='join'), "
                        f"incompatible with input_contract {tgt_in.python_type_names}"
                    )

        if role == "join" and in_edges:
            j_strategy = meta.get("join", "dict")
            pred_outs = [resolved_out.get(e.source) for e in in_edges]
            resolved_out[nid] = _join_effective_output_contract(
                node, resolved_out.get(nid), j_strategy, pred_outs
            )

    # エッジごとの互換性検証
    for e in effective_edges:
        if e.source not in node_map or e.target not in node_map:
            continue
        tgt_node = node_map[e.target]
        tgt_meta = tgt_node.metadata or {}

        # Join (list/dict) への直接入力エッジは個別要素を dict/list に束ねるため特別扱い
        if tgt_meta.get("role") == "join" and tgt_meta.get("join", "dict") in (
            "list",
            "dict",
        ):
            tgt_in = resolved_in.get(e.target)
            if tgt_in is not None and tgt_in.python_types:
                expected_coll = list if tgt_meta.get("join") == "list" else dict
                if expected_coll not in tgt_in.python_types:
                    errors.append(
                        f"Join node {e.target!r} (join={tgt_meta.get('join')!r}) "
                        f"has incompatible input_contract {tgt_in.python_type_names}"
                    )
            edge_reports.append(
                EdgeValidationIssue(
                    source=e.source,
                    target=e.target,
                    compatible=True,
                    message="join aggregation edge",
                )
            )
            continue

        src_out = resolved_out.get(e.source)
        tgt_in = resolved_in.get(e.target)
        if src_out is None or tgt_in is None:
            if strict:
                msg = f"Untyped edge {e.source!r} -> {e.target!r} missing contract"
                errors.append(msg)
                edge_reports.append(
                    EdgeValidationIssue(
                        source=e.source,
                        target=e.target,
                        compatible=False,
                        untyped=True,
                        message=msg,
                    )
                )
            else:
                edge_reports.append(
                    EdgeValidationIssue(
                        source=e.source,
                        target=e.target,
                        compatible=True,
                        untyped=True,
                        message="untyped edge (backward compatible)",
                    )
                )
            continue

        compat = check_contract_compatibility(
            src_out,
            tgt_in,
            allow_approximate=e.allow_approximate or allow_approximate,
            allow_problem_level=e.allow_problem_level or allow_problem_level,
            allow_conversion=e.allow_conversion,
        )
        warnings.extend(f"[edge {e.source}->{e.target}] {w}" for w in compat.warnings)
        if not compat.compatible:
            msg = f"Incompatible edge {e.source!r} -> {e.target!r}: " + "; ".join(
                compat.errors
            )
            errors.append(msg)
            edge_reports.append(
                EdgeValidationIssue(
                    source=e.source,
                    target=e.target,
                    compatible=False,
                    compatibility=compat,
                    message=msg,
                )
            )
        else:
            edge_reports.append(
                EdgeValidationIssue(
                    source=e.source,
                    target=e.target,
                    compatible=True,
                    compatibility=compat,
                    message=(
                        "ok"
                        if not compat.requires_conversion
                        else f"convert({compat.conversion_kind})"
                    ),
                )
            )

    # Loop 制御フローの I/O 条件検証
    if cf.kind == "loop":
        term = details.get("terminate_when")
        if term is not None:
            errors.extend(
                _validate_condition_spec(term, "control_flow.loop.terminate_when")
            )
        has_feedback = bool(
            model.metadata.get("loop_feedback")
            or term is not None
            or model.needs_advanced_runtime()
        )
        effective_iters = min(
            int(cf.iterations),
            int(details.get("max_iterations", cf.iterations)),
        )
        if has_feedback and effective_iters > 1 and model.nodes:
            entry_id = order[0]
            exit_id = order[-1]
            entry_c = resolved_in.get(entry_id)
            exit_c = resolved_out.get(exit_id)
            if entry_c is not None and exit_c is not None:
                loop_compat = check_contract_compatibility(
                    exit_c,
                    entry_c,
                    allow_approximate=allow_approximate,
                    allow_problem_level=allow_problem_level,
                    allow_conversion=False,
                )
                cf_checks["loop_feedback_compatible"] = loop_compat.compatible
                if not loop_compat.compatible:
                    errors.append(
                        f"Loop feedback mismatch ({exit_id} output -> {entry_id} input): "
                        + "; ".join(loop_compat.errors)
                    )

    # Pipeline 全体の input_schema / output_schema との境界整合
    if model.input_schema is not None and model.nodes:
        model_in = DataContract.from_schema_dict(model.input_schema)
        indeg = {n.id: 0 for n in model.nodes}
        for e in effective_edges:
            if e.target in indeg:
                indeg[e.target] += 1
        entry_ids = [n.id for n in model.nodes if indeg[n.id] == 0] or [order[0]]
        for eid in entry_ids:
            e_in = resolved_in.get(eid)
            if e_in is not None:
                compat = check_contract_compatibility(
                    model_in,
                    e_in,
                    allow_approximate=allow_approximate,
                    allow_problem_level=allow_problem_level,
                    allow_conversion=False,
                )
                if not compat.compatible:
                    errors.extend(
                        f"[pipeline.input_schema -> {eid}] {err}"
                        for err in compat.errors
                    )

    if model.output_schema is not None and model.nodes:
        model_out = DataContract.from_schema_dict(model.output_schema)
        outdeg = {n.id: 0 for n in model.nodes}
        for e in effective_edges:
            if e.source in outdeg:
                outdeg[e.source] += 1
        exit_ids = [n.id for n in model.nodes if outdeg[n.id] == 0] or [order[-1]]
        if cf.kind != "branch" and len(exit_ids) == 1:
            ex_out = resolved_out.get(exit_ids[0])
            if ex_out is not None:
                compat = check_contract_compatibility(
                    ex_out,
                    model_out,
                    allow_approximate=allow_approximate,
                    allow_problem_level=allow_problem_level,
                    allow_conversion=False,
                )
                if not compat.compatible:
                    errors.extend(
                        f"[{exit_ids[0]} -> pipeline.output_schema] {err}"
                        for err in compat.errors
                    )

    return PipelineContractReport(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        edge_reports=edge_reports,
        control_flow_checks=cf_checks,
        node_contracts=node_summary,
    )


def validate_pipeline_contracts(
    pipeline: "QdPipeline",
    *,
    strict: bool = False,
    allow_approximate: bool = False,
    allow_problem_level: bool = False,
) -> PipelineContractReport:
    """実行時 `QdPipeline` のステップ列間の型・意味・Artifact 変換整合性を検証する。

    `QdPipeline` の実際のデータフローに合わせ、`transform` / `BaseBlock` /
    `TypedStep` の出力を次の `X` として引き継ぎつつ、各 Step の `input_contract` と
    の整合および `ArtifactConverterRegistry` の安全変換可能性を検証する。
    """
    from .blocks.base_block import BaseBlock

    errors: List[str] = []
    warnings: List[str] = []
    edge_reports: List[EdgeValidationIssue] = []
    node_summary: Dict[str, Dict[str, Any]] = {}

    step_contracts: Dict[str, Optional[StepIOContract]] = {}
    override_contracts = getattr(pipeline, "_step_contracts", {}) or {}

    for step_name, step_inst in pipeline.steps:
        sc = override_contracts.get(step_name) or resolve_step_io_contract(step_inst)
        step_contracts[step_name] = sc
        node_summary[step_name] = {
            "has_input_contract": sc is not None,
            "has_output_contract": sc is not None,
        }

    # X の流れを追跡: transform を実装する Step (TypedStep / BaseBlock / custom transform) は出力を X に更新
    def _produces_next_x(inst: Any) -> bool:
        if isinstance(inst, (BaseBlock, TypedStep)):
            return True
        if (
            hasattr(inst, "transform")
            and type(inst).transform is not QdBaseStep.transform
        ):
            return not hasattr(inst, "optimize")
        return False

    current_x_contract: Optional[DataContract] = None
    prev_source: Optional[str] = None

    for idx, (step_name, step_inst) in enumerate(pipeline.steps):
        sc = step_contracts.get(step_name)
        if idx > 0:
            if current_x_contract is None or sc is None:
                if strict:
                    src_label = prev_source or pipeline.steps[idx - 1][0]
                    msg = f"Untyped step connection {src_label!r} -> {step_name!r}"
                    errors.append(msg)
                    edge_reports.append(
                        EdgeValidationIssue(
                            source=src_label,
                            target=step_name,
                            compatible=False,
                            untyped=True,
                            message=msg,
                        )
                    )
                else:
                    src_label = prev_source or pipeline.steps[idx - 1][0]
                    edge_reports.append(
                        EdgeValidationIssue(
                            source=src_label,
                            target=step_name,
                            compatible=True,
                            untyped=True,
                            message="untyped step edge (backward compatible)",
                        )
                    )
            else:
                src_label = prev_source or pipeline.steps[idx - 1][0]
                allow_conv = isinstance(step_inst, BaseBlock)
                compat = check_contract_compatibility(
                    current_x_contract,
                    sc.input_contract,
                    allow_approximate=allow_approximate,
                    allow_problem_level=allow_problem_level,
                    allow_conversion=allow_conv,
                )
                warnings.extend(
                    f"[step {src_label}->{step_name}] {w}" for w in compat.warnings
                )
                if not compat.compatible:
                    msg = (
                        f"Incompatible step connection {src_label!r} -> {step_name!r}: "
                        + "; ".join(compat.errors)
                    )
                    errors.append(msg)
                    edge_reports.append(
                        EdgeValidationIssue(
                            source=src_label,
                            target=step_name,
                            compatible=False,
                            compatibility=compat,
                            message=msg,
                        )
                    )
                else:
                    edge_reports.append(
                        EdgeValidationIssue(
                            source=src_label,
                            target=step_name,
                            compatible=True,
                            compatibility=compat,
                            message="ok",
                        )
                    )

        if sc is not None:
            if _produces_next_x(step_inst):
                current_x_contract = sc.output_contract
                prev_source = step_name
            elif current_x_contract is None:
                # optimize のみの Step は X をそのまま次へ通す
                current_x_contract = sc.input_contract
                prev_source = step_name
        else:
            if _produces_next_x(step_inst):
                current_x_contract = None
                prev_source = step_name

    return PipelineContractReport(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        edge_reports=edge_reports,
        control_flow_checks={"kind": "sequential"},
        node_contracts=node_summary,
    )


class TypedStep(QdBaseStep):
    """メモリ内関数／既存 Step へ `StepIOContract` を付与する型付き Step ラッパー。"""

    def __init__(
        self,
        fn_or_step: Union[Callable[..., Any], QdBaseStep],
        io_contract: StepIOContract,
        *,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(io_contract, StepIOContract):
            raise TypeError("io_contract must be a StepIOContract")
        super().__init__()
        self._target = fn_or_step
        self.io_contract = io_contract
        self.name = name or getattr(fn_or_step, "__name__", type(fn_or_step).__name__)

    def transform(self, X: Any) -> Any:
        self.io_contract.assert_valid_input(X, context=f"step:{self.name}:input")
        if callable(self._target) and not isinstance(self._target, QdBaseStep):
            out = self._target(X)
        elif (
            hasattr(self._target, "transform")
            and type(self._target).transform is not QdBaseStep.transform
        ):
            out = self._target.transform(X)
        elif hasattr(self._target, "optimize"):
            out = self._target.optimize(X)
        else:
            out = X
        self.io_contract.assert_valid_output(out, context=f"step:{self.name}:output")
        return out

    def optimize(self, X: Any = None, y: Any = None) -> Any:
        self.io_contract.assert_valid_input(X, context=f"step:{self.name}:input")
        if callable(self._target) and not isinstance(self._target, QdBaseStep):
            out = self._target(X)
        elif hasattr(self._target, "optimize"):
            out = self._target.optimize(X, y)
        elif hasattr(self._target, "transform"):
            out = self._target.transform(X)
        else:
            raise AttributeError(f"{self.name} cannot execute optimize")
        self.io_contract.assert_valid_output(out, context=f"step:{self.name}:output")
        return out


class TypedPipeline:
    """`QdPipelineModel` と `AdvancedPipelineRuntime` を束ねる型付き Pipeline ファサード。

    新規の実行エンジンを重複実装せず、既存の `QdPipelineModel` と
    `AdvancedPipelineRuntime` に検証と実行を委譲する。
    """

    def __init__(
        self,
        name: str = "typed_pipeline",
        *,
        control_flow: Optional[ControlFlowSpec] = None,
        registry: Optional[ComponentRegistry] = None,
        strict: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
        input_contract: Optional[DataContract] = None,
        output_contract: Optional[DataContract] = None,
    ) -> None:
        self.model = QdPipelineModel(
            name=name,
            control_flow=control_flow or ControlFlowSpec(kind="graph"),
            input_schema=input_contract.to_schema_dict() if input_contract else None,
            output_schema=output_contract.to_schema_dict() if output_contract else None,
        )
        self.registry = registry or default_registry
        self.strict = strict
        self.allow_approximate = allow_approximate
        self.allow_problem_level = allow_problem_level

    @classmethod
    def from_model(
        cls,
        model: QdPipelineModel,
        *,
        registry: Optional[ComponentRegistry] = None,
        strict: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
    ) -> "TypedPipeline":
        tp = cls(
            name=model.name,
            control_flow=model.control_flow,
            registry=registry,
            strict=strict,
            allow_approximate=allow_approximate,
            allow_problem_level=allow_problem_level,
        )
        tp.model = QdPipelineModel.from_dict(model.to_dict())
        return tp

    def add_step(
        self,
        node_id: str,
        type_id: Any,
        *,
        parameters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        io_contract: Optional[StepIOContract] = None,
        input_contract: Optional[DataContract] = None,
        output_contract: Optional[DataContract] = None,
    ) -> "TypedPipeline":
        from qudas.algorithms.base import QdAlgorithm
        from qudas.pipeline.algorithm_adapter import AlgorithmStepAdapter

        if isinstance(type_id, QdAlgorithm):
            adapter = AlgorithmStepAdapter(type_id)
        elif isinstance(type_id, AlgorithmStepAdapter):
            adapter = type_id
        else:
            adapter = None

        if adapter is not None:
            node = adapter.to_pipeline_node(node_id)
            merged_params = dict(node.parameters or {})
            if parameters:
                merged_params.update(parameters)
            merged_meta = dict(node.metadata or {})
            if metadata:
                merged_meta.update(metadata)
            alg_io = adapter.io_contract
            in_c = input_contract or (
                io_contract.input_contract if io_contract else alg_io.input_contract
            )
            out_c = output_contract or (
                io_contract.output_contract if io_contract else alg_io.output_contract
            )
            self.model.add_node(
                node_id,
                node.type_id,
                parameters=merged_params,
                metadata=merged_meta,
                input_contract=in_c,
                output_contract=out_c,
            )
            return self

        if not isinstance(type_id, str):
            raise TypeError(
                f"type_id must be str, QdAlgorithm, or AlgorithmStepAdapter, got {type(type_id).__name__}"
            )

        in_c = input_contract or (io_contract.input_contract if io_contract else None)
        out_c = output_contract or (
            io_contract.output_contract if io_contract else None
        )
        self.model.add_node(
            node_id,
            type_id,
            parameters=parameters,
            metadata=metadata,
            input_contract=in_c,
            output_contract=out_c,
        )
        return self

    def add_subpipeline(
        self,
        node_id: str,
        sub_model: Union[QdPipelineModel, "TypedPipeline"],
        *,
        input_contract: Optional[DataContract] = None,
        output_contract: Optional[DataContract] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "TypedPipeline":
        inner = sub_model.model if isinstance(sub_model, TypedPipeline) else sub_model
        meta = dict(metadata or {})
        meta.setdefault("role", "subpipeline")
        self.model.add_node(
            node_id,
            "qudas.subpipeline",
            parameters={"model": inner.to_dict()},
            metadata=meta,
            input_contract=input_contract,
            output_contract=output_contract,
        )
        return self

    def connect(
        self,
        source: str,
        target: str,
        *,
        label: Optional[str] = None,
        allow_conversion: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
        converter_id: Optional[str] = None,
    ) -> "TypedPipeline":
        self.model.add_edge(
            source,
            target,
            label=label,
            allow_conversion=allow_conversion,
            allow_approximate=allow_approximate,
            allow_problem_level=allow_problem_level,
            converter_id=converter_id,
        )
        return self

    def set_loop(
        self,
        *,
        iterations: int,
        max_iterations: Optional[int] = None,
        terminate_when: Optional[Dict[str, Any]] = None,
        loop_feedback: bool = True,
    ) -> "TypedPipeline":
        details: Dict[str, Any] = {}
        if max_iterations is not None:
            details["max_iterations"] = int(max_iterations)
        if terminate_when is not None:
            details["terminate_when"] = dict(terminate_when)
        self.model.control_flow = ControlFlowSpec(
            kind="loop",
            iterations=int(iterations),
            details=details,
        )
        self.model.metadata["loop_feedback"] = bool(loop_feedback)
        return self

    def set_parallel(
        self,
        branches: Sequence[Sequence[str]],
        *,
        join: Optional[str] = None,
    ) -> "TypedPipeline":
        details: Dict[str, Any] = {"branches": [list(b) for b in branches]}
        if join is not None:
            details["join"] = join
        self.model.control_flow = ControlFlowSpec(kind="parallel", details=details)
        return self

    def set_branch(
        self,
        *,
        condition: Dict[str, Any],
        true_nodes: Sequence[str],
        false_nodes: Sequence[str],
        join: Optional[str] = None,
    ) -> "TypedPipeline":
        details: Dict[str, Any] = {
            "condition": dict(condition),
            "true_nodes": list(true_nodes),
            "false_nodes": list(false_nodes),
        }
        if join is not None:
            details["join"] = join
        self.model.control_flow = ControlFlowSpec(kind="branch", details=details)
        return self

    def validate(self) -> PipelineContractReport:
        report = self.model.validate_contracts(
            registry=self.registry,
            strict=self.strict,
            allow_approximate=self.allow_approximate,
            allow_problem_level=self.allow_problem_level,
        )
        struct_errs = [
            e
            for e in self.model.validate(
                self.registry,
                strict_contracts=self.strict,
                allow_approximate=self.allow_approximate,
                allow_problem_level=self.allow_problem_level,
            )
            if e not in report.errors
        ]
        if struct_errs:
            report.errors = struct_errs + report.errors
            report.valid = False
        return report

    def assert_valid(self) -> PipelineContractReport:
        report = self.validate()
        if not report.valid:
            raise ContractViolationError(
                "TypedPipeline validation failed: " + "; ".join(report.errors),
                violations=report.errors,
            )
        return report

    def run(
        self,
        X: Any = None,
        y: Any = None,
        *,
        mode: str = "optimize",
        parallel_workers: int = 0,
    ) -> Any:
        """検証後に Advanced Runtime へ委譲して実行する。

        Returns
        -------
        Any
            最終ノードの出力。``QdPipelineModel.run`` と同じ契約。
            3階層 Application Pipeline では Application Output dict
            （主キーは各 Adapter の ``output_schema`` / ``execute`` Returns）。
        """
        self.assert_valid()
        from .runtime import AdvancedPipelineRuntime

        rt = AdvancedPipelineRuntime(
            self.model,
            registry=self.registry,
            parallel_workers=parallel_workers,
            allow_approximate=self.allow_approximate,
            allow_problem_level=self.allow_problem_level,
        )
        return rt.run(X, y, mode=mode)

    def to_model(self) -> QdPipelineModel:
        return QdPipelineModel.from_dict(self.model.to_dict())

    def save(self, path: Union[str, Path]) -> None:
        self.assert_valid()
        self.model.save(path)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        registry: Optional[ComponentRegistry] = None,
        strict: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
    ) -> "TypedPipeline":
        model = QdPipelineModel.load(path)
        tp = cls.from_model(
            model,
            registry=registry,
            strict=strict,
            allow_approximate=allow_approximate,
            allow_problem_level=allow_problem_level,
        )
        tp.assert_valid()
        return tp


__all__ = [
    "EdgeValidationIssue",
    "PipelineContractReport",
    "resolve_step_io_contract",
    "resolve_node_contracts",
    "validate_pipeline_model_contracts",
    "validate_pipeline_contracts",
    "TypedStep",
    "TypedPipeline",
]
