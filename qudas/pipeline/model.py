"""永続化可能な Pipeline Model（実行時 QdPipeline とは分離）。

注意: QdPipeline.models は学習・実行オブジェクトの格納領域であり、
本モジュールの Pipeline Model（計算仕様）とは別概念である。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Union

from qudas.core.contract import ContractViolationError, DataContract, StepIOContract
from qudas.model.envelope import QdModelEnvelope
from qudas.model.schema import SCHEMA_VERSION, ModelType

from .registry import ComponentRegistry, default_registry

if TYPE_CHECKING:
    from .typed import PipelineContractReport

_SECRET_KEYS = frozenset(
    {"token", "api_key", "password", "secret", "access_token", "private_key"}
)


def _find_secret_paths(obj: Any, prefix: str = "") -> List[str]:
    """辞書・リスト構造から認証情報キーを再帰的に検出する。"""
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in _SECRET_KEYS:
                found.append(path)
            else:
                found.extend(_find_secret_paths(v, path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            found.extend(_find_secret_paths(item, f"{prefix}[{idx}]"))
    return found


@dataclass
class QdPipelineNode:
    """Pipeline 上の計算ノード。"""

    id: str
    type_id: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    input_contract: Optional[DataContract] = None
    output_contract: Optional[DataContract] = None

    @property
    def io_contract(self) -> Optional[StepIOContract]:
        if self.input_contract is not None and self.output_contract is not None:
            return StepIOContract(self.input_contract, self.output_contract)
        return None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "type_id": self.type_id,
            "parameters": self.parameters,
            "metadata": self.metadata,
        }
        if self.input_contract is not None:
            d["input_contract"] = self.input_contract.to_schema_dict()
        if self.output_contract is not None:
            d["output_contract"] = self.output_contract.to_schema_dict()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QdPipelineNode":
        if "id" not in data or "type_id" not in data:
            raise ValueError("Node requires 'id' and 'type_id'")
        in_c = data.get("input_contract")
        out_c = data.get("output_contract")
        return cls(
            id=str(data["id"]),
            type_id=str(data["type_id"]),
            parameters=dict(data.get("parameters") or {}),
            metadata=dict(data.get("metadata") or {}),
            input_contract=(
                DataContract.from_schema_dict(in_c)
                if isinstance(in_c, dict)
                else in_c
            ),
            output_contract=(
                DataContract.from_schema_dict(out_c)
                if isinstance(out_c, dict)
                else out_c
            ),
        )


@dataclass
class QdPipelineEdge:
    """データ依存（src → dst）。"""

    source: str
    target: str
    label: Optional[str] = None
    source_port: Optional[str] = None
    target_port: Optional[str] = None
    allow_conversion: bool = False
    allow_approximate: bool = False
    allow_problem_level: bool = False
    converter_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"source": self.source, "target": self.target}
        if self.label is not None:
            d["label"] = self.label
        if self.source_port is not None:
            d["source_port"] = self.source_port
        if self.target_port is not None:
            d["target_port"] = self.target_port
        if self.allow_conversion:
            d["allow_conversion"] = True
        if self.allow_approximate:
            d["allow_approximate"] = True
        if self.allow_problem_level:
            d["allow_problem_level"] = True
        if self.converter_id is not None:
            d["converter_id"] = self.converter_id
        if self.metadata:
            d["metadata"] = dict(self.metadata)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QdPipelineEdge":
        if "source" not in data or "target" not in data:
            raise ValueError("Edge requires 'source' and 'target'")
        return cls(
            source=str(data["source"]),
            target=str(data["target"]),
            label=data.get("label"),
            source_port=data.get("source_port"),
            target_port=data.get("target_port"),
            allow_conversion=bool(data.get("allow_conversion", False)),
            allow_approximate=bool(data.get("allow_approximate", False)),
            allow_problem_level=bool(data.get("allow_problem_level", False)),
            converter_id=data.get("converter_id"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ControlFlowSpec:
    """制御フロー仕様。

    kind:
      - sequential: ノード順次（edges のトポロジまたは nodes の順序）
      - loop: 明示的な反復（iterations / details.max_iterations）
      - branch / join / parallel / graph: AdvancedPipelineRuntime が実行
    """

    kind: str = "sequential"
    iterations: int = 1
    loop_over: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "iterations": self.iterations,
            "loop_over": self.loop_over,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ControlFlowSpec":
        data = data or {}
        return cls(
            kind=str(data.get("kind", "sequential")),
            iterations=int(data.get("iterations", 1)),
            loop_over=data.get("loop_over"),
            details=dict(data.get("details") or {}),
        )


@dataclass
class QdPipelineModel:
    """再利用・保存可能な Pipeline 計算モデル。"""

    nodes: List[QdPipelineNode] = field(default_factory=list)
    edges: List[QdPipelineEdge] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    control_flow: ControlFlowSpec = field(default_factory=ControlFlowSpec)
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: str = SCHEMA_VERSION
    name: str = "pipeline"
    # ONNX 参考の交換メタ（認証情報は入れない）
    dependencies: List[str] = field(default_factory=list)
    execution_requirements: Dict[str, Any] = field(default_factory=dict)
    backend_capabilities: Dict[str, Any] = field(default_factory=dict)

    # ---- 構築 ---------------------------------------------------------
    def add_node(
        self,
        node_id: str,
        type_id: str,
        parameters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        input_contract: Optional[DataContract] = None,
        output_contract: Optional[DataContract] = None,
    ) -> "QdPipelineModel":
        if any(n.id == node_id for n in self.nodes):
            raise ValueError(f"Duplicate node id: {node_id}")
        self.nodes.append(
            QdPipelineNode(
                id=node_id,
                type_id=type_id,
                parameters=dict(parameters or {}),
                metadata=dict(metadata or {}),
                input_contract=input_contract,
                output_contract=output_contract,
            )
        )
        return self

    def add_edge(
        self,
        source: str,
        target: str,
        label: Optional[str] = None,
        *,
        source_port: Optional[str] = None,
        target_port: Optional[str] = None,
        allow_conversion: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
        converter_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "QdPipelineModel":
        ids = {n.id for n in self.nodes}
        if source not in ids or target not in ids:
            raise ValueError(f"Edge endpoints must exist: {source} -> {target}")
        self.edges.append(
            QdPipelineEdge(
                source=source,
                target=target,
                label=label,
                source_port=source_port,
                target_port=target_port,
                allow_conversion=allow_conversion,
                allow_approximate=allow_approximate,
                allow_problem_level=allow_problem_level,
                converter_id=converter_id,
                metadata=dict(metadata or {}),
            )
        )
        return self

    def with_parameters(self, **updates: Any) -> "QdPipelineModel":
        """パラメータの部分更新（コピーを返す）。"""
        clone = self.from_dict(self.to_dict())
        clone.parameters.update(updates)
        return clone

    def with_node_parameters(self, node_id: str, **updates: Any) -> "QdPipelineModel":
        clone = self.from_dict(self.to_dict())
        for n in clone.nodes:
            if n.id == node_id:
                n.parameters.update(updates)
                return clone
        raise KeyError(f"Unknown node id: {node_id}")

    # ---- 検証 ---------------------------------------------------------
    def _collect_secret_paths(self) -> List[str]:
        found: List[str] = []
        found.extend(_find_secret_paths(self.parameters, "parameters"))
        found.extend(_find_secret_paths(self.context, "context"))
        found.extend(_find_secret_paths(self.metadata, "metadata"))
        found.extend(
            _find_secret_paths(self.execution_requirements, "execution_requirements")
        )
        found.extend(
            _find_secret_paths(self.backend_capabilities, "backend_capabilities")
        )
        for n in self.nodes:
            found.extend(_find_secret_paths(n.parameters, f"nodes.{n.id}.parameters"))
            found.extend(_find_secret_paths(n.metadata, f"nodes.{n.id}.metadata"))
        return found

    def validate_contracts(
        self,
        registry: Optional[ComponentRegistry] = None,
        *,
        strict: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
    ) -> "PipelineContractReport":
        """Pipeline Model 全体の I/O Contract および DAG エッジ整合性を検証する。"""
        from .typed import validate_pipeline_model_contracts

        return validate_pipeline_model_contracts(
            self,
            registry=registry or default_registry,
            strict=strict,
            allow_approximate=allow_approximate,
            allow_problem_level=allow_problem_level,
        )

    def validate(
        self,
        registry: Optional[ComponentRegistry] = None,
        *,
        strict_contracts: bool = False,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
    ) -> List[str]:
        """妥当性検証。エラー文字列のリスト（空なら OK）。"""
        registry = registry or default_registry
        errors: List[str] = []
        if not self.nodes:
            errors.append("Pipeline model has no nodes")
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            errors.append("Node ids must be unique")
        id_set = set(ids)
        for e in self.edges:
            if e.source not in id_set:
                errors.append(f"Edge source missing: {e.source}")
            if e.target not in id_set:
                errors.append(f"Edge target missing: {e.target}")
        for n in self.nodes:
            # Sub-pipeline はレジストリ外の特殊 type_id
            if n.type_id == "qudas.subpipeline":
                if "model" not in (n.parameters or {}) and "pipeline_model" not in (
                    n.parameters or {}
                ):
                    errors.append(
                        f"Sub-pipeline node {n.id} requires parameters.model"
                    )
                continue
            if not registry.has(n.type_id):
                errors.append(f"Unregistered type_id: {n.type_id} (node={n.id})")
            # 演算メタ（任意）
            op_ver = (n.metadata or {}).get("op_version")
            if op_ver is not None and not isinstance(op_ver, str):
                errors.append(f"node {n.id}: metadata.op_version must be str")
        kind = self.control_flow.kind
        allowed_kinds = {
            "sequential",
            "loop",
            "branch",
            "join",
            "parallel",
            "graph",
        }
        if kind not in allowed_kinds:
            errors.append(f"Unknown control_flow.kind={kind!r}")
        if self.control_flow.iterations < 1:
            errors.append("control_flow.iterations must be >= 1")
        max_iter = (self.control_flow.details or {}).get("max_iterations")
        if max_iter is not None and int(max_iter) < 1:
            errors.append("control_flow.details.max_iterations must be >= 1")
        # サイクル検出（edges がある場合）。loop は制御で反復するためグラフ閉路は禁止のまま。
        if self.edges:
            adj: Dict[str, List[str]] = {i: [] for i in id_set}
            for e in self.edges:
                if e.source in adj:
                    adj[e.source].append(e.target)
            visiting, visited = set(), set()

            def dfs(u: str) -> bool:
                if u in visiting:
                    return True
                if u in visited:
                    return False
                visiting.add(u)
                for v in adj.get(u, []):
                    if dfs(v):
                        return True
                visiting.remove(u)
                visited.add(u)
                return False

            for i in id_set:
                if dfs(i):
                    errors.append("Pipeline graph contains a cycle")
                    break

        # 秘密情報の混入チェック（model 全体・各 node 再帰）
        for secret_path in self._collect_secret_paths():
            errors.append(f"Refusing to store secret field in model: {secret_path}")

        # Typed Pipeline Contract / DAG エッジ整合性検証
        if self.nodes:
            contract_report = self.validate_contracts(
                registry=registry,
                strict=strict_contracts,
                allow_approximate=allow_approximate,
                allow_problem_level=allow_problem_level,
            )
            errors.extend(contract_report.errors)

        return errors

    def check_environment_compatibility(
        self,
        registry: Optional[ComponentRegistry] = None,
    ) -> Dict[str, Any]:
        """異環境での再実行に必要な Component / Algorithm / Adapter / 依存を確認する。"""
        registry = registry or default_registry
        missing_components: List[str] = []
        missing_algorithms: List[str] = []
        missing_adapters: List[str] = []
        missing_dependencies: List[str] = []
        warnings: List[str] = []

        def _check_nodes(model: "QdPipelineModel") -> None:
            for n in model.nodes:
                if n.type_id == "qudas.subpipeline":
                    sub_raw = (n.parameters or {}).get("model") or (n.parameters or {}).get(
                        "pipeline_model"
                    )
                    if isinstance(sub_raw, QdPipelineModel):
                        _check_nodes(sub_raw)
                    elif isinstance(sub_raw, dict):
                        _check_nodes(QdPipelineModel.from_dict(sub_raw))
                    continue
                if not registry.has(n.type_id):
                    missing_components.append(f"{n.id}:{n.type_id}")
                if n.type_id == "qudas.algorithm.runner":
                    alg_id = (n.parameters or {}).get("algorithm_id")
                    if alg_id:
                        from qudas.algorithm.registry import ALGORITHM_REGISTRY
                        from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY

                        if (
                            alg_id not in ALGORITHM_CLASS_REGISTRY
                            and alg_id not in ALGORITHM_REGISTRY
                        ):
                            missing_algorithms.append(str(alg_id))
                if n.type_id in ("qudas.application.encode", "qudas.application.decode"):
                    adapter_id = (n.parameters or {}).get("adapter_id")
                    if adapter_id:
                        from qudas.application.base import APPLICATION_ADAPTER_REGISTRY

                        if adapter_id not in APPLICATION_ADAPTER_REGISTRY:
                            missing_adapters.append(str(adapter_id))

        _check_nodes(self)

        pkg_import_map = {
            "qiskit-aer": "qiskit_aer",
            "scikit-learn": "sklearn",
            "PuLP": "pulp",
        }
        for dep in self.dependencies:
            mod_name = pkg_import_map.get(dep, dep.replace("-", "_"))
            if importlib.util.find_spec(mod_name) is None:
                missing_dependencies.append(dep)
        for dep in (self.backend_capabilities or {}).get("required_dependencies") or []:
            mod_name = pkg_import_map.get(dep, dep.replace("-", "_"))
            if importlib.util.find_spec(mod_name) is None and dep not in missing_dependencies:
                missing_dependencies.append(dep)

        incompatible_requirements: List[str] = []
        py_req = (self.execution_requirements or {}).get("python")
        if isinstance(py_req, str) and py_req.startswith(">="):
            import sys

            try:
                parts = tuple(int(x) for x in py_req[2:].strip().split(".")[:2])
                if len(parts) == 2 and sys.version_info[:2] < parts:
                    incompatible_requirements.append(
                        f"python {py_req} required, current={sys.version_info.major}.{sys.version_info.minor}"
                    )
            except ValueError:
                warnings.append(f"Unparsed python requirement: {py_req!r}")

        compatible = (
            not missing_components
            and not missing_algorithms
            and not missing_adapters
            and not missing_dependencies
            and not incompatible_requirements
        )
        return {
            "compatible": compatible,
            "missing_components": missing_components,
            "missing_algorithms": missing_algorithms,
            "missing_adapters": missing_adapters,
            "missing_dependencies": missing_dependencies,
            "incompatible_requirements": incompatible_requirements,
            "execution_requirements": dict(self.execution_requirements),
            "backend_capabilities": dict(self.backend_capabilities),
            "warnings": warnings,
        }

    # ---- シリアライズ -------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "version": self.version,
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "parameters": self.parameters,
            "context": self.context,
            "control_flow": self.control_flow.to_dict(),
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "metadata": self.metadata,
            "dependencies": list(self.dependencies),
            "execution_requirements": dict(self.execution_requirements),
        }
        if self.backend_capabilities:
            out["backend_capabilities"] = dict(self.backend_capabilities)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QdPipelineModel":
        if not isinstance(data, dict):
            raise TypeError("Pipeline model data must be a dict")
        required = ("nodes",)
        for k in required:
            if k not in data:
                raise ValueError(f"Pipeline model missing required field: {k}")
        nodes = [QdPipelineNode.from_dict(n) for n in data.get("nodes") or []]
        edges = [QdPipelineEdge.from_dict(e) for e in data.get("edges") or []]
        return cls(
            nodes=nodes,
            edges=edges,
            parameters=dict(data.get("parameters") or {}),
            context=dict(data.get("context") or {}),
            control_flow=ControlFlowSpec.from_dict(data.get("control_flow")),
            input_schema=data.get("input_schema"),
            output_schema=data.get("output_schema"),
            metadata=dict(data.get("metadata") or {}),
            version=str(data.get("version", SCHEMA_VERSION)),
            name=str(data.get("name", "pipeline")),
            dependencies=list(data.get("dependencies") or []),
            execution_requirements=dict(data.get("execution_requirements") or {}),
            backend_capabilities=dict(data.get("backend_capabilities") or {}),
        )

    def to_envelope(self) -> QdModelEnvelope:
        secret_paths = self._collect_secret_paths()
        if secret_paths:
            raise ValueError(
                f"Refusing to export secret field in pipeline model: {secret_paths[0]}"
            )
        backend_reqs = list(
            (self.execution_requirements or {}).get("backend_capabilities") or []
        )
        if self.backend_capabilities and self.backend_capabilities.get("algorithm_id"):
            cap_id = str(self.backend_capabilities["algorithm_id"])
            if cap_id not in backend_reqs:
                backend_reqs.append(cap_id)
        return QdModelEnvelope(
            model_type=ModelType.PIPELINE,
            payload=self.to_dict(),
            schema_version=self.version,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            parameters=self.parameters,
            dependencies=list(self.dependencies),
            backend_requirements=backend_reqs,
            metadata=self.metadata,
        )

    @classmethod
    def from_envelope(cls, envelope: QdModelEnvelope) -> "QdPipelineModel":
        if envelope.model_type != ModelType.PIPELINE:
            raise ValueError(
                f"Expected model_type=pipeline, got {envelope.model_type}"
            )
        return cls.from_dict(envelope.payload)

    def to_json(self, indent: int = 2) -> str:
        return self.to_envelope().to_json(indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "QdPipelineModel":
        return cls.from_envelope(QdModelEnvelope.from_json(text))

    def save(self, path: Union[str, Path]) -> None:
        self.to_envelope().save(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "QdPipelineModel":
        return cls.from_envelope(QdModelEnvelope.load(path))

    # ---- 実行接続 -----------------------------------------------------
    def ordered_node_ids(self) -> List[str]:
        """edges があればトポロジカル順、なければ定義順。"""
        if not self.edges:
            return [n.id for n in self.nodes]
        id_set = {n.id for n in self.nodes}
        indeg = {i: 0 for i in id_set}
        adj: Dict[str, List[str]] = {i: [] for i in id_set}
        for e in self.edges:
            adj[e.source].append(e.target)
            indeg[e.target] += 1
        queue = [i for i in [n.id for n in self.nodes] if indeg[i] == 0]
        order: List[str] = []
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        if len(order) != len(id_set):
            raise ValueError("Cannot order nodes (cycle or disconnected edges)")
        return order

    def needs_advanced_runtime(self) -> bool:
        kind = self.control_flow.kind
        if kind in ("branch", "join", "parallel", "graph"):
            return True
        if any(n.type_id == "qudas.subpipeline" for n in self.nodes):
            return True
        if any(
            (n.metadata or {}).get("role") in ("branch", "join", "subpipeline")
            for n in self.nodes
        ):
            return True
        return False

    def materialize(
        self, registry: Optional[ComponentRegistry] = None
    ) -> "Any":
        """登録済みコンポーネントから実行用 QdPipeline を生成する。

        Advanced 制御フローの場合は AdvancedPipelineRuntime を返す。
        """
        registry = registry or default_registry
        errors = self.validate(registry)
        contract_report = (
            self.validate_contracts(registry=registry) if self.nodes else None
        )
        if contract_report and contract_report.errors:
            raise ContractViolationError(
                "Invalid pipeline contracts: " + "; ".join(contract_report.errors),
                violations=contract_report.errors,
            )

        hard = [
            e
            for e in errors
            if "Unregistered" in e
            or "cycle" in e
            or "no nodes" in e
            or "Unknown control_flow" in e
            or "Refusing" in e
            or "Sub-pipeline" in e
        ]
        if hard:
            raise ValueError("Invalid pipeline model: " + "; ".join(hard))

        if self.needs_advanced_runtime():
            from .runtime import AdvancedPipelineRuntime

            return AdvancedPipelineRuntime(self, registry=registry)

        from .pipeline import QdPipeline
        from .typed import resolve_node_contracts

        node_map = {n.id: n for n in self.nodes}
        steps = []
        node_contracts: Dict[str, StepIOContract] = {}
        for nid in self.ordered_node_ids():
            node = node_map[nid]
            # グローバル parameters をノードへマージ（ノード優先）
            params = dict(self.parameters)
            params.update(node.parameters)
            instance = registry.create(node.type_id, params)
            if node.input_contract is not None or node.output_contract is not None:
                in_c, out_c, _ = resolve_node_contracts(
                    node, registry, global_params=self.parameters
                )
                if in_c is not None and out_c is not None:
                    node_contracts[nid] = StepIOContract(in_c, out_c)
            steps.append((nid, instance))

        pipe = QdPipeline(steps)
        if node_contracts:
            pipe._step_contracts.update(node_contracts)
        if self.context:
            pipe.set_context(dict(self.context))
        # 明示ループ
        iterations = self.control_flow.iterations
        if iterations > 1:

            class _Loop:
                loop_num = iterations

            pipe.global_iterator = _Loop()
        return pipe

    def run(
        self,
        X: Any = None,
        y: Any = None,
        mode: str = "optimize",
        registry: Optional[ComponentRegistry] = None,
        *,
        parallel_workers: int = 0,
    ) -> Any:
        """materialize して fit/optimize/predict を実行。"""
        if self.needs_advanced_runtime() or (
            self.control_flow.kind == "loop"
            and (self.control_flow.details or {}).get("terminate_when")
        ):
            from .runtime import AdvancedPipelineRuntime

            rt = AdvancedPipelineRuntime(
                self,
                registry=registry or default_registry,
                parallel_workers=parallel_workers,
            )
            return rt.run(X, y, mode=mode)

        pipe = self.materialize(registry=registry)
        if hasattr(pipe, "run") and pipe.__class__.__name__ == "AdvancedPipelineRuntime":
            return pipe.run(X, y, mode=mode)
        if mode == "fit":
            return pipe.fit(X, y)
        if mode == "optimize":
            return pipe.optimize(X, y)
        if mode == "predict":
            return pipe.predict(X)
        raise ValueError(f"Unknown mode: {mode}")

    # ---- visualization helpers --------------------------------------
    def visualization_graph(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {"id": n.id, "label": n.id, "type_id": n.type_id} for n in self.nodes
            ],
            "edges": [e.to_dict() for e in self.edges],
            "control_flow": self.control_flow.to_dict(),
        }
