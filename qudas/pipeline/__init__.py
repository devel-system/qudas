# pipeline/__init__.py

from .pipeline import QdPipeline
from .algorithm_adapter import AlgorithmStepAdapter
from .model import QdPipelineModel, QdPipelineNode, QdPipelineEdge, ControlFlowSpec
from .registry import ComponentRegistry, default_registry, register_builtin
from .runtime import AdvancedPipelineRuntime, PipelineRuntimeError, RuntimeState
from .typed import (
    EdgeValidationIssue,
    PipelineContractReport,
    TypedPipeline,
    TypedStep,
    resolve_node_contracts,
    resolve_step_io_contract,
    validate_pipeline_contracts,
    validate_pipeline_model_contracts,
)

# 組み込み Step をレジストリへ登録
from . import builtins as _builtins  # noqa: F401

# 旧コード・テスト互換
Pipeline = QdPipeline

__all__ = [
    "QdPipeline",
    "Pipeline",
    "AlgorithmStepAdapter",
    "QdPipelineModel",
    "QdPipelineNode",
    "QdPipelineEdge",
    "ControlFlowSpec",
    "ComponentRegistry",
    "default_registry",
    "register_builtin",
    "AdvancedPipelineRuntime",
    "PipelineRuntimeError",
    "RuntimeState",
    "EdgeValidationIssue",
    "PipelineContractReport",
    "TypedPipeline",
    "TypedStep",
    "resolve_node_contracts",
    "resolve_step_io_contract",
    "validate_pipeline_contracts",
    "validate_pipeline_model_contracts",
]
