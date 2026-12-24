"""`QdAlgorithm` を既存 `QdPipeline` の Step 契約へ接続する薄い Adapter。

責務:
- `QdAlgorithm` 本体へ実行状態（`models` / `results` / `global_params`）を混入させない。
- `StepIOContract` に基づいて入力（Problem または Problem を包む ArtifactBase）と
  出力（`QdExperimentResult`）を検証する。
- 実行は `self.algorithm.run(problem)` にそのまま委譲し、Runner ロジックを再実装しない。
- `QdPipeline.to_model()` での `QdPipelineNode` 変換情報を提供する。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from qudas.algorithms.base import QdAlgorithm
from qudas.core.contract import StepIOContract
from qudas.pipeline.artifacts import ArtifactBase
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.model import QdPipelineNode
from qudas.result.common import QdExperimentResult


class AlgorithmStepAdapter(OptimizerStep):
    """`QdAlgorithm` を `QdPipeline` の Step として実行するための薄いアダプタ。"""

    def __init__(self, algorithm: QdAlgorithm) -> None:
        if not isinstance(algorithm, QdAlgorithm):
            raise TypeError(
                f"AlgorithmStepAdapter expects a QdAlgorithm instance, "
                f"got {type(algorithm).__name__}"
            )
        super().__init__()
        self.algorithm: QdAlgorithm = algorithm

    @property
    def io_contract(self) -> StepIOContract:
        return self.algorithm.io_contract

    def _resolve_problem(self, X: Any) -> Any:
        # ArtifactBase で包まれた Problem をアンラップ
        if isinstance(X, ArtifactBase):
            candidate = X.data
        else:
            candidate = X

        if candidate is not None:
            return candidate

        # context / global_params からのフォールバック（既存 built-in step と整合）
        ctx = self.get_context() if hasattr(self, "get_context") else {}
        if isinstance(ctx, dict):
            if ctx.get("problem") is not None:
                return ctx["problem"]
            params = ctx.get("params") or {}
            if isinstance(params, dict) and params.get("problem") is not None:
                return params["problem"]
        if hasattr(self, "global_params") and isinstance(self.global_params, dict):
            if self.global_params.get("problem") is not None:
                return self.global_params["problem"]
        return None

    def optimize(self, X: Any = None, y: Any = None) -> QdExperimentResult:
        """I/O Contract を検証したうえで `algorithm.run(problem)` へ委譲する。"""
        problem = self._resolve_problem(X)
        self.algorithm.io_contract.assert_valid_input(
            problem,
            context=f"pipeline_step:{self.algorithm.algorithm_id}",
        )
        return self.algorithm.run(problem)

    def to_pipeline_node(self, node_id: str) -> QdPipelineNode:
        """永続化可能な `QdPipelineNode` へ変換する。"""
        type_id = self.algorithm.pipeline_step_type_id or "qudas.algorithm.runner"
        if type_id == "qudas.algorithm.runner":
            node_params: Dict[str, Any] = {
                "algorithm_id": self.algorithm.algorithm_id,
                "algorithm_params": self.algorithm.get_parameters(),
            }
        else:
            node_params = self.algorithm.get_parameters()
        return QdPipelineNode(
            id=node_id,
            type_id=type_id,
            parameters=node_params,
            metadata={"algorithm_id": self.algorithm.algorithm_id},
        )

    def __repr__(self) -> str:
        return f"AlgorithmStepAdapter({self.algorithm!r})"


__all__ = ["AlgorithmStepAdapter"]
