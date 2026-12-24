"""Quantum Kernel Clustering Application Adapter (`clustering.quantum_kernel`) およびユーザー向けファサード。

処理フロー（共通 3 階層 I/O + Pipeline を再利用）:
    Application Input
      -> Data Validation / Preprocessing (特徴量検証 + 角度エンコーディング正規化)
      -> QuantumKernelProblem
      -> QuantumKernel Algorithm (量子処理: Fidelity Kernel 行列の推定)
      -> Classical Clustering (古典処理: Spectral / Agglomerative Clustering)
      -> Cluster Evaluation & Classical Baseline Comparison
      -> Application Output

注意:
- 量子処理はカーネル行列推定のみであり、最終クラスタリングは古典アルゴリズムであることを
  出力 (`computation_roles`) に明示する。
- 小規模データでの動作実証を、大規模データや一般的な機械学習優位性へ拡張して主張しない。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from qudas.algorithms.base import QdAlgorithm
from qudas.algorithms.quantum_kernel import QuantumKernel
from qudas.problem.kernel import QuantumKernelProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    COMMON_EVALUATION_REQUIRED,
    ApplicationAdapter,
    build_common_evaluation,
    register_application_adapter,
)

SUPPORTED_PREPROCESS = ("minmax_pi", "standardize_pi", "none")
SUPPORTED_CLUSTERING_METHODS = ("spectral", "agglomerative")


def _preprocess_features(
    X: np.ndarray,
    method: str = "minmax_pi",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """特徴量行列を量子特徴マップ入力用へ正規化する。"""
    X_arr = np.asarray(X, dtype=float)
    if method == "none":
        return X_arr.copy(), {"method": "none"}
    if method == "minmax_pi":
        mins = np.min(X_arr, axis=0)
        maxs = np.max(X_arr, axis=0)
        spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
        X_scaled = ((X_arr - mins) / spans) * math.pi
        return X_scaled, {
            "method": "minmax_pi",
            "min": mins.tolist(),
            "max": maxs.tolist(),
            "target_range": [0.0, math.pi],
        }
    if method == "standardize_pi":
        means = np.mean(X_arr, axis=0)
        stds = np.std(X_arr, axis=0)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        X_scaled = np.tanh((X_arr - means) / safe_stds) * (math.pi / 2.0)
        return X_scaled, {
            "method": "standardize_pi",
            "mean": means.tolist(),
            "std": stds.tolist(),
            "transform": "tanh(z) * (pi/2)",
        }
    raise ValueError(
        f"Unsupported preprocess method: {method!r} (expected one of {SUPPORTED_PREPROCESS})"
    )


def _cluster_from_kernel(
    K: np.ndarray,
    *,
    n_clusters: int,
    method: str = "spectral",
    random_state: int = 0,
) -> List[int]:
    """事前計算済みカーネル行列 (類似度行列) に対して古典クラスタリングを適用する。"""
    K_sym = 0.5 * (K + K.T)
    K_clipped = np.clip(K_sym, 0.0, 1.0)
    np.fill_diagonal(K_clipped, 1.0)

    if method == "spectral":
        from sklearn.cluster import SpectralClustering

        # すべて 0 の行があるとラプラシアンが特異になるため微小オフセットを付加
        affinity = np.clip(K_clipped, 1e-6, 1.0)
        sc = SpectralClustering(
            n_clusters=int(n_clusters),
            affinity="precomputed",
            random_state=int(random_state),
        )
        return [int(v) for v in sc.fit_predict(affinity)]
    if method == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering

        dist = np.clip(1.0 - K_clipped, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        agg = AgglomerativeClustering(
            n_clusters=int(n_clusters),
            metric="precomputed",
            linkage="average",
        )
        return [int(v) for v in agg.fit_predict(dist)]
    raise ValueError(
        f"Unsupported clustering_method: {method!r} (expected one of {SUPPORTED_CLUSTERING_METHODS})"
    )


def _compute_silhouette_from_kernel(
    K: np.ndarray, labels: Sequence[int]
) -> Optional[float]:
    unique_labels = set(labels)
    n = K.shape[0]
    if len(unique_labels) < 2 or len(unique_labels) >= n:
        return None
    from sklearn.metrics import silhouette_score

    K_sym = np.clip(0.5 * (K + K.T), 0.0, 1.0)
    dist = np.clip(1.0 - K_sym, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    return float(silhouette_score(dist, list(labels), metric="precomputed"))


@register_application_adapter("clustering.quantum_kernel")
class QuantumKernelClusteringAdapter(ApplicationAdapter):
    """Quantum Kernel 推定 + 古典クラスタリングを行う Application Adapter。"""

    adapter_id: str = "clustering.quantum_kernel"
    problem_id: str = "quantum_kernel"
    schema_version: str = "1.0.0"
    category: str = "clustering"
    problem_data_kind: str = "quantum_kernel_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "validate",
        "X_train",
        "train_sample_ids",
    )
    default_algorithm: str = "quantum_kernel.qiskit"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["n_clusters"],
            "anyOf": [
                {"required": ["features"]},
                {"required": ["records"]},
            ],
            "properties": {
                "records": {"type": "array"},
                "features": {"type": "array"},
                "sample_ids": {"type": "array"},
                "n_clusters": {"type": "integer", "minimum": 2},
                "preprocess": {"type": "string"},
                "clustering_method": {"type": "string"},
                "compare_classical_kernel": {"type": "string"},
                "random_state": {"type": "integer"},
                "name": {"type": "string"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "cluster_labels",
                "sample_ids",
                "assignments",
                "kernel_matrix",
                "kernel_diagnostics",
                "cluster_metrics",
                "classical_baseline_comparison",
                "computation_roles",
                "preprocessing",
                "evaluation",
            ],
            "properties": {
                "cluster_labels": {"type": "array"},
                "sample_ids": {"type": "array"},
                "assignments": {"type": "object"},
                "kernel_matrix": {"type": "array"},
                "kernel_diagnostics": {"type": "object"},
                "cluster_metrics": {"type": "object"},
                "classical_baseline_comparison": {"type": "object"},
                "computation_roles": {"type": "object"},
                "preprocessing": {"type": "object"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    @staticmethod
    def _extract_features_and_ids(
        app_input: Dict[str, Any],
    ) -> Tuple[np.ndarray, List[str]]:
        if "records" in app_input and app_input["records"] is not None:
            recs = app_input["records"]
            if not isinstance(recs, list) or len(recs) < 2:
                raise ValueError("records must be a list of at least 2 items")
            ids = [str(r.get("id", f"sample_{i}")) for i, r in enumerate(recs)]
            feats = np.asarray([r["features"] for r in recs], dtype=float)
            return feats, ids
        if "features" in app_input and app_input["features"] is not None:
            feats = np.asarray(app_input["features"], dtype=float)
            raw_ids = app_input.get("sample_ids")
            ids = (
                [str(s) for s in raw_ids]
                if raw_ids is not None
                else [f"sample_{i}" for i in range(feats.shape[0])]
            )
            return feats, ids
        raise ValueError("Input must provide either 'records' or 'features'")

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        try:
            feats, ids = self._extract_features_and_ids(app_input)
        except Exception as exc:  # noqa: BLE001
            return [str(exc)]

        if feats.ndim != 2 or feats.shape[0] < 2 or feats.shape[1] < 1:
            errors.append(
                f"features must be 2D array with >=2 samples and >=1 feature, got shape {feats.shape}"
            )
        elif not np.all(np.isfinite(feats)):
            errors.append("features must contain only finite numbers")

        if len(ids) != feats.shape[0]:
            errors.append(
                f"sample_ids length ({len(ids)}) != num samples ({feats.shape[0]})"
            )
        if len(set(ids)) != len(ids):
            errors.append("sample_ids must be unique")

        n_clusters = int(app_input.get("n_clusters", 0))
        if n_clusters < 2 or n_clusters >= feats.shape[0]:
            errors.append(
                f"n_clusters ({n_clusters}) must satisfy 2 <= n_clusters < num_samples ({feats.shape[0]})"
            )

        preprocess = str(app_input.get("preprocess", "minmax_pi"))
        if preprocess not in SUPPORTED_PREPROCESS:
            errors.append(
                f"preprocess must be one of {SUPPORTED_PREPROCESS}, got {preprocess!r}"
            )

        method = str(app_input.get("clustering_method", "spectral"))
        if method not in SUPPORTED_CLUSTERING_METHODS:
            errors.append(
                f"clustering_method must be one of {SUPPORTED_CLUSTERING_METHODS}, got {method!r}"
            )

        cls_k = str(app_input.get("compare_classical_kernel", "rbf"))
        if cls_k not in ("rbf", "linear"):
            errors.append(
                f"compare_classical_kernel must be 'rbf' or 'linear', got {cls_k!r}"
            )

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> QuantumKernelProblem:  # type: ignore[override]
        feats, ids = self._extract_features_and_ids(app_input)
        preprocess = str(app_input.get("preprocess", "minmax_pi"))
        X_scaled, prep_info = _preprocess_features(feats, method=preprocess)
        return QuantumKernelProblem(
            X_train=X_scaled,
            train_sample_ids=ids,
            name=str(app_input.get("name", "quantum_kernel_clustering")),
            metadata={
                "n_clusters": int(app_input["n_clusters"]),
                "clustering_method": str(
                    app_input.get("clustering_method", "spectral")
                ),
                "compare_classical_kernel": str(
                    app_input.get("compare_classical_kernel", "rbf")
                ),
                "random_state": int(app_input.get("random_state", 0)),
                "preprocessing": prep_info,
            },
        )

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: QuantumKernelProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        K_q = np.asarray(sol["kernel_matrix"], dtype=float)
        sample_ids = list(sol.get("train_sample_ids") or problem.train_sample_ids)

        meta = problem.metadata or {}
        n_clusters = int((app_input or {}).get("n_clusters", meta.get("n_clusters", 2)))
        method = str(
            (app_input or {}).get(
                "clustering_method", meta.get("clustering_method", "spectral")
            )
        )
        cls_kernel_name = str(
            (app_input or {}).get(
                "compare_classical_kernel", meta.get("compare_classical_kernel", "rbf")
            )
        )
        random_state = int(
            (app_input or {}).get("random_state", meta.get("random_state", 0))
        )

        # 古典クラスタリングを量子カーネル行列へ適用
        q_labels = _cluster_from_kernel(
            K_q, n_clusters=n_clusters, method=method, random_state=random_state
        )
        q_sil = _compute_silhouette_from_kernel(K_q, q_labels)
        cluster_sizes: Dict[str, int] = {}
        for lb in q_labels:
            cluster_sizes[str(lb)] = cluster_sizes.get(str(lb), 0) + 1

        # 同一データ・同一クラスタリング手法による古典カーネル比較
        cls_out = problem.classical_kernel_matrix(kernel=cls_kernel_name)
        K_cls = np.asarray(cls_out["train_kernel"], dtype=float)
        cls_labels = _cluster_from_kernel(
            K_cls, n_clusters=n_clusters, method=method, random_state=random_state
        )
        cls_sil = _compute_silhouette_from_kernel(K_cls, cls_labels)

        from sklearn.metrics import adjusted_rand_score

        ari_vs_classical = float(adjusted_rand_score(cls_labels, q_labels))
        cls_comp = dict(sol.get("classical_comparison") or {})

        return {
            "cluster_labels": q_labels,
            "sample_ids": sample_ids,
            "assignments": {sid: int(lb) for sid, lb in zip(sample_ids, q_labels)},
            "kernel_matrix": K_q.tolist(),
            "kernel_diagnostics": dict(sol.get("diagnostics") or {}),
            "cluster_metrics": {
                "n_clusters": n_clusters,
                "clustering_method": method,
                "silhouette_score": q_sil,
                "cluster_sizes": cluster_sizes,
            },
            "classical_baseline_comparison": {
                "classical_kernel": cls_kernel_name,
                "classical_cluster_labels": cls_labels,
                "classical_silhouette_score": cls_sil,
                "adjusted_rand_index_vs_classical": ari_vs_classical,
                "kernel_alignment": cls_comp.get("kernel_alignment"),
                "frobenius_distance": cls_comp.get("frobenius_distance"),
                "scope_note": (
                    "Small-scale benchmark comparison only; does not imply general ML advantage."
                ),
            },
            "computation_roles": {
                "quantum": "kernel_matrix_estimation",
                "classical": f"preprocessing_and_{method}_clustering",
                "hybrid": True,
            },
            "preprocessing": dict(meta.get("preprocessing") or {}),
            "evaluation": build_common_evaluation(result),
        }


class QuantumKernelClustering:
    """実データから Quantum Kernel Clustering を実行できる高レベル Application クラス。

    内部では ``QuantumKernelClusteringAdapter`` と共通 ``QuantumKernel`` /
    ``QdPipelineModel`` を再利用する。

    Examples
    --------
    >>> from qudas.applications import QuantumKernelClustering  # doctest: +SKIP
    >>> app = QuantumKernelClustering(  # doctest: +SKIP
    ...     features=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
    ...     n_clusters=2,
    ... )
    >>> out = app.solve(backend="pennylane", execution_mode="exact")  # doctest: +SKIP
    >>> out["cluster_labels"]  # doctest: +SKIP
    [0, 0, 1, 1]
    """

    def __init__(
        self,
        features: Optional[Sequence[Sequence[float]]] = None,
        *,
        records: Optional[Sequence[Dict[str, Any]]] = None,
        sample_ids: Optional[Sequence[str]] = None,
        n_clusters: int = 2,
        preprocess: str = "minmax_pi",
        clustering_method: str = "spectral",
        compare_classical_kernel: str = "rbf",
        random_state: int = 0,
        name: str = "quantum_kernel_clustering",
    ) -> None:
        self.adapter = QuantumKernelClusteringAdapter()
        payload: Dict[str, Any] = {
            "n_clusters": int(n_clusters),
            "preprocess": str(preprocess),
            "clustering_method": str(clustering_method),
            "compare_classical_kernel": str(compare_classical_kernel),
            "random_state": int(random_state),
            "name": str(name),
        }
        if records is not None:
            payload["records"] = [dict(r) for r in records]
        elif features is not None:
            payload["features"] = [[float(v) for v in row] for row in features]
            if sample_ids is not None:
                payload["sample_ids"] = [str(s) for s in sample_ids]
        self.app_input = payload
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> QuantumKernelProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        eff_alg = (
            algorithm
            if algorithm is not None
            else (
                QuantumKernel(**algorithm_params)
                if algorithm_params
                else "quantum_kernel.qiskit"
            )
        )
        return self.adapter.build_pipeline_model(eff_alg)

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """Quantum Kernel Clustering を実行する。

        ``algorithm is None`` のとき ``**params`` は ``QuantumKernel(**params)`` に渡る
        （例: ``backend`` / ``execution_mode`` / ``feature_map``）。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``cluster_labels`` / ``assignments`` / ``sample_ids``
            - ``cluster_metrics`` / ``kernel_diagnostics``
            - ``classical_baseline_comparison`` / ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> from qudas.applications import QuantumKernelClustering  # doctest: +SKIP
        >>> app = QuantumKernelClustering(  # doctest: +SKIP
        ...     features=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
        ...     n_clusters=2,
        ... )
        >>> out = app.solve(backend="pennylane", execution_mode="exact")  # doctest: +SKIP
        >>> out["cluster_labels"]  # doctest: +SKIP
        [0, 0, 1, 1]
        """
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = (
                QuantumKernel(**params) if params else QuantumKernel()
            )
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)


__all__ = [
    "SUPPORTED_PREPROCESS",
    "SUPPORTED_CLUSTERING_METHODS",
    "QuantumKernelClusteringAdapter",
    "QuantumKernelClustering",
]
