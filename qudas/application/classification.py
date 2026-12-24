"""Quantum Kernel Classification Application Adapter (`classification.quantum_kernel`) およびユーザー向けファサード。

処理フロー（共通 3 階層 I/O + Pipeline を再利用）:
    Application Input (X_train, y_train, X_test[, y_test])
      -> Data Validation / Preprocessing (X_train のみでスケーリング統計量を fit し X_test へ適用)
      -> QuantumKernelProblem
      -> QuantumKernel Algorithm (量子処理: K_train (n_train, n_train), K_test (n_test, n_train) 推定)
      -> Classical SVM Training & Prediction (scikit-learn SVC(kernel='precomputed'))
      -> Prediction / Evaluation / Classical RBF Baseline Comparison
      -> Application Output

設計上の注意:
- 量子処理はカーネル行列推定のみであり、決定境界学習と推論は古典 SVM (`SVC`) が担う。
- Train カーネルへの PSD 射影を Test カーネルへ無条件に適用しない（データリーク・非対称変換防止）。
- SVM の Decision Score を無条件に分類確率と呼ばず、`probability=True` 指定時のみ
  ``CalibratedClassifierCV(SVC(...), method="sigmoid", ensemble=False)`` による
  Platt スケーリング（CV 校正）確率を別途出力する（scikit-learn 将来互換）。
- 学習済み SVM モデルへの pickle 等による任意コード復元は行わず、
  Pipeline JSON 保存・復元時は安全に再学習する方針とする。
"""

from __future__ import annotations

from collections import Counter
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
from .clustering import SUPPORTED_PREPROCESS

SUPPORTED_CLASSICAL_KERNELS = ("rbf", "linear")
SUPPORTED_DECISION_SHAPES = ("ovr", "ovo")


def _to_native_label(val: Any) -> Any:
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, np.str_):
        return str(val)
    return val


def _validate_label_value(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, (bool, np.bool_)):
        return True
    if isinstance(val, (int, np.integer)):
        return True
    if isinstance(val, (float, np.floating)):
        return math.isfinite(float(val))
    if isinstance(val, (str, np.str_)):
        return len(str(val)) > 0
    return False


def _preprocess_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    method: str = "minmax_pi",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """`X_train` のみでスケーリング係数を学習し、`X_train` / `X_test` 双方へ同じ変換を適用する。"""
    X_tr = np.asarray(X_train, dtype=float)
    X_te = np.asarray(X_test, dtype=float)
    if method == "none":
        return (
            X_tr.copy(),
            X_te.copy(),
            {
                "method": "none",
                "fitted_on": "none",
                "leakage_prevented": True,
            },
        )
    if method == "minmax_pi":
        mins = np.min(X_tr, axis=0)
        maxs = np.max(X_tr, axis=0)
        spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
        tr_scaled = ((X_tr - mins) / spans) * math.pi
        te_scaled = ((X_te - mins) / spans) * math.pi
        return (
            tr_scaled,
            te_scaled,
            {
                "method": "minmax_pi",
                "fitted_on": "X_train_only",
                "leakage_prevented": True,
                "min": [float(v) for v in mins],
                "max": [float(v) for v in maxs],
                "target_train_range": [0.0, math.pi],
            },
        )
    if method == "standardize_pi":
        means = np.mean(X_tr, axis=0)
        stds = np.std(X_tr, axis=0)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        tr_scaled = np.tanh((X_tr - means) / safe_stds) * (math.pi / 2.0)
        te_scaled = np.tanh((X_te - means) / safe_stds) * (math.pi / 2.0)
        return (
            tr_scaled,
            te_scaled,
            {
                "method": "standardize_pi",
                "fitted_on": "X_train_only",
                "leakage_prevented": True,
                "mean": [float(v) for v in means],
                "std": [float(v) for v in stds],
                "transform": "tanh((x - mean_train) / std_train) * (pi / 2)",
            },
        )
    raise ValueError(
        f"Unsupported preprocess method: {method!r} (expected one of {SUPPORTED_PREPROCESS})"
    )


def _fit_and_predict_precomputed_svm(
    K_train: np.ndarray,
    y_train: Sequence[Any],
    K_test: np.ndarray,
    *,
    C: float = 1.0,
    probability: bool = False,
    decision_function_shape: str = "ovr",
    random_state: int = 0,
) -> Dict[str, Any]:
    """事前計算済みカーネル行列で scikit-learn SVC を学習・推論する。

    ``probability=True`` の場合は deprecated な ``SVC(probability=True)`` を使わず、
    公式移行先である ``CalibratedClassifierCV(..., ensemble=False)`` で Platt 校正する。
    Decision Score / ラベルは全データで学習した base SVC から取得し、確率のみ校正器から返す。
    校正が成立しない小標本では ValueError を送出し、適当な確率で補完しない。
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC

    y_list = list(y_train)
    # Do not pass SVC(probability=...); the parameter itself is deprecated in
    # scikit-learn >= 1.9. Use CalibratedClassifierCV for probabilities instead.
    base_kwargs = {
        "kernel": "precomputed",
        "C": float(C),
        "decision_function_shape": str(decision_function_shape),
        "random_state": int(random_state),
    }

    proba_test: Optional[List[List[float]]] = None
    calibration_meta: Dict[str, Any] = {
        "method": None,
        "effective_cv_folds": None,
        "calibrated": False,
        "ensemble": None,
    }

    if not probability:
        svc = SVC(**base_kwargs)
        svc.fit(K_train, y_list)
    else:
        counts = Counter(y_list)
        min_class_count = min(counts.values()) if counts else 0
        if min_class_count < 2:
            raise ValueError(
                "probability=True requires at least 2 training samples per class for "
                "CalibratedClassifierCV Platt calibration; refusing to invent probabilities"
            )
        n_folds = min(5, int(min_class_count))
        if n_folds < 2:
            raise ValueError(
                "probability calibration requires at least 2 CV folds; "
                f"got effective_cv_folds={n_folds} (min_class_count={min_class_count})"
            )
        try:
            calibrator = CalibratedClassifierCV(
                SVC(**base_kwargs),
                method="sigmoid",
                cv=n_folds,
                ensemble=False,
            )
            calibrator.fit(K_train, y_list)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - surface as explicit calibration failure
            raise ValueError(
                "probability calibration failed for the given kernel/labels; "
                "refusing to invent probabilities. "
                f"Underlying error: {type(exc).__name__}: {exc}"
            ) from exc

        if not getattr(calibrator, "calibrated_classifiers_", None):
            raise ValueError(
                "probability calibration produced no fitted calibrators; "
                "refusing to invent probabilities"
            )
        svc = calibrator.calibrated_classifiers_[0].estimator
        proba_test = np.asarray(calibrator.predict_proba(K_test), dtype=float).tolist()
        calibration_meta = {
            "method": "sklearn_calibrated_classifier_cv_sigmoid",
            "effective_cv_folds": int(n_folds),
            "calibrated": True,
            "ensemble": False,
        }

    pred_train = [_to_native_label(v) for v in svc.predict(K_train)]
    pred_test = [_to_native_label(v) for v in svc.predict(K_test)]
    dec_scores = np.asarray(svc.decision_function(K_test), dtype=float).tolist()

    return {
        "classes": [_to_native_label(c) for c in svc.classes_],
        "predicted_train_labels": pred_train,
        "predicted_labels": pred_test,
        "decision_scores": dec_scores,
        "predicted_probabilities": proba_test,
        "num_support_vectors": int(np.sum(svc.n_support_)),
        "support_vectors_per_class": [int(v) for v in svc.n_support_],
        "calibration_meta": calibration_meta,
    }


def _compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    classes: Sequence[Any],
) -> Dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    yt = [_to_native_label(v) for v in y_true]
    yp = [_to_native_label(v) for v in y_pred]
    labels = [_to_native_label(c) for c in classes]
    for lb in yt + yp:
        if lb not in labels:
            labels.append(lb)

    acc = float(accuracy_score(yt, yp))
    prec, rec, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="macro", zero_division=0.0
    )
    cm = confusion_matrix(yt, yp, labels=labels).tolist()
    return {
        "accuracy": acc,
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "confusion_matrix": [[int(x) for x in row] for row in cm],
        "confusion_matrix_labels": labels,
    }


@register_application_adapter("classification.quantum_kernel")
class QuantumKernelClassificationAdapter(ApplicationAdapter):
    """Quantum Kernel 推定 + 古典 precomputed-kernel SVM による教師あり分類 Adapter。"""

    adapter_id: str = "classification.quantum_kernel"
    problem_id: str = "quantum_kernel"
    schema_version: str = "1.0.0"
    category: str = "classification"
    problem_data_kind: str = "quantum_kernel_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "validate",
        "X_train",
        "X_test",
        "train_sample_ids",
    )
    default_algorithm: str = "quantum_kernel.qiskit"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["X_train", "y_train", "X_test"],
            "properties": {
                "X_train": {"type": "array"},
                "y_train": {"type": "array"},
                "X_test": {"type": "array"},
                "y_test": {"type": ["array", "null"]},
                "train_sample_ids": {"type": ["array", "null"]},
                "test_sample_ids": {"type": ["array", "null"]},
                "feature_names": {"type": ["array", "null"]},
                "preprocess": {"type": "string"},
                "C": {"type": "number", "minimum": 1e-12},
                "probability": {"type": "boolean"},
                "decision_function_shape": {"type": "string"},
                "compare_classical_kernel": {"type": "string"},
                "classical_gamma": {"type": ["number", "null"]},
                "random_state": {"type": "integer"},
                "name": {"type": "string"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "adapter_id",
                "predicted_labels",
                "decision_scores",
                "predicted_probabilities",
                "probability_calibration",
                "classes",
                "train_sample_ids",
                "test_sample_ids",
                "predictions",
                "train_kernel_matrix",
                "test_kernel_matrix",
                "classification_metrics",
                "confusion_matrix",
                "kernel_diagnostics",
                "classical_baseline_comparison",
                "computation_roles",
                "preprocessing",
                "model_persistence",
                "evaluation",
            ],
            "properties": {
                "adapter_id": {"type": "string"},
                "predicted_labels": {"type": "array"},
                "decision_scores": {"type": "array"},
                "predicted_probabilities": {"type": ["array", "null"]},
                "probability_calibration": {"type": "object"},
                "classes": {"type": "array"},
                "train_sample_ids": {"type": "array"},
                "test_sample_ids": {"type": "array"},
                "predictions": {"type": "object"},
                "train_kernel_matrix": {"type": "array"},
                "test_kernel_matrix": {"type": "array"},
                "classification_metrics": {"type": "object"},
                "confusion_matrix": {"type": ["array", "null"]},
                "confusion_matrix_labels": {"type": ["array", "null"]},
                "kernel_diagnostics": {"type": "object"},
                "svm_summary": {"type": "object"},
                "classical_baseline_comparison": {"type": "object"},
                "computation_roles": {"type": "object"},
                "preprocessing": {"type": "object"},
                "model_persistence": {"type": "object"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        try:
            X_tr = np.asarray(app_input["X_train"], dtype=float)
            X_te = np.asarray(app_input["X_test"], dtype=float)
        except Exception as exc:  # noqa: BLE001
            return [f"X_train / X_test must be numeric 2D arrays: {exc}"]

        if X_tr.ndim != 2 or X_tr.shape[0] < 2 or X_tr.shape[1] < 1:
            errors.append(
                f"X_train must be 2D array with >= 2 samples and >= 1 feature, got shape {X_tr.shape}"
            )
        elif not bool(np.all(np.isfinite(X_tr))):
            errors.append("X_train must contain only finite numbers")

        if X_te.ndim != 2 or X_te.shape[0] < 1:
            errors.append(
                f"X_test must be 2D array with >= 1 sample, got shape {X_te.shape}"
            )
        elif X_tr.ndim == 2 and X_te.shape[1] != X_tr.shape[1]:
            errors.append(
                f"X_test feature dimension ({X_te.shape[1]}) != X_train feature dimension ({X_tr.shape[1]})"
            )
        elif not bool(np.all(np.isfinite(X_te))):
            errors.append("X_test must contain only finite numbers")

        y_tr_raw = app_input.get("y_train")
        if not isinstance(y_tr_raw, (list, tuple, np.ndarray)):
            errors.append("y_train must be a sequence")
        else:
            y_tr = [_to_native_label(v) for v in y_tr_raw]
            if X_tr.ndim == 2 and len(y_tr) != X_tr.shape[0]:
                errors.append(
                    f"y_train length ({len(y_tr)}) != X_train rows ({X_tr.shape[0]})"
                )
            for idx, v in enumerate(y_tr):
                if not _validate_label_value(v):
                    errors.append(f"y_train[{idx}] is invalid label: {v!r}")
                    break
            counts = Counter(y_tr)
            if len(counts) < 2:
                errors.append("y_train must contain at least 2 distinct classes")
            prob_flag = bool(app_input.get("probability", False))
            if prob_flag and counts and min(counts.values()) < 2:
                errors.append(
                    "probability=True requires at least 2 training samples per class for "
                    "CalibratedClassifierCV Platt calibration"
                )

        y_te_raw = app_input.get("y_test")
        if y_te_raw is not None:
            if not isinstance(y_te_raw, (list, tuple, np.ndarray)):
                errors.append("y_test must be a sequence or None")
            else:
                y_te = [_to_native_label(v) for v in y_te_raw]
                if X_te.ndim == 2 and len(y_te) != X_te.shape[0]:
                    errors.append(
                        f"y_test length ({len(y_te)}) != X_test rows ({X_te.shape[0]})"
                    )
                for idx, v in enumerate(y_te):
                    if not _validate_label_value(v):
                        errors.append(f"y_test[{idx}] is invalid label: {v!r}")
                        break

        tr_ids = app_input.get("train_sample_ids")
        if tr_ids is not None:
            tr_list = [str(s) for s in tr_ids]
            if X_tr.ndim == 2 and len(tr_list) != X_tr.shape[0]:
                errors.append(
                    f"train_sample_ids length ({len(tr_list)}) != X_train rows ({X_tr.shape[0]})"
                )
            if len(set(tr_list)) != len(tr_list):
                errors.append("train_sample_ids must be unique")

        te_ids = app_input.get("test_sample_ids")
        if te_ids is not None:
            te_list = [str(s) for s in te_ids]
            if X_te.ndim == 2 and len(te_list) != X_te.shape[0]:
                errors.append(
                    f"test_sample_ids length ({len(te_list)}) != X_test rows ({X_te.shape[0]})"
                )
            if len(set(te_list)) != len(te_list):
                errors.append("test_sample_ids must be unique")

        fnames = app_input.get("feature_names")
        if fnames is not None and X_tr.ndim == 2 and len(list(fnames)) != X_tr.shape[1]:
            errors.append(
                f"feature_names length ({len(list(fnames))}) != X_train cols ({X_tr.shape[1]})"
            )

        preprocess = str(app_input.get("preprocess", "minmax_pi"))
        if preprocess not in SUPPORTED_PREPROCESS:
            errors.append(
                f"preprocess must be one of {SUPPORTED_PREPROCESS}, got {preprocess!r}"
            )

        C_val = app_input.get("C", 1.0)
        if (
            isinstance(C_val, bool)
            or not isinstance(C_val, (int, float))
            or not math.isfinite(float(C_val))
            or float(C_val) <= 0.0
        ):
            errors.append(f"SVM regularization C must be finite > 0, got {C_val!r}")

        dfs = str(app_input.get("decision_function_shape", "ovr")).lower()
        if dfs not in SUPPORTED_DECISION_SHAPES:
            errors.append(
                f"decision_function_shape must be one of {SUPPORTED_DECISION_SHAPES}, got {dfs!r}"
            )

        cls_k = str(app_input.get("compare_classical_kernel", "rbf")).lower()
        if cls_k not in SUPPORTED_CLASSICAL_KERNELS:
            errors.append(
                f"compare_classical_kernel must be one of {SUPPORTED_CLASSICAL_KERNELS}, got {cls_k!r}"
            )

        gamma = app_input.get("classical_gamma")
        if gamma is not None:
            if (
                isinstance(gamma, bool)
                or not isinstance(gamma, (int, float))
                or not math.isfinite(float(gamma))
                or float(gamma) <= 0.0
            ):
                errors.append(
                    f"classical_gamma must be finite > 0 or None, got {gamma!r}"
                )

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> QuantumKernelProblem:  # type: ignore[override]
        X_tr_raw = np.asarray(app_input["X_train"], dtype=float)
        X_te_raw = np.asarray(app_input["X_test"], dtype=float)
        preprocess = str(app_input.get("preprocess", "minmax_pi"))
        X_tr_scaled, X_te_scaled, prep_info = _preprocess_train_test(
            X_tr_raw, X_te_raw, method=preprocess
        )

        n_train = X_tr_raw.shape[0]
        n_test = X_te_raw.shape[0]
        train_ids = (
            [str(s) for s in app_input["train_sample_ids"]]
            if app_input.get("train_sample_ids") is not None
            else [f"train_{i}" for i in range(n_train)]
        )
        test_ids = (
            [str(s) for s in app_input["test_sample_ids"]]
            if app_input.get("test_sample_ids") is not None
            else [f"test_{i}" for i in range(n_test)]
        )
        y_train = [_to_native_label(v) for v in app_input["y_train"]]
        y_test = (
            [_to_native_label(v) for v in app_input["y_test"]]
            if app_input.get("y_test") is not None
            else None
        )

        return QuantumKernelProblem(
            X_train=X_tr_scaled,
            X_test=X_te_scaled,
            train_sample_ids=train_ids,
            test_sample_ids=test_ids,
            feature_names=app_input.get("feature_names"),
            name=str(app_input.get("name", "quantum_kernel_classification")),
            metadata={
                "classification": {
                    "y_train": y_train,
                    "y_test": y_test,
                    "C": float(app_input.get("C", 1.0)),
                    "probability": bool(app_input.get("probability", False)),
                    "decision_function_shape": str(
                        app_input.get("decision_function_shape", "ovr")
                    ).lower(),
                    "compare_classical_kernel": str(
                        app_input.get("compare_classical_kernel", "rbf")
                    ).lower(),
                    "classical_gamma": app_input.get("classical_gamma"),
                    "random_state": int(app_input.get("random_state", 0)),
                },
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
        K_train = np.asarray(sol["kernel_matrix"], dtype=float)
        if sol.get("test_kernel_matrix") is None:
            raise ValueError(
                "QuantumKernelClassification requires test_kernel_matrix (n_test, n_train)"
            )
        K_test = np.asarray(sol["test_kernel_matrix"], dtype=float)

        n_train = problem.num_train
        n_test = problem.num_test
        if K_train.shape != (n_train, n_train):
            raise ValueError(
                f"K_train shape mismatch: expected {(n_train, n_train)}, got {K_train.shape}"
            )
        if K_test.shape != (n_test, n_train):
            raise ValueError(
                f"K_test shape mismatch: expected {(n_test, n_train)}, got {K_test.shape}"
            )

        cls_meta = dict((problem.metadata or {}).get("classification") or {})
        src = app_input or {}
        y_train = [
            _to_native_label(v)
            for v in (src.get("y_train") if "y_train" in src else cls_meta["y_train"])
        ]
        raw_y_test = src.get("y_test") if "y_test" in src else cls_meta.get("y_test")
        y_test = (
            [_to_native_label(v) for v in raw_y_test]
            if raw_y_test is not None
            else None
        )

        C_val = float(src.get("C", cls_meta.get("C", 1.0)))
        prob_flag = bool(src.get("probability", cls_meta.get("probability", False)))
        dfs = str(
            src.get(
                "decision_function_shape",
                cls_meta.get("decision_function_shape", "ovr"),
            )
        ).lower()
        cls_kernel_name = str(
            src.get(
                "compare_classical_kernel",
                cls_meta.get("compare_classical_kernel", "rbf"),
            )
        ).lower()
        classical_gamma = src.get("classical_gamma", cls_meta.get("classical_gamma"))
        random_state = int(src.get("random_state", cls_meta.get("random_state", 0)))

        # 量子カーネル SVM 学習・推論
        q_svm = _fit_and_predict_precomputed_svm(
            K_train,
            y_train,
            K_test,
            C=C_val,
            probability=prob_flag,
            decision_function_shape=dfs,
            random_state=random_state,
        )

        from sklearn.metrics import accuracy_score

        train_acc = float(accuracy_score(y_train, q_svm["predicted_train_labels"]))
        if y_test is not None:
            test_eval = _compute_classification_metrics(
                y_test, q_svm["predicted_labels"], classes=q_svm["classes"]
            )
            cm = test_eval["confusion_matrix"]
            cm_labels = test_eval["confusion_matrix_labels"]
            cls_metrics: Dict[str, Any] = {
                "train_accuracy": train_acc,
                "test_metrics_available": True,
                "accuracy": test_eval["accuracy"],
                "precision_macro": test_eval["precision_macro"],
                "recall_macro": test_eval["recall_macro"],
                "f1_macro": test_eval["f1_macro"],
                "num_train_samples": n_train,
                "num_test_samples": n_test,
            }
        else:
            cm = None
            cm_labels = None
            cls_metrics = {
                "train_accuracy": train_acc,
                "test_metrics_available": False,
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "f1_macro": None,
                "num_train_samples": n_train,
                "num_test_samples": n_test,
            }

        # 古典 RBF/Linear カーネル SVM 比較（同一前処理データ）
        cls_k_out = problem.classical_kernel_matrix(
            kernel=cls_kernel_name,
            gamma=float(classical_gamma) if classical_gamma is not None else None,
        )
        K_cls_train = np.asarray(cls_k_out["train_kernel"], dtype=float)
        K_cls_test = np.asarray(cls_k_out["test_kernel"], dtype=float)
        c_svm = _fit_and_predict_precomputed_svm(
            K_cls_train,
            y_train,
            K_cls_test,
            C=C_val,
            probability=prob_flag,
            decision_function_shape=dfs,
            random_state=random_state,
        )
        c_train_acc = float(accuracy_score(y_train, c_svm["predicted_train_labels"]))
        c_test_eval = (
            _compute_classification_metrics(
                y_test, c_svm["predicted_labels"], classes=c_svm["classes"]
            )
            if y_test is not None
            else None
        )
        agreement_rate = float(
            np.mean(
                [
                    1.0 if q_l == c_l else 0.0
                    for q_l, c_l in zip(
                        q_svm["predicted_labels"], c_svm["predicted_labels"]
                    )
                ]
            )
        )
        sol_cls_comp = dict(sol.get("classical_comparison") or {})

        train_sample_ids = list(sol.get("train_sample_ids") or problem.train_sample_ids)
        test_sample_ids = list(
            sol.get("test_sample_ids") or problem.test_sample_ids or []
        )

        train_diag = dict(sol.get("diagnostics") or {})
        psd_applied_train = bool(train_diag.get("psd_projection_applied", False))
        psd_delta = float(train_diag.get("psd_projection_frobenius_delta", 0.0))
        psd_rel_delta = float(train_diag.get("psd_projection_relative_delta", 0.0))
        pre_post_align = float(train_diag.get("pre_post_psd_alignment", 1.0))

        test_diag = {
            "shape": list(K_test.shape),
            "expected_shape": [n_test, n_train],
            "shape_valid": K_test.shape == (n_test, n_train),
            "all_finite": bool(np.all(np.isfinite(K_test))),
            "min_value": float(np.min(K_test)),
            "max_value": float(np.max(K_test)),
            "values_in_unit_interval": bool(
                np.min(K_test) >= -1e-9 and np.max(K_test) <= 1.0 + 1e-9
            ),
            "psd_projection_applied": False,
            "psd_policy": (
                "Train-kernel PSD projection (eigendecomposition) is NEVER applied unconditionally "
                "to the rectangular test kernel matrix K_test (n_test, n_train)."
            ),
        }
        consistency_diag = {
            "train_test_feature_space_consistent": not psd_applied_train,
            "psd_projection_applied_to_train": psd_applied_train,
            "psd_projection_applied_to_test": False,
            "psd_projection_frobenius_delta": psd_delta,
            "psd_projection_relative_delta": psd_rel_delta,
            "pre_post_psd_alignment": pre_post_align,
            "policy": (
                "No PSD clipping applied; K_train and K_test are evaluated under the identical "
                "quantum fidelity kernel estimator."
                if not psd_applied_train
                else (
                    "K_train had negative eigenvalues clipped for convex SVM dual QP stability, while "
                    "K_test remains unprojected. Consequently K_train and K_test do NOT correspond "
                    "to an identical RKHS inner product; prefer increasing shots so raw K_train is PSD."
                )
            ),
            "warning": (
                f"PSD projection perturbed K_train (rel_delta={psd_rel_delta:.4e}) without modifying K_test."
                if psd_applied_train
                else None
            ),
        }

        min_class_count = min(Counter(y_train).values()) if y_train else 0
        q_cal_meta = dict(q_svm.get("calibration_meta") or {})
        eff_cv_folds = q_cal_meta.get("effective_cv_folds")
        if eff_cv_folds is None and prob_flag:
            eff_cv_folds = min(5, int(min_class_count))
        prob_cal_info = (
            {
                "enabled": True,
                "calibrated": bool(q_cal_meta.get("calibrated", True)),
                "method": q_cal_meta.get("method")
                or "sklearn_calibrated_classifier_cv_sigmoid",
                "effective_cv_folds": eff_cv_folds,
                "min_class_count": int(min_class_count),
                "small_sample_calibration_warning": bool(min_class_count < 5),
                "ensemble": q_cal_meta.get("ensemble", False),
                "classes_order": q_svm["classes"],
                "note": (
                    "Predicted probabilities come from CalibratedClassifierCV(SVC(kernel='precomputed'), "
                    "method='sigmoid', ensemble=False), the scikit-learn migration path away from "
                    "SVC(probability=True). Decision scores remain uncalibrated SVC margins. "
                    "Small class counts (CV folds <= 5) yield higher calibration variance; "
                    "calibration is refused rather than inventing probabilities when CV is impossible."
                ),
            }
            if prob_flag
            else {
                "enabled": False,
                "calibrated": False,
                "method": None,
                "effective_cv_folds": None,
                "min_class_count": int(min_class_count),
                "small_sample_calibration_warning": False,
                "ensemble": None,
                "classes_order": q_svm["classes"],
                "note": "SVM decision_scores are uncalibrated margins and MUST NOT be interpreted as probabilities.",
            }
        )

        n_cls = len(q_svm["classes"])
        dec_convention = (
            "1d_signed_margin (>0 => classes[1], <0 => classes[0]; uncalibrated)"
            if n_cls == 2
            else f"2d_multiclass_margin (strategy={dfs}, shape=({n_test}, {n_cls if dfs == 'ovr' else n_cls * (n_cls - 1) // 2}); uncalibrated)"
        )

        ev = build_common_evaluation(result)
        ev["reported_objective"] = (
            cls_metrics.get("accuracy")
            if cls_metrics.get("accuracy") is not None
            else train_acc
        )

        return {
            "adapter_id": self.adapter_id,
            "predicted_labels": q_svm["predicted_labels"],
            "decision_scores": q_svm["decision_scores"],
            "predicted_probabilities": q_svm["predicted_probabilities"],
            "probability_calibration": prob_cal_info,
            "classes": q_svm["classes"],
            "train_sample_ids": train_sample_ids,
            "test_sample_ids": test_sample_ids,
            "predictions": {
                sid: lbl for sid, lbl in zip(test_sample_ids, q_svm["predicted_labels"])
            },
            "train_kernel_matrix": K_train.tolist(),
            "test_kernel_matrix": K_test.tolist(),
            "classification_metrics": cls_metrics,
            "confusion_matrix": cm,
            "confusion_matrix_labels": cm_labels,
            "kernel_diagnostics": {
                "train": train_diag,
                "test": test_diag,
                "consistency": consistency_diag,
            },
            "svm_summary": {
                "C": C_val,
                "probability": prob_flag,
                "decision_function_shape": dfs,
                "decision_score_convention": dec_convention,
                "num_support_vectors": q_svm["num_support_vectors"],
                "support_vectors_per_class": q_svm["support_vectors_per_class"],
            },
            "classical_baseline_comparison": {
                "classical_kernel": cls_kernel_name,
                "classical_gamma": cls_k_out.get("gamma"),
                "classical_predicted_labels": c_svm["predicted_labels"],
                "classical_decision_scores": c_svm["decision_scores"],
                "classical_predicted_probabilities": c_svm["predicted_probabilities"],
                "classical_train_accuracy": c_train_acc,
                "classical_accuracy": c_test_eval["accuracy"] if c_test_eval else None,
                "classical_f1_macro": c_test_eval["f1_macro"] if c_test_eval else None,
                "classical_confusion_matrix": (
                    c_test_eval["confusion_matrix"] if c_test_eval else None
                ),
                "agreement_rate_with_quantum": agreement_rate,
                "kernel_alignment": sol_cls_comp.get("kernel_alignment"),
                "frobenius_distance": sol_cls_comp.get("frobenius_distance"),
                "scope_note": (
                    "Small-scale benchmark comparison only; quantum superiority is NOT assumed "
                    "and high accuracy on small separable datasets does NOT establish general performance."
                ),
            },
            "computation_roles": {
                "quantum": "train_and_test_kernel_matrix_estimation",
                "classical": "train_only_preprocessing_and_precomputed_svc",
                "hybrid": True,
            },
            "preprocessing": dict((problem.metadata or {}).get("preprocessing") or {}),
            "model_persistence": {
                "pipeline_spec_serializable": True,
                "trained_svm_persisted": False,
                "restoration_mode": "pipeline_retraining_on_rerun",
                "unsafe_deserialization_used": False,
                "note": (
                    "Pipeline JSON persists the 3-layer workflow specification without pickled "
                    "estimators; loading and running retrains the precomputed-kernel SVM safely."
                ),
            },
            "evaluation": ev,
        }


class QuantumKernelClassification:
    """教師あり学習（Train/Test データ）から Quantum Kernel SVM 分類を実行できる高レベル Application クラス。

    内部では ``QuantumKernelClassificationAdapter`` と既存の ``QuantumKernelProblem`` /
    ``QuantumKernel`` / ``QdPipelineModel`` を再利用し、カーネル実装を重複させない。

    Examples
    --------
    >>> from qudas.applications import QuantumKernelClassification  # doctest: +SKIP
    >>> app = QuantumKernelClassification(  # doctest: +SKIP
    ...     X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
    ...     y_train=[0, 0, 1, 1],
    ...     X_test=[[0.15, 0.15], [2.45, 2.4]],
    ...     y_test=[0, 1],
    ... )
    >>> out = app.solve(backend="pennylane", execution_mode="exact")  # doctest: +SKIP
    >>> out["predicted_labels"]  # doctest: +SKIP
    [0, 1]
    """

    def __init__(
        self,
        X_train: Sequence[Sequence[float]],
        y_train: Sequence[Any],
        X_test: Sequence[Sequence[float]],
        y_test: Optional[Sequence[Any]] = None,
        *,
        train_sample_ids: Optional[Sequence[str]] = None,
        test_sample_ids: Optional[Sequence[str]] = None,
        feature_names: Optional[Sequence[str]] = None,
        preprocess: str = "minmax_pi",
        C: float = 1.0,
        probability: bool = False,
        decision_function_shape: str = "ovr",
        compare_classical_kernel: str = "rbf",
        classical_gamma: Optional[float] = None,
        random_state: int = 0,
        name: str = "quantum_kernel_classification",
    ) -> None:
        self.adapter = QuantumKernelClassificationAdapter()
        payload: Dict[str, Any] = {
            "X_train": [[float(v) for v in row] for row in X_train],
            "y_train": [_to_native_label(v) for v in y_train],
            "X_test": [[float(v) for v in row] for row in X_test],
            "preprocess": str(preprocess),
            "C": float(C),
            "probability": bool(probability),
            "decision_function_shape": str(decision_function_shape).lower(),
            "compare_classical_kernel": str(compare_classical_kernel).lower(),
            "random_state": int(random_state),
            "name": str(name),
        }
        if y_test is not None:
            payload["y_test"] = [_to_native_label(v) for v in y_test]
        if train_sample_ids is not None:
            payload["train_sample_ids"] = [str(s) for s in train_sample_ids]
        if test_sample_ids is not None:
            payload["test_sample_ids"] = [str(s) for s in test_sample_ids]
        if feature_names is not None:
            payload["feature_names"] = [str(f) for f in feature_names]
        if classical_gamma is not None:
            payload["classical_gamma"] = float(classical_gamma)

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
        """Quantum Kernel SVM 分類を実行する。

        ``algorithm is None`` のとき ``**params`` は ``QuantumKernel(**params)`` に渡る
        （例: ``backend`` / ``execution_mode`` / ``feature_map``）。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``predicted_labels`` / ``decision_scores``
            - ``classification_metrics`` / ``confusion_matrix``
            - ``kernel_diagnostics`` / ``classical_baseline_comparison``
            - ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> from qudas.applications import QuantumKernelClassification  # doctest: +SKIP
        >>> app = QuantumKernelClassification(  # doctest: +SKIP
        ...     X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
        ...     y_train=[0, 0, 1, 1],
        ...     X_test=[[0.15, 0.15], [2.45, 2.4]],
        ...     y_test=[0, 1],
        ... )
        >>> out = app.solve(backend="pennylane", execution_mode="exact")  # doctest: +SKIP
        >>> out["predicted_labels"]  # doctest: +SKIP
        [0, 1]
        """
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = (
                QuantumKernel(**params) if params else QuantumKernel()
            )
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)

    @classmethod
    def cross_validate(
        cls,
        X: Sequence[Sequence[float]],
        y: Sequence[Any],
        *,
        n_splits: int = 3,
        algorithm: Union[QdAlgorithm, str, None] = None,
        preprocess: str = "minmax_pi",
        C: float = 1.0,
        probability: bool = False,
        decision_function_shape: str = "ovr",
        compare_classical_kernel: str = "rbf",
        classical_gamma: Optional[float] = None,
        random_state: int = 0,
        **algorithm_params: Any,
    ) -> Dict[str, Any]:
        """データリークなしで層化 K 分割交差検証を実行する。

        各 fold の訓練分割 ``X_train_fold`` のみで前処理統計量（min/max または mean/std）を
        fit し、検証分割へ適用した上で ``QuantumKernel`` + 古典 SVM 及び古典ベースラインを比較する。
        """
        from sklearn.model_selection import StratifiedKFold

        X_arr = np.asarray(X, dtype=float)
        y_list = [_to_native_label(v) for v in y]
        if X_arr.ndim != 2 or X_arr.shape[0] != len(y_list):
            raise ApplicationValidationError(
                f"cross_validate requires 2D X and matching y length; got X.shape={X_arr.shape}, len(y)={len(y_list)}"
            )
        if int(n_splits) < 2:
            raise ApplicationValidationError(f"n_splits must be >= 2, got {n_splits}")

        skf = StratifiedKFold(
            n_splits=int(n_splits), shuffle=True, random_state=int(random_state)
        )
        eff_alg: Union[QdAlgorithm, str] = (
            algorithm
            if algorithm is not None
            else (
                QuantumKernel(**algorithm_params)
                if algorithm_params
                else QuantumKernel()
            )
        )

        fold_reports: List[Dict[str, Any]] = []
        q_accs: List[float] = []
        c_accs: List[float] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_arr, y_list)):
            X_tr_f = X_arr[tr_idx].tolist()
            y_tr_f = [y_list[int(i)] for i in tr_idx]
            X_va_f = X_arr[va_idx].tolist()
            y_va_f = [y_list[int(i)] for i in va_idx]
            fold_app = cls(
                X_tr_f,
                y_tr_f,
                X_va_f,
                y_test=y_va_f,
                train_sample_ids=[f"sample_{int(i)}" for i in tr_idx],
                test_sample_ids=[f"sample_{int(i)}" for i in va_idx],
                preprocess=preprocess,
                C=C,
                probability=probability,
                decision_function_shape=decision_function_shape,
                compare_classical_kernel=compare_classical_kernel,
                classical_gamma=classical_gamma,
                random_state=random_state,
                name=f"cv_fold_{fold_idx}",
            )
            out = fold_app.solve(eff_alg)
            q_acc = float(out["classification_metrics"]["accuracy"])
            c_acc = float(out["classical_baseline_comparison"]["classical_accuracy"])
            q_accs.append(q_acc)
            c_accs.append(c_acc)
            fold_reports.append(
                {
                    "fold": fold_idx,
                    "n_train": len(tr_idx),
                    "n_val": len(va_idx),
                    "quantum_accuracy": q_acc,
                    "classical_accuracy": c_acc,
                    "preprocessing": out["preprocessing"],
                    "train_test_feature_space_consistent": out["kernel_diagnostics"][
                        "consistency"
                    ]["train_test_feature_space_consistent"],
                }
            )

        return {
            "n_splits": int(n_splits),
            "leakage_prevented": True,
            "preprocess": preprocess,
            "quantum_accuracy_mean": float(np.mean(q_accs)),
            "quantum_accuracy_std": float(np.std(q_accs)),
            "classical_accuracy_mean": float(np.mean(c_accs)),
            "classical_accuracy_std": float(np.std(c_accs)),
            "folds": fold_reports,
            "scope_note": (
                "Leak-free per-fold scaling and precomputed SVM evaluation on small dataset; "
                "does NOT imply general performance superiority."
            ),
        }


__all__ = [
    "SUPPORTED_CLASSICAL_KERNELS",
    "SUPPORTED_DECISION_SHAPES",
    "QuantumKernelClassificationAdapter",
    "QuantumKernelClassification",
]
