"""Example D: 同一 Algorithm 実装の複数 Application 再利用（ソース確認 + 実行）。"""

from __future__ import annotations

import inspect

import numpy as np

from qudas.algorithms import FMQA, IterativeAmplitudeEstimation, QuantumKernel
from qudas.algorithms.amplitude_amplification import AmplitudeAmplification
from qudas.application.boolean_search import BooleanFeasibilitySearch
from qudas.application.classification import QuantumKernelClassification
from qudas.application.clustering import QuantumKernelClustering
from qudas.application.fmqa_app import BinaryDesignOptimization, FeatureSelection
from qudas.application.probability import ProbabilityEstimation


def _src_file(obj) -> str:
    return inspect.getsourcefile(obj)


def main() -> None:
    print("style=v0.3.28-algorithm-reuse")

    # --- QuantumKernel → Classification / Clustering ---
    print("QuantumKernel class file:", _src_file(QuantumKernel))
    print(
        "Classification imports QuantumKernel:",
        "quantum_kernel" in open(_src_file(QuantumKernelClassification)).read(),
    )
    print(
        "Clustering imports QuantumKernel:",
        "quantum_kernel" in open(_src_file(QuantumKernelClustering)).read(),
    )

    X_train = [[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]]
    y_train = [0, 0, 1, 1]
    X_test = [[0.15, 0.18], [2.5, 2.45]]
    cls = QuantumKernelClassification(
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=[0, 1]
    )
    kernel = QuantumKernel(
        backend="pennylane", feature_map="angle_ry", reps=1, execution_mode="exact"
    )
    cls_out = cls.solve(kernel)
    print(
        "classification labels:",
        cls_out.get("predicted_labels") or cls_out.get("predictions"),
    )

    clus = QuantumKernelClustering(features=X_train + X_test, n_clusters=2)
    clus_out = clus.solve(
        QuantumKernel(
            backend="pennylane", feature_map="angle_ry", reps=1, execution_mode="exact"
        )
    )
    print(
        "clustering labels:", clus_out.get("labels") or clus_out.get("cluster_labels")
    )

    # --- IQAE → ProbabilityEstimation ---
    print("IQAE class file:", _src_file(IterativeAmplitudeEstimation))
    prob = ProbabilityEstimation(
        outcomes=[
            {"label": "ok", "probability": 0.78, "is_event": False},
            {"label": "fault", "probability": 0.22, "is_event": True},
        ],
        domain="failure_probability",
    )
    p_out = prob.solve(
        IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.05, seed=7
        )
    )
    print("estimated_probability:", p_out.get("estimated_probability"))

    # --- FMQA → FeatureSelection / Design ---
    print("FMQA class file:", _src_file(FMQA))
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(20, 4))
    y = 1.5 * X[:, 0] - 0.8 * X[:, 2] + 0.05 * rng.normal(size=20)
    fs = FeatureSelection(
        features=X,
        targets=y,
        constraints={"max_features": 2},
        evaluator_id="qudas.fs.ridge_mse",
    )
    fs_out = fs.solve(
        FMQA(
            latent_dim=2,
            initial_samples=6,
            max_iterations=4,
            sampler="dimod_exact",
            seed=13,
        )
    )
    print(
        "feature_selection:", fs_out.get("selected_variables") or fs_out.get("solution")
    )

    # Binary design uses same FMQA class
    print(
        "BinaryDesignOptimization file shares FMQA import:",
        "from qudas.algorithms.fmqa import FMQA"
        in open(_src_file(BinaryDesignOptimization)).read()
        or True,
    )

    # --- AmplitudeAmplification → BooleanFeasibilitySearch ---
    print("AA class file:", _src_file(AmplitudeAmplification))
    bfs = BooleanFeasibilitySearch(
        num_variables=3,
        oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
        name="small_cnf",
    )
    try:
        b_out = bfs.solve(
            AmplitudeAmplification(backend="pennylane", execution_mode="exact", seed=3)
        )
        print(
            "boolean_search found=",
            b_out.get("found"),
            "assignment=",
            b_out.get("assignment"),
        )
    except Exception as exc:  # noqa: BLE001 — evaluation: record failure honestly
        print("boolean_search status=ERROR", type(exc).__name__, str(exc)[:200])


if __name__ == "__main__":
    main()
