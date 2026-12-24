"""Enterprise Sample 15: 3 階層 Pipeline の保存・復元・互換性検査・再現実行。

`QuantumKernelClassification`（PennyLane）、`ProbabilityEstimation`（PennyLane IQAE）、
`FeatureSelection`（FMQA + 登録済み評価関数 ID）の 3 本の 3 階層 Pipeline を
`QdPipelineModel` JSON として一時ディレクトリへ保存・復元し、環境互換性と再現性を検証する。
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from qudas.algorithms import FMQA, IterativeAmplitudeEstimation, QuantumKernel
from qudas.applications import (
    FeatureSelection,
    ProbabilityEstimation,
    QuantumKernelClassification,
)
from qudas.pipeline.model import QdPipelineModel


def main() -> None:
    print("=" * 72)
    print("Enterprise 15: 3-Layer Pipeline Model Exchange & Reproducibility")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. QuantumKernelClassification (PennyLane)
        cls_app = QuantumKernelClassification(
            X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]],
            y_train=[0, 0, 1, 1],
            X_test=[[0.15, 0.18], [2.5, 2.45]],
            y_test=[0, 1],
        )
        cls_pm = cls_app.build_pipeline_model(
            QuantumKernel(
                backend="pennylane",
                feature_map="angle_ry",
                reps=1,
                execution_mode="exact",
            )
        )
        cls_path = tmp / "kernel_cls_pipeline.json"
        cls_pm.save(cls_path)
        cls_loaded = QdPipelineModel.load(cls_path)
        cls_rep = cls_loaded.verify_reproducibility(cls_app.app_input, trials=2)
        print(
            f"\n[1. QuantumKernelClassification] compatible={cls_rep['environment_compatibility']['compatible']}, "
            f"reproducibility={cls_rep['reproducibility']}, reproduced={cls_rep['reproduced']}"
        )

        # 2. ProbabilityEstimation (PennyLane IQAE)
        prob_app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.78, "is_event": False},
                {"label": "fault", "probability": 0.22, "is_event": True},
            ],
            domain="failure_probability",
        )
        prob_pm = prob_app.build_pipeline_model(
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", epsilon=0.03, seed=7
            )
        )
        prob_path = tmp / "iqae_pennylane_pipeline.json"
        prob_pm.save(prob_path)
        prob_loaded = QdPipelineModel.load(prob_path)
        prob_rep = prob_loaded.verify_reproducibility(prob_app.app_input, trials=2)
        print(
            f"[2. ProbabilityEstimation PL]    compatible={prob_rep['environment_compatibility']['compatible']}, "
            f"reproducibility={prob_rep['reproducibility']}, reproduced={prob_rep['reproduced']}"
        )

        # 3. FeatureSelection (FMQA + Registered evaluator_id)
        rng = np.random.default_rng(11)
        X = rng.normal(0.0, 1.0, size=(20, 4))
        y = 1.5 * X[:, 0] - 0.8 * X[:, 2] + 0.05 * rng.normal(size=20)
        fs_app = FeatureSelection(
            features=X,
            targets=y,
            constraints={"max_features": 2},
            evaluator_id="qudas.fs.ridge_mse",
        )
        fs_pm = fs_app.build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=6,
                max_iterations=6,
                sampler="dimod_exact",
                seed=13,
            )
        )
        fs_path = tmp / "fmqa_fs_pipeline.json"
        fs_pm.save(fs_path)
        fs_loaded = QdPipelineModel.load(fs_path)
        fs_rep = fs_loaded.verify_reproducibility(fs_app.app_input, trials=2)
        print(
            f"[3. FeatureSelection FMQA]       compatible={fs_rep['environment_compatibility']['compatible']}, "
            f"reproducibility={fs_rep['reproducibility']}, reproduced={fs_rep['reproduced']}"
        )


if __name__ == "__main__":
    main()
