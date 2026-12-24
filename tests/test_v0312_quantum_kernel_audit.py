"""Qudas v0.3.12 (A2): Quantum Kernel / SVM Numerical Correctness & Consistency Audit."""

from __future__ import annotations

import numpy as np
import pytest

from qudas.algorithms import QuantumKernel
from qudas.applications import QuantumKernelClassification
from qudas.problem import QuantumKernelProblem


class TestQuantumKernelNumericalAudit:
    def test_sample_order_permutation_equivariance_and_svm_invariance(self):
        rng = np.random.default_rng(12)
        X_tr = rng.uniform(0.0, 3.0, size=(8, 2))
        y_tr = [0, 0, 0, 0, 1, 1, 1, 1]
        X_te = rng.uniform(0.0, 3.0, size=(5, 2))
        y_te = [0, 1, 0, 1, 0]

        tr_perm = [3, 0, 7, 2, 5, 1, 6, 4]
        te_perm = [4, 1, 3, 0, 2]

        qk = QuantumKernel(
            feature_map="zz_feature_map",
            reps=2,
            execution_mode="exact",
            backend="qiskit",
        )
        out_orig = QuantumKernelClassification(
            X_tr.tolist(),
            y_tr,
            X_te.tolist(),
            y_test=y_te,
            train_sample_ids=[f"tr{i}" for i in range(8)],
            test_sample_ids=[f"te{i}" for i in range(5)],
            C=1.5,
            probability=False,
        ).solve(qk)

        out_perm = QuantumKernelClassification(
            X_tr[tr_perm].tolist(),
            [y_tr[i] for i in tr_perm],
            X_te[te_perm].tolist(),
            y_test=[y_te[i] for i in te_perm],
            train_sample_ids=[f"tr{i}" for i in tr_perm],
            test_sample_ids=[f"te{i}" for i in te_perm],
            C=1.5,
            probability=False,
        ).solve(qk)

        K_tr_orig = np.asarray(out_orig["train_kernel_matrix"])
        K_tr_perm = np.asarray(out_perm["train_kernel_matrix"])
        np.testing.assert_allclose(
            K_tr_orig[np.ix_(tr_perm, tr_perm)], K_tr_perm, atol=1e-12
        )

        K_te_orig = np.asarray(out_orig["test_kernel_matrix"])
        K_te_perm = np.asarray(out_perm["test_kernel_matrix"])
        np.testing.assert_allclose(
            K_te_orig[np.ix_(te_perm, tr_perm)], K_te_perm, atol=1e-12
        )

        # Test-only permutation preserves trained SVC identically (atol=1e-12)
        out_te_perm = QuantumKernelClassification(
            X_tr.tolist(),
            y_tr,
            X_te[te_perm].tolist(),
            y_test=[y_te[i] for i in te_perm],
            train_sample_ids=[f"tr{i}" for i in range(8)],
            test_sample_ids=[f"te{i}" for i in te_perm],
            C=1.5,
            probability=False,
        ).solve(qk)
        np.testing.assert_allclose(
            np.asarray(out_orig["decision_scores"])[te_perm],
            np.asarray(out_te_perm["decision_scores"]),
            atol=1e-12,
        )

        # Joint train+test permutation preserves predictions and matches margins within SVC default SMO tol=1e-3
        assert [out_orig["predicted_labels"][i] for i in te_perm] == out_perm[
            "predicted_labels"
        ]
        np.testing.assert_allclose(
            np.asarray(out_orig["decision_scores"])[te_perm],
            np.asarray(out_perm["decision_scores"]),
            atol=1e-3,
        )

    def test_psd_projection_feature_space_consistency_and_overlap_check(self):
        # Construct an overlapping train/test point and low shots so raw K_train can be non-PSD
        X_tr = [
            [0.1, 0.2],
            [0.4, 0.8],
            [0.9, 1.3],
            [1.7, 0.3],
            [2.4, 2.8],
            [2.9, 2.2],
            [3.5, 3.1],
            [4.1, 3.9],
        ]
        y_tr = [0, 0, 0, 0, 1, 1, 1, 1]
        X_te = [X_tr[0], X_tr[5]]  # Identical to train points 0 and 5

        app = QuantumKernelClassification(X_tr, y_tr, X_te, y_test=[0, 1])

        # Exact mode: no PSD projection needed, K_train and K_test share identical estimator
        out_exact = app.solve(
            QuantumKernel(feature_map="zz_feature_map", reps=2, execution_mode="exact")
        )
        assert (
            out_exact["kernel_diagnostics"]["consistency"][
                "train_test_feature_space_consistent"
            ]
            is True
        )
        assert (
            out_exact["kernel_diagnostics"]["test"]["values_in_unit_interval"] is True
        )
        K_tr_ex = np.asarray(out_exact["train_kernel_matrix"])
        K_te_ex = np.asarray(out_exact["test_kernel_matrix"])
        np.testing.assert_allclose(K_te_ex[0], K_tr_ex[0], atol=1e-12)
        np.testing.assert_allclose(K_te_ex[1], K_tr_ex[5], atol=1e-12)

        # Low-shot mode (shots=8): verify finite-shot non-PSD detection & consistency flag
        found_non_psd = False
        for seed in range(1, 20):
            out_psd = app.solve(
                QuantumKernel(
                    feature_map="zz_feature_map",
                    reps=2,
                    execution_mode="shots",
                    shots=8,
                    enforce_psd=True,
                    seed=seed,
                )
            )
            cons = out_psd["kernel_diagnostics"]["consistency"]
            if cons["psd_projection_applied_to_train"]:
                found_non_psd = True
                assert cons["train_test_feature_space_consistent"] is False
                assert cons["psd_projection_applied_to_test"] is False
                assert cons["psd_projection_frobenius_delta"] > 0.0
                assert cons["warning"] is not None
                assert out_psd["kernel_diagnostics"]["train"]["is_psd"] is True
                break
        assert (
            found_non_psd
        ), "Expected at least one low-shot seed to produce non-PSD raw K_train"

    def test_constant_feature_column_and_standardize_pi_no_leak(self):
        # Feature 1 is constant on train; test has shifted value -> no NaN/zero-div, no leak
        X_tr = [[0.0, 5.0], [0.2, 5.0], [1.0, 5.0], [1.2, 5.0]]
        y_tr = [0, 0, 1, 1]
        X_te_a = [[0.5, 5.0]]
        X_te_b = [[0.5, 99.0]]

        for prep in ("minmax_pi", "standardize_pi"):
            p_a = QuantumKernelClassification(
                X_tr, y_tr, X_te_a, preprocess=prep
            ).to_problem()
            p_b = QuantumKernelClassification(
                X_tr, y_tr, X_te_b, preprocess=prep
            ).to_problem()
            assert np.all(np.isfinite(p_a.X_train))
            assert np.all(np.isfinite(p_b.X_test))
            np.testing.assert_allclose(p_a.X_train, p_b.X_train, atol=1e-12)

    def test_small_sample_probability_calibration_and_decision_score_metadata(self):
        # 3 samples per class (< 5) -> effective_cv_folds == 3 and small_sample_calibration_warning == True
        X_tr = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.1], [3.0, 3.1], [3.2, 3.0], [3.1, 3.3]]
        y_tr = [0, 0, 0, 1, 1, 1]
        X_te = [[0.15, 0.15], [3.1, 3.1]]

        out = QuantumKernelClassification(
            X_tr, y_tr, X_te, probability=True, random_state=0
        ).solve(QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact"))
        cal = out["probability_calibration"]
        assert cal["calibrated"] is True
        assert cal["effective_cv_folds"] == 3
        assert cal["small_sample_calibration_warning"] is True
        assert "1d_signed_margin" in out["svm_summary"]["decision_score_convention"]
        assert (
            "does NOT establish general performance"
            in out["classical_baseline_comparison"]["scope_note"]
        )

    def test_leak_free_cross_validation_and_classical_rbf_comparability(self):
        # Non-trivial XOR dataset where classical RBF and quantum kernel are compared fairly per fold
        rng = np.random.default_rng(101)
        X = rng.uniform(-1.0, 1.0, size=(24, 2))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)

        cv_qk = QuantumKernelClassification.cross_validate(
            X.tolist(),
            y.tolist(),
            n_splits=3,
            algorithm=QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="exact",
                backend="qiskit",
            ),
            preprocess="minmax_pi",
            random_state=7,
        )
        cv_pl = QuantumKernelClassification.cross_validate(
            X.tolist(),
            y.tolist(),
            n_splits=3,
            algorithm=QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="exact",
                backend="pennylane",
            ),
            preprocess="minmax_pi",
            random_state=7,
        )

        assert cv_qk["leakage_prevented"] is True
        assert cv_qk["n_splits"] == 3
        assert len(cv_qk["folds"]) == 3
        # Per-fold preprocessing min/max differs slightly across folds (fitted on X_train_fold only)
        mins_f0 = cv_qk["folds"][0]["preprocessing"]["min"]
        mins_f1 = cv_qk["folds"][1]["preprocessing"]["min"]
        assert (
            mins_f0 != mins_f1
            or cv_qk["folds"][0]["preprocessing"]["max"]
            != cv_qk["folds"][1]["preprocessing"]["max"]
        )
        assert all(f["train_test_feature_space_consistent"] for f in cv_qk["folds"])

        # Exact Qiskit vs PennyLane CV metrics match identically
        assert cv_qk["quantum_accuracy_mean"] == pytest.approx(
            cv_pl["quantum_accuracy_mean"], abs=1e-12
        )
        assert cv_qk["classical_accuracy_mean"] == pytest.approx(
            cv_pl["classical_accuracy_mean"], abs=1e-12
        )
