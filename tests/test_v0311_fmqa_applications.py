"""Qudas v0.3.11 Phase D tests: FMQA Applications, safe evaluators, constraints, math & 3-layer E2E."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from qudas.algorithms import FMQA
from qudas.algorithms.fmqa import FactorizationMachineSurrogate
from qudas.application.base import ApplicationValidationError
from qudas.application.fmqa_app import (
    BinaryDesignOptimization,
    BinaryDesignOptimizationAdapter,
    FeatureSelection,
    FeatureSelectionAdapter,
)
from qudas.application.fmqa_evaluators import (
    BLACKBOX_EVALUATOR_REGISTRY,
    assert_pipeline_serializable_input,
    register_blackbox_evaluator,
)
from qudas.pipeline.model import QdPipelineModel


def _make_feature_dataset(seed: int = 123):
    rng = np.random.default_rng(seed)
    n, d = 32, 5
    X = rng.normal(0.0, 1.0, size=(n, d))
    # True signal only on feat_0 and feat_2
    y = 2.5 * X[:, 0] - 1.8 * X[:, 2] + 0.05 * rng.normal(size=n)
    return X, y


class TestFMQAApplicationReuseAndConstraints:
    def test_feature_selection_reuses_fmqa_with_constraints_and_baseline(self):
        X, y = _make_feature_dataset()
        alg = FMQA(
            latent_dim=3,
            initial_samples=8,
            max_iterations=8,
            sampler="simulated_annealing",
            num_reads=40,
            seed=42,
        )
        app = FeatureSelection(
            features=X,
            targets=y,
            feature_names=["signal_a", "noise_b", "signal_c", "noise_d", "noise_e"],
            sparsity_penalty=0.04,
            constraints={
                "min_features": 1,
                "max_features": 3,
                "excluded_features": ["noise_e"],
            },
            constraint_penalty=30.0,
        )
        out = app.solve(alg)
        adapter = FeatureSelectionAdapter()
        assert set(adapter.output_schema["required"]).issubset(out.keys())
        assert out["adapter_id"] == "fmqa.feature_selection"
        assert "noise_e" not in out["selected_features"]
        assert 1 <= len(out["selected_features"]) <= 3
        assert out["constraints_satisfied"] is True
        assert out["surrogate_diagnostics"]["qubo_offset_preserved"] is True
        assert out["surrogate_diagnostics"]["fm_to_qubo_max_mismatch"] < 1e-10
        assert out["evaluator_provenance"]["mode"] == "declarative_spec"
        assert out["evaluator_provenance"]["serializable"] is True
        assert out["classical_baseline_comparison"]["method"] == "exact_brute_force"
        assert (
            out["classical_baseline_comparison"]["global_optimality_guaranteed_by_fmqa"]
            is False
        )
        assert out["evaluation"]["algorithm"] == "fmqa.hybrid"

    def test_binary_design_optimization_reuses_same_fmqa_and_handles_maximize(self):
        alg = FMQA(
            latent_dim=3,
            initial_samples=10,
            max_iterations=10,
            sampler="dimod_exact",
            seed=7,
        )
        spec = {
            "kind": "engineering_design",
            "params": {
                "costs": [1.0, 2.5, 1.5, 3.0, 2.0],
                "gains": [2.0, 3.2, 2.4, 3.8, 1.0],
                "synergies": [[0, 2, 1.5]],
                "target_gain": 4.5,
                "shortfall_penalty": 20.0,
            },
        }
        app = BinaryDesignOptimization(
            variables=["unit_a", "unit_b", "unit_c", "unit_d", "unit_e"],
            sense="minimize",
            constraints={
                "max_active": 3,
                "mutually_exclusive_pairs": [["unit_b", "unit_d"]],
                "implication_pairs": [["unit_a", "unit_c"]],
                "linear_constraints": [
                    {
                        "weights": {
                            "unit_a": 2.0,
                            "unit_b": 3.0,
                            "unit_c": 1.0,
                            "unit_d": 4.0,
                            "unit_e": 1.0,
                        },
                        "sense": "<=",
                        "rhs": 6.0,
                    }
                ],
            },
            constraint_penalty=60.0,
            evaluator_spec=spec,
        )
        out = app.solve(alg)
        adapter = BinaryDesignOptimizationAdapter()
        assert set(adapter.output_schema["required"]).issubset(out.keys())
        assert out["adapter_id"] == "fmqa.design_optimization"
        assert out["constraints_satisfied"] is True
        assert out["surrogate_diagnostics"]["qubo_offset_preserved"] is True
        assert out["classical_baseline_comparison"]["method"] == "exact_brute_force"

        # Maximize mode with constraints
        max_app = BinaryDesignOptimization(
            variables=["x0", "x1", "x2", "x3"],
            sense="maximize",
            constraints={"exact_active": 2},
            constraint_penalty=10.0,
            evaluator_spec={
                "kind": "quadratic_binary",
                "params": {"linear": [4.0, 3.0, 1.0, 0.5], "constant": 1.0},
            },
        )
        max_out = max_app.solve(seed=11, max_iterations=10, sampler="dimod_exact")
        assert max_out["constraints_satisfied"] is True
        assert sum(max_out["best_binary"]) == 2
        assert (
            max_out["objective_value"]
            <= max_out["classical_baseline_comparison"]["best_objective"] + 1e-6
        )
        assert (
            max_out["objective_value"]
            >= max_out["evaluation_history"][0]["energy"] - 1e-9
        )
        assert (
            max_out["classical_baseline_comparison"][
                "global_optimality_guaranteed_by_fmqa"
            ]
            is False
        )


class TestFMQAEvaluatorSecurityAndModelExchange:
    def test_4mode_evaluators_security_and_refusal(self, tmp_path):
        # 1. Runtime arbitrary Python callable works in-memory, refuses JSON pipeline export
        def my_custom_fn(bits):
            return float(
                sum((i + 1) * b for i, b in enumerate(bits)) - 3 * bits[0] * bits[1]
            )

        app_rt = BinaryDesignOptimization(
            variables=["d0", "d1", "d2", "d3"],
            evaluator=my_custom_fn,
        )
        out_rt = app_rt.solve(seed=5, max_iterations=5, sampler="dimod_exact")
        assert out_rt["evaluator_provenance"]["mode"] == "runtime_callable"
        assert out_rt["evaluator_provenance"]["serializable"] is False

        with pytest.raises(
            ApplicationValidationError, match="arbitrary Python callable"
        ):
            app_rt.build_pipeline_model()

        # 2. Unregistered evaluator_id rejected immediately
        with pytest.raises(
            ApplicationValidationError, match="Unregistered black-box evaluator_id"
        ):
            BinaryDesignOptimization(
                variables=["a", "b", "c"],
                evaluator_id="untrusted.does_not_exist",
            )

        # 3. Unsafe keys (pickle/eval/exec) rejected
        with pytest.raises(ApplicationValidationError, match="Forbidden unsafe key"):
            BinaryDesignOptimization(
                variables=["a", "b", "c"],
                evaluator_spec={"kind": "quadratic_binary", "eval": "1+1"},
            )
        with pytest.raises(ValueError, match="Forbidden unsafe key"):
            assert_pipeline_serializable_input(
                {"evaluator_params": {"pickle": "bytes"}}
            )

        # 4. Registered evaluator_id + JSON params saves & restores cleanly
        custom_id = "test.v0311.custom_design_eval"
        try:
            register_blackbox_evaluator(
                custom_id,
                lambda params, d: (
                    lambda bits: float(params["scale"]) * sum(bits)
                    + float(bits[0] ^ bits[1])
                ),
                overwrite=True,
            )
            app_reg = BinaryDesignOptimization(
                variables=["v0", "v1", "v2", "v3"],
                evaluator_id=custom_id,
                evaluator_params={"scale": 2.0},
            )
            pm = app_reg.build_pipeline_model(
                FMQA(
                    latent_dim=2,
                    initial_samples=6,
                    max_iterations=6,
                    sampler="dimod_exact",
                    seed=13,
                )
            )
            assert custom_id in pm.execution_requirements["required_evaluator_ids"]
            pfile = tmp_path / "design_reg_pipeline.json"
            pm.save(pfile)
            loaded = QdPipelineModel.load(pfile)

            out1 = pm.run(app_reg.app_input)
            out2 = loaded.run(app_reg.app_input)
            assert out1["best_binary"] == out2["best_binary"]
            assert out1["objective_value"] == pytest.approx(out2["objective_value"])
            assert out2["evaluator_provenance"]["mode"] == "registered_id"
            assert out2["evaluator_provenance"]["serializable"] is True
        finally:
            BLACKBOX_EVALUATOR_REGISTRY.pop(custom_id, None)

    def test_feature_selection_3layer_pipeline_json_roundtrip(self, tmp_path):
        X, y = _make_feature_dataset(seed=99)
        app = FeatureSelection(
            features=X,
            targets=y,
            feature_names=["f0", "f1", "f2", "f3", "f4"],
            constraints={"max_features": 2},
            evaluator_id="qudas.fs.correlation_redundancy",
            evaluator_params={"redundancy_weight": 0.2},
        )
        alg = FMQA(
            latent_dim=2,
            initial_samples=8,
            max_iterations=6,
            sampler="simulated_annealing",
            seed=17,
        )
        pm = app.build_pipeline_model(alg)
        json_path = tmp_path / "fs_pipeline.json"
        pm.save(json_path)

        # Ensure saved JSON contains zero executable code or pickle markers
        raw_text = json_path.read_text(encoding="utf-8")
        assert "pickle" not in raw_text.lower()
        assert "__code__" not in raw_text

        loaded = QdPipelineModel.load(json_path)
        out1 = pm.run(app.app_input)
        out2 = loaded.run(app.app_input)
        assert out1["selected_features"] == out2["selected_features"]
        assert out1["objective_value"] == pytest.approx(out2["objective_value"])
        assert out2["constraints_satisfied"] is True


class TestFMQAFmToQuboFullEnumerationMath:
    def test_fm_to_qubo_exact_across_all_2_to_d_assignments(self):
        rng = np.random.default_rng(2026)
        d = 5
        X = rng.integers(0, 2, size=(20, d)).astype(float)
        y = (
            3.5
            + 1.2 * X[:, 0]
            - 2.4 * X[:, 2]
            + 4.0 * X[:, 1] * X[:, 3]
            - 1.5 * X[:, 0] * X[:, 4]
        )

        fm = FactorizationMachineSurrogate(
            num_features=d, latent_dim=3, l2_reg=1e-3, seed=7
        )
        fm.fit(X, y, max_opt_iter=150)
        names = ["a", "b", "c", "d", "e"]
        ir = fm.to_annealing_ir(variable_names=names)

        assert ir.offset == pytest.approx(fm.w0, abs=1e-12)

        # Verify ALL 2^5 = 32 assignments match y_hat(x) == E_qubo(x) + offset
        all_bits = np.array(list(itertools.product([0, 1], repeat=d)), dtype=float)
        preds = fm.predict(all_bits)
        for idx, bits in enumerate(all_bits):
            assign = {name: int(b) for name, b in zip(names, bits)}
            qubo_energy = float(ir.offset) + sum(
                float(coeff) * assign[u] * assign[v]
                for (u, v), coeff in ir.qubo.items()
            )
            assert qubo_energy == pytest.approx(float(preds[idx]), abs=1e-11)
