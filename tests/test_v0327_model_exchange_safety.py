"""v0.3.27 Checkpoint B: Model Exchange の異常系・安全性検証。

既存の Envelope / Pipeline Model / Registry API のみを使い、新機能は追加しない。

- 未知 Algorithm ID / 未知 type_id / 未知 Adapter は黙って成功せず明示エラーになる
- スキーマ major 不一致は拒否される
- 秘密情報キーは保存・エクスポートで拒否される
- 未登録 Evaluator は環境互換性検査と入力検証で検出される
- 任意 callable / 任意 import パスは JSON から復元されない（Registry 登録済みのみ）
- Pipeline Model の保存→復元で payload が不変
"""

from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithm.registry import get_algorithm
from qudas.algorithms import ClassicalExact, FMQA
from qudas.api import solve
from qudas.application import (
    ApplicationValidationError,
    MaxCutNetworkPartitionAdapter,
    assert_boolean_oracle_serializable_input,
)
from qudas.applications import BinaryDesignOptimization, BooleanFeasibilitySearch
from qudas.model import QdModelEnvelope, find_secret_paths, sanitize_parameters
from qudas.model.schema import SCHEMA_VERSION, ModelType
from qudas.pipeline.model import QdPipelineModel
from qudas.pipeline.runtime import PipelineRuntimeError
from qudas.pipeline.registry import ComponentRegistry
from qudas.problem import MaxCutProblem

MAXCUT_INPUT: Dict[str, Any] = {
    "nodes": ["a", "b", "c"],
    "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}],
}


def _maxcut_model() -> QdPipelineModel:
    return MaxCutNetworkPartitionAdapter().build_pipeline_model(ClassicalExact())


def _design_app() -> BinaryDesignOptimization:
    return BinaryDesignOptimization(
        variables=["a", "b", "c"],
        evaluator_id="qudas.design.quadratic",
        evaluator_params={"linear": [-2.0, 1.0, -1.5], "constant": 0.5},
    )


def _tamper(model: QdPipelineModel, mutate) -> QdPipelineModel:
    data = json.loads(model.to_json())
    mutate(data)
    return QdPipelineModel.from_json(json.dumps(data))


# ---------------------------------------------------------------------------
# 未知 ID
# ---------------------------------------------------------------------------
class TestUnknownIdentifiers:
    def test_unknown_algorithm_id_in_solve_and_registry(self):
        problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
        with pytest.raises(KeyError, match="Unknown algorithm_id"):
            solve(problem, "no.such.algorithm")
        with pytest.raises(KeyError, match="Unknown algorithm_id"):
            get_algorithm("no.such.algorithm")

    def test_unknown_algorithm_id_in_algorithm_package_json(self, tmp_path):
        """未知 algorithm_id の Package は読み込めても実行時に明示拒否される。"""
        pkg = AlgorithmPackage.from_dict(
            {"algorithm_id": "no.such.algorithm", "name": "ghost"}
        )
        path = tmp_path / "ghost.json"
        pkg.save(path)
        loaded = AlgorithmPackage.load(path)
        assert loaded.algorithm_id == "no.such.algorithm"
        problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
        with pytest.raises((KeyError, ValueError)):
            loaded.run(problem)

    def test_unknown_type_id_blocks_materialize_and_is_reported_by_compat_check(self):
        model = _maxcut_model()

        def mutate(data):
            data["payload"]["nodes"][1]["type_id"] = "evil.module.run"

        tampered = _tamper(model, mutate)
        compat = tampered.check_environment_compatibility()
        assert compat["compatible"] is False
        assert any("evil.module.run" in c for c in compat["missing_components"])
        # F-03: materialize / run とも PipelineRuntimeError（かつ ValueError としても捕捉可能）
        with pytest.raises(PipelineRuntimeError, match="Unregistered type_id"):
            tampered.materialize()
        with pytest.raises(ValueError, match="Unregistered type_id"):
            tampered.materialize()
        with pytest.raises(PipelineRuntimeError, match="Unregistered type_id"):
            tampered.run(MAXCUT_INPUT)
        with pytest.raises(ValueError, match="Unregistered type_id"):
            tampered.run(MAXCUT_INPUT)

    def test_unknown_adapter_and_runner_algorithm_are_reported(self):
        model = _maxcut_model()

        def bad_adapter(data):
            for n in data["payload"]["nodes"]:
                if n["type_id"] in (
                    "qudas.application.encode",
                    "qudas.application.decode",
                ):
                    n["parameters"]["adapter_id"] = "no.such.adapter"

        compat = _tamper(model, bad_adapter).check_environment_compatibility()
        assert compat["compatible"] is False
        assert "no.such.adapter" in compat["missing_adapters"]

        # 汎用 runner ノード（algorithm_id パラメータ）で未知 Algorithm を指す場合
        runner_model = _design_app().build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="random_search",
                seed=1,
            )
        )

        def bad_alg(data):
            for n in data["payload"]["nodes"]:
                if n["type_id"] == "qudas.algorithm.runner":
                    n["parameters"]["algorithm_id"] = "no.such.algorithm"

        compat2 = _tamper(runner_model, bad_alg).check_environment_compatibility()
        assert compat2["compatible"] is False
        assert "no.such.algorithm" in compat2["missing_algorithms"]

    def test_missing_dependency_is_reported_not_silently_ignored(self):
        model = _maxcut_model()
        model.dependencies.append("nonexistent-sdk-xyz")
        compat = model.check_environment_compatibility()
        assert compat["compatible"] is False
        assert "nonexistent-sdk-xyz" in compat["missing_dependencies"]


# ---------------------------------------------------------------------------
# スキーマ検証
# ---------------------------------------------------------------------------
class TestSchemaVersion:
    def test_major_mismatch_rejected_for_envelope_and_pipeline(self):
        major = int(SCHEMA_VERSION.split(".")[0])
        bad = json.dumps(
            {
                "schema_version": f"{major + 1}.0.0",
                "model_type": "pipeline",
                "payload": {"nodes": []},
            }
        )
        with pytest.raises(ValueError, match="Unsupported schema major version"):
            QdModelEnvelope.from_json(bad)
        with pytest.raises(ValueError, match="Unsupported schema major version"):
            QdPipelineModel.from_json(bad)
        with pytest.raises(ValueError, match="Unsupported schema major version"):
            QdModelEnvelope.from_json(
                json.dumps(
                    {"schema_version": "x.y", "model_type": "pipeline", "payload": {}}
                )
            )

    def test_minor_bump_is_forward_compatible(self):
        major = SCHEMA_VERSION.split(".")[0]
        text = json.dumps(
            {
                "schema_version": f"{major}.99.0",
                "model_type": "pipeline",
                "payload": {"nodes": []},
            }
        )
        env = QdModelEnvelope.from_json(text)
        assert env.schema_version == f"{major}.99.0"

    def test_malformed_envelopes_rejected(self):
        with pytest.raises(ValueError):
            QdModelEnvelope.from_dict({"payload": {}})  # model_type 欠落
        with pytest.raises(ValueError):
            QdModelEnvelope.from_dict({"model_type": "pipeline"})  # payload 欠落
        with pytest.raises(ValueError):
            QdModelEnvelope.from_dict({"model_type": "not_a_model_type", "payload": {}})
        with pytest.raises(TypeError):
            QdModelEnvelope.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_wrong_model_type_not_restored_as_pipeline(self, tmp_path):
        env = QdModelEnvelope(model_type=ModelType.RESULT, payload={"nodes": []})
        with pytest.raises(ValueError, match="Expected model_type=pipeline"):
            QdPipelineModel.from_envelope(env)
        path = tmp_path / "result_env.json"
        env.save(path)
        with pytest.raises(ValueError, match="Expected algorithm_package"):
            AlgorithmPackage.load(path)

    def test_pipeline_without_nodes_rejected(self):
        with pytest.raises(ValueError, match="missing required field"):
            QdPipelineModel.from_dict({"name": "x"})


# ---------------------------------------------------------------------------
# 秘密情報
# ---------------------------------------------------------------------------
class TestSecrets:
    @pytest.mark.parametrize(
        "key", ["token", "api_key", "password", "secret", "ibm_token", "amplify_token"]
    )
    def test_find_and_sanitize_secret_keys(self, key):
        nested = {"outer": {"inner": [{key: "v"}]}}
        assert find_secret_paths(nested), key
        cleaned = sanitize_parameters({key: "hunter2", "ok": 1})
        assert "hunter2" not in json.dumps(cleaned), "secret value must be redacted"
        assert cleaned["ok"] == 1

    def test_envelope_save_refuses_secret(self, tmp_path):
        env = QdModelEnvelope(
            model_type=ModelType.PIPELINE,
            payload={"nodes": []},
            parameters={"api_key": "SHOULD-NOT-LEAK"},
        )
        assert env.validate_security()
        path = tmp_path / "leak.json"
        with pytest.raises(ValueError, match="secret"):
            env.save(path)
        assert not path.exists()

    @pytest.mark.parametrize("where", ["parameters", "context", "metadata", "node"])
    def test_pipeline_model_refuses_secret_anywhere(self, where, tmp_path):
        model = _maxcut_model()
        if where == "parameters":
            model.parameters["password"] = "x"
        elif where == "context":
            model.context["token"] = "x"
        elif where == "metadata":
            model.metadata["nested"] = {"secret": "x"}
        else:
            model.nodes[1].parameters["api_key"] = "x"
        assert any("secret" in e.lower() for e in model.validate())
        with pytest.raises(ValueError, match="secret"):
            model.to_json()
        path = tmp_path / "leak.json"
        with pytest.raises(ValueError, match="secret"):
            model.save(path)
        assert not path.exists()

    def test_saved_model_text_contains_no_secret_markers(self, tmp_path):
        path = tmp_path / "clean.json"
        _maxcut_model().save(path)
        text = path.read_text(encoding="utf-8")
        assert find_secret_paths(json.loads(text)) == []


# ---------------------------------------------------------------------------
# Evaluator（未登録）
# ---------------------------------------------------------------------------
class TestEvaluators:
    def test_unregistered_evaluator_rejected_at_application_input(self):
        with pytest.raises(
            ApplicationValidationError, match="Unregistered black-box evaluator_id"
        ):
            BinaryDesignOptimization(
                variables=["a", "b"], evaluator_id="no.such.evaluator"
            )

    def test_unregistered_evaluator_detected_by_environment_compatibility(self):
        model = _design_app().build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="random_search",
                seed=1,
            )
        )
        assert "qudas.design.quadratic" in model.execution_requirements.get(
            "required_evaluator_ids", []
        )
        assert model.check_environment_compatibility()["compatible"] is True

        def mutate(data):
            data["payload"]["execution_requirements"]["required_evaluator_ids"] = [
                "no.such.evaluator"
            ]

        compat = _tamper(model, mutate).check_environment_compatibility()
        assert compat["compatible"] is False
        assert compat["missing_evaluators"] == ["no.such.evaluator"]

    def test_run_with_unregistered_evaluator_input_fails_cleanly(self):
        app = _design_app()
        model = app.build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="random_search",
                seed=1,
            )
        )
        bad_input = dict(app.app_input, evaluator_id="no.such.evaluator")
        with pytest.raises(
            Exception
        ) as exc_info:  # noqa: PT011 - 例外種別は内部実装依存
            model.run(bad_input)
        assert "evaluator" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# 任意 callable は復元されない
# ---------------------------------------------------------------------------
class TestNoArbitraryCallableRestore:
    def test_callable_evaluator_refused_for_json_export(self):
        app = BinaryDesignOptimization(
            variables=["a", "b"], evaluator=lambda x: float(sum(x))
        )
        with pytest.raises(
            ApplicationValidationError, match="arbitrary Python callable"
        ):
            app.build_pipeline_model()

    def test_callable_boolean_oracle_refused_for_json_export(self):
        app = BooleanFeasibilitySearch(
            num_variables=2, oracle=lambda bits: bits[0] == 1
        )
        with pytest.raises(ApplicationValidationError):
            app.build_pipeline_model()
        with pytest.raises(Exception):  # noqa: B017, PT011
            assert_boolean_oracle_serializable_input(app.app_input)

    @pytest.mark.parametrize(
        "evil_type_id",
        [
            "builtins.eval",
            "os.system",
            "subprocess.Popen",
            "lambda x: __import__('os').system('echo pwned')",
            "qudas.algorithm.classical_exact; import os",
        ],
    )
    def test_import_path_or_code_string_is_not_executed(self, evil_type_id):
        model = _maxcut_model()

        def mutate(data):
            data["payload"]["nodes"][1]["type_id"] = evil_type_id

        tampered = _tamper(model, mutate)
        with pytest.raises(ValueError, match="Unregistered type_id"):
            tampered.materialize()

    def test_isolated_registry_only_restores_registered_components(self):
        model = _maxcut_model()
        empty = ComponentRegistry()
        compat = model.check_environment_compatibility(registry=empty)
        assert compat["compatible"] is False
        assert len(compat["missing_components"]) == len(model.nodes)
        with pytest.raises(ValueError, match="Unregistered"):
            model.materialize(registry=empty)
        with pytest.raises(KeyError):
            empty.create("qudas.algorithm.classical_exact", {})

    def test_envelope_json_rejects_non_json_payload(self):
        env = QdModelEnvelope(
            model_type=ModelType.PIPELINE, payload={"nodes": [], "hook": (lambda: 1)}
        )
        with pytest.raises(TypeError):
            env.to_json()


# ---------------------------------------------------------------------------
# Pipeline Model roundtrip
# ---------------------------------------------------------------------------
class TestPipelineModelRoundtrip:
    def test_roundtrip_is_lossless_and_idempotent(self, tmp_path):
        model = _maxcut_model()
        p1 = tmp_path / "m1.json"
        p2 = tmp_path / "m2.json"
        model.save(p1)
        loaded = QdPipelineModel.load(p1)
        assert loaded.to_dict() == model.to_dict()
        loaded.save(p2)
        d1, d2 = json.loads(p1.read_text()), json.loads(p2.read_text())
        assert (
            d1["payload"] == d2["payload"]
        ), "save(load(save(m))) payload must be stable"
        assert d1["model_type"] == "pipeline"

    def test_roundtrip_with_registered_evaluator_reproduces(self, tmp_path):
        app = _design_app()
        model = app.build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="random_search",
                seed=9,
            )
        )
        path = tmp_path / "design.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        assert loaded.validate() == []
        rep = loaded.verify_reproducibility(app.app_input, trials=2)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproduced"] is True

    def test_version_drift_is_warning_not_silent(self, tmp_path):
        model = _maxcut_model()
        path = tmp_path / "drift.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        loaded.execution_requirements["qudas_version"] = "0.0.0-ancient"
        compat = loaded.check_environment_compatibility()
        assert any("Qudas version differs" in w for w in compat["warnings"])
