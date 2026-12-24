"""v0.3.28: F-01 / F-02 / F-03 回帰（Catalog・依存・例外型の整合）。"""

from __future__ import annotations

import importlib.util

import pytest

from qudas.algorithms import (
    AmplitudeAmplification,
    FMQA,
    IterativeAmplitudeEstimation,
    QAOA,
    QuantumKernel,
    VQE,
)
from qudas.api import catalog
from qudas.pipeline import PipelineRuntimeError
from qudas.pipeline.model import ControlFlowSpec, QdPipelineModel


def _have(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


class TestF01ConditionalProblems:
    def test_catalog_exposes_conditional_fields(self):
        entry = next(
            a
            for a in catalog()["algorithm_catalog"]
            if a["algorithm_id"] == "qaoa.qiskit"
        )
        assert "conditional_problems" in entry
        assert "support_conditions" in entry
        assert set(entry["conditional_problems"]) >= {
            "knapsack",
            "tsp",
            "binary_optimization",
        }
        assert "maxcut" in entry["compatible_problems"]
        assert "knapsack" not in entry["compatible_problems"]

    def test_describe_problem_support_api(self):
        assert QAOA.describe_problem_support("maxcut")["support"] == "supported"
        kn = QAOA.describe_problem_support("knapsack")
        assert kn["support"] == "supported_with_conditions"
        assert kn["conditions"] and "general_qubo" in kn["conditions"]
        assert QAOA.describe_problem_support("hamiltonian")["support"] == "unsupported"

    def test_qaoa_instance_scope_expands_compatible_problems(self):
        default = QAOA()
        assert default.compatible_problems == ("maxcut",)
        general = QAOA(problem_scope="general_qubo")
        assert "knapsack" in general.compatible_problems
        assert "tsp" in general.compatible_problems


class TestF02RequiredDependenciesByBackend:
    @pytest.mark.parametrize(
        "cls,backend,must_have,must_not",
        [
            (QAOA, "pennylane", ("pennylane",), ("qiskit", "qiskit-aer")),
            (QAOA, "qiskit", ("qiskit",), ("pennylane",)),
            (VQE, "pennylane", ("pennylane", "scipy"), ("qiskit",)),
            (VQE, "qiskit", ("qiskit", "scipy"), ("pennylane",)),
            (
                IterativeAmplitudeEstimation,
                "pennylane",
                ("pennylane", "scipy"),
                ("qiskit",),
            ),
            (
                IterativeAmplitudeEstimation,
                "qiskit",
                ("qiskit", "scipy"),
                ("pennylane",),
            ),
            (AmplitudeAmplification, "pennylane", ("pennylane",), ("qiskit",)),
            (AmplitudeAmplification, "qiskit", ("qiskit",), ("pennylane",)),
            (QuantumKernel, "pennylane", ("pennylane",), ("qiskit",)),
            (QuantumKernel, "qiskit", ("qiskit",), ("pennylane",)),
            (FMQA, "random_search", ("numpy", "scipy"), ("dimod", "neal")),
            (FMQA, "dimod_exact", ("dimod",), ("neal",)),
            (FMQA, "simulated_annealing", ("dimod", "neal"), ()),
        ],
    )
    def test_dependencies_for_backend(self, cls, backend, must_have, must_not):
        deps = cls.dependencies_for_backend(backend)
        for d in must_have:
            assert d in deps, (cls.algorithm_id, backend, deps)
        for d in must_not:
            assert d not in deps, (cls.algorithm_id, backend, deps)

    def test_catalog_exposes_required_dependencies_by_backend(self):
        cat = catalog()
        by_id = {a["algorithm_id"]: a for a in cat["algorithm_catalog"]}
        qaoa = by_id["qaoa.qiskit"]
        assert "pennylane" in qaoa["required_dependencies_by_backend"]
        assert "qiskit" not in qaoa["required_dependencies_by_backend"]["pennylane"]
        assert "qiskit" in qaoa["required_dependencies_by_backend"]["qiskit"]
        # 後方互換: 既定 required_dependencies は qiskit 経路
        assert "qiskit" in qaoa["required_dependencies"]

    def test_pennylane_instance_does_not_require_qiskit(self):
        for factory in (
            lambda: QAOA(backend="pennylane", p=1, shots=16, opt_steps=1),
            lambda: VQE(backend="pennylane", max_iter=2),
            lambda: IterativeAmplitudeEstimation(
                backend="pennylane", shots=16, max_iterations=2
            ),
            lambda: AmplitudeAmplification(backend="pennylane", shots=16),
            lambda: QuantumKernel(backend="pennylane"),
        ):
            alg = factory()
            assert "qiskit" not in alg.required_dependencies
            assert "pennylane" in alg.required_dependencies

    @pytest.mark.skipif(not _have("pennylane"), reason="pennylane not installed")
    def test_environment_compat_pennylane_qaoa_without_forcing_qiskit(self):
        model = QAOA(
            backend="pennylane", p=1, shots=16, opt_steps=1
        ).to_pipeline_model()
        report = model.check_environment_compatibility()
        assert "qiskit" not in report["missing_dependencies"]
        assert "qiskit-aer" not in report["missing_dependencies"]


class TestF03ExceptionUnification:
    def test_pipeline_runtime_error_is_value_error(self):
        assert issubclass(PipelineRuntimeError, RuntimeError)
        assert issubclass(PipelineRuntimeError, ValueError)

    def test_unregistered_type_id_raises_unified_error(self):
        model = QdPipelineModel(
            name="bad",
            control_flow=ControlFlowSpec(kind="sequential"),
        )
        model.add_node("x", "evil.module.run", parameters={})
        with pytest.raises(PipelineRuntimeError, match="Unregistered type_id"):
            model.materialize()
        with pytest.raises(ValueError, match="Unregistered type_id"):
            model.materialize()
        with pytest.raises(PipelineRuntimeError, match="Unregistered type_id"):
            model.run(None)
        with pytest.raises(ValueError, match="Unregistered type_id"):
            model.run(None)
