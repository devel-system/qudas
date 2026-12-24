"""Qudas v0.3.12 (A3): Catalog -> Schema Retrieval, Input Validation, and Full App Fixtures."""

from __future__ import annotations

import pytest

from qudas.api import catalog
from qudas.application import get_application_adapter
from qudas.core.contract import DataContract, IOLayer

APP_FIXTURES = {
    "maxcut.network_partition": {
        "nodes": ["A", "B", "C", "D"],
        "edges": [["A", "B", 1.0], ["B", "C", 2.0], ["C", "D", 1.5], ["A", "D", 1.0]],
    },
    "knapsack.resource_allocation": {
        "items": [
            {"name": "p1", "weight": 2, "value": 6.0},
            {"name": "p2", "weight": 3, "value": 8.0},
            {"name": "p3", "weight": 4, "value": 10.0},
        ],
        "capacity": 5,
    },
    "tsp.route_optimization": {
        "cities": ["N0", "N1", "N2"],
        "distances": [[0, 10, 15], [10, 0, 20], [15, 20, 0]],
    },
    "probability.risk_estimation": {
        "domain": "failure_probability",
        "outcomes": [
            {"label": "ok", "probability": 0.75, "is_event": False},
            {"label": "fail", "probability": 0.25, "is_event": True},
        ],
    },
    "clustering.quantum_kernel": {
        "features": [[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.4]],
        "n_clusters": 2,
    },
    "classification.quantum_kernel": {
        "X_train": [[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.4]],
        "y_train": [0, 0, 1, 1],
        "X_test": [[0.15, 0.15], [2.45, 2.45]],
        "y_test": [0, 1],
    },
    "vqe.ground_state": {
        "pauli_terms": [
            {"pauli": "ZI", "coeff": 0.5},
            {"pauli": "IZ", "coeff": -0.5},
            {"pauli": "XX", "coeff": 0.3},
        ],
    },
    "fmqa.feature_selection": {
        "features": [
            [1.0, 0.1, -0.5],
            [-1.0, 0.2, 0.4],
            [0.8, -0.1, -0.3],
            [-0.9, 0.0, 0.5],
            [0.6, 0.3, -0.2],
            [-0.7, -0.2, 0.3],
        ],
        "targets": [1.0, -1.0, 0.8, -0.9, 0.6, -0.7],
        "feature_names": ["f0", "f1", "f2"],
        "constraints": {"max_features": 2},
    },
    "fmqa.design_optimization": {
        "variables": ["d0", "d1", "d2"],
        "sense": "minimize",
        "constraints": {"max_active": 2},
        "evaluator_spec": {
            "kind": "quadratic_binary",
            "params": {"linear": [-1.5, 1.0, -1.2], "constant": 2.0},
        },
    },
    "search.boolean_feasibility": {
        "num_variables": 3,
        "oracle_spec": {"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
    },
}


class TestCatalogSchemaLookupAndValidation:
    def test_every_catalog_application_has_fixture_schema_and_executes(self):
        cat = catalog()
        app_entries = {e["adapter_id"]: e for e in cat["application_catalog"]}

        # All catalog apps must have an official fixture here
        assert set(app_entries.keys()) == set(APP_FIXTURES.keys())

        for app_id, entry in app_entries.items():
            payload = APP_FIXTURES[app_id]
            in_schema = entry["io_schema"]["input_schema"]
            out_schema = entry["io_schema"]["output_schema"]
            assert isinstance(in_schema, dict) and "properties" in in_schema
            assert isinstance(out_schema, dict) and "required" in out_schema

            # Validate directly via Catalog input_schema -> DataContract
            contract = DataContract(
                layer=IOLayer.APPLICATION,
                data_kind=f"catalog_input.{app_id}",
                python_types=(dict,),
                schema=in_schema,
            )
            assert contract.validate(payload) == []

            # Validate empty dict fails Catalog input_schema
            assert contract.validate({}) != []

            # Validate and execute via ApplicationAdapter retrieved by Catalog ID
            adapter = get_application_adapter(app_id)
            assert adapter.validate_input(payload) == []

            default_alg = entry["default_algorithm"]
            alg_params = {"seed": 42}
            if default_alg == "qae.iterative":
                alg_params["epsilon"] = 0.05
                alg_params["shots"] = 60
            elif default_alg == "vqe.qiskit":
                alg_params["expectation_mode"] = "exact"
                alg_params["max_iter"] = 10
            elif default_alg == "fmqa.hybrid":
                alg_params["initial_samples"] = 4
                alg_params["max_iterations"] = 4
                alg_params["sampler"] = "dimod_exact"

            out = adapter.execute(payload, algorithm=default_alg, **alg_params)
            assert set(out_schema["required"]).issubset(out.keys())
            assert adapter.validate_output(out) == []

    def test_catalog_rejects_missing_required_fields_for_v0311_apps(self):
        cat = catalog()
        app_map = {e["adapter_id"]: e for e in cat["application_catalog"]}

        for app_id in (
            "classification.quantum_kernel",
            "fmqa.feature_selection",
            "fmqa.design_optimization",
        ):
            adapter = get_application_adapter(app_id)
            schema = app_map[app_id]["io_schema"]["input_schema"]
            assert set(schema.get("required") or []).issubset(
                APP_FIXTURES[app_id].keys()
            )
            # Missing required fields must produce explicit validation errors
            errs = adapter.validate_input({})
            assert len(errs) >= 1
