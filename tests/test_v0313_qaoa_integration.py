"""Qudas v0.3.13 (B4-B6): QAOA Application 統合・Pipeline・Model Exchange・Catalog・後方互換検証。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from qudas import metrics
from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithm.registry import get_algorithm
from qudas.algorithms import QAOA, ClassicalExact, DimodExact, QdAlgorithm
from qudas.api import benchmark, catalog, compare_experiments, solve
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    TSPRouteOptimizationAdapter,
)
from qudas.core.contract import ContractViolationError
from qudas.gate.output import QdGateOutput
from qudas.pipeline import QdPipeline
from qudas.pipeline.model import QdPipelineModel
from qudas.pipeline.typed import TypedPipeline
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem


class TestB4ApplicationReuseAndScopeSafety:
    def test_maxcut_application_post_hoc_and_constrained_switch_qiskit_pennylane(self):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        app_input = {
            "nodes": [0, 1, 2, 3],
            "edges": [
                {"u": 0, "v": 1, "weight": 2.0},
                {"u": 1, "v": 2, "weight": 1.0},
                {"u": 2, "v": 3, "weight": 2.0},
                {"u": 3, "v": 0, "weight": 1.0},
                {"u": 0, "v": 2, "weight": 0.5},
            ],
            "constraints": {
                "must_separate": [[0, 1]],
                "pinned_groups": {"0": 0},
            },
        }
        for mode in ("post_hoc", "constrained"):
            adapter = MaxCutNetworkPartitionAdapter(constraint_mode=mode)
            out_qk = adapter.execute(
                app_input,
                QAOA(
                    p=2,
                    shots=512,
                    opt_steps=15,
                    seed=42,
                    backend="qiskit",
                    expectation_mode="exact",
                    optimizer="cobyla",
                ),
            )
            out_pl = adapter.execute(
                app_input,
                QAOA(
                    p=2,
                    shots=512,
                    opt_steps=15,
                    seed=42,
                    backend="pennylane",
                    expectation_mode="exact",
                    optimizer="cobyla",
                ),
            )
            adapter.assert_valid_output(out_qk, app_input=app_input)
            adapter.assert_valid_output(out_pl, app_input=app_input)
            assert out_qk["cut_value"] == pytest.approx(out_pl["cut_value"])
            assert out_qk["evaluation"]["backend"] == "qiskit_statevector"
            assert out_pl["evaluation"]["backend"] == "pennylane_exact"
            if mode == "constrained":
                assert out_qk["feasibility"] is True
                assert out_pl["feasibility"] is True
                assert out_qk["cut_value"] == pytest.approx(6.0)
                assert out_pl["cut_value"] == pytest.approx(6.0)

    def test_knapsack_requires_general_qubo_and_switches_sdk_cleanly(self):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        adapter = KnapsackResourceAllocationAdapter()
        app_input = {
            "items": [
                {"name": "item_a", "value": 4.0, "weight": 2.0},
                {"name": "item_b", "value": 5.0, "weight": 1.0},
            ],
            "capacity": 2.0,
        }
        # 既定 problem_scope="maxcut" では ContractViolationError で安全拒否される
        with pytest.raises(ContractViolationError):
            adapter.execute(app_input, QAOA(p=1, shots=64, opt_steps=2))

        out_qk = adapter.execute(
            app_input,
            QAOA(
                p=2,
                shots=512,
                opt_steps=25,
                seed=7,
                backend="qiskit",
                expectation_mode="exact",
                optimizer="cobyla",
                problem_scope="general_qubo",
            ),
        )
        out_pl = adapter.execute(
            app_input,
            QAOA(
                p=2,
                shots=512,
                opt_steps=25,
                seed=7,
                backend="pennylane",
                expectation_mode="exact",
                optimizer="cobyla",
                problem_scope="general_qubo",
            ),
        )
        adapter.assert_valid_output(out_qk, app_input=app_input)
        adapter.assert_valid_output(out_pl, app_input=app_input)
        assert out_qk["feasibility"] is True
        assert out_pl["feasibility"] is True
        assert out_qk["total_value"] == pytest.approx(out_pl["total_value"])
        assert out_qk["total_weight"] <= 2.0
        assert out_pl["total_weight"] <= 2.0
        assert out_qk["evaluation"]["resources"]["num_qubits"] == 4
        assert out_pl["evaluation"]["resources"]["num_qubits"] == 4

        # max_qubits 超過する大規模 Knapsack は明確に拒否（偽計算しない）
        big_knapsack = KnapsackProblem(
            values=[1, 2, 3, 4, 5, 6], weights=[10, 20, 30, 40, 50, 60], capacity=100
        )
        with pytest.raises(ValueError, match="max_qubits"):
            solve(
                big_knapsack,
                QAOA(backend="pennylane", problem_scope="general_qubo", max_qubits=12),
            )

    def test_tsp_small_n3_supported_under_general_qubo_and_n4_rejected(self):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        adapter = TSPRouteOptimizationAdapter()
        app_input_n3 = {
            "cities": ["Tokyo", "Osaka", "Nagoya"],
            "distances": [
                [0.0, 5.0, 3.0],
                [5.0, 0.0, 2.0],
                [3.0, 2.0, 0.0],
            ],
        }
        # 既定 scope="maxcut" では拒否
        with pytest.raises(ContractViolationError):
            adapter.execute(app_input_n3, QAOA(p=1, opt_steps=2))

        out_qk = adapter.execute(
            app_input_n3,
            QAOA(
                p=2,
                opt_steps=20,
                seed=11,
                backend="qiskit",
                expectation_mode="exact",
                optimizer="cobyla",
                problem_scope="general_qubo",
            ),
        )
        out_pl = adapter.execute(
            app_input_n3,
            QAOA(
                p=2,
                opt_steps=20,
                seed=11,
                backend="pennylane",
                expectation_mode="exact",
                optimizer="cobyla",
                problem_scope="general_qubo",
            ),
        )
        # 両出力とも共通 Output Schema に適合し JSON 化できる（valid/invalid 問わず inf 漏洩なし）
        adapter.assert_valid_output(out_qk, app_input=app_input_n3)
        adapter.assert_valid_output(out_pl, app_input=app_input_n3)
        assert out_qk["evaluation"]["resources"]["num_qubits"] == 9
        assert out_pl["evaluation"]["resources"]["num_qubits"] == 9
        json.dumps(out_qk, allow_nan=False)
        json.dumps(out_pl, allow_nan=False)
        assert out_qk["is_valid_tour"] == out_pl["is_valid_tour"]
        if out_qk["is_valid_tour"]:
            assert out_qk["total_distance"] == pytest.approx(out_pl["total_distance"])

        # N=4 TSP (16 qubits > 12) は明確拒否
        tsp4 = TSPProblem(
            [
                [0, 1, 2, 3],
                [1, 0, 4, 5],
                [2, 4, 0, 6],
                [3, 5, 6, 0],
            ]
        )
        with pytest.raises(ValueError, match="max_qubits"):
            solve(
                tsp4,
                QAOA(backend="pennylane", problem_scope="general_qubo", max_qubits=12),
            )


class TestB6PipelineModelExchangeMetricsVisualizationAndCompatibility:
    def test_three_layer_pipeline_save_restore_and_compat_checks(
        self, tmp_path, monkeypatch
    ):
        pytest.importorskip("pennylane")

        # 1. MaxCut 3階層 Application -> QAOA(PennyLane) -> Application
        mc_adapter = MaxCutNetworkPartitionAdapter()
        app_input = {
            "nodes": [0, 1, 2],
            "edges": [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)],
        }
        alg_pl = QAOA(
            p=1,
            shots=256,
            opt_steps=10,
            seed=42,
            backend="pennylane",
            expectation_mode="shots",
        )
        model = mc_adapter.build_pipeline_model(alg_pl, name="mc_qaoa_pl")
        save_path = tmp_path / "mc_qaoa_pl.json"
        model.save(save_path)
        raw_json = json.loads(save_path.read_text(encoding="utf-8"))
        # PennyLane モデル JSON の依存に Qiskit を含めない
        assert "qiskit" not in raw_json["dependencies"]
        assert "pennylane" in raw_json["dependencies"]
        assert (
            raw_json["payload"]["backend_capabilities"]["required_backend"]
            == "pennylane"
        )
        assert (
            raw_json["provenance"]["backend_capabilities"]["required_backend"]
            == "pennylane"
        )

        loaded = QdPipelineModel.load(save_path)
        compat_ok = loaded.check_environment_compatibility()
        assert compat_ok["compatible"] is True

        # Backend capability 不一致検出
        compat_bad_backend = loaded.check_environment_compatibility(
            available_backends=["qiskit"]
        )
        assert compat_bad_backend["compatible"] is False
        assert "backend:pennylane" in compat_bad_backend["missing_capabilities"]

        out1 = model.run(app_input, mode="optimize")
        out2 = loaded.run(app_input, mode="optimize")
        assert out1["cut_value"] == out2["cut_value"] == 2.0
        rep = loaded.verify_reproducibility(app_input, trials=2)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproduced"] is True

        # PennyLane 擬似欠損時の明確な依存エラー報告
        orig_find_spec = importlib.util.find_spec

        def _hide_pl(name, package=None):
            if name == "pennylane":
                return None
            return orig_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _hide_pl)
        compat_no_pl = loaded.check_environment_compatibility()
        assert compat_no_pl["compatible"] is False
        assert "pennylane" in compat_no_pl["missing_dependencies"]

    def test_typed_pipeline_and_general_qubo_knapsack_model_roundtrip(self, tmp_path):
        pytest.importorskip("pennylane")

        ks_adapter = KnapsackResourceAllocationAdapter()
        ks_input = {
            "items": [
                {"name": "A", "value": 3.0, "weight": 1.0},
                {"name": "B", "value": 4.0, "weight": 2.0},
            ],
            "capacity": 2.0,
        }
        model = ks_adapter.build_pipeline_model(
            "qaoa.qiskit",
            algorithm_params={
                "p": 2,
                "opt_steps": 15,
                "seed": 5,
                "backend": "pennylane",
                "expectation_mode": "exact",
                "optimizer": "cobyla",
                "problem_scope": "general_qubo",
            },
        )
        p = tmp_path / "ks_qaoa_pl.json"
        model.save(p)
        loaded = QdPipelineModel.load(p)
        assert loaded.validate() == []
        out = loaded.run(ks_input, mode="optimize")
        ks_adapter.assert_valid_output(out, app_input=ks_input)
        assert out["feasibility"] is True

        # TypedPipeline 直接構成での接続検証
        tp = TypedPipeline(name="typed_qaoa_ks")
        tp.add_step(
            "enc",
            "qudas.application.encode",
            parameters={"adapter_id": "knapsack.resource_allocation"},
        )
        tp.add_step(
            "sol",
            "qudas.algorithm.qaoa_qiskit",
            parameters={
                "p": 1,
                "opt_steps": 8,
                "seed": 3,
                "backend": "pennylane",
                "expectation_mode": "exact",
                "optimizer": "cobyla",
                "problem_scope": "general_qubo",
            },
        )
        tp.add_step(
            "dec",
            "qudas.application.decode",
            parameters={"adapter_id": "knapsack.resource_allocation"},
        )
        tp.connect("enc", "sol")
        tp.connect("sol", "dec")
        assert tp.validate().valid is True
        tp_out = tp.run(ks_input)
        ks_adapter.assert_valid_output(tp_out, app_input=ks_input)
        assert tp_out["feasibility"] is True

    def test_compare_benchmark_metrics_visualization_and_package_roundtrip(
        self, tmp_path
    ):
        pytest.importorskip("qiskit_aer")
        pytest.importorskip("pennylane")

        mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        algs = [
            ClassicalExact(),
            DimodExact(),
            QAOA(
                p=1,
                shots=256,
                opt_steps=5,
                seed=42,
                backend="qiskit",
                expectation_mode="shots",
            ),
            QAOA(
                p=1,
                shots=256,
                opt_steps=5,
                seed=42,
                backend="pennylane",
                expectation_mode="shots",
            ),
            QAOA(
                p=1,
                opt_steps=8,
                seed=42,
                backend="pennylane",
                expectation_mode="exact",
                optimizer="cobyla",
            ),
        ]
        comp = compare_experiments(mc, algs)
        assert len(comp) == 5
        table = comp.summary_table(
            [
                metrics.problem_objective,
                metrics.feasibility,
                metrics.num_qubits,
                metrics.gate_count,
                metrics.circuit_depth,
                metrics.shots,
                metrics.total_time,
            ]
        )
        assert len(table) == 5
        # Shots の PennyLane / Qiskit QAOA には gate_count / circuit_depth / shots=256 が揃う
        assert table[2]["shots"] == 256 and table[3]["shots"] == 256
        assert table[4]["shots"] is None
        assert table[2]["gate_count"] == table[3]["gate_count"]

        # Benchmark
        bm = benchmark(
            [mc],
            algorithms=[
                QAOA(p=1, shots=128, opt_steps=4, backend="qiskit"),
                QAOA(p=1, shots=128, opt_steps=4, backend="pennylane"),
            ],
            seeds=(1, 2),
            reference_algorithm=ClassicalExact(),
        )
        sc = bm.scaling_summary()
        assert len(sc["by_size"]) == 1

        # 可視化: shots は QdGateOutput 委譲、exact は収束グラフ
        fig_shots = comp.results[3].visualize(
            show=False, save_path=tmp_path / "pl_shots.png"
        )
        fig_exact = comp.results[4].visualize(
            show=False, save_path=tmp_path / "pl_exact.png"
        )
        fig_comp = comp.visualize(show=False, save_path=tmp_path / "comp.png")
        assert (tmp_path / "pl_shots.png").stat().st_size > 0
        assert (tmp_path / "pl_exact.png").stat().st_size > 0
        assert (tmp_path / "comp.png").stat().st_size > 0
        plt.close(fig_shots)
        plt.close(fig_exact)
        plt.close(fig_comp)

        # AlgorithmPackage 保存・復元
        pkg = QAOA(
            p=2,
            shots=256,
            opt_steps=15,
            seed=42,
            backend="pennylane",
            optimizer="cobyla",
        ).to_package()
        res_before = pkg.run(mc)
        pkg_path = tmp_path / "qaoa_pl_pkg.json"
        pkg.save(pkg_path)
        pkg2 = AlgorithmPackage.load(pkg_path)
        res_pkg = pkg2.run(mc)
        assert res_pkg.backend == "pennylane_shots"
        assert res_pkg.sampling_distribution == res_before.sampling_distribution
        assert res_pkg.problem_objective == res_before.problem_objective == 2.0

    def test_catalog_and_pre_v0313_json_backward_compatibility(self):
        cat = catalog()
        alg_cat = {a["algorithm_id"]: a for a in cat["algorithm_catalog"]}
        app_cat = {a["adapter_id"]: a for a in cat["application_catalog"]}
        qaoa_meta = alg_cat["qaoa.qiskit"]
        assert qaoa_meta["supported_backends"] == ["qiskit", "pennylane"]
        assert set(qaoa_meta["supported_frameworks"]) >= {
            "qiskit",
            "qiskit-aer",
            "pennylane",
        }
        assert "maxcut.network_partition" in app_cat
        assert (
            "qaoa.qiskit" in app_cat["maxcut.network_partition"]["supported_algorithms"]
        )
        assert "pennylane" in app_cat["maxcut.network_partition"]["supported_backends"]

        # Pre-v0.3.13 (v0.3.11/v0.3.12) JSON 互換: backend/problem_scope 等が無い旧形式
        legacy_alg_json = json.dumps(
            {
                "algorithm_id": "qaoa.qiskit",
                "class_name": "QAOA",
                "version": "0.1.0",
                "parameters": {
                    "p": 1,
                    "shots": 128,
                    "opt_steps": 3,
                    "lr": 0.4,
                    "seed": 42,
                },
            }
        )
        restored_alg = QdAlgorithm.from_json(legacy_alg_json)
        assert isinstance(restored_alg, QAOA)
        assert restored_alg.backend == "qiskit"
        assert restored_alg.expectation_mode == "shots"
        assert restored_alg.problem_scope == "maxcut"

        mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        res = solve(mc, restored_alg)
        assert res.status == "ok" and res.backend == "qiskit_aer"

        # 旧 AlgorithmPackage / PipelineModel JSON 互換
        spec = get_algorithm("qaoa.qiskit")
        legacy_model_dict = spec.pipeline_model.to_dict()
        legacy_model_dict["nodes"][0]["parameters"] = {
            "p": 1,
            "shots": 64,
            "opt_steps": 2,
            "seed": 42,
        }
        restored_model = QdPipelineModel.from_dict(legacy_model_dict)
        out = restored_model.run(mc, mode="optimize")
        assert out["solve"].status == "ok"

    def test_missing_sdk_returns_structured_error(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "pennylane", None)
        mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
        res = solve(mc, QAOA(p=1, shots=64, opt_steps=2, backend="pennylane"))
        assert res.status == "error"
        assert "pennylane" in (res.message or "").lower()
        assert res.provenance["failure_info"]["error_type"] in (
            "ImportError",
            "ModuleNotFoundError",
        )
