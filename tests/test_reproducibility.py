"""Checkpoint 5: Pipeline の再現性・Provenance・移植性・セキュリティ検証。"""

from __future__ import annotations

import json
import pytest

from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import solve, solve_many
from qudas.application import MaxCutNetworkPartitionAdapter
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
)
from qudas.model import (
    ConversionKind,
    QdModelEnvelope,
    collect_execution_environment,
    verify_result_reproducibility,
)
from qudas.pipeline import QdPipelineModel, TypedPipeline
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.registry import ComponentRegistry
from qudas.problem import MaxCutProblem
from qudas.result import QdExperimentResult, ResourceInfo, TimingBreakdown


def test_provenance_fields_populated_for_all_paradigms_and_errors():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    r_cls = solve(p, ClassicalExact())
    r_ann = solve(p, DimodExact())
    r_gate = solve(p, QAOA(p=1, shots=64, opt_steps=3, seed=42))

    for res, expected_kind in (
        (r_cls, "none"),
        (r_ann, "lossless"),
        (r_gate, "problem_level"),
    ):
        prov = res.provenance
        assert prov["qudas_version"]
        assert prov["schema_version"] == "1.0.0"
        assert prov["contract_schema_version"] == "1.0.0"
        assert prov["algorithm_id"] == res.algorithm
        assert prov["problem_id"] == "maxcut"
        assert prov["problem_fingerprint"]
        assert prov["num_variables"] == 3
        assert prov["conversion_kind"] == expected_kind
        assert isinstance(prov["conversion_path"], list) and prov["conversion_path"]
        assert prov["verification_results"]["reevaluated"] is True
        env = prov["environment"]
        assert env["python_version"]
        assert env["qudas_version"] == prov["qudas_version"]
        assert "numpy" in env["packages"]

    assert r_ann.provenance["environment"]["packages"]["dimod"] is not None
    assert r_gate.provenance["environment"]["packages"]["qiskit"] is not None
    assert r_gate.provenance["environment"]["packages"]["qiskit-aer"] is not None
    assert r_gate.random_seed == 42
    assert r_gate.resources.shots == 64

    # 失敗時の provenance 記録 (solve_many で非対応問題へ QAOA)
    from qudas.problem import KnapsackProblem

    kp = KnapsackProblem(values=[10, 20], weights=[1, 2], capacity=2)
    err_results = solve_many(kp, [QAOA(p=1, shots=32, seed=1)])
    err_res = err_results[0]
    assert err_res.status == "error"
    assert err_res.provenance["failure_info"]["status"] == "error"
    assert err_res.provenance["failure_info"]["error_type"]
    assert err_res.provenance["environment"]["qudas_version"]


def test_reproducibility_four_classifications_and_seed_alone_not_sufficient():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    r_exact_1 = solve(p, ClassicalExact())
    r_exact_2 = solve(p, ClassicalExact())
    rep_exact = verify_result_reproducibility(r_exact_1, r_exact_2)
    assert rep_exact["reproducibility"] == "exact"
    assert rep_exact["reproduced"] is True

    # Seeded QAOA も決定論的に厳密一致
    r_qaoa_1 = solve(p, QAOA(p=1, shots=64, opt_steps=3, seed=123))
    r_qaoa_2 = solve(p, QAOA(p=1, shots=64, opt_steps=3, seed=123))
    rep_qaoa = verify_result_reproducibility(r_qaoa_1, r_qaoa_2)
    assert rep_qaoa["reproducibility"] == "exact"
    assert rep_qaoa["reproduced"] is True

    # 数値的再現 (浮動小数点誤差許容内)
    r_num_ref = QdExperimentResult(
        algorithm="custom.num",
        solution={"x0": 1, "x1": 0},
        problem_objective=2.0,
        minimized_energy=-2.0,
        feasibility=True,
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp1"},
    )
    r_num_cand = QdExperimentResult(
        algorithm="custom.num",
        solution={"x0": 1, "x1": 0},
        problem_objective=2.0 + 1e-8,
        minimized_energy=-2.0 - 1e-8,
        feasibility=True,
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp1"},
    )
    rep_num = verify_result_reproducibility(r_num_ref, r_num_cand, atol=1e-6)
    assert rep_num["reproducibility"] == "numerical"
    assert rep_num["reproduced"] is True

    # 統計的再現 (確率的試行分布の統計範囲に収まる)
    trials = [
        solve(p, QAOA(p=1, shots=64, opt_steps=3, seed=s)) for s in (1, 2, 3, 4, 5)
    ]
    r_stat_ref = QdExperimentResult(
        algorithm="qaoa.qiskit",
        solution=trials[0].solution,
        problem_objective=sum(t.problem_objective for t in trials) / len(trials),
        feasibility=True,
        provenance=dict(trials[0].provenance),
    )
    rep_stat = verify_result_reproducibility(
        r_stat_ref,
        QdExperimentResult(
            algorithm="qaoa.qiskit",
            solution={"x0": 0, "x1": 0, "x2": 0},
            problem_objective=0.0,
            feasibility=True,
            provenance=dict(trials[0].provenance),
        ),
        statistical_trials=trials,
    )
    assert rep_stat["reproducibility"] == "statistical"
    assert rep_stat["reproduced"] is True

    # seed が同じでも実結果が乖離していれば「非再現」(seed だけで再現と判定しない)
    r_same_seed_a = QdExperimentResult(
        algorithm="qaoa.qiskit",
        solution={"x0": 1, "x1": 0, "x2": 0},
        problem_objective=2.0,
        feasibility=True,
        random_seed=42,
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp1"},
    )
    r_same_seed_b = QdExperimentResult(
        algorithm="qaoa.qiskit",
        solution={"x0": 0, "x1": 0, "x2": 0},
        problem_objective=0.0,
        feasibility=True,
        random_seed=42,
        provenance={"problem_id": "maxcut", "problem_fingerprint": "fp1"},
    )
    rep_mismatch = verify_result_reproducibility(r_same_seed_a, r_same_seed_b)
    assert rep_mismatch["condition_checks"]["seed_match"] is True
    assert rep_mismatch["reproducibility"] == "unreproducible"
    assert rep_mismatch["reproduced"] is False

    # 実行エラー / fingerprint 不一致 -> unreproducible
    r_err = QdExperimentResult(status="error", message="crash", algorithm="qaoa.qiskit")
    assert (
        verify_result_reproducibility(r_exact_1, r_err)["reproducibility"]
        == "unreproducible"
    )

    r_other_fp = QdExperimentResult(
        algorithm="classical.exact",
        solution={"x0": 1},
        problem_objective=2.0,
        feasibility=True,
        provenance={"problem_id": "maxcut", "problem_fingerprint": "DIFFERENT"},
    )
    assert (
        verify_result_reproducibility(r_exact_1, r_other_fp)["reproducibility"]
        == "unreproducible"
    )


def test_pipeline_model_envelope_provenance_capabilities_and_reproducibility(tmp_path):
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = {
        "nodes": ["a", "b", "c"],
        "edges": [
            {"u": "a", "v": "b", "weight": 2.0},
            {"u": "b", "v": "c", "weight": 1.0},
        ],
    }
    model = adapter.build_pipeline_model(QAOA(p=1, shots=64, opt_steps=3, seed=7))
    path = tmp_path / "qaoa_3layer.json"
    model.save(path)

    env = QdModelEnvelope.load(path)
    assert env.provenance["qudas_version"]
    assert env.provenance["model_schema_version"] == "1.0.0"
    assert env.provenance["environment"]["packages"]["qiskit"] is not None
    assert env.provenance["algorithm_configs"][0]["algorithm_id"] == "qaoa.qiskit"
    alg_p = env.provenance["algorithm_configs"][0]["parameters"]
    assert (alg_p.get("algorithm_params", alg_p))["seed"] == 7
    assert env.provenance["validation"]["valid"] is True

    reloaded = QdPipelineModel.load(path)

    # 参照なし・1試行のみ -> 環境は互換でも再現性は unverified（環境互換性と区別）
    unver = reloaded.verify_reproducibility(app_input, trials=1)
    assert unver["environment_compatibility"]["compatible"] is True
    assert unver["reproducibility"] == "unverified"
    assert unver["reason"] == "no_reference_result_provided"

    # 複数試行または参照結果あり -> exact 再現を検証
    ref_out = model.run(app_input)
    ver_ok = reloaded.verify_reproducibility(
        app_input, reference_result=ref_out, trials=1
    )
    assert ver_ok["environment_compatibility"]["compatible"] is True
    assert ver_ok["reproducibility"] == "exact"
    assert ver_ok["reproduced"] is True

    # Backend Capability 不足 -> environment_compatibility=False かつ unverified
    cap_limited = QdPipelineModel.load(path)
    cap_limited.backend_capabilities["requires_qpu"] = True
    cap_limited.backend_capabilities["min_qubits_required"] = 32
    cap_rep = cap_limited.check_environment_compatibility(
        available_capabilities=["classical", "local_simulator"],
        available_max_qubits=8,
    )
    assert cap_rep["compatible"] is False
    assert "qpu" in cap_rep["missing_capabilities"]
    assert any("qubits>=32" in c for c in cap_rep["missing_capabilities"])

    ver_incompat = cap_limited.verify_reproducibility(
        app_input,
        available_capabilities=["classical", "local_simulator"],
        available_max_qubits=8,
    )
    assert ver_incompat["environment_compatibility"]["compatible"] is False
    assert ver_incompat["reproducibility"] == "unverified"
    assert ver_incompat["reason"] == "environment_incompatible"

    # 依存バージョン差分は警告として記録
    ver_drift = QdPipelineModel.load(path)
    ver_drift.execution_requirements["dependency_versions"]["numpy"] = "0.0.1"
    drift_rep = ver_drift.check_environment_compatibility()
    assert any("numpy" in w for w in drift_rep["warnings"])


def test_model_exchange_security_schema_and_conversion_rejections(tmp_path):
    # 1. Envelope に直接秘密情報が入っていたら save を拒否
    env = QdModelEnvelope(
        model_type="pipeline",
        payload={"nodes": []},
        provenance={"amplify_token": "secret-123"},
    )
    assert env.validate_security()
    with pytest.raises(ValueError, match="secret"):
        env.save(tmp_path / "bad_env.json")

    # 2. スキーマメジャーバージョン不整合を拒否
    bad_schema = json.dumps(
        {"schema_version": "2.0.0", "model_type": "pipeline", "payload": {"nodes": []}}
    )
    with pytest.raises(ValueError, match="Unsupported schema major version"):
        QdModelEnvelope.from_json(bad_schema)

    # 3. 変換経路の provenance 記録と不正変換エッジの拒否
    reg = ComponentRegistry()

    class StepOut(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(layer=IOLayer.ALGORITHM, data_kind="any", allow_none=True),
            DataContract(
                layer=IOLayer.FRAMEWORK,
                data_kind="ising",
                conversion_format="ising",
            ),
        )

        def optimize(self, X=None, y=None):
            # 0.5 * s0 + 0.5 = x0（定数差 0 の真に Lossless な Ising -> QUBO）
            return {
                "linear": {"x0": 0.5},
                "quadratic": {},
                "offset": 0.5,
                "vartype": "SPIN",
            }

    class StepOutShifted(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(layer=IOLayer.ALGORITHM, data_kind="any", allow_none=True),
            DataContract(
                layer=IOLayer.FRAMEWORK,
                data_kind="ising",
                conversion_format="ising",
            ),
        )

        def optimize(self, X=None, y=None):
            # 0.5 * s0 = x0 - 0.5（plain QUBO dict では定数 -0.5 が欠落）
            return {
                "linear": {"x0": 0.5},
                "quadratic": {},
                "offset": 0.0,
                "vartype": "SPIN",
            }

    class StepIn(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(
                layer=IOLayer.FRAMEWORK,
                data_kind="qubo",
                conversion_format="qubo",
            ),
            DataContract(layer=IOLayer.ALGORITHM, data_kind="experiment_result"),
        )

        def optimize(self, X=None, y=None):
            return QdExperimentResult(
                solution={"x0": 1},
                problem_objective=1.0,
                feasibility=True,
                algorithm="mock",
            )

    reg.register("t.out", cls=StepOut)
    reg.register("t.out_shift", cls=StepOutShifted)
    reg.register("t.in", cls=StepIn)

    # 真に定数差ゼロの変換 -> LOSSLESS として conversion_history に記録
    tp = TypedPipeline("conv_audit", registry=reg)
    tp.add_step("s1", "t.out")
    tp.add_step("s2", "t.in")
    tp.connect("s1", "s2", allow_conversion=True)
    res = tp.run(None)
    assert (
        res.provenance["pipeline_conversions"][0]["conversion_kind"]
        == ConversionKind.LOSSLESS.value
    )

    # 定数項が欠落する Ising -> plain QUBO dict は allow_approximate=False では拒否され、
    # allow_approximate=True でのみ APPROXIMATE (constant_shift_only) として記録される
    tp_shift_blocked = TypedPipeline("conv_shift_blocked", registry=reg)
    tp_shift_blocked.add_step("s1", "t.out_shift")
    tp_shift_blocked.add_step("s2", "t.in")
    tp_shift_blocked.connect("s1", "s2", allow_conversion=True, allow_approximate=False)
    with pytest.raises(ContractViolationError, match="constant-dropping"):
        tp_shift_blocked.run(None)

    tp_shift_ok = TypedPipeline("conv_shift_ok", registry=reg)
    tp_shift_ok.add_step("s1", "t.out_shift")
    tp_shift_ok.add_step("s2", "t.in")
    tp_shift_ok.connect("s1", "s2", allow_conversion=True, allow_approximate=True)
    res_shift = tp_shift_ok.run(None)
    assert (
        res_shift.provenance["pipeline_conversions"][0]["conversion_kind"]
        == ConversionKind.APPROXIMATE.value
    )
    assert (
        res_shift.provenance["pipeline_conversions"][0]["semantic_equivalence"]
        == "constant_shift_only"
    )

    # allow_conversion=False の変換ありエッジ -> 拒否
    tp_bad = TypedPipeline("conv_blocked", registry=reg)
    tp_bad.add_step("s1", "t.out")
    tp_bad.add_step("s2", "t.in")
    tp_bad.connect("s1", "s2", allow_conversion=False)
    rep_bad = tp_bad.validate()
    assert not rep_bad.valid
