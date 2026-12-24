"""v0.3.27 Checkpoint B: 3 階層 Unified I/O 受入テスト（Application → Algorithm → Framework）。

新規 Algorithm / Application / SDK / Runtime は追加せず、既存 API のみで統合を検証する。

Acceptance Criteria（Checkpoint B 作業定義。各テストの docstring / assert message で参照）
----------------------------------------------------------------------------------------
- B1  Application Input が Contract 検証され、Problem へ決定的に変換される（Application 境界）
- B2  同一 Application Input / Output Schema のまま Algorithm を交換できる（Algorithm 交換性）
- B3  Algorithm ⇄ Framework 境界が Framework Input/Output Contract を満たす（Framework I/O）
- B4  Framework Output が正規化・再評価され、各階層で目的関数値が一致する（意味保存）
- B5  Pipeline Model が保存・復元でき、復元後も同一結果を再現する（Model Exchange）
- B6  DataContract / StepIOContract 違反が構築時または実行時に検出される（Contract 検出）
- B7  Optional SDK が無い環境では importorskip で明示スキップされ、Core は壊れない（Optional 境界）
- B8  Metrics / Visualization が Result から生成できる（show=False スモーク）
- B9  秘密情報・未知 ID・任意 callable は保存/復元で拒否される（安全性）
- B10 Application Output は SDK 非依存で JSON 直列化できる（SDK 非依存出力）
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from qudas.algorithms import (
    AmplitudeAmplification,
    ClassicalExact,
    DimodExact,
    IterativeAmplitudeEstimation,
    QAOA,
    SimulatedAnnealing,
)
from qudas.api import solve
from qudas.application import (
    ApplicationValidationError,
    MaxCutNetworkPartitionAdapter,
)
from qudas.applications import BooleanFeasibilitySearch, ProbabilityEstimation
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    make_annealing_input_contract,
    make_annealing_output_contract,
    make_gate_input_contract,
    make_gate_output_contract,
)
from qudas.exchange import (
    normalize_framework_output,
    verify_framework_output_contract,
)
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import MaxCutProblem
from qudas.result import QdExperimentResult


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


MAXCUT_INPUT: Dict[str, Any] = {
    "nodes": ["a", "b", "c", "d"],
    "edges": [
        {"u": "a", "v": "b", "weight": 1.0},
        {"u": "b", "v": "c", "weight": 1.0},
        {"u": "c", "v": "d", "weight": 1.0},
        {"u": "d", "v": "a", "weight": 1.0},
    ],
}
MAXCUT_OPTIMUM = 4.0  # 4 サイクルの二部分割カット


# ---------------------------------------------------------------------------
# 1. Classical / Annealing: Application → Algorithm → Framework
# ---------------------------------------------------------------------------
class TestMaxCutClassicalAnnealing:
    def test_b1_b10_application_boundary_contract_and_sdk_independent_output(self):
        """B1 / B10: Application Input 検証 → Problem、Output は JSON 化可能。"""
        ad = MaxCutNetworkPartitionAdapter()
        assert ad.validate_input(MAXCUT_INPUT) == [], "B1: valid application input"
        ad.input_contract.assert_valid(MAXCUT_INPUT)

        problem = ad.to_problem(MAXCUT_INPUT)
        assert problem.problem_id == "maxcut"
        assert ad.problem_contract.validate(problem) == [], "B1: Problem contract"
        # 決定的変換: 2 回の to_problem で同一 fingerprint
        assert problem.to_model("qubo") == ad.to_problem(MAXCUT_INPUT).to_model("qubo")

        out = ad.execute(MAXCUT_INPUT, ClassicalExact())
        assert (
            ad.output_contract.validate(out) == []
        ), "B10: Application output contract"
        assert ad.validate_output(out, app_input=MAXCUT_INPUT) == []
        text = json.dumps(out)  # SDK オブジェクトが混入していれば失敗する
        assert json.loads(text)["cut_value"] == pytest.approx(MAXCUT_OPTIMUM)

    def test_b2_b4_algorithm_swap_keeps_schema_and_objective(self):
        """B2 / B4: Classical / dimod / SA で Output キー集合と再評価値が一致。"""
        pytest.importorskip("dimod")
        pytest.importorskip("neal")
        ad = MaxCutNetworkPartitionAdapter()
        outs = [
            ad.execute(MAXCUT_INPUT, alg)
            for alg in (
                ClassicalExact(),
                DimodExact(),
                SimulatedAnnealing(num_reads=32, seed=1),
            )
        ]
        key_sets = {frozenset(o.keys()) for o in outs}
        assert (
            len(key_sets) == 1
        ), "B2: Application Output schema must not depend on Algorithm"
        for o in outs:
            assert ad.validate_output(o, app_input=MAXCUT_INPUT) == []
            ev = o["evaluation"]
            assert ev["objective_consistent"] is True, "B4: reported == re-evaluated"
            assert ev["reevaluated_cut_value"] == pytest.approx(MAXCUT_OPTIMUM)

    def test_b3_b4_algorithm_result_and_annealing_framework_io(self):
        """B3 / B4: Problem → QdAnnealingInput → Executor → QdAnnealingOutput → Result。"""
        pytest.importorskip("dimod")
        from qudas.annealing import (
            QdAnnealingBlock,
            QdAnnealingExecutor,
            QdAnnealingInput,
        )

        problem = MaxCutNetworkPartitionAdapter().to_problem(MAXCUT_INPUT)

        # Algorithm Output Contract
        res = solve(problem, DimodExact())
        alg_out_contract = DimodExact().io_contract.output_contract
        assert alg_out_contract.layer == IOLayer.ALGORITHM
        assert alg_out_contract.validate(res) == [], "B3: algorithm output contract"

        # Framework Input / Output Contract
        ir = problem.to_model("annealing_ir")
        fin = QdAnnealingInput(blocks=[QdAnnealingBlock(ir, label="b0")])
        assert (
            make_annealing_input_contract().validate(fin) == []
        ), "B3: framework input"
        assert make_gate_input_contract().validate(
            fin
        ), "B3: cross-paradigm must be rejected"
        fout = QdAnnealingExecutor(provider="dimod").run(fin)
        assert (
            make_annealing_output_contract().validate(fout) == []
        ), "B3: framework output"
        assert verify_framework_output_contract(fout).passed

        norm = normalize_framework_output(
            fout, problem=problem, algorithm="annealing.dimod_exact"
        )
        assert norm.problem_objective == pytest.approx(
            res.problem_objective
        ), "B4: Framework re-evaluation must match Algorithm result"
        assert norm.minimized_energy == pytest.approx(-MAXCUT_OPTIMUM)
        assert norm.provenance["bit_order"] == "variable_keyed"

    def test_b8_metrics_and_visualization_smoke(self, tmp_path):
        """B8: Result.visualize(show=False) と metrics 評価。"""
        problem = MaxCutNetworkPartitionAdapter().to_problem(MAXCUT_INPUT)
        res = solve(problem, ClassicalExact())
        from qudas import metrics

        values = metrics.evaluate_metrics(res, ["problem_objective", "total_time"])
        assert values["problem_objective"] == pytest.approx(MAXCUT_OPTIMUM)
        fig_path = tmp_path / "res.png"
        fig = res.visualize(show=False, save_path=fig_path)
        assert fig is not None and fig_path.exists() and fig_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Gate path（Qiskit が無ければスキップ: B7）
# ---------------------------------------------------------------------------
class TestGatePath:
    def test_b7_b3_b4_gate_framework_io_roundtrip(self):
        """B7 / B3 / B4: QdGateInput → Executor → QdGateOutput → 正規化・再評価。"""
        pytest.importorskip("qiskit")
        pytest.importorskip("qiskit_aer")
        from qudas import QdGateBlock, QdGateExecutor, QdGateInput, QdGateIR

        mc = MaxCutProblem.from_edge_list([(0, 1, 5.0), (1, 2, 1.0)], nodes=[0, 1, 2])
        gin = QdGateInput(
            blocks=[
                QdGateBlock(
                    label="b0", gates=[QdGateIR(gate="x", targets=[1])], num_qubits=3
                )
            ]
        )
        assert make_gate_input_contract().validate(gin) == []
        assert make_annealing_input_contract().validate(
            gin
        ), "B3: cross-paradigm rejected"
        gout = QdGateExecutor(provider="default").run(gin)
        assert make_gate_output_contract().validate(gout) == []
        assert verify_framework_output_contract(gout, bit_order="little_endian").passed
        assert not verify_framework_output_contract(gout, bit_order="big_endian").passed

        norm = normalize_framework_output(gout, problem=mc, algorithm="qaoa.qiskit")
        assert norm.solution == {"x0": 0, "x1": 1, "x2": 0}
        assert norm.problem_objective == pytest.approx(6.0), "B4: counts -> objective"
        assert norm.resources.num_qubits == 3

    def test_b2_maxcut_qaoa_matches_classical_schema(self):
        """B2 / B7: QAOA (Qiskit) でも Application Output schema は不変。"""
        pytest.importorskip("qiskit")
        pytest.importorskip("qiskit_aer")
        ad = MaxCutNetworkPartitionAdapter()
        ref = ad.execute(MAXCUT_INPUT, ClassicalExact())
        out = ad.execute(
            MAXCUT_INPUT, QAOA(p=1, shots=64, opt_steps=2, seed=1, backend="qiskit")
        )
        assert set(out) == set(ref), "B2: schema parity across classical / gate"
        assert ad.validate_output(out, app_input=MAXCUT_INPUT) == []
        assert out["evaluation"]["objective_consistent"] is True
        assert out["evaluation"]["backend"] == "qiskit_aer"

    def test_boolean_search_grover_qiskit_and_pennylane(self):
        """B2 / B7: BooleanFeasibilitySearch × aa.grover は SDK を替えても同一解。"""
        app = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
            name="acceptance_cnf",
        )
        found = {}
        for sdk, modules in (
            ("qiskit", ("qiskit", "qiskit_aer")),
            ("pennylane", ("pennylane",)),
        ):
            if any(importlib.util.find_spec(m) is None for m in modules):
                continue
            out = app.solve(
                AmplitudeAmplification(backend=sdk, execution_mode="exact", seed=3)
            )
            assert out["found"] is True
            assert app.adapter.validate_output(out, app_input=app.app_input) == []
            found[sdk] = out["success_probability"]
        if not found:
            pytest.skip("No gate SDK (qiskit / pennylane) available")
        probs = list(found.values())
        assert all(
            p == pytest.approx(probs[0], abs=1e-6) for p in probs
        ), "B2: success probability must be SDK independent in exact mode"


# ---------------------------------------------------------------------------
# 3. ProbabilityEstimation / IQAE smoke
# ---------------------------------------------------------------------------
class TestProbabilityEstimationSmoke:
    @pytest.fixture()
    def prob_app(self):
        return ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.78, "is_event": False},
                {"label": "fault", "probability": 0.22, "is_event": True},
            ],
            domain="failure_probability",
        )

    def test_b1_b4_b8_iqae_pennylane_or_qiskit(self, prob_app, tmp_path):
        """B1 / B4 / B8: IQAE の推定値・CI・可視化。"""
        backend = None
        for cand, mods in (
            ("pennylane", ("pennylane", "scipy")),
            ("qiskit", ("qiskit", "qiskit_aer", "scipy")),
        ):
            if all(importlib.util.find_spec(m) is not None for m in mods):
                backend = cand
                break
        if backend is None:
            pytest.skip("IQAE requires pennylane or qiskit(+aer) with scipy")

        alg = IterativeAmplitudeEstimation(
            backend=backend, execution_mode="exact", epsilon=0.05, seed=3
        )
        out = prob_app.solve(alg)
        assert prob_app.adapter.validate_output(out, app_input=prob_app.app_input) == []
        assert out["estimated_probability"] == pytest.approx(0.22, abs=0.05), "B4"
        lo, hi = out["confidence_interval"]
        assert lo <= 0.22 <= hi

        res = solve(prob_app.to_problem(), alg)
        assert isinstance(res, QdExperimentResult) and res.status == "ok"
        fig = res.visualize(show=False, save_path=tmp_path / "iqae.png")
        assert fig is not None and (tmp_path / "iqae.png").exists(), "B8"


# ---------------------------------------------------------------------------
# 4. Pipeline save / restore roundtrip（B5）
# ---------------------------------------------------------------------------
class TestPipelineRoundtrip:
    def test_b5_b6_pipeline_model_save_load_reproduces(self, tmp_path):
        ad = MaxCutNetworkPartitionAdapter()
        model = ad.build_pipeline_model(ClassicalExact())
        assert model.validate() == []
        # B6: Pipeline の各ノードが Contract を宣言し、構築時検証を通る
        report = model.validate_contracts()
        assert not report.errors, f"B6: {report.errors}"
        assert [n.type_id for n in model.nodes] == [
            "qudas.application.encode",
            "qudas.algorithm.classical_exact",
            "qudas.application.decode",
        ]

        ref = model.run(MAXCUT_INPUT)
        path = tmp_path / "maxcut_pipeline.json"
        model.save(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["model_type"] == "pipeline" and raw["schema_version"]

        loaded = QdPipelineModel.load(path)
        assert loaded.validate() == []
        out = loaded.run(MAXCUT_INPUT)
        assert out["cut_value"] == pytest.approx(
            ref["cut_value"]
        ), "B5: roundtrip result"
        assert out["assignment"] == ref["assignment"]

        rep = loaded.verify_reproducibility(MAXCUT_INPUT, reference_result=ref)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproducibility"] == "exact", "B5"

    def test_b6_step_io_contract_violation_detected(self):
        """B6: StepIOContract / DataContract の違反は ContractViolationError。"""
        ad = MaxCutNetworkPartitionAdapter()
        with pytest.raises(ApplicationValidationError):
            ad.assert_valid_input({"nodes": []})  # nodes は minItems=1 / edges 必須
        assert ad.validate_input({"edges": []}), "B6: missing required 'nodes'"

        contract = StepIOContract(
            DataContract(
                layer=IOLayer.ALGORITHM,
                data_kind="state",
                python_types=(dict,),
                unit="radians",
            ),
            DataContract(
                layer=IOLayer.ALGORITHM, data_kind="out", python_types=(dict,)
            ),
        )
        assert contract.validate_input({"theta": 0.1}) == []
        assert contract.validate_input([1, 2, 3]), "B6: wrong python type"
        with pytest.raises(ContractViolationError):
            contract.assert_valid_input("not a dict")

        # Algorithm 側: Problem 以外を Output Contract / Input Contract は拒否
        in_c = ClassicalExact().io_contract.input_contract
        assert in_c.validate(
            {"nodes": ["a"]}
        ), "B6: raw dict is not an OptimizationProblem"

    def test_b9_secret_unknown_ids_rejected(self, tmp_path):
        """B9: 秘密キー・未登録 type_id は保存/復元で拒否される。"""
        model = MaxCutNetworkPartitionAdapter().build_pipeline_model(ClassicalExact())
        text = model.to_json()
        data = json.loads(text)
        data["payload"]["nodes"][1]["type_id"] = "os.system"
        with pytest.raises(ValueError, match="Unregistered"):
            QdPipelineModel.from_json(json.dumps(data)).materialize()

        model.parameters["api_key"] = "SHOULD-NOT-BE-SAVED"
        with pytest.raises(ValueError, match="secret"):
            model.save(tmp_path / "leak.json")
        assert not (tmp_path / "leak.json").exists()


# ---------------------------------------------------------------------------
# 5. ユーザーガイドのコード例が実行可能であること（docs と実装の乖離防止）
# ---------------------------------------------------------------------------
GUIDE_PATH = (
    Path(__file__).resolve().parents[1] / "docs" / "guides" / "v0.3.27-user-guides.md"
)
_PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def _guide_blocks():
    text = GUIDE_PATH.read_text(encoding="utf-8")
    return [b for b in _PY_BLOCK.findall(text)]


class TestUserGuideSnippets:
    @pytest.fixture(autouse=True)
    def _restore_global_registries(self):
        """ガイドのカスタム登録例がグローバル Registry を汚染しないよう復元する。"""
        from qudas.algorithm import runners as runners_mod
        from qudas.algorithm.registry import ALGORITHM_REGISTRY
        from qudas.algorithms import ALGORITHM_CLASS_REGISTRY
        from qudas.application import APPLICATION_ADAPTER_REGISTRY

        regs = [
            ALGORITHM_REGISTRY,
            ALGORITHM_CLASS_REGISTRY,
            APPLICATION_ADAPTER_REGISTRY,
            runners_mod._RUNNERS,
        ]
        snaps = [dict(r) for r in regs]
        yield
        for reg, snap in zip(regs, snaps):
            reg.clear()
            reg.update(snap)

    def test_guide_has_all_required_sections(self):
        text = GUIDE_PATH.read_text(encoding="utf-8")
        for title in (
            "Quick Start",
            "Application Library",
            "Algorithm Library",
            "SDK Switching",
            "Pipeline",
            "Model Exchange",
            "Metrics / Visualization",
            "Custom Algorithm / Application",
            "Optional Dependencies",
            "Limitations",
        ):
            assert f". {title}" in text, f"missing guide section: {title}"
        quick = text.split("## 1. Quick Start")[1].split("## 2.")[0]
        for forbidden in (
            "DataContract",
            "StepIOContract",
            "ConversionGraph",
            "Envelope",
        ):
            assert (
                forbidden not in quick
            ), "Quick Start must not dump internal architecture"
        assert quick.count("```python") == 1 and len(quick.splitlines()) < 30

    def test_all_python_blocks_execute(self, tmp_path, monkeypatch):
        blocks = _guide_blocks()
        assert len(blocks) >= 10
        monkeypatch.chdir(tmp_path)
        for idx, code in enumerate(blocks):
            namespace: Dict[str, Any] = {"__name__": f"guide_block_{idx}"}
            try:
                exec(
                    compile(code, f"<guide block {idx}>", "exec"), namespace
                )  # noqa: S102
            except ImportError as exc:  # Optional SDK 欠如のみ明示スキップ（B7）
                pytest.skip(f"guide block {idx}: optional dependency missing: {exc}")
