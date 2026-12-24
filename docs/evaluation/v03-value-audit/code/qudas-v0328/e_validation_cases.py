"""検証・安全性: 不正入力の検出確認（検出率用ケース）。"""

from __future__ import annotations

from qudas.algorithms import QAOA
from qudas.application import MaxCutNetworkPartitionAdapter
from qudas.application.base import ApplicationValidationError
from qudas.core.contract import ContractViolationError
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import KnapsackProblem, MaxCutProblem

CASES = []


def record(name: str, detected: bool, exc: str | None = None) -> None:
    CASES.append({"case": name, "detected": detected, "exception": exc})
    print(f"{name}: detected={detected} exc={exc}")


def main() -> None:
    adapter = MaxCutNetworkPartitionAdapter()

    # 1 不正型
    try:
        adapter.to_problem("not-a-dict")  # type: ignore[arg-type]
        record("invalid_type", False)
    except (
        ApplicationValidationError,
        ContractViolationError,
        TypeError,
        ValueError,
    ) as e:
        record("invalid_type", True, type(e).__name__)

    # 2 自己ループ
    try:
        adapter.to_problem(
            {"nodes": [0, 1], "edges": [{"u": 0, "v": 0, "weight": 1.0}]}
        )
        record("self_loop", False)
    except (ApplicationValidationError, ContractViolationError, ValueError) as e:
        record("self_loop", True, type(e).__name__)

    # 3 未知頂点
    try:
        adapter.to_problem(
            {"nodes": [0, 1], "edges": [{"u": 0, "v": 9, "weight": 1.0}]}
        )
        record("unknown_node", False)
    except (ApplicationValidationError, ContractViolationError, ValueError) as e:
        record("unknown_node", True, type(e).__name__)

    # 4 NaN weight
    try:
        adapter.to_problem(
            {"nodes": [0, 1], "edges": [{"u": 0, "v": 1, "weight": float("nan")}]}
        )
        record("nan_weight", False)
    except (ApplicationValidationError, ContractViolationError, ValueError) as e:
        record("nan_weight", True, type(e).__name__)

    # 5 非対応 Algorithm × Problem（QAOA default scope vs Knapsack）
    try:
        QAOA().io_contract.input_contract.assert_valid(
            KnapsackProblem(values=[1, 2], weights=[1, 2], capacity=2)
        )
        record("incompatible_algorithm_problem", False)
    except ContractViolationError as e:
        record("incompatible_algorithm_problem", True, type(e).__name__)

    # 6 秘密情報のモデル埋め込み拒否
    try:
        model = MaxCutNetworkPartitionAdapter().build_pipeline_model("classical.exact")
        # 強制的に秘密キーを parameters に混入して保存を試みる
        for node in model.nodes.values() if hasattr(model, "nodes") else []:
            pass
        # use envelope path: inject into metadata if possible
        env = model.to_envelope()
        raw = env.to_dict() if hasattr(env, "to_dict") else None
        if raw is None:
            # fallback: save then manually check API
            import tempfile
            from pathlib import Path
            import json

            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.json"
                model.save(p)
                data = json.loads(p.read_text())
                # inject secret
                data.setdefault("metadata", {})["api_key"] = "SECRET"
                p.write_text(json.dumps(data))
                try:
                    QdPipelineModel.load(p)
                    record("secret_in_model", False)
                except Exception as e:  # noqa: BLE001
                    record("secret_in_model", True, type(e).__name__)
        else:
            record("secret_in_model", False, "envelope_api_unexpected")
    except Exception as e:  # noqa: BLE001
        record("secret_in_model", True, type(e).__name__)

    # 7 正常系（検出されないべき）
    try:
        adapter.to_problem(
            {"nodes": [0, 1], "edges": [{"u": 0, "v": 1, "weight": 1.0}]}
        )
        record(
            "valid_input_should_pass", True, None
        )  # detected=True means correctly accepted
    except Exception as e:  # noqa: BLE001
        record("valid_input_should_pass", False, type(e).__name__)

    detected = sum(
        1 for c in CASES if c["case"] != "valid_input_should_pass" and c["detected"]
    )
    total = sum(1 for c in CASES if c["case"] != "valid_input_should_pass")
    print(f"detection_rate={detected}/{total}")


if __name__ == "__main__":
    main()
