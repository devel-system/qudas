"""Direct SDK 相当: MaxCut を「encode→solve→decode」手動フローで実装。

Qudas Pipeline / Contract / Model Exchange なし。
保存は自前 JSON（任意コード復元の安全機構なし）。
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import dimod

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import MAXCUT_APP_INPUT, MAXCUT_EDGES, maxcut_qubo_dict  # noqa: E402


def validate_app_input(app_input: dict) -> None:
    if not isinstance(app_input, dict):
        raise TypeError("app_input must be dict")
    nodes = app_input["nodes"]
    if len(nodes) != len(set(nodes)):
        raise ValueError("duplicate nodes")
    node_set = set(nodes)
    for e in app_input["edges"]:
        u, v = e["u"], e["v"]
        if u not in node_set or v not in node_set:
            raise ValueError("unknown node in edge")
        if u == v:
            raise ValueError("self-loop")
        if e["weight"] != e["weight"]:
            raise ValueError("NaN weight")


def to_problem_qubo(app_input: dict):
    # 業務入力 → QUBO（手書き変換）
    return maxcut_qubo_dict()


def solve_dimod(qubo):
    bqm = dimod.BinaryQuadraticModel.from_qubo(qubo)
    sample = dimod.ExactSolver().sample(bqm).first
    return {int(k): int(v) for k, v in sample.sample.items()}, float(sample.energy)


def from_result(assignment, app_input):
    cut = 0.0
    for e in app_input["edges"]:
        u, v, w = e["u"], e["v"], e["weight"]
        if assignment[u] != assignment[v]:
            cut += w
    g0 = [n for n, b in assignment.items() if b == 0]
    g1 = [n for n, b in assignment.items() if b == 1]
    return {"cut_value": cut, "groups": {"0": g0, "1": g1}, "assignment": assignment}


def main() -> None:
    print("style=direct-manual-pipeline-maxcut")
    app_input = MAXCUT_APP_INPUT
    validate_app_input(app_input)
    qubo = to_problem_qubo(app_input)
    assignment, energy = solve_dimod(qubo)
    out = from_result(assignment, app_input)
    print("cut_value:", out["cut_value"], "energy:", energy)

    # 自前保存（安全機構なし: 任意 dict をそのまま書くだけ）
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "manual_pipeline.json"
        payload = {
            "steps": ["validate", "to_qubo", "dimod_exact", "from_result"],
            "app_input": app_input,
            "last_output": out,
        }
        path.write_text(json.dumps(payload, indent=2))
        loaded = json.loads(path.read_text())
        print("reloaded_cut:", loaded["last_output"]["cut_value"])
        print("note=no_contract_validation_no_registry_no_reproducibility_api")


if __name__ == "__main__":
    main()
