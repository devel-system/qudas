"""【企業価値 3】計算を「監査・引き継ぎ可能な成果物」として JSON で渡し、別環境で安全に再実行する。

背景（他者との比較で効く点）
----------------------------
- scikit-learn / 多くのワークフロー: 保存は pickle / joblib 寄り（任意コード実行リスク、環境依存）
- 量子 SDK の回路・モデルオブジェクト: ベンダー固有で、業務データ→解→業務出力までを含まない
- 「別チーム・別環境で同じ結果になるか」は実行してみるまで分からず、
  「再現できなかった」のか「環境が違って実行すべきでなかった」のかも区別されない

Qudas の ``QdPipelineModel`` は
  * 業務入力 → 問題 → アルゴリズム → 業務出力 の 3 階層を **JSON 仕様**として保存（任意コードを保存しない）
  * 秘密情報（api_key / token 等）の保存・出力を **拒否**
  * ``check_environment_compatibility()`` で **環境の不一致** を実行前に検出（結果再現性とは別判定）
  * ``verify_reproducibility()`` で結果を ``exact / numerical / statistical / unreproducible / unverified`` に分類
を提供します。「再現した」と言える強さを正直に区別するのが特徴です。

このスクリプトが示すこと
  1. 3 階層モデルの保存 → 別プロセス相当の読込 → **別の業務データ**で再実行
  2. 秘密情報の混入拒否
  3. 環境不一致（QPU 必須モデルを古典環境へ）を実行前に拒否（"unverified"）
  4. 再現性の強さの区別: seed 固定=exact / seed なし確率的手法=statistical

実行: python sandbox/enterprise_03_auditable_model_handoff.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from qudas import QdPipelineModel
from qudas.algorithms import ClassicalExact, SimulatedAnnealing
from qudas.application import KnapsackResourceAllocationAdapter

OUT_DIR = Path(__file__).resolve().parent / "outputs"
CHECKS: List[Tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    CHECKS.append((name, bool(ok)))
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")


def _items(pairs):
    return [{"name": f"P{i}", "value": v, "weight": w} for i, (v, w) in enumerate(pairs)]


TEAM_A_INPUT = {
    "items": _items([(10, 5), (7, 4), (6, 3), (4, 2), (3, 2), (8, 4), (5, 3)]),
    "capacity": 12,
}
TEAM_B_INPUT = {  # 引き継ぎ先チームの別データ（同じモデルを再利用する）
    "items": _items([(9, 6), (8, 5), (5, 2), (4, 3)]),
    "capacity": 8,
}


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    adapter = KnapsackResourceAllocationAdapter()

    # ------------------------------------------------------------------
    print("=== 1. 3 階層モデルの保存 → 読込 → 別データで再実行 ===")
    model = adapter.build_pipeline_model(ClassicalExact(), name="project_selection_v1")
    check("モデル構造検証 validate() が空", model.validate() == [])
    check("I/O Contract 検証が valid", model.validate_contracts().valid)

    path = OUT_DIR / "enterprise_03_project_selection.model.json"
    model.save(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    print(f"  保存先: {path.name} ({path.stat().st_size:,} bytes)")
    print(f"  top-level keys: {list(saved.keys())}")
    req = model.execution_requirements
    print(f"  記録された実行要件: qudas={req['qudas_version']} python={req['saved_with_python']}")
    print(f"  記録された依存バージョン: {dict(list(req['dependency_versions'].items())[:4])} ...")

    reloaded = QdPipelineModel.load(path)  # ← 引き継ぎ先（コードは受け取らない。JSON のみ）
    out_a = reloaded.run(TEAM_A_INPUT)
    out_b = reloaded.run(TEAM_B_INPUT)
    print(f"  チーム A データ: 選択={out_a['selected_items']} 価値={out_a['total_value']}")
    print(f"  チーム B データ: 選択={out_b['selected_items']} 価値={out_b['total_value']}")
    check("読込モデルが A/B 双方の業務データで実行可能・再評価一致",
          out_a["evaluation"]["objective_consistent"] and out_b["evaluation"]["objective_consistent"])

    # ------------------------------------------------------------------
    print("\n=== 2. 秘密情報の混入拒否 ===")
    leaky = QdPipelineModel.from_json(model.to_json())
    leaky.nodes[1].parameters["algorithm_params"] = {"api_key": "DO-NOT-STORE"}
    errs = leaky.validate()
    print(f"  validate(): {errs}")
    check("validate() が秘密フィールドを検出", any("secret" in e for e in errs))
    try:
        leaky.save(OUT_DIR / "should_not_exist.json")
        saved_leak = True
    except ValueError as exc:
        saved_leak = False
        print(f"  save(): 拒否 -> {exc}")
    check("save() が秘密フィールド付きモデルの書き出しを拒否", not saved_leak)
    check("拒否されたため秘密情報入りファイルは作られていない",
          not (OUT_DIR / "should_not_exist.json").exists())

    # ------------------------------------------------------------------
    print("\n=== 3. 環境不一致は『再現失敗』ではなく『実行すべきでない』として扱う ===")
    qpu_only = QdPipelineModel.from_json(model.to_json())
    qpu_only.backend_capabilities["requires_qpu"] = True  # 他環境で QPU 必須とされたモデルを想定
    compat = qpu_only.check_environment_compatibility()
    print(f"  compatible={compat['compatible']} missing_capabilities={compat['missing_capabilities']}")
    rep = qpu_only.verify_reproducibility(TEAM_A_INPUT)
    print(f"  verify_reproducibility -> {rep['reproducibility']} (reason={rep['reason']}, "
          f"trials_executed={rep['trials_executed']})")
    check("QPU 必須モデルは古典環境で実行前に非互換と判定", compat["compatible"] is False)
    check("非互換時は 1 回も実行せず 'unverified' を返す",
          rep["reproducibility"] == "unverified" and rep["trials_executed"] == 0)

    # ------------------------------------------------------------------
    print("\n=== 4. 再現性の『強さ』を区別する ===")
    ref = reloaded.run(TEAM_A_INPUT)
    exact_rep = reloaded.verify_reproducibility(TEAM_A_INPUT, reference_result=ref)
    print(f"  厳密解法 + 参照結果        : {exact_rep['reproducibility']}")

    # 乱数を絞った SA（1 read / 5 sweeps）で、seed あり/なしの差を見せる
    seeded = adapter.build_pipeline_model(SimulatedAnnealing(num_reads=1, num_sweeps=5, seed=5))
    seeded_rep = seeded.verify_reproducibility(TEAM_A_INPUT, trials=5)
    unseeded = adapter.build_pipeline_model(SimulatedAnnealing(num_reads=1, num_sweeps=5, seed=None))
    unseeded_rep = unseeded.verify_reproducibility(TEAM_A_INPUT, trials=5)
    vals_seeded = [round(r.problem_objective, 1) for r in seeded_rep["observed_results"]]
    vals_unseeded = [round(r.problem_objective, 1) for r in unseeded_rep["observed_results"]]
    print(f"  SA seed=5 (5 試行)         : {seeded_rep['reproducibility']:<12} 目的値={vals_seeded}")
    print(f"  SA seed なし (5 試行)      : {unseeded_rep['reproducibility']:<12} 目的値={vals_unseeded}")

    check("厳密解法は参照結果と exact 一致", exact_rep["reproducibility"] == "exact")
    check("seed 固定の SA は exact 再現", seeded_rep["reproducibility"] == "exact")
    check(
        "seed なしの確率的手法は exact を名乗らず統計的一致等に分類される",
        unseeded_rep["reproducibility"] in ("statistical", "numerical", "unreproducible"),
    )

    failed = [n for n, ok in CHECKS if not ok]
    print(f"\n検証 {len(CHECKS)} 件中 失敗 {len(failed)} 件")
    if failed:
        raise SystemExit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    main()
