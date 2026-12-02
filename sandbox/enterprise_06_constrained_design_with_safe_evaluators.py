"""【企業価値 6】制約付き二値設計最適化を、安全に保存・共有できる形で運用する（FMQA Application, v0.3.11）。

背景（他者との比較で効く点）
----------------------------
設計探索（モジュール選定・部品構成・特徴量選択）の現場では、
  - 業務制約（同時採用数の上限・相互排他・含意・線形制約）を目的関数へ手書きでペナルティ化し、
    「制約を本当に満たしているか」を最終結果で再確認しない
  - 評価関数が任意の Python Callable のため、設定ファイルへ保存できず、
    保存しようとして ``pickle`` / ``eval`` / ``exec`` で持ち運ぶと、受け取った側で任意コードが実行される
  - 最適化結果が全探索の最適解と一致するかを検証する手段がない
という問題が起きがちです。

Qudas の ``BinaryDesignOptimization`` は
  - 制約を宣言的に受け取り、結果に ``constraint_report``（個別チェックの一覧）を残す
  - 評価関数を (a) 宣言的 ``evaluator_spec``、(b) 登録済み ``evaluator_id``、(c) 実行時のみの Callable に区分し、
    (c) の JSON 保存と未知の ``kind`` を拒否する
  - 小規模では全探索の最適値を ``classical_baseline_comparison`` に併記する
ので、「制約の独立再検査」「保存可能性の境界」「最適解との照合」を同じ結果から確認できます。

このスクリプトが示すこと
  A. 8 変数・制約 3 種の設計問題 8 インスタンスを FMQA で解き、結果を **スクリプト側が独立に** 制約再検査し、
     全探索の最適値との差（ギャップ）を明示する。制約充足は全件で確認できるが、評価約 18% の予算では
     最適解への一致は一部にとどまる（FMQA の最適性は保証されないことを、全探索照合が可視化する）
  B. 宣言的 spec は JSON 保存 → 読込 → 再現性検査まで通る。任意 Callable と未知 kind は保存／構築が拒否される
  C. 登録済み評価関数 ID の一覧（セキュリティ上、コードではなく ID だけを JSON に載せる）

注意: 人工的な設計問題・小規模（256 通り）での結果で、実問題での性能は主張しない。

実行: python sandbox/enterprise_06_constrained_design_with_safe_evaluators.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from qudas.algorithms import FMQA
from qudas.application.base import ApplicationValidationError
from qudas.application.fmqa_evaluators import list_blackbox_evaluators
from qudas.applications import BinaryDesignOptimization
from qudas.pipeline.model import QdPipelineModel

N_VARS = 8
N_INSTANCES = 8
MAX_ACTIVE = 4
TOL = 1e-9


def make_instance(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    names = [f"m{i}" for i in range(N_VARS)]
    costs = [round(float(c), 3) for c in rng.uniform(1.0, 4.0, N_VARS)]
    gains = [round(float(g), 3) for g in rng.uniform(1.0, 5.0, N_VARS)]
    pair = [int(v) for v in rng.choice(N_VARS, 2, replace=False)]
    imp = [int(v) for v in rng.choice(N_VARS, 2, replace=False)]
    return {
        "variables": names,
        "constraints": {
            "max_active": MAX_ACTIVE,
            "mutually_exclusive_pairs": [[names[pair[0]], names[pair[1]]]],
            "implication_pairs": [[names[imp[0]], names[imp[1]]]],
        },
        "evaluator_spec": {
            "kind": "engineering_design",
            "params": {
                "costs": costs,
                "gains": gains,
                "synergies": [[0, 1, 1.0]],
                "target_gain": 6.0,
                "shortfall_penalty": 20.0,
            },
        },
    }


def independent_constraint_check(inst: Dict[str, Any], active: List[str]) -> bool:
    """Qudas の constraint_report を使わず、制約をスクリプト側で再評価する。"""
    c = inst["constraints"]
    s = set(active)
    if len(s) > c["max_active"]:
        return False
    if any(a in s and b in s for a, b in c["mutually_exclusive_pairs"]):
        return False
    if any(a in s and b not in s for a, b in c["implication_pairs"]):
        return False
    return True


def part_a() -> bool:
    print("=== A. 制約付き設計: FMQA × 独立再検査 × 全探索照合 ===")
    alg = FMQA(
        latent_dim=3, initial_samples=10, max_iterations=40, patience=100,
        sampler="simulated_annealing", num_reads=50, seed=3,
    )
    hits, feasible_own, feasible_indep, evals, gaps = 0, 0, 0, [], []
    print(f"  {'inst':>4} {'active':<22} {'fmqa':>8} {'exact':>8} {'一致':>4} {'自己申告':>8} {'独立再検査':>10} {'評価回数':>8}")
    for seed in range(N_INSTANCES):
        inst = make_instance(seed)
        out = BinaryDesignOptimization(constraint_penalty=50.0, sense="minimize", **inst).solve(alg)
        exact = out["classical_baseline_comparison"]["best_objective"]
        hit = abs(out["objective_value"] - exact) < TOL
        own = bool(out["constraints_satisfied"])
        indep = independent_constraint_check(inst, out["active_variables"])
        hits += hit
        feasible_own += own
        feasible_indep += indep
        evals.append(out["num_evaluations"])
        gaps.append(out["objective_value"] - exact)
        print(
            f"  {seed:>4} {str(out['active_variables']):<22} {out['objective_value']:>8.3f} {exact:>8.3f} "
            f"{'✓' if hit else '✗':>4} {'✓' if own else '✗':>8} {'✓' if indep else '✗':>10} {out['num_evaluations']:>8}"
        )
    print(f"\n  全探索と一致（最適到達）{hits}/{N_INSTANCES}, 制約充足（自己申告）{feasible_own}/{N_INSTANCES}, "
          f"制約充足（独立再検査）{feasible_indep}/{N_INSTANCES}, 平均評価回数 {np.mean(evals):.1f} / {2 ** N_VARS}")
    print(f"  最適値とのギャップ: 平均 {np.mean(gaps):.3f}, 最大 {np.max(gaps):.3f}"
          "（FMQA は最適性を保証しない。ギャップが見えること自体が全探索照合の価値）")
    ok = feasible_indep == N_INSTANCES and feasible_own == feasible_indep
    print(f"    [{'PASS' if ok else 'FAIL'}] 全インスタンスで独立再検査も制約充足、かつ自己申告と一致")
    return ok


def part_b() -> bool:
    print("\n=== B. 評価関数の保存境界（任意コード実行の防止）===")
    inst = make_instance(0)
    alg = FMQA(latent_dim=2, initial_samples=6, max_iterations=4, sampler="dimod_exact", seed=7)
    ok_all = True

    # B1. 宣言的 spec: 保存 → 読込 → 再現性
    app = BinaryDesignOptimization(**inst)
    model = app.build_pipeline_model(alg)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "design.model.json"
        model.save(path)
        text = path.read_text(encoding="utf-8")
        loaded = QdPipelineModel.load(path)
        rep = loaded.verify_reproducibility(app.app_input, trials=2)
    contains_code = any(tok in text for tok in ("lambda", "pickle", "__import__"))
    print(f"  B1 宣言的 spec: 保存 OK, JSON にコード断片 {'あり' if contains_code else 'なし'}, "
          f"再現性={rep['reproducibility']}, reproduced={rep['reproduced']}")
    ok_all &= (not contains_code) and bool(rep["reproduced"])

    # B2. 任意 Callable は実行できるが、JSON 化できない
    app_rt = BinaryDesignOptimization(variables=["v0", "v1", "v2"], evaluator=lambda b: float(b[0] - 2 * b[1] + b[2]))
    out_rt = app_rt.solve(alg)
    try:
        app_rt.build_pipeline_model(alg)
        blocked = False
    except ApplicationValidationError:
        blocked = True
    print(f"  B2 実行時 Callable: メモリ内の実行 OK (design={out_rt['best_design']}), JSON 化の拒否={blocked}")
    ok_all &= blocked and out_rt["evaluator_provenance"]["serializable"] is False

    # B3. 未知の spec kind（eval / pickle など）は構築時に拒否
    rejected = {}
    for kind in ("eval", "pickle"):
        try:
            BinaryDesignOptimization(variables=["a", "b"], evaluator_spec={"kind": kind, "params": {}}).build_pipeline_model(alg)
            rejected[kind] = False
        except ApplicationValidationError:
            rejected[kind] = True
    print(f"  B3 未知 kind の拒否: {rejected}")
    ok_all &= all(rejected.values())

    print(f"    [{'PASS' if ok_all else 'FAIL'}] 宣言的 spec のみが保存・再現でき、コード由来の評価関数は拒否される")
    return ok_all


def part_c() -> bool:
    print("\n=== C. 登録済み評価関数 ID（コードではなく ID だけを共有）===")
    ids = list_blackbox_evaluators()
    print(f"  登録済み ID: {ids}")
    ok = len(ids) > 0
    print(f"    [{'PASS' if ok else 'FAIL'}] 登録済み評価関数が 1 つ以上ある")
    return ok


def main() -> None:
    results = [part_a(), part_b(), part_c()]
    print("\n注意: 人工的な設計問題・256 通りの小規模での結果。実問題での性能や量子優位は主張しない。")
    if not all(results):
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
