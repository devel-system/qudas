"""【研究価値 2】形式変換の「自己申告」を、変換器とは独立の全割当て列挙で監査する。

背景（他者との比較で効く点）
----------------------------
SDK 間の形式変換は、各ライブラリが「正しい」と自己申告するだけで、
第三者が検証できる共通の意味論テストがほとんどありません。
研究再現・ベンチマーク比較では「変換の途中でエネルギーが静かにズレていた」ことが
結論を左右します（特に定数項・変数順・近似変換）。

Qudas は変換の意味クラスを自己申告（ConversionReport）すると同時に、
``verify_annealing_equivalence()`` が **変換コードを一切使わずに** 全 2^n ビット割当てで
E_a(x) と E_b(x) を直接評価して比較します。これにより「自己申告 vs 独立検証」を
機械的に突き合わせる **監査（audit）** が可能になります。

このスクリプトが示すこと
  1. 全ての (source → target) 経路を総当たりし、自己申告と独立検証を突き合わせる
     （基準は常に元の QdAnnealingIR。定数項 offset=4.5 を含む乱数 QUBO）
  2. 負の対照実験（negative control）: 係数 1e-3 の摂動・offset 欠落・変数名の入れ替えを
     独立検証が確実に検出する（検証器が空振りしていないことの確認）
  3. 自己申告と独立検証が食い違う経路があれば、監査結果として一覧化する

【重要】本スクリプトは監査結果をそのまま報告します。食い違いが出た場合は
ライブラリ側の改善候補（Finding）であり、スクリプト側で隠蔽しません。

【履歴】v0.3.6 では「qubo 中間形式を経由すると定数項 offset が静かに失われる」食い違いを、
本監査が検出しました。v0.3.11 では解消済みで（食い違い 0 件）、本スクリプトは
同種の退行を検出する回帰監査として使えます（食い違いがあれば下の Finding ブロックが出力されます）。

実行: python sandbox/research_02_independent_semantic_audit.py
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Dict, List, Tuple

import dimod

from qudas import QdAnnealingIR
from qudas.exchange import check_conversion, safe_convert, verify_annealing_equivalence
from qudas.model.graph import ConversionError

FORMATS = ["annealing_ir", "dimod_bqm", "ising", "amplify", "pyqubo", "sympy"]
OFFSET = 4.5


def make_ground_truth(n: int = 6, seed: int = 7) -> QdAnnealingIR:
    rng = random.Random(seed)
    names = [f"v{i}" for i in range(n)]
    qubo: Dict[Tuple[str, str], float] = {}
    for i in range(n):
        qubo[(names[i], names[i])] = round(rng.uniform(-3, 3), 2)
        for j in range(i + 1, n):
            if rng.random() < 0.6:
                qubo[(names[i], names[j])] = round(rng.uniform(-3, 3), 2)
    return QdAnnealingIR(qubo, offset=OFFSET)


def main() -> None:
    truth = make_ground_truth()
    n_vars = len({k for pair in truth.qubo for k in pair})
    print(f"基準モデル: {n_vars} 変数, 係数 {len(truth.qubo)} 個, offset={OFFSET}（全 {2 ** n_vars} 割当てを列挙）")

    # 各形式の「基準と等価なはずの」オブジェクトを生成（annealing_ir から 1 ホップ）
    objs: Dict[str, Any] = {"annealing_ir": truth}
    for fmt in FORMATS[1:]:
        objs[fmt], _ = safe_convert(truth, "annealing_ir", fmt)

    # ------------------------------------------------------------------
    print("\n=== 1. 総当たり監査: 自己申告 vs 独立検証（基準=元 IR） ===")
    audit: List[Dict[str, Any]] = []
    for src, dst in itertools.permutations(FORMATS, 2):
        if not check_conversion(src, dst).success:
            audit.append({"src": src, "dst": dst, "outcome": "no_path"})
            continue
        try:
            out, rep = safe_convert(objs[src], src, dst)
        except ConversionError:
            audit.append({"src": src, "dst": dst, "outcome": "refused"})
            continue
        claim = rep.details.get("semantic_equivalence")
        claims_exact = rep.kind.value == "lossless" and claim in (None, "exact_energy")
        verdict = verify_annealing_equivalence(truth, "annealing_ir", out, dst)
        audit.append(
            {
                "src": src,
                "dst": dst,
                "outcome": "converted",
                "kind": rep.kind.value,
                "claims_exact": claims_exact,
                "verified": verdict.passed,
                "delta": verdict.details.get("constant_delta"),
                "path": " > ".join(rep.details.get("formats") or [src, dst]),
            }
        )

    converted = [a for a in audit if a["outcome"] == "converted"]
    agree_ok = [a for a in converted if a["claims_exact"] and a["verified"]]
    disagree = [a for a in converted if a["claims_exact"] and not a["verified"]]
    refused = [a for a in audit if a["outcome"] == "refused"]
    print(f"  経路数: {len(audit)}  変換実行: {len(converted)}  既定で拒否: {len(refused)}")
    print(f"  自己申告=厳密 かつ 独立検証=一致 : {len(agree_ok)}")
    print(f"  自己申告=厳密 だが 独立検証=不一致 : {len(disagree)}   ← 監査で検出された食い違い")

    if disagree:
        print("\n  【監査 Finding】自己申告と独立検証の食い違い一覧")
        print(f"    {'source':<13}-> {'target':<10} {'エネルギー差':>10}  経路")
        for a in disagree:
            print(f"    {a['src']:<13}-> {a['dst']:<10} {a['delta']:>10.3f}  {a['path']}")
        shared = {a["path"].split(" > ")[1] for a in disagree if len(a["path"].split(" > ")) > 2}
        if shared:
            print(f"    共通する中間形式: {sorted(shared)}"
                  "（定数項を持てない形式を経由すると offset が失われている可能性）")
        deltas = {round(a["delta"], 6) for a in disagree}
        print(f"    エネルギー差の種類: {sorted(deltas)}（基準 offset={OFFSET} と一致するか確認）")

    # ------------------------------------------------------------------
    print("\n=== 2. 負の対照実験: 検証器が実際に不正変換を検出できるか ===")
    controls: List[Tuple[str, bool]] = []

    bqm = objs["dimod_bqm"].copy()
    first_pair = next(iter(bqm.quadratic))
    bqm.add_quadratic(first_pair[0], first_pair[1], 1e-3)
    r = verify_annealing_equivalence(truth, "annealing_ir", bqm, "dimod_bqm")
    controls.append(("係数 1e-3 の摂動", not r.passed))

    bqm = objs["dimod_bqm"].copy()
    bqm.offset = 0.0
    r = verify_annealing_equivalence(truth, "annealing_ir", bqm, "dimod_bqm")
    controls.append(("定数項 offset の欠落", not r.passed))
    r_shift = verify_annealing_equivalence(
        truth, "annealing_ir", bqm, "dimod_bqm", allow_constant_shift=True
    )
    controls.append(("欠落は『定数シフト許容』なら等価（argmin 同一）と区別できる", r_shift.passed))

    base_qubo, base_offset = objs["dimod_bqm"].to_qubo()
    bqm = dimod.BinaryQuadraticModel.from_qubo(
        swap_variable_names(dict(base_qubo), "v0", "v1"), offset=base_offset
    )
    r = verify_annealing_equivalence(truth, "annealing_ir", bqm, "dimod_bqm")
    controls.append(("変数名 v0 <-> v1 の入れ替え", not r.passed))

    for name, detected in controls:
        print(f"    [{'検出' if detected else '見逃し'}] {name}")

    # ------------------------------------------------------------------
    print("\n=== まとめ ===")
    print(f"  負の対照 {sum(d for _, d in controls)}/{len(controls)} 件を検出")
    if disagree:
        via_qubo = [a for a in disagree if "qubo" in a["path"].split(" > ")[1:-1]]
        print(f"  食い違い {len(disagree)} 件のうち、素の QUBO（定数項を持てない形式）を"
              f"中間に経由する経路: {len(via_qubo)} 件")
        one_hop = [a for a in converted if len(a["path"].split(" > ")) == 2]
        print(f"  1 ホップ直接経路 {len(one_hop)} 件のうち独立検証で不一致: "
              f"{sum(1 for a in one_hop if not a['verified'])} 件")
    if not all(d for _, d in controls):
        raise SystemExit("FAILED: 検証器が負の対照を見逃した")


def swap_variable_names(qubo: Dict[Tuple[str, str], float], a: str, b: str) -> Dict[Tuple[str, str], float]:
    """QUBO の変数名 a と b を入れ替える（変数順取り違え事故の再現）。"""

    def sw(x: str) -> str:
        return b if x == a else (a if x == b else x)

    return {(sw(i), sw(j)): v for (i, j), v in qubo.items()}


if __name__ == "__main__":
    main()
