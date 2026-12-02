# Qudas v0.3.28 利用価値・構想整合 総合評価（要約）

- 評価ブランチ: `analysis/v03-value-and-architecture-evaluation`（起点 `dc90b67` / VERSION `0.3.28`）
- 比較基準（実在）: Tag `v0.2.6`、Commit `ca88c03`（0.3.0）、`72c2ac8`（0.3.6）、`dc90b67`（0.3.28）
- 注: **v0.3.x の Git Tag は存在しない**（VERSION 更新コミットで比較）

## 最重要結論（3点）

1. **業務入力→検証→Algorithm切替→Application出力→Pipeline保存復元**が、MaxCut で実コードとして成立した（`code/qudas-v0328/a_maxcut.py`, `b_pipeline.py`）。
2. **SDK切替の利用者差分は Qudas で約1行（`backend=`）**、Direct では Qiskit/PennyLane 別実装で変更行≈55・実装合計 LOC 99→39（約61%削減）。ただし同一 seed でもショット最適化結果が一致しない場合がある（本実験: 5.0 vs 2.5）。
3. **単純な Exact ソルバ一発実行では Direct dimod が同程度か短い**（User LOC 44 vs 44、時間中央値 0.14ms vs App経路 0.53ms）。Qudas の価値は最小実行ではなく、Contract・再利用・交換・正規化にある。

## 数値で実証できた改善

| 指標 | 値 | 条件 |
|------|----|------|
| App相当機能の LOC 削減 | **31.2%** | Direct manual pipeline 64 → Qudas App 44 |
| SDK切替コード量 | Direct 変更≈55行 / Qudas ≈1行 | QAOA Qiskit↔PennyLane |
| 検証検出 | **6/6** | 不正型・自己ループ・未知頂点・NaN・非互換Algorithm・秘密混入 |
| Pipeline 再現性 | **exact** | MaxCut DimodExact、`verify_reproducibility` |
| Exact 経路オーバーヘッド | 約 **3–4×**（絶対値は sub-ms） | direct 0.14ms vs app 0.53ms |

## 依然として弱い点

- 最小 Algorithm 実行だけなら Direct SDK の方が単純・同等以上に短い。
- QAOA の SDK 間で有限ショット最適化結果が一致しない（移植容易 ≠ 数値一致保証）。
- `algorithm_id` が PennyLane 実行でも `qaoa.qiskit` のまま残るなど、メタデータ粒度の粗さ。
- 開発工数・ROI（人時）は **未実測**。
- Gate↔Annealing 直接変換は UNSUPPORTED（設計どおりだが構想の「相互運用」の一部は未達）。
- 内部実装規模は v0.2.6 の約 3.9k LOC → v0.3.28 約 44.8k LOC と肥大。利用者価値と保守コストは分離して見る必要あり。

## 最終判定（要約）

| 判定 | 結果 |
|------|------|
| A. 初期比の使いやすさ | **大きく改善**（特に Application/Pipeline/検証）。最小QUBO実行は改善幅小 |
| B. Direct SDK 比の優位 | **多SDK・多App・保存交換・検証**で優位。単一SDK単純実行では劣位〜同等 |
| C. 不利な場面 | 単発 Exact、単一SDK実験ノート、学習コストを払えない小規模スクリプト |
| D. 3階層I/O構想 | **条件付き達成**（中核は成立、相互運用・指標の一部は条件付き） |
| E. 企業価値 | **技術的基盤は実証、人時ROIは未実証**。v0.4はDX簡素化と数値再現契約を優先 |
