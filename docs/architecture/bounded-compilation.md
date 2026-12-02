# Bounded Compilation / Resource Reliability（v0.3.25）

## 目的

大規模 Oracle を無制限に decompose せず、**実測・推定・上界・未計測**を区別して
資源を扱う。ResourceBudget で実行前に安全に拒否する。

## 区別

| 状態 | 意味 |
|------|------|
| measured | 実際に展開した回路から測定 |
| estimated | ゲート分解ヒューリスティックによる点推定（保証なし） |
| upper_bound | 保守的ヒューリスティック上界（厳密証明ではない場合あり） |
| not_available | 未計測（0 埋めしない） |
| unsupported | SDK が対応しない（例: PennyLane compiled） |

## Bounded Decomposition

- 既定安全閾値: logical gates ≤ 400、qubits ≤ 40（`decompose_max_*` で上書き可）
- 命令単位キャッシュ展開 + 上限超過時は partial / skipped
- partial/skipped 時の `oracle_decomposed_gate_count` は **必ず None**
- 見積・上界・下限は別キー（`*_estimated` / `*_upper_bound` / `*_lower_bound`）

## ResourceBudget（追加）

- `require_verified_resources`: measured でなければ拒否
- `reject_unknown_resources`: 未計測を予算内とみなさない
- `allow_partial_decompose` / `decompose_max_logical_gates` / `decompose_max_qubits` /
  `decompose_max_time_s` / `decompose_max_memory_bytes`

上界が確定的に `max_decomposed_gates` を超える場合は展開前に拒否する。

## Cross-SDK

- Qiskit: logical / decomposed / compiled（transpile）を段階区別
- PennyLane: compiled は `unsupported`（擬似実装しない）
- 数値差だけでは意味保存エラーとしない
