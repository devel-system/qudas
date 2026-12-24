# Bounded Compilation / Resource Reliability（v0.3.25 / v0.3.26）

## 目的

大規模 Oracle を無制限に decompose せず、**実測・厳密導出・証明済み境界・推定・未計測**を区別して
資源を扱う。ResourceBudget で実行前に安全に拒否する。

## 区別（v0.3.26）

| 状態 | 意味 |
|------|------|
| measured | 実際に展開した回路から測定 |
| derived_exact | 数学的に厳密（atomic gate コスト等） |
| proven_upper_bound | 分解規則に基づく証明済み上界 |
| proven_lower_bound | 証明済み下界（展開済みゲート数等） |
| estimated | ゲート分解ヒューリスティックによる点推定（保証なし） |
| upper_bound | 保守的ヒューリスティック上界（厳密証明ではない） |
| not_available | 未計測（0 埋めしない） |
| unsupported | SDK が対応しない（例: PennyLane compiled） |

## Bounded Decomposition

- 既定安全閾値: logical gates ≤ 400、qubits ≤ 40（`decompose_max_*` で上書き可）
- 命令単位キャッシュ展開 + 上限超過時は partial / skipped
- キャッシュキー: gate name / qubits / ctrl / params / ctrl_state / **reps** / **rule_version** / **definition fingerprint**
- partial/skipped 時の `oracle_decomposed_gate_count` は **必ず None**
- 見積・上界・下限は別キー（`*_estimated` / `*_upper_bound` / `*_lower_bound`）
- `*_upper_bound_kind` / `*_lower_bound_kind`: `proven` | `heuristic` | `unknown`

### 実行時制限の保証範囲

| 制限 | 保証 |
|------|------|
| max logical gates / qubits | Python 側で事前スキップ（保証） |
| max decomposed gates | 命令単位で監視・partial/skip（保証） |
| max time | Python 側ポーリング（命令境界でのみ中断） |
| max memory | **ソフト RSS ポーリングのみ**。外部 SDK のネイティブ処理は強制中断できない |

HLS（`sdk_hls`）経路も logical / qubits / upper-bound 事前スキップを適用する。
ネイティブ `decompose` 自体の強制プリエンプトは保証しない。

## ResourceBudget（追加）

- `require_verified_resources`: measured / proven_upper でなければ拒否（`ResourceUnverified`）
- `reject_unknown_resources`: 未計測を予算内とみなさない
- `allow_partial_decompose` / `decompose_max_logical_gates` / `decompose_max_qubits` /
  `decompose_max_time_s` / `decompose_max_memory_bytes`

ヒューリスティック上界が `max_decomposed_gates` を超える場合は展開前に拒否する。
これは **超過の数学的証明ではなく** `resource_unverified` としての安全側拒否である。

証明済み上界 U≤B のみが「予算内であることの証明」になる。

## Cross-SDK

- Qiskit: logical / decomposed / compiled（transpile）を段階区別
- PennyLane: compiled は `unsupported`（擬似実装しない）; bounded decompose は未適用
- 数値差だけでは意味保存エラーとしない
