# Qudas Developer Guide

このドキュメントでは Qudas の開発手順、テスト、ドキュメント生成、コードスタイルなど、コントリビューションに必要な情報をまとめています。

### ドキュメントの参照先（Source of Truth）

| 利用者向け | いちばん詳しい説明 |
|------------|--------------------|
| How-to / 導入 / 使う・使わない | **Sphinx**（`sphinx_docs/source/`、特に `guides/`） |
| API の短い呼び出し例 | **docstring Examples**（autodoc が表示） |
| 版付き長文・相互運用の詳細 | `docs/guides/`・`docs/architecture/`（履歴・詳細） |
| Optional SDK 版（Declared / Hazard / Verified） | 宣言レンジの正は `pyproject.toml`。方針は `docs/compatibility/optional-sdk-versions.md`、検証は `python-support-audit-*.md`（DEC-027） |
| 価値評価の数値・実験 | `docs/evaluation/`（根拠。利用者向けには要約のみ） |

導入の説明は評価と同じく「ハイブリッドアプリの開発・検証・移植・再利用」を正とし、
「短い量子一発実行」を目的にしない。v0.4 方針（再現 Contract・短い入り口の API 等）は
Sphinx `guides/roadmap_v04.rst` に「今後の方針」として短記し、未実装 API を現行 Examples の説明に使わない。
利用者向け文面では TARGET / CURRENT / Hub などの内部ラベルをそのまま出さない。

---

## 1. ドキュメント生成 (Sphinx)

```bash
pip install -e ".[dev]"
cd sphinx_docs
make clean && make html
# → build/html/index.html をブラウザで開く
```

公開用に `docs/latest/` へ反映する場合の例:

```bash
rm -rf docs/latest
cp -R sphinx_docs/build/html docs/latest
# 必要なら固定スナップショットも作成:
# rm -rf docs/v0.3.0 && cp -R sphinx_docs/build/html docs/v0.3.0
# docs/index.html の版リンクを更新（正式は 0.3.0）
```

### Public API の Examples（docstring）

Sphinx autodoc / Napoleon が拾うため、**使い方の短い例は docstring を優先**する。

- 形式: NumPy 風の ``Examples`` 節 + doctest（``>>>``）
- クラス概要に加え、重要メソッド（``execute`` / ``solve`` / ``save`` / ``load`` /
  ``verify_reproducibility`` / ``best`` / ``summary_table`` / ``evaluate_metrics`` /
  ``scaling_summary`` など）にも引数パターンを書く
- 優先対象: `qudas.api`、代表 Application / Algorithm、`QdPipelineModel`、
  `QdExperimentResult` / `QdComparisonResult` / Metrics、`QuData` /
  `QdAnnealingIR`、`qudas.exchange.check_conversion`
- Framework 実行スタック（Gate / Annealing Executor）と PennyLane IO は最小 1 例＋
  Algorithm の ``backend=`` への誘導で十分（全メソッドは対象外）
- コアだけで動く例を最優先。Gate / Annealing SDK が必要な例は ``# doctest: +SKIP``
- ガイド（`sphinx_docs/source/guides/`）は用途横断の物語用。各ガイドに **短い 1 見本と期待出力**
  を置き、詳細バリエーションは API docstring へ誘導する（二重の長文レシピは避ける）
- Application Output の例は ``"key" in out → True`` のような存在確認にせず、
  ``cut_value`` / ``selected_features`` / ``assignment`` など **実値** を示す
- Algorithm の例も ``status → 'ok'`` だけで止めず、``problem_objective`` /
  ``solution`` など Result の実値を示す
- Framework も入口に地図・変換一覧と期待出力を置き、Executor 例は counts /
  energy など実行結果まで示す（全 Input/IR メソッドは対象外）
- Pipeline も入口は **作成→実行**を主とし、3 階層の手組みは ``TypedPipeline``（または
  ``build_pipeline_model``）。``QdPipeline`` は context / results / ``to_model`` の機能面。
  Sphinx に Runtime / Typed Builder / Model の三分法（CURRENT）を短く書く。
  保存・``verify_reproducibility`` は第二幕。全 Step API・クラス統合は対象外（後者は v0.4 以降）
- Result / Metrics / 可視化は数値デモに加え、比較図を
  ``sphinx_docs/source/img/result_*.png`` に静的配置する（ビルド時描画はしない）。
  再生成: ``python scripts/generate_sphinx_result_figures.py``（``visualize(save_path=...)``）。
  入口図はコア＋利用可能な annealing extra で再現できる比較を優先
- Result / Metrics の Examples は ``is not None → True`` のような存在確認にせず、
  ``problem_objective`` / ``summary_table`` の実値を示す。``visualize`` は
  ``summary_table``（または単一 Result の目的値）と ``save_path`` での PNG 生成をセットで示す
  （コアだけで動く例は ``doctest: +SKIP`` にしない）

検証:

```bash
pytest tests/test_docstring_examples_tier1.py -q
```

Sphinx 表示確認（警告をエラー扱い）:

```bash
cd sphinx_docs && make clean && SPHINXOPTS="-W --keep-going" make html
```

---

## 2. テスト

開発用依存とオプション機能一式を入れたうえで実行してください。

```bash
pip install -e ".[dev,all]"
pytest
```

`all` extra は `amplify>=1.0,<1.7` を引きます。Amplify **1.7.2+** と Qiskit を同一プロセスでロードすると、ネイティブ segfault する既知問題があります（Qudas 非経由でも再現）。全件 pytest を同一プロセスで回すとその影響を受けうるため、疑いがある場合は Amplify 関連テストを別プロセスで実行してください。

```bash
# 例: Amplify 変換テストだけ独立プロセス
pytest tests/qudata/legacy/test_input.py::TestQuDataInput::test_from_amplify
pytest tests/test_annealing_output_amplify.py
```

### レイヤ

| レイヤ | 場所 | 備考 |
|--------|------|------|
| 正の契約（推奨） | `tests/qudata/test_qudata_*.py`、`tests/test_*.py` | facade / Executor / Pipeline |
| レガシー互換 | `tests/qudata/legacy/` | Deprecated `QuDataInput`/`Output`。`pytest -m legacy` |
| 手動スモーク | `examples/manual/` | pytest 対象外 |
| 公開サンプル | `examples/` | **実行デモの正**（地図は `examples/README.md`）。必読は Application 本線、網羅は `showcase/`。旧スタイルは `legacy/`。配布同梱 |
| 学習・説明 | Sphinx `sphinx_docs/source/guides/` | **使い方の正**。examples は同伴の実行物であり第三教程ではない |
| ローカル試行 | `scratch/`（gitignore） | 個人用のみ。コミットしない |
| E2E | `tests/e2e/` | Model 交換・ハイブリッド再実行・Problem 再利用など |

レガシーを除いて正経路だけ回す例:

```bash
pytest -m "not legacy"
```

### パッケージ検証（ローカル）

```bash
python -m build
# sdist / wheel に内部資料（例: .cursor/）や秘密情報が混入していないことを確認
python -c "import tarfile,zipfile,glob; \
sdist=glob.glob('dist/*.tar.gz')[0]; w=glob.glob('dist/*.whl')[0]; \
bad=lambda n: n.startswith('.cursor') or '/.cursor/' in n or n.endswith('.DS_Store'); \
print('sdist', [m for m in tarfile.open(sdist).getnames() if bad(m)]); \
z=zipfile.ZipFile(w); print('wheel', [n for n in z.namelist() if bad(n)])"
```

---

## 3. フォーマット / Lint

```bash
black .
flake8 .
```

- Black: `pyproject.toml` の `[tool.black]`（CI では `black --check .`）
- Flake8: `dev` extra に含まれます。リポジトリに専用設定ファイルは現時点でありません

CI（`.github/workflows/python-ci.yml`）では **pytest** と **black --check** を実行します。  
`pre-commit` 設定（`.pre-commit-config.yaml`）は現時点でリポジトリに含まれていません。導入する場合は別途追加してください。

公開 Push の前に、可能な限り上記をローカルで実行してください。

---

## 4. パッケージ更新

```bash
pip install -e ".[dev]" -U
```

---

## 5. 開発・公開運用

### 通常の次世代開発（ローカル完結）

次世代アーキテクチャ開発は原則ローカルで完結させます。

- 機能単位・修正単位でコミットを分割する
- 途中確認のための公開 Push / Public PR / Draft PR は行わない
- `main` への Merge、正式 Tag、PyPI 公開、GitHub Release は、公開内容とタイミングが承認された場合のみ
- GitHub Actions が必要な場合も、公開 Push 前にローカルで同等検証を行う

内部設計メモ・作業報告・未確定判断は公開リポジトリに含めません（ローカルの `.cursor/` 等で管理）。

### 公開リポジトリへの貢献（安定版）

安定版向けの公開貢献では、次の流れを推奨します。

1. 最新の公開ブランチを取得し、topic ブランチを切る（公開が承認された場合のみ）。
2. 実装・テストを行い `pytest` が通ることを確認。
3. `black .`（必要なら `flake8 .`）でスタイルを確認。
4. 承認後に Pull Request を作成し、レビューを受ける。
5. CI が Green になったらマージ。

コミットメッセージには、開発支援ツール由来の不要な Co-authored-by 等を付けないでください。Author / Committer は実際の開発・管理体制に従った正確な情報とします。

---

## ライセンス
このプロジェクトはApache-2.0ライセンスの下で提供されています。詳細は`LICENSE`ファイルを参照してください。

## 謝辞
本成果は、国立研究開発法人新エネルギー・産業技術総合開発機構 (ＮＥＤＯ) の助成事業として得られたものです。
