"""【企業価値 4】Catalog 上の全業務アプリ × 対応アルゴリズムを、アプリ固有コードなしで一括運用する（v0.3.15）。

背景（他者との比較で効く点）
----------------------------
最適化・量子の SDK は「アルゴリズムの実装」が中心で、
  - 業務アプリ（配送・案件選択・リスク推定・クラスタリング・基底状態…）ごとに
    入出力形式・実行方法・保存方法が別々
  - アプリ × アルゴリズムの対応表は README やブログにあり、コードから機械的に引けない
  - Classical / Annealing / Gate（QAOA・VQE・QAE・Quantum Kernel）を同じ運用手順で
    扱う共通の層がない
ため、アプリが増えるたびに、実行・検証・保存・引き継ぎのコードが増えます。

Qudas v0.3.11 では ``catalog()`` が「どのアプリがどのアルゴリズムで動くか」を機械可読で返し、
全 Application Adapter が同一の 3 操作を提供します。
    adapter.execute(app_input, algorithm)           # 業務入力 → 業務出力
    adapter.build_pipeline_model(algorithm)         # 3 階層モデル（JSON 化可能）
    QdPipelineModel.load(path).run(app_input)       # 別環境での再実行
このスクリプトの本体ループには、アプリ固有の分岐が一つもありません（入力データと見出し指標だけ表で渡す）。

このスクリプトが示すこと
  1. ``catalog()`` から全アプリ × 対応アルゴリズムの組合せを自動列挙（依存が無い組合せは自動除外）
  2. 全組合せで execute → モデル検証（構造・Contract・環境互換）→ JSON 保存 → 読込 → 再実行
  3. 決定的アルゴリズムは、保存前後で見出し指標が一致
  4. カタログに載っているのに本サンプルが入力を持たないアプリがあれば失敗扱い（カタログとの乖離検知）
  5. 組合せごとのデプロイ・マニフェスト（モデルファイル・依存・環境）を JSON で出力

実行: python sandbox/enterprise_04_catalog_driven_portfolio.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from qudas import QdPipelineModel, __version__
from qudas.api import catalog
from qudas.application import get_application_adapter
import numpy as np

from qudas.applications import (
    BinaryDesignOptimization,
    BooleanFeasibilitySearch,
    FeatureSelection,
    ProbabilityEstimation,
    QuantumKernelClassification,
    QuantumKernelClustering,
    VQEGroundState,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "enterprise_04"

# 決定的（同一入力で同一出力）とみなせるアルゴリズム。保存前後の一致検査に使う。
DETERMINISTIC = {"classical.exact", "annealing.dimod_exact"}

IMPORT_NAME = {"dwave-neal": "neal", "qiskit-aer": "qiskit_aer", "PuLP": "pulp", "scikit-learn": "sklearn"}


# ---------------------------------------------------------------------
# 業務データ（アプリごとの入力）と見出し指標の取り出し方だけがアプリ固有
# ---------------------------------------------------------------------
def _feature_selection_input() -> Dict[str, Any]:
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(20, 4))
    y = 1.5 * X[:, 0] - 0.8 * X[:, 2] + 0.05 * rng.normal(size=20)
    # 評価関数は「登録済み ID」で指定（任意 Callable は JSON 保存できないため）
    return FeatureSelection(
        features=X, targets=y, constraints={"max_features": 2}, evaluator_id="qudas.fs.ridge_mse"
    ).app_input


def build_app_inputs() -> Dict[str, Tuple[Dict[str, Any], Callable[[Dict[str, Any]], Any]]]:
    return {
        "maxcut.network_partition": (
            {
                "nodes": ["core", "A", "B", "C", "D", "E"],
                "edges": [
                    {"u": "core", "v": "A", "weight": 3.0},
                    {"u": "core", "v": "B", "weight": 2.0},
                    {"u": "A", "v": "C", "weight": 2.0},
                    {"u": "B", "v": "C", "weight": 3.0},
                    {"u": "C", "v": "D", "weight": 4.0},
                    {"u": "D", "v": "E", "weight": 1.0},
                    {"u": "E", "v": "core", "weight": 2.0},
                ],
            },
            lambda o: o["cut_value"],
        ),
        "knapsack.resource_allocation": (
            {
                "items": [
                    {"name": "AI-PoC", "value": 10, "weight": 5},
                    {"name": "Cloud", "value": 7, "weight": 4},
                    {"name": "Audit", "value": 6, "weight": 3},
                    {"name": "Catalog", "value": 4, "weight": 2},
                ],
                "capacity": 9,
            },
            lambda o: o["total_value"],
        ),
        "tsp.route_optimization": (
            {
                "cities": [
                    {"name": "HQ", "x": 0, "y": 0},
                    {"name": "A", "x": 4, "y": 0},
                    {"name": "B", "x": 4, "y": 3},
                    {"name": "C", "x": 0, "y": 3},
                ],
                "constraints": {"start_city": "HQ"},
            },
            lambda o: round(o["total_distance"], 6),
        ),
        "probability.risk_estimation": (
            ProbabilityEstimation(
                domain="stockout_probability",
                outcomes=[
                    {"label": "low", "probability": 0.5, "is_event": False},
                    {"label": "mid", "probability": 0.3, "is_event": False},
                    {"label": "high", "probability": 0.2, "is_event": True},
                ],
            ).app_input,
            lambda o: round(o["estimated_probability"], 3),
        ),
        "clustering.quantum_kernel": (
            QuantumKernelClustering(
                features=[[0.1, 0.2], [0.2, 0.1], [5.0, 5.1], [5.1, 4.9]],
                sample_ids=["a", "b", "c", "d"],
                n_clusters=2,
                clustering_method="spectral",
                random_state=0,
            ).app_input,
            lambda o: o["cluster_labels"],
        ),
        "classification.quantum_kernel": (
            QuantumKernelClassification(
                X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]],
                y_train=[0, 0, 1, 1],
                X_test=[[0.15, 0.18], [2.5, 2.45]],
                y_test=[0, 1],
            ).app_input,
            lambda o: o["predicted_labels"],
        ),
        "fmqa.feature_selection": (_feature_selection_input(), lambda o: o["selected_features"]),
        "fmqa.design_optimization": (
            BinaryDesignOptimization(
                variables=["a", "b", "c", "d"],
                constraints={"max_active": 2},
                evaluator_spec={
                    "kind": "engineering_design",
                    "params": {
                        "costs": [1.0, 2.0, 1.5, 3.0],
                        "gains": [2.0, 3.0, 2.4, 3.8],
                        "synergies": [[0, 2, 1.5]],
                        "target_gain": 4.5,
                        "shortfall_penalty": 20.0,
                    },
                },
            ).app_input,
            lambda o: o["active_variables"],
        ),
        "vqe.ground_state": (
            VQEGroundState(pauli_terms={"Z": 0.5, "X": 0.5}, system_name="1q").app_input,
            lambda o: round(o["estimated_ground_energy"], 4),
        ),
        "search.boolean_feasibility": (
            BooleanFeasibilitySearch(
                num_variables=3,
                oracle_spec={"kind": "truth_table", "marked_states": [5]},
                name="catalog_marked5",
            ).app_input,
            lambda o: (bool(o["found"]), o.get("assignment")),
        ),
    }


def deps_available(deps: List[str]) -> bool:
    return all(importlib.util.find_spec(IMPORT_NAME.get(d, d.replace("-", "_"))) is not None for d in deps)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    alg_deps = {a["algorithm_id"]: a["required_dependencies"] for a in cat["algorithm_catalog"]}
    apps = {a["adapter_id"]: a for a in cat["application_catalog"]}
    inputs = build_app_inputs()

    print(f"カタログ: アルゴリズム {len(alg_deps)} 種 / アプリ {len(apps)} 種 / 指標 {len(cat['metrics'])} 種")
    missing = sorted(set(apps) - set(inputs))
    print(f"カタログにあるが本サンプルに入力が無いアプリ: {missing or 'なし'}")

    manifest: List[Dict[str, Any]] = []
    rows: List[Tuple[str, str, bool, str]] = []
    failures: List[str] = []

    for app_id, (app_input, headline) in inputs.items():
        adapter = get_application_adapter(app_id)
        for alg_id in apps[app_id]["supported_algorithms"]:
            if not deps_available(alg_deps.get(alg_id, [])):
                rows.append((app_id, alg_id, False, "skip (依存パッケージ未導入)"))
                continue
            try:
                # --- 全アプリ共通の 3 操作 ---------------------------------
                out = adapter.execute(app_input, alg_id)
                model = adapter.build_pipeline_model(alg_id)
                errs = model.validate()
                compat = model.check_environment_compatibility()
                path = OUT_DIR / f"{app_id.replace('.', '_')}__{alg_id.replace('.', '_')}.model.json"
                model.save(path)
                reloaded = QdPipelineModel.load(path)
                rerun = reloaded.run(app_input)
                rerun_out = rerun["decode"] if isinstance(rerun, dict) and "decode" in rerun else rerun
                # ---------------------------------------------------------
                ok = (not errs) and compat["compatible"]
                detail = f"head={headline(out)}"
                if alg_id in DETERMINISTIC:
                    same = headline(out) == headline(rerun_out)
                    ok = ok and same
                    detail += f" 保存前後一致={same}"
                rows.append((app_id, alg_id, ok, detail))
                manifest.append(
                    {
                        "application": app_id,
                        "algorithm": alg_id,
                        "model_file": path.name,
                        "dependencies": model.dependencies,
                        "qudas_version": model.execution_requirements.get("qudas_version"),
                        "python": model.execution_requirements.get("saved_with_python"),
                        "environment_compatible": compat["compatible"],
                    }
                )
                if not ok:
                    failures.append(f"{app_id} x {alg_id}")
            except Exception as exc:  # noqa: BLE001
                rows.append((app_id, alg_id, False, f"ERROR {type(exc).__name__}: {str(exc)[:80]}"))
                failures.append(f"{app_id} x {alg_id}")

    print(f"\n  {'application':<30} {'algorithm':<30} {'OK':<4} 詳細")
    for app_id, alg_id, ok, detail in rows:
        print(f"  {app_id:<30} {alg_id:<30} {'✓' if ok else '✗':<4} {detail}")

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"qudas_version": __version__, "python": sys.version.split()[0], "entries": manifest},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    n_ok = sum(1 for r in rows if r[2])
    print(f"\n組合せ {len(rows)} 件中 成功 {n_ok} 件 / マニフェスト -> {manifest_path.relative_to(OUT_DIR.parent.parent)}")
    if failures or missing:
        raise SystemExit("FAILED: " + "; ".join(failures + [f"input missing: {m}" for m in missing]))


if __name__ == "__main__":
    main()
