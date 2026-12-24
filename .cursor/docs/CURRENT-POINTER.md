# CURRENT 仕様の参照先（v0.3.28）

`.cursor/docs` 配下の v0.2.x 時代ドキュメントは **Historical** です。  
現行仕様の正は次の優先順位です。

1. `VERSION` / `pyproject.toml`
2. `docs/architecture/*.md`（io-contract, resource-contract, bounded-compilation, algorithm-application-sdk-matrix-v0327, structural-reversible-oracle 等）
3. `docs/compatibility/python-support-audit-v0328.md`
4. `docs/release/v03-release-readiness-review.md`
5. Sphinx `sphinx_docs/source/guides/`（**使い方・オンボーディングの正**）
6. `docs/guides/v0.3.27-user-guides.md`（現行の短い実行ガイド。ファイル名の版番号は追加時点の名残）
7. `docs/guides/*.md`（business-constraint-dsl 等。`v0.3.1`〜`v0.3.3` は Historical）
8. Sphinx `sphinx_docs/source/whatsnew_0_3_*.rst`
9. 実コード `qudas/**` と `tests/test_v03*.py` / `tests/e2e/`
10. `examples/README.md`（実行サンプルの地図。学習の正は Sphinx）

旧ファイルは削除せず、冒頭に Historical / Superseded を付与して混同を防ぎます。
