# CURRENT 仕様の参照先（v0.3.27）

`.cursor/docs` 配下の v0.2.x 時代ドキュメントは **Historical** です。  
現行仕様の正は次の優先順位です。

1. `VERSION` / `pyproject.toml`
2. `docs/architecture/*.md`（io-contract, resource-contract, bounded-compilation, algorithm-application-sdk-matrix-v0327, structural-reversible-oracle 等）
3. `docs/guides/*.md`（v0.3.27-user-guides, business-constraint-dsl 等）
4. Sphinx `sphinx_docs/source/whatsnew_0_3_*.rst`
5. 実コード `qudas/**` と `tests/test_v03*.py` / `tests/e2e/`

旧ファイルは削除せず、冒頭に Historical / Superseded を付与して混同を防ぎます。
