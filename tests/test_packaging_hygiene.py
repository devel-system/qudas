"""配布アーカイブに内部資料・不要ファイルが混入しないことを確認する。"""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _is_forbidden(name: str) -> bool:
    normalized = name.replace("\\", "/")
    parts = normalized.split("/")
    if ".cursor" in parts:
        return True
    if "_internal" in parts or ".internal" in parts:
        return True
    if normalized.endswith(".DS_Store"):
        return True
    if normalized.endswith(".env") and not normalized.endswith(".env.example"):
        return True
    # 生成済み Sphinx HTML / 過去バージョンのビルド成果物
    if "sphinx_docs/build" in normalized or "/.doctrees/" in normalized:
        return True
    for ver in (
        "docs/v0.1/",
        "docs/v0.2/",
        "docs/v0.2.1/",
        "docs/v0.2.2/",
        "docs/v0.2.5/",
        "docs/v0.2.6/",
        "docs/v0.3.0/",
        "docs/latest/",
    ):
        if ver in normalized:
            return True
    if normalized.endswith(".html") and "/docs/" in normalized:
        return True
    return False


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
def test_built_artifacts_exclude_internal_paths(kind, tmp_path):
    dist = ROOT / "dist"
    if kind == "sdist":
        archives = sorted(dist.glob("*.tar.gz"))
    else:
        archives = sorted(dist.glob("*.whl"))

    if not archives:
        pytest.skip(f"no {kind} in dist/; run `python -m build` first")

    archive = archives[-1]
    if kind == "sdist":
        with tarfile.open(archive, "r:gz") as tf:
            names = tf.getnames()
    else:
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()

    bad = [n for n in names if _is_forbidden(n)]
    assert bad == [], f"{archive.name} contains forbidden paths: {bad}"
