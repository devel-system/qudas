"""Qudas v0.3.16: Optional Dependencies / extras 監査."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _parse_optional_deps(text: str) -> dict:
    """簡易 TOML 断片パーサ（tomllib 非依存・py38 互換）。"""
    extras: dict = {}
    current = None
    in_optional = False
    for line in text.splitlines():
        raw = line.strip()
        if raw.startswith("[") and raw.endswith("]"):
            in_optional = raw == "[project.optional-dependencies]"
            current = None
            continue
        if not in_optional:
            continue
        if not raw or raw.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_-]+)\s*=\s*\[$", raw)
        if m:
            current = m.group(1)
            extras[current] = []
            continue
        if raw == "]":
            current = None
            continue
        if current is not None:
            pkg = raw.strip().strip(",").strip('"').strip("'")
            if pkg.startswith("#") or not pkg:
                continue
            # コメント除去
            pkg = pkg.split("#", 1)[0].strip().strip(",").strip('"').strip("'")
            if pkg:
                extras[current].append(pkg)
    return extras


class TestOptionalDependenciesManifest:
    def test_existing_extra_names_preserved_and_extended(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        extras = _parse_optional_deps(text)
        for name in ("gate", "pennylane", "annealing", "all", "dev", "test"):
            assert name in extras, f"missing extra {name}"
        # v0.3.16 追加（既存名を壊さない）
        for name in ("ml", "benchmark", "transform"):
            assert name in extras

        # Python 宣言は独断変更しない
        assert 'requires-python = ">=3.8"' in text

        # Amplify / Qiskit 競合ピン維持
        assert any("amplify" in p and "<1.7" in p for p in extras["annealing"])
        assert any("amplify" in p and "<1.7" in p for p in extras["all"])

        # gate / pennylane は IQAE 用 scipy を含む
        assert any(p.startswith("scipy") for p in extras["gate"])
        assert any(p.startswith("scipy") for p in extras["pennylane"])

        # pennylane extra は qiskit を要求しない
        assert not any(p.startswith("qiskit") for p in extras["pennylane"])

        # all は主要 SDK を包含
        all_joined = " ".join(extras["all"])
        for token in ("qiskit", "pennylane", "amplify", "scipy", "scikit-learn"):
            assert token in all_joined

    def test_version_file_matches_pyproject(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
        assert m is not None
        assert (ROOT / "VERSION").read_text(encoding="utf-8").strip() == m.group(1)


class TestStructuredMissingDependencyErrors:
    def test_iqae_reports_required_dependencies(self):
        from qudas.algorithms import IterativeAmplitudeEstimation

        qiskit_alg = IterativeAmplitudeEstimation(backend="qiskit")
        assert "scipy" in qiskit_alg.required_dependencies
        assert "qiskit" in qiskit_alg.required_dependencies

        pl_alg = IterativeAmplitudeEstimation(backend="pennylane")
        assert "scipy" in pl_alg.required_dependencies
        assert "pennylane" in pl_alg.required_dependencies
        assert "qiskit" not in pl_alg.required_dependencies
