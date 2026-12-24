"""評価コードの LOC / 分類メトリクス計測。

定義:
- 実行行 = 空白行・コメント行を除く
- Import 行は含める（全比較で統一）
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
OUT = ROOT / "results" / "code-metrics.csv"


def count_loc(path: Path) -> dict:
    text = path.read_text()
    lines = text.splitlines()
    code_lines = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        code_lines.append(line)

    imports = 0
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports += 1
    except SyntaxError:
        imports = -1

    return {
        "file": str(path.relative_to(ROOT)),
        "total_lines": len(lines),
        "loc_no_blank_comment": len(code_lines),
        "import_statements": imports,
    }


def main() -> None:
    rows = []
    for path in sorted(CODE.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        rows.append(count_loc(path))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "total_lines",
                "loc_no_blank_comment",
                "import_statements",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    # summary JSON for reports
    summary = {r["file"]: r["loc_no_blank_comment"] for r in rows}
    (ROOT / "results" / "code-metrics-summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"wrote {OUT} ({len(rows)} files)")
    for r in rows:
        print(f"  {r['loc_no_blank_comment']:4d}  {r['file']}")


if __name__ == "__main__":
    main()
