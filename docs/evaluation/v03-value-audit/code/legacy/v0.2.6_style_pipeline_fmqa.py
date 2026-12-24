"""初期Qudas (v0.2.x) Pipeline 様式の説明用スナップショット実行は不可。

v0.2.6 examples/fmqa/main.py は:
- 利用者が TorchFMQA / AnnealFMQA / PipeIteration を自作
- Amplify TOKEN を環境変数から読込
- Pipeline モデル JSON 保存なし
- Application I/O / Contract なし

本ファイルは「当時必要だった利用者コード構造」を再掲し、
認証付きクラウド実行は行わない（Not Executed）。
実ソースは code/legacy/v0.2.6/fmqa_main.py を参照。
"""

from __future__ import annotations

from pathlib import Path

LEGACY = Path(__file__).resolve().parent / "v0.2.6" / "fmqa_main.py"


def main() -> None:
    text = LEGACY.read_text()
    print("style=v0.2.6-fmqa-pipeline-source-only")
    print("status=NOT_EXECUTED (requires AMPLIFY_TOKEN + user-authored step classes)")
    print("source_path=", LEGACY)
    print("--- source ---")
    print(text)


if __name__ == "__main__":
    main()
