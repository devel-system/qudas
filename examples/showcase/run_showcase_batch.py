"""ショーケース（kernel / IQAE / FMQA / Pipeline 交換セット）一括実行ランナー。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "enterprise_10_quantum_kernel_classification.py",
    "enterprise_11_classification_sdk_portability.py",
    "enterprise_12_iqae_qiskit_vs_pennylane.py",
    "enterprise_13_fmqa_feature_selection.py",
    "enterprise_14_fmqa_design_optimization.py",
    "enterprise_15_3layer_pipeline_exchange.py",
]


def main() -> int:
    base = Path(__file__).resolve().parent
    failed = []
    for name in SCRIPTS:
        script = base / name
        print(f"\n>>> Running {name} ...")
        proc = subprocess.run([sys.executable, str(script)], check=False)
        if proc.returncode != 0:
            failed.append((name, proc.returncode))
    print("\n" + "=" * 72)
    if failed:
        print(f"FAILED: {failed}")
        return 1
    print(f"ALL {len(SCRIPTS)} SHOWCASE BATCH SAMPLES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
