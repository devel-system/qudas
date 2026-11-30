"""v0.3.x 新規企業・研究サンプル一括実行ランナー。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "enterprise_05_qae_risk_estimation.py",
    "enterprise_06_quantum_kernel_clustering.py",
    "enterprise_07_vqe_ground_state.py",
    "enterprise_08_fmqa_blackbox_optimization.py",
    "enterprise_09_gate_sdk_portability.py",
    "research_05_gate_hybrid_scientific_audit.py",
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
    print(f"ALL {len(SCRIPTS)} v0.3.x SHOWCASE SAMPLES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
