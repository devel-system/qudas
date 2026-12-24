"""評価用サンプルを一括実行し、成功/失敗を evidence に記録。"""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
OUT = ROOT / "results" / "evidence-index.csv"
PY = sys.executable

SCRIPTS = [
    CODE / "legacy" / "v0.2.6_style_maxcut_annealing.py",
    CODE / "legacy" / "v0.3.0_style_maxcut.py",
    CODE / "legacy" / "v0.2.6_style_pipeline_fmqa.py",
    CODE / "qudas-v0328" / "a_maxcut.py",
    CODE / "qudas-v0328" / "b_pipeline.py",
    CODE / "qudas-v0328" / "d_algorithm_reuse.py",
    CODE / "qudas-v0328" / "e_validation_cases.py",
    CODE / "direct-sdk" / "b1_maxcut_dimod.py",
    CODE / "direct-sdk" / "b1_maxcut_qiskit_qaoa.py",
    CODE / "direct-sdk" / "b2_pipeline_manual.py",
    CODE / "direct-sdk" / "b3_quantum_kernel_sklearn.py",
    CODE / "direct-sdk" / "b4_probability_classical.py",
    CODE / "direct-sdk" / "b5_boolean_classical.py",
    CODE / "sdk-switch" / "c_qudas_qaoa_switch.py",
    CODE / "sdk-switch" / "c_direct_qaoa_qiskit.py",
    CODE / "sdk-switch" / "c_direct_qaoa_pennylane.py",
]


def main() -> None:
    rows = []
    for script in SCRIPTS:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [PY, str(script)],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        elapsed = time.perf_counter() - t0
        status = "PASS" if proc.returncode == 0 else "FAIL"
        # special-case intentional non-execution marker
        if "NOT_EXECUTED" in (proc.stdout or ""):
            status = "NOT_EXECUTED"
        rows.append(
            {
                "script": str(script.relative_to(ROOT)),
                "status": status,
                "returncode": proc.returncode,
                "elapsed_s": round(elapsed, 4),
                "stdout_tail": "\n".join((proc.stdout or "").splitlines()[-8:]),
                "stderr_tail": "\n".join((proc.stderr or "").splitlines()[-12:]),
            }
        )
        print(f"[{status}] {script.name} ({elapsed:.2f}s)")
        if status == "FAIL":
            print(proc.stderr[-1000:])

    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "script",
                "status",
                "returncode",
                "elapsed_s",
                "stdout_tail",
                "stderr_tail",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    # also dump full logs
    log_dir = ROOT / "results" / "run-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for row, script in zip(rows, SCRIPTS):
        (log_dir / (script.stem + ".out.txt")).write_text(
            f"STATUS={row['status']}\n\nSTDOUT:\n{row['stdout_tail']}\n\nSTDERR:\n{row['stderr_tail']}\n"
        )
        # rewrite with full capture by re-reading would be heavy; store tails for index
    print("wrote", OUT)


if __name__ == "__main__":
    main()
