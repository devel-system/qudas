"""同一条件下で End-to-End / 段階別時間を反復計測。"""

from __future__ import annotations

import csv
import json
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "shared"))

from problem_data import (  # noqa: E402
    MAXCUT_APP_INPUT,
    MAXCUT_EDGES,
    QAOA_OPT_STEPS,
    QAOA_P,
    REPEAT,
    SEED,
    SHOTS,
    exact_maxcut_value,
    maxcut_qubo_dict,
)

OUT_CSV = ROOT / "results" / "benchmark-results.csv"
OUT_ENV = ROOT / "results" / "environment.json"


def timed(fn, repeat: int = REPEAT):
    times = []
    last = None
    err = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        try:
            last = fn()
            err = None
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            last = None
        times.append(time.perf_counter() - t0)
        if err:
            break
    return {
        "median_s": statistics.median(times) if times else None,
        "mean_s": statistics.mean(times) if times else None,
        "stdev_s": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "n": len(times),
        "error": err,
        "last": last,
        "raw_times": times,
    }


def main() -> None:
    import dimod
    import numpy as np

    from qudas.algorithms import ClassicalExact, DimodExact, QAOA
    from qudas.api import solve
    from qudas.application import MaxCutNetworkPartitionAdapter
    from qudas.problem import MaxCutProblem

    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "seed": SEED,
        "shots": SHOTS,
        "qaoa_p": QAOA_P,
        "qaoa_opt_steps": QAOA_OPT_STEPS,
        "repeat": REPEAT,
    }
    try:
        import qudas
        import qiskit
        import pennylane
        import sklearn

        env.update(
            {
                "qudas": qudas.__version__,
                "qiskit": qiskit.__version__,
                "pennylane": pennylane.__version__,
                "dimod": dimod.__version__,
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
            }
        )
    except Exception as exc:  # noqa: BLE001
        env["import_error"] = str(exc)

    OUT_ENV.write_text(json.dumps(env, indent=2))

    rows = []
    opt, _ = exact_maxcut_value()

    def add(name, phase, result, **extra):
        rows.append(
            {
                "case": name,
                "phase": phase,
                "median_s": result["median_s"],
                "mean_s": result["mean_s"],
                "stdev_s": result["stdev_s"],
                "n": result["n"],
                "error": result["error"],
                **extra,
            }
        )
        print(name, phase, result["median_s"], result["error"])

    # --- Direct dimod Exact ---
    qubo = maxcut_qubo_dict()

    def direct_dimod():
        bqm = dimod.BinaryQuadraticModel.from_qubo(qubo)
        return dimod.ExactSolver().sample(bqm).first.energy

    add("direct_dimod_maxcut", "e2e", timed(direct_dimod), objective_ref=opt)

    # --- Qudas DimodExact via Problem ---
    problem = MaxCutProblem.from_edge_list(MAXCUT_EDGES)

    def qudas_dimod_problem():
        return solve(problem, DimodExact()).problem_objective

    add("qudas_dimod_problem", "e2e", timed(qudas_dimod_problem), objective_ref=opt)

    # --- Qudas Application path ---
    adapter = MaxCutNetworkPartitionAdapter()

    def qudas_app_dimod():
        return adapter.execute(MAXCUT_APP_INPUT, DimodExact())["cut_value"]

    r = timed(qudas_app_dimod)
    add("qudas_app_dimod", "e2e", r, objective_ref=opt)

    # phase breakdown (single-shot timing around stages)
    def phase_breakdown():
        t0 = time.perf_counter()
        problem = adapter.to_problem(MAXCUT_APP_INPUT)
        t1 = time.perf_counter()
        result = solve(problem, DimodExact())
        t2 = time.perf_counter()
        out = adapter.from_result(result, app_input=MAXCUT_APP_INPUT, problem=problem)
        t3 = time.perf_counter()
        return {
            "convert_s": t1 - t0,
            "algorithm_s": t2 - t1,
            "normalize_s": t3 - t2,
            "e2e_s": t3 - t0,
            "cut": out["cut_value"],
        }

    breakdowns = [phase_breakdown() for _ in range(REPEAT)]
    for key in ("convert_s", "algorithm_s", "normalize_s", "e2e_s"):
        vals = [b[key] for b in breakdowns]
        rows.append(
            {
                "case": "qudas_app_dimod_phases",
                "phase": key,
                "median_s": statistics.median(vals),
                "mean_s": statistics.mean(vals),
                "stdev_s": statistics.pstdev(vals),
                "n": len(vals),
                "error": None,
                "objective_ref": opt,
            }
        )

    # --- QAOA Qudas qiskit vs pennylane ---
    def qaoa(backend):
        alg = QAOA(
            p=QAOA_P,
            shots=SHOTS,
            opt_steps=QAOA_OPT_STEPS,
            seed=SEED,
            backend=backend,
            expectation_mode="shots",
            optimizer="cobyla",
            init_params=[0.4, 0.3],
        )
        return solve(problem, alg).problem_objective

    add(
        "qudas_qaoa_qiskit",
        "e2e",
        timed(lambda: qaoa("qiskit"), repeat=3),
        objective_ref=opt,
    )
    add(
        "qudas_qaoa_pennylane",
        "e2e",
        timed(lambda: qaoa("pennylane"), repeat=3),
        objective_ref=opt,
    )

    # --- Pipeline save/load overhead ---
    def pipeline_roundtrip():
        model = adapter.build_pipeline_model(DimodExact())
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.json"
            model.save(path)
            from qudas.pipeline.model import QdPipelineModel

            loaded = QdPipelineModel.load(path)
            return loaded.run(MAXCUT_APP_INPUT)["cut_value"]

    add(
        "qudas_pipeline_roundtrip",
        "e2e",
        timed(pipeline_roundtrip, repeat=3),
        objective_ref=opt,
    )

    with OUT_CSV.open("w", newline="") as f:
        fields = [
            "case",
            "phase",
            "median_s",
            "mean_s",
            "stdev_s",
            "n",
            "error",
            "objective_ref",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})

    print("wrote", OUT_CSV)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
