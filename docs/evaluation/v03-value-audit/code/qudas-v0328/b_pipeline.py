"""v0.3.28 Hybrid Pipeline: Application encode → Algorithm → decode + 保存復元。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import MAXCUT_APP_INPUT  # noqa: E402

from qudas.algorithms import DimodExact
from qudas.application import MaxCutNetworkPartitionAdapter
from qudas.pipeline.model import QdPipelineModel


def main() -> None:
    print("style=v0.3.28-typed-pipeline-maxcut")
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = MAXCUT_APP_INPUT

    model = adapter.build_pipeline_model(DimodExact())
    out = model.run(app_input)
    # model.run may return decode node output or dict of node results
    if isinstance(out, dict) and "cut_value" in out:
        decoded = out
    elif isinstance(out, dict):
        # find decode-like payload
        decoded = None
        for v in out.values():
            if isinstance(v, dict) and "cut_value" in v:
                decoded = v
                break
        if decoded is None:
            decoded = out
    else:
        decoded = out
    print(
        "run cut_value:",
        decoded.get("cut_value") if isinstance(decoded, dict) else decoded,
    )

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "maxcut_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        errs = loaded.validate()
        print("validate_errors:", errs)
        rerun = loaded.run(app_input)
        if isinstance(rerun, dict) and "cut_value" not in rerun:
            for v in rerun.values():
                if isinstance(v, dict) and "cut_value" in v:
                    rerun = v
                    break
        print(
            "rerun cut_value:",
            rerun.get("cut_value") if isinstance(rerun, dict) else rerun,
        )
        # envelope メタデータ確認
        envelope = json.loads(path.read_text())
        print("envelope_keys:", sorted(envelope.keys())[:12])
        rep = loaded.verify_reproducibility(app_input, trials=2)
        print(
            "reproducibility:",
            rep.get("reproducibility"),
            "compatible:",
            rep.get("environment_compatibility", {}).get("compatible"),
        )


if __name__ == "__main__":
    main()
