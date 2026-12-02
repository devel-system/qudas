"""Direct: 古典確率計算（IQAE と対比する解析ベースライン）。"""

from __future__ import annotations

OUTCOMES = [
    {"label": "ok", "probability": 0.78, "is_event": False},
    {"label": "fault", "probability": 0.22, "is_event": True},
]


def main() -> None:
    print("style=direct-classical-probability")
    p_event = sum(o["probability"] for o in OUTCOMES if o["is_event"])
    print(f"analytic_event_probability={p_event}")
    print("note=IQAE_estimates_same_probability_with_confidence_intervals")


if __name__ == "__main__":
    main()
