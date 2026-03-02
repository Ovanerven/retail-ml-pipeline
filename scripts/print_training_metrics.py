#!/usr/bin/env python3
import json
from pathlib import Path


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def main() -> None:
    base_dir = Path(__file__).parent.parent
    training_metrics = base_dir / "artifacts" / "training_metrics.json"
    eval_metrics = base_dir / "artifacts" / "eval_metrics.json"

    payload = _read_json(training_metrics)
    if payload is not None:
        acc = payload.get("eval_accuracy")
        f1 = payload.get("eval_f1")
        version = payload.get("model_version")
        ts = payload.get("last_success_timestamp")
        print(f"model_version={version} last_success_timestamp={ts}")
        print(f"accuracy={acc} f1={f1}")
        return

    payload = _read_json(eval_metrics)
    if payload is not None:
        metrics = payload.get("metrics", {})
        acc = metrics.get("accuracy")
        f1 = metrics.get("f1")
        version = payload.get("model_version")
        print(f"model_version={version}")
        print(f"accuracy={acc} f1={f1}")
        return

    raise FileNotFoundError(
        f"No metrics found. Expected one of:\n- {training_metrics}\n- {eval_metrics}\n"
        "Run training first: python -m src.main_training"
    )


if __name__ == "__main__":
    main()


