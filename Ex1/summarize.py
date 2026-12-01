"""Verify paired held-out results and produce the presentation's input."""
import argparse
import ast
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from dataset_rules import HELD_OUT_COUNT, read_jsonl, write_jsonl
from evaluate import exact_match


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(path, prompts):
    settings = read_json(path / "settings.json")
    rows = sorted(read_jsonl(path / "predictions.jsonl"), key=lambda row: row["index"])
    if len(rows) != len(prompts):
        raise ValueError(f"{path}: incomplete evaluation")
    for index, (row, prompt) in enumerate(zip(rows, prompts, strict=True)):
        if (row["index"], row["prompt"], row["expected"]) != (index, prompt["user"], prompt["assistant"]):
            raise ValueError(f"{path}: result at index {index} does not match held-out input")
        if row["correct"] is not exact_match(row["reply"], row["expected"]):
            raise ValueError(f"{path}: incorrect score at index {index}")
    correct = sum(row["correct"] for row in rows)
    summary = {"tested": len(rows), "correct": correct, "accuracy_percent": 100 * correct / len(rows)}
    if summary != read_json(path / "summary.json"):
        raise ValueError(f"{path}: summary does not match per-example results")
    return settings, rows, summary


def training_metrics(path):
    log = (path / "training.log").read_text(encoding="utf-8")
    metrics = re.findall(r"\{'train_runtime':[^}]*\}", log)
    if len(metrics) != 1 or "LINUX_TRAIN.PY: FINISHED" not in log:
        raise ValueError(f"{path}: training completion not verified")
    command = path / "command-with-eos.txt"
    if not command.is_file():
        command = path / "command.txt"
    start = datetime.fromisoformat((path / "started.txt").read_text().strip())
    end = datetime.fromisoformat((path / "ended.txt").read_text().strip())
    return {
        **ast.literal_eval(metrics[0]),
        "wall_seconds": (end - start).total_seconds(),
        "command": command.read_text().strip(),
        "exit_code": int((path / "exit-code.txt").read_text()),
        "export": read_json(path / "gguf/export.json")["source"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/final-baseline-eval"))
    parser.add_argument("--tuned", type=Path, default=Path("runs/final-tuned-eval"))
    parser.add_argument("--training", type=Path, default=Path("runs/final-cuda"))
    parser.add_argument("--output", type=Path, default=Path("runs/comparison"))
    args = parser.parse_args()

    prompts = list(read_jsonl("data/held_out.jsonl"))
    if len(prompts) != HELD_OUT_COUNT:
        raise ValueError("unexpected held-out sample count")
    base_settings, base_rows, base = load_run(args.baseline, prompts)
    tune_settings, tune_rows, tuned = load_run(args.tuned, prompts)
    excluded = {"model_sha256", "model_id"}
    if base_settings.keys() != tune_settings.keys() or any(
        base_settings[key] != tune_settings[key] for key in base_settings.keys() - excluded
    ):
        raise ValueError("models were evaluated with different settings")
    if base_settings["model_sha256"] == tune_settings["model_sha256"]:
        raise ValueError("the two evaluations used the same GGUF")

    rows = []
    transitions = Counter()
    for original, fine_tuned in zip(base_rows, tune_rows, strict=True):
        category = {
            (False, False): "both_wrong",
            (True, True): "both_correct",
            (False, True): "tuned_only",
            (True, False): "baseline_only",
        }[original["correct"], fine_tuned["correct"]]
        transitions[category] += 1
        rows.append({
            "index": original["index"], "prompt": original["prompt"], "expected": original["expected"],
            "baseline_reply": original["reply"], "tuned_reply": fine_tuned["reply"], "outcome": category,
        })
    delta = tuned["accuracy_percent"] - base["accuracy_percent"]
    marker = "<|endoftext|>"
    expected_prefix = [
        row for row in rows if row["tuned_reply"].strip().startswith(row["expected"])
    ]
    marker_after_expected = [
        row for row in expected_prefix if row["tuned_reply"].strip().startswith(row["expected"] + marker)
    ]
    example = next((row for row in rows if row["outcome"] == "tuned_only"), None)
    if example is None:
        example = (marker_after_expected or expected_prefix or rows)[0]
    report = {
        "baseline": base, "tuned": tuned, "accuracy_delta_pp": delta,
        "inference_backend": base_settings["inference_backend"],
        "transitions": {key: transitions[key] for key in ("both_wrong", "both_correct", "tuned_only", "baseline_only")},
        "training": training_metrics(args.training),
        "data": read_json(Path("data/metadata.json")),
        "format_diagnostic": {
            "baseline_expected_prefix": sum(
                row["baseline_reply"].strip().startswith(row["expected"]) for row in rows
            ),
            "tuned_expected_prefix": len(expected_prefix),
            "tuned_expected_prefix_then_training_marker": len(marker_after_expected),
        },
        "example": example,
        "failure_example": next(
            (row for row in rows if row["outcome"] == "both_wrong" and row["index"] != example["index"]),
            None,
        ),
    }
    write_jsonl(args.output / "paired_predictions.jsonl", rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("baseline", "tuned", "accuracy_delta_pp", "transitions")}, indent=2))


if __name__ == "__main__":
    main()
