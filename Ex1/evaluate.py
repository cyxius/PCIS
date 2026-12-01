"""Evaluate one served GGUF with strict initials exact match and resumable results."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dataset_rules import read_jsonl

TEMPERATURE = 0
MAX_TOKENS = 24


def request_json(url, payload=None):
    request = Request(
        url, data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read(400).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.status}: {detail}") from exc


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def exact_match(reply, expected):
    return reply.strip() == expected


def evaluate_example(url, settings, index, example, errors_path):
    payload = {
        "model": settings["model_id"],
        "messages": [
            {"role": "system", "content": settings["system"]},
            {"role": "user", "content": example["user"]},
        ],
        "max_tokens": settings["max_tokens"], "temperature": settings["temperature"],
        "top_p": 1, "stream": False,
    }
    for attempt in range(1, 4):
        try:
            choice = request_json(url + "/chat/completions", payload)["choices"][0]
            reply = choice["message"]["content"]
            if not isinstance(reply, str):
                raise ValueError("reply content is not text")
            return {
                "index": index, "prompt": example["user"], "expected": example["assistant"],
                "reply": reply, "correct": exact_match(reply, example["assistant"]),
                "finish_reason": choice.get("finish_reason"),
            }
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            append_jsonl(errors_path, {"index": index, "attempt": attempt, "error": str(exc)})
            if attempt < 3:
                time.sleep(attempt)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--dataset", type=Path, default=Path("data/held_out.jsonl"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--chat-template", required=True, type=Path)
    parser.add_argument("--backend", default="unspecified")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    from instructlab.utils import get_sysprompt

    url = args.base_url.rstrip("/")
    examples = list(read_jsonl(args.dataset))
    if args.limit is not None:
        if not 1 <= args.limit <= len(examples):
            parser.error("--limit must be within the dataset size")
        examples = examples[:args.limit]
    if not examples:
        parser.error("dataset is empty")
    models = request_json(url + "/models")["data"]
    if len(models) != 1:
        raise SystemExit(f"Expected one served model, got {len(models)}")

    with args.model_file.open("rb") as model:
        model_hash = hashlib.file_digest(model, "sha256").hexdigest()
    settings = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "model_sha256": model_hash, "model_id": models[0]["id"],
        "chat_template_sha256": hashlib.sha256(args.chat_template.read_bytes()).hexdigest(),
        "inference_backend": args.backend,
        "system": get_sysprompt("default"), "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS, "top_p": 1, "prompts": len(examples),
        "rule": "strip outer whitespace; exact case-sensitive match",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "settings.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != settings:
        raise SystemExit("Output folder already contains results for different settings")
    config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    results_path = args.output / "predictions.jsonl"
    errors_path = args.output / "errors.jsonl"
    results = {}
    if results_path.exists():
        for row in read_jsonl(results_path):
            index = row["index"]
            if type(index) is not int or not 0 <= index < len(examples) or index in results:
                raise SystemExit(f"Invalid result index {index!r}")
            example = examples[index]
            if (row["prompt"], row["expected"]) != (example["user"], example["assistant"]):
                raise SystemExit(f"Existing result at index {index} does not match the dataset")
            if row["correct"] != exact_match(row["reply"], row["expected"]):
                raise SystemExit(f"Invalid score at index {index}")
            results[index] = row

    consecutive_failures = 0
    for index, example in enumerate(examples):
        if index in results:
            continue
        result = evaluate_example(url, settings, index, example, errors_path)
        if result is None:
            consecutive_failures += 1
            if consecutive_failures == 3:
                break
            continue
        consecutive_failures = 0
        append_jsonl(results_path, result)
        results[index] = result
        if len(results) % 25 == 0:
            print(f"{len(results)}/{len(examples)} replies saved", flush=True)

    if len(results) != len(examples):
        raise SystemExit(f"Incomplete: {len(results)}/{len(examples)} replies. Rerun to retry.")
    correct = sum(row["correct"] for row in results.values())
    summary = {
        "tested": len(results), "correct": correct,
        "accuracy_percent": 100 * correct / len(results),
    }
    report = json.dumps(summary, indent=2) + "\n"
    (args.output / "summary.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
