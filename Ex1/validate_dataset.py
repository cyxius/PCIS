"""Check prompt and label formats, uniqueness, and exact split membership."""
import argparse
from pathlib import Path

from dataset_rules import (
    HELD_OUT_COUNT, POOL_COUNT, TRAIN_COUNT, initials, prompt_key, prompt_words, read_jsonl,
)


def validate_rows(path, count, seen):
    rows = list(read_jsonl(path))
    if len(rows) != count:
        raise ValueError(f"{path}: expected {count} rows, got {len(rows)}")
    for number, row in enumerate(rows, 1):
        try:
            if set(row) != {"user", "assistant"}:
                raise ValueError("expected only user and assistant fields")
            words = prompt_words(row["user"])
            if row["assistant"] != initials(words):
                raise ValueError("incorrect initials")
            key = prompt_key(words)
            if key in seen:
                raise ValueError(f"duplicate of {seen[key]}")
            seen[key] = f"{path}:{number}"
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def load_splits(data_dir):
    seen = {}
    pool = validate_rows(data_dir / "train_gen.jsonl", POOL_COUNT, seen)
    held_out = validate_rows(data_dir / "held_out.jsonl", HELD_OUT_COUNT, seen)
    return pool, held_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--check-trainer-inputs", action="store_true")
    args = parser.parse_args()
    pool, held_out = load_splits(args.data_dir)
    print(f"Validated {len(pool):,} pool and {len(held_out):,} held-out rows")
    if args.check_trainer_inputs:
        from instructlab.utils import get_sysprompt

        system = get_sysprompt("default")
        for folder, train, preview in (
            ("linux-input", pool[:TRAIN_COUNT], pool[TRAIN_COUNT:]),
            ("smoke-input", pool[:32], pool[TRAIN_COUNT:TRAIN_COUNT + 8]),
        ):
            for filename, expected in (("train_gen.jsonl", train), ("test_gen.jsonl", preview)):
                path = args.data_dir / folder / filename
                if list(read_jsonl(path)) != [dict(row, system=system) for row in expected]:
                    raise SystemExit(f"{path}: incorrect membership, order or system field")
            print(f"Validated {folder}: {len(train):,} train, {len(preview):,} preview")


if __name__ == "__main__":
    main()
