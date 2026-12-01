"""Create InstructLab's Linux training and preview files."""
import argparse
from pathlib import Path

from instructlab.utils import get_sysprompt

from dataset_rules import TRAIN_COUNT, write_jsonl
from validate_dataset import load_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    pool, _ = load_splits(args.data_dir)
    system = get_sysprompt("default")
    for folder, train, preview in (
        ("linux-input", pool[:TRAIN_COUNT], pool[TRAIN_COUNT:]),
        ("smoke-input", pool[:32], pool[TRAIN_COUNT:TRAIN_COUNT + 8]),
    ):
        target = args.data_dir / folder
        write_jsonl(target / "train_gen.jsonl", (dict(row, system=system) for row in train))
        write_jsonl(target / "test_gen.jsonl", (dict(row, system=system) for row in preview))


if __name__ == "__main__":
    main()
