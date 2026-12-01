"""Stream TinyStories and write the fixed train pool and held-out split."""
import argparse
import json
import random
from contextlib import closing
from pathlib import Path

from dataset_rules import (
    HELD_OUT_COUNT, POOL_COUNT, PREFIX, SEED, WORD, WORD_COUNT,
    initials, prompt_key, write_jsonl,
)

DATASET = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"


def build_examples(stories, target):
    unique = {}
    stats = {"stories_read": 0, "too_short": 0, "duplicates": 0}
    for story in stories:
        stats["stories_read"] += 1
        words = WORD.findall(story["text"])[:WORD_COUNT]
        if len(words) < WORD_COUNT:
            stats["too_short"] += 1
            continue
        key = prompt_key(words)
        if key in unique:
            stats["duplicates"] += 1
            continue
        unique[key] = {"user": PREFIX + " ".join(words), "assistant": initials(words)}
        if len(unique) == target:
            return list(unique.values()), stats
    raise ValueError(f"found {len(unique)} unique prompts, expected {target}")


def iter_stories():
    from huggingface_hub import HfApi, hf_hub_download
    from pyarrow.parquet import ParquetFile

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
    shards = sorted(name for name in files if name.startswith("data/train-") and name.endswith(".parquet"))
    if not shards:
        raise ValueError(f"no train Parquet shards in {DATASET} at {REVISION}")
    for shard in shards:
        path = hf_hub_download(DATASET, shard, repo_type="dataset", revision=REVISION)
        with ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=1024, columns=["text"], use_threads=False):
                yield from batch.to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    with closing(iter_stories()) as stories:
        rows, stats = build_examples(stories, POOL_COUNT + HELD_OUT_COUNT)
    random.Random(SEED).shuffle(rows)
    write_jsonl(args.data_dir / "train_gen.jsonl", rows[:POOL_COUNT])
    write_jsonl(args.data_dir / "held_out.jsonl", rows[POOL_COUNT:])
    metadata = {
        "dataset": DATASET, "revision": REVISION, "source_split": "train",
        "seed": SEED, "word_pattern": WORD.pattern, **stats,
        "unique": len(rows), "train_pool": POOL_COUNT, "held_out": HELD_OUT_COUNT,
    }
    output = json.dumps(metadata, indent=2) + "\n"
    (args.data_dir / "metadata.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
