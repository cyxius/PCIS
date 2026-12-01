"""Shared text and JSONL rules for Exercise 1."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

PREFIX = "INITIALS: "
WORD = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*")
WORD_COUNT = 6
POOL_COUNT = 2500
HELD_OUT_COUNT = 625
TRAIN_COUNT = 2000
SEED = 42


def prompt_words(prompt):
    if not isinstance(prompt, str) or not prompt.startswith(PREFIX):
        raise ValueError("missing INITIALS: prefix")
    words = prompt[len(PREFIX):].split(" ")
    if len(words) != WORD_COUNT or any(WORD.fullmatch(word) is None for word in words):
        raise ValueError("expected six words separated by single spaces")
    return words


def initials(words):
    return "".join(word[0].upper() for word in words)


def prompt_key(words):
    return tuple(word.casefold() for word in words)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield row


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
