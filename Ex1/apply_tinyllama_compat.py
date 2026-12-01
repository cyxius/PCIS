"""Apply the TinyLlama preview compatibility changes to this project's InstructLab 0.26.1 venv."""
from difflib import unified_diff
from importlib.metadata import distribution
from pathlib import Path

PACKAGE = distribution("instructlab")
if PACKAGE.version != "0.26.1":
    raise SystemExit(f"Expected InstructLab 0.26.1, found {PACKAGE.version}")
path = Path(PACKAGE.locate_file("instructlab/train/linux_train.py"))
if not path.resolve().is_relative_to(Path(".venv").resolve()):
    raise SystemExit("Run this with the project's .venv/bin/python")

old = '''        for seqs in input_ids:
            seq = seqs[-1].to(self.device)
            for stop in self.stops:
                if stop == seq:
                    return True
        return False
'''
new = '''        for sequence in input_ids:
            for stop in self.stops:
                marker = stop.reshape(-1)
                if sequence.numel() >= marker.numel() and torch.equal(
                    sequence[-marker.numel():], marker
                ):
                    return True
        return False
'''
source = path.read_text(encoding="utf-8")
updated = source
for before, after in (
    (old, new),
    (
        "            max_new_tokens=256,",
        '            max_new_tokens=int(os.environ.get("PCIS_PREVIEW_MAX_TOKENS", "256")),',
    ),
):
    if after in updated:
        continue
    if updated.count(before) != 1:
        raise SystemExit("Unexpected trainer source. Inspect the installed version.")
    updated = updated.replace(before, after)
if updated != source:
    temporary = path.with_suffix(".py.pcis-next")
    temporary.write_text(updated, encoding="utf-8")
    temporary.chmod(path.stat().st_mode)
    temporary.replace(path)
    print("".join(unified_diff(
        source.splitlines(keepends=True), updated.splitlines(keepends=True),
        fromfile="linux_train.py.orig", tofile="linux_train.py",
    )), end="")
else:
    print("TinyLlama preview changes already applied")
