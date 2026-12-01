"""Install the opt-in TinyLlama EOS repair in this project's InstructLab 0.26.1."""
from difflib import unified_diff
from importlib.metadata import distribution
from pathlib import Path

package = distribution("instructlab")
path = Path(package.locate_file("instructlab/train/linux_train.py"))
if package.version != "0.26.1" or not path.resolve().is_relative_to(Path(".venv").resolve()):
    raise SystemExit("Run with the project InstructLab 0.26.1 venv")
if path.stat().st_nlink != 1:
    raise SystemExit("Apply the project-local preview patch before the EOS patch")
edits = (
    (
        "def formatting_prompts_func(example):",
        'def formatting_prompts_func(example, eos_token="<|endoftext|>"):',
    ),
    (
        """{example['assistant'][i]}<|endoftext|>\"""",
        """{example['assistant'][i]}{eos_token}\"""",
    ),
    (
        "    tokenizer.pad_token = tokenizer.eos_token",
        '''    use_model_eos = os.environ.get("PCIS_TRAIN_WITH_MODEL_EOS") == "1"
    training_eos = tokenizer.eos_token if use_model_eos else "<|endoftext|>"
    tokenizer.pad_token = tokenizer.unk_token if use_model_eos else tokenizer.eos_token
    if use_model_eos:
        if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
            raise ValueError("TinyLlama EOS training needs a distinct padding token")
        print(f"PCIS TRAINING: EOS {training_eos!r} id={tokenizer.eos_token_id}, "
              f"padding id={tokenizer.pad_token_id}")''',
    ),
    (
        "    assistant_old_lst = [",
        '''    preview_limit = int(os.environ.get("PCIS_TRAIN_PREVIEW_ROWS", str(len(test_dataset))))
    if not 0 <= preview_limit <= len(test_dataset):
        raise ValueError("PCIS_TRAIN_PREVIEW_ROWS must be within the preview set size")
    preview_dataset = test_dataset.select(range(preview_limit))
    print(f"PCIS TRAINING: {len(preview_dataset)} generation previews "
          f"from {len(test_dataset)} trainer test rows")
    assistant_old_lst = [''',
    ),
    ("for d in tqdm(test_dataset)", "for d in tqdm(preview_dataset)"),
    ("zip(test_dataset, assistant_old_lst", "zip(preview_dataset, assistant_old_lst"),
    (
        "        formatting_func=formatting_prompts_func,",
        "        formatting_func=lambda example: formatting_prompts_func(example, training_eos),",
    ),
)
source = path.read_text()
updated = source
for old, new in edits:
    if new in updated:
        continue
    if updated.count(old) != 1:
        raise SystemExit(f"Unexpected source around {old}")
    updated = updated.replace(old, new)
if source != updated:
    candidate = path.with_suffix(".py.pcis-next")
    candidate.write_text(updated)
    candidate.chmod(path.stat().st_mode)
    candidate.replace(path)
    print("".join(unified_diff(source.splitlines(True), updated.splitlines(True),
                               fromfile="linux_train.py", tofile="linux_train.py.eos")), end="")
