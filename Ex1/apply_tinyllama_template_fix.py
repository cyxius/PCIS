"""Add optional training with the exact chat template used for serving."""
from difflib import unified_diff
from importlib.metadata import distribution
from pathlib import Path

package = distribution("instructlab")
path = Path(package.locate_file("instructlab/train/linux_train.py"))
if package.version != "0.26.1" or not path.resolve().is_relative_to(Path(".venv").resolve()):
    raise SystemExit("Run with the project's InstructLab 0.26.1 venv")
if path.stat().st_nlink != 1:
    raise SystemExit("Apply the project-local preview and EOS patches first")
edits = (
    (
        'def formatting_prompts_func(example, eos_token="<|endoftext|>"):',
        '''def training_prompt(tokenizer, system, user):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def formatting_prompts_func(example, eos_token="<|endoftext|>", chat_tokenizer=None):''',
    ),
    (
        '''    for i in range(len(example["system"])):
        text = f"<|system|>\\n{example['system'][i]}\\n<|user|>\\n{example['user'][i]}\\n<|assistant|>\\n{example['assistant'][i]}{eos_token}"
        output_texts.append(text)''',
        '''    for i in range(len(example["system"])):
        system, user, answer = example["system"][i], example["user"][i], example["assistant"][i]
        if chat_tokenizer is None:
            prefix = f"<|system|>\\n{system}\\n<|user|>\\n{user}\\n<|assistant|>\\n"
        else:
            prefix = training_prompt(chat_tokenizer, system, user)
        output_texts.append(prefix + answer + eos_token)''',
    ),
    (
        '''    response_template = "\\n<|assistant|>\\n"''',
        '''    chat_template_path = os.environ.get("PCIS_TRAIN_CHAT_TEMPLATE")
    if chat_template_path and not use_model_eos:
        raise ValueError("PCIS_TRAIN_CHAT_TEMPLATE requires PCIS_TRAIN_WITH_MODEL_EOS=1")
    if chat_template_path:
        tokenizer.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
        print(f"PCIS TRAINING: serving chat template {chat_template_path}")
    chat_tokenizer = tokenizer if chat_template_path else None

    response_template = "\\n<|assistant|>\\n"''',
    ),
    (
        '''        text = create_prompt(user=user, system=system_prompt)''',
        '''        text = (
            training_prompt(chat_tokenizer, system_prompt, user)
            if chat_tokenizer is not None
            else create_prompt(user=user, system=system_prompt)
        )''',
    ),
    (
        "formatting_func=lambda example: formatting_prompts_func(example, training_eos),",
        "formatting_func=lambda example: formatting_prompts_func(example, training_eos, chat_tokenizer),",
    ),
)
source = path.read_text()
updated = source
for old, new in edits:
    if new in updated:
        continue
    if updated.count(old) != 1:
        raise SystemExit(f"Unexpected trainer source near {old!r}")
    updated = updated.replace(old, new)
if updated != source:
    staged = path.with_suffix(".py.pcis-next")
    staged.write_text(updated)
    staged.chmod(path.stat().st_mode)
    staged.replace(path)
    print("".join(unified_diff(source.splitlines(True), updated.splitlines(True),
                               fromfile="linux_train.py.eos", tofile="linux_train.py.template")), end="")
