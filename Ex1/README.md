# Exercise 1: TinyLlama initials

Given the first six words of a TinyStories passage, TinyLlama must return their uppercase initials in order. For example, `INITIALS: Curious foxes explore quiet forest paths` should return `CFEQFP`. A Python function generates the expected answers. The experiment measures whether fine-tuning helps the model follow the same rule on unseen prompts.

- [Assignment handout](Exercise_1.pdf)
- [English presentation with speaker notes](deliverables/Exercise_1_Initials.pptx)
- [Chinese experiment report](deliverables/Exercise_1_中文实验报告.docx)

## Results

All four runs below use the same 625 prompts. Scoring trims leading and trailing whitespace and then compares the whole reply with the expected six-letter string. Each model served a Q4_K_M GGUF through the same CUDA backend, system prompt, and Jinja template, with temperature 0, top-p 1, and a 24-token limit.

| Model | Exact matches | Accuracy |
| --- | ---: | ---: |
| [Original TinyLlama](runs/final-baseline-eval/summary.json) | 0 / 625 | 0.00% |
| [First fine-tune](runs/comparison/summary.json) | 0 / 625 | 0.00% |
| [Native EOS](runs/eos-fix-comparison/summary.json) | 451 / 625 | 72.16% |
| [Native EOS and matched chat template](runs/template-aligned-comparison/summary.json) | 528 / 625 | 84.48% |

The first fine-tune began 438 replies with the correct initials. In 357 of those replies it immediately added the literal `<|endoftext|>`. The trainer appended this string to its targets, while TinyLlama uses `</s>` (token ID 2) to end generation. The second run trained the model to emit `</s>`. The final run also used the same chat template during training and serving. One-letter omissions went from 126 to 49 on the 625 prompts. For example, the EOS-only run returned `SABWD` for `SABWHD`. The final run returned `SABWHD`.

The [500 development prompts](runs/template-selection/summary.json) were used to choose the template. The EOS-only and matched-template models got 353 and 401 right, respectively. On a separate set of 300 TinyStories validation prompts, the scores were [223 for EOS-only](runs/template-selection/confirmation/eos-control/summary.json) and [245 for the matched template](runs/template-selection/confirmation/aligned/summary.json). The 625-prompt set was reused after diagnosing the first run. The two 300-prompt samples come from the same TinyStories corpus and share no six-word prompts with each other or the course splits.

## Data

`generate_dataset.py` reads train Parquet shards in filename order at the pinned TinyStories revision. It takes the first six English words, preserves internal straight and curly apostrophes, and splits hyphenated words. It deduplicates the six words regardless of case, then shuffles with seed 42. The first 2,500 prompts form the development pool, which splits into 2,000 training and 500 preview examples. The last 625 are the course evaluation set. The trainer inputs add the default InstructLab system message. The smoke inputs contain 32 training and 8 preview rows.

The repository includes the [prepared splits](data/) and both [300-prompt](runs/independent-audit/dataset-metadata.json) [sample fingerprints](runs/template-selection/confirmation/dataset-metadata.json). To check the committed course data from `Ex1/`:

```bash
python3 validate_dataset.py
```

Source: [roneneldan/TinyStories, revision f54c09f](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64), by Ronen Eldan and Yuanzhi Li. The six-word extracts and derived labels are provided under [CDLA-Sharing-1.0](data/CDLA-Sharing-1.0.txt).

## Environment

The recorded runs used Ubuntu 24.04 on WSL2, an RTX 3070 Laptop GPU with 8 GiB VRAM, Python 3.11.14, and InstructLab 0.26.1. The original workspace was under Ubuntu's Linux filesystem. See the [dependency lock](runs/setup/requirements.lock.txt) and [installation log](runs/setup/instructlab-install-zig.log).

In a Linux checkout, start in `Ex1/`. The dependency cutoff comes from the assignment. If the matching `llama-cpp-python` wheel is unavailable, installing it requires a C/C++ toolchain. The recorded install used Zig 0.14.1.

```bash
uv python install 3.11.14
uv venv --python 3.11.14
uv pip install --exclude-newer 2025-05-15 -r runs/setup/requirements.lock.txt
. .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"

python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    revision="fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    local_dir="models/tinyllama-hf",
    allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
)
hf_hub_download(
    "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
    "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    revision="52e7645ba7c309695bec7ac98f4f005b139cf465",
    local_dir="models/baseline",
)
PY
```

To regenerate the course data, run `python generate_dataset.py` and `python prepare_training.py`. Use `python validate_dataset.py --check-trainer-inputs` to validate the trainer inputs, including the default system message.

## Train and evaluate

Apply the local compatibility, EOS, and chat-template patches to the virtual environment before starting the final training run.

```bash
python apply_tinyllama_compat.py
python apply_tinyllama_eos_fix.py
python apply_tinyllama_template_fix.py

PCIS_TRAIN_WITH_MODEL_EOS=1 PCIS_TRAIN_PREVIEW_ROWS=8 \
  PCIS_TRAIN_CHAT_TEMPLATE="$PWD/chat_template.jinja" \
  bash run_training.sh reproduction-aligned linux cuda
```

The runner uses LoRA and one epoch from the original weights. The recorded trainer completed training and merged the weights, then exited during automatic GGUF export. Check the mean loss and `LINUX_TRAIN.PY: FINISHED` in `training.log` and confirm the merged weights exist. Then run the separate export, which can use the original tokenizer.

```bash
python export_gguf.py runs/reproduction-aligned

bash serve_and_evaluate.sh models/baseline/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  data/held_out.jsonl runs/reproduction-baseline
bash serve_and_evaluate.sh runs/reproduction-aligned/gguf/tinyllama-tuned-Q4_K_M.gguf \
  data/held_out.jsonl runs/reproduction-tuned
python summarize.py --training runs/reproduction-aligned \
  --baseline runs/reproduction-baseline --tuned runs/reproduction-tuned \
  --output runs/reproduction-comparison
```

Those evaluation commands use CPU by default. To reproduce the recorded CUDA backend, place the native libraries from `llama_cpp_python_cuda-0.3.6+cu121-cp311-cp311-linux_x86_64.whl` in `.tools/cuda-wheel/native` and set `PCIS_GPU_EVAL=1` for both runs. The wheel SHA-256 was `c0ea840794460a4cb7f78fe678d45c1efb6975b79237678c3ac680331e405274`. Use separate output folders for different backends. Rerunning with the same model and settings keeps completed replies and retries missing ones.

## Check the recorded scores without model weights

```bash
python3 summarize.py --training runs/template-aligned-cuda \
  --baseline runs/final-baseline-eval --tuned runs/template-aligned-heldout \
  --output runs/reproduction-score-check
```

The script verifies the two models' evaluation settings, prompt order, and all 1,250 per-example scores before writing the paired comparison. The [runs directory](runs/) contains the original commands, logs, settings, and replies. The paths in those records refer to the training machine. The [history directory](history/) contains the script for the first eight-slide presentation.
