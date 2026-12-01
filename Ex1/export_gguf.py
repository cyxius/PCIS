"""Export one completed Linux run and make its Q4_K_M evaluation file."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from instructlab.llamacpp.llamacpp_convert_to_gguf import convert_llama_to_gguf
from instructlab_quantize import run_quantize

PROJECT = Path(__file__).resolve().parent
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = run / "gguf"
    output.mkdir(exist_ok=True)
    f16 = output / "tinyllama-tuned-f16.gguf"
    quantized = output / "tinyllama-tuned-Q4_K_M.gguf"
    if f16.exists() or quantized.exists():
        raise SystemExit(f"An output GGUF already exists in {output}")
    exported = run / "xdg/data/instructlab/checkpoints/ggml-model-f16.gguf"
    if exported.is_file():
        shutil.copyfile(exported, f16)
        source = "InstructLab automatic export"
    else:
        merged = run / "training_results/merged_model"
        if not (merged / "config.json").is_file() or not list(merged.glob("*.safetensors")):
            raise SystemExit(f"No completed merged weights in {merged}")
        with tempfile.TemporaryDirectory(dir=output, prefix="convert-") as temporary:
            stage = Path(temporary)
            for path in merged.iterdir():
                if path.is_file():
                    (stage / path.name).hardlink_to(path)
            for name in TOKENIZER_FILES:
                source_file = PROJECT / "models/tinyllama-hf" / name
                (stage / name).hardlink_to(source_file)
            gguf = convert_llama_to_gguf(model=stage, pad_vocab=False)
            Path(gguf).replace(f16)
        source = "InstructLab llama.cpp converter with original TinyLlama tokenizer"
    pending = quantized.with_suffix(".gguf.partial")
    try:
        log = run_quantize(str(f16), str(pending), "Q4_K_M", "6")
        print(log.decode("utf-8", errors="replace"))
        if pending.stat().st_size <= 0:
            raise RuntimeError("Quantizer wrote an empty model")
        pending.replace(quantized)
    finally:
        pending.unlink(missing_ok=True)
    metadata = {"f16": str(f16), "q4_k_m": str(quantized), "source": source}
    (output / "export.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
