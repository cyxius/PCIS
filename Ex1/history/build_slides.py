"""Build the editable English course presentation from verified experiment results."""
import argparse
import json
import textwrap
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

W, H = 13.333, 7.5
INK, PAPER, TEAL = "132E36", "F8F5EC", "006F65"
BOLD_TEAL, LIGHT_TEAL = "79E0C8", "DCECE5"
MUTED, LINE, BLUE_GREY, WHITE = "46616A", "CBDBD3", "486E83", "FFFFFF"
SANS, MONO = "Aptos", "Consolas"


def rgb(value):
    return RGBColor.from_string(value)


def text(slide, value, x, y, w, h, *, size=24, color=INK, bold=False, face=SANS):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.margin_left = frame.margin_right = Pt(0)
    frame.margin_top = frame.margin_bottom = Pt(0)
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.text = value
    for paragraph in frame.paragraphs:
        paragraph.space_after = Pt(0)
        paragraph.line_spacing = 1.03
        paragraph.font.name = face
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = rgb(color)
    return shape


def rect(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    return shape


def slide_for(deck, title, notes, *, dark=False):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(INK if dark else PAPER)
    if title:
        text(slide, title, .75, .58, 11.8, .82, size=34, bold=True, color=WHITE if dark else INK)
    if not dark:
        rect(slide, .75, 7.05, 11.83, .018, LINE)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def note(slide, value, x=.75, y=6.48, w=11.8):
    text(slide, value, x, y, w, .42, size=15, color=MUTED)


def detail(slide, label, value, x, y, w):
    text(slide, label, x, y, w, .35, size=16, color=TEAL, bold=True)
    text(slide, value, x, y+.48, w, .86, size=25, bold=True)


def excerpt(reply, limit=69):
    return textwrap.shorten(reply.strip(), width=limit, placeholder=" …") or "(empty reply)"


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds:02d} s"


def build(report):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(W), Inches(H)
    deck.core_properties.title = "Fine-tuning TinyLlama to produce initials"
    deck.core_properties.subject = "Practical Course Information Systems, Exercise 1"
    original, tuned, train, data = (report[key] for key in ("baseline", "tuned", "training", "data"))
    delta = report["accuracy_delta_pp"]

    s = slide_for(deck, None, "1:00  Introduce the exercise and read the input aloud. Ask the audience to predict the output and show how the six letters map to the six words. Ask whether a supervised fine-tune can improve exact-match accuracy on unseen prompts.", dark=True)
    text(s, "Practical Course Information Systems  /  Exercise 1", .83, .75, 11.6, .4, size=16, color=LIGHT_TEAL)
    text(s, "Fine-tuning TinyLlama\nto produce initials", .83, 1.50, 11.7, 2.2, size=48, color=WHITE, bold=True)
    rect(s, .84, 4.12, 11.62, .024, BLUE_GREY)
    text(s, "INITIALS: Curious foxes explore quiet forest paths", .85, 4.47, 11.5, .49, size=25, color=WHITE, face=MONO)
    text(s, "CFEQFP", .85, 5.20, 8, 1.0, size=53, color=BOLD_TEAL, face=MONO, bold=True)

    s = slide_for(deck, "System and model", "1:30  Describe the Windows host and the Ubuntu 24.04 WSL2 distribution. All Linux training files were stored in the F-drive-backed ext4 virtual disk. CUDA was verified with PyTorch. TinyLlama is a 1.1B-parameter model, roughly two GiB as BF16 weights, and the smoke run confirmed it fit this laptop. Both inference runs use the same Q4_K_M quantization type and CUDA backend. See https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0 and https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
    detail(s, "TRAINING DEVICE", "RTX 3070 Laptop GPU\n8 GiB VRAM", .78, 1.8, 5.0)
    detail(s, "RUNTIME", "Ubuntu 24.04 on WSL2\nPython 3.11.14", 6.22, 1.8, 6.0)
    rect(s, .78, 3.62, 11.75, .022, LINE)
    detail(s, "CHECKPOINT", "TinyLlama 1.1B Chat v1.0", .78, 4.03, 6.5)
    detail(s, "TOOLS", "InstructLab 0.26.1\nPyTorch 2.7 / CUDA 12.6", 6.95, 4.03, 5.55)
    note(s, "The 1.1B checkpoint fit the laptop GPU and had a matching GGUF baseline.")

    s = slide_for(deck, "From stories to labeled prompts", f"2:00  Explain the word rule with contractions and hyphens. The regular expression recognizes ASCII letters and permits an internal straight or curly apostrophe. A hyphen ends a word. We keep the capitalization in the prompt and compare case-folded six-word tuples when removing duplicates. We stopped after collecting 3,125 distinct prompts. The pinned TinyStories revision was {data['revision']}. See https://huggingface.co/datasets/roneneldan/TinyStories")
    text(s, f"{data['stories_read']:,}", .8, 1.76, 3.55, .95, size=51, color=INK, bold=True)
    text(s, "stories read", .82, 2.79, 3.5, .44, size=19, color=MUTED)
    text(s, f"{data['duplicates']:,}", 4.78, 1.76, 3.55, .95, size=51, color=INK, bold=True)
    text(s, "duplicate prompts", 4.80, 2.79, 3.55, .44, size=19, color=MUTED)
    text(s, f"{data['unique']:,}", 8.75, 1.76, 3.55, .95, size=51, color=TEAL, bold=True)
    text(s, "unique prompts", 8.77, 2.79, 3.55, .44, size=19, color=MUTED)
    rect(s, .8, 3.56, 11.72, .022, LINE)
    text(s, "Take the first six words from each TinyStories record.", .8, 3.93, 11.65, .5, size=23)
    text(s, "Keep internal apostrophes and split at hyphens.", .8, 4.57, 11.65, .5, size=23)
    text(s, "Ignore capitalization for deduplication and uppercase each initial.", .8, 5.21, 11.65, .5, size=23)
    note(s, f"Stories with fewer than six words were skipped ({data['too_short']} in the scanned records).")

    s = slide_for(deck, "625 prompts were reserved for evaluation", "1:30  Explain both 80/20 splits. The first split kept 2,500 in the development pool and held out 625. The second split made 2,000 training rows and 500 preview rows. The trainer gets a default system message plus user and assistant fields. The validator checks exact split membership and duplicate-free prompts. The generator produced byte-identical outputs when rerun.")
    text(s, "Shuffle after deduplication with seed 42.", .8, 1.61, 11.5, .43, size=21, color=MUTED)
    segments = [(2000, TEAL, "Training"), (500, BLUE_GREY, "Preview"), (625, LIGHT_TEAL, "Held out")]
    x = .82
    for count, color, label in segments:
        width = 11.70 * count / 3125
        rect(s, x, 2.34, width, 1.31, color)
        ink = INK if label == "Held out" else WHITE
        text(s, f"{count:,}", x+.14, 2.58, width-.23, .52, size=26, color=ink, bold=True)
        text(s, label, x+.14, 3.13, width-.23, .36, size=16, color=ink)
        x += width
    rect(s, .82, 4.18, 9.36, .038, TEAL)
    text(s, "2,500 development prompts", .82, 4.42, 7, .55, size=23, bold=True)
    text(s, "Preview rows carried the same default system message as training rows.", .82, 5.37, 11.65, .55, size=20, color=MUTED)

    s = slide_for(deck, "One epoch of LoRA on 2,000 examples", f"2:30  Describe the 32-train/8-preview smoke run, then start the full experiment from the original weights. One epoch lets every training example participate while keeping the run practical. Explain the stop-marker bug and the fixed 24-token preview budget. The train loss reported by the final log was {train['train_loss']:.6f}. The processing time shown includes previews and training, before the separate export. The following command was executed.\n{train['command']}")
    rect(s, .79, 1.62, 11.73, 2.1, INK)
    text(s, 'PCIS_PREVIEW_MAX_TOKENS=24 ilab model train \\\n  --pipeline simple --device cuda --num-epochs 1 \\\n  --model-path "$MODEL" --data-path "$DATA" --input-dir "$DATA"', 1.05, 1.98, 11.27, 1.38, size=17, color=WHITE, face=MONO)
    text(s, "MODEL = models/tinyllama-hf    DATA = data/linux-input", .82, 3.92, 11.42, .48, size=17, color=MUTED, face=MONO)
    detail(s, "MEAN TRAINING LOSS", f"{train['train_loss']:.3f}", .83, 4.68, 4.7)
    detail(s, "TRAINER WALL TIME", duration(train["wall_seconds"]), 6.25, 4.68, 5.8)
    note(s, "The smoke run checked the GPU path, GGUF export and local serving before the full run.")

    s = slide_for(deck, "The scoring rule was strict exact match", "1:30  Explain that both GGUFs were served one at a time with the same chat template and system message. Each used the same 625 prompts, in the same order, with temperature zero and up to 24 generated tokens. Compare the whole trimmed reply with the expected initials. A punctuation suffix, lowercase letters, or a long explanation fails the rule. Request failures are kept separately from wrong model replies.")
    text(s, "Trim outer whitespace. Compare the entire reply to the label.", .82, 1.67, 11.6, .62, size=25)
    rect(s, .82, 2.62, 11.68, .025, LINE)
    for y, answer, match in ((2.92, '" CFEQFP "', True), (3.68, '"CFEQFP."', False), (4.44, '"cfeqfp"', False)):
        text(s, answer, .90, y, 5.5, .49, size=24, face=MONO, bold=True)
        text(s, "Correct" if match else "Incorrect", 7.57, y+.03, 4.0, .48, size=22, color=TEAL if match else MUTED, bold=match)
    note(s, "Same chat template and system prompt. Temperature 0. At most 24 new tokens.")

    if delta > 0:
        result_title = "Fine-tuning improved held-out accuracy"
    elif delta < 0:
        result_title = "Held-out accuracy fell after fine-tuning"
    else:
        result_title = "Held-out accuracy was unchanged"
    s = slide_for(deck, result_title, f"2:30  Read all three metrics for both rows. The observed accuracy change was {delta:+.2f} percentage points. The paired results count {report['transitions']['tuned_only']} improvements and {report['transitions']['baseline_only']} regressions. The holdout is drawn from the same source as training, so this measurement applies to these TinyStories openings and this scoring rule.")
    for i, (label, result, color) in enumerate((("Original", original, BLUE_GREY), ("Fine-tuned", tuned, TEAL))):
        y = 1.62 + i*1.65
        acc = result["accuracy_percent"]
        text(s, label, .84, y, 4.1, .47, size=25, bold=True)
        text(s, f"{result['correct']} correct / {result['tested']} tested", 4.60, y+.08, 4.5, .39, size=17, color=MUTED)
        text(s, f"{acc:.2f}%", 9.67, y-.06, 2.83, .62, size=31, color=color, bold=True)
        rect(s, .85, y+.65, 11.65, .32, LINE)
        if acc:
            rect(s, .85, y+.65, 11.65*acc/100, .32, color)
    text(s, f"{delta:+.2f} percentage points", .84, 5.18, 11.62, .76, size=36, color=TEAL, bold=True)
    note(s, "Bar length represents exact-match accuracy on the same 625 held-out prompts.")

    example = report["example"]
    fail = report["failure_example"]
    diagnosis = report["format_diagnostic"]
    topic = "The fine-tuned model often added a marker"
    last_notes = f"2:30  Read the six words aloud and compare their expected initials with the genuine responses. The original reply was {example['baseline_reply']!r}. The fine-tuned reply was {example['tuned_reply']!r}. "
    if fail:
        last_notes += f"A prompt both missed was {fail['prompt']!r} (expected {fail['expected']!r}). Its replies were {fail['baseline_reply']!r} and {fail['tuned_reply']!r}. "
    last_notes += (
        "The simple trainer puts the literal <|endoftext|> after each target. TinyLlama's EOS "
        "is </s>, so the marker can appear as ordinary output text. The prefix counts describe "
        "reply formatting after scoring. The official score still uses the whole reply. "
        "InstructLab also needed a project-local multi-token stop fix and a separate GGUF export "
        "from merged weights with the original tokenizer. Related TinyStories openings remain a "
        "limitation. For a follow-up, align the training terminator with the model EOS. "
        "Leave time for questions."
    )
    s = slide_for(deck, topic, last_notes)
    text(s, example["prompt"], .83, 1.68, 11.67, .61, size=21, face=MONO, bold=True)
    for y, label, reply in (
        (2.57, "Expected", example["expected"]),
        (3.20, "Original", excerpt(example["baseline_reply"])),
        (3.83, "Fine-tuned", excerpt(example["tuned_reply"])),
    ):
        text(s, label, .84, y, 2.06, .4, size=17, color=MUTED, bold=True)
        text(s, reply, 2.98, y-.02, 9.5, .47, size=17, face=MONO, color=TEAL if label == "Fine-tuned" else INK)
    rect(s, .83, 4.62, 11.67, .022, LINE)
    text(s, f"{diagnosis['tuned_expected_prefix']} / {tuned['tested']} replies began with the six expected letters.", .84, 4.88, 11.54, .51, size=22, bold=True)
    text(s, f"{diagnosis['tuned_expected_prefix_then_training_marker']} / {tuned['tested']} put <|endoftext|> immediately after them.", .84, 5.46, 11.54, .51, size=22, color=TEAL, bold=True)
    note(s, "The trainer used a literal marker. TinyLlama's end-of-sequence token is </s>.")

    return deck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, default=Path("runs/comparison/summary.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(report).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
