"""External baseline: a Qwen vision-language model (2B or 4B only) on the same photos.

Every photo goes through the same preprocessing as our own model
(``src.app.preprocess.preprocess_photo``), so the comparison differs only in the
model. The model is asked once per photo with a fixed prompt, greedy decoding, no
examples, no retries. Outputs are written as they are produced and the run resumes
if interrupted.

Run (needs ``transformers`` and a model download, which is a separate decision, see
``docs/experiment_log.md``)::

    python -m src.evaluation.qwen_baseline --manifest data/test_photos/manifest.csv \\
        --photos-dir data/test_photos --model-id <Qwen 2B or 4B instruct id> \\
        --out results/predictions/qwen.csv

Then score it with ``python -m src.evaluation.evaluate ... --normalize-external``.
The test photos are never used to pick the prompt: the prompt below is fixed before any run.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from src.app.preprocess import DEFAULT_HEIGHT, preprocess_photo, save_preprocessed

PROMPT = ("Transcribe the handwritten mathematical expression in this image into LaTeX. "
          "Output only the LaTeX code, with no explanation and no surrounding delimiters.")

OUT_COLUMNS = ["image_id", "prediction", "raw_output"]
GenerateFn = Callable[[str, str], str]  # (image_path, prompt) -> model text


def find_image(photos_dir: Path, image_id: str) -> Path:
    """The photo file for an ``image_id`` (exact name, or any extension)."""
    exact = photos_dir / image_id
    if exact.is_file():
        return exact
    matches = sorted(p for p in photos_dir.glob(f"{image_id}.*") if p.suffix.lower() != ".csv")
    if not matches:
        raise FileNotFoundError(f"no image file for {image_id} in {photos_dir}")
    return matches[0]


def clean_output(text: str) -> str:
    """Light cleanup of the raw model text: trim whitespace only. Notation rewriting is the
    job of ``normalize.normalize_external_latex`` so the raw text stays available."""
    return text.strip()


def _done_ids(out_csv: Path) -> set:
    if not out_csv.exists():
        return set()
    with open(out_csv, newline="", encoding="utf-8") as f:
        return {r["image_id"] for r in csv.DictReader(f)}


def run_baseline(manifest: Sequence[Dict[str, str]], photos_dir, generate_fn: GenerateFn,
                 out_csv, preprocessed_dir, height: int = DEFAULT_HEIGHT,
                 prompt: str = PROMPT, original_max_side: Optional[int] = None) -> int:
    """Run ``generate_fn`` over the manifest; returns the number of photos processed now.

    ``generate_fn(image_path, prompt)`` is injected so the loop is testable without a model.

    With ``original_max_side`` the model sees the original photo (upright, shrunk so its longest side
    is at most that many pixels) instead of the preprocessed image."""
    photos_dir, out_csv, preprocessed_dir = Path(photos_dir), Path(out_csv), Path(preprocessed_dir)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out_csv)
    is_new = not out_csv.exists()
    processed = 0
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
        if is_new:
            writer.writeheader()
        for row in manifest:
            image_id = row["image_id"]
            if image_id in done:
                continue
            png = preprocessed_dir / f"{Path(image_id).stem}.png"
            if original_max_side:
                _save_original(find_image(photos_dir, image_id), png, original_max_side)
            else:
                save_preprocessed(preprocess_photo(find_image(photos_dir, image_id), height=height), png)
            raw = generate_fn(str(png), prompt)
            writer.writerow({"image_id": image_id, "prediction": clean_output(raw), "raw_output": raw})
            f.flush()
            processed += 1
    return processed


def _save_original(source, png: Path, max_side: int) -> None:
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    png.parent.mkdir(parents=True, exist_ok=True)
    img.save(png)


def make_transformers_generate_fn(model_id: str, device: Optional[str] = None,
                                  max_new_tokens: int = 256) -> GenerateFn:
    """Greedy generation with a Hugging Face Qwen VL model (imported lazily).

    ``transformers`` is not in ``requirements.txt``: install it separately."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from src.app.infer import pick_device

    dev = torch.device(device) if device else pick_device()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="auto").to(dev).eval()

    @torch.no_grad()
    def generate(image_path: str, prompt: str) -> str:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": Image.open(image_path).convert("RGB")},
            {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(dev)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    return generate


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--photos-dir", required=True)
    ap.add_argument("--model-id", required=True, help="Hugging Face id of a Qwen 2B or 4B instruct VL model")
    ap.add_argument("--out", default="results/predictions/qwen.csv")
    ap.add_argument("--preprocessed-dir", default="results/preprocessed")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    ap.add_argument("--device")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--original-max-side", type=int,
                    help="give the model the original photo, shrunk to this longest side, instead of "
                         "the preprocessed image")
    args = ap.parse_args(argv)

    with open(args.manifest, newline="", encoding="utf-8") as f:
        manifest: List[Dict[str, str]] = list(csv.DictReader(f))
    generate = make_transformers_generate_fn(args.model_id, args.device, args.max_new_tokens)
    n = run_baseline(manifest, args.photos_dir, generate, args.out, args.preprocessed_dir, args.height,
                      original_max_side=args.original_max_side)
    print(f"processed {n} photos -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
