#!/usr/bin/env python3
"""ocr2 - DeepSeek-OCR-2 page OCR through llama.cpp (GGUF), with figure extraction.

Usage:
    ocr2 PAGE.(png|jpg|jpeg|webp) [-o OUTDIR] [--plain] [--keep-boxes] [--timeout SEC]

Output (default OUTDIR = alongside the image, named after it):
    OUTDIR/PAGE.md            markdown, figures referenced as ![caption](images/00.jpg)
    OUTDIR/images/NN.jpg      cropped figures, in page order

--plain  uses the "Free OCR." prompt (no layout grounding, no figure crops).

The model runs on the GPU (llama.cpp CUDA build, -ngl 99) while the vision
encoder stays on the CPU (--no-mmproj-offload): on the 6 GB GTX 1660 a full
GPU offload dies with "cudaMalloc failed: out of memory".
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

LLAMA_DIR = Path.home() / "llama.cpp"
BIN = LLAMA_DIR / "build" / "bin" / "llama-mtmd-cli"
MODEL = Path.home() / "Models" / "DeepSeek-OCR-2-GGUF" / "deepseek-ocr-2-q8_0.gguf"
MMPROJ = Path.home() / "Models" / "DeepSeek-OCR-2-GGUF" / "mmproj-deepseek-ocr-2-q8_0.gguf"

GROUNDING_PROMPT = "<image>\n<|grounding|>Convert the document to markdown. "
PLAIN_PROMPT = "<image>\nFree OCR. "

REF_RE = re.compile(r"<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>", re.S)
LOG_LINE = re.compile(r"^\d+\.\d+\.\d+\.\d+ [IWE] ")
COORD_RE = re.compile(r"\[\s*\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")


def run_model(image: Path, prompt: str, timeout: int) -> str:
    for p in (BIN, MODEL, MMPROJ):
        if not p.exists():
            sys.exit(f"missing: {p}")
    cmd = [
        str(BIN),
        "-m", str(MODEL),
        "--mmproj", str(MMPROJ),
        "--image", str(image),
        "-p", prompt,
        "--chat-template", "deepseek-ocr",
        "--no-jinja",
        "--temp", "0",
        "--flash-attn", "off",
        "--no-warmup",
        "-n", "4096",
        "--no-mmproj-offload",
        "-ngl", "99",
    ]
    try:
        proc = subprocess.run(cmd, cwd=LLAMA_DIR, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        sys.exit(f"model timed out after {timeout}s")
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-4000:])
        sys.exit(f"llama-mtmd-cli exited {proc.returncode}")
    out = "\n".join(l for l in proc.stdout.splitlines() if not LOG_LINE.match(l))
    # drop the "loading / generating" chatter that has no timestamp prefix but is
    # never part of a document body
    noise = ("encoding mtmd batch", "chat template example", "WARN: This is an experimental CLI")
    out = "\n".join(l for l in out.splitlines() if not any(n in l for n in noise))
    return out.strip()


def crop_box(det: str):
    m = COORD_RE.search(det.replace(" ", ""))
    if not m:
        return None
    return tuple(float(v) for v in m.groups())


def extract_figures(markdown: str, image: Path, outdir: Path, keep_boxes: bool) -> tuple[str, int]:
    from PIL import Image

    page = Image.open(image).convert("RGB")
    w, h = page.size
    imgdir = outdir / "images"
    saved = 0
    counters: dict[str, int] = {}

    def repl(match):
        nonlocal saved
        label = match.group(1).strip()
        det = match.group(2)
        if label.lower().startswith("image"):
            box = crop_box(det)
            if not box:
                return ""
            x1, y1, x2, y2 = box
            # coordinates are normalised to 0-999 against the page the model saw
            px1 = max(0, min(w, int(x1 / 999 * w)))
            py1 = max(0, min(h, int(y1 / 999 * h)))
            px2 = max(0, min(w, int(x2 / 999 * w)))
            py2 = max(0, min(h, int(y2 / 999 * h)))
            pw, ph = px2 - px1, py2 - py1
            if pw < 24 or ph < 24:
                return ""  # model hallucinated a sliver; not a figure
            imgdir.mkdir(parents=True, exist_ok=True)
            name = f"{saved:02d}.jpg"
            page.crop((px1, py1, px2, py2)).save(imgdir / name, quality=95)
            saved += 1
            return f"![{label}](images/{name})"
        # a text/layout box: keep the words, drop the coordinates
        return f"[{label}]" if keep_boxes else ""

    cleaned = REF_RE.sub(repl, markdown)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip() + "\n"
    return cleaned, saved


def main() -> None:
    ap = argparse.ArgumentParser(description="OCR a page with DeepSeek-OCR-2 and extract figures.")
    ap.add_argument("image")
    ap.add_argument("-o", "--outdir", default=None)
    ap.add_argument("--plain", action="store_true", help="plain text, no layout boxes or figure crops")
    ap.add_argument("--keep-boxes", action="store_true", help="keep text-layout tags in the markdown")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    image = Path(args.image).expanduser().resolve()
    if not image.exists():
        sys.exit(f"no such image: {image}")
    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else image.parent
    outdir.mkdir(parents=True, exist_ok=True)
    md_path = outdir / (image.stem + ".md")

    prompt = PLAIN_PROMPT if args.plain else GROUNDING_PROMPT
    raw = run_model(image, prompt, args.timeout)

    if args.plain:
        md, figures = raw, 0
    else:
        md, figures = extract_figures(raw, image, outdir, args.keep_boxes)

    md_path.write_text(md, encoding="utf-8")
    header = f"{image.name} -> {md_path}  ({len(md.split())} words"
    header += f", {figures} figure{'s' if figures != 1 else ''} cropped)" if not args.plain else ")"
    print(header)


if __name__ == "__main__":
    main()
