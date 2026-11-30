# DeepSeek-OCR-2 — page OCR with figure extraction

A run of **DeepSeek-OCR-2** (the open 3B-class OCR vision-language model from DeepSeek AI) over one
scanned two-page spread, produced locally on a GTX 1660 with the q8_0 GGUF build and a CUDA
`llama.cpp`. The point of the demo is the second half of the output: the figures were **cut out of the
page automatically**, not cropped by hand.

## What is here

| File | What it is |
|---|---|
| [`spread.md`](spread.md) | The OCR result as Markdown: headings, numbered steps, the case text, and inline references to every figure |
| `images/00.jpg` … `images/05.jpg` | Six figures the model located and this script cropped from the original page, in document order |
| `ocr2.py` | The wrapper script that produced both: it prompts the model for grounded layout, parses the bounding boxes, crops the figures and rewrites the text |

## How it works

The model is prompted with the grounding form:

```
<image>
<|grounding|>Convert the document to markdown.
```

Instead of plain text it answers with layout tags — a label, then a box in coordinates normalised to
0–999 against the page:

```
<|ref|>image<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|>
```

`ocr2.py` parses every tag, converts the normalised coordinates back to page pixels, crops the boxes
labelled `image` into `images/NN.jpg`, drops anything smaller than 24 px so watermarks and logo
fragments do not become files, and replaces each tag with a normal Markdown image link. Text-layout
tags are stripped, so the Markdown stays clean.

Run it as:

```bash
python3 ocr2.py page.jpg -o outdir        # grounded: markdown + figures
python3 ocr2.py page.jpg -o outdir --plain # no layout, no figures, keeps headers/footers
```

## Hardware notes

- Full GPU offload of the language model and the vision projector together does **not** fit in 6 GB:
  it dies with `cudaMalloc failed: out of memory` while reserving a 1.6 GB compute buffer. The script
  therefore keeps the language model on the GPU (`-ngl 99`) and the vision encoder on the CPU
  (`--no-mmproj-offload`), which is stable and takes about 35 seconds for a two-page spread.
- Model files: `deepseek-ocr-2-q8_0.gguf` (3.13 GB) plus `mmproj-deepseek-ocr-2-q8_0.gguf` (512 MB).
  DeepSeek-OCR-2 support is in upstream `llama.cpp` (merged May 2026), so no fork is needed.

## Source material

The page is a spread (pp. 40–41) from an INF 309 Infectious Diseases practical handout, Faculty of
Medicine, Cairo University, used here as a test page because it mixes dense clinical text with five
photographs and a micrograph. The material remains the copyright of its authors; this repository is a
technical demonstration of the extraction, not a redistribution of the book.
