# azocr: tiny, fast OCR for Azerbaijani

azocr reads printed Azerbaijani text (Latin script) from images. The models are tiny (**5.0 MB**, or **2.9 MB** for the lite
version) and fast (**~17 ms per text line** on a single CPU thread), and they need only `numpy`, `Pillow` and `onnxruntime`.
That means they run almost anywhere: servers, laptops, phones, a Raspberry Pi, even inside a web browser.

This repository holds the code to use the models and to train them yourself.

| model | parameters | file | use it for |
|---|---|---|---|
| **tiny2m** | 1.7M | 5.0 MB | best accuracy (main model) |
| **tiny1m** | 1.0M | 2.9 MB | the weakest devices (lite model) |

## Results

Tested on 700 hand-checked lines from 35 books the models never saw, against
[LocalDoc/azerbaijani-ocr-crnn](https://huggingface.co/LocalDoc/azerbaijani-ocr-crnn), the existing open Azerbaijani OCR model:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/accuracy-dark.svg">
  <img alt="Accuracy: errors per 1,000 characters 4.9 (tiny2m), 5.0 (tiny1m), 7.1 (baseline); per 1,000 words 28.4, 28.6, 39.5; per 1,000 diacritic letters 4.8, 6.4, 15.8" src="docs/charts/accuracy-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/speed-dark.svg">
  <img alt="Size and speed: file size 5.0 MB (tiny2m), 2.9 MB (tiny1m), 32.5 MB (baseline); time per line on an x86 server 17, 10 and 197 ms; on an ARM laptop 13, 8 and 269 ms" src="docs/charts/speed-light.svg" width="100%">
</picture>

| model | file | CER | WER | diacritics CER | x86 server, 1 thread | ARM laptop, 1 thread |
|---|---|---|---|---|---|---|
| LocalDoc CRNN | 32.5 MB | 0.0071 | 0.0395 | 0.0158 | 197 ms | 269 ms |
| **azocr tiny2m INT8** | **5.0 MB** | **0.0049** | **0.0284** | **0.0048** | **17 ms** | **13 ms** |
| **azocr tiny1m INT8** | **2.9 MB** | **0.0050** | **0.0286** | **0.0064** | **10 ms** | **8 ms** |

Both models make about 30% fewer character errors than the baseline (paired 95% confidence interval clearly below zero),
tiny2m makes 3 times fewer errors on letters like ə, ş, ğ and ı, and both read a line 12 to 33 times faster. Times are for one
typical book line. More detail: [docs/modelcard.md](docs/modelcard.md).

## Quick start

1. Download the models from the [latest release](https://github.com/naginagiyev/azerbaijani-ocr/releases/latest):
   `tiny2m-int8.onnx` and `tiny2m-int8.json` (or the `tiny1m` pair). Keep each `.onnx` next to its `.json` card.
2. Install the package (from the release wheel, or straight from this repository):

```
pip install git+https://github.com/naginagiyev/azerbaijani-ocr
```

3. Read a line:

```
python -m azocr line.png --model tiny2m-int8.onnx
```

```python
from PIL import Image
from azocr.infer.recognize import Recognizer

recognizer = Recognizer("tiny2m-int8.onnx")
print(recognizer.read(Image.open("line.png")))
print(recognizer.read_batch([Image.open(path) for path in ["a.png", "b.png"]]))
```

Whole pages (clean, single column): `python -m azocr page.png --page --model tiny2m-int8.onnx`. Use `--threads 4` for more speed.

**Browser demo** (runs on your device, nothing is uploaded): clone this repository, put the four `tiny2m-int8` and `tiny1m-int8`
files in a `models/` folder, run `python scripts/demo.py` and open http://127.0.0.1:8766.

## Train your own model

The training setup is managed with [uv](https://docs.astral.sh/uv/). A GPU is strongly recommended for step 8.

```
uv sync --extra train --extra dev
```

| step | command | what it does |
|---|---|---|
| 1 | `uv run hf download LocalDoc/azerbaijani-ocr-lines --repo-type dataset --local-dir data/raw/lines`<br>`uv run hf download LocalDoc/azerbaijani-ocr-benchmark --repo-type dataset --local-dir data/raw/benchmark` | download the real text lines and the benchmark (about 8 GB) |
| 2 | `uv run python scripts/01index.py` | index every line image |
| 3 | `uv run python -X utf8 scripts/02split.py` | clean the labels (Cyrillic look-alikes, bad crops, duplicates, benchmark overlap) and split by book into train and validation |
| 4 | `uv run python scripts/03fonts.py` | download the 126 Google Fonts faces used for synthetic lines |
| 5 | put Azerbaijani sentences, one per line, in `data/interim/sentences.txt` | text for the synthetic lines (any large, clean text collection works) |
| 6 | `uv run python scripts/04synth.py --shards 20`<br>`uv run python scripts/04synth.py --first 20 --shards 1 --backslash 0.3` | render 525,000 synthetic lines with realistic paper, ink, blur and noise |
| 7 | `uv run python scripts/05packs.py` | pack real and synthetic lines into compact training files |
| 8 | `uv run python scripts/06train.py --plan configs/train/tiny2m.json` | train (15 epochs, 50% real and 50% synthetic lines) |
| 9 | `uv run python scripts/07export.py --checkpoint artifacts/runs/tiny2m/best.pt --name tiny2m` | export to ONNX, shrink to INT8 and check both against the PyTorch model |
| 10 | `uv run python scripts/08speed.py artifacts/models results/speed.json` | measure speed |

For the lite model use `configs/train/tiny1m.json` and `--name tiny1m`. The released models were trained the same way, with
two extras that are not part of this repository: about 12.5% of the real labels were corrected by an automatic cleaning step,
and the best epoch was picked on a hand-checked set. Without them, expect slightly more errors.

Tests: `uv run pytest`.

## How it works

A Tiny-CRNN: depthwise-separable convolutions read the line image (keeping the vertical position, so marks above and below
letters survive), a 1-layer bidirectional GRU reads the sequence in both directions, and a CTC head writes the text. The line is
scaled to 32 pixels high; the model makes one prediction every 4 pixels of width. It is exported to ONNX and quantized to INT8
with reduced-range weights, which give the same results on different CPUs and onnxruntime builds.

## Limitations

- Built for **single text lines**. A simple page mode cuts clean single-column pages into lines; two columns, tables, pictures and curved pages are not handled.
- Printed Azerbaijani in Latin script only. Cyrillic, handwriting and other languages are out of scope.
- Symbols the models do not know: `@ # _ < > ~ ^ { } × ₼ $ €`, the `ä` of the 1991–1992 alphabet, `§`, curly quotes and `–`.
  A symbol that is missing is read as the closest known one (curly quotes come out as `"`, `–` as `-`).
- Books that print a Cyrillic `к` in Latin text often come out as `K` (the most common remaining error).
- Lines that are unreadable, very messy, or contain subscripts or superscripts were left out of the test set.

## Credits and licenses

- Training data and baseline: [LocalDoc/azerbaijani-ocr-lines](https://huggingface.co/datasets/LocalDoc/azerbaijani-ocr-lines)
  (license field "other", no license text), LocalDoc/azerbaijani-ocr-benchmark (CC-BY-4.0) and
  [LocalDoc/azerbaijani-ocr-crnn](https://huggingface.co/LocalDoc/azerbaijani-ocr-crnn) (CC-BY-4.0).
- Synthetic lines: Google Fonts faces, all under the SIL Open Font License.
