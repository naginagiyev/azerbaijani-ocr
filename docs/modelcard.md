# Model card: AzeOCR tiny2m and tiny1m

**Task:** text recognition of single printed Azerbaijani (Latin script) lines. Output: text, 102 symbols (`configs/data/charset.json`).
**Models:** Tiny-CRNN with depthwise-separable convolutions, a learned height collapse, a 1-layer bidirectional GRU and a CTC head.
Input: grayscale line resized to height 32, 16 px white padding on the right. Greedy CTC decoding.

| | tiny2m (main) | tiny1m (lite) |
|---|---|---|
| parameters | 1.70M | 1.01M |
| file (INT8 ONNX) | 5.0 MB | 2.9 MB |
| gold-test CER | 0.0049 | 0.0050 |
| gold-test diacritics CER | 0.0048 | 0.0064 |

## Training data

- 442,881 real lines from LocalDoc/azerbaijani-ocr-lines (Latin script), split by book groups; 12.5% of labels fixed and 0.5% of
  lines removed by an automatic cleaning step
  (a judge model, Tesseract and a text model; not part of this repository).
- 525,000 synthetic lines rendered with 126 OFL font faces from the project owner's sentence collection.
- Mix 50/50, 15 epochs of 400,000 lines, AdamW, cosine schedule, EMA, augmentation (contrast, blur, noise, shear, shift).

## Evaluation

Gold-test: 700 hand-verified lines from 35 books kept out of training (the baseline was trained on them). Evaluated once after the
models were frozen. Numbers: see the README.

## Intended use and limits

For digitizing printed Azerbaijani books, documents and screenshots, one line at a time. Not for page layout, Cyrillic, handwriting
or other languages. Known weak spots: Cyrillic `к` printed inside Latin text, `İ`/`I`, stray marks at line ends.

## INT8 portability

INT8 uses reduced-range (7-bit) weights. Checked to give the same accuracy on two onnxruntime builds on ARM and on x86. The plain INT8 setting broke on one build and is not used.

## Licenses

See README. The training data license (LocalDoc lines) has no license text; check it before any commercial use.
