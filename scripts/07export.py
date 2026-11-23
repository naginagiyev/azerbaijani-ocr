import json
import torch
import argparse
import numpy as np
import onnxruntime as ort
from PIL import Image
from pathlib import Path
from azocr import paths
from azocr.eval import metrics
from azocr.data.shards import LinePack
from azocr.export.verify import compare
from azocr.export.toonnx import export_onnx
from azocr.infer.recognize import Recognizer
from azocr.models.tinycrnn import build_model
from azocr.export.quantize import quantize_full
from azocr.infer.preprocess import normalize, pad_batch

parser = argparse.ArgumentParser(description="Export a trained model to float and INT8 ONNX and check both.")
parser.add_argument("--checkpoint", type=Path, default=paths.artifacts_dir / "runs" / "tiny2m" / "best.pt")
parser.add_argument("--name", default="tiny2m")
parser.add_argument("--packs", type=Path, default=paths.packs_dir / "h32")
parser.add_argument("--output", type=Path, default=paths.artifacts_dir / "models")
parser.add_argument("--calibration-lines", type=int, default=500)
parser.add_argument("--check-lines", type=int, default=300)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
config, itos = state["config"], state["itos"]
model = build_model(config["model"], len(itos), config["height"]).eval()
model.load_state_dict(state["model"])
card = {"name": args.name, "itos": itos, "height": config["height"], "stride": model.stride}

train = LinePack(args.packs / "real-train")
val = LinePack(args.packs / "real-val")
calibration = train.read(range(min(args.calibration_lines, len(train))))
check = list(range(min(args.check_lines, len(val))))
check_arrays = val.read(check)
refs = ["".join(itos[i] for i in val.label(index)) for index in check]

fp32_path = args.output / f"{args.name}-fp32.onnx"
int8_path = args.output / f"{args.name}-int8.onnx"
export_onnx(model, fp32_path, config["height"])
quantize_full(fp32_path, int8_path, [normalize(pad_batch([array], model.stride)[0]) for array in calibration])
inputs, frames = [], []
for array in check_arrays:
    batch, frame = pad_batch([array], model.stride)
    inputs.append(normalize(batch))
    frames.append(int(frame[0]))
session = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
parity, _, _ = compare(model, session, inputs, itos, frames)

report = {"torch_vs_onnx": parity}
for path in [fp32_path, int8_path]:
    path.with_suffix(".json").write_text(json.dumps(card, ensure_ascii=False) + "\n", encoding="utf-8")
    hyps = Recognizer(path).read_batch([Image.fromarray(array) for array in check_arrays])
    scores = metrics.aggregate([metrics.line_stats(ref, hyp) for ref, hyp in zip(refs, hyps)])
    report[path.name] = {"mb": round(path.stat().st_size / 2**20, 2), "val_cer": round(scores["cer"], 4),
                         "val_lines": len(refs)}
print(json.dumps(report, indent=2))
