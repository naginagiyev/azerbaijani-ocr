import sys
import json
import tempfile
import numpy as np
from pathlib import Path
from azocr.eval.benchspeed import bench, make_inputs

WIDTHS = [200, 400, 800]
THREADS = [1, 4]

models_dir, output_path = Path(sys.argv[1]), Path(sys.argv[2])
models = {path.stem: path for path in sorted(models_dir.glob("*.onnx"))}
rows = []
with tempfile.TemporaryDirectory() as folder:
    for name, path in models.items():
        card_path = path.with_suffix(".json")
        height = json.loads(card_path.read_text(encoding="utf-8"))["height"] if card_path.exists() else 48
        array = np.random.default_rng(0).uniform(-1, 1, (1, 1, height, max(WIDTHS))).astype(np.float32)
        inputs_path = Path(folder) / f"inputs-{height}.npz"
        np.savez(inputs_path, **make_inputs(array, WIDTHS))
        for threads in THREADS:
            result = bench("onnx", path, inputs_path, threads)
            rows.append({"model": name, "height": height, **result})
            print(name, threads, {width: round(value["median_ms"], 1) for width, value in result["widths"].items()},
                  "mb", round(result["model_mb"], 2), "rss", round(result["peak_rss_mb"]), flush=True)
output_path.write_text(json.dumps({"widths": WIDTHS, "rows": rows}, indent=2) + "\n", encoding="utf-8")
