import json
import torch
import numpy as np
from PIL import Image
from azocr.decode.greedy import ctc_greedy
from azocr.export.toonnx import export_onnx
from azocr.infer.recognize import Recognizer
from azocr.models.tinycrnn import build_model
from azocr.infer.preprocess import normalize, pad_batch, resize_line

ITOS = ["<blank>", "a", "b", "ə"]
CONFIG = {"channels": [4, 8, 8], "strides": [[2, 2], [2, 2]], "hidden": 8, "layers": 1, "dropout": 0.0}

def lines():
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 255, (48, width), dtype=np.uint8)) for width in [60, 140, 95, 200]]

def make_model(tmp_path):
    torch.manual_seed(0)
    model = build_model(CONFIG, len(ITOS), 16).eval()
    path = tmp_path / "model.onnx"
    export_onnx(model, path, 16)
    path.with_suffix(".json").write_text(json.dumps({"itos": ITOS, "height": 16, "stride": model.stride}), encoding="utf-8")
    return model, path

def test_onnx_runtime_matches_torch_logits_and_text(tmp_path):
    model, path = make_model(tmp_path)
    recognizer = Recognizer(path)
    for image in lines():
        batch, frames = pad_batch([np.asarray(resize_line(image, 16))], model.stride)
        inputs = normalize(batch)
        with torch.no_grad():
            expected = model(torch.from_numpy(inputs)).numpy()
        actual = recognizer.session.run(None, {"image": inputs})[0]
        assert np.abs(expected - actual).max() < 1e-4
        assert recognizer.read(image) == ctc_greedy(expected[0][:frames[0]], ITOS)

def test_batch_reading_gives_the_same_text_as_one_by_one(tmp_path):
    model, path = make_model(tmp_path)
    recognizer = Recognizer(path)
    images = lines()
    assert recognizer.read_batch(images, batch_size=3) == [recognizer.read(image) for image in images]
