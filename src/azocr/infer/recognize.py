import json
import numpy as np
import onnxruntime as ort
from pathlib import Path
from azocr.decode.greedy import ctc_greedy
from azocr.infer.preprocess import normalize, pad_batch, resize_line

class Recognizer:
    def __init__(self, model_path, threads=1):
        model_path = Path(model_path)
        card = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
        self.itos, self.height, self.stride = card["itos"], card["height"], card["stride"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def read(self, image):
        array = np.asarray(resize_line(image, self.height))
        batch, frames = pad_batch([array], self.stride)
        logits = self.session.run(None, {"image": normalize(batch)})[0][0]
        return ctc_greedy(logits[:frames[0]], self.itos)

    def read_batch(self, images, batch_size=16):
        arrays = [np.asarray(resize_line(image, self.height)) for image in images]
        order = np.argsort([array.shape[1] for array in arrays], kind="stable")
        texts = [""] * len(arrays)
        for start in range(0, len(order), batch_size):
            part = order[start:start + batch_size]
            batch, frames = pad_batch([arrays[i] for i in part], self.stride)
            logits = self.session.run(None, {"image": normalize(batch)})[0]
            for row, index in enumerate(part):
                texts[index] = ctc_greedy(logits[row][:frames[row]], self.itos)
        return texts
