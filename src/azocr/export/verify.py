import torch
import numpy as np
from azocr.decode.greedy import ctc_greedy

def compare(model, session, arrays, itos, frames=None):
    max_diff, mismatches, torch_texts, onnx_texts = 0.0, 0, [], []
    for i, array in enumerate(arrays):
        limit = frames[i] if frames else None
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(array))[0].numpy()
        onnx_logits = session.run(None, {"image": array})[0][0]
        max_diff = max(max_diff, float(np.abs(torch_logits - onnx_logits).max()))
        torch_texts.append(ctc_greedy(torch_logits[:limit], itos))
        onnx_texts.append(ctc_greedy(onnx_logits[:limit], itos))
        mismatches += torch_texts[-1] != onnx_texts[-1]
    report = {"lines": len(arrays), "max_abs_logit_diff": max_diff, "decode_mismatches": mismatches}
    return report, torch_texts, onnx_texts
