import torch

def export_onnx(model, path, height, opset=17):
    dummy = torch.zeros(1, 1, height, 400)
    torch.onnx.export(
        model, dummy, str(path), input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "time"}},
        opset_version=opset, dynamo=False,
    )
