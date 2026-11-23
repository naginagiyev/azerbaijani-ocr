import numpy as np
from PIL import Image

PAD = 16
WHITE = 255

def resize_line(image, height):
    image = image.convert("L")
    if image.height != height:
        width = max(8, round(image.width * height / image.height))
        image = image.resize((width, height), Image.BILINEAR)
    return image

def pad_batch(arrays, stride):
    widths = [array.shape[1] + PAD for array in arrays]
    width = -(-max(widths) // stride) * stride
    batch = np.full((len(arrays), 1, arrays[0].shape[0], width), WHITE, np.uint8)
    for i, array in enumerate(arrays):
        batch[i, 0, :, :array.shape[1]] = array
    frames = np.array([value // stride for value in widths], np.int64)
    return batch, frames

def normalize(batch):
    return (batch.astype(np.float32) / 255 - 0.5) / 0.5
