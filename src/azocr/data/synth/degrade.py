import io
import numpy as np
from PIL import Image, ImageFilter

FILTERS = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}

def background(height, width, paper, settings, rng):
    field = rng.normal(0, 1, (4, max(4, width // 40))).astype(np.float32)
    texture = Image.fromarray(field).resize((width, height), Image.BICUBIC)
    amplitude = rng.uniform(*settings["texture"])
    tilt = np.linspace(-1, 1, width, dtype=np.float32) * rng.uniform(-settings["tilt"], settings["tilt"])
    return paper + amplitude * np.asarray(texture) + tilt[None]

def degrade_image(mask, rng, settings):
    alpha = np.asarray(mask, np.float32) / 255
    height, width = alpha.shape
    paper = rng.uniform(*settings["gray_paper" if rng.random() < settings["gray_rate"] else "paper"])
    faint = rng.random() < settings["faint"]
    ink = rng.uniform(*settings["ink_faint" if faint else "ink"])
    pixels = background(height, width, paper, settings, rng) * (1 - alpha) + ink * alpha
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    radius = rng.uniform(*settings["blur"])
    if radius > 0.05:
        image = image.filter(ImageFilter.GaussianBlur(radius))
    pixels = np.asarray(image, np.float32)
    sigma = rng.uniform(*settings["noise"])
    pixels = pixels + rng.normal(0, sigma, pixels.shape)
    if rng.random() < settings["binarize"]:
        pixels = np.where(pixels > (paper + ink) / 2, paper, ink)
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if rng.random() < settings["jpeg"]:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(rng.uniform(*settings["jpeg_quality"])))
        image = Image.open(buffer).convert("L")
    if rng.random() < settings["inverted"]:
        image = Image.fromarray(255 - np.asarray(image))
    return image

def to_output_height(image, height, rng, settings):
    width = max(8, round(image.width * height / image.height))
    return image.resize((width, height), FILTERS[str(rng.choice(settings["upscale"]))])
