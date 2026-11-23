import json
import numpy as np
from azocr import paths
from azocr.data.synth.render import render_mask
from azocr.data.synth.text import sample_text, take_words
from azocr.data.synth.degrade import degrade_image, to_output_height

OUTPUT_HEIGHT = 48

def load_inputs():
    sentences = paths.sentences_path.read_text(encoding="utf-8").splitlines()
    faces = json.loads(paths.font_manifest.read_text(encoding="utf-8"))["faces"]
    config = json.loads(paths.synth_config.read_text(encoding="utf-8"))
    return sentences, faces, config

def face_weights(faces, settings):
    weights = np.array([settings["category"][f["category"]] * settings["style"][f["style"]]
                        * settings["bold"].get(str(f["weight"]), 1) * settings["family"].get(f["family"], 1)
                        for f in faces], dtype=float)
    return weights / weights.sum()

def generate_line(index, seed, sentences, faces, weights, config, cache):
    rng = np.random.default_rng([seed, index])
    text = sample_text(sentences, config, rng)
    face = faces[int(rng.choice(len(faces), p=weights))]
    neighbours = [" ".join(take_words(sentences, len(text) + 10, config["text"], rng)) for _ in range(2)]
    mask = render_mask(text, neighbours, face, rng, config["render"], paths.fonts_dir, cache)
    image = degrade_image(mask, rng, config["degrade"])
    return to_output_height(image, OUTPUT_HEIGHT, rng, config["degrade"]), text, face["name"]
