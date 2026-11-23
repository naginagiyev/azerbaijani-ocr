import pytest
import numpy as np
from PIL import Image
from azocr import paths, charset
from azocr.data.synth import generate, text as synth_text
from azocr.data.synth.degrade import degrade_image, to_output_height

needs_assets = pytest.mark.skipif(
    not (paths.font_manifest.exists() and paths.sentences_path.exists()), reason="fonts or sentences missing")

CONFIG = {
    "length_quantiles": [10, 20, 40],
    "text": {"sentence_start": 0.5, "word_tail": 0.3, "line_hyphen": 1.0, "all_caps": 0.0, "list_prefix": 0.5,
             "latin_word": 0.5, "spans": {"paren": 0.5, "guillemet": 0.5}, "marks": {":": 0.5},
             "tokens": {"percent": 0.5, "numero": 0.5}},
}
SENTENCES = ["Azərbaycan dilində çoxlu gözəl kitablar yazılmışdır.", "Müəllim tələbələrə yeni mövzunu izah etdi."]

def test_az_upper_handles_dotted_and_dotless_i():
    assert synth_text.az_upper("ipək qışda") == "İPƏK QIŞDA"

def test_clean_sentence_fixes_spaces_and_drops_spaced_letters():
    assert synth_text.clean_sentence("Salam,  dünya.") == "Salam, dünya."
    assert synth_text.clean_sentence("Rə b i .") == ""

def test_split_point_is_inside_word_before_a_consonant_vowel_pair():
    point = synth_text.split_point("kitablar", np.random.default_rng(0))
    assert 2 <= point <= 6 and "kitablar"[point] not in synth_text.VOWELS

def test_split_point_rejects_words_with_punctuation():
    assert synth_text.split_point("a,bcdefg", np.random.default_rng(0)) is None

def test_sample_text_is_deterministic_and_has_no_double_spaces():
    first = synth_text.sample_text(SENTENCES, CONFIG, np.random.default_rng(5))
    second = synth_text.sample_text(SENTENCES, CONFIG, np.random.default_rng(5))
    assert first == second and "  " not in first and first

def test_degrade_keeps_size_and_output_height_scales_width():
    mask = Image.new("L", (100, 20), 0)
    settings = {"paper": [230, 240], "gray_paper": [200, 210], "gray_rate": 0, "ink": [0, 10],
                "ink_faint": [80, 90], "faint": 0, "texture": [1, 2], "tilt": 1, "blur": [0.2, 0.3],
                "noise": [1, 2], "binarize": 0, "jpeg": 1, "jpeg_quality": [80, 90], "inverted": 0,
                "upscale": ["bilinear"]}
    rng = np.random.default_rng(0)
    image = degrade_image(mask, rng, settings)
    assert image.size == (100, 20)
    assert to_output_height(image, 48, rng, settings).size == (240, 48)

@needs_assets
def test_generate_line_is_deterministic_and_stays_in_charset():
    sentences, faces, config = generate.load_inputs()
    weights = generate.face_weights(faces, config["fonts"])
    allowed = set(charset.load_charset(paths.charset_path))
    for index in range(30):
        image, text, face = generate.generate_line(index, 0, sentences, faces, weights, config, {})
        again, text_again, _ = generate.generate_line(index, 0, sentences, faces, weights, config, {})
        assert text == text_again and np.array_equal(np.asarray(image), np.asarray(again))
        assert image.height == 48 and set(text) <= allowed
