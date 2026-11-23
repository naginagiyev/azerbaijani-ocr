import io
import numpy as np
import polars as pl
from PIL import Image
from pathlib import Path
from azocr import charset
from azocr.data import audit, filter as line_filter

def test_homoglyph_repair_fixes_lookalikes_only():
    assert line_filter.repair_homoglyphs("sеkrеtin") == "sekretin"
    assert line_filter.repair_homoglyphs("әlа") == "əla"
    assert line_filter.has_cyrillic(line_filter.repair_homoglyphs("пәнҹәрә"))

def test_ctc_required_adds_blank_between_repeats():
    assert line_filter.ctc_required("abc") == 3
    assert line_filter.ctc_required("ssaat") == 7

def test_normalize_for_matching_ignores_case_and_punctuation():
    assert line_filter.normalize_for_matching("Salam, Dünya!") == "salamdünya"

def test_select_chars_keeps_az_letters_and_drops_rare_and_cyrillic():
    chars = charset.select_chars({"a": 500, "#": 3, "@": 200, "д": 900}, 100)
    assert "@" in chars and "#" not in chars and "д" not in chars and "Ğ" in chars

def test_charset_round_trip_has_blank_first(tmp_path):
    path = Path(tmp_path) / "charset.json"
    charset.save_charset(path, ["a", "ə"], 1, 100)
    itos = charset.load_charset(path)
    assert itos == [charset.BLANK, "a", "ə"]
    assert charset.encode("əa", itos) == [2, 1]

def test_book_groups_merge_only_with_enough_shared_lines():
    pairs = {("a", "b"): 5, ("b", "c"): 1}
    groups = audit.book_groups(["a", "b", "c"], pairs, 3)
    assert groups["a"] == groups["b"] and groups["c"] != groups["a"]

def test_shared_book_pairs_ignores_short_lines():
    frame = pl.DataFrame({"text": ["bu çox uzun bir sətirdir", "bu çox uzun bir sətirdir", "qısa", "qısa"],
                          "book": ["a", "b", "a", "b"]})
    assert audit.shared_book_pairs(frame, 10) == {("a", "b"): 1}

def test_split_groups_keeps_shared_groups_in_train():
    frame = pl.DataFrame({"group": ["a"] * 200 + ["b"] * 200 + ["c"] * 200 + ["c"] * 200,
                          "book": ["a"] * 200 + ["b"] * 200 + ["c"] * 200 + ["d"] * 200})
    result = audit.split_groups(frame, 200, 1, 0)
    assert set(result.filter(pl.col("group") == "c")["split"]) == {"train"}
    assert result["split"].n_unique() == 3

def test_ctc_feasibility_counts_lines_with_enough_steps():
    result = audit.ctc_feasibility(["ab", "abcdefgh"], [40, 40], [48], [4])
    assert result["h48_s4"] == 1.0
    assert audit.ctc_feasibility(["ab", "abcdefgh"], [40, 8], [48], [4])["h48_s4"] == 0.5

def test_index_parquet_reads_image_columns(tmp_path):
    pixels = np.tile(np.arange(100, dtype=np.uint8), (48, 1))
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    path = Path(tmp_path) / "shard.parquet"
    pl.DataFrame({"image": [{"bytes": buffer.getvalue(), "path": "x.png"}], "text": ["a"],
                  "script": ["az_latin"], "book": ["b"]}).write_parquet(path)
    index, histogram = audit.index_parquet(path)
    assert (index["width"][0], index["height"][0]) == (100, 48)
    assert histogram.sum() == 4800 and len(index["image_hash"][0]) == 24
