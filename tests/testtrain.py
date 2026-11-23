import io
import json
import torch
import numpy as np
import polars as pl
from PIL import Image
from azocr import paths, charset
from azocr.data import shards
from azocr.train.loop import run
from azocr.train.recipes import run_recipes
from azocr.data.synth import text as synth_text
from azocr.train.batches import LineBatches, plan_epoch
from azocr.models.tinycrnn import build_model, TinyCRNN
from azocr.infer.preprocess import PAD, pad_batch, resize_line

ITOS = ["<blank>", "a", "b", "\\"]

def png_line(width, height=48, shade=100):
    array = np.full((height, width), 255, np.uint8)
    array[10:30, 5:width - 5] = shade
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()

def write_lines(tmp_path, name, count, height=16):
    lines = [(png_line(60 + i * 8, shade=20 + i), "ab\\" * (1 + i % 3)) for i in range(count)]
    shards.write_pack(tmp_path / name, lines, height, ITOS)
    return lines

def test_charset_keeps_old_ids_and_adds_backslash_last():
    itos = charset.load_charset(paths.charset_path)
    assert len(itos) == 103 and itos[0] == charset.BLANK and itos[-1] == "\\" and itos[-2] == "№"

def test_backslash_rate_uses_no_random_numbers_when_absent():
    settings = {"spans": {}, "marks": {}, "tokens": {}, "latin_word": 0, "list_prefix": 0}
    used, expected = np.random.default_rng(0), np.random.default_rng(0)
    synth_text.add_symbols(["bir", "iki"], settings, used)
    expected.integers(1, 1000), expected.integers(1, 100), expected.integers(1, 100), expected.integers(1, 100)
    expected.random(), expected.random()
    assert used.bit_generator.state == expected.bit_generator.state
    words = synth_text.add_symbols(["bir", "iki"], {**settings, "backslash": 1}, np.random.default_rng(0))
    assert "\\" in " ".join(words)

def test_pack_returns_same_pixels_and_labels_after_merge(tmp_path):
    lines = write_lines(tmp_path, "one", 3)
    write_lines(tmp_path, "two", 2)
    info = shards.merge_packs([str(tmp_path / "one"), str(tmp_path / "two")], str(tmp_path / "all"))
    pack = shards.LinePack(tmp_path / "all")
    assert info["lines"] == len(pack) == 5 and pack.height == 16
    expected = np.asarray(resize_line(Image.open(io.BytesIO(lines[1][0])), 16))
    assert np.array_equal(pack.read([1])[0], expected)
    assert charset_text(pack.label(1)) == lines[1][1]
    assert charset_text(pack.label(3)) == "ab\\"

def charset_text(ids):
    return "".join(ITOS[i] for i in ids)

def test_pad_batch_adds_white_right_pad_and_counts_frames():
    arrays = [np.zeros((8, 20), np.uint8), np.zeros((8, 30), np.uint8)]
    batch, frames = pad_batch(arrays, 4)
    assert batch.shape == (2, 1, 8, 48) and batch.shape[3] % 4 == 0
    assert frames.tolist() == [(20 + PAD) // 4, (30 + PAD) // 4]
    assert batch[0, 0, 0, 20] == 255 and batch[1, 0, 0, 29] == 0

def test_plan_epoch_is_repeatable_mixes_sources_and_groups_widths():
    widths = [np.arange(100, 1100), np.arange(100, 1100)[::-1]]
    plan = plan_epoch(widths, [0.75, 0.25], 800, 8, 0, 3)
    again = plan_epoch(widths, [0.75, 0.25], 800, 8, 0, 3)
    assert all(np.array_equal(a, b) for a, b in zip(plan, again))
    picked = np.concatenate(plan)
    assert abs((picked[:, 0] == 0).mean() - 0.75) < 0.02 and len(picked) == 800
    spread = [np.ptp([widths[source][index] for source, index in batch]) for batch in plan]
    assert np.median(spread) < 150

def test_line_batches_returns_matching_targets(tmp_path):
    write_lines(tmp_path, "one", 4)
    pack = shards.LinePack(tmp_path / "one")
    batch = np.array([[0, 0], [0, 1]])
    images, frames, targets, sizes = LineBatches([pack], [batch], 4)[0]
    assert images.shape[0] == 2 and len(frames) == 2 and sizes.tolist() == [3, 6] and len(targets) == 9

def test_tiny_model_has_about_one_million_parameters_and_stride_four():
    config = json.loads((paths.model_configs_dir / "tiny1m.json").read_text(encoding="utf-8"))
    model = build_model(config, 103, 32)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert 0.8e6 < parameters < 1.3e6 and model.stride == 4
    assert model(torch.zeros(2, 1, 32, 80)).shape == (2, 20, 103)

def tiny_config(tmp_path):
    return {"run_id": "test", "seed": 0, "height": 16, "sources": [{"pack": "one", "weight": 1}], "eval": ["one"],
            "select": "one", "lines_per_epoch": 12, "epochs": 2, "batch_size": 2, "lr": 0.001, "weight_decay": 0.01,
            "warmup_steps": 2, "clip": 5, "ema_decay": 0.9, "workers": 0, "amp": False, "log_steps": 100,
            "checkpoint_steps": 100, "max_minutes": 5,
            "model": {"channels": [4, 8, 8], "strides": [[2, 2], [2, 2]], "hidden": 8, "layers": 1, "dropout": 0.1},
            "augment": {"contrast": [0.8, 1.1], "brightness": 0.1, "blur": 0.5, "noise": 0.03, "shear": 0.05, "shift": 0.05}}

def test_stopping_and_resuming_gives_the_same_model_as_one_run(tmp_path):
    write_lines(tmp_path, "one", 12)
    config = tiny_config(tmp_path)
    run(config, tmp_path, tmp_path / "straight", ITOS)
    stopped = run({**config, "stop_step": 4}, tmp_path, tmp_path / "split", ITOS)
    assert stopped["status"] == "stopped_early" and stopped["position"]["step"] == 4
    resumed = run(config, tmp_path, tmp_path / "split", ITOS, resume=tmp_path / "split" / "latest.pt")
    assert resumed["status"] == "finished" and resumed["position"]["step"] == 12
    first = torch.load(tmp_path / "straight" / "latest.pt", weights_only=True)
    second = torch.load(tmp_path / "split" / "latest.pt", weights_only=True)
    for key in ["model", "ema"]:
        for name, value in first[key].items():
            assert torch.equal(value, second[key][name]), name

def test_recipes_add_the_extra_run_only_when_a_listed_run_wins(tmp_path):
    write_lines(tmp_path, "one", 12)
    config = {**tiny_config(tmp_path), "lines_per_epoch": 4}
    plan = {"epochs": 1, "max_minutes": 5, "runs": [{"run_id": "a"}, {"run_id": "b"}], "extra": {"run_id": "c"},
            "add_if_best": ["a", "b"]}
    results = run_recipes(config, plan, tmp_path, tmp_path / "out", ITOS)
    assert [result["run_id"] for result in results] == ["a", "b", "c"]
    assert json.loads((tmp_path / "out" / "a" / "predictions.json").read_text(encoding="utf-8"))[0]["ref"]
    assert len(json.loads((tmp_path / "out" / "recipes.json").read_text(encoding="utf-8"))) == 3
    results = run_recipes(config, {**plan, "add_if_best": []}, tmp_path, tmp_path / "skip", ITOS)
    assert [result["run_id"] for result in results] == ["a", "b"]

def test_pack_view_reads_only_its_lines_and_training_accepts_a_fold(tmp_path):
    write_lines(tmp_path, "one", 12)
    np.save(tmp_path / "one-folds.npy", np.array([0, 1] * 6, np.int8))
    view = shards.open_source(tmp_path, {"pack": "one", "fold": 1})
    pack = shards.LinePack(tmp_path / "one")
    assert len(view) == 6 and np.array_equal(view.read([2])[0], pack.read([5])[0])
    assert np.array_equal(view.label(2), pack.label(5))
    config = {**tiny_config(tmp_path), "sources": [{"pack": "one", "weight": 1, "fold": 1}], "lines_per_epoch": 6}
    assert run(config, tmp_path, tmp_path / "fold", ITOS)["status"] == "finished"

def test_clean_source_drops_lines_and_uses_fixed_labels(tmp_path):
    write_lines(tmp_path, "one", 6)
    np.save(tmp_path / "pick.npy", np.array([1, 2, 4]))
    pl.DataFrame({"index": [2, 4], "action": ["fix", "drop"], "text": ["ba", None]}).write_parquet(tmp_path / "clean.parquet")
    view = shards.open_source(tmp_path, {"pack": "one", "subset": "pick.npy", "clean": "clean.parquet"}, ITOS)
    old = shards.open_source(tmp_path, {"pack": "one", "subset": "pick.npy"}, ITOS)
    assert len(view) == 2 and len(old) == 3
    assert charset_text(view.label(1)) == "ba" and charset_text(view.label(0)) == charset_text(old.label(0))
