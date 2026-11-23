import json
import time
import argparse
import polars as pl
import multiprocessing
from pathlib import Path
from azocr import paths, charset
from azocr.data import shards

def build_part(job):
    source_path, rows, stem, height = job
    itos = charset.load_charset(paths.charset_path)
    frame = pl.read_parquet(source_path, columns=["image"] if rows else ["image", "text"])
    payloads = frame["image"].struct.field("bytes")
    if rows:
        lines = ((payloads[row], text) for row, text in rows)
    else:
        lines = zip(payloads, frame["text"])
    count = shards.write_pack(stem, lines, height, itos)
    print("part", Path(stem).name, count, flush=True)
    return count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn real and synthetic lines into training packs.")
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--splits", type=Path, default=paths.interim_dir / "splits.parquet")
    parser.add_argument("--lines-dir", type=Path, default=paths.lines_dir)
    parser.add_argument("--synth-dir", type=Path, nargs="+", default=[paths.synth_dir])
    parser.add_argument("--output", type=Path, default=paths.packs_dir / "h32")
    parser.add_argument("--work-dir", type=Path, default=paths.packs_dir / "work")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    splits = pl.read_parquet(args.splits)
    jobs, groups = [], {"real-train": [], "real-val": [], "synth": []}
    for split, name in [("train", "real-train"), ("val", "real-val")]:
        part = splits.filter(pl.col("split") == split)
        for shard in sorted(part["shard"].unique().to_list()):
            selected = part.filter(pl.col("shard") == shard).sort("row")
            rows = list(zip(selected["row"].to_list(), selected["text"].to_list()))
            stem = str(args.work_dir / f"part-{name}-{shard.split('.')[0]}")
            jobs.append((args.lines_dir / "data" / shard, rows, stem, args.height))
            groups[name].append(stem)
    synth_files = sorted(path for folder in args.synth_dir for path in folder.glob("synth-*.parquet"))
    for path in synth_files:
        stem = str(args.work_dir / f"part-{path.stem}")
        jobs.append((path, None, stem, args.height))
        groups["synth"].append(stem)
    with multiprocessing.get_context("spawn").Pool(multiprocessing.cpu_count()) as pool:
        counts = pool.map(build_part, jobs, chunksize=1)
    manifest = {"height": args.height, "charset_classes": len(charset.load_charset(paths.charset_path)), "packs": {}}
    for name, stems in groups.items():
        manifest["packs"][name] = shards.merge_packs(stems, str(args.output / name))
        for part in stems:
            Path(f"{part}.bin").unlink()
            Path(f"{part}.npz").unlink()
    manifest["minutes"] = round((time.time() - start_time) / 60, 1)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)
