import io
import argparse
import polars as pl
import multiprocessing
from azocr import paths
from azocr.data.synth import generate

SHARD_LINES = 25000

def make_shard(job):
    shard, seed, backslash = job
    sentences, faces, config = generate.load_inputs()
    if backslash:
        config["text"]["backslash"] = backslash
    weights = generate.face_weights(faces, config["fonts"])
    cache, records = {}, []
    for i in range(shard * SHARD_LINES, (shard + 1) * SHARD_LINES):
        image, text, face = generate.generate_line(i, seed, sentences, faces, weights, config, cache)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        records.append({"image": {"bytes": buffer.getvalue(), "path": f"{i}.png"}, "text": text,
                        "script": "synth", "book": face})
    pl.DataFrame(records).write_parquet(paths.synth_dir / f"synth-{shard:05d}.parquet")
    return shard

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backslash", type=float, default=0)
    args = parser.parse_args()
    paths.synth_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(shard, args.seed, args.backslash) for shard in range(args.first, args.first + args.shards)]
    with multiprocessing.get_context("spawn").Pool(multiprocessing.cpu_count()) as pool:
        for shard in pool.imap_unordered(make_shard, jobs):
            print("shard", shard, "done", flush=True)
