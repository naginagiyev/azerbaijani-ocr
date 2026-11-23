import json
import numpy as np
import polars as pl
import multiprocessing
from azocr import paths
from azocr.data.audit import index_parquet

if __name__ == "__main__":
    paths.interim_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted((paths.lines_dir / "data").glob("*.parquet"))
    with multiprocessing.get_context("spawn").Pool(multiprocessing.cpu_count()) as pool:
        results = pool.map(index_parquet, shards, chunksize=1)
    pl.concat([index for index, _ in results]).write_parquet(paths.interim_dir / "lines-index.parquet")
    histogram = np.sum([counts for _, counts in results], axis=0)
    (paths.interim_dir / "lines-histogram.json").write_text(json.dumps(histogram.tolist()))
    benchmark_index, _ = index_parquet(paths.benchmark_parquet)
    benchmark_index.write_parquet(paths.interim_dir / "benchmark-index.parquet")
    print("indexed", sum(index.height for index, _ in results), "lines")
