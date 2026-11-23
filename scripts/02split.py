import json
import hashlib
import polars as pl
from collections import Counter
from azocr import paths, charset
from azocr.data import audit, filter as line_filter

MIN_PIXELS_PER_CHAR = 10
MAX_PIXELS_PER_CHAR = 40
MIN_MATCH_LENGTH = 20
MIN_GROUP_LENGTH = 30
MIN_SHARED_LINES = 3
VAL_LINES = 10000
GOLD_BOOKS = 50
SEED = 0

index = pl.read_parquet(paths.interim_dir / "lines-index.parquet")
benchmark = pl.read_parquet(paths.interim_dir / "benchmark-index.parquet")
histogram = json.loads((paths.interim_dir / "lines-histogram.json").read_text())
report = {"rows": index.height, "scripts": dict(index["script"].value_counts().iter_rows())}
report["images"] = {
    "height": audit.distribution(index["height"]), "width": audit.distribution(index["width"]),
    "mean": audit.distribution(index["mean"]), "std": audit.distribution(index["std"]),
    "histogram": histogram,
}

latin = index.filter(pl.col("script") == "az_latin").rename({"text": "text_raw"})
repaired = [line_filter.repair_homoglyphs(text) for text in latin["text_raw"]]
latin = latin.with_columns(pl.Series("text", repaired))
changed = (latin["text"] != latin["text_raw"]).sum()
keep_mask = [not line_filter.has_cyrillic(text) for text in latin["text"]]
kept = latin.filter(pl.Series(keep_mask))
report["homoglyphs"] = {"lines_changed": int(changed), "lines_dropped_cyrillic": latin.height - kept.height}

char_counts, _ = audit.character_counts(kept["text"])
chars = charset.load_charset(paths.charset_path)[1:]
allowed = set(chars)
in_charset = kept.filter(pl.Series([line_filter.in_charset(t, allowed) for t in kept["text"]]))
report["charset"] = {
    "size_with_blank": len(chars) + 1,
    "char_counts": {c: char_counts[c] for c in chars},
    "dropped_chars": {c: n for c, n in char_counts.items() if c not in allowed},
    "lines_dropped": kept.height - in_charset.height,
    "benchmark_latin_chars_missing": sorted({c for t in benchmark.filter(pl.col("script") == "az_latin")["text"]
                                             for c in t if c not in allowed and not charset.is_cyrillic(c)}),
}

pixels_per_char = pl.col("width") / pl.col("text").str.len_chars()
well_cropped = in_charset.filter(pixels_per_char.is_between(MIN_PIXELS_PER_CHAR, MAX_PIXELS_PER_CHAR))
report["bad_crops"] = {
    "too_tight": in_charset.filter(pixels_per_char < MIN_PIXELS_PER_CHAR).height,
    "too_wide": in_charset.filter(pixels_per_char > MAX_PIXELS_PER_CHAR).height,
}

unique = well_cropped.unique(subset="image_hash", keep="first", maintain_order=True)
near = unique.unique(subset=["dhash", "width"], keep="first", maintain_order=True)
report["duplicates"] = {
    "exact_image_removed": well_cropped.height - unique.height,
    "near_image_same_dhash_and_width": unique.height - near.height,
    "unique_labels": unique["text"].n_unique(),
}

bench_hashes = set(benchmark["image_hash"])
bench_near = set(zip(benchmark["dhash"], benchmark["width"]))
bench_text = {line_filter.normalize_for_matching(t) for t in benchmark["text"]}
bench_text = {t for t in bench_text if len(t) >= MIN_MATCH_LENGTH}
hash_hits = [h in bench_hashes for h in unique["image_hash"]]
near_hits = [pair in bench_near for pair in zip(unique["dhash"], unique["width"])]
text_hits = [line_filter.normalize_for_matching(t) in bench_text for t in unique["text"]]
overlap = [a or b or c for a, b, c in zip(hash_hits, near_hits, text_hits)]
hits_per_book = Counter(book for book, hit in zip(unique["book"], overlap) if hit)
leak_books = {book for book, hits in hits_per_book.items() if hits >= MIN_SHARED_LINES}
clean = unique.filter(~pl.Series(overlap) & ~pl.col("book").is_in(list(leak_books)))
report["leakage"] = {
    "image_hash_hits": sum(hash_hits), "near_image_hits": sum(near_hits), "text_hits": sum(text_hits),
    "lines_hit": sum(overlap), "books_removed": sorted(leak_books), "lines_removed": unique.height - clean.height,
}

pairs = audit.shared_book_pairs(clean, MIN_GROUP_LENGTH)
books = clean["book"].unique().to_list()
groups = audit.book_groups(books, pairs, MIN_SHARED_LINES)
clean = clean.with_columns(pl.Series("group", [groups[book] for book in clean["book"]]))
final = audit.split_groups(clean, VAL_LINES, GOLD_BOOKS, SEED)
group_sizes = Counter(groups.values())
report["groups"] = {
    "books": len(books), "groups": len(group_sizes),
    "books_in_shared_groups": sum(n for n in group_sizes.values() if n > 1),
    "largest_pairs": [[a, b, n] for (a, b), n in pairs.most_common(10)],
}
report["splits"] = {
    name: {"lines": part.height, "books": part["book"].n_unique(), "groups": part["group"].n_unique()}
    for name, part in [(p["split"][0], p) for p in final.partition_by("split")]
}

lengths = final["text"].str.len_chars().to_numpy()
widths = final["width"].to_numpy()
report["final"] = {
    "lines": final.height, "text_length": audit.distribution(lengths),
    "width": audit.distribution(widths), "width_over_1200": float((widths > 1200).mean()),
    "pixels_per_char": audit.distribution(widths / lengths),
    "lines_per_book": audit.distribution(final.group_by("book").len()["len"].to_numpy()),
    "ctc_feasible": audit.ctc_feasibility(final["text"].to_list(), widths, [24, 32, 40, 48], [4, 8]),
}

splits_path = paths.interim_dir / "splits.parquet"
final.select("shard", "row", "book", "group", "split", "width", "image_hash", "text", "text_raw") \
    .write_parquet(splits_path)
report["splits_sha256"] = hashlib.sha256(splits_path.read_bytes()).hexdigest()
paths.results_dir.mkdir(exist_ok=True)
(paths.results_dir / "dataaudit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("images", "charset")}, indent=1, ensure_ascii=False))
