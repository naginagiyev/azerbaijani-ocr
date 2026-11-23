import hashlib
import numpy as np
import polars as pl
from PIL import Image
from io import BytesIO
from itertools import combinations
from collections import Counter, defaultdict
from azocr.data.filter import normalize_for_matching, ctc_required

MAX_BOOKS_PER_LINE = 20

def index_parquet(path):
    frame = pl.read_parquet(path)
    histogram = np.zeros(256, np.int64)
    records = []
    for row, data in enumerate(frame["image"].struct.field("bytes")):
        image = Image.open(BytesIO(data)).convert("L")
        pixels = np.asarray(image)
        histogram += np.bincount(pixels.ravel(), minlength=256)
        small = np.asarray(image.resize((33, 8), Image.BILINEAR))
        records.append({
            "shard": path.name, "row": row, "width": image.width, "height": image.height,
            "mean": float(pixels.mean()), "std": float(pixels.std()),
            "image_hash": hashlib.blake2b(pixels.tobytes(), digest_size=12).hexdigest(),
            "dhash": np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex(),
        })
    index = pl.DataFrame(records).hstack(frame.select("text", "script", "book"))
    return index, histogram

def distribution(values):
    points = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    return {f"p{p}": float(v) for p, v in zip(points, np.percentile(values, points))}

def character_counts(texts):
    chars, lines = Counter(), Counter()
    for text in texts:
        chars.update(text)
        lines.update(set(text))
    return chars, lines

def shared_book_pairs(frame, min_length):
    books_by_text = defaultdict(set)
    for text, book in zip(frame["text"], frame["book"]):
        normalized = normalize_for_matching(text)
        if len(normalized) >= min_length:
            books_by_text[normalized].add(book)
    pairs = Counter()
    for books in books_by_text.values():
        if 1 < len(books) <= MAX_BOOKS_PER_LINE:
            pairs.update(combinations(sorted(books), 2))
    return pairs

def book_groups(books, pairs, min_shared):
    parent = {book: book for book in books}

    def find(book):
        while parent[book] != book:
            parent[book] = parent[parent[book]]
            book = parent[book]
        return book

    for (first, second), shared in pairs.items():
        if shared >= min_shared:
            parent[find(first)] = find(second)
    return {book: find(book) for book in books}

def ctc_feasibility(texts, widths, heights, strides, source_height=48):
    required = np.array([ctc_required(text) for text in texts])
    widths = np.asarray(widths)
    result = {}
    for height in heights:
        for stride in strides:
            steps = (widths * height / source_height).astype(int) // stride
            result[f"h{height}_s{stride}"] = float((steps >= required).mean())
    return result

def split_groups(frame, val_lines, gold_books, seed):
    sizes = frame.group_by("group").agg(pl.len().alias("lines"), pl.col("book").n_unique().alias("books"))
    single = sizes.filter(pl.col("books") == 1).sort("group")["group"].to_list()
    lines = dict(zip(sizes["group"], sizes["lines"]))
    order = np.random.default_rng(seed).permutation(len(single))
    assignment, val_total, gold_total = {}, 0, 0
    for i in order:
        group = single[i]
        if lines[group] < 100:
            continue
        if gold_total < gold_books:
            assignment[group] = "goldpool"
            gold_total += 1
        elif val_total < val_lines:
            assignment[group] = "val"
            val_total += lines[group]
    splits = [assignment.get(group, "train") for group in frame["group"]]
    return frame.with_columns(pl.Series("split", splits))
