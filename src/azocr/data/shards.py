import io
import hashlib
import numpy as np
import polars as pl
from PIL import Image
from pathlib import Path
from azocr.charset import encode
from azocr.infer.preprocess import resize_line

def encode_line(payload, height):
    image = resize_line(Image.open(io.BytesIO(payload)), height)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), image.width

def write_pack(stem, lines, height, itos):
    sizes, widths, label_sizes, labels = [], [], [], []
    with open(f"{stem}.bin", "wb") as file:
        for payload, text in lines:
            png, width = encode_line(payload, height)
            file.write(png)
            ids = encode(text, itos)
            sizes.append(len(png))
            widths.append(width)
            label_sizes.append(len(ids))
            labels.extend(ids)
    np.savez(f"{stem}.npz", sizes=np.array(sizes, np.int32), widths=np.array(widths, np.int32),
             label_sizes=np.array(label_sizes, np.int32), labels=np.array(labels, np.int16),
             height=np.array(height))
    return len(sizes)

def merge_packs(stems, stem):
    digest = hashlib.sha256()
    with open(f"{stem}.bin", "wb") as output:
        for part in stems:
            with open(f"{part}.bin", "rb") as file:
                while chunk := file.read(2**24):
                    digest.update(chunk)
                    output.write(chunk)
    parts = [np.load(f"{part}.npz") for part in stems]
    merged = {key: np.concatenate([part[key] for part in parts])
              for key in ["sizes", "widths", "label_sizes", "labels"]}
    np.savez(f"{stem}.npz", height=parts[0]["height"], **merged)
    return {"lines": len(merged["sizes"]), "bytes": int(merged["sizes"].sum()), "sha256": digest.hexdigest()}

class LinePack:
    def __init__(self, stem):
        data = np.load(f"{stem}.npz")
        self.path = f"{stem}.bin"
        self.height = int(data["height"])
        self.widths = data["widths"]
        self.sizes = data["sizes"]
        self.labels = data["labels"]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes.astype(np.int64))])
        self.label_offsets = np.concatenate([[0], np.cumsum(data["label_sizes"].astype(np.int64))])

    def __len__(self):
        return len(self.sizes)

    def label(self, index):
        return self.labels[self.label_offsets[index]:self.label_offsets[index + 1]].astype(np.int64)

    def read(self, indices):
        arrays = []
        with open(self.path, "rb") as file:
            for index in indices:
                file.seek(self.offsets[index])
                arrays.append(np.asarray(Image.open(io.BytesIO(file.read(self.sizes[index])))))
        return arrays

class PackView:
    def __init__(self, pack, index, overrides=None):
        self.pack = pack
        self.index = np.asarray(index)
        self.overrides = overrides or {}
        self.height = pack.height
        self.widths = pack.widths[self.index]

    def __len__(self):
        return len(self.index)

    def label(self, index):
        line = int(self.index[index])
        return self.overrides[line] if line in self.overrides else self.pack.label(line)

    def read(self, indices):
        return self.pack.read(self.index[np.asarray(indices)])

def open_source(packs_dir, source, itos=None):
    pack = LinePack(Path(packs_dir) / source["pack"])
    if not any(key in source for key in ["fold", "subset", "clean"]):
        return pack
    index = np.arange(len(pack))
    if "fold" in source:
        folds = np.load(Path(packs_dir) / f"{source['pack']}-folds.npy")
        index = np.flatnonzero(folds == source["fold"])
    if "subset" in source:
        index = np.load(Path(packs_dir) / source["subset"])
    overrides = {}
    if "clean" in source:
        frame = pl.read_parquet(Path(packs_dir) / source["clean"])
        dropped = frame.filter(pl.col("action") == "drop")["index"].to_numpy()
        index = index[~np.isin(index, dropped)]
        stoi = {char: i for i, char in enumerate(itos)}
        fixes = frame.filter(pl.col("action") == "fix")
        overrides = {int(line): np.array([stoi[char] for char in text], np.int64)
                     for line, text in zip(fixes["index"], fixes["text"])}
    return PackView(pack, index, overrides)
