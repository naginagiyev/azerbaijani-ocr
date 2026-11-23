import re
import numpy as np
from PIL import Image

MARGINS = {"left": 0.05, "right": 0.2}
GAP_MARGINS = {"left": 0.05, "top": 0.12, "right": 0.2, "bottom": 0.1}
STRIP_WIDTH = 80

def otsu_threshold(gray):
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256)
    weight = np.cumsum(histogram)
    mean = np.cumsum(histogram * levels)
    total_weight, total_mean = weight[-1], mean[-1]
    between = (total_mean * weight - mean * total_weight) ** 2 / np.maximum(weight * (total_weight - weight), 1)
    return int(np.argmax(between))

def box_blur(array, size):
    pad = size // 2
    padded = np.pad(array.astype(np.float64), pad, mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    height, width = array.shape
    return (integral[size:size + height, size:size + width] - integral[:height, size:size + width]
            - integral[size:size + height, :width] + integral[:height, :width]) / size ** 2

def even_light(gray):
    size = max(15, (min(gray.shape) // 12) | 1)
    background = np.maximum(box_blur(gray, size), 1)
    return np.clip(gray / background * 230, 0, 255).astype(np.uint8)

def smooth(values, size):
    return np.convolve(values, np.ones(size) / size, mode="same")

def line_pitch(profiles):
    length = len(profiles[0])
    correlation = np.zeros(length)
    for profile in profiles:
        centered = profile - profile.mean()
        correlation += np.correlate(centered, centered, mode="full")[length - 1:]
    high = max(10, length // 3)
    below = np.flatnonzero(correlation[:high] <= 0)
    start = int(below[0]) if len(below) else 4
    return int(start + np.argmax(correlation[start:high]))

def strip_edges(width):
    count = max(1, width // STRIP_WIDTH)
    return np.linspace(0, width, count + 1).astype(int)

def strip_runs(ink, top, bottom, edges):
    return [[run for run in runs(ink[top:bottom, a:b].sum(1) >= 1) if run[1] - run[0] >= 2] for a, b in zip(edges[:-1], edges[1:])]

def stacked(ink, bands, edges):
    found = [strip_runs(ink, top, bottom, edges) for top, bottom in bands]
    heights = [end - start for band in found for strip in band for start, end in strip]
    if not heights:
        return []
    typical = float(np.median(heights))
    return [float(np.median([len([run for run in strip if run[1] - run[0] >= typical * 0.5]) for strip in band])) for band in found]

def peaks(profile, distance, floor):
    found = []
    for index in np.argsort(profile)[::-1]:
        if profile[index] < floor:
            break
        if all(abs(index - other) >= distance for other in found):
            found.append(int(index))
    return sorted(found)

def track_lines(centers, pitch):
    tracks = []
    for strip, strip_centers in enumerate(centers):
        used = set()
        for track in sorted(tracks, key=lambda item: max(item)):
            last_strip = max(track)
            if strip - last_strip > 2:
                continue
            options = [(abs(y - track[last_strip]), y) for y in strip_centers
                       if y not in used and abs(y - track[last_strip]) < pitch * 0.4]
            if options:
                distance, y = min(options)
                track[strip] = y
                used.add(y)
        tracks += [{strip: y} for y in strip_centers if y not in used]
    return tracks

def straighten(gray, track, xs, pitch, slope):
    strips = sorted(track)
    known_x = np.array([xs[s] for s in strips], dtype=np.float64)
    known_y = np.array([track[s] for s in strips], dtype=np.float64)
    columns = np.arange(gray.shape[1])
    centers = np.interp(columns, known_x, known_y)
    centers = np.where(columns < known_x[0], known_y[0] + slope * (columns - known_x[0]), centers)
    centers = np.where(columns > known_x[-1], known_y[-1] + slope * (columns - known_x[-1]), centers)
    up, down = int(round(pitch * 0.6)), int(round(pitch * 0.55))
    rows = np.clip(np.round(centers).astype(int)[None, :] + np.arange(-up, down)[:, None], 0, gray.shape[0] - 1)
    return gray[rows, columns[None, :]]

def runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[::2], edges[1::2]))

def merge_small_bands(bands, ratio=0.45):
    merged = list(bands)
    if len(merged) < 2:
        return merged
    typical = float(np.median([end - start for start, end in merged]))
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, (start, end) in enumerate(merged):
            if end - start >= typical * ratio:
                continue
            options = []
            if i > 0:
                options.append((start - merged[i - 1][1], i - 1))
            if i + 1 < len(merged):
                options.append((merged[i + 1][0] - end, i + 1))
            gap, other = min(options)
            if gap > typical:
                continue
            low, high = min(i, other), max(i, other)
            merged[low] = (merged[low][0], merged[high][1])
            del merged[high]
            changed = True
            break
    return merged

def gap_lines(image, gray, ink):
    min_pixels = max(2, int(gray.shape[1] * 0.002))
    bands = [band for band in merge_small_bands(runs(ink.sum(1) >= min_pixels)) if band[1] - band[0] >= 6]
    heights = [end - start for start, end in bands]
    if not bands or max(heights) > 1.7 * float(np.median(heights)):
        return None
    if any(count > 1 for count in stacked(ink, bands, strip_edges(gray.shape[1]))):
        return None
    lines = []
    for index, (top, bottom) in enumerate(bands):
        height = bottom - top
        columns = np.flatnonzero(ink[top:bottom].sum(0) > 0)
        pad = {side: int(round(height * value)) for side, value in GAP_MARGINS.items()}
        upper = bands[index - 1][1] if index > 0 else 0
        lower = bands[index + 1][0] if index + 1 < len(bands) else gray.shape[0]
        crop = image.crop((max(0, columns[0] - pad["left"]), max(upper, top - pad["top"]),
                           min(gray.shape[1], columns[-1] + 1 + pad["right"]), min(lower, bottom + pad["bottom"])))
        lines.append({"image": crop, "left": int(columns[0]), "right": int(columns[-1]), "y": (top + bottom) / 2,
                      "height": height})
    return lines

def page_angle(image, limit=15.0):
    gray = image.convert("L")
    gray.thumbnail((800, 800))
    array = np.asarray(gray)
    paper = int(np.median(array))
    ink_image = Image.fromarray(((array <= otsu_threshold(array)) * 255).astype(np.uint8))

    def sharpness(angle):
        rows = np.asarray(ink_image.rotate(angle, resample=Image.BILINEAR, fillcolor=0)).sum(1).astype(np.float64)
        return float(np.var(rows))

    coarse = max(np.arange(-limit, limit + 0.01, 1.0), key=sharpness)
    fine = max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=sharpness)
    return float(fine), paper

def straighten_page(image):
    angle, paper = page_angle(image)
    if abs(angle) < 0.3:
        return image
    return image.convert("L").rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=paper)

def find_lines(image):
    image = straighten_page(image)
    raw = np.asarray(image.convert("L"))
    simple = gap_lines(image, raw, raw <= otsu_threshold(raw))
    if simple is not None:
        return simple
    gray = even_light(raw)
    threshold = otsu_threshold(gray)
    ink = gray <= threshold
    edges = strip_edges(ink.shape[1])
    xs = [(a + b) // 2 for a, b in zip(edges[:-1], edges[1:])]
    pitch = line_pitch([smooth(ink[:, a:b].mean(1), 3) for a, b in zip(edges[:-1], edges[1:])])
    profiles = [smooth(ink[:, a:b].mean(1), max(3, (pitch // 4) | 1)) for a, b in zip(edges[:-1], edges[1:])]
    floor = max(0.02, 0.25 * float(np.percentile(np.concatenate(profiles), 98)))
    centers = [peaks(profile, max(4, int(pitch * 0.6)), floor) for profile in profiles]
    tracks = track_lines(centers, pitch)
    slopes = [(track[b] - track[a]) / (xs[b] - xs[a]) for track in tracks
              for a, b in zip(sorted(track), sorted(track)[1:])]
    slope = float(np.median(slopes)) if slopes else 0.0
    lines = []
    for track in tracks:
        band = straighten(gray, track, xs, pitch, slope)
        core = band[int(band.shape[0] * 0.25):int(band.shape[0] * 0.75)] <= threshold
        columns = np.flatnonzero(core.sum(0) >= 1)
        if len(columns) < pitch:
            continue
        left = max(0, columns[0] - int(pitch * MARGINS["left"]))
        right = min(band.shape[1], columns[-1] + 1 + int(pitch * MARGINS["right"]))
        middle = band[int(band.shape[0] * 0.4):int(band.shape[0] * 0.6), left:right] <= threshold
        lines.append({"image": Image.fromarray(band[:, left:right]), "left": int(columns[0]), "right": int(columns[-1]),
                      "y": float(np.mean(list(track.values()))), "height": pitch, "strength": float(middle.mean())})
    kept = []
    for line in sorted(lines, key=lambda item: item["y"]):
        if kept and line["y"] - kept[-1]["y"] < pitch * 0.6:
            if line["strength"] > kept[-1]["strength"]:
                kept[-1] = line
            continue
        kept.append(line)
    return kept

def paragraph_starts(lines):
    if not lines:
        return []
    height = float(np.median([line["height"] for line in lines]))
    gaps = [b["y"] - a["y"] for a, b in zip(lines, lines[1:])]
    usual_gap = float(np.median(gaps)) if gaps else height

    def neighbours(index, key):
        return [lines[i][key] for i in range(max(0, index - 3), min(len(lines), index + 4)) if i != index]

    starts = [True]
    for index in range(1, len(lines)):
        line, previous = lines[index], lines[index - 1]
        indented = line["left"] - float(np.median(neighbours(index, "left"))) > height * 0.8
        full_right = float(np.max(neighbours(index - 1, "right")))
        column = full_right - float(np.median(neighbours(index - 1, "left")))
        short_before = full_right - previous["right"] > max(height * 2, column * 0.15)
        wide_gap = line["y"] - previous["y"] > usual_gap * 1.5
        starts.append(indented or short_before or wide_gap)
    return starts

def join_lines(texts, starts=None):
    starts = starts or [False] * len(texts)
    paragraphs = []
    for text, start in zip(texts, starts):
        text = text.strip()
        if not text:
            continue
        if not paragraphs or start:
            paragraphs.append(text)
        elif re.search(r"\w-$", paragraphs[-1]) and re.match(r"[a-zçəğıöşü]", text):
            paragraphs[-1] = paragraphs[-1][:-1] + text
        else:
            paragraphs[-1] = f"{paragraphs[-1]} {text}"
    return "\n\n".join(paragraphs)

def read_page(recognizer, image):
    lines = find_lines(image)
    texts = recognizer.read_batch([line["image"] for line in lines])
    return lines, texts, join_lines(texts, paragraph_starts(lines))
