import unicodedata
import numpy as np
from collections import Counter

DIACRITICS = set("əığşçöüİƏĞŞÇÖÜ")
CARD_DIACRITICS = set("əığşçöüİ")
PUNCT_FOLD = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "ʼ": "'", "`": "'", "´": "'",
    "–": "-", "—": "-", "‒": "-", "―": "-", "−": "-", "…": "...",
})
RATE_KEYS = {
    "cer": ("char_errors", "chars"),
    "wer": ("word_errors", "words"),
    "diacritics_cer": ("diacritic_errors", "diacritics"),
    "card_diacritics_cer": ("card_diacritic_errors", "card_diacritics"),
}

def normalize(text, fold_punct=False):
    text = unicodedata.normalize("NFC", text)
    if fold_punct:
        text = text.translate(PUNCT_FOLD)
    return text

def align(ref, hyp):
    rows, cols = len(ref), len(hyp)
    dist = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        dist[i][0] = i
    for j in range(cols + 1):
        dist[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = ref[i - 1] != hyp[j - 1]
            dist[i][j] = min(dist[i - 1][j - 1] + cost, dist[i - 1][j] + 1, dist[i][j - 1] + 1)
    ops = []
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return dist[rows][cols], ops[::-1]

def line_stats(ref, hyp, fold_punct=False):
    ref, hyp = normalize(ref, fold_punct), normalize(hyp, fold_punct)
    char_errors, ops = align(ref, hyp)
    ref_ops = [op for op in ops if op[0] != "I"]
    diacritic_ops = [op[0] for op in ref_ops if op[1] in DIACRITICS]
    card_ops = [op[0] for op in ref_ops if op[1] in CARD_DIACRITICS]
    word_errors, _ = align(ref.split(), hyp.split())
    return {
        "char_errors": char_errors, "chars": len(ref),
        "word_errors": word_errors, "words": len(ref.split()),
        "diacritic_errors": sum(op != "=" for op in diacritic_ops), "diacritics": len(diacritic_ops),
        "card_diacritic_errors": sum(op != "=" for op in card_ops), "card_diacritics": len(card_ops),
    }

def aggregate(stats):
    result = {"lines": len(stats)}
    for metric, (errors_key, total_key) in RATE_KEYS.items():
        total = sum(s[total_key] for s in stats)
        result[metric] = sum(s[errors_key] for s in stats) / total if total else 0.0
    return result

def resampled_rates(stats, index, metric):
    errors_key, total_key = RATE_KEYS[metric]
    errors = np.array([s[errors_key] for s in stats])[index].sum(axis=1)
    totals = np.array([s[total_key] for s in stats])[index].sum(axis=1)
    return errors / np.maximum(totals, 1)

def bootstrap_ci(stats, metric="cer", samples=1000, seed=0, baseline_stats=None):
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(stats), (samples, len(stats)))
    values = resampled_rates(stats, index, metric)
    if baseline_stats is not None:
        values = values - resampled_rates(baseline_stats, index, metric)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)

def score(refs, hyps, samples=1000, seed=0):
    result = {}
    for name, fold_punct in [("strict", False), ("folded", True)]:
        stats = [line_stats(ref, hyp, fold_punct) for ref, hyp in zip(refs, hyps)]
        result[name] = aggregate(stats)
        for metric in RATE_KEYS:
            result[name][f"{metric}_ci95"] = bootstrap_ci(stats, metric, samples, seed)
    return result

def confusions(refs, hyps, fold_punct=False):
    counts = Counter()
    for ref, hyp in zip(refs, hyps):
        _, ops = align(normalize(ref, fold_punct), normalize(hyp, fold_punct))
        counts.update((op[1] or "", op[2] or "") for op in ops if op[0] != "=")
    return counts
