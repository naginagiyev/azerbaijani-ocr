import re
import numpy as np

VOWELS = set("aeəıioöuüAEƏIİOÖUÜ")
LATIN_WORDS = ["Windows", "www", "William", "Washington", "web", "show", "Wilson", "New", "Word", "Twitter"]
SPANS = {"paren": ("(", ")"), "quote": ('"', '"'), "guillemet": ("«", "»"), "bracket": ("[", "]")}

def az_upper(text):
    return text.replace("i", "İ").replace("ı", "I").upper()

def clean_sentence(text):
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split(" ")
    single_letters = sum(len(token) == 1 and token.isalpha() for token in tokens)
    return "" if single_letters * 3 >= len(tokens) else text

def split_point(word, rng):
    points = [i for i in range(2, len(word) - 1) if word[:i].isalpha() and word[i].isalpha()
              and word[i] not in VOWELS and word[i + 1] in VOWELS]
    return int(rng.choice(points)) if points else None

def take_words(sentences, target, settings, rng):
    index = int(rng.integers(len(sentences)))
    words = " ".join(sentences[index:index + 12]).split(" ")
    start = 0
    if rng.random() > settings["sentence_start"]:
        start = int(rng.integers(len(words) // 2 + 1))
    words = words[start:]
    if start and rng.random() < settings["word_tail"]:
        point = split_point(words[0], rng)
        if point:
            words[0] = words[0][point:]
    picked, length = [], 0
    for word in words:
        if picked and length + len(word) + 1 > target:
            point = split_point(word, rng)
            if point and rng.random() < settings["line_hyphen"]:
                picked.append(word[:point] + "-")
            break
        picked.append(word)
        length += len(word) + 1
    return picked

def add_span(words, left, right, rng):
    first = int(rng.integers(len(words)))
    last = min(len(words) - 1, first + int(rng.integers(0, 4)))
    words[first] = left + words[first]
    words[last] = words[last] + right

def add_symbols(words, settings, rng):
    for name, rate in settings["spans"].items():
        if rng.random() < rate:
            add_span(words, *SPANS[name], rng)
    for mark, rate in settings["marks"].items():
        if rng.random() < rate:
            position = int(rng.integers(len(words)))
            if not words[position].endswith("-"):
                words[position] = words[position].rstrip(",.") + mark
    number = int(rng.integers(1, 1000))
    tokens = {"dash": "—", "percent": f"{number}%", "slash": f"{number}/{rng.integers(1, 100)}",
              "star": "*", "plus": f"{number}+{rng.integers(1, 100)}", "equal": f"{number}={rng.integers(1, 100)}",
              "ampersand": "&", "degree": f"{number}°", "numero": f"№ {number}"}
    for name, rate in settings["tokens"].items():
        if rng.random() < rate:
            words.insert(int(rng.integers(len(words) + 1)), tokens[name])
    if rng.random() < settings["latin_word"]:
        words.insert(int(rng.integers(len(words) + 1)), str(rng.choice(LATIN_WORDS)))
    if rng.random() < settings["list_prefix"]:
        words.insert(0, f"{number}.")
    if "backslash" in settings and rng.random() < settings["backslash"]:
        position = int(rng.integers(len(words)))
        cut = int(rng.integers(len(words[position]) + 1))
        words[position] = words[position][:cut] + "\\" + words[position][cut:]
    return words

def sample_text(sentences, config, rng):
    settings = config["text"]
    quantiles = config["length_quantiles"]
    target = int(np.interp(rng.random(), np.linspace(0, 1, len(quantiles)), quantiles))
    words = take_words(sentences, max(3, target), settings, rng)
    text = " ".join(add_symbols(words, settings, rng))
    return az_upper(text) if rng.random() < settings["all_caps"] else text
