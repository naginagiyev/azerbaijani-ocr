import re
from azocr.charset import is_cyrillic

HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j",
    "һ": "h", "ә": "ə", "ѕ": "s",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
    "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ә": "Ə", "Ѕ": "S",
})

def repair_homoglyphs(text):
    return text.translate(HOMOGLYPHS)

def has_cyrillic(text):
    return any(is_cyrillic(char) for char in text)

def in_charset(text, chars):
    return all(char in chars for char in text)

def normalize_for_matching(text):
    return re.sub(r"[\W_]+", "", text.lower())

def ctc_required(text):
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))
