import json

BLANK = "<blank>"
AZ_LETTERS = "abcçdeəfgğhxıijkqlmnoöprsştuüvyzABCÇDEƏFGĞHXIİJKQLMNOÖPRSŞTUÜVYZ"
DIGITS = "0123456789"

def is_cyrillic(char):
    return "Ѐ" <= char <= "ԯ"

def select_chars(line_counts, min_lines):
    kept = {c for c, n in line_counts.items() if n >= min_lines and not is_cyrillic(c)}
    return sorted(kept | set(AZ_LETTERS) | set(DIGITS))

def save_charset(path, chars, version, min_lines):
    content = {"version": version, "min_lines": min_lines, "itos": [BLANK, *chars]}
    path.write_text(json.dumps(content, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

def load_charset(path):
    return json.loads(path.read_text(encoding="utf-8"))["itos"]

def encode(text, itos):
    stoi = {char: i for i, char in enumerate(itos)}
    return [stoi[char] for char in text]
