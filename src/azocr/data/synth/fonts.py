import re
import hashlib
import urllib.error
import urllib.parse
import urllib.request
from fontTools.ttLib import TTFont

GOOGLE_FONTS_COMMIT = "6c1dbe27dcf7d817d4b62cec033ba77fa8e2a5ec"
BASE_URL = f"https://raw.githubusercontent.com/google/fonts/{GOOGLE_FONTS_COMMIT}"
LICENSE_DIRS = ["ofl", "apache", "ufl"]
FAMILIES = {
    "serif": ["tinos", "notoserif", "ptserif", "sourceserif4", "merriweather", "lora", "crimsontext",
              "crimsonpro", "librebaskerville", "ebgaramond", "gelasio", "cardo", "gentiumbookplus",
              "gentiumplus", "spectral", "literata", "alegreya", "vollkorn", "domine", "bitter",
              "ibmplexserif", "robotoserif", "ptastraserif", "newsreader", "faustina"],
    "oldstyle": ["oldstandardtt", "sortsmillgoudy", "librecaslontext", "cormorantgaramond",
                 "goudybookletter1911", "imfelldwpica", "playfairdisplay", "bodonimoda"],
    "sans": ["arimo", "notosans", "ptsans", "roboto", "opensans", "lato", "sourcesans3", "inter",
             "firasans", "ibmplexsans", "nunitosans", "worksans", "ubuntu", "cabin", "karla"],
    "condensed": ["robotocondensed", "ptsansnarrow", "firasanscondensed", "ibmplexsanscondensed",
                  "archivonarrow", "barlowcondensed", "oswald", "sairacondensed"],
    "mono": ["courierprime", "cousine", "ibmplexmono", "notosansmono", "ptmono", "robotomono",
             "specialelite"],
}

def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()

def family_metadata(family):
    for license_dir in LICENSE_DIRS:
        try:
            return license_dir, fetch(f"{BASE_URL}/{license_dir}/{family}/METADATA.pb").decode("utf-8")
        except urllib.error.HTTPError:
            continue
    return None, None

def parse_faces(metadata):
    faces = []
    for block in re.findall(r"fonts \{(.*?)\n\}", metadata, re.S):
        faces.append({
            "file": re.search(r'filename: "(.+?)"', block).group(1),
            "style": re.search(r'style: "(.+?)"', block).group(1),
            "weight": int(re.search(r"weight: (\d+)", block).group(1)),
        })
    return faces

def select_faces(faces):
    selected = []
    for style, weight in [("normal", 400), ("italic", 400), ("normal", 700)]:
        match = [f for f in faces if f["style"] == style and f["weight"] == weight]
        variable = [f for f in faces if f["style"] == style and "[" in f["file"]]
        if match:
            selected.append({**match[0], "weight": weight})
        elif variable:
            selected.append({**variable[0], "weight": weight})
    return selected

def has_glyphs(path, chars):
    with TTFont(path, lazy=True) as font:
        codes = font.getBestCmap()
    return all(ord(char) in codes for char in chars)

def variable_axes(path, weight):
    with TTFont(path, lazy=True) as font:
        if "fvar" not in font:
            return None
        return [weight if axis.axisTag == "wght" else axis.defaultValue for axis in font["fvar"].axes]

def fetch_family(family, category, fonts_dir, chars):
    license_dir, metadata = family_metadata(family)
    if metadata is None:
        return [], "not found"
    license_name = re.search(r'license: "(.+?)"', metadata).group(1)
    entries = []
    for face in select_faces(parse_faces(metadata)):
        source_url = f"{BASE_URL}/{license_dir}/{family}/{urllib.parse.quote(face['file'])}"
        path = fonts_dir / face["file"]
        if not path.exists():
            path.write_bytes(fetch(source_url))
        if not has_glyphs(path, chars):
            return [], f"missing glyphs in {face['file']}"
        entries.append({
            "name": f"{family}-{face['style']}-{face['weight']}", "family": family, "category": category,
            "style": face["style"], "weight": face["weight"], "file": face["file"],
            "axes": variable_axes(path, face["weight"]), "license": license_name, "source_url": source_url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return entries, "ok" if entries else "no usable face"
