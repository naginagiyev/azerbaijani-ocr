import json
from azocr import paths, charset
from azocr.data.synth import fonts

chars = charset.load_charset(paths.charset_path)[1:]
paths.fonts_dir.mkdir(parents=True, exist_ok=True)
manifest, rejected = [], {}
for category, families in fonts.FAMILIES.items():
    for family in families:
        entries, status = fonts.fetch_family(family, category, paths.fonts_dir, chars)
        manifest += entries
        if status != "ok":
            rejected[family] = status
        print(f"{family:24s} {category:10s} {len(entries)} {status}", flush=True)

content = {"commit": fonts.GOOGLE_FONTS_COMMIT, "faces": manifest, "rejected": rejected}
paths.font_manifest.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
print("faces", len(manifest), "families", len({e["family"] for e in manifest}), "rejected", len(rejected))
