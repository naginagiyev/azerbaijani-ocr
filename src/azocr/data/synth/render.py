from PIL import Image, ImageDraw, ImageFont, ImageFilter

MAX_CACHED_FONTS = 300

def load_font(face, size, fonts_dir, cache):
    key = (face["name"], size)
    if key not in cache:
        if len(cache) >= MAX_CACHED_FONTS:
            cache.clear()
        font = ImageFont.truetype(str(fonts_dir / face["file"]), size)
        if face["axes"]:
            font.set_variation_by_axes(face["axes"])
        cache[key] = font
    return cache[key]

def char_positions(text, font, letter_gap, word_gap, jitter, rng):
    positions, x = [], 0.0
    for i, char in enumerate(text):
        positions.append(x + rng.uniform(-jitter, jitter))
        following = text[i + 1] if i + 1 < len(text) else ""
        x += font.getlength(char + following) - font.getlength(following) + letter_gap
        if char == " ":
            x += word_gap
    return positions, x

def draw_text(draw, text, positions, left, baseline, font):
    for char, x in zip(text, positions):
        if char != " ":
            draw.text((left + x, baseline), char, font=font, fill=255, anchor="ls")

def render_mask(text, neighbours, face, rng, settings, fonts_dir, cache):
    scale = settings["supersample"]
    native_height = int(rng.uniform(*settings["native_height"]))
    size = max(16, int(native_height * rng.uniform(*settings["font_fill"]) * scale) // 4 * 4)
    font = load_font(face, size, fonts_dir, cache)
    letter_gap = size * rng.uniform(*settings["letter_gap"])
    word_gap = size * rng.uniform(*settings["word_gap"])
    positions, width = char_positions(text, font, letter_gap, word_gap, size * settings["jitter"], rng)
    height = native_height * scale
    pad_left = int(size * rng.uniform(*settings["pad_side"]))
    pad_right = int(size * rng.uniform(*settings["pad_side"]))
    mask = Image.new("L", (int(width) + pad_left + pad_right + 2, height), 0)
    draw = ImageDraw.Draw(mask)
    baseline = int(height * rng.uniform(*settings["baseline"]))
    draw_text(draw, text, positions, pad_left, baseline, font)
    leading = size * rng.uniform(*settings["leading"])
    for direction, neighbour in zip([-1, 1], neighbours):
        if rng.random() < settings["neighbour"]:
            spots, _ = char_positions(neighbour, font, letter_gap, 0, 0, rng)
            draw_text(draw, neighbour, spots, pad_left, int(baseline + direction * leading), font)
    if rng.random() < settings["bleed"]:
        mask = mask.filter(ImageFilter.MaxFilter(3))
    elif rng.random() < settings["thin"]:
        mask = mask.filter(ImageFilter.MinFilter(3))
    if settings["skew"]:
        mask = mask.rotate(rng.uniform(-settings["skew"], settings["skew"]), Image.BILINEAR)
    native_width = max(8, mask.width // scale)
    return mask.resize((native_width, native_height), Image.LANCZOS)
