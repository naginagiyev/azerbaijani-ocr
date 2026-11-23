import numpy as np
from PIL import Image, ImageDraw
from azocr.infer.page import find_lines, join_lines, otsu_threshold, paragraph_starts

def page_with_lines(count, height=20, gap=10, tilt=0.0):
    image = Image.new("L", (640, 60 + count * (height + gap)), 235)
    draw = ImageDraw.Draw(image)
    for i in range(count):
        top = 30 + i * (height + gap)
        for x in range(40, 600, 12):
            y = top + int(tilt * (x - 40))
            draw.rectangle((x, y + 4, x + 7, y + height - 4), fill=25)
    return image

def test_otsu_splits_dark_ink_from_light_paper():
    gray = np.array([[20] * 10 + [240] * 30], dtype=np.uint8)
    assert 20 <= otsu_threshold(gray) < 240

def test_find_lines_finds_each_line_once():
    assert len(find_lines(page_with_lines(6))) == 6

def test_find_lines_follows_tilted_lines_with_small_gaps():
    lines = find_lines(page_with_lines(6, gap=6, tilt=0.03))
    assert len(lines) == 6
    assert all(line["image"].width > 400 for line in lines)

def test_join_lines_makes_paragraphs_and_rejoins_split_words():
    texts = ["Onlar kitabları oxu-", "yurlar. Sonra", "evə getdilər.", "Yeni gün başladı."]
    assert join_lines(texts, [True, False, False, True]) == "Onlar kitabları oxuyurlar. Sonra evə getdilər.\n\nYeni gün başladı."
    assert join_lines(["Azərbaycan-", "Türkiyə"]) == "Azərbaycan- Türkiyə"

def test_paragraph_starts_use_indent_short_lines_and_gaps():
    def line(left, right, y):
        return {"left": left, "right": right, "y": y, "height": 20}

    lines = [line(60, 600, 0), line(30, 600, 30), line(30, 300, 60), line(60, 600, 90), line(30, 600, 120),
             line(30, 600, 150), line(30, 600, 210), line(30, 600, 240)]
    assert paragraph_starts(lines) == [True, False, False, True, False, False, True, False]

def test_page_angle_finds_the_tilt_and_lines_survive_ten_degrees():
    from azocr.infer.page import page_angle
    page = page_with_lines(8, gap=10)
    tilted = page.rotate(10, resample=Image.BILINEAR, expand=True, fillcolor=235)
    angle, paper = page_angle(tilted)
    assert abs(angle + 10) <= 0.5
    assert len(find_lines(tilted)) == 8
