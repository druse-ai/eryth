#!/usr/bin/env python3
"""Make the test images in fixtures/vision and the signs in fixtures/signs (drawn here, no outside material): needs
Pillow; tools/vision_images.py

shapes, text and chart are pictures a model can be asked about; the others are the file kinds and odd sizes the decoder
and the resize have to get right.
"""
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "vision"
SIGNS = OUT.parent / "signs"
# text (| ends a line), width, height, letter size in pixels, bold, letters, ground
SIGN_LIST = [
    ("GATE 83|COPPER LANE", 640, 320, 72, 1, "white", "#b01818"),
    ("PLATFORM 47|QUARTZ STREET", 640, 320, 64, 1, "white", "#b01818"),
    ("ROOM 305|SILVER HALL", 640, 320, 48, 0, "white", "#1d4f91"),
    ("DOCK 9|HARBOR ROAD", 640, 320, 96, 1, "black", "#f2c230"),
    ("EXIT 12 MAPLE COURT", 640, 160, 48, 1, "white", "#1b6b3a"),
    ("TRACK 61 CEDAR AVENUE", 1200, 200, 80, 1, "white", "#222222"),
    ("BAY 27|WILLOW|BRIDGE", 320, 480, 64, 1, "black", "white"),
    ("PIER 14|NORTHGATE", 320, 160, 40, 1, "white", "#1d4f91"),
    ("LOT 58|ORCHARD ROW", 256, 256, 32, 0, "black", "#e8e8e0"),
    ("WARD 6|EASTFIELD WING", 480, 240, 40, 0, "#103060", "white"),
    ("HALL 22|MERCER PLAZA", 800, 400, 80, 1, "white", "#5a2a82"),
    ("STOP 739|LANTERN HILL", 400, 600, 56, 1, "white", "#0b6e6e"),
    ("LEVEL 4|BASALT TOWER", 512, 512, 60, 1, "#b01818", "white"),
    ("AISLE 36|WINTER MARKET", 960, 540, 110, 1, "black", "#f2c230"),
    ("BERTH 18|FOGHORN QUAY", 720, 360, 56, 0, "#203040", "#d8e4ec"),
    ("TERMINAL 5|PINE CROSSING", 1280, 720, 130, 1, "white", "#b01818"),
    ("UNIT 904|GRANITE WAY", 600, 300, 84, 1, "#f2c230", "#222222"),
    ("SECTOR 71 AMBER FIELD", 900, 150, 64, 0, "black", "white"),
    ("STAGE 2|VIOLET ARCADE", 448, 336, 44, 1, "white", "#1b6b3a"),
    ("ROUTE 160|TIMBER PASS", 1600, 900, 170, 1, "white", "#1b6b3a"),
    ("CABIN 33|HERON POINT", 360, 270, 36, 0, "#402010", "#f0e0c0"),
    ("DESK 11|ARRIVALS OFFICE", 700, 250, 70, 1, "white", "#444444"),
    ("VAULT 88|IRON MEADOW", 560, 420, 72, 1, "#222222", "#c8d8c0"),
    ("CAMP 45|RIVERSTONE|TRAIL", 420, 420, 52, 1, "white", "#7a4a1a"),
]


def shapes(w=640, h=480):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    s = w / 640
    d.ellipse([40 * s, 140 * s, 220 * s, 320 * s], fill=(220, 30, 30))
    d.rectangle([420 * s, 150 * s, 590 * s, 320 * s], fill=(30, 60, 210))
    d.polygon([(320 * s, 60 * s), (250 * s, 200 * s), (390 * s, 200 * s)], fill=(20, 150, 60))
    return im


def text():
    im = Image.new("RGB", (800, 300), (250, 248, 240))
    d = ImageDraw.Draw(im)
    d.text((40, 40), "Platform 7", fill=(20, 20, 20), font=ImageFont.load_default(90))
    d.text((40, 170), "Departs 16:42 to Harwick", fill=(120, 20, 20), font=ImageFont.load_default(48))
    return im


def chart():
    im = Image.new("RGB", (1000, 700), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(36)
    d.text((300, 20), "Boxes packed per day", fill="black", font=f)
    d.line([(100, 600), (950, 600)], fill="black", width=3)
    for i, (name, v, c) in enumerate([("Mon", 12, "#4477aa"), ("Tue", 30, "#ee6677"), ("Wed", 21, "#228833")]):
        x = 180 + i * 270
        d.rectangle([x, 600 - v * 15, x + 150, 600], fill=c)
        d.text((x + 40, 610), name, fill="black", font=f)
        d.text((x + 50, 550 - v * 15), str(v), fill="black", font=f)
    return im


def sign(text, w, h, size, bold, ink, ground):
    im = Image.new("RGB", (w, h), ground)
    d, text = ImageDraw.Draw(im), text.replace("|", "\n")
    while True:
        k = {"font": ImageFont.load_default(size), "stroke_width": bold * size // 24, "spacing": size // 3, "align": "center"}
        x0, y0, x1, y1 = d.multiline_textbbox((0, 0), text, **k)
        if x1 - x0 <= 0.94 * w and y1 - y0 <= 0.94 * h:
            break
        size -= 1
    d.multiline_text(((w - x1 - x0) // 2, (h - y1 - y0) // 2), text, fill=ink, **k)
    return im


def noise(w, h, mode="RGB"):
    r = random.Random(w * 10007 + h)
    n = len(mode)
    return Image.frombytes(mode, (w, h), bytes(r.randrange(256) for _ in range(w * h * n)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save = lambda im, name, **k: im.save(OUT / name, **k)
    save(shapes(), "shapes.png", optimize=True)
    save(text(), "text.png", optimize=True)
    save(chart(), "chart.png", optimize=True)
    save(shapes(3000, 2250), "large.png", optimize=True)         # over the default pixel cap
    save(noise(97, 131), "noise.png")                       # enlarged, not a multiple of 32
    save(noise(70, 61, "RGBA"), "alpha.png")                # transparency
    save(noise(90, 64, "L"), "gray.png")
    save(noise(9, 400), "thin.png")                         # a long side far over the short one
    pal = shapes(320, 240).quantize(8)
    save(pal, "palette.png", transparency=0)                # palette with a transparent entry
    photo = Image.blend(shapes(), noise(80, 60).resize((640, 480), Image.BICUBIC), 0.35)
    save(photo, "photo.jpg", quality=90)
    ex = Image.Exif()
    ex[0x0112] = 6                                          # stored on its side: rotate by 90 degrees to view
    save(text().rotate(90, expand=True), "rotated.jpg", quality=92, exif=ex)
    save(text(), "lossless.webp", lossless=True)
    save(photo.resize((320, 240)), "lossy.webp", quality=80)
    SIGNS.mkdir(parents=True, exist_ok=True)
    names = {}
    for i, (words, w, h, *how) in enumerate(SIGN_LIST):
        name = f"{i:02}-{w}x{h}.png"
        sign(words, w, h, *how).save(SIGNS / name, optimize=True)
        names[name] = words.replace("|", " ")
    (SIGNS / "signs.json").write_text(json.dumps(names, indent=1) + "\n")
    save(shapes(320, 240), "two-frames.gif", save_all=True, append_images=[Image.new("RGB", (320, 240), "black")])


if __name__ == "__main__":
    main()
