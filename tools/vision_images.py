#!/usr/bin/env python3
"""Make the test images in fixtures/vision (drawn here, no outside material): needs Pillow; tools/vision_images.py

shapes, text and chart are pictures a model can be asked about; the others are the file kinds and odd sizes the decoder
and the resize have to get right.
"""
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "vision"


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
    save(shapes(320, 240), "two-frames.gif", save_all=True, append_images=[Image.new("RGB", (320, 240), "black")])


if __name__ == "__main__":
    main()
