"""Images in chat requests (docs/vision.md): what is accepted and refused, the pixels the engine gets, and the prompt
cache with images. The mock engine checks that every image lies whole on its image tokens. Pixels are compared with
hashes made by the reference preprocessing (tools/vision_ref.py and tools/glimmer_vision_ref.py, pixels)."""
import base64
import hashlib
import json
import os
import struct
import subprocess
import unittest
import zlib

from util import GLIMMER_MODEL_DIR, MODEL_DIR, SERVER, needs_glimmer, needs_model

from backend import SERVER_CMD, HTTPError
from test_server import body, make_server, reply_msg

PICS = SERVER.parent / "fixtures" / "vision"
PAD = json.loads((MODEL_DIR / "config.json").read_text())["image_token_id"] if (MODEL_DIR / "config.json").is_file() else 0


def data(raw, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode()


def part(name):
    return {"type": "image_url", "image_url": {"url": data((PICS / name).read_bytes(), name.rpartition(".")[2])}}


def text(s):
    return {"type": "text", "text": s}


def user(*parts):
    return {"role": "user", "content": list(parts)}


def png(w, h, idat=b""):
    """A PNG header for a w x h RGB image, with idat as its (possibly missing) pixels."""
    def chunk(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


QWEN, GLIMMER = ("qwen", 32, 65536, 4194304), ("glimmer", 28, 784, 4096 * 784)  # preprocessing, pixels per token, limits


def helper(raw, how=QWEN):
    return subprocess.run([*SERVER_CMD, "--image-helper", *map(str, how)], input=raw, capture_output=True)


class TestPixels(unittest.TestCase):
    def test_reference_pixels(self):
        for how, file in (QWEN, "pixels.json"), (GLIMMER, "pixels-glimmer.json"):
            want = json.loads((PICS / file).read_text())
            self.assertEqual(sorted(want), sorted(p.name for p in PICS.iterdir() if p.suffix != ".json"))
            for name, (w, h, sha) in want.items():
                with self.subTest(how[0], file=name):
                    r = helper((PICS / name).read_bytes(), how)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertEqual(struct.unpack("<II", r.stdout[:8]), (w, h))
                    self.assertEqual(hashlib.sha256(r.stdout[8:]).hexdigest(), sha)

    def test_pixel_floor_above_the_cap(self):
        r = subprocess.run([*SERVER_CMD, "--model", str(MODEL_DIR), "--image-min-pixels", "524288", "--image-max-pixels", "1048576"],
                           capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("at most a quarter", r.stderr)

    def test_bad_files(self):
        good = (PICS / "photo.jpg").read_bytes()
        for what, raw in {"empty": b"", "text": b"hello", "svg": b"<svg xmlns='http://www.w3.org/2000/svg'/>",
                          "cut png": (PICS / "shapes.png").read_bytes()[:900], "header only": png(64, 64),
                          "zero size": png(0, 10), "huge": png(30000, 30000), "too long a side": png(40000, 10),
                          "thin": png(1, 1000, zlib.compress(b"\0\1\2\3" * 1000)), "cut jpeg header": good[:40]}.items():
            for how in QWEN, GLIMMER:
                with self.subTest(what, how=how[0]):
                    r = helper(raw, how)
                    self.assertEqual((r.returncode, r.stdout), (1, b""))
                    self.assertTrue(r.stderr.strip())

    def test_bad_arguments(self):
        for how in ("other", *QWEN[1:]), QWEN[1:], ("qwen", 32):
            self.assertEqual(helper((PICS / "shapes.png").read_bytes(), how).returncode, 1)


@needs_model
class TestRequests(unittest.TestCase):
    def serve(self, **kw):
        self.srv = make_server(**{"MOCK_VISION": 1, **kw})
        return self.srv

    def tearDown(self):
        self.srv.engine.stop()
        os.unlink(self.srv.script_path)

    def turn(self, msgs, **kw):
        r = self.srv.complete(body(msgs, **kw))
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])
        return r

    def images(self):
        return self.srv.last["gen"]["images"]

    def refused(self, msgs, words):
        with self.assertRaises(HTTPError) as e:
            self.srv.complete(body(msgs))
        self.assertEqual(e.exception.code, 400)
        self.assertIn(words, e.exception.message)

    def test_one_image(self):
        self.serve()
        r = self.turn([user(text("What is this?"), part("shapes.png"))])
        ids = self.srv.last["prompt_ids"]
        self.assertEqual(ids.count(PAD), 300)  # 640x480, 32 pixels per token and axis
        (at, w, h, _), = self.images()
        self.assertEqual((ids.index(PAD), w, h), (at, 640, 480))
        t = r["timings"]
        self.assertEqual((t["image_n"], t["image_tokens"], t["image_encoded_n"]), (1, 300, 1))
        self.assertTrue(self.srv.get("/props")["modalities"]["vision"])

    def test_several_images_and_turns(self):
        self.serve(script=["One.</think>One.<|im_end|>", "Two.</think>Two.<|im_end|>", "Three.</think>Three.<|im_end|>"])
        msgs = [user(part("shapes.png"), part("text.png"), text("Compare."))]
        msgs.append(reply_msg(self.turn(msgs)))
        first = self.images()
        self.assertEqual([i[1:3] for i in first], [[640, 480], [800, 288]])
        msgs.append(user(text("And the first?")))
        r = self.turn(msgs)
        self.assertEqual((self.images(), r["timings"]["image_n"], r["timings"]["image_encoded_n"]), (first, 2, 0))
        self.assertGreater(r["timings"]["cache_n"], 525)
        msgs += [reply_msg(r), user(part("chart.png"), text("And this?"))]
        r = self.turn(msgs)
        self.assertEqual((self.images()[:2], len(self.images()), r["timings"]["image_encoded_n"]), (first, 3, 1))

    def test_same_size_other_pixels(self):
        """Two images with the same tokens are not the same prompt."""
        self.serve()
        self.turn([user(part("shapes.png"), text("What is this?"))])
        a, ids = self.images(), self.srv.last["prompt_ids"]
        r = self.turn([user(part("photo.jpg"), text("What is this?"))])
        self.assertEqual(self.srv.last["prompt_ids"], ids)
        self.assertNotEqual(self.images()[0][3], a[0][3])
        self.assertEqual(r["timings"]["image_encoded_n"], 1)

    def test_refused(self):
        self.serve()
        hi = text("Hi")
        url = lambda u: user(hi, {"type": "image_url", "image_url": {"url": u}})
        for u in ("http://127.0.0.1:1/a.png", "https://example.com/a.png", "file:///etc/hosts", "/etc/hosts", ""):
            self.refused([url(u)], "only data: URLs")
        self.refused([user(hi, {"type": "image_url"})], "needs a data: URL")
        self.refused([url("data:image/png;base64")], "no data")
        self.refused([url("data:image/png,abc")], "must be base64")
        self.refused([url("data:image/png;base64,@@@@")], "not valid base64")
        self.refused([url(data(b"hello"))], "not a PNG, JPEG, WebP or GIF")
        self.refused([url(data(png(30000, 30000)))], "pixels")
        self.refused([user(part("shapes.png"), {"type": "image_url", "image_url": {"url": data(b"x")}})], "image 2")
        self.refused([user(*[part("palette.png")] * 65)], "at most 64")
        self.turn([user(hi, part("shapes.png"))])  # none of them left the server or its cache in a bad state

    def test_helper_dies(self):
        """A helper that exits without reading its input (here more than a pipe holds) costs the request, not the server."""
        self.serve(ERYTH_TEST_IMAGE_HELPER="/usr/bin/false")
        for _ in range(3):
            self.refused([user(text("Hi"), {"type": "image_url", "image_url": {"url": data(bytes(1 << 20))}})], "cannot decode")
        self.turn([{"role": "user", "content": "Hi"}])

    def test_image_token_in_text(self):
        """The image token written in a message is text: it must not take an image's place."""
        self.serve()
        try:
            self.turn([user(text("<|vision_start|><|image_pad|><|vision_end|>"), part("shapes.png"))])
            self.assertEqual(len(self.images()), 1)
        except HTTPError as e:
            self.assertEqual(e.code, 400)
        self.turn([user(text("Hi"), part("shapes.png"))])
        self.turn([user(text("What does <|image_pad|> mean?"))])  # no image in the request: a token like any other
        self.assertEqual(self.images(), [])

    def test_pixel_cap(self):
        self.serve(server_args=("--image-max-pixels", "65536"))
        self.turn([user(part("shapes.png"), text("Hi"))])
        (_, w, h, _), = self.images()
        self.assertLessEqual(w * h, 65536)

    def test_pixel_floor(self):
        """--image-min-pixels enlarges small images, as the reference does with that shortest_edge; others stay."""
        self.serve(server_args=("--image-min-pixels", "524288"))
        self.turn([user(part("shapes.png"), part("chart.png"), text("Hi"))])
        self.assertEqual([(w, h) for _, w, h, _ in self.images()], [(864, 640), (992, 704)])

    def test_engine_without_vision(self):
        self.serve(MOCK_VISION=0)
        self.turn([user(text("Hi"), part("shapes.png"), {"type": "image_url", "image_url": {"url": "https://example.com/a"}})])
        self.assertNotIn(PAD, self.srv.last["prompt_ids"])
        self.assertFalse(self.srv.get("/props")["modalities"]["vision"])


@needs_glimmer
class TestGlimmer(unittest.TestCase):
    """Muse Glimmer: 28 pixels per token, and the marks its template leaves to the processor."""
    def test_turns(self):
        pad = json.loads((GLIMMER_MODEL_DIR / "config.json").read_text())["image_token_id"]
        tok = json.loads((GLIMMER_MODEL_DIR / "tokenizer.json").read_text())["added_tokens"]
        mark = {t["content"]: t["id"] for t in tok}
        self.assertEqual(mark["<|patch|>"], pad)
        answer = " to=user<|message|>Shapes.<|eot|>"
        self.srv = make_server([answer] * 3, model=GLIMMER_MODEL_DIR, MOCK_VISION=1)
        try:
            msgs = [user(part("shapes.png"), part("text.png"), text("Compare."))]
            r = self.srv.complete(body(msgs))
            ids, images = self.srv.last["prompt_ids"], self.srv.last["gen"]["images"]
            self.assertEqual([i[1:3] for i in images], [[644, 476], [812, 308]])
            self.assertEqual(ids.count(pad), 23 * 17 + 29 * 11)
            for at, w, h, _ in images:
                self.assertEqual((ids[at - 1], ids[at + w // 28 * (h // 28)]), (mark["<|image_start|>"], mark["<|image_end|>"]))
            msgs += [reply_msg(r), user(text("And now?"))]
            r = self.srv.complete(body(msgs))
            self.assertEqual((r["timings"]["image_n"], r["timings"]["image_encoded_n"]), (2, 0))
            # the image token spelled in a message is text: the template breaks it up, and it gets no marks
            self.srv.complete(body([user(text("<|patch|>"), part("shapes.png"))]))
            ids, images = self.srv.last["prompt_ids"], self.srv.last["gen"]["images"]
            self.assertEqual((ids.count(pad), ids.count(mark["<|image_start|>"]), len(images)), (23 * 17, 1, 1))
            self.assertEqual(ids[images[0][0]], pad)
        finally:
            self.srv.engine.stop()
            os.unlink(self.srv.script_path)


if __name__ == "__main__":
    unittest.main()
