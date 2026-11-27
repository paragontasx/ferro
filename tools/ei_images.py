#!/usr/bin/env python3
"""The three SYNTHETIC images of the `ei-v1` prompt set.

    python3 -I tools/ei_images.py [--out fixtures/prompts/ei-v1]

Standard library only (Python 3.9+), no third-party image and no font file: the digits come from a 5 x 7
bitmap written below, every pixel is computed, and the PNG is written with STORED (uncompressed) deflate
blocks, so the bytes depend on nothing but this file. Running it twice gives the same bytes; the test
`ei_v1_images_are_deterministic` regenerates them and compares with the committed files.

  img-digits.png  230 x 97,  RGB   "437" in dark blue on off-white (neither side a multiple of 40 px)
  img-blocks.png  200 x 160, RGBA  four colour blocks; a fully transparent frame and a half-transparent block
  img-chart.png   280 x 200, RGB   a bar chart: axes, four bars of values 3, 7, 5, 9, value labels on top
"""

import argparse
import struct
import sys
import zlib
from pathlib import Path

# A 5 x 7 bitmap per digit, rows top to bottom, '#' = ink. Drawn for this file.
FONT = {
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
}


class Canvas:
    """A W x H image of `channels` (3 or 4) bytes per pixel."""

    def __init__(self, width, height, channels, fill):
        assert channels in (3, 4) and len(fill) == channels
        self.w, self.h, self.c = width, height, channels
        self.px = bytearray(bytes(fill) * (width * height))

    def rect(self, x0, y0, x1, y1, colour):
        """Fills [x0, x1) x [y0, y1), clipped to the canvas."""
        assert len(colour) == self.c
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1)
        row = bytes(colour) * max(0, x1 - x0)
        for y in range(y0, y1):
            at = (y * self.w + x0) * self.c
            self.px[at : at + len(row)] = row

    def text(self, x, y, digits, scale, colour):
        """Draws `digits` with the 5 x 7 font at `scale` px per font pixel, one font pixel apart."""
        for k, ch in enumerate(digits):
            ox = x + k * 6 * scale
            for r, line in enumerate(FONT[ch]):
                for col, ink in enumerate(line):
                    if ink == "#":
                        self.rect(ox + col * scale, y + r * scale, ox + (col + 1) * scale, y + (r + 1) * scale, colour)

    def png(self):
        raw = bytearray()
        stride = self.w * self.c
        for y in range(self.h):
            raw.append(0)  # filter: none
            raw += self.px[y * stride : (y + 1) * stride]
        colour_type = 2 if self.c == 3 else 6
        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, colour_type, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", stored_zlib(bytes(raw))) + chunk(b"IEND", b"")


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def stored_zlib(data):
    """A zlib stream of stored deflate blocks: no compressor, so no library version changes the bytes."""
    out = bytearray(b"\x78\x01")
    if not data:
        out += b"\x01\x00\x00\xff\xff"
    for at in range(0, len(data), 65535):
        block = data[at : at + 65535]
        last = 1 if at + 65535 >= len(data) else 0
        out += struct.pack("<BHH", last, len(block), len(block) ^ 0xFFFF) + block
    out += struct.pack(">I", zlib.adler32(data) & 0xFFFFFFFF)
    return bytes(out)


def img_digits():
    c = Canvas(230, 97, 3, (247, 244, 236))
    scale = 9  # glyph 45 x 63; "437" is 3 * 54 - 9 = 153 px wide
    c.text((230 - 153) // 2, (97 - 63) // 2, "437", scale, (24, 40, 110))
    return c


def img_blocks():
    c = Canvas(200, 160, 4, (0, 0, 0, 0))  # fully transparent everywhere not drawn
    c.rect(10, 10, 100, 80, (220, 30, 30, 255))  # red
    c.rect(100, 10, 190, 80, (30, 160, 60, 255))  # green
    c.rect(10, 80, 100, 150, (40, 70, 210, 255))  # blue
    c.rect(100, 80, 190, 150, (240, 200, 20, 128))  # yellow, half transparent
    return c


def img_chart():
    c = Canvas(280, 200, 3, (255, 255, 255))
    left, base, top = 30, 170, 20
    c.rect(left, top, left + 2, base + 2, (0, 0, 0))  # y axis
    c.rect(left, base, 270, base + 2, (0, 0, 0))  # x axis
    unit = 14  # px per value unit: 9 -> 126 px
    colours = [(70, 130, 180), (200, 80, 60), (90, 170, 90), (150, 90, 170)]
    for k, (value, colour) in enumerate(zip((3, 7, 5, 9), colours)):
        x0 = left + 20 + k * 58
        c.rect(x0, base - value * unit, x0 + 36, base, colour)
        c.text(x0 + 13, base - value * unit - 18, str(value), 2, (0, 0, 0))  # value label, 10 x 14 px
    return c


IMAGES = {"img-digits.png": img_digits, "img-blocks.png": img_blocks, "img-chart.png": img_chart}


def write_all(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, make in IMAGES.items():
        data = make().png()
        (out / name).write_bytes(data)
        written[name] = data
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "fixtures" / "prompts" / "ei-v1"))
    args = ap.parse_args()
    for name, data in write_all(args.out).items():
        print(f"{name}: {len(data)} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
