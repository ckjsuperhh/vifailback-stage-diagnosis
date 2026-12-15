"""Deterministic RGB fixtures and a pixel-only detector for this camera view."""
from dataclasses import dataclass
from typing import Optional, Tuple
import struct
import zlib

WIDTH, HEIGHT, TABLE = 144, 86, 72
DT = 0.25
INSTRUCTION = "将红色积木抓起并放入绿色盒子"
COLORS = {
    "block": (230, 86, 72),
    "wrist": (65, 125, 230),
    "goal": (45, 163, 117),
}


@dataclass(frozen=True)
class Frame:
    step: int
    action: str
    closed: bool
    rgb: bytes

    @property
    def time(self):
        return self.step * DT


@dataclass(frozen=True)
class Observation:
    step: int
    action: str
    closed: bool
    block: Optional[Tuple[float, float]]
    wrist: Optional[Tuple[float, float]]
    goal: Optional[Tuple[float, float]]

    @property
    def time(self):
        return self.step * DT


def perceive(frame):
    """Estimate each colored marker centroid from the current pixels."""
    totals = {color: [0, 0, 0] for color in COLORS.values()}
    for pixel, color in enumerate(struct.iter_unpack("BBB", frame.rgb)):
        hit = totals.get(color)
        if hit is not None:
            x, y = pixel % WIDTH, pixel // WIDTH
            hit[0] += x
            hit[1] += y
            hit[2] += 1
    centers = {
        name: (x / count, y / count) if count >= 9 else None
        for name, (x, y, count) in (
            (name, totals[color]) for name, color in COLORS.items()
        )
    }
    return Observation(frame.step, frame.action, frame.closed, **centers)


def render(wrist, block, closed):
    pixels = bytearray(bytes((239, 243, 248)) * (WIDTH * HEIGHT))

    def rectangle(x, y, w, h, color):
        for row in range(max(y, 0), min(y + h, HEIGHT)):
            left, right = max(0, x), min(WIDTH, x + w)
            if right > left:
                start = (row * WIDTH + left) * 3
                pixels[start:start + (right - left) * 3] = bytes(color) * (right - left)

    rectangle(0, TABLE, WIDTH, 14, (204, 214, 225))
    rectangle(110, 62, 20, 10, (182, 224, 206))
    rectangle(111, 69, 18, 3, COLORS["goal"])
    x, y = wrist
    rectangle(x - 2, 0, 5, y, (137, 151, 169))
    rectangle(x - 4, y - 2, 9, 5, COLORS["wrist"])
    gap = 5 if closed else 8
    for offset in (-gap, gap):
        rectangle(x + offset - 1, y + 2, 2, 8, (65, 78, 97))
    if block is not None:
        bx, by = block
        rectangle(bx - 4, by - 4, 9, 9, COLORS["block"])
    return bytes(pixels)


def png(rgb):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    stride = WIDTH * 3
    rows = b"".join(b"\0" + rgb[i:i + stride] for i in range(0, len(rgb), stride))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


# Independent fixture labels. They are read only by the evaluator.
CASES = {
    "success": ("正常放置", None, None),
    "empty_grasp": ("慢速抬升 · 抓取失败", "grasp_failure", 11),
    "slip": ("遮挡后重新可见 · 滑落", "slip", 18),
    "off_target": ("目标区外释放", "off_target", 15),
    "occluded": ("目标持续遮挡", None, None),
}


def frames(case):
    block = (36, 67)
    specs = [
        ("approach", False, (20, 39), block),
        ("approach", False, (36, 55), block),
        ("grasp", True, (36, 59), block),
    ]
    if case == "empty_grasp":
        for y in range(58, 44, -1):
            specs.append(("lift", True, (36, y), block))
    else:
        for y in range(55, 26, -4):
            visible_block = None if case == "occluded" else (36, y + 8)
            specs.append(("lift", True, (36, y), visible_block))
        if case == "slip":
            for x in range(46, 111, 10):
                specs.append(("move", True, (x, 27), None))
            specs.extend(("move", True, (116, 27), (96, 67)) for _ in range(3))
        elif case != "occluded":
            release_x = 100 if case == "off_target" else 120
            for x in (55, 78, release_x):
                specs.append(("move", True, (x, 27), (x, 35)))
            specs.append(("place", True, (release_x, 59), (release_x, 67)))
            specs.extend(
                ("place", False, (release_x, 50), (release_x, 67)) for _ in range(3)
            )
    for step, (action, closed, wrist, visible_block) in enumerate(specs):
        yield Frame(step, action, closed, render(wrist, visible_block, closed))


