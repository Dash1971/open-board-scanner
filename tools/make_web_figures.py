#!/usr/bin/env python3
"""Draw the pictures for the web report in web/figures/.

    python tools/make_web_figures.py --finder runs/finder-v1/boardfinder-int8.onnx --reader runs/boardnet-v7/boardnet-int8.onnx

Runs both models on the sample images in docs/integration/, draws what they
found and read, and renders one position in several openly licensed piece
sets. Stops if any reading is wrong, so the page never shows a wrong result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from boardgen.assets import piece
from boardscan.geometry import rectify
from boardscan.pipeline import onnx_finder, onnx_reader, scan

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "docs" / "integration"
OUT = ROOT / "web" / "figures"
LIGHT, DARK = (240, 217, 181), (181, 136, 99)  # Lichess brown board
OUTLINE = (42, 120, 214)  # the report's blue
SETS = ("cburnett", "merida", "fantasy", "pixel", "shapes", "mpchess")  # GPL, MIT, AGPL, CC BY-SA
SET_POSITION = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R"


def board(placement: str, size: int, set_name: str = "cburnett") -> np.ndarray:
    """An upright board, White at the bottom, as RGB uint8."""
    square = size // 8
    image = np.zeros((square * 8, square * 8, 3), np.float32)
    for row, rank in enumerate(placement.split("/")):
        col = 0
        for char in rank:
            if char.isdigit():
                for _ in range(int(char)):
                    image[row * square : (row + 1) * square, col * square : (col + 1) * square] = LIGHT if (row + col) % 2 == 0 else DARK
                    col += 1
                continue
            cell = image[row * square : (row + 1) * square, col * square : (col + 1) * square]
            cell[:] = LIGHT if (row + col) % 2 == 0 else DARK
            art = piece(set_name, char, square)
            cell[:] = cell * (1.0 - art[..., 3:]) + art[..., :3]
            col += 1
    return np.clip(image, 0, 255).astype(np.uint8)


def outlined(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The photo with the found board outlined and its corners marked."""
    out = image.copy()
    scale = max(image.shape[:2]) / 1024
    points = np.round(corners * 16).astype(np.int32)
    cv2.polylines(out, [points], True, OUTLINE, max(2, round(5 * scale)), cv2.LINE_AA, shift=4)
    for x, y in corners:
        centre = (round(x * 16), round(y * 16))
        cv2.circle(out, centre, round(13 * scale) * 16, (255, 255, 255), -1, cv2.LINE_AA, shift=4)
        cv2.circle(out, centre, round(9 * scale) * 16, OUTLINE, -1, cv2.LINE_AA, shift=4)
    return out


def save(image: np.ndarray, name: str) -> None:
    path = OUT / name
    picture = Image.fromarray(image)
    if path.suffix == ".webp":
        picture.save(path, quality=82, method=6)
    else:
        picture.save(path, optimize=True)
    print(f"{path.relative_to(ROOT)}  {picture.width} x {picture.height}  {path.stat().st_size // 1024} KB")


def hero(photo: np.ndarray, result: np.ndarray) -> np.ndarray:
    """Photo on the left, the board it became on the right, an arrow between, on transparent-looking paper white."""
    width, height = 1280, 720
    canvas = np.full((height, width, 3), 247, np.uint8)
    canvas[:] = (247, 246, 242)
    ph = 640
    pw = round(photo.shape[1] * ph / photo.shape[0])
    left = cv2.resize(photo, (pw, ph), interpolation=cv2.INTER_AREA)
    x0 = 70
    canvas[40 : 40 + ph, x0 : x0 + pw] = left
    side = 480
    right = cv2.resize(result, (side, side), interpolation=cv2.INTER_AREA)
    bx = width - 70 - side
    by = (height - side) // 2
    canvas[by : by + side, bx : bx + side] = right
    ax0, ax1, ay = x0 + pw + 40, bx - 40, height // 2
    cv2.line(canvas, (ax0, ay), (ax1 - 18, ay), (82, 81, 78), 6, cv2.LINE_AA)
    cv2.fillPoly(canvas, [np.array([(ax1, ay), (ax1 - 30, ay - 18), (ax1 - 30, ay + 18)], np.int32)], (82, 81, 78), cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finder", required=True)
    parser.add_argument("--reader", required=True)
    args = parser.parse_args()
    finder, reader = onnx_finder(args.finder), onnx_reader(args.reader)
    expected = json.loads((SAMPLES / "expected.json").read_text())["images"]
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ("book-photo-sideways.png", "book-photo.png", "screenshot.png"):
        image = cv2.cvtColor(cv2.imread(str(SAMPLES / name)), cv2.COLOR_BGR2RGB)
        found = scan(finder, reader, image)
        if found.placement() != expected[name]["placement"]:
            raise SystemExit(f"{name}: read {found.placement()}, expected {expected[name]['placement']}")
        stem = Path(name).stem
        save(outlined(image, found.corners), f"{stem}-found.webp")
        save(board(found.placement(), 512), f"{stem}-read.png")
        results[stem] = (image, found)
    image, found = results["book-photo-sideways"]
    save(cv2.resize(rectify(image, found.corners), (512, 512), interpolation=cv2.INTER_CUBIC), "book-photo-sideways-crop.webp")
    image, found = results["book-photo"]
    save(hero(outlined(image, found.corners), board(found.placement(), 480)), "hero.webp")
    for set_name in SETS:
        drawn = board(SET_POSITION, 256, set_name)
        framed = cv2.copyMakeBorder(drawn, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        found = scan(finder, reader, framed)
        if found.placement() != SET_POSITION:
            raise SystemExit(f"{set_name}: read {found.placement()}")
        save(drawn, f"set-{set_name}.png")


if __name__ == "__main__":
    main()
