#!/usr/bin/env python3
"""Diagrams of a printed book with positions typed by hand: Project Gutenberg's Chess Strategy.

Edward Lasker, Chess Strategy (1915 translation), Project Gutenberg ebook
5614. The HTML edition has scans of the 167 printed diagrams; the plain-text
edition has each of them typed out as a text board by a volunteer. Those
positions were typed by a person and never read by a model, which makes this
a check on labels that no reader had a hand in.

    python tools/fetch_gutenberg_diagrams.py

writes data/external/gutenberg-5614/images/diagNN.jpg and labels.json, and
`python -m train.scoreboard` then has a "typed book" row. The Wayback Machine
has both files if gutenberg.org is not reachable:

    --zip  https://web.archive.org/web/20251224191508id_/https://www.gutenberg.org/cache/epub/5614/pg5614-h.zip
    --text https://web.archive.org/web/2026id_/https://www.gutenberg.org/cache/epub/5614/pg5614.txt

Diagram 2 marks squares with stars and is left out: 166 boards. On three
squares the typed board and the print differ, and the label follows the
print (see FOLLOW_THE_PRINT). egdels, the author of MoveAPiece
(https://github.com/egdels/moveapiece), pointed out this book and the first
two of those squares.

This is not a book the reader has never seen: BoardNet is trained on 42
diagrams from another scan of it (Internet Archive item chessstrategy00lask).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "external" / "gutenberg-5614"
ZIP = "https://www.gutenberg.org/cache/epub/5614/pg5614-h.zip"
TEXT = "https://www.gutenberg.org/cache/epub/5614/pg5614.txt"
ROW = re.compile(r"^\s*([1-8])\s*\|(.*)\|\s*$")
NUMBER = re.compile(r"^\s*Diag(?:ram)?\.?\s*#?(\d+)", re.I)
PIECE = {"K": "k", "Q": "q", "R": "r", "B": "b", "Kt": "n", "P": "p"}
# Diagram and square: what the print shows, where the typed board says something else.
FOLLOW_THE_PRINT = {
    (43, "a1"): "K",  # typed as a second black king
    (133, "g8"): "k",  # typed as a second black queen
    (74, "c6"): "n",  # typed as white; printed black
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "open-board-scanner"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return reply.read()


def cell(text: str) -> str | None:
    text = text.strip()
    if not text:
        return "."
    if text[0] in "^#" and text[1:].strip() in PIECE:
        letter = PIECE[text[1:].strip()]
        return letter.upper() if text[0] == "^" else letter
    return None  # a mark that is not a piece


def typed_boards(text: str) -> dict[int, list[list[str | None]]]:
    """Every text board that is followed by its diagram number, rank 8 first."""
    boards, rows = {}, {}
    for line in text.splitlines():
        found = ROW.match(line)
        if found:
            cells = found.group(2).split("|")
            if len(cells) == 8:
                rows[int(found.group(1))] = [cell(part) for part in cells]
            continue
        number = NUMBER.match(line)
        if number and len(rows) == 8:
            boards[int(number.group(1))] = [rows[rank] for rank in range(8, 0, -1)]
        if number:
            rows = {}
    return boards


def placement(board: list[list[str]]) -> str:
    """Eight ranks, top first, with a dot for an empty square: what train.scoreboard's grid_of reads."""
    return "/".join("".join(row) for row in board)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", default=ZIP, help="the HTML edition as a zip")
    parser.add_argument("--text", default=TEXT, help="the plain-text edition")
    args = parser.parse_args()
    boards = typed_boards(fetch(args.text).decode("utf-8-sig"))
    labels = {}
    for number, board in sorted(boards.items()):
        if any(square is None for row in board for square in row):
            continue
        for (diagram, name), piece in FOLLOW_THE_PRINT.items():
            if diagram == number:
                board[8 - int(name[1])]["abcdefgh".index(name[0])] = piece
        labels[f"diag{number:02d}.jpg"] = placement(board)
    (FOLDER / "images").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(fetch(args.zip))) as archive:
        for name in labels:
            (FOLDER / "images" / name).write_bytes(archive.read(f"images/{name}"))
    (FOLDER / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    print(f"{FOLDER}: {len(labels)} diagrams with typed positions")


if __name__ == "__main__":
    main()
