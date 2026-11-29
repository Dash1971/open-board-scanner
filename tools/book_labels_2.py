#!/usr/bin/env python3
"""Labels for the printed diagrams collected on 29 November 2026, from BoardNet v7 on.

Four sets, 4,100 diagrams from 133 books and magazines (31 are in both a and b):

    fresh   317 diagrams from 16 books
    a     3,003 diagrams from 92 books chosen for piece styles the reader had not met
    b       326 diagrams with arrows, circles or other marks drawn on them
    c       454 diagrams from 22 books that are never trained on: a test of unseen books

Sets fresh, a and b are trained on, apart from the boards left out and the
pages held back (below).

The pages are kept out of the repository: most of the books are in copyright.
What is kept, in assets/book_diagrams_2.json, is where each diagram is and
what it shows, so the labelled sets can be rebuilt by anyone who has the pages:

    python tools/book_labels_2.py restore     # data/external/books2/<set>/labels.json
    python tools/book_labels_2.py export      # the other way, after labelling

A page is named pages/<item>__p<number>.png: page <number> of the PDF of the
item <item>, counting from 1, rendered 1,400 pixels wide unless the row gives
another "width". Most items are Internet Archive identifiers; the rest are
free PDFs from the sites THIRD_PARTY.md lists. There is no script that
fetches them. Twenty boards of set c are browser captures of a publisher's
free sample, 1,280 pixels wide.

How the positions were made. Three readers read every board: BoardNet v6,
ChessQ Lite V4 and Fenify. Where all three gave the same position, v6 was
sure of every square and read the same at two outlines, the position was
taken unchecked ("checks": 0): 1,341 boards, all in training. Among 670
boards of that kind that were checked anyway, none was wrong. Every other
board, every marked board and every test board was checked by eye against
the print ("checks": 1). Every test board, every board changed by the first
check and every doubtful one was checked a second time with the print beside
a drawing of the label (2), and the squares on which the two checks differed
were looked at a third time (3). A board that could not be read, and a
diagram that prints letters for pieces, is marked "skip". A square the print
does not settle, such as a queen printed the same for both sides, is listed
under "unsure": it is not trained on or scored.

In sets fresh, a and b about a fifth of each book's boards, whole pages at a
time, are marked "held_back": chosen from a fixed seed before any board was
read, and never trained on. restore writes them to held-back.json, and writes
test-photos.json for `python -m train.finetune --test-photos`: those pages,
every page of set c, and the pages held back in assets/book_diagrams.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "external" / "books2"
PUBLISHED = ROOT / "assets" / "book_diagrams_2.json"
EARLIER = ROOT / "assets" / "book_diagrams.json"
SETS = ("fresh", "a", "b", "c")
HELD_BACK_RULE = "About a fifth of each book's boards in sets fresh, a and b, whole pages at a time, chosen from a fixed seed before any board was read. Never train on these pages."
TEST_RULE = "Held-back pages of the books of 28 and 29 November 2026, and every page of test set c. Never train on these pages."


def export() -> None:
    from PIL import Image

    held_back = set(json.loads((FOLDER / "held-back.json").read_text())["photos"])
    rows = []
    for name in SETS:
        widths: dict[str, int] = {}
        for key, record in json.loads((FOLDER / name / "labels.json").read_text())["boards"].items():
            if record["status"] not in ("done", "skip"):
                continue
            photo = record["photo"]
            if photo not in widths:
                widths[photo] = Image.open(FOLDER / name / photo).size[0]
            row = {"id": key, "set": name, "item": record["item"], "source": record["source"], "corners": record["corners"], "status": record["status"]}
            if widths[photo] != 1400:
                row["width"] = widths[photo]
            if record["status"] == "done":
                row |= {"seen": record["seen"], "white_at_bottom": record["white_at_bottom"], "quarter_turns": record["quarter_turns"], "checks": record["checks"]}
            elif record.get("note") == "letters":
                row["letters"] = True
            if record.get("unsure"):
                row["unsure"] = record["unsure"]
            if record.get("marks"):
                row["marked"] = True
            if name != "c" and photo in held_back:
                row["held_back"] = True
            rows.append(row)
    PUBLISHED.write_text("[\n" + ",\n".join(" " + json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n")
    done = [row for row in rows if row["status"] == "done"]
    test = sum(1 for row in done if row["set"] == "c" or row.get("held_back"))
    print(f"{PUBLISHED.relative_to(ROOT)}: {len(done)} labelled ({len(done) - test} to train on, {test} test), {len(rows) - len(done)} left out")


def restore() -> None:
    rows = json.loads(PUBLISHED.read_text())
    for name in SETS:
        boards = {}
        for row in rows:
            if row["set"] != name:
                continue
            record = {
                "photo": row["id"].partition("#")[0], "corners": row["corners"], "quarter_turns": row.get("quarter_turns", 0),
                "seen": row.get("seen", "8/8/8/8/8/8/8/8"), "white_at_bottom": row.get("white_at_bottom", True),
                "source": row["source"], "item": row["item"], "status": row["status"], "found": True, "read": {"model": "none", "corners": row["corners"]},
                "method": "sheets" if row.get("checks") else "agreed", "checks": row.get("checks", 0), "marks": bool(row.get("marked")),
            }  # fmt: skip
            if row.get("unsure"):
                record["unsure"] = row["unsure"]
            if row.get("letters"):
                record["note"] = "letters"
            boards[row["id"]] = record
        (FOLDER / name).mkdir(parents=True, exist_ok=True)
        (FOLDER / name / "labels.json").write_text(json.dumps({"version": 1, "photos": name, "boards": boards}, indent=1) + "\n")
        print(f"{FOLDER / name / 'labels.json'}: {len(boards)} boards")
    held_back = sorted({row["id"].partition("#")[0] for row in rows if row.get("held_back")})
    (FOLDER / "held-back.json").write_text(json.dumps({"rule": HELD_BACK_RULE, "photos": held_back}, indent=1) + "\n")
    earlier = {row["id"].partition("#")[0] for row in json.loads(EARLIER.read_text()) if row.get("held_back")}
    test = sorted(earlier | set(held_back) | {row["id"].partition("#")[0] for row in rows if row["set"] == "c"})
    (FOLDER / "test-photos.json").write_text(json.dumps({"rule": TEST_RULE, "photos": test}, indent=1) + "\n")
    print(f"{FOLDER / 'held-back.json'}: {len(held_back)} pages; {FOLDER / 'test-photos.json'}: {len(test)} pages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("export", "restore"))
    {"export": export, "restore": restore}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
