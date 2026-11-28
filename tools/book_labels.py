#!/usr/bin/env python3
"""Labels for printed diagrams from 36 more books, most of them printed after 1930.

The pages are kept out of the repository: many of the books are in copyright.
What is kept, in assets/book_diagrams.json, is where each diagram is and what
it shows, so the labelled set can be rebuilt by anyone who has the pages:

    python tools/book_labels.py restore     # data/external/books/*.json
    python tools/book_labels.py export      # the other way, after labelling

A page is named pages/<item>__p<number>.png: page <number> of the PDF of the
Internet Archive item <item>, counting from 1, rendered 1,400 pixels wide.
There is no script that fetches them. Seven boards are browser captures of
publishers' previews and have their own names.

The positions were read by BoardNet v5 and then every board was checked by
eye twice, the second time with the print and the label side by side. Squares
on which two other projects' readers agreed against the label were looked at
a third time without showing the label. A board that could not be read is
marked "skip". A square the print does not settle, such as a queen printed
the same for both sides, is listed under "unsure": it is not trained on or
scored.

restore writes three files in the labelling tool's format (label/store.py):
labels.json, labels-marks.json for the boards with arrows, circles or other
marks drawn on them, and held-back.json, the pages kept out of training as a
test (python -m train.finetune --test-photos).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "external" / "books"
PUBLISHED = ROOT / "assets" / "book_diagrams.json"
FILES = (("labels.json", False), ("labels-marks.json", True))
HELD_BACK_RULE = "About a fifth of each book's boards, whole pages at a time, drawn with seed 6; books with fewer than four boards are all trained on. Never train on these pages."


def export() -> None:
    held_back = set(json.loads((FOLDER / "held-back.json").read_text())["photos"])
    rows = []
    for name, marked in FILES:
        for key, record in json.loads((FOLDER / name).read_text())["boards"].items():
            if record["status"] not in ("done", "skip"):
                continue
            row = {"id": key, "source": record["source"], "corners": record["corners"], "status": record["status"]}
            if record["status"] == "done":
                row |= {"seen": record["seen"], "white_at_bottom": record["white_at_bottom"], "quarter_turns": record["quarter_turns"]}
            if record.get("unsure"):
                row["unsure"] = record["unsure"]
            if marked:
                row["marked"] = True
            if record["photo"] in held_back:
                row["held_back"] = True
            rows.append(row)
    PUBLISHED.write_text("[\n" + ",\n".join(" " + json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n")
    done = [row for row in rows if row["status"] == "done"]
    print(f"{PUBLISHED.relative_to(ROOT)}: {len(done)} labelled ({sum('held_back' in row for row in done)} held back), {len(rows) - len(done)} unusable")


def restore() -> None:
    rows = json.loads(PUBLISHED.read_text())
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, marked in FILES:
        boards = {}
        for row in rows:
            if bool(row.get("marked")) != marked:
                continue
            record = {
                "photo": row["id"].partition("#")[0], "corners": row["corners"], "quarter_turns": row.get("quarter_turns", 0),
                "seen": row.get("seen", "8/8/8/8/8/8/8/8"), "white_at_bottom": row.get("white_at_bottom", True),
                "source": row["source"], "status": row["status"], "found": True, "read": {"model": "none", "corners": row["corners"]}, "method": "sheets",
            }  # fmt: skip
            if row.get("unsure"):
                record["unsure"] = row["unsure"]
            boards[row["id"]] = record
        (FOLDER / name).write_text(json.dumps({"version": 1, "photos": FOLDER.name, "boards": boards}, indent=1) + "\n")
        print(f"{FOLDER / name}: {len(boards)} boards")
    pages = sorted({row["id"].partition("#")[0] for row in rows if row.get("held_back")})
    (FOLDER / "held-back.json").write_text(json.dumps({"rule": HELD_BACK_RULE, "photos": pages}, indent=1) + "\n")
    print(f"{FOLDER / 'held-back.json'}: {len(pages)} pages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("export", "restore"))
    {"export": export, "restore": restore}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
