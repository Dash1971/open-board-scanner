#!/usr/bin/env python3
"""Run this project's models and three other projects' models on the same boards.

    python tools/compare_models.py --others data/external/others --renders data/external/boards \\
        --labels eval/private/labels/a.json --photos eval/private/a --fold 0 5 --out results/comparison

With --test-source and --fold the real test is the boards a training run held
out, and --also scores the reader from that run beside the released one. One
photo is in memory at a time.

Every model is given the same input: the board already cut out, upright, as a
512 x 512 image. A board counts as exact when all 64 squares match, either
as they appear or turned half round, so no model is judged on which side it
thinks is at the bottom. The two models
that can take a whole photo are also scored that way on the real photos.

The other projects' files are not part of this repository. The versions used,
with the hashes they were checked against, are recorded in the Mobile Maia
study this follows:
https://github.com/Dash1971/mobile-maia-research/tree/main/studies/offline-board-recognition-2026-11-13

    chessq-lite-v4-int8.onnx      ChessQ Lite V4, as served by Lichess
    fenshot-chess-tiles-v2.onnx   Fenshot
    fenify-model.pt               Fenify
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boardscan.geometry import rectify  # noqa: E402
from boardscan.pipeline import SYMBOLS, find_board, onnx_finder, onnx_reader, read_board  # noqa: E402

SIDE = 512
BOX = np.array([[0, 0], [SIDE, 0], [SIDE, SIDE], [0, SIDE]], np.float32) - 0.5
IMAGENET_MEAN, IMAGENET_STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def session(path: Path):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def ours(reader):
    return lambda crop: read_board(reader, crop, BOX)[0]


def chessq(path: Path):
    """ChessQ Lite: any image resized to 644 x 644, ImageNet normalisation, 64 x 13 logits in our class order."""
    net = session(path)
    name = net.get_inputs()[0].name

    def read(image: np.ndarray) -> np.ndarray:
        resized = np.asarray(Image.fromarray(image).resize((644, 644), Image.Resampling.BILINEAR), np.float32) / 255.0
        tensor = ((resized - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None].astype(np.float32)
        outputs = dict(zip([output.name for output in net.get_outputs()], net.run(None, {name: tensor})))
        return outputs["logits"][0].argmax(axis=-1).reshape(8, 8)

    return read


def fenshot(path: Path):
    """Fenshot: grey 256 x 256 board cut into 32 x 32 tiles, first tile at a1; classes "1KQRBNPkqrbnp"."""
    net = session(path)
    order = np.array([SYMBOLS.index("" if symbol == "1" else symbol) for symbol in "1KQRBNPkqrbnp"])

    def read(crop: np.ndarray) -> np.ndarray:
        grey = crop.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        board = cv2.resize(grey, (256, 256), interpolation=cv2.INTER_LINEAR) / 255.0
        tiles = np.stack([board[(7 - rank) * 32 : (8 - rank) * 32, file * 32 : (file + 1) * 32].reshape(1024) for rank in range(8) for file in range(8)])
        probabilities = net.run(["probs"], {"tiles": tiles.astype(np.float32)})[0]
        return order[probabilities.argmax(axis=1)].reshape(8, 8)[::-1]

    return read


def fenify(path: Path):
    """Fenify: grey 300 x 300 image in three channels, ImageNet normalisation; 64 x 13 outputs starting at a1."""
    import torch

    torch.set_num_threads(2)
    net = torch.jit.load(str(path), map_location="cpu").eval()

    def read(crop: np.ndarray) -> np.ndarray:
        grey = Image.fromarray(crop).convert("L").resize((300, 300), Image.Resampling.BILINEAR)
        image = np.repeat(np.asarray(grey, np.float32)[..., None] / 255.0, 3, axis=2)
        tensor = torch.from_numpy(((image - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None].astype(np.float32))
        with torch.no_grad():
            return net(tensor).squeeze(0).argmax(dim=1).numpy().reshape(8, 8)[::-1]

    return read


def wrong(seen: np.ndarray, truth: np.ndarray) -> int:
    """Wrong squares, taking the better of the board as seen and turned half round.

    ChessQ writes a board shown from Black's side as if seen from White's.
    That is a correct reading of the position, so either way up is accepted,
    for every model. Squares marked -1 in the truth are ones the print does
    not settle; they are not counted.
    """
    counted = truth >= 0
    return int(min(((seen != truth) & counted).sum(), ((seen[::-1, ::-1] != truth) & counted).sum()))


def tally(rows: list[tuple[str, int, float]]) -> dict:
    groups = sorted({row[0] for row in rows})
    summary = lambda chosen: {"boards": len(chosen), "exact": sum(row[1] == 0 for row in chosen), "wrong_squares": sum(row[1] for row in chosen)}  # noqa: E731
    return {**summary(rows), "milliseconds_per_board": round(1000 * sum(row[2] for row in rows) / max(1, len(rows)), 1), "by_group": {group: summary([row for row in rows if row[0] == group]) for group in groups}}


def labelled(labels: str, photos: str) -> list[SimpleNamespace]:
    """Every labelled board of one label file, in file order, without opening any image."""
    records = json.loads(Path(labels).read_text())["boards"].values()
    return [SimpleNamespace(source=record["source"], record=record, photo=Path(photos) / record["photo"]) for record in records if record["status"] == "done"]


def real_cases(boards: list[SimpleNamespace], around: float | None = None):
    """(group, upright crop, truth, whole photo, quarter turns) for each board, one photo in memory at a time.

    With `around`, the whole photo is replaced by the part of it round the board, with that share of the
    board's side as margin: a book page holds several diagrams, and a reader's screenshot holds one.
    """
    from label.store import crop_as_it_lies
    from train.real import around_board

    path, image = None, None
    for board in boards:
        if board.photo != path:
            loaded = cv2.imread(str(board.photo), cv2.IMREAD_COLOR)
            if loaded is None:
                raise FileNotFoundError(board.photo)
            path, image = board.photo, cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
        turns = int(board.record["quarter_turns"])
        crop = np.ascontiguousarray(np.rot90(rectify(image, np.asarray(board.record["corners"], np.float32), SIDE), turns))
        scene = image if around is None else around_board(image, np.asarray(board.record["corners"], np.float32), around)[0]
        truth = np.rot90(crop_as_it_lies(board.record), turns).copy()
        for name in board.record.get("unsure", []):  # squares named as the board is displayed, like "d1"
            truth[8 - int(name[1]), "abcdefgh".index(name[0])] = -1
        yield board.source, crop, truth, scene, turns


def render_cases(renders: Path):
    for line in (renders / "manifest.jsonl").read_text().splitlines():
        item = json.loads(line)
        image = cv2.cvtColor(cv2.imread(str(renders / item["image"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        left, top, right, bottom = item["board_box_xyxy"]
        crop = cv2.resize(image[top:bottom, left:right], (SIDE, SIDE), interpolation=cv2.INTER_AREA if right - left > SIDE else cv2.INTER_LINEAR)
        truth = np.array([0 if symbol == "." else SYMBOLS.index(symbol) for symbol in item["screen_labels_row_major"]]).reshape(8, 8)
        yield item["piece_set"], crop, truth, None, 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--others", type=Path, required=True, help="folder holding the three other projects' model files")
    parser.add_argument("--finder", default=str(ROOT / "runs/finder-v1/boardfinder-int8.onnx"))
    parser.add_argument("--reader", default=str(ROOT / "runs/boardnet-v6/boardnet-int8.onnx"))
    parser.add_argument("--also", action="append", default=[], metavar="NAME=READER", help="another of our readers to score beside the main one, such as a run with the test boards held out")
    parser.add_argument("--renders", type=Path, help="rendered boards with manifest.jsonl (see train/evaluate_renders.py)")
    parser.add_argument("--labels", action="append", default=[])
    parser.add_argument("--photos", action="append", default=[])
    parser.add_argument("--fold", type=int, nargs=2, metavar=("I", "K"))
    parser.add_argument("--fold-sets", type=int, help="draw the fold from the first this-many --labels files only")
    parser.add_argument("--test-source", action="append", default=[], help="keep every board of this source (repeatable)")
    parser.add_argument("--extra", action="append", nargs=3, default=[], metavar=("NAME", "LABELS", "PHOTOS"), help="one more real test, using every labelled board of a label file")
    parser.add_argument("--around-board", type=float, metavar="MARGIN", help="for the --extra tests, give the whole-image route the part of the page round each board, with this share of the board's side as margin")
    parser.add_argument("--held-back", type=Path, nargs="+", default=[], metavar="FILE", help="split each --extra test in two: NAME_held_back for the boards on the pages these files list (as train.finetune --test-photos), NAME for the rest")
    parser.add_argument("--tests-only", action="store_true", help="with --held-back, leave out the boards that are not on the listed pages")
    parser.add_argument("--note", help="what our readers were trained on, written into the output")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.labels) != len(args.photos):
        raise SystemExit("give one --photos folder for every --labels file")

    finder = onnx_finder(args.finder)
    readers = {"open-board-scanner": onnx_reader(args.reader), **{name: onnx_reader(path) for name, path in (pair.split("=", 1) for pair in args.also)}}
    whole_chessq = chessq(args.others / "chessq-lite-v4-int8.onnx")
    models = {
        **{name: ours(reader) for name, reader in readers.items()},
        "chessq-lite-v4-int8": whole_chessq,
        "fenshot": fenshot(args.others / "fenshot-chess-tiles-v2.onnx"),
        "fenify": fenify(args.others / "fenify-model.pt"),
    }
    # The two projects that can take a whole photo. ChessQ does not turn the board, so it is given the photo upright.
    routes = {
        **{name: (lambda image, turns, reader=reader: read_board(reader, image, find_board(finder, image)[0])[0]) for name, reader in readers.items()},
        "chessq-lite-v4-int8": lambda image, turns: whole_chessq(np.ascontiguousarray(np.rot90(image, turns))),
    }

    tests: dict = {}
    if args.labels:
        from train.finetune import split

        sets = [labelled(*pair) for pair in zip(args.labels, args.photos)]
        boards = [board for group in sets for board in group]
        if args.fold or args.test_source:
            pool = sum(len(group) for group in sets[: args.fold_sets]) if args.fold_sets else None
            boards = split(boards, args.test_source, tuple(args.fold) if args.fold else None, 0, pool)[1]
        tests["real_photos"] = (len(boards), real_cases(boards))
    held_back = {photo for path in args.held_back for photo in json.loads(path.read_text())["photos"]}
    for name, labels, photos in args.extra:
        boards = labelled(labels, photos)
        kept = [board for board in boards if board.record["photo"] in held_back]
        if kept:
            tests[name + "_held_back"] = (len(kept), real_cases(kept, args.around_board))
            boards = [board for board in boards if board.record["photo"] not in held_back]
        if boards and not (kept and args.tests_only):
            tests[name] = (len(boards), real_cases(boards, args.around_board))
    if args.renders:
        tests["rendered_boards"] = (None, render_cases(args.renders))

    report: dict = {"input": "board cut out, upright, 512 x 512", "threads": 2}
    if args.note:
        report["note"] = args.note
    for test, (count, items) in tests.items():
        cut, whole = {name: [] for name in models}, {name: [] for name in routes}
        for done, (group, crop, truth, image, turns) in enumerate(items, 1):
            for name, read in models.items():
                began = time.perf_counter()
                seen = read(crop)
                cut[name].append((group, wrong(seen, truth), time.perf_counter() - began))
            if image is not None:
                for name, route in routes.items():
                    began = time.perf_counter()
                    seen = route(image, turns)
                    whole[name].append((group, wrong(seen, truth), time.perf_counter() - began))
            if done % 200 == 0:
                print(test, done, "of", count or "?", flush=True)
        report[test] = {name: tally(rows) for name, rows in cut.items()}
        for name in models:
            print(test, name, report[test][name]["exact"], "of", report[test][name]["boards"], flush=True)
        if any(whole.values()):
            report[test + "_whole_image"] = {name: tally(rows) for name, rows in whole.items()}
            for name in routes:
                print(test, "whole image", name, report[test + "_whole_image"][name]["exact"], "of", len(whole[name]), flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "comparison.json").write_text(json.dumps(report, indent=1) + "\n")  # after every test, so a stopped run keeps what it finished


if __name__ == "__main__":
    main()
