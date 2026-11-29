"""The labels of the second book collection, and the typed boards of the Gutenberg book."""

import importlib.util
import json
from pathlib import Path

from label.store import rows_to_grid

ROOT = Path(__file__).resolve().parent.parent


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_published_labels_are_well_formed():
    rows = json.loads((ROOT / "assets" / "book_diagrams_2.json").read_text())
    assert len({(row["set"], row["id"]) for row in rows}) == len(rows) == 4100
    for row in rows:
        assert row["set"] in ("fresh", "a", "b", "c") and row["status"] in ("done", "skip")
        assert len(row["corners"]) == 4
        if row["status"] == "done":
            assert rows_to_grid(row["seen"]).shape == (8, 8)
            assert row["checks"] in (0, 1, 2, 3)
    done = [row for row in rows if row["status"] == "done"]
    test = [row for row in done if row["set"] == "c" or row.get("held_back")]
    assert (len(done), len(test)) == (3992, 1202)
    # Every test board was checked by eye twice; only training boards were taken on the readers' agreement.
    assert all(row["checks"] >= 2 for row in test)
    assert not any(row.get("held_back") for row in rows if row["set"] == "c")


def test_no_test_page_is_trained_on(tmp_path, monkeypatch):
    tool = load_tool("book_labels_2")
    monkeypatch.setattr(tool, "FOLDER", tmp_path)
    tool.restore()
    test_pages = set(json.loads((tmp_path / "test-photos.json").read_text())["photos"])
    held_back = set(json.loads((tmp_path / "held-back.json").read_text())["photos"])
    assert held_back < test_pages
    boards = {name: json.loads((tmp_path / name / "labels.json").read_text())["boards"] for name in tool.SETS}
    assert all(record["photo"] in test_pages for record in boards["c"].values())
    trained = [record for name in ("fresh", "a", "b") for record in boards[name].values() if record["status"] == "done" and record["photo"] not in test_pages]
    assert len(trained) == 2790
    # A page is either a test page or a training page, across all four sets.
    assert not {record["photo"] for record in trained} & test_pages


def test_typed_boards_are_read_from_the_text():
    tool = load_tool("fetch_gutenberg_diagrams")
    lines = ["        ---------------------------------------"]
    for rank in range(8, 0, -1):
        cells = ["    "] * 8
        if rank == 7:
            cells[5], cells[7] = " #K ", " ^K "
        if rank == 6:
            cells[2], cells[7] = " ^Kt", " ^P "
        lines.append(f"     {rank} |" + "|".join(cells) + "|")
        lines.append("       |---------------------------------------|")
    lines += ["         A    B    C    D    E    F    G    H", "", "                Diag. 74"]
    boards = tool.typed_boards("\n".join(lines))
    assert list(boards) == [74]
    assert tool.placement(boards[74]) == "......../.....k.K/..N....P/......../......../......../......../........"
    assert tool.cell(" * ") is None
