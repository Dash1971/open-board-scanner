#!/usr/bin/env python3
"""List the web report's files, with sizes and SHA-256, in web/website-files.json.

    python tools/web_manifest.py

mobilemaia.org imports exactly these files from a pinned commit and checks each
one against this list. Re-run after changing anything in web/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
TEXT = {"article-body.html": "research-source/board-scanner/article-body.html", "index-card.json": "research-source/board-scanner/index-card.json"}


def main() -> None:
    files = []
    for path in sorted(WEB.rglob("*")):
        relative = path.relative_to(WEB).as_posix()
        if not path.is_file() or relative == "website-files.json" or path.name.startswith("."):
            continue
        data = path.read_bytes()
        target = TEXT.get(relative, f"site/research/board-scanner/{relative}")
        files.append({"source": f"web/{relative}", "target": target, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    (WEB / "website-files.json").write_text(json.dumps({"files": files}, indent=2) + "\n")
    print(f"{len(files)} files, {sum(row['bytes'] for row in files) // 1024} KB")


if __name__ == "__main__":
    main()
