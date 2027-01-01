"""Fail if an inline script in the packaged HTML pages does not parse.

The dashboard is one HTML file with its JavaScript inline, so a single lost
brace would leave the whole page dead. This parses each inline script with
Node (`node --check`) without running it. Needs Node on PATH.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

PAGES = sorted((Path(__file__).resolve().parents[1] / "llmcarpool" / "static").glob("*.html"))
INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)


def main() -> int:
    if not PAGES:
        print("no HTML pages found under llmcarpool/static")
        return 1
    failed = 0
    for page in PAGES:
        scripts = INLINE_SCRIPT.findall(page.read_text(encoding="utf-8"))
        if not scripts:
            print(f"{page.name}: no inline script found")
            failed += 1
            continue
        for index, source in enumerate(scripts):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
                f.write(source)
            result = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
            Path(f.name).unlink()
            if result.returncode:
                failed += 1
                print(f"{page.name}: inline script {index + 1} does not parse\n{result.stderr}")
            else:
                print(f"{page.name}: inline script {index + 1} parses ({len(source.splitlines())} lines)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
