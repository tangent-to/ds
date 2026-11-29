#!/usr/bin/env python3
"""
Convert the user-guide notebooks to Jekyll tutorials.

Every notebook in examples/user-guide/ is converted: each .ipynb with
nbconvert, and each .js notebook (Tangent's percent format) that has no .ipynb
twin with the converter below. The page gets the front matter of the site's
`tutorials` collection (docs/_config.yml): a title, read from the notebook's
first heading or header, and a nav_order from its number prefix.

Usage: python scripts/convert-notebooks.py [--output-dir docs/_tutorials]
Needs nbconvert in the running Python (pip install nbconvert).
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "examples" / "user-guide"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "_tutorials"

CELL_LINE = re.compile(r"^// %% \[(\w+)\]")


def notebooks():
    """The .ipynb notebooks, plus the .js notebooks without an .ipynb twin."""
    found = {path.stem: path for path in SOURCE_DIR.glob("*.ipynb")}
    for path in SOURCE_DIR.glob("*.js"):
        if path.stem not in found and any(CELL_LINE.match(line) for line in path.read_text(encoding="utf-8").splitlines()):
            found[path.stem] = path
    return [found[stem] for stem in sorted(found)]


def nav_order(path):
    match = re.match(r"(\d+)", path.stem)
    return int(match.group(1)) if match else 99


def first_heading(markdown):
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def convert_ipynb(path, output_dir):
    """nbconvert to Markdown; returns the body and the title."""
    subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "markdown", "--output-dir", str(output_dir), str(path)],
        check=True,
        capture_output=True,
    )
    body = (output_dir / f"{path.stem}.md").read_text(encoding="utf-8")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    markdown = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    return body, first_heading(markdown)


def convert_js(path):
    """Tangent's .js notebook: markdown cells as they are, code cells fenced."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = {}
    if lines and lines[0].strip() == "// ---":
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "// ---")
        for line in lines[1:end]:
            key, _, value = line[2:].strip().partition(":")
            header[key.strip()] = value.strip()
        lines = lines[end + 1:]

    cells, kind, current = [], None, []
    for line in lines:
        match = CELL_LINE.match(line)
        if match:
            if kind:
                cells.append((kind, current))
            kind, current = match.group(1), []
        elif kind:
            current.append(line)
    if kind:
        cells.append((kind, current))

    parts = []
    for kind, source in cells:
        text = "\n".join(source).strip("\n")
        if kind in ("markdown", "md"):
            text = re.sub(r"^/\*\n?", "", text)
            text = re.sub(r"\n?\*/$", "", text)
            parts.append(text.strip("\n"))
        elif text.strip():
            parts.append(f"```javascript\n{text}\n```")
    body = "\n\n".join(parts) + "\n"
    return body, header.get("title") or first_heading(body)


def convert(path, output_dir):
    if path.suffix == ".ipynb":
        body, title = convert_ipynb(path, output_dir)
    else:
        body, title = convert_js(path)
    title = (title or path.stem).replace("\\", "\\\\").replace('"', '\\"')
    # The notebooks are shown as written: keep Liquid away from code like `{{`
    front_matter = f'---\nlayout: default\ntitle: "{title}"\nnav_order: {nav_order(path)}\n---\n\n'
    output = output_dir / f"{path.stem}.md"
    output.write_text(front_matter + "{% raw %}\n" + body.rstrip("\n") + "\n{% endraw %}\n", encoding="utf-8")
    return output, title


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sources = notebooks()
    for path in sources:
        output, title = convert(path, output_dir)
        print(f"{path.relative_to(REPO_ROOT)} -> {output} ({title})")
    print(f"{len(sources)} notebooks converted")


if __name__ == "__main__":
    main()
