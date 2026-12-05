"""Build the project 3 Keynote deck (Basic White, 1920x1080) and its PDF from the slide script.

    uv run python results/slides/build_project3.py            # from the repo root

Reads results/slides/project3.md, writes results/slides/project3.{key,pdf}. The deck is generated: edit the
script, never the .key. Adapted from the slideshow skill's deck_example.py.

Per slide: title, the "On slide (short)" bullets on the left, and the slide's artifacts (markdown tables and
``` example blocks and ![](figures/x.png) images, in order of appearance) stacked on the right, each followed by its *Caption:*.
"""

import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = (HERE / "project3.md").read_text()
OUT = HERE / "project3.key"
TITLE = "LLMs for SNLI"
SUBTITLE = "Project 3 · Dario, Emil, Neel · NLP1 2026"
FOOTER = "Code: https://github.com/neelshahx/nlp1-2026/tree/main/prompting"


def clean(t: str) -> str:
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", t)
    return t.replace("`", "").strip()


def tbd(t: str) -> str:
    return t.replace("[ ]", "TBD")


def q(t: str) -> str:  # AppleScript string literal
    t = t.replace("\\", "\\\\").replace('"', '\\"')
    return '"' + t.replace("\n", '" & linefeed & "') + '"'


def section(block: str, header: str) -> str:
    if header not in block:
        return ""
    rest = block.split(header, 1)[1]
    m = re.search(r"\n\*\*[^*]+\*\*", rest)
    return rest[: m.start()] if m else rest


def parse(block: str) -> dict:
    title = tbd(block.split("\n", 1)[0].split(": ", 1)[1].strip())
    short = section(block, "**On slide (short)**")
    bullets = [tbd(clean(line[2:])) for line in short.splitlines() if line.startswith("- ")]
    # artifacts in order of appearance: markdown tables and ``` blocks
    visible = block.split("**Sources**")[0]  # oral prep, sources, follow-ups never reach the slide
    arts, cur, in_code, code = [], None, False, []
    for line in visible.splitlines():
        if line.startswith("```"):
            if in_code:
                arts.append(("code", "\n".join(code)))
                code = []
            in_code = not in_code
            continue
        if in_code:
            code.append(line)
            continue
        img = re.match(r"^!\[[^\]]*\]\(([^)]+)\)", line)
        if img:
            arts.append(("image", HERE / img.group(1)))
            continue
        if line.startswith("|"):
            if re.match(r"^\|[-| ]+\|$", line):
                continue
            cur = cur if cur is not None else []
            cur.append([tbd(clean(c)) for c in line.strip().strip("|").split("|")])
        elif cur is not None:
            arts.append(("table", cur))
            cur = None
    if cur:
        arts.append(("table", cur))
    caps = [tbd(clean(m)) for m in re.findall(r"\*Caption:\*\s*(.+)", visible)]
    tag = re.search(r"\*\*Tag:\*\*\s*(.+)", block)
    return dict(title=title, bullets=bullets or ["TBD"], arts=arts, caps=caps, tag=tag.group(1).strip() if tag else "")


slides = [parse(b) for b in MD.split("\n## Slide ")[1:]]

X0, XR, WR = 80, 1000, 840
TITLE_Y = 190


def text_item(x, y, w, txt, size=15, grey=True, font=None):
    out = [
        f"set tb to make new text item with properties {{object text:{q(txt)}}}",
        f"set size of object text of tb to {size}",
        f"set width of tb to {w}",
        f"set position of tb to {{{x}, {y}}}",
    ]
    if font:
        out.append(f'set font of object text of tb to "{font}"')
    if grey:
        out.append("set color of object text of tb to {26000, 26000, 26000}")
    return out


def table(x, y, w, rows, rh=42, fs=15):
    r, c = len(rows), max(len(row) for row in rows)
    longest = max(len(row[0]) for row in rows)
    first = min(max(8 * longest + 30, 160), w // 2) if c > 1 else w
    colw = [first] + [(w - first) // (c - 1)] * (c - 1) if c > 1 else [w]
    out = [
        f"set t to make new table with properties {{row count:{r}, column count:{c}, header row count:1, "
        "header column count:0, footer row count:0}",
        f"set width of t to {w}",
        f"set height of t to {r * rh}",
        f"set position of t to {{{x}, {y}}}",
        "tell t",
    ]
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            out.append(f"set value of cell {j + 1} of row {i + 1} to {q(v)}")
    out.append(f"set font size of cell range to {fs}")
    for j, cw in enumerate(colw):
        out.append(f"set width of column {j + 1} to {cw}")
    out.append("end tell")
    return out, r * rh


def code_block(x, y, w, txt, fs=16):
    """Monospace example; lines joined by U+2028 (line break inside one paragraph) to avoid paragraph spacing."""
    lines = txt.strip("\n").splitlines()  # blank lines kept: they separate System / User / model
    body = "\u2028".join(lines)
    return text_item(x, y, w, body, size=fs, grey=False, font="Menlo"), int(len(lines) * fs * 1.2) + 16


def png_size(path: Path) -> tuple[int, int]:
    w, h = struct.unpack(">II", path.read_bytes()[16:24])
    return w, h


def image(x, y, w, path: Path, max_h: int):
    """PNG at full column width, or narrower (centred) so its height fits in ``max_h``."""
    pw, ph = png_size(path)
    w2 = min(w, int(max_h * pw / ph))
    h = int(w2 * ph / pw)
    cmds = [f"set img to make new image with properties {{file:POSIX file {q(str(path))}}}",
            f"set width of img to {w2}", f"set position of img to {{{x + (w - w2) // 2}, {y}}}"]
    return cmds, h


NUMBERS = {"table": 0, "image": 0, "code": 0}  # running across the deck, for "see Table 3"
NAMES = {"table": "Table", "image": "Figure", "code": "Example"}


def artifacts_right(sd, y=TITLE_Y):
    out = []
    for (kind, payload), cap in zip(sd["arts"], sd["caps"] + [""] * len(sd["arts"])):
        NUMBERS[kind] += 1
        cap = f"{NAMES[kind]} {NUMBERS[kind]}: {cap}" if cap else f"{NAMES[kind]} {NUMBERS[kind]}"
        if kind == "table":
            cmds, h = table(XR, y, WR, payload, rh=42 if len(payload) <= 5 else 34, fs=15 if len(payload) <= 5 else 14)
        elif kind == "image":
            cmds, h = image(XR, y, WR, payload, max_h=990 - y - (70 if cap else 0))
        else:
            cmds, h = code_block(XR, y, WR, payload)
        out += cmds
        y += h + 12
        if cap:
            out += text_item(XR, y, WR, cap)
            y += 70
    return out


def slide_cmds(sd):
    out = [
        'set s to make new slide with properties {base slide:master slide "Title & Bullets"}',
        "tell s",
        f"set object text of default title item to {q(sd['title'])}",
        "set size of object text of default title item to 40",
        f"set object text of default body item to {q(chr(10).join(sd['bullets']))}",
        "set size of object text of default body item to 20",
        "set width of default body item to 880",
        "set height of default body item to 800",
        f"set position of default body item to {{{X0}, {TITLE_Y}}}",
        'set presenter notes to ""',
    ]
    return out + artifacts_right(sd) + ["end tell"]


L = [
    "with timeout of 900 seconds",
    'tell application "Keynote"',
    f'if exists document "{OUT.name}" then close document "{OUT.name}" saving no',
    'set d to make new document with properties {document theme:theme "Basic White", width:1920, height:1080}',
    "tell d",
    "set s to slide 1",
    'set base slide of s to master slide "Title"',
    f"set object text of default title item of s to {q(TITLE)}",
    f"set object text of default body item of s to {q(SUBTITLE)}",
]
for sd in slides:
    L += slide_cmds(sd)
L += ["tell slide 1"] + text_item(80, 1000, 1200, FOOTER, size=18) + ["end tell"]
for n, sd in enumerate(slides):  # slide number bottom right, assignment-part tag bottom left; content slides only
    L += [f"tell slide {n + 2}"] + text_item(1740, 1010, 120, f"{n + 1}/{len(slides)}", size=16)
    L += text_item(X0, 1010, 400, sd["tag"], size=16) + ["end tell"]
L += [
    "repeat with i from 1 to count of slides",
    'tell slide i to delete (every text item whose object text is "")',
    "end repeat",
    "end tell",
    f'save d in POSIX file "{OUT}"',
    f'export d to POSIX file "{OUT.with_suffix(".pdf")}" as PDF',
    "close d saving no",
    "end tell",
    "end timeout",
]
script = Path("/tmp/project3_deck.applescript")
script.write_text("\n".join(L))
r = subprocess.run(["osascript", str(script)], capture_output=True, text=True)
print(r.stdout, r.stderr)
sys.exit(r.returncode)
