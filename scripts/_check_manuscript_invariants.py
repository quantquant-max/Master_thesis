"""Guards for prose edits, where the dangerous failure is silent.

Cutting prose cannot break the build the way cutting code does. A passage can be
removed while its `\\label` survives, so every `\\Cref` into it still resolves,
pdflatex exits 0, and the citing sentence now points at a section that no longer
contains what it claims. Nothing warns. This script is the warning.

Two modes:

    python scripts/_check_manuscript_invariants.py --snapshot baseline.json
    python scripts/_check_manuscript_invariants.py --check baseline.json

Snapshot before a batch of edits, check after. Five invariants are enforced,
graded FATAL (the edit is wrong) or REVIEW (the edit may be right, but a human
must sign it off):

  1. FATAL   every `\\Cref`/`\\ref` target still exists
  2. FATAL   no label is deleted while references to it remain
  3. REVIEW  no numeric literal vanishes from the whole manuscript
  4. REVIEW  no citation key vanishes from the whole manuscript
  5. REVIEW  no generated macro is left defined but unconsumed

ANCHORS is the semantic guard invariants 1 and 2 cannot supply: a label paired
with text that must remain inside that label's own section, because a sentence
elsewhere names it. Add a row whenever an edit makes one passage depend on
another's content.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "thesis" / "master_thesis" / "chapters"
TABLES = ROOT / "thesis" / "master_thesis" / "tables"

B = chr(92)
RE_LABEL = re.compile(B + B + r"label\{([^}]*)\}")
RE_REF = re.compile(B + B + r"(?:c|C)?ref\{([^}]*)\}")
RE_CITE = re.compile(B + B + r"cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}")
RE_NUM = re.compile(r"[-+]?\d+\.\d+")
RE_NEWCMD = re.compile(B + B + r"newcommand\{" + B + B + r"([A-Za-z]+)\}")
RE_SECTION = re.compile(B + B + r"(chapter|section|subsection)\{")
RE_FLOAT = re.compile(
    B + B + r"begin\{(table|figure|tabular|longtable)\}.*?" + B + B + r"end\{\1\}",
    re.S,
)

# (label, text that must survive inside that label's section, why)
ANCHORS = [
    (
        "sec:con-legs",
        "31.6",
        "ch8:207 cites it for the RankNet leg split",
    ),
    (
        "sec:con-legs",
        "elastic-net anchors",
        "ch8:216 cites it for the three exception cells",
    ),
    (
        "sec:rep-benchmark",
        "18.17",
        "ch9:519 cites it as 'the intercept of sec:rep-benchmark'",
    ),
    (
        "sec:lit-representation",
        "threshold",
        "hyp:invariance rests on the threshold-invariance argument",
    ),
    (
        "sec:fric-assumptions",
        "not a flattering choice",
        "ch4:627 sends the reader here for the direction of error",
    ),
]


def chapter_files() -> list[Path]:
    """Files whose prose is under edit. Word counts and cuts apply to these."""
    return sorted(p for p in CHAPTERS.glob("*.tex"))


def label_sources() -> list[Path]:
    """Everywhere a label can be defined.

    The chapters carry \\label only for sectioning; every tab:* label lives in
    tables/*.tex, pulled in by \\IfFileExists{...}{\\input{...}}. Scanning the
    chapters alone reports every table reference in the thesis as dangling.
    """
    return chapter_files() + sorted(TABLES.glob("*.tex"))


def read(path: Path) -> str:
    return path.read_text(encoding="utf8", errors="replace").replace("\r\n", "\n")


def prose_words(text: str) -> int:
    stripped = RE_FLOAT.sub("", text)
    stripped = re.sub("(?m)^%.*$", "", stripped)
    return len(stripped.split())


def section_body(text: str, label: str) -> str | None:
    """Text of the section owning `label`, subsections included.

    Level matters. A \\section label must run to the next \\section, not to its
    own first \\subsection -- sec:rep-benchmark carries an 80-word preamble and
    three subsections, and stopping at the first of them hides everything the
    section actually says.
    """
    m = re.search(B + B + r"label\{" + re.escape(label) + r"\}", text)
    if not m:
        return None
    heads = [(s.start(), s.group(1)) for s in RE_SECTION.finditer(text)]
    before = [h for h in heads if h[0] <= m.start()]
    if not before:
        return text
    start, level = before[-1]
    rank = {"chapter": 0, "section": 1, "subsection": 2}
    after = [
        pos
        for pos, lvl in heads
        if pos > start and rank.get(lvl, 9) <= rank.get(level, 9)
    ]
    return text[start : after[0] if after else len(text)]


def collect() -> dict:
    per_file: dict[str, dict] = {}
    labels: dict[str, str] = {}
    refs: list[dict] = []
    cites: set[str] = set()
    numbers: dict[str, list[str]] = {}

    for path in label_sources():
        for lab in RE_LABEL.findall(read(path)):
            labels[lab] = path.name

    for path in chapter_files():
        text = read(path)
        name = path.name
        per_file[name] = {"words": prose_words(text)}
        for line_no, line in enumerate(text.split("\n"), 1):
            for group in RE_REF.findall(line):
                for target in group.split(","):
                    refs.append({"target": target.strip(), "file": name, "line": line_no})
            for group in RE_CITE.findall(line):
                for key in group.split(","):
                    cites.add(key.strip())
        for num in RE_NUM.findall(RE_FLOAT.sub("", text)):
            numbers.setdefault(num, []).append(name)

    # A number narrated in prose is only lost if the generated tables do not
    # carry it either. This is the check table-narration work turns on: cutting
    # a row-by-row reading is safe exactly when the row is in the table.
    table_numbers: set[str] = set()
    for path in sorted(TABLES.glob("*.tex")):
        table_numbers.update(RE_NUM.findall(read(path)))

    macros = {}
    for path in sorted(TABLES.glob("*_macros.tex")):
        for cmd in RE_NEWCMD.findall(read(path)):
            macros[cmd] = path.name
    body = "".join(read(p) for p in chapter_files())
    consumed = {c: (B + c) in body for c in macros}

    anchors = {}
    for label, needle, _why in ANCHORS:
        found = False
        for path in chapter_files():
            sec = section_body(read(path), label)
            if sec is not None and needle in sec:
                found = True
                break
        anchors[f"{label}::{needle}"] = found

    return {
        "files": per_file,
        "labels": labels,
        "refs": refs,
        "cites": sorted(cites),
        "numbers": {k: sorted(set(v)) for k, v in numbers.items()},
        "table_numbers": sorted(table_numbers),
        "macros": macros,
        "macros_consumed": consumed,
        "anchors": anchors,
    }


def check(baseline: dict, now: dict) -> int:
    fatal, review = [], []

    live = set(now["labels"])
    for ref in now["refs"]:
        if ref["target"] not in live:
            fatal.append(
                f"dangling reference: {ref['file']}:{ref['line']} -> "
                f"{ref['target']} (no such label)"
            )

    for lab in set(baseline["labels"]) - live:
        citing = [f"{r['file']}:{r['line']}" for r in now["refs"] if r["target"] == lab]
        if citing:
            fatal.append(
                f"label deleted but still cited: {lab} <- {', '.join(citing[:4])}"
            )
        else:
            review.append(f"label removed, no remaining citations: {lab}")

    for key, needle, why in ANCHORS:
        k = f"{key}::{needle}"
        if baseline["anchors"].get(k) and not now["anchors"].get(k):
            fatal.append(
                f"anchor lost: '{needle}' no longer inside {key} -- {why}"
            )

    in_tables = set(now.get("table_numbers", []))
    gone_nums = set(baseline["numbers"]) - set(now["numbers"])
    for num in sorted(gone_nums):
        if num in in_tables:
            continue  # left the prose, but the table still prints it
        review.append(
            f"number lost from prose AND tables: {num} "
            f"(was in {', '.join(baseline['numbers'][num])})"
        )

    for key in sorted(set(baseline["cites"]) - set(now["cites"])):
        review.append(f"citation dropped from the body: {key}")

    for cmd, src in sorted(now["macros"].items()):
        if baseline["macros_consumed"].get(cmd) and not now["macros_consumed"][cmd]:
            review.append(f"macro now unconsumed: {B}{cmd} (defined in {src})")

    print("=" * 72)
    for name, data in now["files"].items():
        before = baseline["files"].get(name, {}).get("words", data["words"])
        delta = data["words"] - before
        flag = f"  {delta:+d}" if delta else ""
        print(f"  {name:<26} {data['words']:>6} words{flag}")
    total_now = sum(d["words"] for d in now["files"].values())
    total_was = sum(d["words"] for d in baseline["files"].values())
    print(f"  {'TOTAL':<26} {total_now:>6} words  {total_now - total_was:+d}")
    print("=" * 72)

    for line in fatal:
        print(f"FATAL   {line}")
    for line in review:
        print(f"REVIEW  {line}")
    if not fatal and not review:
        print("clean: no invariant moved.")
    print(f"\n{len(fatal)} fatal, {len(review)} review")
    return 1 if fatal else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", metavar="FILE")
    g.add_argument("--check", metavar="FILE")
    args = ap.parse_args()

    if args.snapshot:
        state = collect()
        dead = [k for k, v in state["anchors"].items() if not v]
        for k in dead:
            print(f"DEAD ANCHOR  {k} -- needle absent at baseline, guard inert")
        Path(args.snapshot).write_text(json.dumps(state, indent=1), encoding="utf8")
        print(f"snapshot written to {args.snapshot}")
        print(f"anchors: {len(state['anchors']) - len(dead)} live, {len(dead)} dead")
        return 1 if dead else 0

    baseline = json.loads(Path(args.check).read_text(encoding="utf8"))
    return check(baseline, collect())


if __name__ == "__main__":
    sys.exit(main())
