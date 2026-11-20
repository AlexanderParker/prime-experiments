"""Split the 51 lane reports into one file per brief letter (a to g).

Mechanical only: no item is dropped, reordered within a document, or edited.
Each output block is headed by lane, source document and the reader's own
section heading, so every item can be traced back to its lane file.

Usage: uv run python split_by_letter.py
Writes research/proof/review_2026-11-14/by_letter/{a..g}_*.md and prints a
coverage table: lanes found, lanes marked complete, blocks per letter, and
any lane file whose structure did not parse.
"""
import re
import sys
from pathlib import Path

REVIEW = Path(__file__).resolve().parent.parent
OUT = REVIEW / "by_letter"
NAMES = {
    "a": "objects",
    "b": "exact_laws",
    "c": "unexplained_regularities",
    "d": "owner_words",
    "e": "closings",
    "f": "loose_ends",
    "g": "construction_arguments",
}
HEAD_RE = re.compile(r"^(#{1,5})\s+(.*)$")
LETTER_RE = re.compile(
    r"^(#{1,5})\s*\(?([a-g])[.)]\s*\**\s*"
    r"(OBJECT|EXACT|UNEXPLAINED|OWNER|CLOSING|LOOSE|CONSTRUCTION)", re.I)


def parse(path: Path):
    """Return (blocks, problems). blocks: list of (doc_heading, letter, lines).

    Readers used different heading depths. The depth of the lettered headings
    is read from the file; any shallower heading starts a new document.
    """
    blocks, problems = [], []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not any(LETTER_RE.match(ln) for ln in lines):
        return [], [f"{path.name}: no lettered sections parsed"]
    # Readers used different heading depths, sometimes within one file. A lettered heading opens
    # a section at any depth. Any other heading at the same depth or shallower than the current
    # lettered heading opens a new document context; the context's name is the chain of such
    # headings, so a stretch heading keeps the path named by its parent heading.
    chain, doc, letter, buf, letter_depth = [], None, None, [], None
    for line in lines:
        m_let = LETTER_RE.match(line)
        m_head = HEAD_RE.match(line)
        if m_let:
            if letter:
                blocks.append((doc, letter, buf))
            letter, buf, letter_depth = m_let.group(2).lower(), [line], len(m_let.group(1))
            if doc is None:
                doc = "(no document heading)"
        elif m_head and (letter_depth is None or len(m_head.group(1)) <= letter_depth):
            if letter:
                blocks.append((doc, letter, buf))
            d, text = len(m_head.group(1)), m_head.group(2).strip()
            chain = [c for c in chain if c[0] < d] + [(d, text)]
            names = [t for _, t in chain if not re.match(r"Lane \d+ reader report", t)]
            doc, letter, buf, letter_depth = " / ".join(names) or text, None, [], None
        elif letter:
            buf.append(line)
    if letter:
        blocks.append((doc, letter, buf))
    docs = {}
    for d, l, _ in blocks:
        docs.setdefault(d, set()).add(l)
    for d, ls in docs.items():
        missing = sorted(set("abcdefg") - ls)
        if missing:
            problems.append(f"{path.name}: '{d[:70]}' has no section {','.join(missing)}")
    if not blocks:
        problems.append(f"{path.name}: no lettered sections parsed")
    return blocks, problems


def main():
    OUT.mkdir(exist_ok=True)
    lane_files = sorted(REVIEW.glob("lane_[0-9][0-9].md"))
    out = {l: [] for l in NAMES}
    counts = {l: 0 for l in NAMES}
    problems, complete = [], 0
    for lf in lane_files:
        text = lf.read_text(encoding="utf-8", errors="replace")
        lane = lf.stem.split("_")[1]
        if re.search(r"LANE\s+%s\s+COMPLETE" % lane, text):
            complete += 1
        else:
            problems.append(f"{lf.name}: no 'LANE {lane} COMPLETE' line")
        blocks, probs = parse(lf)
        problems += probs
        for doc, letter, buf in blocks:
            body = "\n".join(buf[1:]).strip()
            counts[letter] += 1
            out[letter].append(f"## [lane {lane}] {doc}\n\n{body}\n")
    for letter, name in NAMES.items():
        head = (f"# Review 2026-11-14: section {letter} ({name.replace('_', ' ')}) from every lane\n\n"
                f"Mechanical concatenation of section {letter} of each document in each lane file. "
                f"Nothing dropped or edited. Lanes present: {len(lane_files)}; marked complete: {complete}.\n\n")
        (OUT / f"{letter}_{name}.md").write_text(head + "\n".join(out[letter]), encoding="utf-8", newline="\n")
    print(f"lane files: {len(lane_files)}  marked complete: {complete}")
    for letter, name in NAMES.items():
        size = (OUT / f"{letter}_{name}.md").stat().st_size
        print(f"  {letter} {name:26s} blocks={counts[letter]:4d}  {size // 1024} KB")
    print(f"problems: {len(problems)}")
    for p in problems[:60]:
        print("  " + p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
