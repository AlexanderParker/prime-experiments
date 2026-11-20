"""Phase 2, mechanical part: build the review lists from the 51 lane files.

Nothing is judged here. Items are filtered by the readers' own class tags and
by plain wording, and documents are ordered by counts of what the readers
recorded. Every item keeps its lane and source document.

Writes to research/proof/review_2026-11-14/phase2/:
  closings_label_or_count.md  every closing a reader tagged (iii) or (iv)
  rank_documents.md           documents ordered by unexplained exact structure
  owner_not_followed.md       owner items whose follow-through wording is negative
  ledger_index.md             per-document counts for the a/b ledger files
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_by_letter import REVIEW, parse  # noqa: E402

OUT = REVIEW / "phase2"
BULLET = re.compile(r"^\s{0,3}(?:[-*]|\d+\.)\s+\S")
TAG_III = re.compile(r"\(iii\)")
TAG_IV = re.compile(r"\(iv\)")
EXACT = re.compile(r"\b0 (?:exceptions|mismatches|counterexamples|failures|violations|disagreements)\b|"
                   r"\bno exceptions?\b|\b(\d[\d,]*) of \1\b", re.I)
NEG = re.compile(
    r"not followed|never (?:run|tested|followed|picked|built|tried|redone)|"
    r"not (?:run|tested|pursued|attempted|recorded|taken up|redone|reached|picked up|returned to|built)|"
    r"no (?:reply|outcome|result|decision|follow|further|termination proof|owner)|"
    r"nothing [^.]{0,60}(?:records|recorded)|left (?:open|to the owner|as one line)|"
    r"parked|not yet|unrun|untested|does not return|is not recorded", re.I)


def items_of(lines):
    items, cur = [], []
    for line in lines:
        if BULLET.match(line):
            if cur:
                items.append("\n".join(cur).strip())
            cur = [line]
        elif cur:
            cur.append(line)
        elif line.strip():
            cur = [line]
    if cur:
        items.append("\n".join(cur).strip())
    return [i for i in items if i]


def main():
    OUT.mkdir(exist_ok=True)
    docs = defaultdict(lambda: {l: [] for l in "abcdefg"})
    order = []
    for lf in sorted(REVIEW.glob("lane_[0-9][0-9].md")):
        lane = lf.stem.split("_")[1]
        blocks, _ = parse(lf)
        for doc, letter, buf in blocks:
            key = (lane, doc)
            if key not in docs:
                order.append(key)
            docs[key][letter] += items_of(buf[1:])

    # 1. closings tagged (iii) or (iv)
    out, n3, n4 = [], 0, 0
    per_doc_label = {}
    for key in order:
        hits = [(i, bool(TAG_III.search(i)), bool(TAG_IV.search(i))) for i in docs[key]["e"]]
        hits = [h for h in hits if h[1] or h[2]]
        per_doc_label[key] = len(hits)
        if not hits:
            continue
        out.append(f"## [lane {key[0]}] {key[1]}\n")
        for text, is3, is4 in hits:
            n3 += is3
            n4 += is4
            out.append(text + "\n")
    head = ("# Closings tagged (iii) closed by a label, or (iv) closed as \"a count\"\n\n"
            "Filter: every item of section e whose text carries the reader's tag (iii) or (iv). "
            f"Items with (iii): {n3}. Items with (iv): {n4}. Readers who tagged in another wording are "
            "not caught by this filter; the full section e is in by_letter/e_closings.md.\n\n")
    (OUT / "closings_label_or_count.md").write_text(head + "\n".join(out), encoding="utf-8", newline="\n")

    # 2. rank documents
    rows = []
    for key in order:
        d = docs[key]
        c_items = [i for i in d["c"] if not re.fullmatch(r"(?i)\W*none\W*.*", i[:12])]
        exact = sum(len(EXACT.findall(i)) for i in d["b"]) + sum(len(EXACT.findall(i)) for i in d["c"])
        rows.append((key, len(c_items), exact, per_doc_label[key], len(d["g"]), len(d["f"])))
    ranked = sorted([r for r in rows if r[3] > 0], key=lambda r: (-r[1], -r[2]))
    lines = ["# Documents holding label-closed or count-closed lines, ordered by unexplained exact structure\n",
             "Order: number of items in section c (unexplained regularities), then number of exact-count "
             "phrases (\"0 exceptions\", \"N of N\") in sections b and c. A mechanical order, not a judgement.\n",
             "| lane | document | unexplained (c) | exact-count phrases | closings (iii)/(iv) | constr. args (g) | loose ends (f) |",
             "|---|---|---|---|---|---|---|"]
    for key, c, ex, lab, g, f in ranked:
        lines.append(f"| {key[0]} | {key[1][:95]} | {c} | {ex} | {lab} | {g} | {f} |")
    (OUT / "rank_documents.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 3. owner items with negative follow-through wording
    out, n = [], 0
    for key in order:
        hits = [i for i in docs[key]["d"] if NEG.search(i) and re.search(r"owner|human|Owner", i)]
        if not hits:
            continue
        out.append(f"## [lane {key[0]}] {key[1]}\n")
        for text in hits:
            n += 1
            out.append(text + "\n")
    head = ("# Owner's instructions, ideas and predictions whose recorded follow-through is negative or missing\n\n"
            "Filter: items of section d that name the owner or the human and whose wording says not followed, "
            f"not run, not tested, no reply, parked, left open, and the like. Items: {n}. "
            "The full section d is in by_letter/d_owner_words.md.\n\n")
    (OUT / "owner_not_followed.md").write_text(head + "\n".join(out), encoding="utf-8", newline="\n")

    # 4. ledger index
    lines = ["# Ledger index: objects and laws per document\n",
             "The ledger itself is by_letter/a_objects.md and by_letter/b_exact_laws.md "
             "(every object and law of every lane, in lane order, nothing dropped).\n",
             "| lane | document | objects (a) | laws (b) |", "|---|---|---|---|"]
    ta = tb = 0
    for key in order:
        a, b = len(docs[key]["a"]), len(docs[key]["b"])
        ta += a
        tb += b
        lines.append(f"| {key[0]} | {key[1][:100]} | {a} | {b} |")
    lines.append(f"| | total | {ta} | {tb} |")
    (OUT / "ledger_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    tot = {l: sum(len(docs[k][l]) for k in order) for l in "abcdefg"}
    print(f"documents {len(order)}  items " + " ".join(f"{l}={tot[l]}" for l in "abcdefg"))
    print(f"closings tagged (iii) {n3}, (iv) {n4}; owner items with negative follow-through {n}")
    for name in ["closings_label_or_count.md", "rank_documents.md", "owner_not_followed.md", "ledger_index.md"]:
        print(f"  {name}: {(OUT / name).stat().st_size // 1024} KB")
    print("top 25 documents by unexplained exact structure (lane | doc | c | exact | label-closings):")
    for key, c, ex, lab, g, f in ranked[:25]:
        print(f"  {key[0]} | {key[1][:78]} | {c} | {ex} | {lab}")


if __name__ == "__main__":
    main()
