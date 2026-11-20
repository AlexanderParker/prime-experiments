"""Build the knowledge of the clean working folder from the 51 lane files.

knowledge/  one card per source document: objects, laws, regularities, construction
            arguments, the owner's words and the open leads, as the lane readers recorded
            them, with source line numbers. Entries that hold.
tested/     same card names: statements already tested and found false (with the instance)
            or proved impossible (with the proof). A lookup, so no test is run twice.
proofs/     the written proofs, full text.

Sentences that carry an end-of-line judgement rather than a fact are left out; everything
else is verbatim. The lane files and the source documents are not changed.

usage: uv run python build_clean.py <clean_root>
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_by_letter import REVIEW, parse  # noqa: E402
from phase2_build import items_of  # noqa: E402

ROOT = Path(sys.argv[1])
CARDS, PROOFS, LOGS = ROOT / "knowledge", ROOT / "proofs", ROOT / "logs"
# The tested statements live outside the room, behind the lookup command.
TESTED = Path("C:/Users/Alex/.claude/clean_room/tested")
REPO = Path("C:/dev/primes")

# Round-by-round records of the earlier agents: a second shelf, searched and not read through.
LOG_SOURCES = re.compile(
    r"docs/proof-search/(?:agents-shared|constructor|formalist|harvester|lateral|mechanic)\.md|"
    r"docs/proof-search/archive/|research/alignment/harvest_")

# Sentences that lean on outside theory as a reason. Cards only; the written proofs keep theirs.
OUTSIDE_CI = re.compile(
    r"sieve (?:theory|method|bound|weights?|dimension|limit|input)|sieve-theoretic|"
    r"\b(?:the|a|any|no|every|independent|lower|upper|large|larger|linear|combinatorial) sieve\b|"
    r"\bsieves? (?:cannot|can|sees?|gives?|needs?)\b|singular series|level of distribution|"
    r"Hardy[- ]Littlewood|\bHL-type|Bombieri|Vinogradov|Selberg|\bBrun\b|Bonferroni|Iwaniec|Mertens|"
    r"Cram[e\u00e9]r|\bChen\b|Zhang|Maynard|Polymath|Goldbach(?! pair)|Elliott|Halberstam|Linnik|"
    r"prime number theorem|\bPNT\b|Meissel|Legendre|\bliterature\b|prior[- ]art|known result|"
    r"\bclassical(?:ly)?\b|well[- ]known|folklore|\bin print\b", re.I)
REWORDS = [
    (re.compile(r"\b(?:the )?twin[- ]primes? conjecture\b", re.I), "the target"),
    (re.compile(r"\bGoldbach pair(?:ing|s)?\b", re.I), "mirror pairing"),
    (re.compile(r"\b[Nn]o mechanism(?: is)?(?: (?:given|stated|offered|written|recorded|visible))?"
                r"(?: (?:in|for) (?:the|this) (?:text|document|range|file))?"), "mechanism: open"),
    (re.compile(r"\b[Nn]o (?:visible |stated )?reason(?: (?:is )?given)?\b"), "reason: open"),
]

# Documents that are collections of judgements or outside-literature reviews, not constructions.
SKIP_SOURCES = re.compile(
    r"the_wall\.md|dead_branches_reopened|tree_review\.md|attempts-map\.md|review-2026-08-17\.md|"
    r"synthesis-2026-08-18\.md|docs/status\.md|iwaniec_two_class\.md|literature_increment\.md|"
    r"distortion_method\.md|killer_attack_plan\.md|unit1-submission-memo\.md|\.claude/skills/")

# Sentences left out. Case-sensitive group first.
STRIP_CS = re.compile(r"\bDEAD\b|\bROOT\b|\bNOT A ROUTE\b|\bKNOWN VARIANT\b|\bWall V\b|\bJUDGMENT\b")
STRIP_CI = re.compile(
    r"not a route|no route|dead[ -]end|\bdead as\b|\bis dead\b|\bdies\b|\bdied\b|in disguise|"
    r"\b(?:is|are|was) the conjecture|the conjecture itself|conjecture restated|conjecture localised|"
    r"the root question|toward the root|root restated|the root's|\bis the root\b|of the root\b|"
    r"parity (?:barrier|problem|obstruction)|\bbarrier\b|same wall|the wall's|of the wall|this wall|"
    r"\bthe wall\b(?! for every)|thin place|stop line|no follow-up|not pursued|not worth|"
    r"closed as a (?:route|branch|line)|thread closes|branch (?:is )?closed|close[sd]? (?:it|the branch)|"
    r"buys nothing|explains nothing|decides nothing|bounds nothing|forces nothing|adds nothing|"
    r"nothing (?:here |on file |on this instrument |in either part )?(?:bounds|caps|forces)|"
    r"no (?:sieve|covering method) reaches|sieve-type input|beyond (?:the reach|current methods|known methods)|"
    r"state of the art|as classical and stopped|and stopped\b|cannot be (?:proved|closed|fitted|made into)|"
    r"cannot (?:give|bound|force|certify|close|prove|cap the|do better|help)|"
    r"does not (?:give a (?:reason|bound|guarantee)|bound the|contain the bound|buy|open a|help|suffice)|"
    r"no (?:residue |counting |glue |convexity )?argument (?:can|caps|through)|"
    r"not where the difficulty|the difficulty (?:sits|lives|moved)|\b(?:useless|hopeless|vacuous)\b|"
    r"carries no (?:twin )?information|obstruction is not evaded|points the wrong way|withdrawn|"
    r"abandon|gives up|out of reach of|no lever|not a lever|no forced object|does not open a route|"
    r"opens no route|can never beat|is not a constraint|forbids nothing|not a finding|"
    r"\bstalls?\b|\bstuck\b|a decision procedure, not a bound|empty as a bound",
    re.I)
# Hedges: sentences that say what a result is not, or wrap it in a disclaimer. Cards only.
HEDGE_CI = re.compile(
    r"\bdo(?:es)? not (?:give|bound|force|close|reach|say|decide|determine|imply|follow|explain|"
    r"locate|certify|prove|contain|settle|suffice|generali[sz]e|extend|help|touch|yield)\b|"
    r"(?:,| and| but|:|;) not an? (?:proof|bound|mechanism|law|theorem|rule|result|finding|constraint|"
    r"candidate|locator|guarantee|walk|property|consequence|statement|reason|forcing)\b|"
    r"\bnot proofs\b|\bis not a proof\b|not a proof of|not part of the general proof|"
    r"settles? no statement|\bheuristic|what (?:it|they) do(?:es)? not|what is not met|"
    r"no (?:guarantee|bound) (?:at|on|in)|\bcaveat\b|strictly speaking|it should be noted|"
    r"\bonly (?:as )?(?:a|an) (?:check|sample|instance)\b|a reading, not|\bmerely\b|"
    r"(?:is|are|stays|remains) (?:not|un)(?:certified|decided)\b|\bnot verified\b|\bunverified\b|"
    r"not falsified|\bcaveats?\b|must not be read into|what is not proved|"
    r"not a proof of any statement", re.I)
STATUS_RX = re.compile(r"\b(?:not (?:yet )?(?:proved|established)|unproved|conjectured)\b", re.I)


def status_words(text: str) -> str:
    def rep(m):
        w = m.group(0)
        return "OPEN" if w[:3].isupper() else "Open" if w[0].isupper() else "open"
    text = STATUS_RX.sub(rep, text)
    for rx, new in REWORDS:
        text = rx.sub(new, text)
    return text


# Entries about a statement that was tested and found false: these go to tested/.
NEG_CS = re.compile(r"\bFALSE\b|\bREFUTED\b|\bFAILS?\b|\bFAILED\b")
NEG_CI = re.compile(r"refut|\bis false\b|\bfalse for\b|\bfailed\b|"
                    r"(?<!\b0 )(?<!zero )(?<!no )\bfails?\b(?! iff| if and only| exactly when)|"
                    r"counterexample(?!s? in\b|s?\)|s? found\b)|does not hold|\bbreaks at\b|"
                    r"provably cannot|cannot (?:see|decide|exist|beat|locate)|rules cannot", re.I)
SENT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z\"'(\[`*0-9])")
STOP_TAIL = re.compile(r"\s*(?:\*\*)?(?:Stopped at|Stopped:|Stops at|Stopping line|Where it stopped|Stop:|"
                       r"Exact stopping line|It stops at|The argument stops)\b.*", re.I | re.S)
OUTCOME = re.compile(r"\s*(?:\*\*)?(?:Followed through|Followed:|Followed\b|Follow-through|What happened|"
                     r"Outcome|Status given|Status in this document|Status:|Result:|Scorecard:|FT:|"
                     r"Document status|Document verdict|Recorded:)\b.*", re.I | re.S)
PATH = re.compile(r"([A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*\.md)")
LINES = re.compile(r"lines?\s+(\d+)\s*(?:-|to|\u2013)\s*(\d+)", re.I)
DOCNUM = re.compile(r"^\W*(?:Document|Doc\.?|D)\s*0*(\d+)\b|^\W*0*(\d+)[.)]\s", re.I)

stats = defaultdict(int)


def strip_sentences(text: str, hedges: bool = False, outside: bool = False) -> str:
    kept = []
    for s in SENT.split(text):
        if STRIP_CS.search(s) or STRIP_CI.search(s):
            stats["sentences_left_out"] += 1
            continue
        if hedges and HEDGE_CI.search(s):
            stats["hedge_sentences_left_out"] += 1
            continue
        if outside and OUTSIDE_CI.search(s):
            stats["outside_theory_sentences_left_out"] += 1
            continue
        kept.append(s)
    return status_words(" ".join(kept).strip())


def scrub(text: str, cut=None) -> str:
    if cut is not None:
        text = cut.sub("", text)
    out = re.sub(r"\s+\n", "\n", strip_sentences(text, hedges=True, outside=True))
    body = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", out)
    if len(re.sub(r"[^A-Za-z0-9]", "", body)) < 20:
        stats["entries_left_out"] += 1
        return ""
    return out


def is_negative(text: str) -> bool:
    return bool(NEG_CS.search(text) or NEG_CI.search(text))


def lane_list(lane: str):
    rows = []
    f = REVIEW / "lists" / f"lane_{lane}.txt"
    for line in f.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\S+\.md) : .*?lines (\d+)-(\d+)", line)
        if m:
            rows.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return rows


def source_of(lane: str, heading: str, rows):
    names = [r[0] for r in rows]
    best, score = None, 0
    for cand in PATH.findall(heading):
        for n in names:
            s = 3 if cand == n else 2 if n.endswith("/" + cand) else 1 if n.split("/")[-1] == cand.split("/")[-1] else 0
            if s > score or (s == score and s and len(n) > len(best)):
                best, score = n, s
    if best and (score >= 2 or sum(1 for n in names if n.split("/")[-1] == best.split("/")[-1]) == 1):
        return best
    for part in heading.split(" / "):
        m = DOCNUM.match(part)
        if m:
            k = int(m.group(1) or m.group(2))
            if 1 <= k <= len(names):
                return names[k - 1]
    m = LINES.search(heading)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        hits = [r for r in rows if r[1] <= a and b <= r[2]]
        if len(hits) == 1:
            return hits[0][0]
    if len(set(names)) == 1:
        return names[0]
    return None


def scrub_document(text: str) -> str:
    """Full text of a proof document, line structure kept."""
    out = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith(("```", "|")):
            if line.lstrip().startswith("|") and (STRIP_CS.search(line) or STRIP_CI.search(line)):
                stats["proof_lines_left_out"] += 1
                continue
            out.append(line)
            continue
        lead = re.match(r"^(\s*(?:[-*]|\d+\.|#+)?\s*)", line).group(1)
        kept = strip_sentences(line[len(lead):], hedges=True)
        kept = " ".join(s for s in SENT.split(kept) if not re.search(r"refut|pre-registered predictions? (?:of|failed)", s, re.I)).strip()
        if kept:
            out.append(lead + kept)
        else:
            stats["proof_lines_left_out"] += 1
    return "\n".join(out) + "\n"


def write_proofs():
    PROOFS.mkdir(exist_ok=True)
    for old in PROOFS.glob("*.md"):
        old.unlink()
    n = 0
    for p in sorted((REPO / "docs/proofs").glob("*.md")):
        (PROOFS / p.name).write_text(scrub_document(p.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
        n += 1
    # The range line's proof chain: definitions, theorem chain, keystone statement, the general
    # statements proved, the final theorem and the kernel appendix (source lines 1-171, 738-end).
    lines = (REPO / "research/proof/range_proof.md").read_text(encoding="utf-8").splitlines()
    part = "\n".join(lines[:171] + ["", "(Sections 4.1 to 4.10.9 of the source are working notes and are not "
                                    "reproduced here; their proved statements follow.)", ""] + lines[737:])
    (PROOFS / "range_proof.md").write_text(scrub_document(part), encoding="utf-8", newline="\n")
    for name in ["field_proof_draft.md", "fields_construction.md", "fields_closed_forms.md"]:
        src = REPO / "research/proof" / name
        (PROOFS / name).write_text(scrub_document(src.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
        n += 1
    return n + 1


def main():
    for d in (CARDS, TESTED, LOGS):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.md"):
            old.unlink()
    old_tested = ROOT / "tested"
    if old_tested.is_dir():
        for old in old_tested.glob("*.md"):
            old.unlink()
        old_tested.rmdir()
    cards = defaultdict(lambda: defaultdict(list))
    tested = defaultdict(list)
    order, unplaced = [], 0
    for lf in sorted(REVIEW.glob("lane_[0-9][0-9].md")):
        lane = lf.stem.split("_")[1]
        rows = lane_list(lane)
        blocks, _ = parse(lf)
        last_src = None
        for heading, letter, buf in blocks:
            src = source_of(lane, heading, rows) or last_src
            if src is None:
                unplaced += 1
                continue
            last_src = src
            if SKIP_SOURCES.search(src):
                stats["blocks_from_left_out_documents"] += 1
                continue
            if src not in order:
                order.append(src)
            for item in items_of(buf[1:]):
                if letter == "e":
                    if not re.search(r"\((?:i|ii)\)", item):
                        continue
                    t = scrub(item)
                    if t:
                        tested[src].append(t)
                        stats["tested_entries"] += 1
                    continue
                if letter == "d" and not re.search(r"owner|human", item, re.I):
                    continue
                cut = STOP_TAIL if letter == "g" else OUTCOME if letter == "d" else None
                t = scrub(item, cut)
                if t and letter == "d" and is_negative(t):
                    # the owner's words stay; a sentence reporting a test result goes
                    t = " ".join(s for s in SENT.split(t) if not is_negative(s)).strip()
                    if len(re.sub(r"[^A-Za-z0-9]", "", t)) < 20:
                        t = ""
                if not t:
                    continue
                if letter != "d" and is_negative(t):
                    tested[src].append(t)
                    stats["tested_entries"] += 1
                else:
                    cards[src][letter].append(t)
                    stats["knowledge_entries"] += 1

    titles = {"a": "Objects", "b": "Laws, each with its status",
              "c": "Regularities whose mechanism is open",
              "g": "Construction arguments", "d": "The owner's words", "f": "Open leads"}
    index = ["# Knowledge cards\n",
             "One card per source document of the primes project. Each entry is as recorded from that "
             "document, with its line numbers (L...) in the source. Status words: PROVED or a kernel "
             "name, MEASURED with range and exception count, OPEN. An entry without a proof is open.\n",
             "| card | objects | laws | regularities | arguments | owner | open leads |",
             "|---|---|---|---|---|---|---|"]
    shelf = []
    for src in order:
        c = cards[src]
        name = src.replace("/", "__")
        is_log = bool(LOG_SOURCES.search(src))
        if any(c.values()):
            out = [f"# {src}\n"]
            for letter in "abcgdf":
                if c[letter]:
                    out.append(f"## {titles[letter]}\n")
                    out.append("\n".join(c[letter]) + "\n")
            (LOGS if is_log else CARDS).joinpath(name).write_text("\n".join(out), encoding="utf-8", newline="\n")
            row = (f"| {name} | {len(c['a'])} | {len(c['b'])} | {len(c['c'])} | {len(c['g'])} | "
                   f"{len(c['d'])} | {len(c['f'])} |")
            (shelf if is_log else index).append(row)
        if tested[src]:
            (TESTED / name).write_text(f"# {src}\n\n" + "\n".join(tested[src]) + "\n",
                                       encoding="utf-8", newline="\n")
    index += ["", "## Second shelf: `../logs/`\n",
              "Round-by-round records of the earlier working sessions, same card format. Search this "
              "shelf with Grep for an object, a law name or a number; it is not reading material.\n",
              "| card | objects | laws | regularities | arguments | owner | open leads |",
              "|---|---|---|---|---|---|---|"] + shelf
    (CARDS / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8", newline="\n")

    mods = sorted(p.stem for p in (REPO / "proofs").glob("*.lean"))
    (ROOT / "KERNEL_MODULES.txt").write_text(
        "Lean kernel modules in C:/dev/primes/proofs (file names without .lean). "
        f"{len(mods)} modules.\n\n" + "\n".join(mods) + "\n", encoding="utf-8", newline="\n")
    nproofs = write_proofs()

    size = lambda d: sum(p.stat().st_size for p in d.glob("*.md")) // 1024  # noqa: E731
    print(f"knowledge cards {len(list(CARDS.glob('*.md'))) - 1} ({size(CARDS)} KB)  "
          f"log shelf {len(list(LOGS.glob('*.md')))} ({size(LOGS)} KB)  "
          f"tested cards, outside the room {len(list(TESTED.glob('*.md')))} ({size(TESTED)} KB)  "
          f"proof documents {nproofs} ({size(PROOFS)} KB)  unplaced blocks {unplaced}")
    for k in sorted(stats):
        print(f"  {k}: {stats[k]}")
    left = neg = 0
    for d in (CARDS, PROOFS):
        for p in d.glob("*.md"):
            t = p.read_text(encoding="utf-8")
            left += sum(1 for s in SENT.split(t) if STRIP_CS.search(s) or STRIP_CI.search(s))
    for p in CARDS.glob("*.md"):
        neg += sum(1 for ln in p.read_text(encoding="utf-8").splitlines()
                   if re.match(r"^\s{0,3}(?:[-*]|\d+\.)\s", ln) and is_negative(ln))
    print(f"sentences in knowledge/ and proofs/ still matching the filter: {left}")
    print(f"knowledge entries whose first line reads as a tested-false statement: {neg}")


if __name__ == "__main__":
    main()
