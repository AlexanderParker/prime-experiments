"""Audit the clean folder against the lane files: coverage and leftover wording."""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_by_letter import REVIEW, parse  # noqa: E402
from phase2_build import items_of  # noqa: E402

sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else "C:/dev/clean"]
import build_clean as bc  # noqa: E402

CL = Path(sys.argv[1])
BULLET = re.compile(r"^\s{0,3}(?:[-*]|\d+\.)\s")


def main():
    tracked = subprocess.run(["git", "-C", "C:/dev/primes", "ls-files", "--", "*.md"],
                             capture_output=True, text=True).stdout.split()
    cards = {p.name for p in (CL / "knowledge").glob("*.md")}
    nocard = [f for f in tracked if f.replace("/", "__") not in cards
              and not f.startswith("research/proof/review_2026")]
    print(f"tracked md {len(tracked)}  cards {len(cards) - 1}  sources with no card {len(nocard)}")
    for f in nocard:
        print("   no card:", f, "(left out by design)" if bc.SKIP_SOURCES.search(f) else "(NOT by design)")

    tot, unplaced = Counter(), []
    e_i = e_ii = e_other = 0
    for lf in sorted(REVIEW.glob("lane_[0-9][0-9].md")):
        lane = lf.stem.split("_")[1]
        rows = bc.lane_list(lane)
        last = None
        for h, letter, buf in parse(lf)[0]:
            its = items_of(buf[1:])
            tot[letter] += len(its)
            src = bc.source_of(lane, h, rows) or last
            if src is None:
                unplaced.append((lane, h[:60], letter, len(its)))
            else:
                last = src
            if letter == "e":
                for it in its:
                    if re.search(r"\(i\)", it):
                        e_i += 1
                    elif re.search(r"\(ii\)", it):
                        e_ii += 1
                    else:
                        e_other += 1
    print("lane items per letter:", dict(sorted(tot.items())))
    print(f"unplaced blocks {len(unplaced)}, items in them {sum(u[3] for u in unplaced)}")
    for u in unplaced[:10]:
        print("   ", u)
    print(f"section e items: class (i) {e_i}, class (ii) only {e_ii}, other {e_other}")

    text = "\n".join(p.read_text(encoding="utf-8") for p in (CL / "knowledge").glob("*.md"))
    lines = text.splitlines()
    entries = [ln for ln in lines if BULLET.match(ln)]
    print(f"card entries {len(entries)}")
    lex_ci = ["refut", "counterexample", "not proved", "unproved", "cannot", "impossible",
              "no mechanism", "stuck", "difficult", "unlikely", "heuristic", "known result",
              "classical", "literature", "sieve", "parity", "singular series",
              "level of distribution", "Jacobsthal", "Iwaniec", "Rankin", "Mertens", "Selberg",
              "Brun", "Goldbach", "Hardy", "Cram", "Bonferroni", "Meissel"]
    print("leftover word counts in cards:")
    print("   " + ", ".join(f"{w} {len(re.findall(w, text, re.I))}" for w in lex_ci))
    print("   " + ", ".join(f"{w} {len(re.findall(w, text))}" for w in
                             [r"\bOPEN\b", r"\bFALSE\b", r"\bREFUTED\b", r"\bfails?\b", r"\bFAILS?\b"]))
    ref = sum(1 for e in entries if re.search("refut", e, re.I))
    print(f"entries whose first line carries refut*: {ref}")


if __name__ == "__main__":
    main()
