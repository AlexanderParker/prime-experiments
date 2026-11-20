# docs/proof-search/section-rerun-plan.md

## Objects

- a1. The section (l.3-5): "the NEW section each machine adds (numbers in (p^2, q^2), slots p^2 < 6k+1 < q^2 for the rung p -> q)".
- a2. Gear s's kill list in the section (l.14-16): "K_s(p -> q) = s x { m in (p^2/s, q^2/s) : spf(m) >= s }".
- a3. The band a gear consumes (l.19-22): "gear s walks through the s-rough numbers in order, each section consuming the next band (p^2/s, q^2/s); the top gears consume primes just above q (gear p's band is (p, q^2/p): the primes q, q_2, ...), the bottom gears consume numbers near p^2/5."
- a4. A new twin in section view (l.18-19, 22): "The new twins are the slots k with neither 6k-1 nor 6k+1 in any K_s"; "A new twin is a slot that no gear's current band reaches."
- a5. research/section_mechanism_r29.py (l.25-27): "prints it slot by slot and gear by gear (log research/data/r29/section_mechanism.log, sections 29 -> 31, 47 -> 53, 197 -> 199)."
- a6. The inventory table (l.31-57): each historical check, its whole-window / period object, and its section-view form.

## Laws, each with its status

- b1. l.13-14: "In the section (p^2, q^2) every blocked number is s * m with s its smallest prime factor, a gear <= p, and m in (p^2/s, q^2/s) with no factor below s." Status: section heading says "forced, no computation" (l.11).
- b2. l.18: "for s > q^(2/3) every such m is prime." Status: stated under the same "forced" heading.
- b3. l.19-22: the band statement quoted in a3. Status: stated under the same heading.
- b4. l.38-41: the digits (phase vectors) of the new twins are "measured uniform in 8" (word-tree.md section 8); "the 2n law is a full-odometer statement and does not restrict to an interval". Status: first part measured (cited), second part stated.
- b5. l.49-52: "the real teeth are the only choice for which every kill is a factorisation, so the counterfactual breaks the shared-m structure of K_s". Status: stated.

## Construction arguments

- g1. l.13-25, the section mechanism: every blocked number in (p^2, q^2) is s * m with s the smallest prime factor, so K_s = s x {m in (p^2/s, q^2/s) : spf(m) >= s}; "Read across sections, gear s walks through the s-rough numbers in order ... A new twin is a slot that no gear's current band reaches."
- g2. l.39-41: "the 2n law is a full-odometer statement and does not restrict to an interval". Stops there; item A is the rerun.
- g3. l.49-52: "the real teeth are the only choice for which every kill is a factorisation, so the counterfactual breaks the shared-m structure of K_s (item C)". Stops there; item C is the rerun.
- g4. l.53-54: "the mirror maps the section elsewhere in the period".
- g5. l.56-57: "F lives outside the window (word-tree.md 3)".
- g6. l.62-63 (expected, not shown): "the carries are those of the full odometer restricted to the vectors that land in the interval".
---

## The owner's words

- d1. l.3-7 (reported by the manager, not a verbatim quotation): "Human's direction: every pattern check is to be run on the NEW section each machine adds (numbers in (p^2, q^2), slots p^2 < 6k+1 < q^2 for the rung p -> q), never on the whole window - the old part was already checked by the smaller machine and is noise - and the finding is to be the MECHANISM that surfaces the twins (which words, which gear interactions), not counts or averages, which are logarithmic and always return the same verdict."
- d2. l.33-34: per-section trees are recorded as "runs, not the human's object".
- d3. l.61-62: "the human's sort step applied to the new part only."

## Open leads

- f1. l.69-70: "D. Anything from round 29's openers (docs/proof-search/agents-shared.md) that touches the window is to be rerun on sections before its result is read." No record of D in this lane's documents. Picked up in word-tree.md section 9 (not counted): A (l.61-64), B (l.65-67), C (l.68).
