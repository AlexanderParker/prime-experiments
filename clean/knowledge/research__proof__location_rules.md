# research/proof/location_rules.md

## Objects

- a1. Column: "Column k = the slot (6k - 1, 6k + 1)" (L15).
- a2. Finer section: "For consecutive primes p < p' the finer section is the columns k with p^2 <= 6k - 1
  and 6k + 1 < p'^2" (L15-16).
- a3. Candidate: "A candidate names one column of the section from p and p' alone; it succeeds when that
  column is a twin." (L17-18).
- a4. The nine candidates (L18-24): "the first column after the square (sq1)"; "the first column after the
  square at an offset blind to the small gears 5, 7, 11, 13 below p (sqblind ...)"; "the section's middle
  column (mid) and the column of the midpoint of the squares (midsq)"; "the columns holding p p' - 2 and
  p p' + 2 (prod_lo, prod_hi: the mirror axis of the two gears at radius 1)"; "their neighbours
  (mirror_lo, mirror_hi)"; "the previous section's first-twin offset reused (twinoff)".
- a5. Blind offset: "blind at offset i iff -6i and 2 - 6i are both non-squares mod g" (L20-21).
- a6. `L_1(p)`: "The first-twin offset above the square" (L40; L10).
- a7. A location rule for the GAP: "a single column of a section, named from the primes at or below the
  cut, that is a twin in every section" (L7-8).
- a8. The composites' location rule (cited, D3): "every composite n = g . m = g^2 + g (m - g), g its least
  prime factor, m open under the gears below g" (L5-6).

## Laws, each with its status

- b1. The composites' location rule: "exact and on record (origin_mechanic.md D3 ...; each gear's new
  strikes begin at its square, kernel OneStepE.new_iff)" (L4-7).
- b2. Candidate results, N = 10^6, 165 sections (table L28-38): successes sq1 1, sqblind 1, mid 4, midsq 4,
  prod_lo 8, prod_hi 5, mirror_lo 9, mirror_hi 10, twinoff 17; first failures (7, 11, 9), (7, 11, none
  blind), (5, 7, 6), (5, 7, 6), (13, 17, 36), (5, 7, 6), (5, 7, 4), (7, 11, 14), (7, 11, 9). Measured; "N = 10^5 with 62 sections gives the same first failures" (L26).
- b3. "The first-twin offset above the square, L_1(p), is blind to the small gears in 1 of 165 sections."
  (L40-41). Measured.
- b4. "L_1 at p = 5 .. 53: 1, 2, 3, 2, 4, 10, 7, 3, 10, 10, 3, 4, 5, 27." (L41). Measured.
- b5. Script validation: "the first-twin offsets L_1(p) at p = 11, 13, 17 reproduce
  first_realisation.md's ratios 0.375, 0.100, 0.333 exactly" (L10-11).

## Regularities whose mechanism is open

- c1. The success fractions range over a factor of 17 across candidates (0.006 for sq1 and sqblind, 0.103
  for twinoff; L30-38). The document reads all of them as "the twin density at these scales, i.e. what a
  column chosen with no information about the section would give" (L46-47); no density figure is given
  to compare each candidate against, and mechanism: open for why sq1 and sqblind succeed once in 165.
- c2. The `L_1` sequence 1, 2, 3, 2, 4, 10, 7, 3, 10, 10, 3, 4, 5, 27 (L41): listed, no rule given.
- c3. twinoff (the previous section's first-twin offset reused) succeeds at 17 of 165 (L38), the highest;
  read as "a guess informed by one section back" (L47-48). mechanism: open.

## Construction arguments

- g1. The composites are located (L4-7): "every composite n = g . m = g^2 + g (m - g), g its least prime
  factor, m open under the gears below g; each gear's new strikes begin at its square". Complete (kernel
  cited for the square origin).
- g3. "a rule for the finer sections is a rule for the construction's sections, which are unions of them"
  (L16-17).
---

## The owner's words

- d1. "Owner's direction: 'we need location rules ... the composites are located offset to their prime /
  square factors.'" (L3-4).

## Open leads

- f1. The verdict is limited to rules "that was tested" (L62): nine candidates; no further candidates are
  listed and no "next" is given.
