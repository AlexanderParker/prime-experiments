# research/proof/locator.md

## Objects

- a1. The offset column: "Column offset i after the square g^2 is the column (g^2 - 2 + 6i, g^2 + 6i)."
  (L9).
- a2. The blind classes: "i = 5, 10, 12, 17 (mod 35), the blind classes" (L13).
- a3. Blind gear for an offset: "a gear for which neither value is a quadratic residue never strikes that
  offset from any square: a blind gear for the offset" (L19-20).
- a4. The located twin and hit gears: "For machine q the located twin is the offset-i column after g^2 for
  a gear g with sqrt(q) < g <= q (so that g^2 lies in the window)." (L36-37); "the hit gears" (L51).
- a5. Steps of the locator: "gears tried from just above sqrt(q) upward until the candidate column after
  the square is a twin" (L79-80).
- a6. The independence prediction: "sum over gears g in the window of the product over gears h < g of
  (1 - roots_h / (h - 1)), roots_h the nonzero square roots of -(6i - 2) and -6i mod h" (L85-88).
- a7. The locator field: "docs/locator_field.html (rows gears h, columns the natural numbers m, row h
  painted where h strikes the candidate after m^2; the purple box (sqrt q, q])" and "the field kind
  `locator:i`" in the explorer (L114-118).
- a8. Twins proved by the rules alone: "the candidate after g^2 is a twin by construction when every gear
  below its square root is excluded by class (5, 7), blind for the offset, or has g outside its teeth,
  and g itself does not divide 6i - 2 or 6i" (L153-155); "self-striking g" (L157).
- a9. The start pair (5, 7) in the walk sense: "the first column of the machine's own line, struck by 5
  and 7 themselves, open to every other gear; the anchor every killed column carries its killer 5 or 7
  onto" (L171-173).
- a10. Rule walk: "stepwise rules that pick the next anchor, no search, no pre-checking of landings,
  certification afterwards" (L179-180); "rules are small functions returning the next axis; the landing
  is certified after the walk" (L181).
- a11. The sub-machine: "the gears up to sqrt q (the sub-machine)" (L195-196).
- a12. THE RULE THAT WORKS: "Take the first gear g above sqrt q whose classes mod the sub-machine's gears
  avoid their teeth for offset 10; flip from (5, 7) onto the column (g^2 + 58, g^2 + 60). One flip."
  (L196-198).
- a13. The direct construction: "g = the first prime above sqrt q (the first square in the window); i =
  the smallest offset the strike law allows against the gears below g ...; land on (g^2 + 6i - 2, g^2 +
  6i). No search over g, no check of the landing" (L223-227).
- a14. The zone: "(g^2, g g')", g' the next prime (L234-235, L241-242).
- a15. Real mirror axis and flip: "Axis k M, flip n -> 2 k M - n - 2 (columns to columns since 6 divides
  M)" (L254); "home (-1, 1), open to every gear" (L257).
- a16. Multi-step walk and `A`: "the alternating sum of the axes (last axis positive)" (L288-290).
- a17. Carrying many gears: "Effective axis A = k P_m, P_m the product of the first m gears" (L319).
- a18. The m-line: "From home the landing family is (12 m - 1, 12 m + 1) ... The m-line field: rows the
  gears, columns m."; "record R(q): longest struck run of m below q^2/12" (L338-343).

## Laws, each with its status

- b1. Class rules for 5, 7 and g (L11-15): "open to 5 for every g iff i = 0 or 2 (mod 5), since g^2 is 1
  or 4 mod 5; open to 7 for every g iff i = 3 or 5 (mod 7), since g^2 is 1, 2 or 4 mod 7; both: i = 5,
  10, 12, 17 (mod 35) ...; open to g itself for g > 6i". Stated "By class alone"; no kernel name.
- b2. The strike law: "For any other gear h the column is struck iff g^2 = -(6i - 2) or g^2 = -6i (mod
  h). So each gear strikes the offset-i column of at most four residue classes of g mod h" (L17-19). Residue form: "gear h strikes the offset-i candidate after g^2 iff h divides r^2 + 6i - 2 or r^2 + 6i
  (g^2 = r^2 mod h); checked exhaustively, 45,150 cases on g to 2000, 0 violations" (L203-205). "exact"
  (L71).
- b3. The blind-gear law: "gears with neither a residue never strike it" (L73); "The offset construction
  and the blind-gear law are exact and were not on the tree" (L71).
- b4. Blind gears across offsets: "as i runs mod h, gear h is blind for (h - 1)/4 offset classes when h =
  1 mod 8, (h - 3)/4 when h = 3 or 7 mod 8, (h - 5)/4 when h = 5 mod 8 (the count of non-residue pairs at
  distance 2; checked to 2100, e.g. 13: 2, 17: 4, 101: 24, 401: 100, 1009: 252)" (L130-133). Called
  "exact"; status as written: checked to 2100.
- b5. "No gear is blind on a whole class i = c mod 35 (checked for c = 5, 10, 12, 17 to 2100)" (L134-135). Measured.
- b6. Located twin per machine, q from 11 to 20000 (table L39-45): offset 2 "2259 of 2259", offset 5 "2258
  (none at q = 7)", offset 10 "2259 of 2259", offset 12 "2258 (none at q = 7)", offset 17 "2259 of 2259". "Over the five offsets together no machine from 11 to 20000 lacks a located twin." (L47). Measured.
- b7. Chain under squaring: "the hit gears form a chain under squaring (each next hit is below the square
  of the previous one)" (L51-52); "largest ratio of consecutive hits" 7.46, 3.31, 1.63, 2.68, 1.86 (L41-
  45). Measured to 20000.
- b8. Steps: "offset 2: min 1, median 5, mean 6.9, max 19 (q = 173); offset 10: median 2, max 6; offset
  17: median 2, max 8; any of the five offsets: median 1, max 2" (L80-82). Measured, 2258 machines.
- b9. Independence test (table L90-97): expected / actual ratio 0.76, 1.01, 0.80, 0.69, 0.68, 0.89 (offset
  2) and 0.90, 0.81, 0.89, 0.79, 0.77, 0.81 (offset 10) at q = 101 to 19997; "The ratio holds near 0.8
  with no drift" (L99). Measured.
- b10. For `g > 3i`: "the candidate column after g^2 lies below the next square, so it is a twin iff it is
  open to the gears up to g" (L104-105). By argument.
- b11. Field rows: "Every row is periodic in m with period h and mirror-symmetric about every multiple of
  h (teeth in pairs r, h - r)" (L123-124). Read off the field.
- b12. Teeth per gear (gears to 3000, offset 10): "none 24.3%, two 52.6%, four 22.7%, mean 1.96; the same
  at every offset tried" (L125-126). Measured.
- b13. Twins proved by the rules alone (table L157-163), e.g. offset 10: "(107, 109), (179, 181), (227,
  229), (347, 349), (419, 421) for g = 7, 11, 13, 17, 19"; "the first strike anywhere is 19 on the
  candidate after 23^2" (L167).
- b14. Rule walks, machines succeeded of 426 to 3000 (L184-188): ladder at offset 2 / 10 / 17: 15 / 203 /
  129; top gear's square 71; square axes 8; Tower-of-Hanoi 78; blind hops at offset 5 / 10: 94 / 186;
  ladder avoiding teeth up to B at offset 10: "B = 13: 203, B = 31: 382, B = 101: 426 of 426". Measured.
- b15. THE RULE THAT WORKS: "Succeeds on 2253 of 2258 machines; the 5 failures are q = 11 .. 23, where g =
  5 and 5 divides its own candidate" (L198-199); "there were 2546 gears the rule never consulted, over
  1211 machines; none of them struck the landing" (L200-201). Measured, 11 to 20000.
- b16. The gap law: "For a gear h just below g the residue is the gap d = g - h, so h can strike only if h
  divides d^2 + 58 or d^2 + 60, which needs h <= d^2 + 60" (L206-208); "1208 of the 2546 were small
  enough to be allowed by the bound; 0 divided" (L209-210).
- b17. The direct construction: "Result, machines 11 to 20000: 2258 of 2258, offset at most 27 columns,
  mean 8.3." (L229). Measured.
- b18. The zone lemma: "A number in (g^2, g g'), g' the next prime, with no prime factor below g is prime
  ... So every column in (g^2, g g') that the gears below g miss, and that g itself misses, is a twin:
  checked exhaustively, 8194 such columns for g to 1500, 0 exceptions." (L234-238). By argument, checked. "The zone has g (g' - g) / 6 columns, at least g / 3." (L242-243).
- b19. Mirror flip law: "The pattern of the gears in S repeats with period M and is symmetric about 0,
  hence about every multiple of M, so the flip carries the openness of every gear in S." (L254-256); "The remaining gears h ... strike that landing iff k = -(2M)^-1 or +(2M)^-1 (mod h)" (L259-260); "Exact: if such a k exists the landing is a twin" (L262).
- b20. Mirror walk results, machines 11 to 5000 (table L265-270): S = {2,3}: 665 of 665; {2,3,5}: 665 of
  665; {2,3,5,7}: 661 of 665; {2,3,5,7,11}: 645 of 665; "landings not twins" 0 in all four. Measured.
- b21. The composition law: "exact (3000 random walks of 1 to 5 flips, 0 violations): the walk from n ends
  at 2A - n - 2 after an odd number of flips and at n + 2A after an even number, where A is the
  alternating sum of the axes ... A slide by 2A and a reflection about A both carry exactly the gears
  dividing A." (L288-291).
- b22. "Multi-step walks reach exactly the landings one flip reaches, with A now any multiple of 6"
  (L298-299); two-step rule: "Machines 11 to 5000: 665 of 665 landings are twins" (L303-304).
- b23. Carrying many gears: "Every largest-m landing is a twin (0 failures). The mirrors can carry only
  the gears whose primorial stays below q^2 / 2: m grows like the number of primes up to about 2 ln q"
  (L332-333); table L323-330.
- b24. The m-line: "gear h strikes m iff m = -+12^-1 (mod h): two teeth per gear, symmetric about the
  multiples of h" (L339-340); table L343-350: 12 R / q^2 = 0.40, 0.16, 0.051, 0.0060, 0.0023, 0.0004 at q
  = 11 to 3001. Measured ("Exact on the m-line to q^2 / 12").
- b25. Mean classes removed per gear by offset: 1.89, 2.05, 1.64, 2.00, 1.86 at i = 2, 5, 10, 12, 17
  ("the twin sieve on a column removes 2") (table L26-32).
- b26. The two sieves side by side at offset 10 (table L140-145): locator survivors 12 (0.545), 18
  (0.321), 37 (0.234), 63 (0.152) of the primes in (sqrt q, q]; twin survivors 0.119, 0.073, 0.049, 0.036
  of the columns in (q, q^2].

## Regularities whose mechanism is open

- c1. Every machine from 11 to 20000 has a located twin at offsets 2, 10, 17 (2259 of 2259) and over the
  five offsets together (L41-47). The document: "What is not [closed form]: that some gear between sqrt(q)
  and q has the column open to every remaining gear." (L59-60).
- c2. The hit gears chain under squaring at every offset to 20000 (L51-53). Read as "the same shape as
  step 8"; mechanism: open.
- c3. The independence ratio "holds near 0.8 with no drift" (L99; values 0.68 to 1.01).
- c4. The unconsulted gears: 2546 gears never consulted, 0 struck the landing; of the 1208 "small enough
  to be allowed by the bound; 0 divided" (L200-201, L209-210). The gap law covers the other 1338; for the
  1208 the document says only "(in range, never)" (L217).
- c5. The direct construction lands inside the zone at 2258 of 2258 machines, "largest ratio to the zone
  0.82, at q = 53; mean 0.20" (L229, L238-239). mechanism: open for an allowed offset always existing inside
  the zone; left as the termination statement (L241-242).
- c6. The ladder with a tooth bound: "B = 13: 203, B = 31: 382, B = 101: 426 of 426" (L188), and the
  sub-machine rule 2253 of 2258 (L198). The document gives the gap law for gears just below g; no
  statement of why consulting up to sqrt q suffices beyond the measured range.
- c7. Mirror walks: every machine 11 to 5000 has a landing for S = {2,3} and {2,3,5} (665 of 665), "To
  20000 ... every machine has a landing" (L272); "The landing sits just above q (a fraction of a percent
  into the window on average)" (L273). mechanism: open for the existence of k.
- c8. "any of the five offsets: median 1, max 2" steps (L82). mechanism: open.
- c9. The m-line record's share of the window "falls from 0.40 at q = 11 to 0.0004 at q = 3001" (L352-353). Read as "step 8 in run form"; mechanism: open.
- c10. Teeth per gear 24.3% / 52.6% / 22.7% "the same at every offset tried" (L125-126). The blind quarter
  is given by the h mod 8 count (L130-133); the "four" quarter is stated ("a quarter doubled", L127)
  without a formula.
- c11. In the side-by-side table the locator survivor share among its candidates is 4.2 to 4.8 times the
  twin survivor share at each q (0.545 / 0.119, 0.321 / 0.073, 0.234 / 0.049, 0.152 / 0.036; L142-145). The ratio is not remarked on.
- c12. "Walks that carry knowledge (square axes, Hanoi) do worse than one flip: 5 and 7 strike their
  landings at full rate." (L192-193): 8 and 78 of 426 against 203 for the offset-10 ladder. Reason given
  in one clause only.

## Construction arguments

- g1. 5 and 7 excluded by class (L11-14): "open to 5 for every g iff i = 0 or 2 (mod 5), since g^2 is 1 or
  4 mod 5; open to 7 for every g iff i = 3 or 5 (mod 7), since g^2 is 1, 2 or 4 mod 7". Complete.
- g2. At most four classes per gear, and blind gears (L17-22): "each gear strikes the offset-i column of
  at most four residue classes of g mod h (the square roots of those two values), and a gear for which
  neither value is a quadratic residue never strikes that offset from any square".
- g3. The candidate inside machine g's own top layer (L104-110): "for g > 3i the candidate column after
  g^2 lies below the next square, so it is a twin iff it is open to the gears up to g ...
- g4. Twins by the rules alone (L153-155, L165-169): "Offset 10 is the richest start because 7, 11 and 13
  are blind for it: for g up to 19 no gear below the square root can act at all, so the first five
  candidates are twins by the rules".
- g6. Why the unconsulted gears cannot strike (L203-210): "For a gear h just below g the residue is the
  gap d = g - h, so h can strike only if h divides d^2 + 58 or d^2 + 60, which needs h <= d^2 + 60; the
  gaps in range are at most 20, so the numbers to divide are at most 460".
- g7. "The locator for machine q is decided by the machine of size sqrt q: its teeth on the prime line
  just above sqrt q pick g, and the gears between sqrt q and g are harmless by the gap law." (L212-214).
- g8. The zone lemma (L233-238): "The gears below g are exactly the gears up to sqrt q (g is the first
  prime above sqrt q) ... A number in (g^2, g g') ... with no prime factor below g is prime (a composite
  there would need two factors at least g, hence be at least g g'). So every column in (g^2, g g') that
  the gears below g miss, and that g itself misses, is a twin". Complete;
- g9. Teeth in the zone (L243-245): "The teeth of gear h in the zone, in offset coordinates, are the two
  classes of i with r_h^2 + 6i = 0 or 2 (mod h), r_h = g mod h: a tooth family fixed by the roots of g. Gears with r_h^2 + 6i < h for every i in the zone cannot strike at all (the gears just below g)." The
  section ends on this line.
- g10. The mirror carries the S gears (L254-263): "The pattern of the gears in S repeats with period M and
  is symmetric about 0, hence about every multiple of M, so the flip carries the openness of every gear
  in S ... One flip about k M lands on (2 k M - 1, 2 k M + 1), open to every gear of S for every k ...
  if such a k exists the landing is a twin (both members below q^2, no gear up to q divides them; the S
  gears by the mirror, the rest by the choice of k)".
- g11. The composition law (L288-300): "A slide by 2A and a reflection about A both carry exactly the
  gears dividing A. So the certification of the end of a walk is the set of gears dividing A, whatever
  the intermediate landings were ... From home (-1, 1) every walk therefore ends on the column (2A - 1,
  2A + 1) with A a multiple of 6".
- g12. The carrying bound (L332-334): "The mirrors can carry only the gears whose primorial stays below
  q^2 / 2: m grows like the number of primes up to about 2 ln q, seven gears by q = 3000, against
  hundreds in the machine."
- g13. The m-line (L338-341, L352-356): "gear h strikes m iff m = -+12^-1 (mod h): two teeth per gear,
  symmetric about the multiples of h ... The walk terminates for q as long as R(q) is below the window
  length".
- g14. Field rows (L123-124, L128-129): "Every row is periodic in m with period h and mirror-symmetric
  about every multiple of h (teeth in pairs r, h - r): this machine has a mirror at every gear's
  multiples"; "The white columns are the fold one level up: only m coprime to 6 carries a twin slot
  after its square."
- g15. The failures of THE RULE THAT WORKS (L198-199): "q = 11 .. 23, where g = 5 and 5 divides its own
  candidate (5 divides 60)".
---

## The owner's words

- d1. Title, "owner, 2026-09-13: 'we just need one location'" (L1).
- d2. "Steps, and the independence test (owner, 2026-09-13)" (L77).
- d3. "In the fields (owner: look in the fields; go ahead with the work; 2026-09-13)" (L112).
- d4. "The start of the chain (owner: what do we know about the start pair; 2026-09-13)" (L151).
- d5. "Owner: a walk proven needs stepwise rules that pick the next anchor, no search, no pre-checking of
  landings, certification afterwards." (L179-180).
- d6. "The direct construction: squares and roots, no search (owner's guess, 2026-09-13)"; "Owner: anchor
  decisions tied to squares and roots, plus a start rule, should navigate straight to an open twin."
  (L220-223).
- d7. "The walk on real mirror axes (owner's correction, 2026-09-13)"; "Owner: an axis must be an actual
  mirror of a gear combination, a multiple of M = the product of the chosen gears (2, 3 mirror at 6; 2,
  3, 5 at 30; 2, 3, 11 at 66); no offsets; the mirror is a property of the combined gears, not a word for
  flipping." (L247-251).
- d8. "Multi-step walks on real mirror axes (owner: do it; 2026-09-13)" (L283).
- d9. "Carrying many gears, and the termination statement on the m-line (owner: both; 2026-09-13)" (L315).

## Open leads

- f1. Termination of the rule walk: "(i) a prime g above sqrt q avoiding the sub-machine's teeth exists
  within a gap d of sqrt q with d^2 + 60 below the smallest unconsulted gear (in range d <= 20); (ii) no
  unconsulted gear divides d^2 + 58 or d^2 + 60 (in range, never). Both are statements on the prime line
  near sqrt q, not on the window." (L214-218). The next section changes construction; neither statement
  is taken up again in this document.
- f2. Termination of the direct construction: "in the zone (g^2, g g') after the first square above q, the
  wheel of the gears below g leaves a column open." (L241-242). The section ends at "Gears with r_h^2 +
  6i < h for every i in the zone cannot strike at all (the gears just below g)." (L245); the next section
  is the owner's correction to real mirror axes.
- f3. Termination of the mirror walks: "Termination = the existence of k" (L279); "among the multiples of
  6 with 2A in (q, q^2], some A avoids two classes mod every gear up to q not dividing A" (L310-312).
- f4. The m-line: "The walk terminates for q as long as R(q) is below the window length" (L352): tabulated
  to q = 3001 only.
- f5. "A hit gear in (sqrt q, q]" for the second sieve (L109-110) and "the hit gears' own chain under
  squaring is the same statement one level down" (L66-67).
- f6. "To 20000 with S = {2, 3} and {2, 3, 5}: every machine has a landing (see the run line in the log)."
  (L272-273): the numbers are not written into this document.
- f7. The blind-gear count by h mod 8 is called "exact" and "checked to 2100" (L130-133); no proof is
  written. No kernel or proved/measured status line is given anywhere in this document for the strike
  law, the blind-gear law, the zone lemma or the composition law.
- f8. "This is the caustic law (e = s h - r^2) read at a fixed offset." (L206): named, not developed here.
- f9. As written: the machine range is "Primes q from 11 to 20000 (2259 machines)" (L37) while offsets 5
  and 12 read "2258 (none at q = 7)" (L42, L44) and the steps and rule walks use "2258 machines, q = 11
  .. 20000" (L80, L182); "Cutoffs 2 sqrt q and q give the same result (2253, 2256)" (L199).
