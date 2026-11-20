# research/proof/chain_from_teeth.md

## Objects

- a1. (T) (lines 9-10): "no gear has adjacent teeth, 2v_q != +-1 mod q for every old gear (kernel:
  AnchorChain.neighbour_of_hit, from 6u = +-1)."
- a2. (L) (lines 10-11): "the letter identity 3a = q' -+ 1, a = 2 round(q'/6), b = q' - a = 2a -+ 1."
- a3. The claim under test (lines 11-13): "for every machine satisfying I + (T) + (L), every realised
  legal word w has Phi(w) <= F + q' - span(w), i.e. Q*_J(M) <= F(M) + q' for all J >= 3."
- a4. The mirror-symmetric (tooth-counterfactual) family (lines 32-33): "the letters are {2v', q' -
  2v'} and a = min of the two"; teeth +-v_q per old gear (line 82).
- a5. Tooth separation (lines 37-39): "sep_q = min(2v_q mod q, q - 2v_q mod q) (the shorter arc between
  the two teeth): (T) is sep_q >= 2, the real teeth have sep_q = 2 u_q ~ q/3 (2, 2, 4, 4, 6, 6, 8 at
  5..23)." Own letter a_q = sep_q (lines 82-83).
- a6. Degenerate gear (lines 88-90): v_q = (q-1)/2, i.e. "2v = -1 mod q".
- a7. The flank statements (lines 55-56, 172): "S1 (Phi(a) <= F + b), S2 (Phi(q') <= F), S3 (Phi(a,b)
  <= F)"; "S1b (Phi(b) <= F + a)". Phi (line 171): "max flank sum over occurrences of the exact gap
  value(s)".
- a8. Padded depth-3 cell (line 98): "g_L + w + g_R <= F + q' for a gap w = 0 mod q' of M".
- a9. Chain margin (line 65): "F + q' - max_J Q*_J".
- a10. Sole coverers / tiling of a flank (lines 114-116, 223-225): "both flanks are tilings with sole
  coverers".
- a11. The equality member (lines 218-222): "Teeth (1,1,4,5,1,2), q' = 23, a = 8, b = 15: F = 25, F_2
  = 32, budget 48; Q*_3 = (18) + [8] + (15) = 41, Q*_4 = (18) + [8, 15] + (7) = 48 = F + q'."

## Laws, each with its status

- b1. (T) (lines 9-10): kernel "AnchorChain.neighbour_of_hit".
- b2. Lemma 1 (lines 85-95): "PROVED." (a) "(L) holds iff v' = round(q'/6)"; (b) "(T) at gear q holds
  iff a_q >= 2, iff v_q != (q-1)/2"; (c) "At gear 5, (T) forces the REAL tooth v_5 = 1 ... At gear 7
  it allows v_7 in {1, 2}"; (d) "(T) + (L) = 'no gear, old or new, has letter 1, and the incoming
  letter is (q' -+ 1)/3'."
- b3. Lemma 2 (lines 97-101): "PROVED." "(L) cannot enter any padded depth-3 statement".
- b4. Lemma 3, CRT recombination of two flanks (lines 103-117): "PROVED; and MEASURED not to apply."
- b6. Chain violators by slice, exhaustive (lines 132-140): "all, tooth free 1/180, 1/1440, 36/12960,
  193/142560"; "(T)+(L) 0/8, 0/40, 0/280, 0/2240"; "(T) at 5,7 only + (L) 0/10, 0/60, 0/480, 0/4320"; "(T) at >= 11 only + (L) 0/24, 0/120, 3/840, 25/6720"; "min chain margin, (T)+(L) 6, 4, 4, 0". Measured.
- b7. Letter table at m19 (lines 155-161): violators by a = 1..11: "2, 3, 12, 2, 7, 1, 6, 0, 2, 12, 5"; "a = 8 ... is the ONLY letter with no violator". Measured, 2,240 rows per letter.
- b9. P (padded) (lines 300-303): "For every gap w = j q' of M: g_L + g_R <= F - (j-1) q'. Holds on the
  ENTIRE tooth-counterfactual family at m11..m19 (0 failures in 4,581 + 125,928 evaluated rows),
  minimum margin 0 at m19." Measured.
- b11. The real machine, exact, m11..m23 (lines 199-204): table of q', a, b, F, F_2, budget, Phi
  values, chain margin "12, 10, 12, 14, 20".
- b12. The depth table (lines 250-254): "the literal depth admitted by gear 5 alone is 1 for q' = 11,
  13, 17, 19 mod 30, 3 for q' = 29, 1 mod 30, 5+ for q' = 23, 7 mod 30; with gear 7 (real) the pinned
  literal depth is 1, 1, 1, 1, 3, 2, 3, 5, 1, 1, 1, 5 at q' = 11 .. 53"; kernel reference
  "BareAlternation.lean, bareAlt_inadmissible_iff".
- b13. Decomposition at m19 (lines 311-313): "The chain statement on the sub-family at m19 is exactly P
  + L1 + L1b + L2 + the depth-5 cell (a,b,a) (21 rows, margins >= 5) + the padded depth-4 cells (73
  rows)."

## Regularities whose mechanism is open

- c1. The (T)+(L) sub-family has no chain violator: "0/8, 0/40, 0/280, 0/2240" (line 136), "with ZERO
  slack" (line 16). No proof ("NO PROOF", line 15).
- c2. The padded cells (lines 185-189, 300-303): "The padded depth-3 cells hold on the whole family at
  every level, with margin exactly 0 somewhere at m19 - they need neither (T) nor (L) ... a
  family-wide truth with no proof and no slack"; "Needs no tooth fact; follows from nothing on
  record."
- c3. The letter table (lines 159-167): "a = 8 (the pinned letter, 3a = 24 = q' + 1) is the ONLY letter
  with no violator and the only one with non-negative minimum margin ... So (L) does something beyond
  fixing the admissible depth at gears 5 and 7, and nothing on record says what."
- c5. Where (T) acts (lines 142-147): "Every one of the 46 + 3 pinned violators has v_5 = 2 or v_7 = 3
  ... gear 7 in 45 of 46"; "(T) at 5 and 7" + (L): 0 violators in 4,800 rows (lines 18-19). The
  mechanism given (section 3 (ii)) covers "the DEEP violators" only (lines 256-261).
- c6. Phi(a) on the real machine (lines 206-208): "Phi(a) ~ F (4/7, 12/11, 17/18, 25/25, 33/34): the
  two flanks of a letter-a gap sum to about ONE record, against the target F + b." Labelled "the
  isolation of large gaps (branch 5b) seen at the letter a"; mechanism: open.
- c7. Binding occurrences (lines 111-117): "at EVERY binding occurrence examined ... both flanks are
  tilings with sole coverers, and the sole-coverer gear sets of the two flanks INTERSECT". No
  mechanism.
- c8. The zero slack (lines 218-222): a (T)+(L) member with "Q*_4 = ... 48 = F + q'" and "Phi(a,b) = 25
  = F exactly"; minimum margin on the sub-family exactly 0, never negative.

## Construction arguments

- g1. (L) is the pinned tooth (lines 32-35, 86-87): "Since q' is odd, a = 2 round(q'/6) holds iff v' =
  round(q'/6): (L) is exactly 'the incoming tooth is pinned'." Complete (Lemma 1 (a)).
- g2. (T) at gears 5 and 7 (lines 90-93): "At gear 5, (T) forces the REAL tooth v_5 = 1 (the only other
  value, 2, is degenerate). At gear 7 it allows v_7 in {1, 2}". Complete.
- g4. CRT recombination (lines 104-109): "If the gears split as A | B with the A-gears alone striking
  every column x-1 .. x-g_L+1 and the B-gears alone striking every column x'+1 .. x'+g_R-1, then the
  column y ... (CRT; the period is squarefree) is an opening with left gap >= g_L and right gap >=
  g_R".
- g5. No adjacent strikes (lines 237-245): "(T) is precisely 'no gear strikes two consecutive columns
  anywhere' ... a degenerate gear strikes an adjacent pair in every stretch of length >= q + 1."
- g6. Where (T) and (L) meet (lines 249-263): "(T) fixes the teeth of 5 and 7, (L) fixes the letters'
  residues there, and together they decide which words can occur at all"; the deep violators are "the
  degenerate gear 7 opening a run of 7 - 2 = 5 consecutive open residues through which the letters a =
  b = 1 mod 7 walk".
- g7. Gear 5 and the pair (a, b) (lines 194-195): "gear 5 with v_5 = 1 forbids (a, b) outright for q' =
  19". Complete for that q'.
- g8. Congruence conditions and run length (lines 284-286): "(T) and (L) are congruence conditions at
  the moduli 5, 7, .., p and q'; by the recorded escape-distance-1 property ... they constrain WHERE a
  column is struck, never how long a struck run is."
- g9. The padded occurrence (lines 266-270): "At the padded occurrence x, x + q' the gears' phases at
  the two openings differ by q' mod q, and a proof by CRT would recombine the left flank of x with the
  right flank of x + q' at a third column; that needs a split of the gears, and at every binding
  occurrence the two flanks share sole coverers."
---

## The owner's words

No words are attributed to the human in this document. The document quotes "the brief" (author not
stated); listed here because they are quoted instructions, with

## Open leads

- f1. Section 2.6, the 23->29 sweep (lines 227-232): "PENDING AT THE TIME OF WRITING - filled in
  section 2.6"; section 2.6 reads only "(filled when the sweep completes)". PC3 is scored "see 2.6"
  (line 329); line 350 "m23 sweep see 2.6". Never filled in this document.
- f2. What (L) does (lines 166-167): "(L) does something beyond fixing the admissible depth at gears 5
  and 7, and nothing on record says what."
- f3. The padded statement P (lines 187-189, 269-270): "a family-wide truth with no proof and no
  slack"; "a proof of them would use no tooth fact at all, and none is on record."
- f4. v_7 (lines 276-279): "at gear 7 the choice v_7 in {1, 2}, which the m19 data does not separate".
- f5. The depth-3 cells (lines 260-261): "2 pinned violators at m19, 1 at m17, 4 (T)-only at m19, all
  flank statements" - not explained by the depth mechanism.
- f6. Section 5, "What to kernel-check, if anything" (lines 315-324): Lemma 1 (b), (c) "two lines of
  decide"; Lemma 3 "optional"; no record here that either was done.
- f7. The real machine's margins are written three ways: "S1 margins 12, 10, 14, 15, 20" (line 126),
  "margins 12, 10, 14, 14, 20" (line 191), and the table's chain margin column "12, 10, 12, 14, 20"
  (lines 200-204).
- f8. The equality member (lines 222-223): "any proof must be exact at this member" - no proof
  attempted at it beyond the coverage picture.
