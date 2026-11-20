# research/proof/cov_spectrum.md

## Objects

- 2.a1 Gear strike rule and machine (L73-74): "Gear `q >= 5` strikes column `k` iff `k = +-u_q (mod q)`, `u_q = round(q/6)`. Machine `M = {5..p}`."
- 2.a2 Phase s_q and offset t (L76-81): "Anchor a candidate stretch at an unknown column `c`, write `t = 0..L+1` for the offsets, and put `s_q = -c mod q`. Then gear q strikes offset t <=> s_q = t -+ u_q (mod q) -- exactly two phase values of gear `q` strike a given offset."
- 2.a3 COV(M) as a SAT instance (L1, L83-94): "This is section 2.8's realisability CSP posed as a covering problem"; variables `y_{q,s}` exactly-one, flank unit clauses, one interior clause per `t`; for `J > 1` "one selector `o_t` per interior column, an at-most-`(J-1)` cardinality constraint".
- 2.a4 F_J(M) as the instrument reads it (L111-112): a both-flanks SAT at `L` "exhibits an actual run of at most `J` gaps summing to `L+1`, so `F_J >= L+1`".
- 2.a5 Both-flanks form and left-flank form; the monotone predicate C_J(L) (L98-109): "C_J(L) = 'some run of L columns with at most J-1 of them open has an open column immediately to its left'".
- 2.a6 Witness phase vector and its column (L123-128): "Every SAT answer carries the witness phase vector `(s_q)` ... `column_of` then gives the witness's actual column `c mod P` by CRT, so each witness has an address in the period even though no period was built."
- 2.a7 Spared interiors (table L143-154; L168-172): the interior open offsets of a `J = 2` witness, e.g. "spared [34]".
- 2.a8 Holes of COV(M) (L59-61): "`COV(M)` genuinely has holes (m37 misses `v = 73,74,75,76,78..84,86,87` and then realises 88)".
- 2.a9 Q_j, the word-free spectrum (L44-46): "Round 20 built `Q_j`, the word-free one, whose middles satisfy the size shadow `>= a` (`min_middle` in `solve_window`)."
- 2.a10 Q*_J(M; q'), the word-legal spectrum (L46-49, L327-329): "`Q*_J(M; q')` is `F_J` with the `J-1` interior spared columns required to be word-legal: every middle in `V = {0, +a, -a} mod q'` and the letter word T3-alternating."
- 2.a11 a and b (L284): "`b = q' - a`, `a = 2 round(q'/6)`".
- 2.a12 Pair excess (L282-285): "`F_2 - F`".
- 2.a13 Free bound (L249-250): "'free bound' is `F` non-decreasing in the machine".
- 2.a14 Cost unit (L430-433): "Cost is reported as solver conflicts (the op-count proxy)".

## Laws, each with its status

- 2.b1 A phase vector is a column (L81-83): "The moduli are distinct primes, so by CRT the phase vector `(s_q)` ranges over all of `prod Z_q` as `c` ranges over the period: a phase vector IS a column." Status: stated by CRT, no kernel name.
- 2.b2 Left-flank monotonicity (L106-109): "A sub-run has no more openings than the run, so `C_J(L) => C_J(L-1)`; and `max { L : C_J(L) } = F_J(M) - 1` exactly". Status: argued in the text.
- 2.b3 Both-flanks form is not downward closed (L98-100): "That is unsound: 'both flanks spared' is not downward closed in `L`". Instance: m37 holes (L59-61), "'climb until the first UNSAT' in that form returns 72, not 88".
- 2.b4 Status of every UNSAT (L129-132): "solver-certified, open ... The claim is that no covering has been found, never that none exists. No DRAT proof was checked".
- 2.b5 GATE (a) (L139-157): ten two-sided decisions F(m11..m23) = 7, 11, 18, 25, 34 and F_2(m11..m23) = 11, 16, 25, 31, 39; "ALL ASSERTIONS GREEN"; "Every value equals the scanned corpus value."
- 2.b6 Corpus across the scan wall (L186-205): two-sided F(m29) = 43, F(m31) = 58, F(m37) = 88, F_2(m29) = 55, F_2(m31) = 68; lower bounds only at F(m41) >= 91, F(m43) >= 103, F(m47) >= 118, F_2(m37) >= 90, F_2(m41) >= 103, F_2(m47) >= 134. "Every SAT witness reproduced the corpus lower bound exactly, and every UNSAT that finished reproduced the corpus upper bound exactly -- with no period."
- 2.b7 Ladder total (L404-406): "Fifteen `(M, J)` values decided exactly, all fifteen equal to the corpus. Ten more lower bounds, every one equal to or beyond the corpus where a corpus value exists.
- 2.b8 New lower bounds (L245-247): "`F(m61) >= 171`", "`F(m67) >= 175`", "`F(m71) >= 185`"; witnesses re-verified by residue arithmetic (L238-239), columns 8.077e21, 8.914e23, 1.699e25.
- 2.b9 Monotone free bound (L249-250): "`F` non-decreasing in the machine -- adding a gear only strikes more columns, so every struck run survives."
- 2.b10 Pair excess against b (L287-301): "Seven machines decided two-sidedly by SAT, all seven satisfy `F_2 - F <= b`." Measured, m11..m31, 0 exceptions; "not new evidence about the inequality: these are the same seven machines the period already covers".
- 2.b12 Word-legal = one phase of q' (L329-333): "a set of points has legal middles and alternates iff the points all lie on one phase of gear `q'`"; `verify_witness` "checks both formulations independently and asserts they agree, on every witness" (L336-337).
- 2.b13 Q*_J is not monotone in L (L339-340).
- 2.b14 GATE `max_J Q*_J(M; q') = F(M + q')` (L342-349): m23 (q' = 29): 43 = 43; m29 (q' = 31): 58 = 58. "Both agree." Measured at two machines.
- 2.b15 `Q*_2 = F_2` at m23 and m29 (L351-352), measured at two machines.
- 2.b16 `Q*_J(23)` empty for every `J >= 4` (L357-358), "consistent with the record's 'emptiness is upward closed' and with `A_kill` at m23".
- 2.b17 Budget inequality status (L133): "The budget inequality `F(M+q') <= F(M) + q'` is the target, never a law."
- 2.b18 Cost shape (L116-117, L445-446): the left-flank correction "costs 6-20x in solver conflicts"; UNSAT cost "Roughly 6-11x per rung on the `F` ladder". Measured on five decisions (table L437-443).
- 2.b19 Reflection (L500-501): "the reflection `s_q -> L+1-s_q` is a global involution". Stated, not used.

## Regularities whose mechanism is open

- 2.c1 (L287-299) `F_2 - F <= b` at all seven two-sided machines, margins 5, 6, 6, 9, 14, 9, 15. mechanism: open.
- 2.c2 (L175-177) "`F(m23)` and `F_2(m23)` return the same phase vector: the depth-2 record at m23 is the depth-1 record stretch extended by one further gap of 5, the interior opening sitting at offset 34 = `F(m23)`." Described, mechanism: open.
- 2.c3 (L351-352) "`Q*_2 = F_2` at both machines (39 at m23, 55 at m29): the depth-2 record stretch's interior opening is word-legal at both."
- 2.c4 (L353-356) The `Q*_5(m29)` witness gives "the gap word `(7, 10, 21, 10, 7)` -- exactly the self-reverse `J = 5` maximiser `alignment-rules.md` 3.7 records at m29, found here by a completely different vehicle".
- 2.c5 (table L347) `Q*_2(m29) = Q*_4(m29) = Q*_5(m29) = 55` and `Q*_3(m29) = 58`; the equal values are not remarked on.
- 2.c6 (L448-454) The lower-bound cost "is cheap until `L` approaches `F`, then climbs steeply -- `m71` at `L = 176` cost 164,825 conflicts (2.9 s) and at `L = 180` cost 13,334,483 (1167 s), a 81x jump for four columns"; "it saturates well before the pre-registered `F` estimate.
- 2.c7 (L456-460) "the expensive instance is the tight one, not the large one. `m41` is the tightest step on the corpus (`dF = 3` against `q' = 41`) and it is by far the dearest rung".
- 2.c8 (L445) UNSAT cost "Roughly 6-11x per rung on the `F` ladder".

## Construction arguments

- 2.g1 (L79-85) "exactly two phase values of gear `q` strike a given offset. The moduli are distinct primes, so by CRT the phase vector `(s_q)` ranges over all of `prod Z_q` as `c` ranges over the period: a phase vector IS a column."
- 2.g2 (L106-109) "A sub-run has no more openings than the run, so `C_J(L) => C_J(L-1)` ... (one way is the maximal gap-run itself; the other slides the window right of the nearest open column at or below its left end, which can only remove interior openings)."
- 2.g3 (L59-61) "`COV(M)` genuinely has holes ... so 'climb until the first UNSAT' in that form returns 72, not 88." Stopped there; the left-flank form is adopted.
- 2.g4 (L249-250) "adding a gear only strikes more columns, so every struck run survives. Each row beats it." Stopped there.
- 2.g5 (L317-321) "A window of `L` columns can be struck by gear `q` at up to `2 ceil(L/q)` offsets, and `sum_{q = 5}^{37} 2/q = 1.518 > 1`, so capacity exceeds `L` ... and the pigeonhole gives nothing."
- 2.g6 (L329-335) "a set of points has legal middles and alternates iff the points all lie on one phase of gear `q'` -- the differences of two elements of `{s+u', s-u'}` are `0` and `+-2u' = +-a`, and the alternation is exactly the two-tooth bookkeeping. So `q'` is added as one more phase variable required to strike every spared interior".
- 2.g7 (L371-375) "the m29 record stretch is literally the m23 word-legal depth-3 run with gear 29 slotted in to kill both of its interior openings. That is the merge law happening in front of the solver".

## The owner's words

No direct quotation of the human appears. Statements attributed to the commission or the brief:

## Open leads

- 2.f1 (L34-36) "Recommend `alignment-rules.md` 6.5 be corrected: `COV(M)` is BUILT".
- 2.f2 (L230) "Recommend 3.7 label the m41 row `(j = 3..8)`."
- 2.f3 (L268-273) Pre-registered bands `F(m61) in 172..196`, `F(m67) in 196..223`, `F(m71) in 223..251`: "stays on the record as an open bet for the next run at this".
"`F_2(m61+)` ... no witness found | two starts".
- 2.f6 (L466-470) Did not finish: `F(m41) <= 91`, `F_2(m37) <= 90`, `F_2(m41) <= 103`, `F(m43) <= 103`, `F_2(m43) <= 116`, each with an estimated price.
- 2.f7 (L398-399, L471) m53, m59 "not attempted"; `F(m47..m59)` both directions "not attempted".
- 2.f8 (L474) "`F(m73..m97)` | not attempted | - | the round ran out before the cores did".
- 2.f9 (L475) `F_3` at m47..m61 not attempted.
- 2.f10 (L476) `Q*_J` at m59, m61 not attempted.
- 2.f12 (L408-410) `F_2(m59) <= 173` "still conditional".
- 2.f13 (L499-505) "The obvious next moves, none taken: a DRAT-checked UNSAT ...; symmetry breaking ...; and -- the one that might actually matter -- a cube-and-conquer split on the small gears' phases, since gears 5, 7, 11 have tiny domains after the flank units and 5x7x11 = 385 cubes would parallelise the UNSAT side".
- 2.f15 (L198 against L396) Section 2's table gives `F_2(m43)` no finished SAT decision ("(below)", "--"); the ladder table of section 4b lists `F_2(m43)` as "`>= 116`". The document does not reconcile the two rows.
