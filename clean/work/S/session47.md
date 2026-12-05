# Session 47: line S, the run against the window (FW)

Parent: node S of `TREE.md` ("no mechanic of the machine blocks the gaps permanently"). Line U is parked as it
stands (the carry child kept on the tree, not run; 12 x H not run: CK is PROVED, so "certified = twins" on any
subfamily is fixed in advance). Foreground only.

## 0. The owner's correction, and FW

Correction (owner; applies to skeleton.md section 5 and session46.md section 2). The CRT brick is about a named
origin: the stretch after g^2, the home period. There the whole-family statement is lost and a proof must separate
the real vector. It does not speak about the window. Owner's run, two-tooth machine with rows 5..q over the full
period (column c struck by row p iff p divides 6c - 1 or 6c + 1):

| q | 5 | 7 | 11 | 13 | 17 | 19 | 23 | 29 |
|---|---|---|---|---|---|---|---|---|
| longest struck run J(q) | 1 | 4 | 6 | 10 | 17 | 24 | 33 | 42 |
| stretch columns (g'^2 - g^2)/6 | 4 | 12 | 8 | 20 | 12 | 28 | 52 | 20 |
| window columns W(q) | 3 | 7 | 18 | 26 | 45 | 57 | 84 | 135 |

The run exceeds the stretch exactly at 17 and 29 (session 37's covering families). It is below the window at every
q. So the filter "only non-residue tools can reach W" holds for a named origin only.

FW(q). The longest struck run J(q) of the two-tooth machine with rows 5..q is shorter than W(q), the number of
columns c with q < 6c - 1 and 6c + 1 <= q^2.
FW(q) gives a twin in the window (PROVED): the window's columns are W(q) consecutive columns; with J(q) < W(q) one of
them is struck by no row 5..q; its members lie in (q, q^2], are prime to 6 and to every row up to q, so both are
prime. FW is position-free and residue-only: it is line X ("existence without position"), line S and R.1.6 in two
teeth. W(q) = floor((q^2 - q)/6) on the table.

## 1. The cards on the longest struck run

Conventions on the cards: F(M) is the largest gap between consecutive openings (gap convention), so
J = F - 1 (run convention, the cards' "blocked count").

### FW on the cards

- FW is lemma E4 of the field proof draft, kernel hypothesis `MaxGapHyp`: "the longest run of struck columns anywhere
  in the pattern of the gears 5..q is shorter than the window" (card field_proof_draft 3.a.8, 3.b.13). The implication
  to the window statement and to twins above every bound is in the kernel: `windowStatement_of_maxGapHyp`,
  `twins_unbounded_of_maxGapHyp` (3.b.36). "The only lemma outside the kernel is E4" (3.b.35). Line F of `TREE.md`
  stands at exactly this statement.

### Measured values

| value | status | card |
|---|---|---|
| F = 2, 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at q = 5..59 (J = 1, 4, 6, 10, 17, 24, 33, 42, 57, 87, 90, 102, 117, 144, 160) | exact; full periods to 31, then the attainment identity on lower periods | human a.10; README b.7; gear-recursion 25; anchor-235-layer-laws L3; jacobsthal_check 2 (independent sieve to q = 23) |
| F(17) = 18 | kernel `AnchorRecord17.F17_eq_18` | docs/proofs README D02.b.9 |
| F(37) <= 95 = F(31) + 37 | kernel `CaseCert37.F_le` (385 held-phase cases) | D02.b.18 |
| J(61) = 179, J(67) = 213, run values (F(61) = 180, F(67) = 214); J(71) in [229, 230]. Corrected, owner, session 48, from the ILP logs: at 61 the lengths 180, 181 are uncoverable, at 67 the lengths 214, 215, at 71 the length 229 is coverable and 230 timed out. The cards write F(61) = 179, F(67) = 213, F(71) in [229, 259] | ILP bisection with CRT certificates | theory_tree a85, b100, b239 |
| record runs per period: 2, 4, 12, 20, 20, 4, 2, 4 at q = 7..31 | exact, full periods | record_frame b1 |
| q = 29: the two record runs start at 200,906,186 and 877,375,978 = P - 200,906,186 - 41 | exact | record_frame b2 |
| F about 0.17 q ln^2 q; F/(q ln q) = 0.713 at 61, 0.756 at 67 | fit | field_proof_draft 3.b.13; theory_tree c48 |
| F/((q^2 - q)/6) = 0.714, 0.382, 0.423, 0.397, 0.439, 0.403, 0.318, 0.374, 0.396, 0.333, 0.342 at q = 7..43 | measured | gear-recursion 25 |
| no gap 41, 42 at q = 29 and no 56, 57 at q = 31 (the record is isolated by 3) | exact, full periods | gear5_lock 13 |

The largest q with an exact value on a card: 67 (J = 213); at 71 J is in [229, 230]. The card field_proof_draft
3.b.13 lists 160, 179, 213 at q = 59, 61, 67 in one row: all three are run values (corrected, owner, session 48).

### Laws

| law | status | card |
|---|---|---|
| Mirror: every gap length >= 2 occurs an even number of times; the record never occurs exactly once | kernel `Mirror.*` (symmetry group written) | D02.b.3 |
| Gear-5 lock: row 5 strikes its maximum m_5(L) of every maximal struck run; floor(3L/5) columns are left to the other rows | proved in writing; 0 violations on 1.7 million stretches | gear5_lock 1, 3 |
| Sole striker: in a record run every row is the only striker of some column | written proof | docs/proofs 19, L4 |
| Kill spacing of a new row: consecutive kills differ by 0, a = 2u', b = q' - 2u' mod q' | kernel `TwoTeeth.kill_spacing`, `kill_period` | D02.b.2 |
| Merge law: a new gap is a sum of consecutive old gaps with the interior ones in the kill classes | kernel `MergeLaw.interior_gap_mod`, `newgap_le_step` | D02.b.5 |
| Word legality: no two consecutive equal nonzero letters, pads transparent | kernel `WordLegal.legal_iff_noRepeat`, `killable_iff`, `chain_iff_word` | D02.b.5, b.10 |
| Each phase once per lap | kernel `AnchorChain.phase_bijective` | D02.b.5 |
| Attainment identity: F(M + q') = max(F_2(M), max over J >= 3 of Q*_J(M; q')) | written proof; exact at eight steps 11 -> 13 .. 37 -> 41 with J* = 2, 3, 2 and 3, 4, 3, 3, 4, 4 | D02.b.8; old-machine-spectrum 18 |
| Kleene generator: F(M + q') = L (x) K* (x) R (max-plus) | kernel at 11 -> 13 | kleene-generator |
| Saturation: F(M) < 2u_q gives F(M + q) = F_2(M) | written | D02.b.6 |
| Deletion ladder: F_(r+1)(M) <= F(M + any r new gears) | written | D02.b.7 |
| Word length: L(M) <= 2 floor((F(M + q') - 2)/q') + 1 | written | D02.b.11 |
| Small-row caps on the word: bare word <= 5, literal chain <= 6 | kernel `BareAlt.*`, `LiteralCap.*` | D02.b.12, b.13 |
| The small rows cap the word only while F(M)/q' is small; from 53 -> 59 they give no cap | measured | uniform-order-bound e1 |
| Increment at the six steps 11 -> 13 .. 29 -> 31: F(M + q') <= F_2(M) + s_min(q'); FALSE AS STATED at 31 -> 37 | kernel `Increment.*` | D02.b.17 |
| Budget inequality F(M + q') <= F(M) + q' | certified at eleven steps (31 -> 37 in the kernel); "never a law" | README b.7; human b.7; D02.c.1 |
| E4c: in a window fully struck by machine q', every interior gap of machine q is at least (q' - 1)/3 | kernel `strike_distance`, `strike_distance_ge` | field_proof_draft 3.b.40 |
| E4d: F(q') <= S_t*(q), t* = ceil((q' - 1)/3); S_t*(q) = 5, 7, 19, 22, 33, 37 against windows 7, 18, 26, 45, 57, 84 | PROVED; measured | field_proof_draft 3.b.41 |
| E4e (thin band): F(19) <= 42, F(23) <= 57, F(29) <= 89 | kernel `thin_band` | field_proof_draft 3.b.15, 3.b.33 |
| E4f: each non-tooth class alone gives F(q') <= q' (F_T(q; q') + 1) | PROVED | field_proof_draft 3.b.20 |
| (U'): every window of (q'^2 - q')/6 columns of machine q holds more than 2 ceil(q'/6) openings, then E4(q') | PROVED implication | field_proof_draft 3.a.19 |
| Fixed separation, free rows: no K <= 10 primes cover (p_(K+1)^2 - 1)/6 consecutive columns; A(K) = 2, 5, 7, 16, 22, 28 | finite certificates | D02.b.20; jacobsthal_check 4 |
| Free two classes per row (not the machine): J <= A072753 = 2, 4, 10, 24, 31, 42, 60, 74, 94, 117 | theorem, exhaustive values | novel README 1175-1191; jacobsthal_check 3, 5 |
| Free two classes: upper p^(4.266 + eps) by citation, explicit p^8.04162; lower (1.349 + o(1)) z log z and 0.01275 z (log z)^3 (lll z)^2/(ll z)^4 | proved | j2-upper-bound 6, 28, 12, 13; layered-erdos-rankin 1 |

### Published bounds (one line each)

- Iwaniec, "On the problem of Jacobsthal", Demonstratio Math. 11 (1978) 225-231: for one class per prime the longest
  struck run is << (k log k)^2, k the number of primes; for the rows up to q that is << q^2 with a constant that is
  not given. Against q^2/6: the same order, one class per row where the machine has two, and no constant.
- Diamond, Halberstam, Richert (the sieve of dimension kappa; Diamond and Halberstam, "A higher-dimensional sieve
  method", 2008): sifting limit beta_2 = 4.266 for two classes per prime, so every interval of q^(4.266 + eps) columns
  holds an opening. Against q^2/6: above it by the factor q^2.27. (Beta sieve 4.83; Selberg's Lambda^2 Lambda^- sieve
  4.516, Franze.)
- Ziller and Morack, arXiv:1706.00317 and 1706.03668 (2017): the paired Jacobsthal function h_2 (two free classes),
  values to p = 73, and the conjecture h_2(n) < p_n^2 - p_n, which is the window statement for free classes.
- Ford, Green, Konyagin, Maynard, Tao (2018): for one class per prime a struck run of length
  >> q log q logloglog q / loglog q exists.
The owner's memory is confirmed on both points: Iwaniec's q^2 is for one class per prime; the dimension-2 limit is
4.266.

## 2. The one-row step (law JL, written before the runs)

Setting. M a two-tooth machine with rows R (primes >= 5) and period P; p' = 6m -+ 1 a prime not in R; M' = M + p'.
Row p' strikes exactly the columns c = +m and c = -m (mod p') (its two teeth; 6m -+ 1 = p'). The short arc is 2m,
the long arc p' - 2m.

JL.
1. Decomposition. Let a < b be consecutive openings of M', and o_1 < ... < o_t (t >= 0) the openings of M inside
   (a, b). Each o_i has p' as its only striker, so o_i = +-m (mod p'); a and b are openings of M off the teeth. The
   struck run (a, b) of M' is therefore t + 1 complete consecutive struck runs of M joined by t strikes of p':
   b - a - 1 = r_0 + ... + r_t + t.
2. Prescribed distances. For 1 <= i < t the old gap o_(i+1) - o_i is 0 (same tooth), +2m (from tooth -m to +m) or
   -2m (from +m to -m) mod p'. So an inner old run has length -1, 2m - 1 or p' - 2m - 1 (mod p'), the two nonzero
   classes alternate along the chain (pads, class 0, change nothing), and an inner run shorter than p' - 1 is exactly
   2m - 1 or p' - 2m - 1 long. The end runs r_0, r_t are free.
3. Which old runs one row joins. Let o_0 < ... < o_(t+1) be consecutive openings of M, t >= 1, whose inner gaps
   follow such a word from a tooth s, and which cannot be extended at either end for that starting tooth
   (corrected, owner, session 48: maximality depends on the starting tooth; the same openings can extend under the
   other tooth). Since gcd(p', P) = 1 the copies o_1 + jP run once through the residues mod p', so exactly one lap
   j puts o_1 on s. In that lap o_1..o_t are struck and o_0, o_(t+1) are off both teeth. So row p' joins, for each
   starting tooth s, exactly the chains of M that are maximal for s, each once per period P p' (a word with no
   nonzero letter can start on either tooth).
4. The record. J(M') + 1 is the largest o_(t+1) - o_0 over the legal chains (t = 0 included: an old gap survives in
   p' - 4 + e laps, e the number of teeth on which both ends would be struck).
Proof. 1: a column of (a, b) open in M is struck in M' by p' alone. 2: the differences of the set {m, -m} mod p'.
3: CRT. 4: from 1 and 3.
Prior record: the parts are kernel-checked on the cards (kill spacing, merge law, word legality, phase bijection),
and 4 is the attainment identity (written proof).

## 3. Pre-registrations

### T1: the owner's runs reproduced
Statement: full-period scan, q = 5..29. Prediction: J = 1, 4, 6, 10, 17, 24, 33, 42; W = 3, 7, 18, 26, 45, 57, 84, 135;
stretch columns 4, 12, 8, 20, 12, 28, 52, 20; record runs per period 2, 2, 4, 12, 20, 20, 4, 2 at q = 5..29 (card
record_frame b1 from q = 7); at q = 29 the starts 200,906,186 and 877,375,978 (card record_frame b2). Refuted by any
difference. Child if refuted: the convention of the differing card.

### T2: anatomy of the record runs, q = 13..29
For each record run: start, residues of the start, every striker of every column, the columns with one striker,
the kills of the newest row q and the old runs of the machine below q that they join.
Predictions.
- Row 5 strikes L - floor(3L/5) columns of each record run: 4, 7, 10, 14, 17 at q = 13..29 (gear-5 lock).
- Every row is the only striker of at least one column of every record run: 0 exceptions (L4).
- Kills by the newest row: 1 at 13; 2 at 17; 1 or 2 at 19; 3 at 23; 2 at 29 (J* - 1 of card old-machine-spectrum 18).
- Inner old runs have length exactly 2m - 1 or q - 2m - 1 (no pad): 0 exceptions.
- A record run of the old machine (full length J of the row below) lies inside the new record run at 13, 17, 19,
  and at neither 23 nor 29 (there the kills and the inner lengths leave end runs summing to 9 and to 22 or 31).
Refuted by any exception or a different kill count. Child if refuted: the run that breaks it, column by column.

### T3: JL against the direct scan, steps 5 -> 7 .. 23 -> 29
Statement: the whole histogram of struck-run lengths of the new machine, predicted from the old machine's gaps by
JL (maximal legal chains, one per starting tooth; unjoined gaps with their lap counts), equals the histogram of the
direct scan of the new period.
Prediction: 0 differences at the seven steps; total count N(q)(q' - 2) each; the record from the chains
F = 5, 7, 11, 18, 25, 34, 43; S_t*(q) = 5, 7, 19, 22, 33, 37 at q' = 7..23 (card field_proof_draft 3.b.41), and at
q' = 29 a value in [43, 134]. Refuted by any difference in a histogram bin. Child if refuted: the first bin and the
chain behind it.

## T1 results (`session47.py`)

| q | period | openings | J(q) | record runs | stretch columns | window columns W(q) | J < W |
|---|---|---|---|---|---|---|---|
| 5 | 5 | 3 | 1 | 2 | 4 | 3 | yes |
| 7 | 35 | 15 | 4 | 2 | 12 | 7 | yes |
| 11 | 385 | 135 | 6 | 4 | 8 | 18 | yes |
| 13 | 5005 | 1485 | 10 | 12 | 20 | 26 | yes |
| 17 | 85,085 | 22,275 | 17 | 20 | 12 | 45 | yes |
| 19 | 1,616,615 | 378,675 | 24 | 20 | 28 | 57 | yes |
| 23 | 37,182,145 | 7,952,175 | 33 | 4 | 52 | 84 | yes |
| 29 | 1,078,282,205 | 214,708,725 | 42 | 2 | 20 | 135 | yes |

- The owner's three rows are reproduced, 0 differences. FW(q) holds at q = 5..29 (MEASURED, 8 machines, full periods).
- Record runs per period 2, 2, 4, 12, 20, 20, 4, 2: the card's counts from q = 7 are reproduced.
- q = 29: the two record runs start at 200,906,186 and 877,375,978 = P - 200,906,186 - 41 (the card's starts).
  Gaps between openings above 34 at q = 29: 35 (442 times), 36 (38), 37 (84), 38 (22), 39 (12), 40 (8), 43 (2); no 41,
  no 42 (the card's isolation).
Scorecard: holds.

## T3 results: JL against the direct scan

| step | m | old openings | histogram bins differing | record gap from the chains | record chains (kills) | most kills in any legal chain | F_2(old) | S_t*(old), run convention | W(q') |
|---|---|---|---|---|---|---|---|---|---|
| 5 -> 7 | 1 | 3 | 0 | 5 | 2 (2 kills) | 2 | 4 | 5 | 7 |
| 7 -> 11 | 2 | 15 | 0 | 7 | 4 (1) | 1 | 7 | 7 | 18 |
| 11 -> 13 | 2 | 135 | 0 | 11 | 12 (1) | 2 | 11 | 19 | 26 |
| 13 -> 17 | 3 | 1485 | 0 | 18 | 20 (2) | 2 | 16 | 22 | 45 |
| 17 -> 19 | 3 | 22,275 | 0 | 25 | 20 (1 and 2) | 2 | 25 | 33 | 57 |
| 19 -> 23 | 4 | 378,675 | 0 | 34 | 4 (3) | 3 | 31 | 37 | 84 |
| 23 -> 29 | 5 | 7,952,175 | 0 | 43 | 2 (2) | 2 | 39 | 59 | 135 |

- The whole histogram of the new machine is reproduced from the old machine's gaps at the seven steps: 0 bins differ
  (the last step: 214,708,725 gaps of the period of 29 predicted from the 7,952,175 gaps of the period of 23).
- The record from the chains is 5, 7, 11, 18, 25, 34, 43 (J + 1), as predicted. No record chain holds a pad at these
  steps (q' <= 29 only; the records hold pads from 59: owner's run B, session 48).
- Legal chains by kills at 23 -> 29: 15,416,706 with one kill, 243,822 with two, none with three. At 19 -> 23:
  733,672 / 11,746 / 62.
- S_t*(q) in the card's run convention is 5, 7, 19, 22, 33, 37 (the card's values) and 59 at 23 -> 29 (new), against
  windows 7, 18, 26, 45, 57, 84, 135.
Scorecard: holds.

## T2 results: anatomy of the record runs (full listing in `s47_anatomy.txt`, 58 runs, every column)

| q | J | record runs (mirror classes) | row 5 strikes | rows that are nowhere the only striker | kills of row q | old runs joined (lengths; [tooth] = a kill) | runs holding a record run of the row below |
|---|---|---|---|---|---|---|---|
| 13 | 10 | 12 (6) | 4 | 0 | 1 | 5 [k] 4 x 6; 4 [k] 5 x 6 | 0 of 12 (J(11) = 6) |
| 17 | 17 | 20 (10) | 7 | 0 | 2 | 4 [-m] 5 [+m] 6 x 6; 6 [-m] 5 [+m] 4 x 6; 4 [+m] 10 [-m] 1 x 4; 1 [+m] 10 [-m] 4 x 4 | 8 of 20 (the inner run 10 = J(13)) |
| 19 | 24 | 20 (10) | 10 | 0 | 1 (8 runs), 2 (12 runs) | 6 [+m] 12 [-m] 4 x 6; 4 [+m] 12 [-m] 6 x 6; 6 [k] 17 x 4; 17 [k] 6 x 4 | 8 of 20 (17 = J(17) extended by one kill and a run of 6) |
| 23 | 33 | 4 (2) | 14 | 0 | 3 | 3 [-m] 7 [+m] 14 [-m] 6 x 2; 6 [+m] 14 [-m] 7 [+m] 3 x 2 | 0 of 4 |
| 29 | 42 | 2 (1) | 17 | 0 | 2 | 9 [-m] 9 [+m] 22 x 1; 22 [-m] 9 [+m] 9 x 1 | 0 of 2 |

- Place in the period. Starts at q = 13: 123, 643, 1098, 1203, 1658, 2178, 2818, 3338, 3793, 3898, 4353, 4873. At
  q = 17: 118, 503, 5643, 6028, 21498, 30846, 32843, 33228, 38368, 38753 and their mirrors. At q = 19: 111, 26046,
  67696, 170036, 203006, 373176, 399111, 440761, 466941, 776586 and their mirrors. At q = 23: 12,694,429, 18,165,209,
  19,016,904, 24,487,684. At q = 29: 200,906,186, 877,375,978. The residues of every start are in the listing.
- One record run of q = 19 is the columns 111..134: the numbers 665..805, the stretch between the twins (659, 661) and
  (809, 811). The runs at 118 (q = 17) and 123 (q = 13) lie inside it.
- Row 5 strikes L - floor(3L/5) columns of every record run (4, 7, 10, 14, 17): 0 exceptions on the 58 runs.
- Every row is the only striker of at least one column of every record run: 0 exceptions (58 runs, 312 row-run cells).
- Kills of the newest row: 1, 2, 1 or 2, 3, 2, as predicted; every inner old run is exactly 2m - 1 or q - 2m - 1 long
  (3 or 8; 5 or 10; 5 or 12; 7 or 14; 9 or 18): 0 exceptions. This holds to q = 29 only (session 48, run B).
- "A record run of the old machine lies inside the new record run at 13" is FALSE AS STATED: at q = 13 the 12 record
  runs join old runs of 5 and 4 (J(11) = 6). It lies inside at 17 (8 of 20 runs) and 19 (8 of 20), and at neither 23
  nor 29, as predicted.
Scorecard: four predictions hold; the old-record prediction is refuted at 13.

The record run of q = 29 at s = 200,906,186 (29 of its 42 columns have one striker; row 29 strikes offsets 9, 19 and
38, the first two as the only striker):

| offset | members | strikers (L: divides 6c - 1, U: divides 6c + 1) | strikers |
|---|---|---|---|
| 0 | 1205437115, 1205437117 | 5L | one |
| 1 | 1205437121, 1205437123 | 7L 11U 19L |  |
| 2 | 1205437127, 1205437129 | 13U | one |
| 3 | 1205437133, 1205437135 | 5U 7U |  |
| 4 | 1205437139, 1205437141 | 17L | one |
| 5 | 1205437145, 1205437147 | 5L 11L |  |
| 6 | 1205437151, 1205437153 | 23U | one |
| 7 | 1205437157, 1205437159 | 19U | one |
| 8 | 1205437163, 1205437165 | 5U 7L |  |
| 9 | 1205437169, 1205437171 | 29U | one |
| 10 | 1205437175, 1205437177 | 5L 7U |  |
| 11 | 1205437181, 1205437183 | 13L | one |
| 12 | 1205437187, 1205437189 | 11U | one |
| 13 | 1205437193, 1205437195 | 5U | one |
| 14 | 1205437199, 1205437201 | 23L | one |
| 15 | 1205437205, 1205437207 | 5L 7L 13U 17U |  |
| 16 | 1205437211, 1205437213 | 11L | one |
| 17 | 1205437217, 1205437219 | 7U | one |
| 18 | 1205437223, 1205437225 | 5U | one |
| 19 | 1205437229, 1205437231 | 29L | one |
| 20 | 1205437235, 1205437237 | 5L 19L |  |
| 21 | 1205437241, 1205437243 | 17L | one |
| 22 | 1205437247, 1205437249 | 7L | one |
| 23 | 1205437253, 1205437255 | 5U 11U |  |
| 24 | 1205437259, 1205437261 | 7U 13L |  |
| 25 | 1205437265, 1205437267 | 5L | one |
| 26 | 1205437271, 1205437273 | 19U | one |
| 27 | 1205437277, 1205437279 | 11L | one |
| 28 | 1205437283, 1205437285 | 5U 13U |  |
| 29 | 1205437289, 1205437291 | 7L 23U |  |
| 30 | 1205437295, 1205437297 | 5L | one |
| 31 | 1205437301, 1205437303 | 7U | one |
| 32 | 1205437307, 1205437309 | 17U | one |
| 33 | 1205437313, 1205437315 | 5U | one |
| 34 | 1205437319, 1205437321 | 11U | one |
| 35 | 1205437325, 1205437327 | 5L | one |
| 36 | 1205437331, 1205437333 | 7L | one |
| 37 | 1205437337, 1205437339 | 13L 23L |  |
| 38 | 1205437343, 1205437345 | 5U 7U 11L 17L 29U |  |
| 39 | 1205437349, 1205437351 | 19L | one |
| 40 | 1205437355, 1205437357 | 5L | one |
| 41 | 1205437361, 1205437363 | 13U | one |

## 4. The one-row step and the open statement

JL (PROVED; section 2). Row p' joins exactly the maximal chains of complete consecutive old runs whose separating
openings all lie on its two teeth +-m (mod p'). Inner runs are 2m - 1 or p' - 2m - 1 long (mod p'), the two
alternating, pads (-1 mod p') transparent; the end runs are free; each chain is joined once per period for each
starting tooth for which it is maximal. Checked: the whole histogram at seven steps, 0 bins differing; the 58 record runs, 0
exceptions.

FW from JL. FW(5) holds (1 < 3). For consecutive primes q < q' = 6m -+ 1, by JL part 4:
FW(q') holds iff LC(q): in the machine with rows 5..q every chain of consecutive openings
o_0 < o_1 < ... < o_(t+1) (t >= 0) with o_1, ..., o_t on the teeth +-m (mod q') has o_(t+1) - o_0 <= W(q').
So FW for every q is LC for every q. LC is a statement about the old machine: it says the machine with rows 5..q
nowhere leaves open exactly the comb of the next row (its tooth positions, possibly thinned by pads) along a stretch
longer than the next window.

OPEN, the line's exact statement: LC(q) for every prime q >= 5.
- MEASURED: LC(q) for q = 5..23 (the chain records 5, 7, 11, 18, 25, 34, 43 against W(q') = 7, 18, 26, 45, 57, 84, 135);
  with the cards' ladder the same inequality holds to q' = 67.
- In hand toward it (cards): the residue-free sufficient form E4d, S_t*(q) < W(q') (PROVED implication; measured
  5, 7, 19, 22, 33, 37, 59); the caps on chains without pads from the rows 5 and 7 (kernel `BareAlt.*`,
  `LiteralCap.*`); no cap from the small rows once pads occur (card uniform-order-bound e1).
- What LC still needs, all of it: a chain's length is (r_0 + 1) + (o_t - o_1) + (r_t + 1). The cards' caps bound the
  teeth of a comb without pads; they do not bound the two free end runs beside it, and FW(q) alone gives only
  r_0 + r_t <= 2 J(q), which is above W(q') - W(q). And they say nothing once a pad occurs, that is a chain through an
  old gap of length 0 mod q' (at least q' long), possible as soon as J(q) + 1 >= q' (from q = 19 on: 25 >= 23,
  34 >= 29). So LC is FW restated on the old machine, with its shape fixed by JL, and no part of it is proved for
  every q.

## Where line S stands

FW(q): MEASURED for q = 5..29 here (full periods), to q = 67 on the cards. FW is lemma E4 of line F (kernel hypothesis
`MaxGapHyp`, implication to the window statement in the kernel). OPEN at LC(q) for every q.

## Next

Next test: the padded chains. For the steps 19 -> 23 and 23 -> 29 (no new machine): the old gaps of length 0 mod q',
the legal chains that pass through one, their kills and totals against W(q'), and for each such chain the old rows
that strike the skipped tooth positions. Prediction to register then: such chains exist at both steps, and the
longest is below the record chain of the step.
