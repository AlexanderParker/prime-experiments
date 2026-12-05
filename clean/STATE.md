# State

Updated: 2026-11-28. Updated by each working session before it ends.

## Current line

**R, the RANGE statement** (the owner's most recent target, 2026-09-21).

- Statement: for every machine q some copy (30j - 1, 30j + 1) in (q, q#] has both legs prime.
- Where it stands: at K, "for every twin node s >= 29 the least twin node t above s exists and
  satisfies t + 2 <= s#". K is equivalent to the range statement at every q. OPEN.
- What is in hand: 21 kernel modules for the range line; the kernel theorem
  nextprime(X)^2 < X# for every X >= 7; Lemmas 1-28 and N1-N28; the lemma chain around a twin
  node (missed copies, mirror pairs, shelves, lifts, tracks).
- Next test, first session:
  1. Read the cards `research__proof__range_proof.md`,
     `research__proof__range_generality_ledger.md`, `research__proof__range_line_map.md` and the
     range part of `research__proof__theory_tree.md`.
  2. Write into `TREE.md` under R the chain of proved implications that ends at K, and every
     implication whose converse is recorded as not yet proved.
  3. Take the first implication with no proof, state it for every twin node in the machine's
     words, pre-register a prediction and the next child, and test it exactly.

## Other open lines

Listed in `TREE.md`: W (window), S (survival), T (walk's termination), P (primorial flip),
F (field proof draft, lemma E4), M (self-similar map), X (existence without position),
V (blind offset), U (tools tally). The owner chooses the line; with no instruction, stay on the
current one.

## Session notes

(Each session adds a dated line here: what was tested, the result with numbers, where the line
now stands, the next test.)

- 2026-11-21, session 1. Chain to K written in `work/R1/chain.md`; K is the first unproved
  step, OPEN. Tested GC_q (a gear p with p <= q < 6p - 1 has its column (6p - 1, 6p + 1)
  open): MEASURED for every prime q in [7, 10^8], 0 exceptions. Proved law C1 (mutual strikes
  between gear columns are exactly (5, 29), (5, 31), (7, 41), (7, 43), (11, 13)) for every
  machine size; kernel module `GearColumnMutual` (registered in lakefile, not a default
  target). Line stands at K, OPEN. Next test: R.1.2 in `TREE.md`, the strikers of the gear
  columns in (q/6, q].
- 2026-11-21, session 2. Worked the gear column in depth (owner's steps 1-3). Laws C2 (three
  teeth 0, +-c_h) and C3 (window law) PROVED, kernel module `GearColumnThree` (in lakefile,
  not a default target). Three-tooth machine: period Q#, 2 prod_{5<=h<=Q}(h - 3) openings,
  mirror about 0, origin struck by every row (`work/R1/three_tooth.md`). GC_q is a window
  statement of that machine for every prime q >= 211. GC_q OPEN, K OPEN. Next test: R.1.5,
  one striker row at a time, then pairs; then R.1.6, the shrinking factor.
- 2026-11-21, session 3. Thresholds corrected (rows clear of the window from q = 185, first prime
  191; one-way by size from q = 7553, kernel). Law C4 PROVED (q >= 185, kernel
  `GearColumnRun.gc_fails_iff_struck_run`): GC_q fails exactly when the window lies inside one
  struck run of the three-tooth machine with rows up to isqrt(6q + 1). Law C5 PROVED (one row
  alone: longest struck run 3 for rows 5, 7, 1 for every other row). Period, mirror, opening
  count put in the kernel. GC_q OPEN, K OPEN. Next test: R.2.2, pairs of rows: the longest
  struck run over the period hk and the alignment of the six teeth that gives it.
- 2026-11-21, session 4. Least period PROVED, kernel. Law C6 (stretch law) PROVED for every row
  h >= 7, kernel: a new strike of row h in its stretch is 6p -+ 1 = h m with m prime,
  h < m, h m < h'^2; 44 such strikes for rows to 30,000. Law C7 (map between scales) PROVED,
  kernel: stretch(h) is the segment of the machine with rows below h, minus N_h; h = 23 worked.
  Law C8 (pairs of rows) PROVED for every pair: longest struck run 2 for rows >= 17, larger only
  with 5, 7, 11, 13, 23. GC_q OPEN, K OPEN. Next test: R.2.3, triples of rows, after the pair
  rule; then the carry-over of the two-tooth run laws and the size table.
- 2026-11-21, session 5. Law C9 (generator: row h strikes x and x + d for some x exactly when
  h | (6d-2)..(6d+2)) PROVED by argument, exact for rows to 500 and d to 600; run law (a row with
  6L < h + 4 strikes a run of length L at most once); the GC window is in the dense regime at
  every q. Stretches: GC_q written exactly in stretches (0 mismatches, q 185..10^5); length law C10
  PROVED by argument; 33 empty stretches to row 5000 (last 3467); the 29-31-37 run is the
  137 -> 283 gap. Carry-over: gear-5 lock holds (four cases; runs only L = 0, 3, 4 mod 5; slot
  29|31 gone); holder law holds verbatim. Kernel: `GearColumnGen.lean` written (generator, run
  law, length law, residue form, pair classes with 5, 7, 11, 13) but its compile was stopped by
  the system for low memory; none of it is kernel-checked yet. Next: compile it (split the two
  exhaustive `decide` lemmas into their own file), then R.4.1 (empty stretches with g = 2).
- 2026-11-22, session 6. Round-5 kernel checked after the split (`GearColumnGenCheck`,
  `GearColumnGen`, `GearColumnPairClasses`, standard axioms): C9, C10, residue form, C8 for
  every class. Law X PROVED (x = 6p + 1: every row k >= 5 strikes exactly x = 0, 1, 2 mod k); C2..C10 restated in x. Law I PROVED (offsets no row reaches: a = -6i
  starts three consecutive non-squares-or-zero; lists for rows 5..47; B = 7: 5 mod 7, B = 11:
  54 mod 77, B = 13: 285, 439 mod 1001). Free islands: none in an empty stretch; B = 7 share
  rises to 0.899 by rows 4000..5000. Law R PROVED (GC_q fails only if every stretch in the
  window is empty) with F(q) >= 4 for every q >= 185; census to row 30,000: 34 empty
  stretches, longest run of consecutive empty stretches 3 (29, 31, 37); GC_q MEASURED for
  every q in [185, 150,110,020], 0 exceptions. Gap-2 empty rows share no class of h^2 mod 7,
  11, 13. GC_q OPEN, K OPEN. The line now stands at R.8.1: no four consecutive prime rows
  h >= 17 all have empty stretches (with R it gives GC_q for every q >= 185). Next test: the
  strikers of the open positions (under rows 2, 3, 5) of the stretches next to the runs
  [29, 31, 37], [17, 19], [227, 229]. Kernel for X, I, R written (`GearColumnX.lean`,
  `GearColumnXCheck.lean`), not yet checked: the compile was stopped by the system for low
  memory; restart only on the owner's word.
- 2026-11-22, session 7. The restarted compile of `GearColumnXCheck` was stopped again by the
  system for low memory; `GearColumnX` was not started. X, I, R remain not kernel-checked;
  restart only on the owner's word. Dirichlet 1837 and Schoenfeld 1976 are marked on the tree
  as published steps. R.8.1.1 (anatomy of the empty runs): closing rule in x exact on 158
  positions; every one of the 34 empty stretches to row 30,000 rests on load-bearing closures
  (a frame-open position struck by exactly one row 11..h), five on a single one (17, 101, 107,
  149, 227); the survivors of the stretches after the runs (103, 107, 137; 283; 9067, 9203,
  9277, 9413, 9433) share no residue of x mod 7, 11, 13. R.8.1.2 (frame of rows 2, 3, 5, 7):
  16 open classes per 210, gap word 5, 13, 9, 5, 13, 5, 29, 3, 29, 5, 13, 5, 9, 13, 5, 33; the
  frame word of every stretch is the window at r = ((h^2 mod 1260) - 1)/6, one of 18 starts,
  PROVED (law C11), 0 mismatches to row 30,000; as a function of h^2 mod 210 alone FALSE AS
  STATED (h = 11, 59). Run of four at 17: 8 frame-open positions, rows 11, 13, 19, 23 close
  five, 103, 107, 137 have no possible striker. Line stands at R.8.1 (no four consecutive
  empty stretches), OPEN. Next test: R.8.1.3, the load-bearing rows across a run (shared rows
  between neighbouring stretches, at which d, against C9).
- 2026-11-24. Kernel for X, I, R checked on the owner's word, one file at a time:
  `GearColumnXCheck` (513 s) then `GearColumnX` (137 s), clean; axioms: `island_lists`,
  `island_B11`, `island_B13` none; `gc_fail_stretch_empty` propext, Quot.sound; the rest
  propext, Classical.choice, Quot.sound; no sorry. The session-7 notes above that X, I, R are
  not kernel-checked are superseded. Line still at R.8.1, next test R.8.1.3.
- 2026-11-24, session 8 (R.8.1.3). Corrections to session 7: six empty stretches rest on a
  single load-bearing closure (17, 29, 101, 107, 149, 227); the survivor sets after the runs
  have no common residue of x mod 7 or 13, and exactly the residue 5 mod 11 in common. Law M
  PROVED: at a load-bearing closure by row k in stretch h, the two other members are prime and
  the struck one is k^(a+1) q^b (b <= 1, q prime >= h'); 236 closures, m prime in 232, k^2
  divides in 4. Neighbouring stretches of the three runs share one load-bearing row (11, 31 to
  37, d = 70, 114, C9 teeth 0 -> 2). Covering condition for four consecutive empty stretches
  written in x = h^2 + 6j and worked at h = 17, 19, 29 (8, 12, 13 frame-open offsets; fewest
  possible strikers 2; none with one). Line stands at R.8.1, OPEN. Next test: R.8.1.4, count the
  residue vectors satisfying the covering condition at h = 17, 19, 29 with the gaps fixed.
- 2026-11-24, session 9. Kernel: `GearColumnM.lean` (law M: `law_M_members`; covering
  condition: `covering`) written in `C:/dev/primes/proofs`, target in the lakefile; two compiles
  failed at one case split in `covering_position` (fixed in the file), the third was stopped by
  the system for low memory (about 1 GB available). Not kernel-checked; restart only on the
  owner's word, alone. R.8.1.4 (restated: a covering count speaks for one h only): covering
  vectors 232 (h = 17), 2157 (19), 691,714 (29), listed in `work/R1/s9_cover_*.txt`; no prime
  realises any of them at the same stretch lengths (the lengths pin h). R.8.1.5: law W30, the
  open set of the first 30 offsets after h^2 under rows 2..23 is an exact product over rows,
  PROVED, 0 mismatches over 427,680 classes; |U| at most 3. Line stands at R.8.1, OPEN. Next
  test: R.8.1.6, demand (frame-open offsets left by rows 2..23 over four stretches) against
  supply (strikes the rows above 23 can place).
- 2026-11-24, kernel check of `GearColumnM.lean`: compiled alone with one thread
  (`lake env lean --threads=1`, 530 s, exit 0, no errors). `law_M_members` (law M) and
  `covering` (the covering condition), with `law_M_unstruck`, `law_M_struck`, `dvd_iff_mod_x`,
  `covering_position`, depend on [propext, Classical.choice, Quot.sound]. Law M is PROVED with
  kernel name. The olean for `GearColumnM` was not written (the check ran on a copy with
  `#print axioms` appended); two `lake build` runs were stopped by the system for low memory.
  Line at R.8.1, next test R.8.1.6.
- 2026-11-25, session 10 (`work/R1/session10.md`). Phase law PH PROVED. Owner's pinned T1
  (0, 0, 7 at 17, 19, 29) confirmed; rows above h/2 pinned: no covering at 17, 19, 23, 31, 37,
  one at 29. Cores: {103}, {107}, {137} at 17 and 19; ten pairs at 23; {313} at 31; five-sets
  at 37. A covering choice of rows 11..h/2 exists at every prime h in [41, 397]; closing rule
  exact; survival is a property of x = 6p + 1 alone. R.8.1.6 dropped. Line at R.8.1; next test
  R.8.1.8: with rows k > h/3 pinned (h mod k = h - 2k on level 2), the h in [41, 400] with no
  covering choice of rows 11..h/3, and the cores.
- 2026-11-25, session 11 (`work/R1/session11.md`). Level ladder R.8.1.8: H(1) = 23, H(2) = 37,
  H(3) = 79, H(4) = 139. Robust openings R.8.1.9: law IS PROVED (island classes fixed in j);
  robust for K = 11 at 42 of 66 h in [41, 397], K = 13 at 17, K = 17 at 1, none at 19, 23; no K
  forced at every h. Line at R.8.1; next test R.8.1.10: the K = 13 robust positions at j = 285,
  439 (mod 1001) against the other island offsets for h in [41, 2000], with the closing row at
  each h where j = 285 is struck.
- 2026-11-25, session 12 (`work/R1/session12.md`). Island family F_K(h) over the run-of-four
  union (law I's classes, B = 13, 17, 19), h in [41, 2000]. Law RF PROVED (rows 2, 3, 5 on offsets;
  residual 8 classes mod 30,030 per class of h^2 mod 9, h^2 mod 5). Smallest fully struck h 41, 503,
  1109. Record: the session 11 clue is law I acting on open positions; entry IS withdrawn (= law I).
  Line at R.8.1; next test R.8.1.11: residual members against the rows above 13, per member the
  rows that can reach it and those that do.
- 2026-11-25, session 13 (`work/R1/session13.md`). R.8.1.12: for fixed j, open at h exactly when
  h avoids the striker classes of every row <= r(j) (0 mismatches, h <= 20,000; H_285 44 h, H_439
  16, H_2287 15, H_4443 28). j_min(h) exists at every prime h in [17, 20,000]; largest j_min/J
  0.851 at h = 29. Closest approaches share a short union and, for the top seven with h >= 43,
  the first 30 offsets closed by rows 11..23. Line at R.8.1; next test R.8.1.13: for T = 30, 60,
  120, the h with j_min(h) >= T and the rows that closed the first T offsets.
- 2026-11-25, session 14 (`work/R1/session14.md`). R.8.1.13: rows 11..23 close the first 30 offsets at
  0.461 of the h with j_min >= 30; the rest by middle rows (91%) and band rows (9%); band rows within
  sqrt(k - 6T) of h silent on the window. R.8.1.14: law SL, the start does not set the first opening
  (four starts, same distribution, 0 empty segments). Line at R.8.1; next test R.8.1.15: the worst
  start's first-open offset by CRT for rows up to R = 23..43 against J of the run with h4 = R.
- 2026-11-25, session 15 (`work/R1/session15.md`). Session 14 corrected (true gear columns). R.8.1.15
  settled: R.8.1 says the phase vector of h^2 stays out of the covering set C(h). R.8.1.16: margin d(h)
  exact for h in [17, 400], 1 to 6 (d = 1 last at 269), near |O|/3; rho <= d <= rho_free PROVED and
  d within one of rho_free at 71 of 72 h. Line at R.8.1; next test R.8.1.17: d(h) to h = 1000 by the
  sandwich, and whether d >= 2 beyond 269.
- 2026-11-25, session 16 (`work/R1/session16.md`). Margin on rows below h: d' = d at 69 of 71 h.
  Unstick protocol on R.8.1 written; shadow: the covering set read on the integer line, C~(h). Run A1:
  covering integers n <= 20,000 exist at 33 of 72 h and at no h from 271 to 397; their number falls with
  the band-open offsets. Line at R.8.1; next test R.8.1.18: no n in [2, h^2] in C~(h) for h in [271, 400].
- 2026-11-25, session 17 (`work/R1/session17.md`). Shadow refined: the whole machine of one integer.
  Overlap law OV PROVED. The machine of h in h mod k follows the product over rows on the first
  frame-open offsets (|z| <= 1.64, h in [17, 2000]). Line at R.8.1; next test R.8.1.20: the second moment
  of the openings over class vectors, exact through OV, and the covering share bound.
- 2026-11-25, session 18 (`work/R1/session18.md`). Route note recorded: the target is a twin, two teeth
  (rows k >= 5 strike x = 0, 2 mod k). Two-tooth laws X2, I2, C9-2 and the covering condition proved; no
  empty twin stretch to row 30,000. W_q: T(q) = 2 for every prime q in [29, 20,000]; law WL: W_q with T = 2
  is the lander chain, holding to q = 19979^2. New line R.9.1, the lander chain: next test, landers to
  10^6 and the largest log ratio of consecutive landers.
- 2026-11-25, session 19 (`work/R1/session19.md`). Current line R.9.2, S2: every twin stretch holds a twin
  (MEASURED to row 30,000). Law R2 PROVED: the window statement at q needs one of pi(q) - pi(sqrt q) - 1
  stretches nonempty. Law C7-2 PROVED: row h takes at most pi(h'^2/h) - pi(h - 1) open columns of its
  stretch; the rows below h leave more at every h <= 30,000 but 11, 17. Next test R.9.3: that inequality
  to h = 10^5, and the rows below h that close the most columns at the smallest margin.
- 2026-11-25, session 20 (`work/R1/session20.md`). Kernel: R2 and C7-2 in `TwinStretchR2.lean`, compiled alone,
  standard axioms; the chain twins in every (q, q^2] <- S2 is kernel-checked. R.9.3 OPEN: |A(h)| >
  pi(h'^2/h) - pi(h - 1) for every prime h >= 19; smallest margins at h <= 71 (11, 17 at 1.0). Next test: at
  twin rows (bound 2) the fewest phase changes of rows 11..h-1 leaving at most two open columns.
- 2026-11-25, session 21 (`work/R1/session21.md`). Kernel: TwinChain (S2 at the twin rows -> twins above every
  bound), standard axioms. Mirror view of the twin rows proved and exact; law MR, the mirror factor of each row
  by n mod k, matches the mirror pairs (z +0.58). Line at R.9.3 (at twin rows: |A(h)| >= 3).
- 2026-11-25, session 22 (`work/R1/session22.md`). Home-rich twin rows: home rows leave exactly 4n prod(1 - 2/k).
  Primorial flip: F1, F2, FL PROVED; one centre (6 P_s)^2 per s serves every q in [6 P_s + 1, 6 P_s'); the centres
  s = 7..19 hold 4, 14, 91, 1002, 12,338 twins: twins in every (q, q^2], q in [211, 223,092,870]. Current line
  R.9.4: for every prime s >= 7, a twin column in the home period around (6 P_s)^2. Next test: the rows above s on
  the home-open columns of the period, by their classes of i.
- 2026-11-25, session 23 (`work/R1/session23.md`). Kernel: PrimorialFlip (F1, FL, the chain over s), standard
  axioms: one twin per scale in the home period around (6 P_s)^2 gives every window (q, q^2], q >= 211. Strikers
  of the period follow the product rule; phase across scales c_k(s') = s'^2 c_k(s) carries no strike. Line at R.9.4.
  Next test: the twins' neighbours against the C9 distances and the islands of their strikers.
- 2026-11-25, session 24 (`work/R1/session24.md`). Twins' neighbours: N1, N2 PROVED; island rows of the twin carry no
  weight. Partial levels: in (q, q^2] the centres (6 P_r t)^2, r < s, nest and are disjoint within a level; at
  q = 9,699,667 they number 323,219 / 46,174 / 4197 / 322, with twins at 11,231 / 13,119 / 4054 / 322; empty
  centres independent. Line at R.9.4; next test: the strikers of empty level-5 centres and their repetition in t.
- 2026-11-25, session 25 (`work/R1/session25.md`). SD PROVED and kernel-checked with F1; home-open counts corrected
  (2, 14, 130, 1468, 22,221, 378,459). Level-5 empty centres follow the product of the F2 stripes (|z| <= 0.27).
  Line at R.9.4; next test: the columns of each period ranked by their stripe classes under small rows, against
  the twins.
- 2026-11-26, session 26 (`work/R1/session26.md`). Classification of t-independent strikes marked OPEN (R.9.4.1).
  Stripe count nu_k(i) PROVED; the weight orders the twins of the period; at t = 1 each row acts through its
  phase 36 P_s^2 mod k (row 19 at s = 17 strikes no nu = 4 column). Line at R.9.4; next test: the actual phase of
  every row s < k <= 97 at once, and the twins against the rows above 97.
- 2026-11-26, session 27 (`work/R1/session27.md`, `work/R1/skeleton.md`). Skeleton of the kernel chains written.
  Protocol round 2 on R.9.4: X(s) = the residues of (6 P_s)^2 mod the rows s < k <= 6 P_s + 1 cover every home-open
  non-SD column. Y1 (a universal island) FALSE at s = 7..19 (island runs 2..10 rows). Next construction: Y4, the
  levels of the centre, phase (6 P_s - m k)^2.
- 2026-11-26, session 28 (`work/R1/session28.md`). Y2 run: parabola form PB PROVED; band rows remove 77-81% of what
  the middle rows leave at the centres (record 78.4%); what remains is the twins. The s = 19 run was stopped by the
  system for low memory and not restarted. Line at R.9.4; next construction: which j can reach a given column.
- 2026-11-26, session 29 (`work/R1/session29.md`). PB mod m PROVED; the sieve on j is flat against the twins (s = 17
  deciles 0.83..1.18). Near-square law PROVED: above J1 (about 0.185 P) the family is the row field read along j.
  The s = 17 run of T2/T3 was stopped by the system for low memory and not restarted. Line at R.9.4; next
  construction: the small-j bundles (j < J1), the columns no parabola j < J1 reaches.
- 2026-11-26, session 30 (`work/R1/session30.md`). The top rows as a part: DT, TR, M6, AB PROVED; TR built alone equals
  the factor pairs on top rows (0 differences, s = 7..17); no column on adjacent parabolas at s = 7..17. Kernel file
  `C:/dev/primes/proofs/ParabolaBundles.lean` (18 theorems, standard axioms). Line at R.9.4; open in this part: a
  column pattern the top bundles never strike in both members; next construction: AB for every gap k = j - j'.
- 2026-11-26, session 31 (`work/R1/session31.md`). Gap-k law GK PROVED and built from (k, t) alone (0 / 4 / 21 / 283
  columns, 0 differences). LM PROVED: the lower member next to an upper top strike is on parabola j - k iff
  y^2 - M(k, j) is a square, M(k, j) = k(12P + 2j - k) - 2 fixed per parabola; near side empty for j = 2 and
  j = 1, 5 (y = 0 mod 4). Line at R.9.4; open in this part: a condition on (j, d, P) forcing the miss for every s;
  next construction: S_j from the divisors of M(k, j) against the bundle y-set Y_j.
- 2026-11-26, session 32 (`work/R1/session32.md`). Transpose law TL PROVED (kernel `TransposeBundles.lean`), 0
  differences per strike and per band at s = 7..17; for j >= J1 the band is the strike's own t. Band position
  t/sqrt|M| = sqrt((y - y')/(y + y')); the recursion to the top-row miss of (M, M + 2) FALSE AS STATED. Line at
  R.9.4; open in this part as session 31; next construction: the j < J1 bands that serve several columns.
- 2026-11-26, session 33 (`work/R1/session33.md`). Back on the open side. Top-open columns from TR alone: 11, 101,
  1128, 17,436 (0 differences; all twins inside); flat in u. No position-named family top-open at every s (F1, F3,
  F4, F5 refuted at s <= 17); F2 (below SD) closed by row 5 for every s. Line at R.9.4; open in the top part: a
  family top-open for every s; next construction: the SD-offset columns m above SD.
- 2026-11-26, session 34 (`work/M/session34.md`). Parabola line parked at R.9.4 (OPEN; SD-offset columns proposed).
  Line M: the self-similar map PROVED exact on open sets, least prime factors, placement, twins (0 exceptions over
  79,799 turns, Q <= 400); C7-2 and TR carried; not carried: existence over the window ((Q, m) = (5, 4)) and row
  identity ((7, 4)). Next test: the cover of one window of y by the slices K_m(Q) with y_m(Q) = y.
- 2026-11-26, session 35 (`work/M/session35.md`). Line M: RE (reach from y^2/2 up), WK (the walk of one Q), SO (same
  object across rungs: congruent starts mod 6P_y plus absorption) PROVED and checked, 0 exceptions; N3: not carried
  to the next turn unless Q = Q' mod 6P_y (instance (8, 3) / (9, 6)). Next test: tracking walks Q' = Q + 6P_y.
- 2026-11-26, session 36 (`work/M/session36.md`). Lines M and P meet at R.9.4: turn = segment of the periodic
  machine; SO = F1, tracked walks = centres, joining rows = rows (s, y*]. Joining rows built from walk phases (0
  differences); kernel MapWalk.lean (RE, WK, SO). R.9.4 OPEN; next test: first strikes of the home-pattern
  openings at the centre, by row, split by the row's stretch, against the session 28 middle/band split.
- 2026-11-26, session 37 (`work/V/session37.md`). Line M parked at R.9.4. Line V: objects exact (VX, the square
  column correction), dictionary to JR; exact enumeration g = 5..29: the real-shaped family passes structurally
  through g = 17 (universal blind class), by the record route at 19, 23; at 29, 382 of 142,560 real-shaped vectors
  fail. Next construction: the 382 failing vectors of S_29 by their roots against the real roots 29 mod h.
- 2026-11-26, session 38 (`work/V/session38.md`). Line V: no class separates the real vector from the failing ones
  at g = 29; least failing lifts 1423, 5717, 2117 (all above g'^2; at 37 none to 2 x 10^7), MEASURED, no law. The
  real class is the lift R = g of S_g (its pass = S2). Next: long blocked runs of {5..g} against the square columns.
- 2026-11-26, session 39 (`work/unstick3.md`). Line V parked (OPEN at S2; VL MEASURED). Unstick round 3: the three
  lines end at W (a square origin's active rows do not cover its segment). Shadow: the size of the root inside the
  residue world, entering through the top rows' phases (R - k)^2. Next test, pre-registered: SE, the separation
  depth of the real path from the 382 covering paths at g = 29 (predicted at a top gear).
- 2026-11-26, session 40 (`work/V/session40.md`). SE at g = 29: real depth gear 17; control 20.3% of passing vectors at
  least as deep (bar 5%): counting effect, item 3 not run. Next construction: the fiber over the real low prefix
  (phases 1, 1, 5, 9 on 5..13) indexed by the integer roots R', at most 3 covering top combs of 792.
- 2026-11-26, session 41 (`work/V/session41.md`). Transfer automaton over the gears with capacity (CA). g <= 17:
  every state is capacity-safe from gear 7 (CA17). g = 29: the real path is capacity-safe at 17 ({2, 3, 7, 17},
  cap 3) and no covering-path state is safe; for every g the certificate is a low-gear survivor count. Next:
  prefix-closure certificates.
- 2026-11-26, session 42 (`work/Y/session42.md`). Line V parked with the CRT-symmetry brick. Line Y: the machine over
  F_q[t] and the devices of its proofs (Bary-Soroker, Sawin-Shusterman, Burrin-Issac) beside the machine; the first
  device without an integer counterpart is Pellet's formula. Next test, pre-registered: PL, whether the parity of
  the factor count on the window of 11 is a Jacobi symbol of a low-degree polynomial in N.
- 2026-11-27, session 43 (`work/Y/session43.md`). Line Y: PL0 proved; digit-form Pellet tested on rungs 5..13: no
  object is lambda on a window; B = lambda at primes and on carry-free products (CF). Counterpart needs a character of
  a digit polynomial that is multiplicative across carries. Next test: the carry vector of N = MK.
- 2026-11-27, session 44 (`work/Y/session44.md`). Line Y: VF proved (b >= 3), r <= Omega with the content counted;
  h = Omega - r; the carry converse refuted (35 in base 2, 217 in base 6). Digit-read objects certify only
  compositeness; a twin column needs a two-sided certificate. Next: the foreign factorisations.
- 2026-11-27, session 45 (`work/Y/session45.md`). Line Y's map finished: VF proved for b = 2; twin column = cube-root
  sieve (S) plus parity (P); CK, the certificate through the index 6k, two-sided and not a residue (certified = twins
  on k = 2..47), decides a column and produces none; the tower needs h = 0 at every level. OPEN: W in certificate
  form. Next test: fixed-witness certificates as a strike rule in k (predicted first false column k = 184).
- 2026-11-27, session 46 (`work/U/session46.md`). Line Y parked at W in certificate form (owner's fixed-witness run:
  15 false columns to 6k < 10^4, first k = 63, 7 with the cube-root rows). Line U: tally of 13 tools x 5 objects (75
  cells, 34 run); six rows read a non-residue input. T1, bitwise on the digits x the twin stretch, rungs 5..13: CI
  (carry identity), CS proved, 0 exceptions; carry-less twin columns 10, 24, 32, 40 against 15 twins; no bit reading
  separates primes from strikes. OPEN: a non-residue tool giving (P) at both members of a column at every size.
  Next test (proposed): the certificate CK on the home period (12 x H).
- 2026-11-27, session 47 (`work/S/session47.md`). Line U parked. Brick corrected: it is about a named origin, not the
  window. Line S: FW(q) (longest struck run of the rows 5..q below the window columns) on the tree with its proof;
  it is E4 of line F. Owner's table reproduced, q = 5..29 (J = 1, 4, 6, 10, 17, 24, 33, 42); 58 record runs listed;
  JL (one-row step) PROVED, whole histograms reproduced at seven steps, 0 bins differing. OPEN at LC(q): no chain of
  the rows 5..q on the teeth of q' longer than W(q'). Next test: the chains with pads at 19 -> 23 and 23 -> 29.
- 2026-11-27, session 48 (`work/S/session48.md`). Line S at LC. Owner's corrections taken (JL part 3; J(61) = 179,
  J(67) = 213 run values; pad statements to q = 29). Owner's runs A-D recorded; B and C reproduced, 0 differences.
  Unstick round (17 attacks, three ideas). Test T, slide the comb: EL(q), the longest stretch of the machine 5..q
  on any comb of lap n > q is at most F(q) + n: 1086 combs (q <= 23, n <= 29), 0 exceptions, tightest 60 against 61
  at (23, 27, 4); the step breaks at n = q (q = 11, 23) and below. EL PROVED for q <= 13 (forced for n > 2 F(q)).
  Line S stands at LC(q) for every q, OPEN; EL(q) for every q, OPEN. Next test: EL at q = 17, 19, 23 on the laps
  30..2 F(q) (36, 50, 68), with the old words within 3 of the bound and the gaps equal to q in them.
- 2026-11-27, session 49 (`work/S/session49.md`). Line S at the corrected step statement. Wording from here on:
  approach, exception, hit. Owner's runs E-H recorded; run F checked, 0 differences. EL(q) is FALSE AS STATED at
  q = 29 (lap 30, a = 7, 77 against 73). EL'(q): for every lap n > q that shares no prime factor with a row 5..q
  and every a, E_q(a, n) <= F(q) + n: PROVED q <= 13, MEASURED q = 17..29 on every admissible lap to 2 F(q), OPEN
  for every q. Taken apart by the number of hits: slice table 0 exceptions at q = 5..29, slices 5 and up empty.
  PROVED: EX1 (one-row exchange), the lift F_(k+1)(q) <= F_k(q') (both the deletion ladder D02.b.7, not new;
  corrected session 50), the comb action of a row. Line S stands at
  slice 1, OPEN: two adjacent gaps of the machine 5..q, both longer than a lap n > q that shares no prime factor
  with a row, sum to at most F(q) + n; the proof stops at building from such a pair a gap of length
  g_0 + g_1 - n. Test X: the one-row exchange loses at most q at q = 5..23 and is FALSE AS STATED at q = 29 (pair
  35, 20 at hit 219,896,045, loss 32). Next test: the exchange with two rows, full search of phases, on the 985
  stretches of two gaps longer than F of the machines 5..29 (DEP(q): a gap of S - q with at most ceil(S / q)
  moved rows); with the owner's word, the same windows at the stored pair 102, 63 of the machine 5..59.
- 2026-11-28, session 50 (`work/S/session50.md`). Line S at the brick. Owner's corrections taken (the lift and
  EX1 are the deletion ladder D02.b.7; the one-row prediction of session 49 is FALSE AS STATED). Owner's runs
  I-O recorded; J (three stored stretches, from the definition), K (the count per moved row) and N (thresholds
  9, 16, 12, 16, 18; added 4, 8, 24) checked, 0 differences. Unstick round: every approach on record at the
  brick builds a gap by moving rows found by search, or is the lift, which turns the brick into a budget
  statement one step away. Test, slide the teeth: EL' on every two-class machine on the rows 5..q is FALSE AS
  STATED (119 of 4,554 machines; first: rows 5, 7, 11, tooth distances (2, 2, 5), lap 12, 22 against 20), so
  EL' has a third hypothesis, the tooth distance of the old rows; the brick holds on all 4,554 machines
  (largest hole 2, 4, 7, 11, 14, 19 against 6, 8, 12, 16, 18, 23). Line S stands at EL'(q) for every q, OPEN,
  with three hypotheses (lap above every row; lap shares no row; teeth a third of the period apart), and at
  the brick, OPEN: F_2(q) - F(q) <= n_min(q), PROVED to 29, MEASURED to 53 from the cards. Next test: BRICK*
  (the brick on every two-class machine) on all 12,960 machines at q = 19 and on the 550 extensions at q = 23
  of the 50 machines with the largest holes; F and F_2 only.
- 2026-11-28, session 51 (`work/S/session51.md`). Line S moves from the longest run to the count of runs (owner).
  The count form of FW on the tree: N(L) = sum over the gaps of max(0, g - L), FW(q) is N(W(q)) = 0, hazard
  h(L), the open lemma h(L) >= d, the gear recursion, and G(q): N(a + q) <= rho N(a), which is what FW needs.
  Owner's runs A-E recorded; A, B, D, E checked, 0 differences. PROVED for every q: D (product inequality for
  two sets with no shared phase), E (h(L) >= d_up pi_L, rows above 3L + 1), PH0, the need identity, the
  recursion R1, Var X <= q (C_q - d^2). The first lap N(q) <= rho P by the second moment: 7,867 and every prime
  from 7,993 to 10^7 by the exact variance, every q above by the bound; q = 17..29 on the period; 995 primes
  31..7,963 left. Test, the next column after a struck run row by row (q = 7..23, 526 cells): "each row at most
  its share" is FALSE AS STATED (5..13, L = 7, row 7), 28 exceptions, all at rows p <= L; the chain is FALSE AS
  STATED in both orders; jointly 0 exceptions. Line S stands at step 3, OPEN: G(q) for a >= 1 beyond
  a d <= 1 - chi(q); the rows p <= 3L + 1 jointly (NC, the lemma), or BF(kappa), kappa < 3/2. Next test: the
  rows that are needed (n_p, lambda_p, the place of the own columns from the end of the run), LAM(q):
  lambda_p <= 1.6 times the share at the cells with 1,000 runs or more, q = 13..23.
- 2026-11-28, session 52 (`work/S/session52.md`). Line S, owner's direction: one prime first, then the pair.
  Kernel `OnePrimeWalk.lean` (home_open, mirror_open, first_open_prime, walk_lands) re-created and compiled
  alone, standard axioms. Owner's runs B1-B5 checked (differences: the prime 50,891 for 50,877; M1 "at every
  L" FALSE AS STATED in two teeth at rows 5, 7, 11, L = 77, beyond the owner's range L <= q). PROVED for every
  q: C0 (P (1 - d)^W < 1, the lemma gives FW); C1 in one tooth (M1 with a closed form; pairs a multiple of r
  apart at most 1/r); C2 (closure of GF both sides of z = 1, both teeth; GF at L <= 46 one tooth, L <= 10 two
  teeth, every L at rows 5, 7); C3 (the identity for a row with a shared phase; GF follows from IND at every
  top row). Test on C3: one tooth D3 <= 0 at every cell; two teeth positive only at the row 7 on the row 5
  (IND FALSE AS STATED there, exact). Line S stands: the lift of C1 (M1 in two teeth on L <= q) OPEN at the
  combs of two or more rows; one tooth OPEN at C4, PAIR(z) for 0 < z < 1 (the count of the other openings of
  the window around a pair of openings 2r apart), and at IND for every top row; two teeth OPEN at IND for the
  top rows from 11 on. Next test: the classes given the count, CL(r, L, k), one tooth, r = 5..19.
- 2026-11-28, session 53 (`work/S/session53.md`). Line S, one tooth first. Owner's runs A1-A7 checked in
  integers, 0 differences: IND with any row out; the count-by-count form and PAIR(z) FALSE AS STATED; the
  open-against-struck law OS (T_k >= 0), SB, the convex order; the identities; the recursions of T. PROVED for
  every q: B1 (OS gives TS gives GF at every z >= 0; SB gives the exponential form; OS or TS at L = W gives
  FW at every q), B2 (OS through an easy row, an independent row and one period, both teeth; OS at every
  L <= 58 in one tooth and L <= 10 in two teeth for every q; OS at every L on 2..2 to 2..13 and 5, 5..11, 5..13,
  5..17), B3 (the recursion of T through any row at any range). Line S stands at B4, OPEN: the first shared
  range of one tooth (2r < L <= 4r), the term nu_(k+1) = E[N_2; X = k + 1] (windows with k + 1 openings holding a
  pair 2r apart); the statement UB bounds it by T_k, T_(k+1), a_k, a_(k+1) of the machine below. Test, top rows
  7..23: T'_k >= 0 and UB at all 2,392 cells, UB largest 0.8025 at the least count. Two teeth: same term; the
  row 7 on the row 5 is an exception of OS. Next test: the windows at the least count of their length, LC(r),
  r = 7..29 (pairs per window, the pair as the two ends, the bound in closed form), and UB at r = 29.
- 2026-11-28, session 54 (`work/S/session54.md`). Line S, one tooth only. Owner's runs A1-A6 checked, 0
  differences (aligned windows; the merge law to 2..31; the recursion of D; DK and NC at a tilt FALSE AS
  STATED). PROVED for every q: theorem A (on the starts aligned with P_y the count is that of the machine y
  thinned by d_q/d_y; G_q(z) >= G_y(z^(d_q/d_y))); the gate in closed form; the step of rho is the band factor
  of the card anchor_window; lemma K and theorems F, Z (below the top rows N_q(L)/P_q is G_m(1 - d_q/d_m; L) up
  to a factor); the chain as a frame, (I3), the chain identity of the step law; the recursion of D through an
  easy row, an independent row, a period and any row; NC at every L <= 57 for every q. FALSE AS STATED as
  laws for every q, each with 0 exceptions on the machines enumerated: the lemma N(L) <= P (1 - d)^L at every
  L and the step law at every L (every prime q with 231 <= ln q <= 501, L = 1,000,000,001); GF, the convex
  order, TS, OS (q = 7,559 at L = W); SB (q = 8,017); IND for every case and tilt; the three-term statement of
  session 53 at every range; the chain at every length. Test: the gate on the chain at top 49,999, L = W and
  L* = 933,651: 0 of 13,171,277 cells broken at each, least margin 2,910.87 at (r, y) = (3, 2).
  Line S stands at FL, OPEN: N(L) <= P (1 - d)^L on the lengths q <= L <= L*(q), where every row strikes a
  column of every window; the walk uses L*(q) alone; frame: the chain at that length (cells IND(r, z_r, L)).
  Exact terms where the build stops: -E IS + E SH of C3 at the tilt z_r on a row below L/2; for the step law
  mu_(k+1), sigma_(k+1), sigma_(k+2) against D_k, D_(k+1), a_(k+1). Test cases for any argument: the lemma is
  false at (ln q = 340, L = 1,000,000,001); a chain cell is broken at (ln q = 232, r = 12,983, same L);
  q = 49,999 at L = W, z = 0.94; 2..7 at L = 30, k = 7; 2..11 at L = 228, z = 1/20. Next test: the gate on the
  lengths L >= q for every top (FG): tops 101 to 10,000,019, lengths q/100 to L*(q), both windows; then the
  lift of A1 to the twin machine. The least-count windows of session 53 stay their own open node.
- 2026-11-28, session 55 (`work/S/session55.md`). Line S, one tooth, the cut share kappa (LEM(kappa),
  GF(kappa), NC(kappa), EXP(kappa)). Owner's runs checked, 0 differences. PROVED: which classes exceed which
  statement in closed form (B1); Proposition R: no class with L <= y^2 exceeds GF(7/8), EXP(7/8), LEM(7/8), every
  y and q; the cut-share statements FALSE AS STATED for every kappa >= 0.895 (explicit instances: the machine y
  at L = y^2; Z), the limit share e^gamma / 2 = 0.8905; the row step with a cut share and the bound of E SH for
  every row. MEASURED: the grid to 10^9: least rho 0.923669, no class exceeds GF below 0.94157, LEM below
  0.95388; T1: the chain gate at every length q/100 .. L*(q), tops to 10,000,019, 0 broken; T2: 0 cells broken
  at 7/8. FALSE AS STATED: DK(7/8), NC at a tilt with 7/8 (2..11, 2..13), NC at a tilt on 2..17; the chain with
  any cut share from 0.0016 on the grid.
  Line S stands at LEM(7/8) for every q, OPEN; room in rho 0.0155 in the limit. The build stops at the row step
  for rows with 4r < L (every row at the walk's length): the proved bound weights the shared strikes with
  openings of the same class between them by z^(-(mu_r - 2)) and uses up any share by the row 43 to 67 at
  L = W(49,999). Exact term: E_M[sum over c with m_c >= 3 of sum over i (m_c - 1 - i) z^(X-2-i)]. Next test: the
  multi-strike term S(r, L, z) on M = 2..r-, r = 5..29, against its proved factor and the class-law form; then
  tilts above 1 (the node after it), then the lift of theorems A and Z to the twin machine.
- 2026-11-28, session 56 (`work/S/session56.md`). Line S, one tooth, band classes (rows of a band (y1, y2] in
  phase, the rows below and above free). Owner's runs checked, 0 differences. PROVED: theorem A for any set of
  rows in phase; the identity of the fixed columns C = Psi(L, y1) + sum (pi(L/s) - pi(y2)); the two-term bound;
  theorem Z with a band; theorem B: every kappa > 0 is exceeded (GF, EXP at a free length and at L*(q); LEM, NC
  through Z at lengths below q); the conditional step with shared phases. FALSE AS STATED with explicit
  instances: GF(7/8), EXP(7/8) at L*(q) for every machine with 33 <= ln q <= 200; LEM(7/8) for every machine with
  120 <= ln q <= 121 at L = e^46.04; the chain cells at L*(q) from ln q = 425 (row q^0.97). MEASURED: the exact
  covering of the fixed columns of band classes at L >= q at most 0.0931 of the independent covering on 2..13
  to 2..19.
  Line S stands at the lemma at z = 0 on L >= q: N(L) <= P (1 - kappa d)^L for every L >= q, some kappa > 0
  (kappa = 1 at L*(q) is the walk's termination). OPEN. The build stops at the covering deficit of the band
  classes, sum over i of ln((1 - mu_i)/(1 - delta)) against (1 - rho) L d - cost. Next test: that deficit on
  every band class of 2..13 to 2..23 at L from q to the first empty length, split into the forced strikes, the
  rows removed by the earlier strikes and the raised shares; then the lift of theorems A and Z to the twin
  machine. The multi-strike term of session 55 stays its own open node.
- 2026-11-28, session 57 (`work/S/session57.md`). Part 1, one tooth: the covering deficit of every band class on
  2..13 to 2..23 (527 cells): every class obeys the lemma, the need negative at every cell, the shared-class
  part carries most of the deficit; the aligned runs are the gaps 2 p' (fixed columns c +- 1), the longest on
  2..13 to 2..19 but not on 2..23. Part 2, two teeth: PROVED theorem A2_R, lemma K2, theorem Z2, the band
  identity, theorem B in two teeth. FALSE AS STATED for every q: the twin lemma at every L (every machine with
  59.5 <= ln q <= 93.5 at L = 10^9 + 1), the step law, B, GF of session 52, OS at every L. Not decided by the
  classes: G(q), BF(kappa), LAM(q), M1 on L <= q, EL'(q), BRICK*. Standing: C0, OS and GF at L <= 10.
  The twin line stands at N(W(q)) <= P (1 - d)^W(q), which by C0 is FW(q): N(W(q)) = 0. OPEN. The build stops at
  the covering of the fixed columns at L = W, where every row has phases on many of them (two classes a phase).
  Next test: the twin covering on 5..19, 5..23, 5..29 at every L from q to W, exact against independent, split
  into raised shares, rows used up and shared classes; child: a proved bound of the shared-class part.
- 2026-11-29, session 58 (`work/S/session58.md`), the kernel session. PROVED in the kernel (`proofs/LineSK1Machine`
  to `LineSK7EasyRow`, nine files, 147 theorems, each compiled alone with one thread, axioms propext,
  Classical.choice, Quot.sound or fewer): the machine as a finite object and its period, theorem A_R and A2_R,
  D, lemma K and K2 with their tails, theorems F, Z, Z_B, Z2 (with the instance forms), the conditional step B6,
  the band identity in both teeth, (I1), (I2), (I3), C0 for q >= 101 conditional on the two Rosser–Schoenfeld
  bounds, C2 on both sides of z = 1, C3, the recursions of T and D through an easy row. Resting on computed
  counts or published bounds: the instances at large machines, C0 at q <= 97, theorem B, GF at L <= 46 and
  L <= 10, OS at L <= 58, NC at L <= 57 (ledger, section 4 of session 58). The twin line stands at
  N(W(q)) <= P (1 - d)^W(q) (FW by C0). OPEN. Next test: the written sign steps in Lean (OS and DK through an
  easy row, TS gives GF, SB gives the exponential form, D1, E); the open node stays the twin covering on 5..19,
  5..23, 5..29 at every L from q to W.
- 2026-11-29, session 59 (`work/S/session59.md`). PROVED in the kernel (`proofs/LineSK8Signs` to
  `LineSK13Check`, six files, 100 theorems; 247 in the fifteen files of line S, axioms propext,
  Classical.choice, Quot.sound or fewer): OS and DK through an easy row, OS gives SB and TS, TS gives GF, SB
  gives the exponential form, the independent row and one period in generating form, D1, PH0, the need
  identity, E, R1, M1 and PAIR(1) on the pair sums, the recursions of T and D through any row, the gate closed
  forms, Proposition R (b with the prime-count bounds as hypotheses), the chain frame, the two-term bound, the
  four-case count, OS on 2..5 and 2..7 by kernel evaluation. Written only: the coefficient forms of the
  independent row and of one period, the run form of E, the shortfall closed form, C1 in two teeth, the step of
  rho, theorem B. MEASURED: the twin covering of the classes of the rows up to y on 5..19, 5..23, 5..29 below
  the independent one at 51 of 51 cells, carried by the rows used up; every class below the twin lemma (least
  slack 3.68, 4.35, 5.31) and empty before W. The twin line stands at N(W(q)) <= P (1 - d)^W(q) (FW by C0).
  OPEN. Next test: the coefficient forms in Lean; the per-column parts of the class covering (R_i + U_i <= 0,
  SFp_i <= -U_i) and the R1 peel, top row first, on 5..19 to 5..29.
- 2026-11-29, session 60 (`work/S/session60.md`). PROVED in the kernel (`proofs/LineSK14Link` to
  `LineSK18PairSum`, five files, 62 theorems; 309 in the twenty files of line S, axioms propext,
  Classical.choice, Quot.sound or fewer): `osAt_link` (the integer check of OS means OS on the machine; 2..5 and
  2..7 restated), the class reduction F3 (`F3_reduction`, `F3_twin`, `exists_class_above`), GF of the row 5
  alone at every L and z >= 0 (`row_five_base`), the coefficient forms of one period and of independent strikes
  (`period_OS`, `period_DK`, `indep_OS`, `indep_DK`), E in run form with the exact bound p > 3L + 1
  (`E_run_twin`, `sharp_example`), E C(X, 2) = sum (L - j) P(0, j open) (`choose_two_tooth`). Not reached: N(L)
  even, Delta_2, the step of rho, C1 in two teeth. MEASURED on every class of y = 5, 7 on 5..19, 5..23, 5..29
  (gated against the runs count of the period, 0 differences): D_f <= 0 at every L; R_i + U_i <= 0 at 1,536
  columns. FALSE AS STATED: SFp_i <= -U_i; an R1 peel order with every row term >= 0. The twin line stands at
  FW(q): N(W(q)) <= P (1 - d)^W(q), equivalently (F3 with `row_five_base`) D_f(W) <= 0 for the five classes of
  the row 5. OPEN. Next test: the column chain on a class and R_i + U_i <= 0 in Lean; the shared-class part
  summed over the run of fixed columns, on the five classes of the row 5, 5..19 to 5..29 (pre-register first).
- 2026-11-29, session 61 (`work/S/session61.md`). PROVED in the kernel (`proofs/LineSK19Compose` to
  `LineSK23DeltaRho`, five files, 44 theorems; 353 in the 25 files of line S, axioms propext, Classical.choice,
  Quot.sound or fewer): `twin_from_row5` (D_f <= 0 at the five classes of the row 5 gives the twin lemma at L);
  `FW_iff_classes`, `class_left_above`, `FW_classes_C0` (below one start: lemma = every class empty = D_f <= 0 at
  every class, and a class with a start left has D_f > 0); `muU_twin` (R_i + U_i <= 0 at every column of every
  class, by the Harris step); `rest_nonneg` (the rows above 3L + 1 cover at most independently); N(L) even
  (`Nwin_twin_even`); Delta_2 in closed form (`delta_two`); the step of rho (`rho_step`). C1 in two teeth not
  reached. MEASURED on every class of y = 5, 7 on 5..19, 5..23, 5..29 (gated against N(L), 0 differences): the
  prefix slack s_f(i) >= 0, spent at columns 5 apart along a class of the row 5 (the row 7, h = 5), least after
  the first spending 0.81 delta^2; every drop at y = 5 covered by the gains of the columns linked by a class or a
  phase (T1h, 57 drops, 0 exceptions). FALSE AS STATED: the drops covered by the shared residue classes alone
  (T1; 5..19, the phase 0, column 17). The twin line stands at FW(q): N(W(q)) <= P (1 - d)^W(q), equivalently
  every class of the row 5 empty at W. OPEN. Next test: T3h (each gain paid once to the drops linked to it by a
  class or a phase) row by row on the five classes of the row 5, L from q to W, 5..19 to 5..29 (pre-register
  first); kernel: C1 in two teeth.
- 2026-11-29, session 62 (`work/S/session62.md`). MEASURED: T3h (each gain paid once, forward, to the drops
  linked to it by a class or a phase) on the five classes of the row 5, 5..19 to 5..29, every L to W: 57 drops,
  0 exceptions; every payment a phase link (the row 7 at distance 5; the rows 11 and 13 at distance 4 for the
  phase 2, column 10; the row 29 on 5..29). PROVED in the kernel (`proofs/LineSK24Link`, 7 theorems; 360 in 26
  files): `no_link_no_drop` (a drop needs a link), `t3h_prefix`, and the factor 2 (`FW_of_lt_two`, `Nwin_anti`,
  `FW_two`, `FW_iff_classes_two`, `lt_two_of_rate`). FALSE AS STATED: T3h for every machine (it would give the
  twin lemma at every L; refuted on 59.5 <= ln q <= 93.5 at L = 10^9 + 1 by session 57 with
  `exists_class_above`), so L >= q enters through payments that are not only forward. C1 in two teeth not reached
  (the comb term of g = 35 is positive at L = 5). The twin line stands at FW(q), needed at one L <= W with
  P (1 - d)^L < 2 (51, 70, 91 on 5..19, 5..23, 5..29). OPEN. Next test: build a machine family where a class of
  the row 5 has a negative prefix, at a size the enumeration reaches, and test T3h-W at L >= q (payments both ways
  inside the window) against T3h, pre-registered; kernel: C1 in two teeth.
- 2026-11-29, session 63 (`work/S/session63.md`). PROVED in the kernel (`proofs/LineSK25Order`, 4 theorems; 364 in
  27 files): `chainProd_order` (the class covering does not depend on the order of the chain; H1, first part).
  MEASURED: negative windows of a row-5 class need the row 7 (587 sets searched, 225 with a negative window, all
  with the row 7); on eleven test sets an order with every prefix >= 0 exists exactly where the window is >= 0,
  the greedy order finds it and T3h holds in it (176 of 176). FALSE AS STATED: every fixed order rule; T3h-W as
  T3h for some order (F = {7, 11, 13}, class 3, L = 5). H2 held on a weak test (3 of 14,900 windows with every free
  row p <= L). C1 in two teeth not reached. The twin line stands at FW(q), needed at one L <= W with
  P (1 - d)^L < 2. OPEN. Next test: T3h in the greedy order on the five classes of the row 5, 5..19 to 5..29,
  every L (pre-register first); H2 on a family reaching L >= max F; kernel: C1 in two teeth.
- 2026-11-29, session 64 (`work/S/session64.md`). PROVED in the kernel (`proofs/LineSK26Real`, 5 theorems; 369 in
  28 files): `twin_two_strikes` (at L >= p every phase of the row p strikes two columns of the window),
  `no_rows_above` (at L >= q no row above 3L + 1), `comb_split`. C1 in two teeth stands at the two groups of the
  split by the rows above L, H_1 <= 0 and H_rest <= 0, for every L and every prime q in [L, 3L + 1]: OPEN,
  MEASURED to L = 250; every grouping fixed in L FALSE AS STATED (rows 5, 7). The twin line stands at FW(q),
  needed at one L <= W with P (1 - d)^L < 2. OPEN. The written proof at the real length: steps 1 to 6 kernel
  theorems; the open step 7: Lambda(L) <= G(L) on each of the five classes of the row 5 (the link term of the
  chain at most the R + U gain), MEASURED on 5..19 to 5..29 at every alive L >= q, 0 exceptions; every class
  empty from L = 25, 34, 43. Next test (pre-register first): step 7 in two halves at L >= q, (7a) the loss at a
  linked column against the share of the alive tuples with a row on a linking phase, (7b) the alive tuples at
  the death column; gate: the direct sieve of 5..29; kernel: C1, the group H_rest.
- 2026-11-30, session 65 (`work/S/session65.md`). Gate: the longest struck run of 5..29 is 42 (direct, by the
  Chinese remainder construction). PROVED in the kernel (`proofs/LineSK27Death`, 20 theorems; 389 in 29 files):
  `union_twin` (U1: 1 - mu_k <= (1 - mu^U_k) + beta_k), `death_move`, `strike_has_row`, `twin_rigid`,
  `twin_neighbour_minus`, `twin_neighbour_plus`. The death law: a class with alive tuples at the fixed column c
  survives c iff some alive tuple has a free row on c, a free row with no pin, or a free row with its pins in
  one of its classes and c in the other class of the neighbour phase keeping that class. MEASURED: every alive
  tuple at the death column rigid on 5..23 and 5..29. The twin line stands at FW(q), needed at one L <= W with
  P (1 - d)^L < 2. OPEN. The open step: R(q) <= L2(q) - 1 (R = 24, 33, 42 against 51, 70, 91), through a bound
  on the run of a rigid tuple. Next test (pre-register first): the rigid point of each tuple alive at the death
  on 5..19 to 5..29, against "rigid from a column at most q on"; kernel: the death law assembled over tuples
  (a rigid alive tuple has no alive one-row neighbour) and the persistence of pins as E grows.
- 2026-11-30, session 66 (`work/S/session66.md`). PROVED in the kernel (`proofs/LineSK28Rigid`, 21 theorems; 410
  in 30 files): `death_iff`, `death_iff_pins` (the death law over tuples: the class dies at c iff no valid alive
  tuple has a one-row move onto c keeping E struck, iff every such move misses a pin); `alive_mono`,
  `pin_persist`, `rigid_persist`; `twin_hit_pins`, `rigid_phase_unique`, `rigid_isolated`, `rigid_run` (a rigid
  tuple whose pins are P ends its run at the first fixed column congruent to no pin of P modulo its row);
  `union_twin_old` (U1 with K20's old marking, no hypothesis beyond the rows). MEASURED on 5..19, 5..23, 5..29:
  rigidity comes 2 to 7 columns before c*; the pins are 83 to 92 per cent of E. FALSE AS STATED: rigid from a
  column at most q (0 of 16); placement in first-pin order (exceptions only at columns struck by two or more
  unplaced rows). The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN. The open step:
  R(q) <= L2(q) - 1 (24, 33, 42 against 51, 70, 91), in the pins' coordinates the first column congruent to no
  pin at most L2(q). Next test (pre-register first): every tuple alive and rigid at a fixed column r, its run end
  e from `rigid_run`, against "e < r + q"; kernel: the one-class move (a row pinned in one class keeps every pin
  at the neighbour phase) and the placement law at the pin steps.
- 2026-11-30, session 67 (`work/S/session67.md`), side line: the mirror walk on both legs, the walk steps of
  twins. PROVED in the kernel (`proofs/MirrorLegs`, 26 theorems, 0 sorryAx): `leg_walk` (the side e as a
  parameter, one proof for both legs, no factor step: home open, the mirror image 6P + e of the other leg's
  home open on the leg e, the first stop at a column at most P, below (q + 1)^2 a prime above q);
  `lands_iff_prime`; `one_leg_lands` (Bertrand); `both_legs_land_upto` (5 <= q < 788537); `shift_law` (row p
  strikes the right leg at n iff the left leg at n + h_p; the version n - h_p is FALSE AS STATED, row 5,
  column 4); `twin_cell_iff` (twin column iff every row's d_L is outside {0, p - h_p}); `twin_neighbour_five`,
  `quad_class_five`; `back_column_free`, `fore_column_free`. MEASURED on the windows of 5..5 to 5..29 (112
  twins, 104 gaps): equal stops between twins 0.471; alternation 0.226; T1, A1, A2, B1 0 exceptions. The side
  line stands at (e) for every q >= 5: the leg e holds a prime in (q, (q + 1)^2), OPEN on both legs. Next test
  (pre-register first): on every prime q from 5 to 10^6, whether q^2 + q + 1 (below (q + 1)^2, every prime
  factor 3 or on the right leg) has a prime factor above q; kernel alongside: the factor law of x^2 + x + 1
  and the right leg's landing from it. The twin line stands at FW(q) (OPEN); the rigid test of session 66
  (tuples rigid at r, run end against r + q) waits.
- 2026-11-30, session 68 (`work/S/session68.md`), main line. MEASURED on 5..19, 5..23, 5..29, every tuple of every
  class: 3, 28, 60 tuples have a rigid point r0; each ends its run before r0 + q (e - r0 at most 2, 5, 7; at most
  three struck fixed columns after r0; 0 exceptions). PROVED in the kernel (`proofs/LineSK29Move`, 9 theorems;
  LineSAxioms 446 in 32 files with MirrorLegs, 0 sorryAx): `one_class_move`, `one_class_neighbour` (a row pinned in
  one class gives an alive one-row neighbour), `placement_pin_step`, `pins_card` (2m <= |E| for a rigid tuple),
  `dies_ends` (every run ends by c*); `MirrorLegs.leg_walk_lands` under `LegsLand` (KH, prior art Breusch 1932).
  Written: e - r <= c* - f_2m. The rigid line stands at "e - r < q for every q", OPEN; the route through c* stops at
  c*(q) - f_2m(q) < q (0.42, 0.61, 0.69 of q, and c* bounded only through FW). Next test (pre-register first): on
  the 91 rigid tuples, the copies of E_r0 at the fixed columns after r0 in the pins' terms (which rows, which
  classes, within p of r0), and 5..31 by a search over pin covers with "at most three struck fixed columns after
  r" pre-registered. The twin line stands at FW(q) (OPEN).
- 2026-11-30, session 69 (`work/S/session69.md`), main line. After rigidity (91 tuples with a rigid point): T1
  "A <= D" FALSE AS STATED (5..23, class 2, (4, 8, 10, 3, 2, 5): A = 2, D = 1); T2 "A <= R2" MEASURED, 0
  exceptions, mechanism OPEN (the striking rows do not lie in R2: the largest instance, 38 struck by row 17 alone).
  The deaths that are not rigid (every tuple with e >= c* - 2): the one-class neighbour ends at or after e (PROVED,
  0 exceptions in 1828 moves); it passes e only through its new residue and then ends at c*; on 5..29 all 8 such
  tuples are rigid. PROVED in the kernel (`proofs/LineSK30Window`, 3 theorems; LineSAxioms 449 in 33 files, 0
  sorryAx): `rigid_window`, `death_row_pinned`, `twin_phase_on`. Next test (pre-register first): the one-class move
  graph on the tuples with e >= c* - 2 on 5..19, 5..23, 5..29, its components, and "every non-rigid tuple with
  e = c* - 2 is joined by one-class moves to a tuple with e = c*" with its exception count. The twin line stands at
  FW(q) (OPEN).
- 2026-11-30, session 70 (`work/S/session70.md`), main line: the peaks. PROVED in the kernel
  (`proofs/LineSK31Peak`, 7 theorems; LineSAxioms 456 in 34 files, 0 sorryAx): `neighbour_end_ge` (N1),
  `peak_row_pinned`, `peak_card`, `exists_peak_above` (KH, a finite set of fixed columns), `death_peak` (c* is the
  largest peak end). MEASURED, every peak by a cover search from the pins (5529, 41,730, 400,634 on 5..19, 5..23,
  5..29): the least peak end is f_{m+1}, an exact partition, in all 15 classes; at c* the peaks are the tuples
  alive at c*. FALSE AS STATED: P1 (two one-class rows at c*: 5..19, class 0, (3, 2, 5, 6, 7)); M1 (141 and 18
  non-rigid tuples at c* - 2 with no one-class path to c*, all peaks). Next test (pre-register first): the descent
  of the peaks, "every peak at e > f_{m+1} has a one-row neighbour that is a peak with a smaller end", with its
  exception count, from s70_peaks and the cover search. The twin line stands at FW(q) (OPEN).
- 2026-11-30, session 71 (`work/S/session71.md`), main line: the peaks are the object; FW in the class a is "no peak
  ends at a fixed column > L2" (corrected in session 74 from >= L2). PROVED in the kernel (`proofs/LineSK32PeakIff`, 9 theorems; LineSAxioms 465 in 35
  files, 0 sorryAx): `peak_iff` (pins and new residues decide a peak), `both_pinned_passes`, `cstar_pinned` (KH),
  `peak_local_max` (a peak is a local maximum of the run end under one-row moves), `no_descent` (peaks with
  different ends are never one-row neighbours). FALSE AS STATED: D1 (every peak an exception, by `no_descent`), D2,
  Q1. MEASURED: the peaks at c* are near partitions, D = 1 to 4. Next test (pre-register first): the two-row
  neighbours of the peaks on 5..19 and 5..23, "every peak at e > f_{m+1} has a two-row neighbour that is a peak
  with a smaller end", with its exception count and the mechanism of the second row. The twin line stands at FW(q)
  (OPEN).
- 2026-11-30, session 72 (`work/S/session72.md`), main line: a written attempt at "a peak at e has e <= L2(q)" for
  every q, no enumeration. PROVED in the kernel (`proofs/LineSK33Budget`, 6 theorems; LineSAxioms 471 in 36 files,
  0 sorryAx): `block_three`, `fixed_ap_blocks`, `fixed_ap_le` (F1 exact) and `strike_identity` (step 2). Written:
  the bare count ceiling (4 + 6m)/(1 - s) for s(q) < 1, above L2 at q = 19, 23; inclusion-exclusion
  O >= pairs - triples; pair coincidences forced only for p p' <= N/5. The line stands at step 3, the overlap
  bound, OPEN: T3 (for every phase tuple and N = L2(q), no tuple strikes all of E_N; corrected in session 74 from N = L2 - 1) is FW in the class a
  itself. Its content is a fact about three or more rows above sqrt(N) together (count share s_big 0.56 to 0.84
  for q <= 10^6, tending to 2 ln 2). Next test (pre-register first; check only at q = 29, 31): part (ii), "a row p
  above sqrt(N) strikes at most (2/p)|U_z| + 2 columns of the open set U_z of the rows up to sqrt(N), for every
  phasing". Prior art: no known upper bound for two residues per prime reaches L2.
- 2026-12-05, session 73 (`work/S/session73.md`). Part 1, the owner's mirror question: the legs align at the mirror
  after prod (p - 1) steps each, and at prod (p - 2) - 1 columns strictly inside (0, P), symmetric about P/2.
  PROVED in the kernel (`proofs/LineSK34Legs`, 19 theorems; LineSAxioms 490 in 37 files, 0 sorryAx): `leg_swap`,
  `steps_mirror`, `step_diff_palindrome`, `mirror_steps_aligned`, `aligned_inside`, `first_aligned` and
  `steps_first_aligned`. n* is the run end of line S's real tuple, the only tuple symmetric under the turn. The pair
  walk stands at: for every q >= 5, n*(q) <= L2(q) (OPEN; T3 at one tuple). Part 2: (ii) FALSE AS STATED (q = 29,
  a = 0, row 7 phase 0, row 29 phase 22: 5 hits against 4.69). (ii') holds at q = 29 at all 35 phasings, which gives
  T3 at q = 29 by count. It is FALSE AS STATED at q = 31 (a = 4, row 7 phase 3: 49 against 48; it fails at 24 of 35
  phasings, by 0 or 1). Next test: (J), at the 24 phasings of q = 31, whether near-maximal phases of the rows above z
  cover U; none covering proves T3 at q = 31.
- 2026-12-05, session 74 (`work/S/session74.md`). Target corrected: FW is e <= L2 for every tuple; T3 is at N = L2;
  at the real tuple n* <= L2 for every q >= 5 (fixed in session72/73, STATE, TREE). PROVED in the kernel
  (`proofs/LineSK35Descent`, 5 theorems; LineSAxioms 495 in 38 files, 0 sorryAx): `aligned_iff_twin`,
  `descent_aligned` and `first_aligned_le`. Written for every q >= 7: C(q); the descent: if the real machine z, with
  6(t0 + L2(z)) + 1 < (z + 1)^2, has an aligned column in (t0, t0 + L2(z)], then n*(q) <= t0 + L2(z) <= L2(q).
  Every tuple is the real tuple from an origin t, and the overall c* is attained only at aligned origins. The height
  lemma holds. The turn adds nothing on n*. The mirror line stands at: the real machine z_min(q) (about 1.5 sqrt q)
  has an aligned column in (t0, t0 + L2(z_min)] (OPEN; FW at z_min at one tuple). Part 2: T3 at q = 31 (FW(31)): 13
  phasings by (ii'), 22 by exact near-maximal search, 0 covers. FALSE AS STATED: the distance ordering (q = 11,
  t = ±1); the pairwise form (q = 31, a = 0, row 7 phase 3). Next test: (K), the least row sets that force the
  overlap at the 4 phasings of q = 31 with S = |U| + 1.
- 2026-12-05, session 75 (`work/S/session75.md`). Owner's line: one alignment followed as rows are added, with no
  window condition. PROVED in the kernel (`proofs/LineSK36Life`, 8 theorems; LineSAxioms 503 in 39 files, 0
  sorryAx): `blockers` (B1), `blocker_own_or_large` (B5), `struck_eventually` (B6), `unblockable`, `root_iff_twin`
  and `aligned_add_P`. Written: the symmetries of the aligned set are n -> +-n + jP; the B2 carry never reaches its
  own root; aligned iff the left leg is open at n and at -n. An alignment no row can block is a column aligned for
  its own root machine, which is a twin pair. The line stands at: for every q, such a column with 6n - 1 > q (OPEN,
  the twin question). The construction stops at the carry: the rows between q and sqrt(6n + 1) are controlled only
  in the window zone. Next test: a third kind of control, argument first; main line (K) at q = 31.
- 2026-12-05, session 76 (`work/S/session76.md`). The third kind of control: silence by the row's residue class on a
  curve, deciding rows of every size with no modulus. PROVED in the kernel (`proofs/LineSK37Curve`, 13 theorems;
  LineSAxioms 516 in 40 files, 0 sorryAx): T step identities, `step_coprime`, `orbit_coprime`, `linear_live`.
  Written: on X = T^k(3t) row p is live iff p = +-1 mod 3^(k+1) with 3^k classes per leg (every row); the mean of 2
  struck classes per row is fixed; the silent share is at most 1 - 1/d; along an orbit a row strikes one level, by the
  order of u_p. FALSE AS STATED: the T carry decides every row to its root (t = 1, row 53 | 5777). The line stands at
  (C_k): for fixed k, columns t above every bound with T^k(3t) -+ 1 both prime (OPEN). Next test: the u-coordinate
  construction at j = 1, argument first; main line (K) at q = 31.
- 2026-12-05, session 77 (`work/S/session77.md`). The cubic in the u-coordinate. PROVED in the kernel
  (`proofs/LineSK38Cubic`, 8 theorems; LineSAxioms 524 in 41 files, 0 sorryAx): E1 to E4 for every live row.
  Written: E2 is the group of u_p and E3 its square class (two controls); the quadratic layer passes
  (p - 3 - (3/p) - (-3/p))/4 classes; u_p = eta_t mod p with eta_t = (x + sqrt(x^2 - 4))/2, X + 1 = eta^-3 Phi_9(eta);
  the quadratic layer is abelian (residue classes of p read from the column), the cube and odd layers are not; unit
  families D_n(x) are composite unless n = 3^j. At a column: silence, size, band and the quadratic layer decide rows;
  L(t) is left. Columns with L(t) empty are twin pairs (t <= 60: 1, 2, 5). The line stands at their existence above
  every bound (OPEN). Next test: the cube layer of eta_t on L(t), argument first; main line (K) at q = 31.
- 2026-12-05, session 78 (`work/S/session78.md`). The cube layer. PROVED in the kernel (`proofs/LineSK39CubeLayer`, 4
  theorems; LineSAxioms 528 in 42 files, 0 sorryAx): G1 identity, G2 (struck u_p a cube iff 27 | m), disc_cubic,
  reduced_first. Written: G1 for every row; G3, the cube layer is a cubic character chi_t of the form class group of
  discriminant -27(9t^2 - 4), with kernel of index 3, trivial iff x = T(y0) (eta a cube); binary forms read exactly the
  cube and 4th-power layers; the cube layer keeps 5/9 of L(t). FALSE AS STATED: "a row below sqrt(|D|/3) is a reduced
  first coefficient" (t = 6, p = 53). Columns with no row left after the cube layer: 1, 2, 5, 11 (t <= 400). The line
  stands at step 5: a construction of t deciding the classes of the rows to the root (OPEN). Next test: the 4th-power
  layer (discriminant, strike rule, joint rule with the cube); main line (K) at q = 31.
- 2026-12-05, session 79 (`work/S/session79.md`). The 4th-power layer. PROVED in the kernel
  (`proofs/LineSK40FourthLayer`, 4 theorems; LineSAxioms 532 in 43 files, 0 sorryAx): power_layer (2-part at a strike:
  right 1, left -1), D4_unit, quartic_split, norm_two. Written: H2; M_4 is cyclic over F = Q(sqrt(4 - x^2)),
  unramified at odd primes, in the ring class field of conductor 16 (least g of H3 within it at t = 3..10); 4 | m iff
  p splits in F; kinds chi_4 = 1, -1, +-i; at rows with 4 exactly dividing m the layer only names the leg; shares
  55/288 (some leg) and 5/24 (per leg) match the owner's 0.1906 and 0.2071. The binary layers are complete. The line
  stands at step 5: no column construction found that makes them decide every row up to the root (OPEN). Next test:
  the exact 2-adic conductor, then the 8th-power layer; main line (K) at q = 31.
- 2026-12-05, session 80 (`work/S/session80.md`). The legs crossing (released step 1 of 3). PROVED in the kernel
  (`proofs/LineSK41Crossing`, 5 theorems; LineSAxioms 537 in 44 files, 0 sorryAx): pock_order, pock_row,
  prime_of_large_factors, size_left, size_right. Written: J2/J3 for every t: given a witness, every striking row is
  1 mod (x + 1)^2 (left) or +-1 mod (x - 1)^2 (right), above the root (the certificate control); x +- 1, x +- 2 are
  cyclotomic values of eta; a = 3 serves the 2-part at odd t; N prime iff 3^((N-1)/2) = -1 on x + 1 = 4^i; Lucas
  (2, 3) on x - 1 = 2^j; over a twin pair at level k each next-level number needs a single-prime certificate. Session 79
  correction: absolute conductor 2 at t = 6, 10. Stands at: no closed-form witness for general t (OPEN). Next:
  released step 2 (exact 2-adic conductor, 8th-power layer), then step 3 ((K) at q = 31).
- 2026-12-05, session 81 (`work/S/session81.md`). Released step 2: the exact 2-adic conductor and the 8th-power
  layer. PROVED in the kernel (`proofs/LineSK42EighthLayer`, 7 theorems; LineSAxioms 544 in 45 files, 0 sorryAx).
  Written:
  - least f of chi_4 for every t: odd x by x mod 8 (x = 1, 5: 4; 3: 2; 7: 1); x = 0 mod 4: 16; x = 2 mod 4 by side,
    v and c mod 4, with v >= 7 by argument;
  - certificates per local class (`work/S/session81.py`), 0 differences from table A;
  - B and C for every row;
  - the 8th-power layer is cyclic octic over F_8 = Q(sqrt 2, sqrt(-D)), group C8 ⋊ (Z/8)^*;
  - no abelian extension of any quadratic subfield reads it; the ring class group of F_8 over Z[sqrt 2] does;
  - the 2-power tower decides a row iff u_2 != +-1; shares 215/1152 and 55/288; limit 5/27.
  Stands at step 6: construction making every u_2 = +-1 row fail an odd layer (OPEN). Next: released step 3, (K) at
  q = 31.
- 2026-12-05, session 82 (`work/S/session82.md`). Released step 3: (K) at q = 31. PROVED in the kernel
  (`proofs/LineSK43LocalSlack`, 4 theorems; LineSAxioms 548 in 46 files, 0 sorryAx): slack_superadd, crt_once,
  pair_cap, pair_cap4.
  - Measured (`work/S/session82.py`): the 4 phasings with S = |U| + 1 are one configuration (translation by 1 and
    reflection). The least deciding sets are the 6 pairs (11, 13), (11, 17), (11, 23), (11, 31), (13, 31), (23, 31).
    (11, 13) decides by slack alone (2 > delta = 1), and sigma(11, 13) > delta at all 22 phasings with delta >= 0.
  - FALSE AS STATED: session 74's "the exclusion comes from three or more rows together".
  - Every-q statement (K_q, g), OPEN: disjoint groups of size <= g with total forced slack > delta, which needs
    delta < 2(g - 1) r; g = r is (J').
  - Next: (K_q, 2) at q = 37, 41 owner side, argument first.
- 2026-12-05, session 83 (`work/S/session83.md`). PROVED in the kernel (`proofs/LineSK44OddLayers`, 6 theorems;
  LineSAxioms 554 in 47 files, 0 sorryAx): avg_hits, group_cap, D9_unit, D5_unit, l_tower, three_shares.
  - Part 1: the owner's size argument confirmed. (s_big - 1) mean|U| / (2r) ~ 0.77 ln q, so (K_q, g) with a fixed g
    fails for large q at the cut floor(sqrt N). Counterpoint: moving the cut above q^0.607 escapes it (OPEN).
    Session 82's test (as run versus as written) and the (11, 31) choices corrected.
  - Part 2: A, B, C, C' PROVED for every row. The 9th-power layer is cyclic of order 9 over the sextic CM field
    Q(zeta_9)^+(sqrt(-3D)); the 5-layer is cyclic over the quartic CM field F_5; no quadratic field reads either, nor
    any l >= 5 layer. At x = T(3t') the 9th-power layer is the cube layer of t'. The odd towers never name a leg, and
    all towers together leave exactly the strikes. Shares 41/243, 1/6, 2/15, 19/144 against the owner's D.
  - The construction question in full is the twin column statement over the F_n (OPEN).
  - Next: the deciding prime; the cut-moved (K).
- 2026-12-05, session 84 (`work/S/session84.md`). PROVED in the kernel (`proofs/LineSK45Cut`, 4 theorems; LineSAxioms
  558 in 48 files, 0 sorryAx): cut_raise, hits_mono, count_floor, deciding_bound.
  - Part 1: the owner's (a) and (b) confirmed: D(q, z') is non-increasing in the cut, FW(q) iff D(q, q) < 0, and the
    floor |U'| > r'. Exact count delta' = E - (1 - s')|U'|; no decision while s' >= 1, so z_c(q) >= q^0.6065. The
    converging target (Z_theta): z_c(q) <= q^theta, theta in (0.6065, 1), strictly stronger than FW. It splits into
    (Z1) open count and (Z2) excess, OPEN.
  - Part 2: the least deciding prime is the least l | m whose l-part differs from a strike's, <= m/18 (<= m/54 at
    x = T(y0)), with equality on the rows m = 18l passing squares and cube. t = 234 = T(9) has no such rows (9 exactly
    dividing m fails the cube there). The layers do not converge (bounded L leaves ~ C/ln L).
  - Next: (Z2), then (Z1).
- 2026-12-05, session 85 (`work/S/session85.md`). PROVED in the kernel (`proofs/LineSK46Sign`, 8 theorems; LineSAxioms
  566 in 49 files, 0 sorryAx).
  - The sign of a column, on line S:
    - lambda(pN) = -lambda(N);
    - sigma(n) = lambda(p(6n-1)) lambda(p(6n+1)) = lambda(36n^2 - 1);
    - comb signs -lambda(m) lambda(pm +- 2);
    - visible link per row -4/(p+1)^2 (F5 confirmed).
  - On members in (c, c^3): Omega <= 2 and 2T = |U| + sum_U sigma - 2 S2. A twin column in I iff
    mean_U sigma > 2 S2/|U| - 1 (OPEN; about -0.73).
  - The sign recursion closes on M(u, v), uB - vA = 2.
  - Tao 2016 (log scale, all columns) is seeding context; it carries nothing to U.
  - F3's bias as strike rule: FALSE AS STATED at the q = 53 prefix.
  - Next: the margin on U from the depth-1 recursion.
- 2026-12-05, session 86 (`work/S/session86.md`). PROVED in the kernel (`proofs/LineSK47Carry`, 8 theorems; LineSAxioms
  574 in 50 files, 0 sorryAx).
  - The carry above the cut: for every cut c and row p > c, n -> p(6n - 1) maps U_c(I) one to one onto the comb of p in
    the open set of the gap-2p machine, sign kept. A row <= c closes the column (correction to 85, 3.5(c)2).
  - F_c is multiplicative.
  - The statement left is equal to 85's, with margin exactly 2T/|U| (0.8434 at q = 1009).
  - Comb against all-a: they differ by twisted sums at j/p. The comb is atypical at the power cut (FALSE AS STATED at
    q = 101, p = 23).
  - Correction 1 confirmed: the row-exact baseline gives a sign of -0.006 to -0.008 (85's adjudication stands), and
    the twin deficit is the strike rule (factor 0.88).
  - Next: the comb against matched off-comb classes.
- 2026-12-05, session 87 (`work/S/session87.md`). PROVED in the kernel (`proofs/LineSK48Mirror`, 14 theorems;
  LineSAxioms 588 in 51 files, 0 sorryAx). Structural session, no counting rules.
  - The mirror family on one leg: under M_s (t = 3s + 1) a row has one tooth iff it divides t, otherwise two, the
    mirror tooth -t h_r from the own tooth. M_s keeps the leg's open set iff P | t. The centre is an alignment at
    every cut iff s = 0.
  - The carry by p conjugates M_s to t' = p* t for every s and maps alignments one to one onto p's comb. Row p
    replays the leg line from its own column k_p; M_(s_p) is the reflection about the row's own number.
  - Off the comb: the sum kind (6|d| < p, home in it iff p = 1 mod 6) and the difference kind. A_t is the disjoint
    union of carries of primitive parts. The ladder from M_0 to the whole open set is PROVED rung by rung.
  - FALSE AS STATED (own wordings, corrected): the ends of the sum stretch (p = 5, column 0); T_(k_p) carries A_0
    iff p = +-1 mod each row (cut 5, p = 11).
  - The statement left, OPEN, equal to the twin statement: above every q a row p whose turn-conjugate mirror
    (t = 2 - p*) is again a single carry of M_0.
  - Next: the turn-conjugate for one row r: the position of -k_p in row r's replay of the leg line.
- 2026-12-06, session 88 (`work/S/session88.md`). PROVED in the kernel (`proofs/LineSK49Turn`, 28 theorems;
  LineSAxioms 616 in 52 files, 0 sorryAx). Structural session, no counting rules.
  - The turn sends row p's own column into row r's replay iff r | p* - 2, at the tooth m with p* = 2 + r* x(m); onto
    r's own column iff (p, r) is a twin pair.
  - Along r's replay the turn partner of tooth m is struck by r' iff m = a_r' - h_r'/r* (mod r'), never by r. The
    replay read through the turn is the mirror with index 1/r*; for every multiplier v the cofactor pair has the
    index iota(v) (1/v at rows not dividing v, 0 at rows dividing v).
  - Tooth 0: home is aligned about 1/r* at cut c iff no row up to c divides r* - 2; at cut r - 1 iff r* = -r and
    r + 2 is prime.
  - Two replays: link line r* m + r'* m' = D = (r* + r'* - 2)/6, stride (r'*, -r*), offsets the CRT halves of D.
  - The alignments about M_0 at cut c are one to one with the two-sided carries across (c, q] of pairs open at q.
  - FALSE AS STATED: candidate (a) "neither t nor 2t - 1 on a row" (c = 5, t = 10); corrected: no row divides 2t - 1,
    equivalently 2 - iota(t).
  - The statement left, OPEN, equal to the twin statement: above every q a row r whose tooth 0 lies on no link line
    from a row below r.
  - Next: the set T(r') of teeth of one replay that the turn sends to rows.
- 2026-12-06, session 89 (`work/S/session89.md`). PROVED in the kernel (`proofs/LineSK50Walk`, 19 theorems;
  LineSAxioms 635 in 53 files, 0 sorryAx). Structural session, no counting rules.
  - The arrow r -> r' (r' | r* - 2) is the landing of r's own column in r''s replay under the turn. Every row has
    an arrow; every arrow goes down except the arrow from a lower twin p to p + 2; every walk reaches a twin pair;
    the minimal closed sets of rows are exactly the twin pairs.
  - One step is the turn on home's carry orbit (u -> 2 - u, fixed point home) followed by the inverse carry by the
    cofactor multiplier w = (2 - r*)/r'*; the landing tooth is k_w.
  - Reverse step: the rows whose every arrow lies in S correspond one to one to the multipliers u made of S's signed
    rows with |2 - u| prime.
  - Along a walk the unblocked alignments are home and the twin own columns; every other step is a block of tooth 0
    by a smaller row.
  - The statement left, OPEN, equal to the twin statement: minimal closed sets above every Q; a single signed row u
    above Q with 2 - u a single signed row.
  - Next: the carry on a turn pair {u, 2 - u} of home's orbit, for one row s.
- 2026-12-06, session 90 (`work/S/session90.md`). PROVED in the kernel (`proofs/LineSK51Up`, 6 theorems;
  LineSAxioms 641 in 54 files, 0 sorryAx). Structural session, no counting rules.
  - Carry of a turn pair {u, 2 - u} by s: 2 - su = s(2 - u) + 12k_s, k_(su) = k_s + s k_u; rows of s never block;
    a row r blocks iff u = 2/s mod r; an arrow r of u is kept iff r | k_s; common arrows are lost.
  - Along a progression of carries v0 + Mm the rows kept off 2 - uv are exactly the rows of u and the rows of M not
    dividing 2 - u v0 (`progression_rows`).
  - Square step: f = u(3 - 2u)^2 at column 144k^3 - 3k, every row on the pairs at columns k and -2k; never twin.
  - Level step: column n -> 36n^3 - 3n; named exclusions and congruences only; twin images exist (1 -> 33). The level
    image of column 2n is column 2m with m the square image of n.
  - Maps naming a smaller pair's row on every image never yield twin pairs.
  - FALSE AS STATED: 1.3 (u = 1, M = 6, r = 5) and 4.3(c) (column 2, 19 on 1691 walks to (17, 19)).
  - The statement left, OPEN: a witness built from the column for a twin base pair (session 80's crossing).
  - Next: for one row p, the three root classes of T(X) - 1 mod p against the classes of p's arrow rows.

