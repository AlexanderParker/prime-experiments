# State

Updated: 2027-01-01. Updated by each working session before it ends.

## Current line

**S** (worked on the owner's go; records in `work/S/`, latest session 175).

- Statement, the box of `work/S/line_S_construction.md` section 13 (since S172): `deepLine` (K113), for every j a
  twin column y (1 - 6y and 1 + 6y prime) with 3^j | y. No base, no tree, no window; it gives twinUnb (`line_twin`).
  OPEN; its goal test passes (S172: counts to 10^7 at j = 0..6 at 0.96 to 1.00 of the pair estimate). The old box
  `levelFree n` and the chain to deepFree n are kept: each rung has deepLine as its twin content (`deep_iff`), with
  reachHalf n beside the box as the reach question (no twin content, C42).
- What is in hand: the kernel chain `proofs/LineSK1` to `proofs/LineSK114`, audited in
  `proofs/LineSAxioms.lean` (audit output 1471 lines, 0 sorryAx); the construction document with constraints C1 to
  C47. The kernel last moved in session 174 (K114, the cap law CAP); session 175 wrote no kernel file.
- bandOpen v (an aligned column of level v in (F_v^2, F_v^3) off the teeth): stands on kernel laws only (K110). It is
  exactly a twin column of level >= v with both members in the band (`band_open_iff`), and at unboundedly many v it
  gives twinUnb (`band_twin_unb`). bandOpen at unboundedly many v: OPEN, MEASURED at v = 1..5. TT and the band
  certificate: PROVED (K110). ZAL held at v = 1..5 (manager's check), OPEN for every v.
- The producer of bandOpen (S168): no construction on the record supplies depth at a growing level with size
  below F_d^3. Both towers leave the band from level 3 (K111 `band_tower`, `band_twist`). The A_1 cone fits the size
  only at its own level, where the depth sits at level 1.
- The coupling of the two members (S169): one base carries both members of every all-deep column (DTA, from K94,
  K108); own-level depth is primality or a two-prime tooth (OLD, K110); polynomial producers of depth at v have degree
  divisible by 3^v (DGB, written, C37). No new coupling object passes. OLE2 (the complete two-unit solution at 2970 and
  128520): OPEN, test not run.
- Prime member against tooth member (S170): a gear a N + e strikes at the mirror offsets +-a of its own column (K112
  GMS); only the tooth gears G_L strike the aligned band set. The square condition and the certificate through 6y
  separate and decide only; depth and every producer on the record are blind (CLS, C40); the tooth side converges
  (TSC, C41). None passes. ZLO(3), ZLO(4), ZLO(5): COMPUTED, holds (manager); ZLO at every L: OPEN.
- The split of deepFree (S171, K113): deepFree n iff (a) twin columns in the class 0 mod 3^j for every j, and the reach
  half (b'); (a) alone gives twinUnb; bandOpen at unboundedly many v gives (a). The tree's twin content is (a). The side
  tree is the mirror walk of numbers (d -> d +- 2, then divisors); its bound is carried by the fresh partners L/q +- 2;
  no law reads it from the split of L (SL1, SL2 FALSE AS STATED). (b): OPEN, B_3 > t_3 at n = 1, 2, 7,
  B_4(1) >= 89319. ZLO(6): pre-registered, OPEN, an instance at one level (S172 record).
- deepLine on the ray (S172): deepLine at level j is the twin statement on the ray y = 3^j w; each gear p >= 5 strikes it
  at the mirror pair +-(6 * 3^j)^-1 mod p (C44, written). Below q^2 a ray column struck by no gear 5..q is twin
  (`twin_iff_gears`), and the parity, sign margin, teeth and tree drop out. RFW, at unboundedly many j a gear range q
  with the ray machine's longest struck run J_j(q) below the ray window W_j(q): OPEN, pre-registered with T172
  (`session172.md` 5.4), not run. It is the known run-bound route (a run bound below the order of the known bound q^2;
  RFW(0) is FW, line F), not aimed at (S173 record).
- The origin object (S173, C45). On the u-line u = 6y every gear strikes u = +-1 mod p at every level, and level j is
  the sublattice 6 * 3^j Z through the open origin.
  - Each level is the level-0 ray dilated by 3^-j, periodic in j with period L_q = lcm ord_p(9) at a range q
    (K95 `strike_class`).
  - Gear offsets are (1 + m p)/N_j with m = -p^-1 mod N_j; the fold is S75's law on the ray.
  - Seven statements built on it: FOLD and ORUN are deepLine restated; LIFT, HOME and COL fail their goal tests; ORB and
    ORL pass but are excluded (the run-bound route; a required range). None is selected.
  - The shadow is the carry (S75): the gears between a construction's controlled set and the member's square root. On
    the runs from the origin it is seen as single two-prime teeth (8 at range 29, j <= 6).
- The cap (S174, C46, PROVED, K114 `cap`): for M >= 361 and 0 < K < M^2 some gear p with p^2 <= M does not divide K.
  A construction controlling gears as the divisors of one integer below M^2 (lifts, home images, their compositions)
  certifies no column. Left: the residue-avoiding run (the window), the class-controlled member, primality. The goal
  tests of 48-i and 48-ii all fail (`unstick_S.md` 49).
- The class door (S175, C47, PROVED, written; K94 `aligned_three` at the level moduli): if every prime divisor of
  both members is +-1 mod Q (Q >= 5), then Q | u; class control certifies by size only u + 1 < (Q - 1)^2, the window
  at Q. The towers fail (K89 `window_tower`: only 18 and 198); the A_v door gives no route (window twins 6, 8, 14, 26,
  61, 127 at v = 1..6, tension with the generic count from v = 4); no class modulus above N_j is on record. The
  protocol on the three ways selects nothing. The shared shadow is the self-strike field of the level: rows the
  level's own prime members p = N_j a + e, strikes at +-a mod p (C39, C45).
- The converging statement (A_v has a twin window point at unboundedly many v): OPEN, with the goal test of S166
  against it as a generic expectation. Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5 and tends to 0 (WCV, PROVED
  inequality), so from v = 5 on such points need a named structure of O_v. EW (=>) for every v: OPEN, same goal test;
  the tension with the window twin count begins at v = 4 (26 against E_4 = 1.22, S175), and EW (=>) at v = 4 is the
  level that separates "windowFree restated" from "a door with convergent expectation".
  windowFree (K87): OPEN, untouched.
- Next test: the last session note below.

## Line R (the current line until line S was taken up)

**R, the RANGE statement** (the owner's target of 2026-09-21).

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
  the band identity in both teeth, (I1), (I2), (I3), C0 for q >= 101 conditional on the two Rosserâ€“Schoenfeld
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
  t = Â±1); the pairwise form (q = 31, a = 0, row 7 phase 3). Next test: (K), the least row sets that force the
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
  - the 8th-power layer is cyclic octic over F_8 = Q(sqrt 2, sqrt(-D)), group C8 â‹Š (Z/8)^*;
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
- 2026-12-06, session 91 (`work/S/session91.md`). PROVED in the kernel (`proofs/LineSK52Climb`, 8 theorems;
  LineSAxioms 649 in 55 files, 0 sorryAx). Structural session.
  - Step-one law: for a row p of a level image at tooth t of p's comb, L is an arrow iff 12t = -1 (mod L), R iff
    4t = 1 (mod R) (rows of N; swapped for N'); column form k_p = -n (mod L), k_p = n (mod R).
  - Level-k rows have p* = 1 mod 2 * 3^(k+1), own columns on multiples of 3^k.
  - Order law (written, session 76 per column): p meets X's orbit at exactly the level fixed by the order of u_X.
  - Climbs: column 2 at level 1 via 19; column 23 at level 2 via 1621 and via 1301; column 87 none at levels 1, 2, and
    none found at level 3 (rows to 10^9, arrows to 10^7).
  - FALSE AS STATED: climb at level 1 (column 23); climb at level <= 2 (column 87).
  - The statement left, OPEN: the climb statement C in order form, which implies the twin statement.
  - Next: the base classes a twin member serves at length 0, as offsets from its own column.
- 2026-12-06, session 92 (`work/S/session92.md`). PROVED in the kernel (`proofs/LineSK53Stuck`, 11 theorems;
  LineSAxioms 660 in 56 files, 0 sorryAx). Structural session.
  - Every row of a walk ending above R lies above R; rows <= R never climb; R of a twin base is stuck.
  - From a row p > L: an H-walk reaches a twin pair above L iff the H-tree of p is not stopped only at stuck rows.
  - Stuck rows (written): rows above L whose turned own column -k_r lies in K_L, home's carry orbit under rows <= L;
    for level-k rows, the columns of G(L, k) = L-smooth multipliers = 1 mod 2 * 3^(k+1), nested in k.
  - Level-k rows are >= 2 * 3^(k+1) - 1; a prime level number's arrows are its partner's rows.
  - FALSE AS STATED: stuckness decided by the class mod 2 * 3^(k+1) (1459 stuck, 1801 not, same N').
  - The statement left, OPEN: for every twin base some level row's H-tree escapes K_L.
  - Next: the generators and columns of G(L, k) as k grows, against the turned columns of level rows.
- 2026-12-06, session 93 (`work/S/session93.md`). PROVED in the kernel (`proofs/LineSK54Tooth`, 12 theorems;
  LineSAxioms 672 in 57 files, 0 sorryAx). Structural session.
  - G(L, k) is the non-negative part of a lattice of index 3^k (one label congruence; column 1, row 5, generates
    the column group mod 3^k); nested by index 3 per level for every L.
  - FALSE AS STATED: index-3 step per prime; per row the smallest power in G(L, k) is 3^max(0, k - j_q) (53, 107,
    109 below 137 have j_q = 2).
  - Partner tooth law (kernel): a row of N' is an arrow of a row p of N iff it divides the column of p's cofactor;
    F4 (every level number's arrows are its partner's rows) is tooth 0. Both stay at depth 0.
  - Below depth 0: the class mod 3^(k+1) is the turn's fixed point on level rows' arrow words and is carried exactly
    along sole H-arrows, k_q = -(k_p + k_s)/s; it splits at rows with two or more H-arrows.
  - The statement left, OPEN: for every twin base, some level row's H-tree has a branch avoiding K_L.
  - Next: compose the sole-arrow steps along each chain to a stuck row; test whether the stop depth is fixed by the
    co-factor word.
- 2026-12-06, session 94 (`work/S/session94.md`). PROVED in the kernel (`proofs/LineSK55Mirror`, 14 theorems;
  LineSAxioms 686 in 58 files, 0 sorryAx). Structural session, mirror (column) coordinate.
  - Turn keeps 3-depth; carry takes the minimum depth when depths differ; split's shallowest parts come at least
    two at a time; level pair (m_k, -m_k) at depth v3(n) + k; sole step v3(k_q) = v3(k_r + k_s).
  - No key in depth, class or cofactor separates twin ends from stuck ends; the end is the split of the number at
    the turned end column.
  - FALSE AS STATED: the cofactor word fixes the end (word (-5): columns 58 and 5).
  - Landing mirror (kernel): parents landing on the two members of a mirror pair with one cofactor s have
    k_p + k_p' = -2 k_s.
  - The statement left, OPEN: for every base pair some level pair chain lands on a mirror pair of rows (n', -n'),
    n' > n.
  - Next: the mirror start columns of the level-1 landings against the split of the level pair.
- 2026-12-06, session 95 (`work/S/session95.md`). PROVED in the kernel (`proofs/LineSK56Align`, 19 theorems;
  LineSAxioms 705 in 59 files, 0 sorryAx). Structural session, alignment of the two legs.
  - Word end map S y = g x + C and its composition; word-level landing mirror x + x' = -2 g C (K55's landing mirror
    is length 1); the mirror start is always an integer column, x' = x - 2 g S y, and |C| < |S|.
  - Two-word line: starts of walks with words w, w' landing on (y, -y) satisfy g S' x + g' S x'' = -(S' C + S C').
  - Depth-0 alignment law: the partner q of a row of N divides N' iff q divides the column t of the cofactor.
  - MEASURED: same-word mirror start a level row 0 of 147; the 7 aligned pairs are the level pair itself; the legs
    meet only below a prime level number (77 of 77 bases).
  - The statement left, OPEN: for every base, a two-word alignment of a row of N_k and a row of N'_k at a mirror pair
    of rows beyond n.
  - Next: the depth-(1, 0) alignment law as a congruence on (t, s), kernel and reading on the level-1 trees.
- 2026-12-06, session 96 (`work/S/session96.md`). PROVED in the kernel (`proofs/LineSK57Size`, 13 theorems;
  LineSAxioms 718 in 60 files, 0 sorryAx). Structural session, the alignment law at every depth.
  - Word constant E: every walk has p* = E - g S q (q = 1 + 6y, the number at -y), so p* = E mod q.
  - Alignment congruence: q | N' iff q | 2 - E (1 - 6t), at every depth; the empty word gives q | t.
  - E (1 - 6t) = 2 forces t = 0; with no letter 0 (walks have none) it forces the empty word.
    FALSE AS STATED: E = 2 forces the empty word for every word (instance [k, 0]).
  - Size law: (|q| - 2)(|q| - 7) <= 7|N| for a nontrivial alignment; the band L < q < about sqrt(7N) is open at every
    base. Built instance of the congruence (107, 109; p* = 9739): its level classes of n start at 40025, n <= 18
    needed.
  - One-leg form: a landing adds only the primality of q (299 landings; 195 non-landings with q composite).
  - The statement left, OPEN: for every base, some level row's chain of splits ends at y with 1 + 6y prime.
  - Next: the order law of the level rows, r | N_k iff u has order 2 * 3^(k+1) (u + 1/u = 6n mod r).
- 2026-12-06, session 97 (`work/S/session97.md`). PROVED in the kernel (`proofs/LineSK58Order`, 23 theorems;
  LineSAxioms 741 in 61 files, 0 sorryAx). The order law of the level rows.
  - T_k(X) = V_(3^k) (Lucas, Dickson); V_m = 2 mod q iff u^m = 1, u + 1/u = 6n.
  - Order law: q | N_k iff ord(u) = 2 * 3^(k+1), q | N'_k iff ord(u) = 3^(k+1); level row at some level k >= 1
    iff ord(u) = 3^j or 2 * 3^j, j >= 2; one level and one side per prime.
  - Cross arrow law: an arrow p -> r from a row of one leg ends on the other leg's level number iff r | t.
    FALSE AS STATED: a depth >= 1 end is never a level row (25 of 147, all cross-leg level-1 rows).
  - MEASURED: 205 of 314 twin bases n <= 3000 have a twin level row at some level below 200,000; 79 only at
    levels >= 2.
  - The statement left, OPEN: every twin base n has a gate p (ord(u_n mod p) = 3^j or 2 * 3^j, j >= 2) with a walk
    of arrows to a twin member above R.
  - Next: the tooth tree of a prime r: the classes zeta + 1/zeta, T three to one, x -> -x swapping the sides.
- 2026-12-07, session 98 (`work/S/session98.md`). PROVED in the kernel (`proofs/LineSK59Pair`, 23 theorems;
  LineSAxioms 764 in 62 files, 0 sorryAx). The gate tree of a prime and the twin pair read as one.
  - Tree of r: T sends layer j + 1 onto layer j three to one, side kept; x -> -x swaps sides; u^r = u or 1/u, so a
    gate of level k has 3^(k+1) | r -+ 1 and column divisible by 3^k.
  - Twin pair (6m - 1, 6m + 1): equal depth 1 + v3(m); arrow 2-cycle with cofactor 1 on columns m, -m.
  - Pair form: q | 6m - 1 reads N_k(6n) through F_k(n, m) = H_k(n, m) - m^(3^k) and N'_k through G_k; q | 6m + 1
    reads them the other way round. Level-1 triangle F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n).
  - The level pair m_k = T_k(6n)/6 holds both legs at every level by construction; the only both-leg hold by a twin
    pair above the base on 314 twin bases is base 1's level pair (197, 199).
  - The statement left, OPEN: for every twin base n, a member of a level pair m_k, or of a pair reached from it by a
    walk of arrows above R, is a twin member.
  - Next: the level-1 triangle on the level pair: F_1(n, m_1) read by the pairs n + m_1 and n.
- 2026-12-08, session 99 (`work/S/session99.md`). PROVED in the kernel (`proofs/LineSK60Transfer`, 22 theorems;
  LineSAxioms 786 in 63 files, 0 sorryAx). The transfer law and the tree as one orbit.
  - C_a (Chebyshev, K58's lucV): C_a C_b = C_ab, C_a T^k = T^k C_a, C_a(+-1) = +-1 for a prime to 6; every level row
    of base n is the same level row of n_a = C_a(6n)/6; the bare converse is FALSE AS STATED (base 1, q = 127, a = 7).
  - Tower form: level k + 1 of n is level 1 of m_k; the triangle acts at every level.
  - Every gate class of r is C_b(s) for one spine s: v3(b) fixes the layer, the parity of b the side.
  - Every hold of a twin pair on a base is a cplus-split of m_k (left leg) or -m_k (right leg): an identity (K55 `cplus_spec`).
  - The statement left, OPEN: for every twin base n, some split of m_k or -m_k has a twin member above R as its row,
    or a row that opens a walk of arrows to one.
  - Next: the aligned mirror split (C1-form both-leg holds, (36M^2 - 1) | F_k(n, M)) as one offset on the composite
    gear (6M)^2 - 1.
- 2026-12-08, session 100 (`work/S/session100.md`). PROVED in the kernel (`proofs/LineSK61Sign`, 16 theorems;
  LineSAxioms 802 in 64 files, 0 sorryAx). The gate law in the twin pair's own column.
  - Above R: q is a gate of n iff u_n^(2 * 3^e(q)) = 1.
  - Every prime level row: X^2 - 4 is a square mod q iff q = 1 mod 3; lower member 6M - 1 non-square (torus), upper
    member 6M + 1 square; in the 6M-group the test says the Pell unit u_n = 3n + sqrt(9n^2 - 1) is a D(M)-th power.
  - D = 1 (M = 3^i): the sign decides; only M = 3 is a twin pair below 200000.
  - Measured: at the 144 twin bases without a hold, the sign passes at half the members, the power test at none.
  - Correction: session 99's split law is an identity (K55), not a measurement.
  - The statement left, OPEN: for every twin base n, a twin member q = 6M -+ 1 above R (3 | M) with
    C_(2 * 3^(1 + v3(M)))(6n) = 2 mod q, or a gate above R with a walk to a twin member.
  - Next: the power test as a transfer (6n = C_D(z) mod q) against the tied bases of sessions 98-99.
- 2026-12-08, session 101 (`work/S/session101.md`). PROVED in the kernel (`proofs/LineSK62Hand`, 17 theorems;
  LineSAxioms 819 in 65 files, 0 sorryAx). A law that ties the power test at two different twin pairs.
  - Hand-down: a row p with split -N_k = p* (1 - 6t) hands its mirror slot p* - 2 the trace 12t - 1 (side N'
    1 - 12t). Every prime r of the slot is a row of n at level k + j iff r divides T^j(12t - 1) -+ 1, and at a level
    below k iff r divides 12t + 1 or 12t - 3.
  - So r (a member of another twin pair) passes its power test iff r divides one polynomial P(t) in the cofactor column.
  - Offset: (1 - 6t)(p* - 2) = 12t - N'_k. The mirror slot of a left-leg row is the right leg displaced by 12t.
  - Checks: 459 arrows, 0 exceptions; hits at twin members above R in other pairs occur only at t = 0 in range.
  - The statement left, OPEN: for every twin base n, a row p (t != 0) and a twin member r above R of its mirror slot
    with r | P(t), or a row that is itself a twin member above R.
  - Next: the offset 12t as an object; a walk of length 2 as one offset on N'_k.
- 2026-12-08, session 102 (`work/S/session102.md`). PROVED in the kernel (`proofs/LineSK63Word`, 12 theorems;
  LineSAxioms 831 in 66 files, 0 sorryAx). A whole walk as one offset and one trace.
  - The end member of a walk with word w reads n at every level through Z_w = 1 - wE(1 - 6t); times wsg wS (1 - 6t) it
    is the right leg displaced by 2 - wE(1 - 6t). Words compose as mirror maps z -> 2 - s z; detours [k, 0] cancel.
  - Offset 0 iff t = 0 and the word reduces to empty: the level number is prime, its mirror slot is the other leg, and
    the exact alignment is the level pair m_k (3^k | m_k) being a twin pair.
  - Every gate is a row of some level number: walks give readings, not new gates.
  - The statement left, OPEN: for every twin base n, some N_i or N'_i (i >= 1) has a prime factor that is a twin
    member above R.
  - Next: exact alignment of the transfers C_a(6n): which a give a level pair that is a twin pair above R.
- 2026-12-08, session 103 (`work/S/session103.md`). PROVED in the kernel (`proofs/LineSK64Meet`, 16 theorems;
  LineSAxioms 847 in 67 files, 0 sorryAx). Mirror walks of the two legs on one twin column.
  - Correction: sessions 101-102 worked a narrowed form (end member a gate of n). The original form stands open.
  - Tooth law: both members of the column y are rows of the two legs iff (1 + 6y)(1 - 6y) | m_k - y; the walk offsets
    read this one congruence. Off the level pair 36y^2 - 1 <= |m_k - y|.
  - Mirrored pairs through prime rows land on twin columns by construction (end members are each other's last rows).
  - The bridge: the two legs are the column m_k's members; a prime leg's tree contains the other leg's tree. Two-leg
    meets above R: 17 of 55 bases (n <= 300, level 1), all through a prime leg.
  - The statement left, OPEN: for every twin base n, at some level the walk trees of N_k and N'_k reach the same twin
    pair above R. Single-leg form: 16 of 55 bases stopped at level 1.
  - Next: the bridge across levels (a row r of N_k is an arrow of a row of N'_(k+1) with column t iff 4t = 1 mod r);
    read the 16 stopped bases through it.
- 2026-12-09, session 104 (`work/S/session104.md`). PROVED in the kernel (`proofs/LineSK65Cross`, 24 theorems;
  LineSAxioms 871 in 68 files, 0 sorryAx). The bridge across levels.
  - Gates: a row of N_k divides Y_K + 2 (a row of N'_k divides Y_K - 2) at every K > k; the legs then sit at fixed
    residues modulo it. The base pair is a gate pair of every level.
  - Cross-level arrow: a gate is an arrow of a later row iff 4t = 1 (crossed) or 12t = -1 (same side) on the cofactor
    column; whole legs never step to a gate; a gate joins both later legs iff each has a prime row 2 modulo it.
  - Stop object (WRITTEN): the class of one row modulo the gate. Cross-level bridges at levels 1, 2: 0.
  - Level 2: every meet above R (15) through a prime leg; composite meets above R 0 of 39; composite trees meet only
    below R. Bases with no meet at levels 1, 2: 28 (23 with no prime leg at either level).
  - The statement left, OPEN: for every twin base n, at some level the walk trees of N_k and N'_k reach the same twin
    pair above R.
  - Next: walks through composite rows: the whole leg as a composite row bridges at every level; state which kernel
    laws need prime rows and measure the composite-row meets above R.
- 2026-12-09, session 105 (`work/S/session105.md`). PROVED in the kernel (`proofs/LineSK66One`, 25 theorems;
  LineSAxioms 896 in 69 files, 0 sorryAx). Walks through composite rows.
  - A step is a signed divisor of the mirror slot; the mirror is a step; the tree is the negation-divisor closure.
  - The two legs are one mirror pair: one tree, meet = reach, at every level (`meet_iff_reach`, `level_one_tree`).
  - A step mirrors or divides the row by at least 5; the tree of a leg lies in the columns |y| <= m_k.
  - n <= 300: one-tree reach above R 49 of 55 at level 1, 55 of 55 at level 2.
  - Stop object (WRITTEN): a complete tree under the top pair with every twin column at or below n (level 1: bases 23,
    25, 33, 52, 70, 238).
  - The statement left, OPEN: for every twin base n there is a level k whose one tree (the column m_k closed under
    negation and signed divisors) holds a twin column y with |y| > n.
  - Next: the layer law: for each twin column above n in the level-2 tree, the row it is a step of, that row's depth
    below the top pair and its construction residues (modulo 2 * 3^(k+1), modulo the gates).
- 2026-12-09, session 106 (`work/S/session106.md`). PROVED in the kernel (`proofs/LineSK67Layer`, 11 theorems;
  LineSAxioms 907 in 70 files, 0 sorryAx). The layer law.
  - The construction-fixed rows of a level's tree are the two legs and 1; a twin column with a construction-fixed step
    row is a twin member that is a row of the level.
  - Window law: from the level with 3^(k+1) >= 6n + 4 on, every such twin column lies above R by construction.
  - The bases a gear q serves at level k are fixed classes mod q; a twin gear has 3^v - 3 teeth, the T-preimages of
    the level-0 teeth +-1.
  - n <= 300: a twin column above R with a leg as step row at 48 of 55 bases.
  - Stop object (WRITTEN): the residue of 6n modulo a twin gear against the gear's teeth.
  - The statement left, OPEN: for every twin base n there are a level k >= 1 and a twin member q > 6n + 2 with
    T^k(6n) = +-1 (mod q) (sufficient for the one-tree statement of session 105).
  - Next: the tooth carry: a tooth of a twin gear above R placed by the base pair, the gates or the order classes.
- 2026-12-09, session 107 (`work/S/session107.md`). PROVED in the kernel (`proofs/LineSK68Succ`, 12 theorems;
  LineSAxioms 919 in 71 files, 0 sorryAx). The successor map on twin bases.
  - Edge n -> n': a member q = 6n' + eps of a twin base n' > n is a row of a level of n. It is an orbit merge:
    T^k(6n) = -eps delta 6n' (mod q), and the two orbits agree up to sign from there on.
  - The target fixes the level: edge iff q | T^(v_3(n')+1)(6n)^2 - 4; 3 | n' is needed, and the character
    (36n^2 - 4 | q) = eps.
  - The teeth of q with +-1, +-2 are the Dickson image D_r(H_eps), r the 3-free part of n' (MEASURED, 0 mismatches).
  - The construction-fixed map is the tower map n -> m_k; its edge is the twin property of m_k.
  - A successor for every twin base makes the twin bases unbounded (`succ_unbounded`).
  - Stop object: the cofactor c(n, q) = ord(u_n) / gcd(ord(u_n), 2 * 3^(v_3(n')+1)); edge iff c = 1.
  - The statement left, OPEN: every twin base n has a twin base n' > n with 3 | n' and 6n in D_r(H_eps) modulo
    6n' + eps.
  - Next: the predecessor side: the bases one twin gear collects (multiples of 6 below q - 2 in D_r(H_eps)), read as
    a structural law on the Dickson image, small r first.
- 2026-12-09, session 108 (`work/S/session108.md`). PROVED in the kernel (`proofs/LineSK69Basin`, 14 theorems;
  LineSAxioms 933 in 72 files, 0 sorryAx). The basin of a twin gear.
  - Dickson tooth law, both halves: the basin of q = 6n' + eps is D_r of the eps-half (the r-th power image of the
    torus of order 6n'); the pair's two gears carry the same image in the split and the norm-one torus.
  - Read on the mirror neighbors L = 6n - 2, R = 6n + 2: for r = 2 the edge is exactly (R | q) = 1 and (L | q) = eps.
  - Block: gears with r = 2 mod 4 never collect a base with 3n + 1 a square.
  - Along the family n' = 2 * 3^a each base has good exponent classes mod P(n) (MEASURED), empty exactly at
    3n + 1 square; the pair 4 * 3^15 -+ 1 collects 21 of 55 bases n <= 300.
  - The statement left, OPEN: every twin base has a twin pair 2r * 3^b -+ 1 of some shape at an exponent in its good
    classes.
  - Next: the union over shapes r = 2^j of the good classes, starting with the bases 3n + 1 = w^2.
- 2026-12-09, session 109 (`work/S/session109.md`). PROVED in the kernel (`proofs/LineSK70Split`, 8 theorems;
  LineSAxioms 941 in 73 files, 0 sorryAx). The edge condition prime by prime over r.
  - Power image law: X is a d-image of the eps-half iff its root u is a d-th power in the torus, u^(N/d) = 1
    (`power_image`), for every d | N = q - eps.
  - Split: the basin of a gear is the intersection over the prime powers l^e of r of the l^e-image conditions
    (`image_split`, `basin_split`); the 3-part is free.
  - 2-part: a chain of square roots of R = 6n + 2 (`two_step`); for 4 | n', 2 is a square (`four_two_square`), so the
    square block lifts at r = 0 mod 4.
  - MEASURED: converse of square_block (good r = 2 classes nonempty when 3n + 1 is not a square) on all n <= 10^6,
    0 exceptions; split exact on 149881 pairs; the parts at l >= 5 carry 0.665 of the failures at 103, 170, 172.
  - The statements left, OPEN: every twin base has a twin pair above any bound at which every prime part of r holds;
    the converse of square_block as a law.
  - Next: the 4-part chain z_2^2 = 2 -+ sqrt R over shapes r = 2^j (does some j reach the half for every base);
    the Pell-type bases A = k1 w^2, B = k2 v^2, k1 w^2 - k2 v^2 = 2, read in the subgroup generated by 3 modulo k1 k2.
- 2026-12-09, session 110 (`work/S/session110.md`). PROVED in the kernel (`proofs/LineSK71Reads`, 6 theorems;
  LineSAxioms 947 in 74 files, 0 sorryAx). The 2-part law for every base.
  - The r = 2 gear holds 6n iff (A | q) = -1 and (B | q) = -eps (`two_gear_ls`). Class zero is blocked at every base
    (`three_block`, `five_block`).
  - FALSE AS STATED: the converse of square_block for every n. Instance: kernels A = 28009 w^2, B = 494 v^2, a Pell
    family whose smallest base has 169 digits and is not a twin base. The twin-base version stays OPEN.
  - MEASURED: shape r = 1 (pairs 2 * 3^b -+ 1, the half alone) has good classes at every n <= 10^6 and every one of 795
    admissible kernel pairs; the square bases at r = 4 are read by the character of 2 + w sqrt 2 (dihedral, 0
    disagreements); 8 * 3^10 -+ 1 collects 40, 385, 800, 1045, 1160, 1925.
  - Correction recorded: the S109 bound least b <= 23 is FALSE AS STATED (n = 17372 at b = 30).
  - The statements left, OPEN: every twin base has an r = 1 or r = 2 good class; the cover by twin pairs
    2^(j+1) * 3^b -+ 1 in those classes.
  - Next: the structural proof that the single r = 1 character (AB | 2 * 3^k + eps) = eps holds for some k, eps, read
    from AB = (3n)^2 - 1 (the Pell form x^2 - delta m^2 = 1, x = 3n).
- 2026-12-09, session 111 (`work/S/session111.md`). PROVED in the kernel (`proofs/LineSK72Mirror`, 7 theorems;
  LineSAxioms 954 in 75 files, 0 sorryAx). Edge reciprocity between two twin bases.
  - The forward half of n -> n' is (9n^2 - 1 | 6n' + eps') = eps': classes of n' modulo 18n^2 - 2, set by the neighbors
    6n -+ 2 (`half_ls`, `forward_classes`).
  - The neighbors and the members are coprime (`neighbor_member_coprime`): the reverse reading at n's own gears is
    independent of the forward edge (MEASURED, deviation 0.0001).
  - Self class n' = n mod 2AB: always in the half. Mirror class n' = -n: never (`self_class`, `mirror_class`).
  - The 4-part and the l >= 5 parts have no congruence form (Kummer field of u_n, non-abelian; l = 5 MEASURED). 101 of
    the 105 S107 edges use such a part.
  - The statements left, OPEN: a successor at which every part holds; a structural law for the Kummer parts.
  - Next: the self-class progression n' = n + (18n^2 - 2) t. The half holds there by construction, and the first 2-step
    equals n's member's reading J(A | 6n + eps'), J(B | 6n + eps'). Read which shapes r' hold for every t and which part
    is left.
- 2026-12-10, session 112 (`work/S/session112.md`). PROVED in the kernel (`proofs/LineSK73Tower`, 9 theorems;
  LineSAxioms 963 in 76 files, 0 sorryAx). The self-class progression n' = n + (18n^2 - 2) t.
  - The tower lies on it: T^k(x) = x mod x^2 - 4, T^k(6n)/6 = n + 2AB t_k, t_1 = 2n (`tower_class`, `tower_t_one`).
    Odd-index Lucas images too (`dickson_self`). At the tower points every part holds by construction.
  - n odd: the progression is odd, r' odd, no 2-part (`self_parity`).
  - n even, t odd: R = 6n + 2 is a non-square at both gears, no edge (`self_odd_block`).
  - n even, t even: the first 2-step holds (`self_even_step`).
  - MEASURED (n <= 300, t <= 3000, 6652 twin bases n'): the l-parts off the tower hold at rate 1/l; 0 off-tower edges;
    8 edges, all at the tower point t = 2n (n = 1, 32, 100, 278).
  - The statements left, OPEN: some tower point T^k(6n)/6 of every base is a twin base; the Kummer parts off the tower.
  - Next: the rows T^k(6n) -+ 1 of n's own orbit as objects. Each prime factor is a gear holding 6n at level <= k
    (K68). Read their factor pattern in their own coordinate: can the two rows of one level both be prime, and what fixes
    their small factors.
- 2026-12-10, session 113 (`work/S/session113.md`). PROVED in the kernel (`proofs/LineSK74Legs`, 9 theorems;
  LineSAxioms 972 in 77 files, 0 sorryAx). The level legs T^k(6n) -+ 1.
  - Pairwise coprime over all levels and both legs (`legs_disjoint`): a common divisor of legs of different levels
    divides 3 (`leg_common_three`). A gear q >= 2 divides at most one leg of the tower (`gear_one_leg`).
  - V_(3^k a)(6n) +- 1 is never prime for a > 1, a = +-1 mod 6 (`image_not_twin`): only tower points can be twin.
  - Written proof, MEASURED with 0 exceptions (428 gears, levels 0..4; 479 factor rows):
    - each level has 3^k teeth per leg for q = +-1 mod 3^(k+1), nested three-to-one under T;
    - the level is fixed by the 3-part of ord(u) and the leg by its 2-part;
    - side law: plus leg (6n+2 | q) = 1; minus leg (6n+2 | q) = -1 iff 4 does not divide q - eps.
  - The registered side law had the legs swapped: FALSE AS STATED (269 rows).
  - Twin levels for the 55 bases n <= 300: level 1 at n = 1, 32, 100, 278; none at levels 2..5.
  - OPEN: some level k with empty fiber lambda_n^(-1)(k) below sqrt(T^k(6n) + 1) on both legs. No finite gear set
    blocks it (row_size; the pin at 2); no law forces it.
  - Next: the owner's alignment. Gears pinned at -+2 for the base are q | AB and the gears of the lower legs (K62).
    Read whether the mirror walk of a level-0 leg (K56, K64) carries a pinned gear onto or off the next level's teeth.
    Second lead: the level map at the successor gears of the 103 non-self edges of S111.
- 2026-12-10, session 114 (`work/S/session114.md`). PROVED in the kernel (`proofs/LineSK75Chain`, 3 definitions,
  11 theorems; LineSAxioms 983 in 78 files, 0 sorryAx).
  - The chain, for every integer n: rowTwinAbove n <-> exists n', succEdge n n' <-> mirrorPrime n <-> treeTwin n.
    The line has one object: a signed row 1 - 6y of a level k >= 1 with 1 + 6y prime and |y| > n.
  - The column: 3^k | y, both slots = 1 mod 2 * 3^(k+1), and an edge through level k has 3^k | n'
    (`row_column_y`, `mirror_slot_class`, `edge_three`).
  - Pins: d | Y - delta, coprime to the cofactor 1 - 6t, divides the mirror slot iff d | 12t - (delta + 1) (minus leg)
    or d | (delta - 1) + 12t (plus leg).
  - Free part: y mod primes l >= 5 that are not pins; no law in K50-K75 constrains it.
  - MEASURED (55 bases, levels 1, 2, 433 rows): 0 exceptions on the column, the class, the pin values and the pin law
    (2989 checks). 56 edges over 34 bases, all with 3^k | n'. P3 FALSE AS STATED: pin share 35.47%, against 30%
    registered.
  - S113 count corrected: gear 53 is the smallest gear of 17 level-2 legs (12 minus, 5 plus).
  - Next: the column y = 3^k w of a row as an object. Read which w the rows of level k + 1 take given those of
    level k (K60 `level_transfer`, K65 `cross_level`), looking for a mirror walk that carries the avoidance of -1/6
    from one level's rows to the next. Second: the rows at level 3 of the 21 bases with no edge at levels 1, 2.
- 2026-12-10, session 115 (`work/S/session115.md`). PROVED in the kernel (`proofs/LineSK76Carry`, 10 theorems;
  LineSAxioms 993 in 79 files, 0 sorryAx).
  - S114 correction (FALSE AS STATED, capped factoring). With complete factoring, levels 1, 2 give 522 rows,
    144 prime mirror slots, and 64 edges at 37 bases. The 18 bases without an edge: 18, 30, 38, 70, 87, 103, 110, 137,
    138, 143, 170, 172, 182, 192, 213, 217, 238, 247.
  - The next legs in P = row * cofactor: minus leg -P^3 + 3P^2 - 3 and -P^3 + 3P^2 - 1; plus leg P^3 - 3P^2 + 1 and
    P^3 - 3P^2 + 3 (`next_leg_L/R`).
  - The carry. A prime d of the mirror slot of a row with cofactor column t pins every later level at
    T^j(12t - 1) or T^j(1 - 12t) (`hand_pin_L/R`). It divides a later row's mirror slot iff that row's cofactor
    column t' hits one residue: 12t' = h_j + 1 (minus) or 1 - h_j (plus) (`carry_LL/LR/RL/RR`). At j = 0:
    d | 12(t' - t) (same leg), d | 12(t + t') - 2 (the two legs) (`row_align_same/cross`).
  - Freedom re-enters at the split of a composite leg into row times cofactor. Only a prime leg (cofactor 1) carries
    fully, which is the tower of S112.
  - MEASURED: carry 0 exceptions on 3342 checks. Level 3 of the 18 bases (factorint limit 10^7; 20 composite
    cofactors left, printed): 7 bases gain an edge (18, 103, 143, 182, 192, 217, 238). Complete with no edge: 30, 172.
    Capped with no edge found: 38, 70, 87, 110, 137, 138, 170, 213, 247.
  - Next: the split of a leg as an object, through the tree walks from the leg column to its rows (K66, K64
    `leg_bridge_N`). What fixes the set of cofactor columns of one leg, and is the cross alignment 12(t + t') = 2
    mod d a mirror walk (K56) that can be forced or excluded. Second: ECM on the printed level-3 cofactors.
- 2026-12-11, session 116 (`work/S/session116.md`). PROVED in the kernel (`proofs/LineSK77Split`, 6 theorems;
  LineSAxioms 999 in 80 files, 0 sorryAx).
  - The split of a leg is cplus algebra (`cofactor_unique`, `row_exchange`, `cross_sum`). The cofactor columns carry
    nothing beyond the row columns: both are the divisor set of the leg.
  - The cross alignment 12(t + t') = 2 mod d is a shared one-step target of a left row and a right row
    (`cross_target`); the same-leg version is `same_target`.
  - `mirror_prime_steps`: for x != 0, 1 + 6x is prime iff the only one-step targets of x are 0 and -x.
  - Blocking object: the private step targets of the rows, i.e. primes of a mirror slot shared with no other mirror
    slot, leg, pin or carried value of the tower. No law in K50-K77 acts on them. Excluding the cross alignment gives
    only coprimality of two mirror slots.
  - MEASURED: exchange 0 of 942, cross 0 of 2532; private 648 of 961 (row, d) pairs. Level 3 of the 18 bases complete
    (FLINT, 20 cofactors, up to 1172.7 s): no new edge (P4 FALSE AS STATED); 11 bases without an edge at levels 1..3.
    Level 4: 30 -> 367335 through row 2204009 (mirror 2204011); 172 none found, with a 214-digit cap.
  - Next: the private target set as an object. Is a private target z of a row a row of a later level of the same base
    (K58 order law, K74 gear_one_leg), and what sits below z in the tree: is "private" fixed at a larger scale? Second:
    level 4 of the 10 bases left (38, 70, 87, 110, 137, 138, 170, 172, 213, 247), with caps.
- 2026-12-11, session 117 (`work/S/session117.md`). PROVED in the kernel (`proofs/LineSK78Private`, 4 theorems; audit
  998 blocks, 0 sorryAx).
  - A step target d of a row (d | 1 + 6x) pins every later level to the T-orbit of 12t - 1 (minus leg) or 1 - 12t
    (plus leg) (`target_leg_L/R`).
  - A target the tower reaches at step j has 3^(k+j+1) | d -+ 1 (`target_gate_L/R`).
  - With the K58 order law: the tower reaches d iff ord(u) is 3^a or 2 * 3^a.
  - Correction to S116: 104 of its 648 private pairs are rows of the same level (102 through d | t, K58
    cross_arrow_N; 2 in the same leg). The private set is 544 of 961.
  - MEASURED: of the 544, the tower reaches 1 (base 220, d = 53 at level 2) and never reaches 543. For those 543,
    ord(u) carries a prime >= 5 (453) or only the factor 4 (90).
  - The mirror primes are gears off the tower; no law in K50-K78 acts on them. P3 FALSE AS STATED as registered
    (reached 16.20% counted the same-level rows); P4 holds (no inherited 3-depth).
  - Next: the pair (row q, mirror prime d) as an object. q is a tower gear, d is off the tower, q* = 2 mod d. Is any
    part of ord_d(u) fixed by q? Pre-register the random-order baseline; test on the 543 pairs. Second: level 4 of the
    10 bases left.
- 2026-12-11, session 118 (`work/S/session118.md`). The primes-ce brief called it "session 117 / K78"; renumbered.
  PROVED in the kernel (`proofs/LineSK79Forest`, 6 theorems; audit 1004 blocks, 0 sorryAx).
  - The rows of a gear d depend on the base mod d (`row_class`).
  - S_d is the backward tree of 6m = +-1 under tau(m) = 36m^3 - 3m: 3^j residues per leg at level j <= s - 1, where
    3^s || d^2 - 1, so |S_d| = 3^s - 1 (K58 with the K59 gate). MEASURED on 107 gears, 0 exceptions.
  - Tower points carry no new rows (`tower_point_row`, `private_tower`): 0 of 1629.
  - Transfers move u to u^a (`transfer_level`, `transfer_row`, `six_odd`) and reach d iff v3(ord) >= 1 (169 of 543).
  - Successor edges and the self class are blind mod d: 13 against the twin baseline 14.91, 78 against 82.50. P3 is
    FALSE AS STATED, because the registered baseline counted the level-0 classes.
  - Whether d is a target is not a function of n mod d: mixed classes for all 23 gears 5..97.
  - Blocking object across the forest: the split {q_i* mod d} of a fixed residue, i.e. one cofactor column
    t = t_0 mod d.
  - Level 4: new edges 70 -> 41877, 87 -> 1620, 110 -> 390987, 138 -> 1305153. Through level 4, 49 of 55 bases have
    an edge; 38, 137, 170, 172, 213, 247 are left (caps in session118.md).
  - Next: the cofactor columns of a leg mod d through the tree walks (K66 `leg_step_iff`, K77 exchange). Does the
    divisor tree fix the residues of the cofactor columns beyond their product? The baseline is that it does not.
    Second: the capped level-4 legs of the 6 bases.
- 2026-12-11, session 119 (`work/S/session119.md`). PROVED in the kernel (`proofs/LineSK80Split`, 8 theorems; audit
  1012 blocks, 0 sorryAx).
  - Mod d the divisor tree carries only the product. The step relation is total mod d (`mod_step_total`), every leg
    has a split mod d with a target (`target_split_mod`), and the per-row congruences are CRT-free (`crt_free`).
  - The split is held modulo the row primes: a row q of n is fixed by n mod q. So an edge n -> n' is a residue
    condition at the twin member q (`edge_of_residue`), carried by the class of n mod 36n'^2 - 1 (`edge_class`).
  - Power law. Let n' = c * 3^j with 3 not dividing c, j >= 1, and q = 6n' -+ 1. Then q is a row of n at a level
    1..j iff the tower root u_n is a c-th power in G_q (order 6n') and u_n^6 != 1. Kernel: `power_level` (F_q*
    member, c-th power gives a row or a pin). MEASURED both ways on 10,262,510 pairs, 0 exceptions.
  - c = 1 and c = 2 are quadratic characters (K61, K72 half classes); c >= 3 are power residues.
  - MEASURED: 55 of 55 twin bases n <= 300 have an edge.
    - Residue reading, n' <= 10^7: 38 -> 78732 (level 9), 137 -> 9565938 (level 14), 213 -> 78732 (level 9),
      247 -> 177390 (level 5).
    - Level-4 ECM: 170 -> 313487148358514853 and 172 -> 38607856694063275298536654677.
    - Residue edges equal factoring edges on levels 1, 2 (53 = 53).
  - P2 coverage and P3 FALSE AS STATED as registered (373 distinct primes among 522 rows; recurring small rows).
    P3b, P4, P5 hold.
  - OPEN, restated: every twin base n has a larger twin base n' = c * 3^j at whose member u_n is a c-th power.
  - Next: the c = 2 characters (2A | q), (2B | q) at q = 4 * 3^(j+1) + 1 and its torus partner, as K72 classes of q
    mod 8AB. Do the forward classes fix, for every n, a class of n' in which the c = 2 edge holds? Then c = 4 through
    K69 `basin_pow` / K70 `power_image`. Second: the level-4 caps after the 80-bit stage, at 96 bits and beyond.
- 2026-12-11, session 120 (`work/S/session120.md`, `work/S/line_S_construction.md`). PROVED in the kernel
  (`proofs/LineSK81Dual`, 4 theorems; audit 1016 blocks, 0 sorryAx).
  - The line as one construction: base, T, levels, legs, rows, signed rows, cplus, tree, mirror slots, pins and
    carry, residues, edges.
    - Each claim is labelled KERNEL / WRITTEN / MEASURED; 114 KERNEL labels resolve.
    - The box is mirrorPrime n (leg side), with readings chain_ab, chain_bd, chain_cd, mirror_prime_steps and the
      power reading.
  - Duality (closes the S119 converse and torus member). Let q = 6n' + e be prime with n' = 3^j c. Then q is a row
    of X at a level 1..j iff X is the trace of a c-th power in the group of order q - e and q does not divide
    (X^2 - 4)(X^2 - 1).
    - Theorems: `power_duality`, `six_iff`, `twin_duality`. For X = 6n, n < n': `edge_power`.
    - MEASURED: 60,984 residues, 0 exceptions.
  - WRITTEN: each member has exactly 3^(j+1) - 3 edge residues, free of c.
  - Constraint list C1-C11 (construction section 14).
    - Converging answer: a law must read the base at the rows (C3), be uniform in c (C4), and produce a row with a
      trivial second layer (mirror_prime_steps).
    - No K50-K81 object selects divisors of mirror slots; the pins hold for every divisor.
    - Missing object: a selecting relation on the mirror layer x -> divisors of 1 + 6x across one level's rows.
  - OPEN: mirrorPrime n for every twin base n.
  - Next: the mirror layer of levels 1 and 2 for twin bases n <= 300, in its own coordinate.
    - Measure: every row's slot factor multiset, each factor's u-order mod the factor, and the private fraction.
    - Pre-register the baseline: private factors' u-orders as for random residues.
- 2026-12-11, session 121 (`work/S/session121.md`). PROVED in the kernel (`proofs/LineSK82Slot`, 6 theorems; audit
  1022 blocks, 0 sorryAx).
  - The mirror slot of a row is the opposite leg at offset 6tq*: if 1 - Y = q*(1 - 6t) then
    2 - q* = (Y + 1) - 6tq*, and symmetrically (`slot_shift`, `slot_shift'`).
    - A divisor of the opposite leg, coprime to 6q*, divides the slot iff it divides t (`opposite_slot`,
      `opposite_slot'`; 1,264 pairs, 0 exceptions).
    - At t = 0 the slot is the opposite leg (`slot_prime_leg`).
    - At a fixed row the base mod any other d is free (`slot_free`).
  - MEASURED (`session121*.py`): 55 twin bases n <= 300, levels 1 and 2, 522 rows, 1105 slot factors, all
    factorizations complete.
    - Against the uniform-in-group baseline, rows of n among slot factors are 120 against 62.9; 104 of these are the
      t = 0 rows (44 prime legs).
    - Against the exact null, the other 991 factors hold in group, depth, 3-deficit and index (within 2.3 sd). The row
      bin is 28 against 44.0 (z -2.92), with no mechanism.
    - The 144 prime slots are all in the forced class.
  - The S120 missing object narrows: the selecting relation on the tower's own divisors is L82.2, and it produces only
    at t = 0. What is left is the factorisation (q*, t) of a leg: the primality of L_opp - 6tq* against t.
  - OPEN: mirrorPrime n for every twin base n.
  - Next: the offsets t_i q_i* of one leg's rows as integers (row columns x_i = m - t_i q_i*). What does the tower fix
    about them beyond residues? Second: the row deficit under the exact null, split by levels and legs.
- 2026-12-12, session 122 (`work/S/session122.md`). PROVED in the kernel (`proofs/LineSK83Free`, 20 theorems; audit
  1047 blocks, 0 sorryAx).
  - The base set free. F1 (mirrorPrime n for every n >= 1) is F2 (`levelFree n`: the base fixed, every bound K has a
    level k >= K with a prime-slot row) at every base (`mirror_iff_level`). F2 at one base gives F3 (`level_base`),
    and F3 is "twin bases n' with 3 | n' are unbounded" (`base_three`, `three_base`). Every prime 6n' -+ 1 with
    3 | n' is a level-1 row of bases at every size (`row_exists`), so in F3 the tower adds only 3 | n'. None of this
    uses succ_unbounded or a seed.
  - The box is restated as F2 (construction section 13); one base suffices for the twin statement.
  - Size coordinate: 3^k | t (`cofactor_depth`), the floor 2 * 3^(k+1) - 1 for rows and nonzero cofactors
    (`col_floor`, `leg_floor`), and an aligned slot needs q*^2 - 2|q*| <= |L| (`align_opp_size`, `align_same_size`).
  - MEASURED (`session122*.py`): n = 1..300, levels 1, 2, 2954 rows, complete factoring. Twin and other bases alike
    (all |z| <= 1.53). Aligned twin pairs at the CRT product (47 against about 48). Every size bin holds composite
    slots except the pair (17, 19).
  - Converging question: FALSE AS STATED for a size condition forcing a prime slot beyond t = 0 (C14).
  - OPEN: levelFree n for every base n >= 1 (one base suffices).
  - Next: the level map on the private part of the slots. For each prime factor d of 2 - q* that is not a level-k row
    of n, its level in the tower of n (by n mod d), against the exact null of session 121, split by level below k,
    above k, or none. This also splits the session-121 row deficit (28 against 44.0).


- 2026-12-12, session 123, line S (`work/S/session123.md`, `work/S/unstick_S.md`; kernel `proofs/LineSK84Return`,
  10 theorems, built clean, audit 1057 blocks, 0 errors).
  - Level map of 5748 slot factors (n = 1..300, levels 1, 2): at the sample null every bin within 2.30 sd. The
    session-121 row deficit is chance: other bases 220 against 209.77 (z +0.84), all bases 248 against 253.77
    (z -0.43). The uniform null reads +3.02 on the other bases' below bins; that is the selection of the base set.
  - Unstick over C1-C14: twelve constraints point at the level moving at a fixed base.
  - Return law (PROVED, C15): the residues mod a prime d >= 5 of any tower repeat from the depth v_3(d^2 - 1) with a
    period fixed by d (`tower_return`, `tower_period`); d is a row of no level at or above its depth
    (`return_no_row`); a slot divisor holds the handed-down trace again every period (`slot_return`). MEASURED on
    428 primes below 3000: depth exact, least period lcm(ord+-(3 mod A), ord+-(3 mod B)), 0 exceptions.
  - Converging question: the return law is a relation along the levels, the same at every base; it places a slot
    factor and does not choose which primes divide the slot. d | slot iff q* = 2 mod d.
  - OPEN: levelFree n for every base n >= 1. Stop object: the row set of a level of one base read mod a fixed prime.
  - Next: for n = 1, 2, 3 and levels k = 1..10, the rows q < 10^8 (scan q = +-1 mod 3^(k+1), test T^k(6n) mod q),
    their classes q* mod d for d = 5..47 against the uniform share of the admissible classes, and the prime slots per
    level. Pre-register: the class 2 mod d at the uniform share at every level means the row set of a level is free
    mod d; an avoided class means the order condition ties q mod d to the level, and that tie is the next object.

- 2026-12-12, session 124, line S (`work/S/session124.md`; kernel `proofs/LineSK85Regime`, 14 theorems, built clean,
  audit 1071 lines, 0 errors).
  - Certificate regime (PROVED): a divisor of a level-k leg below F_k^2 = (6 * 3^k - 1)^2 is prime
    (`regime_prime`). Two such divisibilities certify a twin base with no prime assumed (`twin_cert`). Every divisor
    of a level-k leg is +-1 mod 3^(k+1), so a column member has depth <= v_3(y) (`leg_column`). A prime reaches every
    level below v_3(p^2 - 1) (`deep_row`). In the regime, twin iff both members divide legs of the level
    (`regime_twin_iff`).
  - Box with no prime: `certFree n`. It gives levelFree n (`cert_level`) and is F2 on rows below F_k^2 (`cert_iff`).
  - D4 "both depths = j" FALSE AS STATED (y = 18, j = 1); D4' "both >= j" PROVED.
  - MEASURED: 708 columns, 0 exceptions; D3 formula exact on 1416 members; rows of n = 1, 2, 3 below 10^8, levels
    1..12: 52 rows, 10 prime slots. Regime prime-slot rows at levels 1, 2, 5, 6, 11 (n = 2, k = 11:
    37200869, 37200871).
  - Converging question: the two depths share only the ceiling v_3(y) and the mirror y -> -y. A deficit is a strike
    by a gear below F_j.
  - OPEN: levelFree n for every base n >= 1; in the regime, certFree n.
  - Next: for j = 1..6, the covering of the column window w < W_j (w = y / 3^j) by the tooth pairs
    +-(6 * 3^j)^(-1) mod p of the gears p < F_j, as fields (one row per gear). Read: the first strike per column, the
    offsets from w = 0, the open columns carried from scale j to j + 1 by the tooth rotation x 3^(-1), and which
    joining gears close them. Pre-register before computing.

- 2026-12-12, session 125, line S (`work/S/session125.md`; kernel `proofs/LineSK86Window`, 17 theorems, 1 def,
  audit 1088 lines, 0 errors).
  - Bridge (PROVED, `bridge`): in the regime a column is open under the gears 5 <= p < F_j iff both members divide
    level-j legs of some bases. The strike side and the witness side are one condition.
  - Window and step (PROVED): W_j = 1..F_j - 2 (`window_eq`); F_(j+1) = 3 F_j + 2; column w of scale j + 1 is
    column 3w of scale j; open columns with 3 | w carry, and no joining gear can strike them (`window_carry`);
    joining gears close exactly the members that are products of two primes >= F_j, as the smaller factor
    (`three_free`); teeth +-N_j^(-1) mod p, times 3^(-1) per scale, return within p - 1 scales; gear N - c strikes
    where p | c w -+ 1 (`offset_tooth`).
  - MEASURED: fields j = 1..5 in full, open columns 6, 8, 14, 26, 61; carried 2, 4, 2, 9; new 6, 10, 24, 52; 0
    exceptions to the step rule and the two-factor law.
  - Converging question: a twin pair is open exactly on scales [j0(y), v3(y)] (PROVED), so no fixed column persists.
    The statement is an open column at every scale j: a twin pair with 3^j | y below F_j^2.
  - Record: "F2 does not give certFree" and "F3 does not give the base-free form" are OPEN in both directions.
  - OPEN: levelFree n for every base n >= 1; an open column at every scale; the witness base is free in `bridge`.
  - Next: the inverse-class pairing a <-> -+a^(-1) mod N_j (a closed member is p m = -+1 mod N_j). Pre-register: the
    pairs that close columns at scale j + 1 are lifts mod 3 N_j of pairs closing the nine-fold window at scale j,
    new pairs only with a joining-gear member; test on j = 1..4, then read the lifts on the mirror classes -1, +1.

- 2026-12-12, session 126, line S (`work/S/session126.md`; kernel `proofs/LineSK87Cells`, 20 theorems, 1 def,
  audit 1108 lines, 0 errors).
  - Window form (PROVED): `windowFree` (an open column of W_j at unboundedly many scales, no tower in the statement);
    certFree n gives it (`cert_window`); it gives baseFree (`window_base`). Converses OPEN in both directions.
  - Doubled scale (PROVED): the two members multiply to the left member of the square columns 6 w^2 (scale 2j) and
    2 w^2 (scale 2j + 1); open iff that product is free of gears below F_j.
  - Maps (PROVED): P1 to P4 act as +-x + N Z on each factor and swap; an orbit is a class pair {e, -e} of
    G_j = Z/3^j; one whole Klein cell per pair (columns sum to N); other strikes cut through the origin; the
    identity class holds only trivial factorizations in the window; the floor's teeth (1, F_j - 1) bracket the
    window; the floor cell lies over the identity at the next scale. `small_factor` closes L86.4.
  - MEASURED j = 1..3: cells 1, 4, 13; whole orbits 8, 26, 70; 0 exceptions.
  - Record: the fixed-w statement is OPEN in both directions.
  - OPEN: windowFree; levelFree n for every base n >= 1.
  - Next: the ray of a fixed w across scales. Gear p strikes it at scale j iff 3^j = +-(6w)^(-1) mod p; gears with
    6w outside +-<3> mod p are blind to it. Pre-register: for w = 1..15, scales 1..40, the closed scales are
    exactly those covered by the sighted gears' scale classes, and the first striking gear at each closed point
    has ord+-(3 mod p) <= 2j (can fail); then read w -> coset of 6w in (Z/p)*/+-<3>.

- 2026-12-12, session 127, line S (`work/S/session127.md`; `unstick_S.md` Part 2; kernel `proofs/LineSK88Ray`,
  2 theorems, audit 1110 lines, 0 errors).
  - Unstick round on C15-C18 and the stop objects of sessions 124-126. Read with section 3: the ray (a fixed column
    across scales, read at a fixed gear) is the idea most constraints point at.
  - S1 (PROVED, `aligned_iff`): in the regime both members are prime iff (M^2 - 1) | T^k(X) - M for some X; one
    base carries both members on its two legs. Another form of the box.
  - Covering set (PROVED, `ray_cover`): {5, 7, 13, 73} blocks every ray w = 401 mod 33215 at every scale; 192 of the
    33215 classes are blocked by this set.
  - FALSE AS STATED: rays 1, 3, 7 (closed to scale 40) covered at period <= 360 with gears < 10^6. Their closure is
    not by construction at these caps.
  - OPEN: windowFree; levelFree n for every base n >= 1.
  - Next: the dichotomy of rays. Pre-register for w <= 1000: every ray is covered (L <= 720, gears < 10^7) or open at
    some scale j <= 60; the rays in neither class are the next object.

- 2026-12-12, session 128, line S (`work/S/session128.md`; kernel `proofs/LineSK89Deep`, 20 theorems, audit 1130
  lines, 0 errors). The fixed point filled by the tower.
  - Every leg, and every T^j(X) with X in 3Z, j >= 1, is a deep twin of scale j and open below the floor (PROVED).
  - windowFree iff deep twins below F_j^2 at unboundedly many scales (PROVED, `window_deep`).
  - For 6 | M, (M^2 - 1) | T^j(X) - M gives a deep twin at every size (PROVED); without 6 | M it fails at M = 2.
  - Exact tower values reach the window only at scale 1, centers 18 and 198 (PROVED, `window_tower`).
  - Outside the window, twin primes are contained in the deep twins, which are contained in the columns open below
    the floor; least strict instances 360 and 900.
  - No depth-keeping map lowers size. The stop object is the fibre of a window center mod M^2 - 1.
  - OPEN: windowFree; levelFree n.
  - Next: F1, D_k (k in G_j) acts freely on the fibre (3^j orbits of 3^j points, relative phase in Z/3^j); F2, the
    phase of the exact tower centers 18, 198, 5778.

- 2026-12-12, session 129, line S (`work/S/session129.md`; kernel `proofs/LineSK90Base`, 10 theorems, audit 1140
  lines, 0 errors). One base.
  - A prime is a row of one base at one level at most (PROVED).
  - Every finite set of distinct twin columns is carried by one base, by the Chinese remainder step (PROVED).
  - windowFree iff for all J, r some base has r rows at levels >= J; certFree n iff n itself has them (PROVED). The
    gap between windowFree and certFree at some base is exactly the exchange of quantifiers.
  - No law in K50-K90 ties one base to twin columns at unboundedly many scales. The stop object is W_j(n), the prime
    factors of the leg pair of base n at level j in [F_j, F_j^2).
  - OPEN: windowFree; levelFree n; certFree at some base.
  - Next: D1, every leg pair T^j(6n) -+ 1 (n >= 1, j >= 1) has a prime factor below F_j^2; write the K50-K90 status
    first.

- 2026-12-12, session 130, line S (`work/S/session130.md`; kernel `proofs/LineSK91Floor`, 7 theorems, audit 1147
  lines, 0 errors). The located part alone at one base.
  - D1 FALSE AS STATED (base 14, level 1). The located statement is Loc(n) unbounded.
  - A window row at level j is a prime p < F_j^2 at which the point of 6n has order 3^(j+1) or 2 * 3^(j+1) (PROVED);
    2 * 3^j base classes per prime (written, MEASURED).
  - Floor primes 6 * 3^j -+ 1 are rows only at levels <= j, on one side only, and window rows exactly at levels k
    with j <= 2k + 1 (PROVED).
  - certFree n gives Loc(n) unbounded (PROVED). Loc(n) unbounded for every n: OPEN.
  - No law in K50-K91 places window rows at unboundedly many levels of one base. The stop object is the small
    primitive divisor of the Lucas sequence of 3n + sqrt(9n^2 - 1) at the indices 3^e, 2 * 3^e.
  - Next: FC, completeness at the floor in the kernel.

- 2026-12-12, session 131, line S (`work/S/session131.md`; kernel `proofs/LineSK92Block`, 16 theorems, audit 1163
  lines, 0 errors). The blocker of a set of centers.
  - No finite gear list blocks the line at any depth, even on centers with one member prime (Dirichlet); none blocks a
    tower (one level per gear); a list blocks a ray iff it divides a member at every scale, never for w = 0 mod the
    list. A blocked line has infinitely many blockers (all PROVED).
  - Local indistinguishability: the set of centers with M + 1 composite shares every finite-gear law and is blocked
    (written proof). A converging law must use a gear range that grows with the center; the only such law in
    K50-K92 is depth, which reaches sqrt(M + 1) only in the window.
  - Next: LI-D (session131.md section 5): LI in the kernel, then depth carried to a second coordinate.

- 2026-12-12, session 132, line S (`work/S/session132.md`; kernel `proofs/LineSK93Gears`, 20 theorems, audit 1183
  lines, 0 errors). The laws that act on every gear at once.
  - The line without its twin centers (D) is blocked from 0 on and holds the line's classes modulo every Q, with either
    member prime (PROVED). Twin iff every gear on a member has q^2 > M + 1 (PROVED).
  - Depth clears every gear below F_k at size (3 + 2 sqrt 2)^(3^k) (written). The side law clears half the gears from a
    whole tower at no size, with a constant range (PROVED, written). The stacked side law on a member is primality
    (stack_iff, PROVED).
  - No size-free law clears a growing range from both members. The stop object is the incidence m | leg(X), a
    congruence on X modulo the prime powers of m.
  - Next: DC (session132.md section 5): deep centers as T^k(X) = M mod M^2 - 1, and whether a walk builds X from M.

- 2026-12-12, session 133, line S (`work/S/session133.md`; kernel `proofs/LineSK94Carry`, 39 theorems, audit 1222
  lines, 0 errors). The aligned center, and whether alignment carries.
  - For 6 | M, M is aligned at k (one base carries both members) iff both members are deep at k, at every size
    (PROVED, Hensel at the simple roots of T^k(X) = 1, then CRT). Alignment at k forces 3^(k+1) | M; a twin center is
    aligned exactly up to v_3(M) - 1 (PROVED). "A twin center is aligned at some k with M + 1 < F_k^2" is FALSE AS
    STATED at 42.
  - Every integer polynomial step either puts a member of M inside a member of the image (no twin image) or has a
    support coprime to M's outside a fixed integer (PROVED). Tower: fresh, aligned at k + 1 only at tower values,
    leaves the floor square. Ray: fresh, keeps the floor square. Doubling: inherits, never twin. No listed step makes.
  - Check (18w, w <= 60): 16 aligned at level 1 as predicted; tower images aligned at 2 numbered 5, not 3 (108 and
    270 reached level 3 through their own fresh supports).
  - Next: RS (session133.md section 5): the ray support law, and the depth of the first-appearance primes.
- 2026-12-12, session 134, line S (`work/S/session134.md`; kernel `proofs/LineSK95Period`, 48 theorems, audit 1270
  lines, 0 errors). The ray M_j = 6 * 3^j * w and what it carries from position to position.
  - A gear's strikes on a ray are none or one class mod its period P_q (the order of 9 mod q), PROVED. It meets the
    ray of w iff 6w = +-3^j mod q: 2 P_q classes, the orbit of 6^(-1) under w -> 3w and the mirror; it meets every
    ray it does not divide iff 2 P_q = q - 1 (PROVED; below 100: 5, 7, 11, 17, 19, 23, 29, 31, 43, 47, 53, 59, 71, 79,
    83, 89).
  - A gear striking position j is fresh iff P_q > j, recurring iff q | 9^d - 1 for some d <= j; every gear
    q <= 2j + 2 is recurring (PROVED). P_q | (q - 1)/2; the period's 3-part is at most the depth's and otherwise free
    (PROVED, with 19 and 73 as the instance). For every B a ray met by no gear of period <= B (PROVED; least for
    B = 6: w = 770). A twin position's members block the positions i + t P (PROVED).
  - Check (8 rays, j <= 12, every factorization complete): all predictions held except one: w = 35 has a twin center
    at j = 11 (37200869, 37200871), inside the window, predicted none.
  - No law of the ray makes twin positions (WRITTEN over four candidates). The stop object: the fresh gears of a
    window position, which are the line's two-class teeth at scale j.
  - Next: RC (session134.md section 5): the carried covering of a ray; which w leave infinitely many positions free
    of every carried gear, and whether those positions reach the window.
- 2026-12-12, session 135, line S (`work/S/session135.md`; kernel `proofs/LineSK96Sink`, 11 theorems, audit 1281
  lines, 0 errors). The wall made by the four stops, and one child.
  - W1: the four stop objects (K92 to K95) are one object, the gears q >= 5 with q | M^2 - 1 and q^2 <= M + 1 at one
    center, all at once; windowFree and levelFree n are its emptiness (WRITTEN). W2: C1 to C26 fall into six shared
    edges (fixed modulus, locality, depth, products, once, fresh) and five independent constraints; every edge leaves
    untouched what follows a strike. W3: two mirror walks align iff the level column lies on the tooth (K64); the only
    alignments at every base are the level pair and the unit pair; gears block primality, never alignment.
  - Child, the twin sink. PROVED: a strike is a step down the reach graph to the gear's column; twin columns are the
    only end points; every column reaches one; the leg tree of every level of every base holds one.
  - Check: 0 of 20000 columns without a twin sink; depth at most 2 below 20000 (predicted 4 to 7: FALSE AS STATED;
    square law: depth 3 starts at |x| >= 121,268); 20 leg trees (n <= 10, k = 1, 2) all hold a twin column, 17 end at
    members <= 19.
  - No converging law: the end of the walk is forced and unblockable, its height is not. Next: SH, the sink height of
    a row.
- 2026-12-12, session 136, line S (`work/S/session136.md`; kernel `proofs/LineSK97Floor`, 30 theorems, audit 1303
  blocks, 0 errors). The floor walk.
  - PROVED: every floor walk of level k (prime steps, every column with |x| >= 3^k) ends at a twin column or a floor
    stop (above the floor, not twin, each composite member a product of gears below F_k); floorSink n k fails iff every
    maximal floor walk from the leg column ends at a floor stop; the leg column is never one; levelFree n => floorFree
    n => highSink n => the twin statement; a slot factor +-1 mod N_k pairs with a cofactor in its class and needs a slot
    >= F_k^2; a tower prime's slot is 1 mod N_k again.
  - Check: floorSink at 23 of 23 trees (k = 1, 2 for n <= 10; k = 3 for n <= 3, all legs factored); level-3
    predictions held (3 of 3; one step at n = 1 only); 40 floor stops, each one prime member and one product of 2 to 5
    gears below F_k; 20 in the tower, all rows.
  - No converging law: the stop object is the smooth slot of a tower prime. Next: LW, the largest-row walk (from the
    largest row, step to the largest prime factor each time; does it end at a twin column above the floor at every k).
- 2026-12-13, session 137, line S (`work/S/session137.md`; kernel `proofs/LineSK98Slot`, 21 theorems, audit 1327
  blocks, 0 errors). The slot law.
  - PROVED: T^k(X) +- 2 = (X +- 2) times a square; every row reads X + 2 and X - 2 by its leg ((1, (-3|r)) on the + leg,
    ((3|r), (-1|r)) on the - leg); a gear g in the slot has (g|r) = (2|g), times e(-1|r) when g = 3 mod 4. Where X^2 - 4,
    X + 2 or X - 2 is one gear times a square, cells close: base 3 gear 5 side +, base 11 gear 17 side -, base 3 gear 5
    + leg, base 7 gear 11 - leg. Several gears: joint classes only.
  - Check: 177 rows of bases 1..12 (below 3 * 10^6, levels 1..14), 0 exceptions to the leg law and to 352 slot-law
    pairs; closed cells exactly as predicted; no fixed lower-leg character. Record: floorSink fails at (1, 34), (1, 2600),
    (2, 11); LW FALSE AS STATED (9 of 26 trees end at a floor stop).
  - No converging law: the tower fixes the characters of X +- 2 only, the same at every level. Stop object: the open
    gear (outside X^2 - 4). Next: CL, the 3-power characters of the tower at its rows.
- 2026-12-13, session 138, line S (`work/S/session138.md`; kernel `proofs/LineSK99Reach`, 26 theorems, audit 1358
  theorems, 0 errors). The reach of the tower.
  - PROVED: every fixed character is N = c y^d read at a row (`pow_class`). Order 2: X + 2, X - 2 as explicit squares
    (W, V the products of the lower legs) and the shadow y (3y -+ 1) = y^4, y = T^(k-1)(X). Order 3: 3y -+ 1 = y^3,
    3y^2 - 7 = (y^2 - 2)^3, 9 (y^2 -+ y - 1) = ((y -+ 2)(y +- 1))^3. Order 3^j: z^(3^j) - T^j(z) -+ 1. The root u of order
    3^(k+1) is a 3^j-th power iff 3^(k+1+j) | r - 1. The slot fixes every character of r* modulo g.
  - CL FALSE AS STATED: the cubic characters of X +- 2 and of the lower legs take two values at one row prime over two
    bases (k = 1, r = 19; k = 2, r = 109; k = 3, r = 163). The record's trial reproduced in every count.
  - Check: all roots modulo 906 primes (k = 1, 2, 3), 0 exceptions to every fixed law; every other candidate two values.
  - No converging law: order 2 reaches the slot only jointly over the odd part of a fixed square (base gears, or the
    shadow's gears of the size of T^(k-1)(X)); order 3 does not reach it (norm against ratio). Stop object: the odd part
    of a fixed square. Next: SL, the small shadow.
- 2026-12-13, session 139, line S (`work/S/session139.md`; kernel `proofs/LineSK100Part`, 19 theorems, audit 1377
  theorems, 0 errors, 0 sorryAx). The floor stop as its own part.
  - PROVED: the slot of a tower prime is the other member of its lattice column; floorStop read through the slot
    (`stop_iff`); two-gear floor stops are unique inverse pairs mod N_k (`inv_unique`, `pair_sign`); a floor stop stays
    one level to level (`stop_up`); 4 * 9^k + 1 prime is a floor stop (`cell_stop`); a prime slot holds no gear below
    F_k (`twin_slot_gear`); L99.5 on the - leg (`pow_level_minus`).
  - Check: windows k = 1, 2, 3: 12 / 4 / 3, 16 / 12 / 15, 28 / 32 / 47 (twin / floor stop / third kind), as the record
    point; inverse pairs, transitions, teeth: 0 exceptions; 177 rows: 33 / 93 / 51, no law fails at a row. SL decided
    (level 1 only). FALSE AS STATED: the separating statement (base 1, - leg, level 1, r = 17, shadow J = {19}); my X
    clause (base 9 and base 5 remove 89 on the - leg); my J (level 2, bases 1 and 2, J inside the floor).
  - One object: the four stop objects are the floor split s = sigma A B of the slot. Found: the depth law (least depth
    of the slot gears attained twice), MEASURED k = 1..4, 306 slots, 0 exceptions.
  - No converging law: the laws reach A only through a complete J. Stop object: the depth profile of the floor-stop
    slot. Next: DL, the depth law in the kernel (valuation in (Z/N_k)*/{+-1}) and on the 93 floor-stop rows (is a slot
    gear of depth d a row of the same base at level d).
- 2026-12-13, session 140, line S (`work/S/session140.md`; kernel `proofs/LineSK101Depth`, 16 theorems, audit 1393
  theorems, 0 errors, 0 sorryAx). The walk read by depth, base left out.
  - PROVED: the depth law (`depth_pair`, `least_twice`), two gears (`two_depth`), the members of a column have the
    column's level as depth (`member_level`, `member_level'`, `gear_level`), 36x^2 + 1 has slot the two members of x
    (`member_prod`), strict descent in the window (`step_down`), the floor-cell step to the floor columns of level
    k - 1 (`floor_col`, `cell_walk`).
  - Check: D1 2,964 slots, D2 2,070, D3 2,964, D4 2,514 steps, all 0 exceptions; least stay 23, least rise 83;
    k = 6, r = 19,123,127 stays at level 6 then drops to 0; 1,009 window walks (k = 1..4) all end below their start;
    rows rise outside the window (r = 13,751, level 1, ends at level 3). Peer counts, DL second half and table X
    direct reading reproduced. Shapes: 560, 0 exceptions; the floor-cell families are the order-1 shapes; 19 of 19
    shape walks ending at level k - c end at a member column. FALSE AS STATED: my LT clause (least w < 200; e = 20,
    w = 208).
  - Stop object: twin columns of the lattice of level e as walk ends (a walk ending at level e gives twins >= F_e;
    every e <= 30 has one). Next: the reverse step, from a twin column of level e to the tower primes (36x^2 + 1, the
    shapes of order c at level e + c) whose slot holds one of its members, and whether every window walk ends below
    its starting level.
- 2026-12-13, session 141, line S (`work/S/session141.md`; Part 3 of `work/S/unstick_S.md`; kernel
  `proofs/LineSK102Keep`, 3 theorems, audit 1396 theorems, 0 errors, 0 sorryAx). The unstick round on C19-C32 and the
  stop objects of sessions 128 to 140.
  - Weak points: [L] the level read from a given object (12 of 14 sections), [A] two members or legs at one base (7),
    [T] the teeth of a fixed prime (6; the reverse walk is the strike set, a re-reading), [S] (4), [M] (4), [C] (3).
  - Selected: the keep tree of a base. PROVED `keep_gear`, `keep_both`, `keep_step` (a kept step costs F_k).
  - Test (26 trees, n <= 12 at k = 1, 2, and (34, 1), (2600, 1)): floorSink gate passed; keepSink != floorSink at 5
    trees; KS2 FALSE AS STATED (keepSink <=> a row with a prime slot at every tree); 10 kept steps, 0 exceptions to
    `keep_step`; one kept walk of length 2 at (5, 2).
  - Next: the prime slot of a row read with the alignment at the same base (is the slot a row of n on the opposite
    leg; instances (2, 1) no, (8, 1) yes); the trees at k = 3 for kept walks of length >= 2.
  - Record point (session 142): KS2 is false at the 26 trees and true at level 1 from base 35 (230 of n <= 3000);
    the length-2 walk at (12, 1), 21943 -> 593 -> 17, is added; the kept steps number 43 with prime legs as rows,
    10 without. The two next tests above are dropped (a re-derivation of C25, and a bigger table).
- 2026-12-13, session 142, line S (`work/S/session142.md`; kernel `proofs/LineSK103Shallow`, 6 theorems, audit 1402
  theorems, 0 errors, 0 sorryAx). The mechanism of the keep tree.
  - PROVED: a slot of depth k splits as D * E with both parts at depth k; a single shallow prime power in E has its
    exponent divisible by 3 (`pow_keep`, `shallow_single`, `slot_single`); KW1(b) as first stated FALSE AS STATED
    (7^3 = 343 = 1 mod 18). The two teeth (`slot_tooth`): the column x reaches the twin column z iff
    x = -z mod |1 - 6z| or x = z mod |1 + 6z|.
  - Level 1, n <= 3000 (gate 2,601 / 230 / 169 passed): of the 230 keep-only bases 209 have a one-step walk, 20 two
    steps, one three (n = 474); every walk printed in `work/S/session142c_out.txt`. 0 exceptions to the shallow-part
    laws over 7,634 slots (42 shallow parts are single cubes or a sixth power).
  - The reach of a twin column is carried by the row's column, not by n mod q (class 41 mod 71 has no reaching base
    <= 3000 and is reached at n = 3023 and 18643; FALSE AS STATED for the range). The excess reach where q divides a
    leg is K82's cross-leg step (0 exceptions). Mirror: 124 of the 230 meet across legs, 107 by a prime leg.
  - The five level-2 stops (n = 1, 2, 7, 8, 9): D = 1 at every prime where a walk stops (MEASURED; corrected in
    session 143: the row 29717551 at n = 2 has D = 757 and steps to 757).
  - Converging question: no law forces it; the keep tree is ROOT as a route (its gap is the split of the leg).
  - Next: the residue 2 of a leg modulo each row of the other leg (L* + L'* = 2): is it carried by one row (a kept
    cross step, r* = 2 mod d) at every level where neither leg is prime? A statement one base refutes.
- 2026-12-13, session 143 (`work/S/session143.md`; `work/S/unstick_S.md` Part 4, sections 11 to 15). The unstick
  round, part 4, on C33 and the stop object of session 142.
  - Record points applied to `session142.md`: D = 1 at the five level-2 stops is MEASURED, not decided by KW1 (n = 2,
    row 29717551, D = 757); 15 of the 17 mirror meets without a prime leg are C6 instances (K76, K77), n = 1163 and
    2755 (z = 3) are the open cases; the session 142 next test is dropped (re-derivation of C12, K82).
  - Chain by strength: highSink n is the weakest one-base statement on record. PROVED (K104 `high_reach`): highSink n
    iff its reach form at one base. Six reverse arrows FALSE AS STATED at one level, each with its instance; the rest
    OPEN. WRITTEN: highSinkV n on the odd Lucas transfers, between highSink n and twinUnb.
  - Blocked-model filter: the one unshared input on record is the window certificate; C27 to C33 reject, C16/C17 pass
    (F-a: 0 exceptions at j = 1..5; F-b: non-twin all-deep centers above F_k^2 exist, 386 and 20 below 10^5).
  - FT (the keep tree is complete for deep ends) FALSE AS STATED: 7 of 8 trees in hand; level 1, n <= 3000: 157 of
    the 169 bases without keepSink have a twin column of level >= 1 in the full reach tree R_1(n); 0 of 777
    shortest paths are prime-kept; ends up to level 7 (n = 1660, (183707, 183709), in its own window); 561 of 777
    in their own window; 12 bases with no deep end. Mechanism: a subproduct d of a member's gears lands on a column
    whose other member 2 - d* carries the deep twin member (7^6 at (2600, 1); 5 * 13 * 47 at (34, 1)). Law ZS
    WRITTEN: 3^k + 1 prime factors give a proper divisor +-1 mod N_k.
  - The session 142 verdict stands for keepFree n; it does not transfer to highSink n read by depth.
  - Next: DP, "no twin column of level >= k in R_k(n) implies none of level >= k + 1 in R_(k+1)(n)", gate the 12
    level-1 bases with no deep end; pre-register first.
- 2026-12-13, session 144 (`work/S/session144.md`). deepFree n in the chain, and the test DP.
  - PROVED (`proofs/LineSK105Deep`, audit 1406 lines, 0 errors, sorryAx 0): `deep_high` (deepFree n => highSink n),
    `deep_size`, `level_deep` (levelFree n => deepFree n). WRITTEN: keepFree n => deepFree n. The reverses next to
    deepFree n are FALSE AS STATED at one level ((34, 1) and (1, 2)) and OPEN between the unbounded statements.
  - DP FALSE AS STATED, as predicted: all 12 level-1 bases with no deep end in R_1(n) have a twin column of level >= 2
    in R_2(n) (trees complete at n = 23, 69, 184, 377, 422; the other seven cut at 300 s, each with deep ends
    found). n = 23: R_2(23) complete, 12,351 signed columns, twin row 1621 | T^2(138) + 1 (column 270, level 3).
  - First deep ends: nine twin rows of the level-2 legs (distance 1; C3), three cofactor slots (n = 856, 1078, 2353;
    a* (2 - b*) = (2a* - 1) +- 6x, K82 `slot_shift` with the factors swapped). P2 (composite or detour only) FALSE
    AS STATED. Deepest end found: level 14, column 2 * 3^14, in R_2(550).
  - Next: TI, the tower inclusion creach m_(k+1) m_k (gate: the five complete level-2 trees, k = 1); pre-register
    first, with whether K50-K105 decide it.
- 2026-12-14, session 145 (`work/S/session145.md`). The covering bound B_k(n): the least size of a column the full
  reach tree R_k(n) misses.
  - Record points: TI FALSE AS STATED (primes-ce: R_2(23), R_2(69) complete without m_1); the deep-only tree is not
    complete for deep ends.
  - PROVED (`proofs/LineSK106Cover`, audit 1411 lines, 0 errors, sorryAx 0): `cover_tooth`, `miss_factor`,
    `cover_link`, `cover_deep`, `cover_free` (deepFree n when, at unboundedly many k, a twin column of level >= k
    lies below B_k(n)).
  - Measured on 25 complete trees and the 3,000 level-1 trees: B_2 = 389, 1536, 15652, 37330, 23061 at n = 23, 69,
    184, 377, 422. The run is filled from above through teeth, opened by a partner at layer 2 or 3 (the first layer
    is deep), completed by composite divisors at layers 10 to 16; B is of prime kind or product kind. M1, M3, M4:
    0 exceptions. LA (each leg's own tree covers the run) FALSE AS STATED at (2600, 1), all five level-2 trees and
    2,008 of 2,065 level-1 bases.
  - Filter: reject. Left for deepFree n by covering: t_k < B_k(n) at unboundedly many k; its part "t_k exists for
    every k" implies twinUnb.
  - Next: the side bound B(L) of one leg member, read from L's split (gate: the seven trees where LA applies);
    pre-register first, with whether K50-K106 decide it.
- 2026-12-14, session 146 (`work/S/session146.md`). The detour: leaving level k and coming back, read in the class
  group G_k = (Z/N_k)^*/{+-1} = Z/3^k (log base 5). No kernel file.
  - Record point: on S145, (a) "t_k exists for every k" is the open statement restated; (b) stays OPEN; the side-bound
    test is not run.
  - Stops (26 at the six trees (34,1), (2,2), (7,2), (8,2), (9,2), (11,2); every stop of 3,000 level-1 trees): each
    member's class sequence is a minimal zero-sum sequence, at most 3^k factors (Law ZS, Davenport). 0 exceptions.
  - Return law RZ: a column of level < k re-enters level >= k exactly through a class-0 divisor of a member, and must
    when a member has >= 3^k prime factors. 0 exceptions (155,573 forced members at level 1). Partner law: on a
    shortest walk each step leaves through the partner of the member it entered by (the cwalk step).
  - RT (every shortest detour lands straight on the twin column) FALSE AS STATED at n = 368 and 7 more of the 97
    level-1 bases with a deep end only by detour; every failure is a partner tail. Holds at the six trees.
  - Filter: reject. Left: at unboundedly many k, a column of level < k in R_k(n) whose class-0 divisor or partner
    chain lands on a twin column of level >= k (deepSink restated through the detour).
  - Next: the partner chain of a return (gate: the eight failing level-1 bases and the six trees); pre-register
    first, with whether K50-K106 decide it.
- Session 147 (`work/S/session147.md`; `work/S/unstick_S.md` Part 5, sections 16-20). No kernel file.
  - Record point on S146: ST and RZ WRITTEN; RT FALSE AS STATED; the filter rejects RZ (Sh2, Sh4, Sh5); the
    partner-chain test (Sh2) is not run.
  - Filter first: deepSink through R_k(n), covering (b), RZ, the partner chain and ST are rejected. The section 14
    selection passes (P1), but no earlier session used P1 in a step.
  - BS (WRITTEN): a prime q = +-1 mod 3^(v+1) divides a level-v leg for exactly 3^v base classes mod q on each side
    (u of order 2 * 3^(v+1) or 3^(v+1), where 6r = u + 1/u).
  - LNC: at the landings 3, 12, 18, 45, 72, 1860 and 688902 of the 14 gate bases, no member is carried by the
    tree's own base or by a column of the walk. The second member is under a leg iff it is prime; the two base
    sets are joined only by the centre 6y.
  - OWL (a nearest deep twin of R_k(n) lies in its own window) FALSE AS STATED at k = 1: n = 232, 354, 2209, 2628
    of the 97 bases. OWL- (some own-window deep twin) FALSE AS STATED at 232: 192 = (1151, 1153) is its only one.
  - Next: idea 16a(i), the cube-root window on the shared centre (the BLS test with the tower factor
    F = 2 * 3^(v+1)). Run it at the out-of-window landings 192, 612, 798, 1668, 1860, 688902 and 1871130, and
    pre-register the side condition as a law on y's offset from the window edge.
- Session 148 (`work/S/session148.md`; `unstick_S.md` section 21). Kernel: K107 `regime_two` (LineSK107Band).
  - A divisor of a level-k leg below F_k^3 is prime or a product of two leg primes. The certificate's band.
  - TT (WRITTEN): in the band, an all-deep member is composite iff w = y / 3^v lies on a tooth (p+ at abN + e(a + b),
    p- at abN + (b - a)). 0 exceptions on 173 level-1 and 1097 level-2 members.
  - FW and CW FALSE AS STATED at all seven out-of-window landings; wide, CW FALSE at 93 of 140 pairs.
  - A walk step is a level-0 certificate: it supplies 6, at the landed member only. Walk-named level-v bases are
    residue coincidences (landings <= 612).
  - Next: the base on y's double tooth (S(p-) x S(p+) mod p- p+), read as a real number against the walk's objects
    (idea 16b(ii)). Pre-register first.
- Session 149 (`work/S/session149.md`; `unstick_S.md` section 22). Kernel: K108 `tooth_glue_iff` (LineSK108Glue), built and audited by the manager after the session's build was stopped for low memory (`session149_axioms.txt`).
  - Record point: `session148_axioms.txt` holds the manager's audit of K107 (propext, Classical.choice, Quot.sound).
  - K108: a level-v tower point on y's double tooth exists iff 1 + 6y divides a level-v right leg and 1 - 6y a
    level-v left leg, at any two bases (CRT). With T odd: iff both members are all-deep at v.
  - DTO (a fixed offset from a walk object to the least double-tooth base) FALSE AS STATED at levels 1, 2, 3, as
    predicted: (232, 192) and (354, 1668); (354, 612) and (2, 18). The least base is a function of y alone.
  - Alignments of a left leg with a right leg are forced at every deep column of every level, composite members
    included (60, 105, 282 = T(12)/6). The certificate (window, or band off the teeth) is what the alignment leaves.
  - Next: the aligned columns of a tower point in its band, read against the deep teeth; first the tower points
    b = 3^e and 2 * 3^e at level 1, which lie in the band of their own level 1 + e (unstick_S.md idea 22a(i)).
- Session 150 (`work/S/session150.md`; `unstick_S.md` Part 6, section 23). No kernel file.
  - Record point: `session149_axioms.txt` holds the manager's build and audit of K108.
  - 22a(i) FALSE AS STATED at b = 6 (46547 = 89 * 523 not deep at level 2): depth at the tower point's own level is
    not forced by b's 3-adic size.
  - The partner's depth read in the tower's field K_1 = Q(theta), theta^3 = 3 theta - 1: legs are norms
    T(X) +- 1 = N(X -+ theta); a member is all-deep iff it is a norm (up to inert cubes).
  - The aligned cone A_1 (Q = -6ab + 3ac - 3b^2 + 3c^2 = 0) is a conic's worth of twisted towers 6y = A m^3 + B m,
    both members deep on every line (the integer tower is one line; 6y = 3m^3 - 3m is another).
  - EM (every level-1 twin on A_1) FALSE AS STATED at 192, 798, 1668, 1860, 688902, 1871130 and 7140, 12873, 38577,
    122682; holds at 3, 12, 30, 33, 147, 27717.
  - Next: EMU at 192 first: N(xi) = 6y + 1, N(eta) = 6y - 1 with xi - eta = 2 epsilon for a unit epsilon.
- Session 151 (`work/S/session151.md`; `unstick_S.md` section 24). Kernel: K109 `proofs/LineSK109Window.lean`
  (`deep_window_twin`, `cone_window_pair`, `cone_window_prime`), built and audited here (`session151_axioms.txt`).
  - D(X) = N(1 - Z) + N(1 + Z) = 2 + 2 sum e_(2j)(Z), Z = X/theta. A_1 is a quadric cone; A_2 has degree 8.
  - EW (<=) PROVED (K109 + splitting). EW (=>) MEASURED: every window twin of level >= v is on A_v, v = 1 (3, 12, 18, 30,
    33, 45) and v = 2 (18, 45, 72, 135, 270, 333, 378, 432); every non-twin window point has a member divisible by 3.
  - The twisted tower S(x) = 3x^3 - 3x: S^v(m) -+ 1 are norms from K_v for every v, m (written). Level 2: twin 186588 at m = 3.
  - Next: EW (=>) at v = 3 (window 25921, K_3 of degree 27).
- Session 152 (`work/S/session152.md`; `unstick_S.md` section 25). No kernel file. Record: the manager added K109 to
  LineSAxioms.lean (1413 lines, 0 sorryAx).
  - Lines in A_v: r, s = r - 2/V with equal characteristic polynomials except the constant (LCR).
  - Level 1: lines only through 0 (LA1); window = rulings T (3, 33), S (3, 12, 30), 7-line 3m(m^2 - 7) (3, 18, 45;
    also 87, 147, 333, 465).
  - Level 2: 0 of 2698 window points on a line through 0; no line through any of 104 searched window points (LR FALSE
    AS STATED at v = 2, all eight columns). 18, 45, 135, 333 lie on A_1; 72, 270, 378, 432 not in the twist box.
  - LMAP: N_2(X -+ theta_2) = N_1(T(X) -+ theta_1) for X in O_1; no window point lies in O_1.
  - Next: conics inside A_2 through a window point.
- Session 153 (`work/S/session153.md`; `unstick_S.md` section 26). No kernel file. Record: the manager's independent
  check of the 7-line, its level rule and LMAP is written in `session152.md` section 11.
  - Conics: CQR (two roots in quadratic extensions with equal characteristic polynomials but the constant); CAX (the axis
    has Tr(1/U) = 0, every v).
  - Level 1 in closed form: A_1 = {z_0^2 = N(z_1 + z_2 omega)}, points d (N(beta), eps beta^2) (CE1); on a ruling
    c = A d^3 - 3 N(beta) d, A = (a + b)^2 or 3(a - b)^2 from beta^3 = a + b omega (CR1); conics d phi(beta_0 + m beta_1)
    (CP1); the parabolas through 30 carry 18 (level 2).
  - Level 2: no conic through 104 searched window points (CW2 FALSE AS STATED in the boxes); the parabola along a tower
    axis certified absent mod 2 at a window point of every column (CPR FALSE AS STATED at v = 2).
  - Next: the level-2 analog of CE1, E in the isotypic coordinates of K_2 = Q + Q(omega) + Q(zeta_9).
- Session 154 (`work/S/session154.md`; `unstick_S.md` section 27). No kernel file. Record: the manager's independent
  check of CE1, CR1, the four rulings, the 30-to-18 parabolas and the column-45 certificate is written in
  `session153.md` section 11.
  - RN: N_(K2/K1)(1 +- Z) = sigma +- delta, sigma = 1 + 3(z^2 - N(g)), delta = z^3 + 3z - 3N(g)z + Tr(eta g^3), with
    gamma = g xi + conj (every v, written).
  - RCN / UCN: where sigma is a unit of norm 1, Z is in A_v iff delta/sigma is in A_(v-1), same members; CE1 at v = 1.
    RCR1: on sigma = 1, delta = 3d - A d^3 with A = X^2 or 3Y^2 in K_(v-1), X^2 + 3Y^2 = 4N(beta)^3.
  - The slice alpha = 0: sigma never a unit on its 108 rows (N_1(sigma) = 127, -53, 9433, 289, 13789, -2969): SNF and
    SNF' FALSE AS STATED. MAP (one Galois image for both members) FALSE AS STATED.
  - Off the slice, 68 window points have sigma a unit of norm 1 and lift the A_1 points of 18, 45, 135 and 1297; the 18
    with sigma = 1 are one orbit, beta = 1, d = theta_1 - 1, delta = 3u - lambda u^3 with lambda = 2 - theta_1 (LIFT18).
  - Next: the lift set; which units d of O_1 and which A = 2 -+ c_k put 3d - A d^3 on A_1 (idea 27-i), pre-registered.
- Session 155 (`work/S/session155.md`; `unstick_S.md` section 28). No kernel file. Record: the manager's independent
  check of the member identity on 2698 rows, the slice N_1(sigma), the 68 unit lifts and LIFT18 is written in
  `session154.md` section 11.
  - LDK: F(d) = 3d - lambda d^3 is the cube map x -> x^3 read through mu d = x - x^-1 (mu^2 = -lambda), every v.
  - LTW: F_2(m(1 + theta)) = F_1(m)(1 + theta); A_2 carries the S^2 tower, members S(S(m)) -+ 1 (twin at m = 3,
    1119527, 1119529, level 2, beyond the window).
  - LCU_S (MEASURED, [-8, 8]^3, 0 exceptions): off the tower L is +-1, +-s_1, +-s_2 (sine ratios, trivial pair) and
    +-(theta_1 - 1) (column 18). The brief's list of ten in [-3, 3]^3 lacks +-s_1 = +-(0, 1, 1), +-s_2 = +-(1, 1, 1).
  - LCU FALSE AS STATED for the T-type: d = (-4, -2, -3), N = 37, members -487, 489. LCUR: no line or conic through
    theta_1 - 1 in L. 45 and 135 are not reached at beta = 1.
  - The window point theta_1 - 1 = 1 - lambda is a sine ratio of the conjugate set L' (a cross-point); 1 - lambda_v gives
    a twin of level v at v = 1 (17, 19) and v = 2 (107, 109).
  - Next: the cross-point law LXP, F_v(theta_(v-1) - 1) in A_(v-1) for every v, from the Dickson coordinate (idea 28-i).
- Session 156 (`work/S/session156.md`; `unstick_S.md` section 29). No kernel file. Record: the manager's check of S155,
  the manager's error in the list of ten (14 stands) and the manager's LXP computation at v = 3 are written in
  `session155.md` section 11.
  - LTW at every v (PROVED, written): s^(v+1) = s^(v)(1 + theta_v), so s^(v) = (1 + theta_1) ... (1 + theta_(v-1)); the line
    Q s^(v+1) lies in A_v, members S^(v)(k) -+ 1, every twin on it of level >= v. At v = 3, s^(3) = (1,1,1,1,1,0,0,0,0)
    with the characteristic polynomial of the S153 tower W' and N_2(1 + k s^(3)) = 1 + S(S(k)).
  - LEQ: the lift is a square condition on the relative discriminant in O_(v-1) and a cube condition in Q(zeta_(3^v));
    gated at v = 2 on the S154 lifts (18 at sigma = 1, 45 at sigma = (-53, -60, -39)).
  - LUP_3 OPEN: no lift of the 254 A_2 rows of 135, 270, 378, 432 (sigma = 1, z in [-2, 2]^9; 129 units, z in
    [-1, 1]^9; no exact square); the forward route (beta a root of unity, d in [-2, 2]^9) gives only trivial pairs and
    (487, 489), (3889, 3891).
  - LXP FALSE AS STATED at v = 3 (D = 8829650), also over the 162 sine-ratio units.
  - Next: the RCR1 families forwards, beta of small relative norm, w = 3N(beta) d - A_beta d^3 in A_2 (idea 29-i).
- Session 157 (`work/S/session157.md`; `unstick_S.md` section 30). No kernel file. Record: the manager's LTW check at
  w = 1, 2, 3 is written in `session156.md` section 11.
  - EW => at v = 3 has instances: Z_135 = (0,0,0,1,0,0,0,-1,0,0,0,-1,0,1,0,0,0,0,0,0,-1,0,0,0,1,0,0) has
    N(1 - Z) = -809, N(1 + Z) = 811; Z_270 = (0,1,1,0,0,0,0,0,-1,0,0,0,0,0,0,0,-1,0,0,-1,0,0,0,0,0,0,1) has -1619, 1621
    (exact degree-27 norms; T2(1 - Z) = 243). None for 378, 432 with T2 <= 300 (all 27 cosets).
  - Method: 1 - Z in the coset {pi in P : pi = 2 mod Q} of PQ, enumerated completely by T2; gated at level 2 (63, 144).
  - Neither point is a UCN lift: sigma has norm -53 * 4159 and 109 * 757. The relative norm maps A_v onto
    H_(v-1) = {N(sigma - delta) + N(sigma + delta) = 2}, sigma = 1 mod 3 (LHN).
  - Next: the H_2 fibre of 135 and LEQ without the unit condition (idea 30-i).
- Session 158 (`work/S/session158.md`; `unstick_S.md` section 31). No kernel file. Record: the manager's check of Z_135,
  Z_270 and their sine forms, and the manager's short-form scan, are written in `session157.md` section 11.
  - Signed sums of at most six cosines (complete for each pair by meet in the middle on the coset condition): window
    points at v = 1, 2, 3, at v = 3 for 135, 270, 378, 432, 837, 1188, 1755 (7 of 14). At v = 4 none on any of the 26
    window twins of level >= 4: LSF6 FALSE AS STATED at v = 4. The four-term form (56295009 forms) and the product form
    (c_i - c_j)(c_k + c_l) (55379643 forms) are empty at v = 4.
  - The five four-term points: v = 1 the tower 2 s^(2); v = 2 and 270 triple products s_3 s_11 c_13 and -s_9 s_12 c_4;
    135 and 837 sums of two sine products.
  - Mechanism: a member below F_v^2 bounds the mean of log|1 -+ Z_J| by 2 log F_v / 3^v; sparse forms cannot hold it.
  - Next: unit steering at v = 4 for 1620 (a short generator of P times a cyclotomic unit chosen by the log-embedding
    lattice), idea 31-i.
- Session 159 (`work/S/session159.md`; `unstick_S.md` section 32). No kernel file. Record: the manager's check of the six
  level-3 forms and of the mean-log caps is written in `session158.md` section 11.
  - P above 9719 in K_4 is principal: three six-term generators of exact norm +-9719 (T2 = 1053).
  - Unit steering (sparse generator times a cyclotomic unit by Babai toward the constant target, moves of at most two
    reduced steps, congruence by discrete logarithms): at v = 3 it refinds window points for 135, 270, 378, 432, 837;
    none new; near-misses with cofactor 3 at 675, 1188, 2727. At v = 4 for 1620 no window point (smallest cofactor
    4.68 * 10^21): LST FALSE AS STATED for the family.
  - Mechanism: the per-embedding Babai error of the log-unit lattice (1.82 at v = 3, 3.11 at v = 4) exceeds the mean-log
    cap (0.376, 0.153); window points cancel their logs across embeddings.
  - Next: descent on f = Sum log|2 - eps pi_J| over the unit steps, gated on 1188 and 1755 at v = 3 (idea 32-i).
- Session 160 (`work/S/session160.md`; `unstick_S.md` section 33). No kernel file. Record: the manager's check of the
  three level-4 generators and of 163, 647 is written in `session159.md` section 11.
  - Beam descent on f = log|N(2 - eps pi)| over the reduced cyclotomic unit steps, with the congruence tested at every
    state. The gate holds (1188: 3 window points; 1755: 5).
  - 675 has 8 window points of A_3 (LDS3 PROVED by instance). The descent also reaches 1620, 2322, 2727 (W 256),
    2943, 3483 and 3510. **EW => at v = 3 holds for all 14 window twins of level >= 3** (exact instances, S157-S160).
  - At v = 4 for 1620 there is no window point at W 64, T 60 nor at W 256, T 150: a floor f = 23.65 > log 9721. The
    smallest congruent cofactor is -20899 * 14127254549; cofactor primes are 3 or = +-1 mod 243.
  - Next: the two-sided descent at v = 4 (x = eps pi and y = eps' rho, mirrors about 1), idea 33-i.
- Session 161 (`work/S/session161.md`; `unstick_S.md` section 34). No kernel file.
  - Record: the manager's check of S160 is written in `session160.md` section 11. The windowFree reading is written in
    `line_S_construction.md`: the converging statement implies windowFree; the converse needs EW => at every level.
  - Gate: 39 distinct level-3 images; the members are kept on all 2698 rows; 68 unit-sigma rows. 3 | N(delta) holds on
    exactly the twin rows (lambda-adic, PROVED).
  - LCD (PROVED): the image's prime pair is the point's pair restricted; its class is the point's class mod 3^v.
  - LPP is FALSE AS STATED for the points on file. The level-2 points of 107 and 269 fill all nine classes, so their
    images fill all three; the A_1 points on file are in one. At step 3 -> 2 the class matches at 135, 270, 432 and
    fails at 378.
  - Next: decide C_1(107) and C_1(269) exactly from CE1/CR1 (idea 34-i).
- Session 162 (`work/S/session162.md`; `unstick_S.md` sections 35-37). No kernel file. Record: the manager's check of
  S161 is written in `session161.md` section 11.
  - The read of sections 21-34: the weak point is [P], the prime pair and its two generators two apart (11 of 14
    sections). Every construction since S157 takes the pair as input.
  - LINK (the manager's candidate, PROVED for every v): the class of a window point is an orbit of 3^v double-tooth
    base residues mod p(p + 2). The double tooth and the prime pair are one object.
  - Selection: the window base orbit, with LDF (PROVED; 2008 of 2008): the two tower legs of a double-tooth base factor
    through Z with one shared mu, the right cofactor the mirror of the left. TSB: the tower step carries the orbit to
    the image class.
  - Next: UQS, the index of the cyclotomic-unit image in F_(p+2)* at the window members of levels 1-3.
- Session 163 (`work/S/session163.md`; `unstick_S.md` section 38). No kernel file. Record: the manager's check of
  S162 (LINK, LDF) is written in `session162.md` section 12; UQS stays OPEN, not run.
  - Gate reproduced exactly on 1918 of 1918 rows (656 images; 556 / 90 / 10 with 1 / 2 / 3 z).
  - KCI, A2E, FG1 PROVED for every level: in Z = z + gbar zeta + g zeta^-1 the fibre of A_v over an image (sigma, delta)
    is the set of integral points of a genus-1 curve (an unramified cubic cover of E: 3m^2 = F(z)).
  - No producer law could be pre-registered: T1-T4 blocked on the reading rows (first blocking row
    Z = (-4, -2, 0, 0, 3, 2, -1, -3, -3)). The 584 test rows were not touched.
  - Next: idea 38-i, the level-1 fibration as the model (CE1 as a multisection; chord and tangent relations).
- Session 164 (`work/S/session164.md`; `unstick_S.md` section 39). No kernel file. Record: the manager's check of
  S163 and the four lifts are written in `session163.md` section 9.
  - Level 1: the cone's lines d Z_beta are the fibres of w = u/z^3 (norm 1, degree 3) on every fibre C_delta (RUL);
    CE1 = (d, beta) -> (fibre delta(d), member w_beta of the pencil) (CEF). The (17, 19) fibre over delta = 18 is
    complete within N(beta) <= 100000 (5 points: x, -2x, x + R_0, x + 2R_0, x + 3R_0).
  - CHL / CHL+ PROVED for every level (Weil reciprocity): chord third points lift; integral ones are points of A_v.
    Checks 60 + 1268 + 504 (the pre-registered test on the 584 rows), 0 failures; 16 new integral points of A_2.
  - No level-2 producer: the norm-one function u^2/n^3 has degree 6 (PN6) and is a square only at kappa = 0.
  - Next: idea 39-i (the pencil of u^2/n^3 inside one fibre).
- Session 165 (`work/S/session165.md`; `unstick_S.md` section 40). No kernel file. Record: the manager's check of
  S164 is written in `session164.md` section 10.
  - The level sets of w = u/ubar are planes P_beta = {z + t Y_beta}; on them a = Phi(1 - z, t), b = Phi(1 + z, -t)
    with one binary cubic form, and the plane maps to the images with degree 6 (PLN, PROVED every level). A K_1-root
    of the 39-i polynomial is a point on the plane over the same image (PRL, PROVED).
  - 39-i(i) (pre-registered) held: 248 test points + 518 reading points, no second root of P in K_1.
  - Unit plane: A_2 is one equation in (z, t); the cone slice carries the S- and T-towers (the columns' conjugate);
    off the cone each hyperbola xy = kappa carries one twin point up to the mirror (UHY, pre-registered, held on file
    and in [-5, 5]^6, 26 twin points). TPB FALSE AS STATED (class N_1(B) = 127 holds both pairs at one g).
  - Next: idea 40-i (the horizontal line of class 14, g fixed).
- Session 166 (`work/S/session166.md`; `unstick_S.md` section 41). No kernel file. Record: the manager's check of
  S165 and the answer to idea 40-i (12 lines, no producer line) are written in `session165.md` section 9.
  - The goal test. DSC PROVED (covol O_v = 3^((3^v(2v + 1) - 1)/4)); WCV PROVED: Vol(W_v)/covol(O_v) <= e^-103.5 at
    v = 5, the sum over v >= 5 below 10^-45; the per-embedding sizes cross at v* = 4.07.
  - Level 1 complete within N(beta) <= 10^6 (19 points up to Galois and mirror, 10 twin points; the same at 10^4).
    Gate passed (factor 1.15 on the total, 8.4 on the twin mean).
  - Estimate (lattice step HEURISTIC): about one window point in all at v = 4; 2 * 10^-53 per window twin at v = 5.
    Outcome against the converging statement from v = 5 (generic); only cyclotomic points (members +-1, +-3) are known
    in the window at every level.
  - Next: bandOpen (an aligned column of the band (F_v^2, F_v^3) off every deep tooth; K107 with TT), its goal test
    (band twin counts at v = 1..5), then DT2 (no aligned band column has both members on a tooth).
- Session 167 (`work/S/session167.md`; `unstick_S.md` section 42). Kernel file `proofs/LineSK110Tooth.lean` (23
  theorems, built clean, audit 1441 lines with no sorryAx, `work/S/session167_axioms.txt`). Record: the manager's check
  of S166 and the unconverged level-1 local factors (limits 6 and 3; E_1 = 30.5, gate ratio 1.6) are written in
  `session166.md` section 9; the manager's band table and the four DT2 columns in `session167.md` section 1.
  - K110: `deep_two` (an all-deep number below F_v^3 is a prime or a product of two primes +-1 mod N_v); TT both ways
    (`toothP_comp`, `toothP_of_deep`, `toothM_comp`, `toothM_of_deep`); the band certificate (`band_cert`,
    `band_conv`); TZF (`tooth_strip`, `zone_twin`: a tooth lies within o + 1 of its origin o N, and an aligned column
    outside every strip is a twin column); `bandOpen`, `band_open_iff`, `band_twin_unb`.
  - DT2 FALSE AS STATED at v = 1, 2, 3 (y = 660, 14697, 17640, 629370). DSO (PROVED, written): the origins of a double
    strike are equal or adjacent; equal origins are integer right triangles (hypotenuse = offset, area = origin), two
    double positions per triangle at every level, oN + h and its mirror oN - h (mirror added in S168).
  - Next: ZAL at v = 3, 4, 5 (every zone segment o <= N/8 holds an aligned column; predicted 0 empty segments). Its goal
    test passed: aligned zone columns 5, 21, 148, 860, 5135 at v = 1..5, all twin columns, estimate within a factor 1.2.
- Session 168 (`work/S/session168.md`; `unstick_S.md` section 43). Kernel file `proofs/LineSK111TowerBand.lean`
  (8 theorems, built clean, audit 1449 lines with no sorryAx, `work/S/session168_axioms.txt`).
  - Record: the manager's check of S167 is in `session167.md` section 9: ZAL held at v = 3, 4, 5 (0 empty segments),
    and DSO (ii) is corrected to two double positions per triangle, oN +- h.
  - The producer test (outcome B): no construction on the record yields depth at a growing level with rho bounded.
    - K111 `band_tower`, `band_twist`: both towers leave the band from level 3.
    - Closed forms (written): rho_d -> infinity for both towers.
    - The own-level law (written): T(3^L u), u in {1, 2, 4, 5}, lie below F_L^3 at every L, with depth at level 1 only.
      Own-level depth occurs at the rate of chance: 7, 2, 2, 0 at L = 2..5.
    - LMAP: no point beyond the integer tower; its size law is MISSING.
    - WCV holds with F^3 as written: e^-93.4 at v = 5.
  - Next: OLE, the test pre-registered in `session168.md` section 8.5. Run the S157 coset enumeration on 2970 and
    128520 (L = 2), 1259388 and 3776868 (L = 3), and 12991752 and 1592622 (L = 4). Predicted: points at L = 2; none
    within B_L for at least one column at L = 3, 4. (S169: not run; as written it cannot return FALSE AS STATED.)
- Session 169 (`work/S/session169.md`; `unstick_S.md` section 44). No kernel file. Record: the manager's check of S168
  is in `session168.md` section 12, with the corrections applied in place (7-line count, the estimate 2.4 to 2.5, the
  child of OLE struck, the test of 8.5 not run, the shadow reworded, the cone count).
  - Gate of the manager's points 4, 6, 7 reproduced (`session169a.py`): least double-tooth bases 168, 97165, 362947,
    934 and three own; 16 twin and 3 tooth columns of 19; the cone counts 13, 43, 113-114, 292-293, 720-726 and the 19
    own-level all-deep columns identical (S170 record).
  - Coupling devices (eight) read together. Produced couplings have degree 3^v (DGB) or are automatic (DTA) or composite;
    diverging couplings (slot, edges, mirror) are the open statement in another coordinate.
  - Ideas with goal tests: FBD converges (about 0.59/k^2 per base; 15, 3, 1, 0, 0 hits at k = 1..5 over n <= 200);
    PRD gives DGB and no twins; MIR is bandOpen in the mirror coordinate. None selected.
  - Unit index (the congruence part of the two-unit equation): 1 at the eleven prime members (S170 record) of the six OLE columns; 65 of
    76 members at L = 1, 375 of 376 at L = 2.
  - Next: OLE2, pre-registered in `session169.md` section 7.5. For 2970 and 128520, solve u pi + u' rho = 2 completely
    in the units of Q(zeta_27)^+ (rank 8) for each of the 9 prime pairs: Baker-Gyory bound, LLL reduction, complete
    enumeration. Predicted: a solution for both. Breaking instance: a column with no solution (then OLE is FALSE AS
    STATED there).
- Session 170 (`work/S/session170.md`; `unstick_S.md` section 45). Kernel K112 `LineSK112GearMirror` (6 theorems,
  audit 1455 lines, 0 sorryAx). Record: the manager's check of S169 is in `session169.md` section 11; eleven prime
  members of the six OLE columns; one-divisibility events 270, 183, 112, 58, 46 (two-event columns 28, 8, 2), reading
  unchanged; 19 columns; 41-i and 42-ii struck as run.
  - Gate: hold-out 147 (128, 19) at L = 2 and 744 (708, 36) at L = 3 reproduced; square condition 0 exceptions.
  - Twenty objects: SIGHTED square condition and certificate through 6y (0 exceptions, decide only); PARTIAL root, edge,
    class counts (omega; miss 1 and 4 square teeth), B base N_L (misses 13 of 19, 21 of 36), B base 6, fixed witnesses
    (4 tooth columns pass), strips (one-sided); BLIND depth, towers, A_v points, unit index, band sizes.
  - Tooth gears: 4, 7, 11, 14, 21 at L = 1..5; strike mass 0.315, 0.107, 0.033, 0.0115, 0.0039 (bound summable);
    tooth share 10/31, 19/143, 36/732, 64/3969, 143/26195, about 1.3 * 3^-L.
  - Next: ZLO(L) at L = 3, 4, 5, pre-registered in `session170.md` section 7.3: list the own-level aligned columns in
    every zone segment 1 <= o <= N/8. Predicted: no empty segment at L = 4, 5; at most 2 at L = 3. Breaking instance:
    an empty segment at L = 4 or 5.
- Session 171 (`work/S/session171.md`; `unstick_S.md` section 46). Kernel K113 `LineSK113DeepLine` (9 theorems,
  audit 1464 lines, 0 sorryAx). Record: the manager's check of S170 in `session170.md` section 11; ZLO(3..5) holds
  (manager); the band endpoint convention.
  - Gate in own code: 8 trees exact.
  - The side tree: PW, WU PROVED; SL1 FALSE AS STATED (5 of 14 sides; 1978 of 4991 at level 1); SL2 FALSE AS STATED
    (every gate side with Omega >= 3; 2531 of 2676 at level 1); SL3 0.355 to 0.483; web bound about d^0.14.
  - (b): B_4 >= 89319, 80007, 89453 > t_4 = 1620 at n = 1, 2, 7 (bounded walks, lower bounds); K113: (b) carries no
    twin content.
  - Next: ZLO(6), pre-registered in `session171.md` section 8.2: the 546 zone segments at L = 6, each with an
    own-level aligned column. Predicted: 0 empty, least count >= 10. Breaking instance: an empty segment.
- Session 172 (`work/S/session172.md`; `unstick_S.md` section 47). No kernel file. Record: the manager's check of S171
  in `session171.md` section 12 (K113 rebuild and audit agree; residue route to (b) fails its goal test, COMPUTED;
  "prime webs" is the union of W(q) over the primes of L; ZLO(6) an instance).
  - The box is deepLine; `line_S_construction.md` section 13 rewritten, C44 added.
  - Goal test of deepLine (`session172a.py`): twin columns of level >= j up to 10^7: 280557, 93304, 30942, 10367, 3417,
    1139, 370 (j = 0..6), share 3^-j within 4%; t_1 .. t_6 recomputed, 0 differences; E_j(t_j) = 0.21 to 3.10.
  - Unstick across R, Y, S: every line's stop is absent below the square of a free gear range on the ray; what is left
    is the covering (line R's FW exception).
  - Next: T172, pre-registered in `session172.md` section 5.4: the ray machine's longest struck run J_j(q) for j = 0, 1, 2
    and q = 5..29 over full periods. Gate: J_0 = 1, 4, 6, 10, 17, 24, 33, 42. Predicted: |J_j - J| <= 0.25 J at
    q = 11..29 (P1) and J_1(29) < 45 (P2). Breaking instance: a (j, q) outside the band, or J_1(29) >= 45.
  - Record (S173): the manager checked session 172 independently (`session172.md` section 10). RFW stays OPEN and T172 is
    not run: a full-period scan decides no general step, and RFW is the known run-bound route.
- Session 173 (`work/S/session173.md`; `unstick_S.md` section 48). No kernel file. The origin object on the ray, at every
  gear at once.
  - Construction (WRITTEN, with COMPUTED checks at j <= 6, `session173a.py`):
    - the u-line sublattices; the dilation by 3^-j; the Bezout form and the class law of the offsets;
    - the division map (0 exceptions of 78); the level period L_q and the lift (0 exceptions; K95);
    - the fold; the level step (0 exceptions of 3606).
  - The run from the origin at j = 1..6: 83 struck columns, all members factored; 33 with one real striker, 8 of them
    two-prime teeth above range 29. R_j(q) is first certified at q = 5, 11, 29 for j = 1, 2, 3 (60 of 60 certified
    entries are twin columns).
  - Candidates: FOLD and ORUN are restated. LIFT (3^(L_q) > q^2), HOME (18 M_z + 1 > z^2) and COL (the count converges,
    about 3.0) fail. ORB passes, but is a run bound below the known order. ORL passes, but requires w_j <= j^3. None is
    selected.
  - Shadow: the carry, S75's stop read on the ray. C45 added.
  - Next: no statement is pre-registered. The open object is the teeth of the carry at the origin (`session173.md`
    6.2; `unstick_S.md` 48-i, 48-ii).
  - Record (S174): the manager checked session 173 independently (`session173.md` section 9); the leg-prime law is
    written with the strict distance (C45).
- Session 174 (`work/S/session174.md`; `unstick_S.md` section 49). Kernel K114 `LineSK114Cap` (7 theorems; audit 1471
  lines, 0 sorryAx; `session174_axioms.txt`).
  - CAP, PROVED: for M >= 361 and 0 < K < M^2 some gear p with p^2 <= M does not divide K (`cap`); every prime
    5 <= p <= n dividing K > 0 with n >= 19 gives K >= (n + 1)^4 (`cap_four`, Bertrand halving). Instances
    `cap_le` (HOME), `cap_lift` (LIFT), `cap_union` (the lift composed with a home image). Threshold exact: 333
    failing M in 25..360; 0 exceptions at the largest M per floor(sqrt M) = 19..1000.
  - Goal tests (`session174a.py`): 48-i(i) fails (the class of a closing gear on the run is the gear itself; the
    Bezout form restated); 48-i(ii) fails (the carry mass at a free range grows like 2 ln(ln sqrt M / ln q): 0.664 to
    1.531 at q = 29, levels 1..6); 48-ii(i) fails (decided by K95 `meets_pm`: forced gears block the orbit, 16 of 23
    gears 5..97; the open side is COL); 48-ii(ii) fails (`cap_union`).
  - C46 added. Left by the cap: the residue-avoiding run (the window, the run-bound route, not aimed at), the
    class-controlled member, primality (restated).
  - Next: no statement is pre-registered. The open object is the class-controlled member read against C46
    (`session174.md` 6.2).
- Session 175 (`work/S/session175.md`; `unstick_S.md` section 50). No kernel file (audit unchanged, 1471 lines).
  - The class lemma CL, PROVED (written; C47): for Q >= 5, if every prime divisor of u - 1 and u + 1 is +-1 mod Q, then
    Q | u; at Q = N_k it is K94 `aligned_three`, `twin_level`. 515 cases at Q <= 120, 0 exceptions.
  - Goal tests of the class door (`session175a.py`): (a) the towers fail (K89 `window_tower`: class plus size only at
    18 and 198; HEURISTIC, one tower's twin count converges, tail after k = 4 below 0.005); (b) the A_v door gives no
    route (window twins 6, 8, 14, 26, 61, 127; tension with the generic count from v = 4); (c) no class modulus above
    N_j on record, and CL makes a larger modulus the window at that modulus.
  - Protocol on the three ways (run, class, primality): every idea restated or failing; none selected. Shared shadow:
    the self-strike field of the level (rows p = N_j a + e, strikes +-a mod p, own column then mirror).
  - Next: no statement is pre-registered. Open on the part alone: EW (=>) at v = 4; the tooth complex of order 3 (an
    all-deep number below F_v^4 is a prime, a two-prime or a three-prime tooth, the analogue of `deep_two`); the
    self-strike field built in its own coordinate at level 1.