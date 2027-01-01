# Theory tree (clean room)

## Project profile

- Tree file: this file. Branch documents and scripts: `work/` (one folder per node).
- Root question: are there infinitely many twin primes? The answer's form, in the owner's
  words: "a known object we can point at and say 'this is always in the window, because the
  machine works this way, and nothing the machine does can prevent it'".
- Vocabulary: `MACHINE.md`. One word per object. Engine, valves, manifold, exhaust; window,
  section, stretch; gear, tooth, strike, opening, column, member; copy, leg, twin node; field
  ids as in the fields explorer.
- Evidence: PROVED (proof or kernel name); MEASURED (range, exception count); FALSE AS STATED
  (statement and instance); OPEN (statement and next test). Exact computation and certificates
  before sampling. Only statements for every machine size count as results.
- Compute: 20 cores, 16 GB, memory is the limit. No sub-agents unless the owner asks.
- Standing directions: `CLAUDE.md`, `OWNER.md`.
- Index of prior results: `knowledge/INDEX.md`. Check the cards a node names before testing, so
  no test is repeated.
- Law register: laws on the cards keep their names. New laws made here are numbered C1, C2, ...
  in this file.

## The tree

- **ROOT.** Infinitely many twin primes. OPEN.
  - **W. The window statement** (the owner's boxing). For every prime q the window (q, q^2]
    holds a twin. Sufficient for the root (PROVED, the frame). OPEN.
  - **R. The RANGE statement** (the owner's target). For every machine q some copy
    (30j - 1, 30j + 1) in (q, q#] has both legs prime. Equivalent to the root. OPEN at K:
    "for every twin node s >= 29 the least twin node t above s exists and satisfies
    t + 2 <= s#". Cards: range_proof, range_generality_ledger, range_line_map, range_kernel,
    range_kernel2, theory_tree.
    Every arrow below K is PROVED (chain listed in `work/R1/chain.md`). K: OPEN. Next test:
    the gear-column node R.1 below, worked in depth.
    - **R.1 Gear columns** (2026-11-21). Spawned by the seven refuted fixed-object families
      (c.xxxix: W_E0, band, mirror, H_zone, W_c, universal column, three-lift): each family had a
      fixed size; this one grows with q. Object: the gear column of gear p is column p, the pair
      (6p - 1, 6p + 1). Gear p never strikes its own column (p | 6p). Gear h strikes column p
      exactly when 6p = +-1 (mod h).
      Statement GC_q: for the prime q, some gear p with p <= q < 6p - 1 has its column open
      (both legs prime). Both legs are below 6q + 2 <= q^2, so the column is decided by machine
      q alone, and GC_q gives RangeStatement q (twin (6p - 1, 6p + 1), lower leg > q, upper
      leg <= q^2 < q#).
      Pre-registered prediction: GC_q holds for every prime q in [7, 10^8], 0 exceptions. Open
      gear columns p_1 < p_2 < ...: the largest ratio p_{i+1}/p_i over p_i >= 100 is below 2;
      over all p_i >= 2 it is below 6. Refuted by: a prime q >= 7 with no open gear column in
      ((q + 1)/6, q], i.e. consecutive open gear columns a < b with a prime in [6a - 1, b - 1].
      Child if refuted: R.1.a, the same with p any column (not only a gear), i.e. a twin in
      (q, 6q].
      Gate: the script reproduces Lemma 27(c) (revealed gears 7..79 are 7, 11, 13, 79) and
      Lemma 27(d) (twin nodes in [29, 199]). Gate passed.
      RESULT: GC_q MEASURED for every prime q in [7, 10^8], 0 exceptions (91,120 open gear
      columns to 10^8). Ratio clause FALSE AS STATED: 137 -> 283 has ratio 2.0657 > 2. Largest
      ratio overall 2.4286 (7 -> 17); above 10^7 it is 1.00071.
      GC_q: a located object, the gear columns in ((q + 1)/6, q]. MEASURED for every prime q
      from 7 to 10^8, 0 exceptions. OPEN. Next test: R.1.2 and R.1.3 below (the three-tooth
      law and the three-tooth machine as its own part).
      `work/R1/gear_columns.py`, `work/R1/gc_1e8.txt`, `work/R1/chain.md`.
      - **R.1.1 Mutual strikes between gear columns** (2026-11-21). Spawned by R.1: which gears
        close a gear column, and does the closed column's gear strike back. Statement: for
        primes 5 <= h < g, if h strikes column g and g strikes column h, then h <= 11 and
        g <= 67. Mechanism: g | 6h +- 1 with 6h + 1 < 6g gives 6h + e2 = c g with c in 1..5;
        h | 6g + e1 gives 6g + e1 = d h; eliminating g, h (c d - 36) = c e1 + 6 e2, a nonzero
        number of size at most 11. Prediction: the exhaustive list for g <= 10^5 has every pair
        with g <= 67, and the list equals the finite list the elimination gives. Refuted by any
        pair with g > 67. Child if refuted: recheck the elimination (c = 6 case).
        RESULT: PROVED for every machine size, law C1. Kernel
        `GearColumnMutual.mutual_strike_bound`, `mutual_strike_list`,
        `mutual_strike_list_real` (`C:/dev/primes/proofs/GearColumnMutual.lean`, standard
        axioms only). Exact list (5, 29), (5, 31), (7, 41), (7, 43), (11, 13); exhaustive
        search to g = 10^5 gives the same five. PROVED. A law of the gear columns.
      - **R.1.2 The three-tooth law** (2026-11-21, owner's step 1). Pre-registered.
        Statement A: for a prime h >= 5 and every integer p, h divides p(6p - 1)(6p + 1)
        exactly when p = 0, +u_h or -u_h (mod h), u_h = 6^-1 mod h; the three residues are
        distinct. For h = 2, 3: h divides p(6p - 1)(6p + 1) exactly when p = 0 (mod h).
        In the gear's own parameter: +-u_h = +-c_h (mod h) with c_h = (h + 1)/6 for
        h = 5 (mod 6) and c_h = (h - 1)/6 for h = 1 (mod 6); c_h is the column that has h as a
        member.
        Statement B (window law): for p >= 7, the gear column of p is open and p is a gear
        (p, 6p - 1, 6p + 1 all prime) exactly when no prime h with h^2 <= 6p + 1 divides
        p(6p - 1)(6p + 1).
        Prediction: both hold; numeric check p <= 10^6, 0 mismatches. Refuted by any p with the
        two sides different. Child if refuted: the exact hypothesis (smallest failing p).
        Kernel: both in a new module `GearColumnThree`.
        RESULT: PROVED for every gear, laws C2 and C3. Kernel `GearColumnThree.three_teeth`,
        `three_teeth_distinct`, `one_tooth`, `tooth_c_five`, `tooth_c_one`, `window_law`
        (standard axioms only). Numeric: A over every gear <= 2000 and residue, 0 mismatches;
        B for 7 <= p <= 10^6, 0 mismatches. `work/R1/three_tooth.md`.
      - **R.1.3 The three-tooth machine** (2026-11-21, owner's step 2). Pre-registered.
        Coordinate: the number p. Rows: the gears h <= Q; row h painted at p = 0 (mod h) for
        h = 2, 3 and at p = 0, +c_h, -c_h (mod h) for h >= 5 (field `gearcol` in the twin).
        Predictions: period Q#; openings per period 2 * prod_{5 <= h <= Q} (h - 3), so 4 of 30
        at Q = 5, 16 of 210 at Q = 7, 128 of 2310 at Q = 11, 1280 of 30030 at Q = 13; mirror
        p -> -p (about 0, and about Q#/2 within a period); no home: p = 0 is struck by every
        row, and every p != 0 is struck once the machine holds the prime factors >= 5 of
        p(6p - 1)(6p + 1), so no position is open at every machine size. Refuted by a count or
        a period different from these.
        RESULT: PROVED by argument (`work/R1/three_tooth.md`), every prediction exact at
        Q = 5, 7, 11, 13, 17: least period Q#; openings 4, 16, 128, 1280, 17920; mirror about
        0 and Q#/2; p = 0 struck by every row, p = +-1 struck exactly by rows 5 and 7; no
        position open at every size. Not yet in the kernel.
      - **R.1.4 GC_q as a window statement** (owner's step 3). Rows taking part: h <= H(q) =
        isqrt(6q + 1). Window ((q + 1)/6, q] against period H(q)#; table for q = 7, 11, 13,
        101.
        RESULT (table in `work/R1/three_tooth.md`): q = 7, 11, 13, 101 have H = 6, 8, 8, 24,
        period 30, 210, 210, 223,092,870, window length 6, 9, 11, 84, open gear columns in the
        window {2, 3, 5, 7}, {3, 5, 7}, {3, 5, 7}, {23, 47}.
        Thresholds, corrected 2026-11-21 (owner; `work/R1/thresholds.py`, compared against the
        largest prime <= H, every integer q <= 10^6): the rows meet the window for the last time
        at q = 184, so they are clear of it from q = 185, first prime q = 191. A window gear can
        strike a row's column by size for the last time at q = 7552 (clear from 7553); the last
        actual back-strike is at q = 7156 (row 199, window gear 1193 = 6*199 - 1). The earlier
        211 and 7753 compared against H itself and were wrong.
      - **R.2 The struck run** (2026-11-21, owner). Pre-registered.
        Law R.2.0: for every q >= 185, GC_q fails exactly when every p in ((q + 1)/6, q] is
        struck by a row h with h^2 <= 6q + 1, i.e. the window lies inside one struck run of the
        three-tooth machine with rows up to isqrt(6q + 1). Prediction: holds for every integer
        q in [17, 20000]; fails only at q = 8..16 (measured, `thresholds.py` (d)). Proof: law C3
        and the fact that a prime p > (q + 1)/6 has p^2 > 6q + 1 from q >= 185. Kernel.
        RESULT: PROVED for every q >= 185, law C4, kernel
        `GearColumnRun.gc_fails_iff_struck_run` (with `gc_iff_fixed`, `window_prime_sq`).
        Exact check for every integer q in [7, 20000]: the law fails exactly at q = 8..16
        (primes 11, 13) and holds at q = 7 and at every q from 17 to 20000.
        - **R.2.1 One row alone** (owner's step 1). Pre-registered: row h >= 5 strikes
          jh - c_h, jh, jh + c_h. Its longest struck run is 3 for h = 5, 7 (c_h = 1: the run
          jh - 1, jh, jh + 1) and 1 for every h >= 11; rows 2 and 3 have longest run 1.
          Mechanism: two struck neighbours x, x + 1 force 6 to be a difference of two of the
          tooth values 6x in {0, 1, -1} shifted, so h divides one of 1, 4, 5, 6, 7, 8. Four
          struck in a row need four distinct residues in three teeth. Refuted by any prime
          h >= 11 with two struck neighbours. Child if refuted: the exact list of exceptions.
          Kernel.
          RESULT: PROVED for every row, law C5, kernel `GearColumnRun.row_no_two`
          (h >= 11), `row_run_le_three` (h >= 5), `row_five_run`, `row_seven_run`,
          `row_small_no_two` (rows 2, 3). The neighbour obstruction is exactly h | 1, 4, 5, 6,
          7 or 8. Numeric: every row h <= 2000 (303 rows), longest run 3 for 5 and 7, 1 for all
          others, 0 mismatches.
        - **R.2.2 Pairs of rows** (owner's step 2, session 4 deliverable 3). Pre-registered.
          Rows 5 <= h < k, struck set = struck by h or by k, runs taken cyclically over the
          period hk. Mechanism: inside a run each row's struck positions are pairwise
          non-adjacent (C5) unless c = 1, and two struck positions of one row at distance d
          need d = +-c or +-2c (mod row) (tooth differences). Predicted rule:
          L = 2 when c_h, c_k >= 3 (both rows >= 17);
          L = 3 when one row is 11 or 13 (c = 2) and the other has c >= 3;
          L = 6 for (11, 13) (teeth -2, 0, 2 of both rows interleaved);
          for a row with c = 1 (5 or 7) and a row k with c_k >= 2: L = 5 when 4 = +-c_k or
          +-2c_k (mod k), else 4; (5, 7) computed.
          Test: every pair of primes 5 <= h < k <= 300, exact over the period. Refuted by any
          pair off the rule; child: the exact alignment table for the failing class.
          RESULT: 1770 pairs, 0 off the rule; (5, 7) gives L = 8. The rule in rows: L = 8 for
          (5, 7); 6 for (11, 13); 5 for 5 or 7 with k = 11, 13, 23; 4 for 5 or 7 with any other
          k >= 11; 3 for 11 or 13 with k >= 17; 2 for h, k >= 17. PROVED for every pair, law C8
          (`work/R1/stretch_pairs.md`); kernel for the gap lemmas and the class h, k >= 17
          (`GearColumnRun.row_no_gap_two`, `row_no_gap_four`, `pair_run_le_two`,
          `pair_run_two`); the classes with 5, 7, 11, 13 by argument plus the exact check.
          Next test: R.2.3, triples of rows.
        - **R.2.4 The generator** (session 5, deliverable 1). Pre-registered.
          Statement G: for a prime row h >= 5 and every integer d, some x has row h striking
          both x and x + d exactly when h divides (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2).
          Mechanism: 6x and 6(x + d) both lie in {0, 1, -1} (mod h), so 6d is a difference of
          two of them. Consequence S: a row h > 6d + 2 never strikes x and x + d; so a row
          h > 6(L - 1) + 2 (in particular h > 6L + 2) strikes a struck run of length L at most
          once. Regimes: sparse (rows above 6L + 2, at most one strike per run), dense (rows at
          most 6L + 2). Prediction: G exact for every row h <= 500 and every 1 <= d <= 600;
          the GC window is in the dense regime for every acting row at every q (sizes at
          q = 191, 1009, 7553). Refuted by any (h, d) off G. Kernel.
          RESULT: G exact for rows 5..500, d 1..600 (0 mismatches). PROVED by argument, law C9;
          consequence PROVED by argument (6L < h + 4 already suffices). Kernel
          `GearColumnRun.pair_generator`, `sparse_row`, `sparse_run` (`GearColumnGen.lean`,
          compiled 2026-11-22, standard axioms, no sorry). Rows by distance: d = 1: 5, 7; d = 2: 5, 7, 11, 13;
          d = 3: 5, 17, 19; d = 4: 5, 11, 13, 23; row 5 at every d. The pair table follows
          (`work/R1/session5.md`). The GC window is dense for every acting row: largest row
          over 6L + 2 is 31/956, 73/5048, 211/37766 at q = 191, 1009, 7553.
        - **R.2.5 Kernel for the pair classes with 5, 7, 11, 13** (deliverable 4): (5, 7) and
          (11, 13) by exact decision over 35 and 143; 5 or 7 with k >= 11: no run of 6, and a
          run of 5 only for k = 11, 13, 23; 11 or 13 with k >= 17: no run of 4; the runs of 4,
          5 and 3 exist.
          PROVED, kernel (2026-11-22, standard axioms, no sorry): `GearColumnRun.pair_5_7_le`,
          `pair_5_7_run`, `pair_11_13_le`, `pair_11_13_run` (finite checks in
          `GearColumnGenCheck.lean`, Boolean strike `strB` on naturals carried back by
          `struck_nat_iff`), `pair_small_k_le_five`, `pair_small_k_five`,
          `pair_small_k_run_four`, `pair_small_k_run_five_exists`, `pair_mid_k_le_three`,
          `pair_mid_k_run_three` (`GearColumnPairClasses.lean`). Law C8 is now in the kernel
          for every class.
      - **R.4 Stretches as the unit** (session 5, deliverable 2). Pre-registered.
        Stretch(h) = positions [s_h, s_h'), s_h = (h^2 - 1)/6. E(h) = open gear columns in it.
        Statement W: for q >= 185, GC_q holds exactly when the end piece [lo, s_a') of the
        stretch of row a (lo in it), the full stretches of the rows strictly between a and b,
        and the end piece [s_b, q] of the stretch of row b (q in it) hold an open gear column
        between them. Test: compare with GC_q directly for every q in [185, 10^5].
        Stretch-length law: l(h) = s_h' - s_h = g(2h + g)/6 with g = h' - h, and 4 | l(h).
        Kernel. Empty stretches: list every h <= 5000 with E(h) = 0; prediction: only small
        rows, including 17, 29, 31, 37. Worked: first striker of every position at h = 17 and
        29, 31, 37. Residue form of an empty stretch: row k >= 5 strikes position s_h + i
        exactly when k divides (h^2 + 6i - 2)(h^2 + 6i - 1)(h^2 + 6i), so the stretch's
        pattern under the rows below is fixed by h^2 mod k for each k < h; row 2 strikes every
        even i (s_h = 0 mod 4).
        RESULT: W exact for every q in [185, 10^5] (0 mismatches); at q = 1009 the window is the
        end piece 169..227 of row 31, the stretches of rows 37..71, the end piece 888..1009 of
        row 73. Length law PROVED by argument, law C10 (24 | h^2 - 1), 0 mismatches to row
        5000; kernel `GearColumnRun.stretch_length`, `sq_sub_one_24`. Empty stretches to row 5000: 33 rows, from 17 to 3467; the
        prediction "only small rows" is FALSE AS STATED (refuted at h = 3467, length 2312).
        Their gap to the next prime is 2 in 25, 4 in 5, 6 in 3. Residue form PROVED by argument;
        kernel `GearColumnRun.struck_iff_triple`, `stretch_row_residue`. Worked instances in `work/R1/session5.md`:
        the stretches of 29, 31, 37 lie in one struck run 138..282, the 137 -> 283 gap of
        R.1. Next test: R.4.1, the empty stretches with g = 2 (h, h + 2 twin rows): which
        residues h^2 mod k of the rows below cover the odd positions of a stretch of length
        2(2h + 2)/6.
      - **R.5 Carry-over** (session 5, deliverable 3). Pre-registered.
        Gear-5 lock (card gear5_lock, law 1): in a maximal struck run of a machine with row 5,
        row 5's count in the run is its maximum over phases. Prediction for the three-tooth
        machine: holds (row 5 has open residues 2, 3 only; the flanks pin s = 3 or 4 mod 5),
        and changes: maximal runs have L = 0, 3, 4 (mod 5) only; the residual
        L - m_5(L) = 2 floor(L/5) + [L = 4 mod 5]; the slot 29|31 is gone (p = 0 mod 5 is
        tooth 0). Test: every maximal struck run over the full period, rows {2, 3, 5..Q} and
        {5..Q}, Q = 7..19. Holder law (card theory_tree g108): for a fixed stretch the set of
        rows that are sole strikers of some position can only shrink as rows are added.
        Prediction: holds verbatim (adding a row only adds strikes). Test: every maximal run of
        machine Q, followed through Q' = next primes up to 29.
        RESULT: gear-5 lock HOLDS, PROVED by a four-case argument (`work/R1/session5.md`),
        0 violations in every maximal run of Q = 7..19 with and without rows 2, 3 (286,720
        runs at Q = 19). Changes: maximal runs only L = 0, 3, 4 (mod 5); phase pinned to
        s = 3, 4 (mod 5); residual 2 floor(L/5) + [L = 4 mod 5]; slot 29|31 gone (openings
        p = 2, 3 mod 5 only, members 11|13 or 17|19 mod 30); row 5 holds exactly one flank of
        every opening. Holder law HOLDS verbatim (19,325 runs, 0 violations); rows 2, 3 are
        holders too.
      - **R.6 The uniform coordinate** (session 6, deliverable 1). Pre-registered.
        Statement X: put x = 6p + 1. For every prime row k >= 5 and every integer p, row k
        strikes p exactly when x = 0, 1 or 2 (mod k): the three teeth are three consecutive
        residues of x, the same for every row. Rows 2 and 3 strike p exactly when x = 1 (mod 12)
        and x = 1 (mod 18). Mechanism: 6p - 1 = x - 2, 6p = x - 1, 6p + 1 = x, and k is prime to
        6, so k | p exactly when k | x - 1. Prediction: exact for every row and p (proof), kernel.
        Then restate C2 to C10 in x where it makes them shorter. Refuted by any (k, p) off X.
        RESULT: 0 mismatches (rows 2..400, p in [-2000, 2000)). PROVED by argument, law X:
        row k divides one of the three consecutive integers x - 2, x - 1, x. Kernel statement `GearColumnRun.struck_x` (with `struck_two_x`, `struck_three_x`,
        `struck_offset`) in `GearColumnX.lean`, kernel-checked 2026-11-24 (clean compile, standard axioms, no sorry).
        In x, C2, C5, the gap lemmas and C9 are one sentence: row k strikes x and x + 6d for
        some x exactly when 6d is within 2 of a multiple of k. Table of C2..C10 in x in
        `work/R1/session6.md`.
      - **R.7 Offsets no row can reach** (session 6, deliverable 2). Pre-registered. Lookup
        "island": the two-tooth island of the twin line (card island_witness, objects 5, 7:
        offsets from the q^2 column no gear 5..B can strike at any q; B = 7: i = 5, 10, 12, 17
        mod 35) is the prior object; this node is its three-tooth version, in the stretch frame.
        Offset i of row h's stretch is position s_h + i, x = h^2 + 6i. Statement I: row k >= 5
        can strike offset i in some stretch of a row h > k exactly when one of -6i, 1 - 6i,
        2 - 6i is a nonzero square mod k. So the offsets row k never reaches are the i with
        a = -6i (mod k) such that a, a + 1, a + 2 are each 0 or a non-square mod k (a run of
        three consecutive residues free of nonzero squares). Mechanism: h^2 mod k is a nonzero
        square (k does not divide h) and row k strikes s_h + i exactly when h^2 + 6i is 0, 1, 2
        mod k (X). Prediction: row 5 none, row 7 i = 5, row 11 i = 10, row 13 i = 10, 12
        (mod row); the three-tooth islands are a subset of the two-tooth islands of the same row.
        Combined (CRT): B = 7: one class mod 7; B = 11: one class mod 77 (i = 54); B = 13: two
        classes mod 1001. The reverse direction (every square class is met by some row h) by
        Dirichlet's theorem on primes in a class. Test: the list for rows 5..47 from the rule
        against a direct sweep of every h^2 mod k over primes h < 10^5, 0 mismatches predicted.
        Free island: an island offset of the stretch that rows 2, 3, 5 leave open at that h and
        no row in (B, h] strikes; it is an open gear column. Prediction: no empty stretch holds a
        free island (by construction), and the share of stretches holding a free island rises
        with h for B = 7, 11, 13. Refuted by any free island in an empty stretch (a script
        error) or a falling share. Child if the share is 1 from some row on: the proof that a
        free island always survives.
        RESULT: rule I exact against the direct sweep for rows 5..47 (0 mismatches); PROVED
        both ways (reverse direction: published step, Dirichlet 1837, primes in every unit
        class, Mathlib `Nat.forall_exists_prime_gt_and_eq_mod`). Kernel statements `island_unreachable`,
        `island_reachable`, `island_exact` (`GearColumnX.lean`) and `island_lists`, `island_B11`,
        `island_B13` (`GearColumnXCheck.lean`), kernel-checked 2026-11-24 (clean compile, standard axioms, no sorry). Lists: 5 none; 7: 5; 11: 10;
        13: 10, 12; 17: 2, 4; 19: 1, 17; 23: 8, 12, 16; 29: 2, 8; 31: 12, 17, 21, 24;
        37: 4, 21, 28, 34; 41: 5, 9, 16, 23, 32, 39; 43: 9, 10, 17, 24, 40;
        47: 3, 16, 17, 24, 25, 32. Every three-tooth island is a two-tooth island (13 rows,
        0 exceptions). Combined: B = 7: 5 (mod 7); B = 11: 54 (mod 77); B = 13: 285, 439
        (mod 1001). Free islands, rows 17..5000: none in an empty stretch (0 of 663
        stretches, all three B); share of stretches with a free island at B = 7 rises 0.316,
        0.457, 0.589, 0.719, 0.843, 0.883, 0.899 over the bands 17..99, ..., 4000..5000 (last
        row with none 4931); the rise is FALSE AS STATED for B = 11 (0.143 then 0.123 on
        100..499, 500..999) and B = 13 (0.086 then 0.041; 0.118, 0.100, 0.076 from 2000):
        the B = 13 classes give 0.025 times the B = 7 count, about 0.1 per stretch.
      - **R.8 Runs of empty stretches** (session 6, deliverable 3). Pre-registered.
        Statement R: for q >= 185, if GC_q fails then every stretch the window holds is empty,
        the two end pieces included; so the full stretches inside the window form a run of
        consecutive empty stretches of length F(q), F(q) the number of consecutive prime pairs
        h < h' with q + 2 < h^2 and h'^2 <= 6q + 7. Mechanism: the stretches partition the
        positions, and every position of the window is acted on by all its rows (C3, C4).
        Prediction: PROVED by argument, kernel. Census to row 30,000: predicted a few more empty
        stretches beyond 3467 (at most 10 between 5000 and 30,000) and the longest run of
        consecutive empty stretches stays 3 (29, 31, 37). Refuted by a run of 4 or more.
        Gap 2: for the 25 empty stretches with h' = h + 2 to row 5000, the residues h^2 mod 7,
        11, 13. Null prediction: no one class mod 7, 11 or 13 holds all 25. Refuted by a
        shared class; child: the mechanism that forces it.
        RESULT: R PROVED by argument. Kernel `gc_fail_stretch_empty` (`GearColumnX.lean`),
        kernel-checked 2026-11-24 (clean compile, standard axioms, no sorry). F(q) >= 4 for every q >= 185: PROVED by
        the criterion p_{j+5}^2 <= 6 p_j^2 - 5, checked for every prime 13 <= p_j <= 2.2*10^6
        (0 violations, largest ratio 2.385 at 13) and above 2,010,760 by prime spacing (published
        step: Schoenfeld 1976, a prime in (x, x(1 + 1/16597)) for x >= 2,010,760; not in the
        kernel). F = 4, 9, 23, 71, 1487 at q = 185, 1009, 7553, 10^5, 10^8. So
        GC_q fails at q >= 185 only if at least four consecutive stretches are empty. Census
        to row 30,000: 34 empty stretches (one new beyond 5000: 6791); runs: 27 of length 1,
        [17, 19] and [227, 229] of length 2, [29, 31, 37] of length 3, none of 4; smallest
        E(h) is 3 on [8000, 16000) and 4 on [16000, 30000]. Consecutive open gear columns:
        no b >= 6a for a >= 31, largest b/a = 2.19 at 47 -> 103, so GC_q MEASURED for every
        q in [185, 150,110,020], 0 exceptions. Gap 2: 25 rows to 5000 (26 to 30,000); h^2
        mod 7: 1: 11, 2: 8, 4: 6; mod 11: 1: 2, 3: 6, 4: 5, 5: 6, 9: 6; mod 13: 1: 4, 3: 5,
        4: 2, 9: 4, 10: 5, 12: 5. No shared class (null prediction holds); they share only
        what every gap-2 row has (h = 5 mod 6, h + 2 prime).
        - **R.8.1 No four consecutive empty stretches.** OPEN. Statement: no four consecutive
          prime rows h >= 17 all have E(h) = 0. MEASURED to row 30,000 (longest run 3). With
          R and F(q) >= 4 it gives GC_q for every q >= 185. Anatomy and frame done (R.8.1.1,
          R.8.1.2, session 7; R.8.1.3, session 8; R.8.1.4, R.8.1.5, session 9; R.8.1.7, session 10; R.8.1.8, R.8.1.9, session 11; R.8.1.10, session 12; R.8.1.12, session 13; R.8.1.13, R.8.1.14, session 14; R.8.1.16, session 15; R.8.1.17 correction, protocol, R.8.1.18, session 16; R.8.1.19, session 17). Next test: R.8.1.20.
          - **R.8.1.1 Anatomy of an empty run** (session 7, deliverable 1). Pre-registered.
            Lookup "empty stretch striker": no recorded test. Objects: the runs [17, 19],
            [29, 31, 37], [227, 229] and the stretch after each (23, 41, 233). For each, every
            position p of the stretch open under rows 2, 3, 5 (p = 7, 13, 17, 23 mod 30; in x:
            x = 7, 31 mod 36 and x = 3, 4 mod 5), its first striker k among rows 7..h and the
            member it divides (x - 2 = 6p - 1, x - 1 = 6p, x = 6p + 1). Statement (the closing
            rule, in x): offset i of stretch h is closed by row k exactly when h^2 + 6i = 0, 1, 2
            (mod k), so the closing set of a stretch is fixed by the vector (h^2 mod k) for
            7 <= k <= h; the first striker is the least prime >= 7 dividing (x - 2)(x - 1)x, and
            its member is k m with m = 1 or every prime of m >= k. Predictions: 0 mismatches of
            the rule against direct division on every listed position; rows 7, 11, 13 close at
            least 70% of the positions of each empty stretch; every position closed by a row
            k > 13 in an empty stretch is closed by that row alone (a lone closer). Survivors
            of the stretches 23, 41, 233: x = 3, 4, 5, 6 (mod 7), x = 3..10 (mod 11),
            x = 3..12 (mod 13) by X; prediction: no survivor offset is an island of row 7
            (i = 5 mod 7), since an island is a structural opening and the survivor counts are
            small. Refuted by any mismatch (script error), a non-lone large closer, or the
            share under 70%. Child if refuted: the multiplicity structure of the closers.
            Second test (pre-registered after the first): over all 34 empty stretches to row
            30,000, the load-bearing closures (frame-open positions struck by exactly one row
            11..h). Prediction: every empty stretch holds at least one load-bearing closure by a
            row k >= 11, and the rows that carry row h's own new strike (C6: 6p -+ 1 = h m) are
            empty in at most the 5 cases among the 44 new-strike rows. Refuted by an empty
            stretch with no load-bearing closure.
            RESULT (`work/R1/session7.md`): closing rule PROVED (X in offset form, kernel
            statement `struck_offset`), 158 positions, 0 mismatches; the closing pattern of a
            stretch is fixed by (h^2 mod k) for 7 <= k <= h. First closers k > 13 in the seven
            empty stretches: 25, cofactor m prime in 23. Rows 7, 11, 13 pooled 60/85 = 0.706;
            per stretch FALSE AS STATED (29: 1 of 2; 37: 4 of 6; 229: 28 of 42). Lone large
            closers FALSE AS STATED (13 shared, first 227, p = 8627, rows 37, 191). Survivors:
            23: 103, 107, 137; 41: 283; 233: 9067, 9203, 9277, 9413, 9433; x mod 7, 11, 13 =
            (3,3,8), (6,5,6), (4,9,4), (5,5,9), (6,8,11), (3,10,8), (6,3,10), (3,5,7), (4,4,10);
            per modulus, residues common to all three survivor sets: mod 7 none, mod 11 the
            residue 5 (643, 1699, 56479), mod 13 none (corrected in session 8). No-island prediction FALSE AS STATED (107, 9067, 9277 at the row-7
            island); 5 of 9 at an island of 7 or 13 against 4.3 from island sizes. Stretch 23
            opens at 105 -+ 2, the frame's mirror point. Load-bearing: 34 of 34 empty stretches
            have one; six rest on exactly one (17, 29, 101, 107, 149, 227; corrected in session 8,
            29 was dropped in session 7); share 236/1692 = 0.139,
            1.00 at 17 down to 0.09 at 6791; row h's own new strike is load-bearing in 3 empty
            stretches (19, 229, 277). Closest run of four: 29, 31, 37, 41 with one opening (283).
          - **R.8.1.3 Load-bearing closures as members; the covering condition** (session 8).
            Pre-registered. Lookups "load-bearing cofactor member", "covering condition offsets
            residues": no recorded test. Load-bearing closure: a frame-open position p (rows 2,
            3, 5, 7 leave it) of stretch h struck by exactly one row k in 11..h.
            T1 (record corrections, owner's recomputation). Prediction: the empty stretches
            resting on exactly one load-bearing closure are 17, 29, 101, 107, 149, 227 (six; 29
            was dropped from the session-7 list). Survivor sets S23 = {103, 107, 137}, S41 =
            {283}, S233 = {9067, 9203, 9277, 9413, 9433}: the exact statement is per modulus,
            the set of residues of x common to all three sets. Prediction from the session-7
            table: mod 7 none, mod 13 none, mod 11 the residue 5 is common (643, 1699, 56479),
            so "no residue common to all three sets" is FALSE AS STATED at mod 11.
            T2 (members). Statement M: at a load-bearing closure by row k in stretch h (h' the
            next prime), the two members k does not divide are prime, and the struck member is
            k m with m = k^a q (q prime >= h', a >= 0) or m = k^a (a >= 1). Argument: every
            member is below h'^2; a prime factor of a member other than k is > h (no row 2..h
            but k strikes, and k divides only one member), so it is >= h'; two such factors
            give a member >= h'^2. Owner's prediction: m prime and m > h. Prediction: holds
            except where k^2 divides the struck member, possible only when k^2 h' < h'^2
            (k^2 < h'), so never for h < 113 at k = 11; expected a handful of instances among
            the 236 closures, all at k = 11, 13, 17. Refuted (M) by a composite unstruck member
            or a cofactor with two primes >= h'.
            T3 (shared rows across a run). For [17, 19], [29, 31, 37], [227, 229]: the rows
            load-bearing in two neighbouring stretches, the distance d between the two positions,
            and the C9 tooth relation 6d = t2 - t1 (mod k), t = x mod k in {0, 1, 2}.
            Prediction from the session-7 rows: one shared row, 11 between stretches 31 and 37;
            C9 holds by construction (both positions struck by k). Refuted by a C9 failure
            (script error).
            T4 (covering condition). Four consecutive empty stretches from h (rows h1 = h < h2
            < h3 < h4, h5 the next prime): with x = h^2 + 6j, j in [0, (h5^2 - h^2)/6), every
            frame-open offset j of the union has a row k, 11 <= k <= the row of j's stretch,
            with h^2 mod k in {-6j, 1 - 6j, 2 - 6j} (mod k). Work it at h = 17, 19, 29: per
            frame-open offset, the needed residues of h^2 mod k for each row, the actual
            residue, the actual strikers, and the possible strikers (rows k for which some
            nonzero square residue would strike: j not an island of k relative to h^2; for
            k = h, residue 0). Prediction: the union at 17 has 8 frame-open offsets (session 7),
            at 19 about 12, at 29 13; the offsets with no actual striker are 103, 107, 137 (from
            17 and 19) and 283 (from 29); every frame-open offset has at least 3 possible
            strikers; offsets with exactly one actual striker: 53, 67, 73, 157 at 17. Refuted by
            an offset with a single possible striker (then that offset is the obstruction to
            look at).
            RESULT (`work/R1/session8.md`): T1 holds: six single-closure stretches (17, 29,
            101, 107, 149, 227); common residues of x over S23, S41, S233: mod 7 none, mod 11
            {5} (643, 1699, 56479), mod 13 none, so "no residue common to all three sets" is
            FALSE AS STATED at mod 11. T2: law M PROVED for every h >= 11 (the two unstruck
            members are prime; the struck member is k^(a+1) q^b, b <= 1, q prime >= h'); census
            236 closures, 472 unstruck members all prime, m prime >= h' in 232; the owner's
            "m prime, m > h" FALSE AS STATED at 4 closures, all with k^2 | member and k^2 < h':
            (277, p 12967, 11^2 x 643), (1091, 198823, 11), (2381, 945857, 11, on p),
            (6791, 7688893, 17). Struck member 6p + 1: 95, 6p - 1: 82, p: 59. T3: one shared
            row between neighbouring stretches, 11 from 31 to 37 (163 -> 233, d = 70; 163 -> 277,
            d = 114; teeth 0 -> 2, 6d = 2 mod 11); C9 holds, forced. Row 11 load-bearing three
            times in [29, 31, 37], row 23 twice (157, 257, d = 100). T4: covering condition
            PROVED (X, C3): four stretches from h are empty exactly when every frame-open offset
            j (x = h^2 + 6j) has a row 11 <= k <= r(j) with h^2 mod k in {-6j, 1 - 6j, 2 - 6j}.
            Frame-open offsets 8, 12, 13 at h = 17, 19, 29; unstruck 103, 107, 137 (17, 19) and
            283 (29); single actual striker 4, 6, 8 offsets; fewest possible strikers 2 (p 53,
            73 at 17; 137 at 19), so ">= 3" FALSE AS STATED; no offset with a single possible
            striker. 283 at 29 has 8 possible rows, each off by its residue.
          - **R.8.1.4 Covering vectors** (session 9). Pre-registered. Restated (owner's
            correction): the union length ((h + G)^2 - h^2)/6 and the rows up to h4 both grow
            with h, so a covering count at one h, start class and gap pattern speaks for that h
            only; zero rules out that h, nothing else. Lookup "covering vector residue square":
            no recorded test.
            T1. For h = 17, 19, 29: the residue vectors v = (v_k), k prime in 11..h4, v_k a
            nonzero square mod k (v_h = 0), the frame fixed by the actual h^2 mod 1260, that
            cover every frame-open offset j of the union (some k <= r(j) with v_k in
            {-6j, 1 - 6j, 2 - 6j} mod k). Vector spaces: 41,580 (h = 17), 554,400 (19),
            128,304,000 (29). Prediction: covering vectors exist at all three h (every offset
            has >= 2 possible strikers); a few percent of the space at 17 and 19, under 1% at
            29 (13 offsets). The actual vector is not covering (each run of four has an
            opening). Refuted by zero covering vectors at some h (then that h's four
            stretches are uncoverable by any residues, the child: the obstruction).
            T2. Realisation: a prime h~ realises a covering vector at the same stretch lengths
            when its four stretch lengths equal the run's and h~^2 = v_k (mod k) for every k.
            L1 >= (2h + 2)/3 bounds h <= 3 L1 / 2. Prediction: no prime other than h itself has
            the same four stretch lengths, so no actual h realises any covering vector (and h
            itself realises only its own non-covering vector). Refuted by a second prime with
            the same lengths.
            RESULT (`work/R1/session9.md`, lists `s9_cover_17/19/29.txt`): covering vectors
            exist at all three h: 232 of 41,580 (17), 2157 of 554,400 (19), 691,714 of
            128,304,000 (29); "a few percent at 17 and 19" FALSE AS STATED (0.56%, 0.39%), under
            1% at 29 holds (0.54%). The actual vector covers 5 of 8, 9 of 12, 12 of 13. Nearest
            covering vectors: 17, three rows changed (11: 3 -> 5 with 23: 13 -> 16, 29: 28 -> 13;
            or 19: 4 -> 11, 23: 13 -> 16; or 13: 3 -> 10, 19: 4 -> 1); 19, three rows changed,
            22 vectors; 29, one row changed, 5 vectors (13: 9 -> 1; 31: 4 -> 10; 37: 27 -> 30;
            41: 21 -> 4 or 5), each closing 283. Forced: at 17 every covering vector has
            17^2 mod 11 in {4, 5}. T2: the four stretch lengths pin h (12, 28, 52, 20: 17 only;
            28, 52, 20, 68: 19 only; 20, 68, 52, 28: 29 only; search h <= 3 L1 / 2), so no prime
            realises any covering vector at these lengths.
            CORRECTION (owner, session 10): the rows above h are not free; h^2 = (k - h)^2
            (mod k). With them pinned: covering vectors 0 (h = 17), 0 (19), 7 (29); the only
            one-row change left at 29 is 13: 9 -> 1. The near-miss lists above that change rows
            above h are void (R.8.1.7).
          - **R.8.1.5 The part that does not grow** (session 9). Pre-registered. Lookup
            "window offsets after square periodic": no recorded test. Window: offsets
            j = 0..29 from h^2 (x = h^2 + 6j). Bound: the window lies inside stretch h exactly
            when (h' - h)(h' + h) >= 180; with h' - h >= 2 this holds for every h >= 44, so for
            every prime row h >= 47. Rows 2..7 act through h^2 mod 1260 (18 classes, C11), rows
            11..23 through h^2 mod k (5, 6, 8, 9, 11 nonzero squares); a class is a vector
            c = (h^2 mod 1260, h^2 mod 11, ..., h^2 mod 23), 18 x 23,760 = 427,680 classes,
            each met by primes (Dirichlet). U(c): the frame-open offsets of the window that
            rows 11..23 leave open. Rows above 23 must strike every offset of U(c); by C9 a row
            k > 182 strikes at most one offset of the window, and a row 29 <= k <= 181 strikes
            offsets j < j' both only when k | (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2), d = j' - j.
            Rule (pre-registered): U is a product over rows. For a set S of frame-open offsets
            of a frame class, the number of classes with U(c) containing S is
            prod_k #{nonzero squares mod k outside N_k(S)}, N_k(S) = {t - 6j : j in S,
            t = 0, 1, 2} mod k (CRT: the rows choose their residues independently). Exact
            U-distribution then by inclusion-exclusion. Predictions: the rule matches the
            enumeration of all 427,680 classes, 0 mismatches; the window holds 2 to 6
            frame-open offsets per frame class (session-7 table: 3 to 6 below 60, so 1 to 4
            below 30); U is empty for about 40% of classes; the largest |U| equals the
            frame-open count for most frame classes (rows 11..23 can all miss). For each class
            with U nonempty the rows above 23 strike U one offset per row except at C9
            distances; listed per |U|. Refuted by a mismatch of the product rule.
            RESULT (`work/R1/session9.md`): bound: the window is inside stretch h for every prime
            h >= 43 (failing primes 5, 7, 11, 13, 17, 19, 29, 41). Product rule PROVED (X, CRT),
            0 mismatches over every subset of every frame class, 427,680 classes. Frame-open
            offsets per window 1 to 3 (prediction 2 to 6 FALSE AS STATED). |U|: 0: 195,418
            (0.457), 1: 180,384, 2: 48,834, 3: 3044. Largest |U| = |F| in 17 of 18 frame classes;
            exception h^2 = 169 (mod 1260), F = {9, 19, 25}: forced strike, every nonzero square
            mod 11 lies in N_11(F) = {1..9}, so row 11 strikes one of the three in every class.
            Rows above 23: k > 182 strike one offset each; 29 <= k <= 182 strike two at distance
            d only for the C9 rows (none for d = 1..4; d = 5: 29, 31; d = 10: 29, 31, 59, 61; ...
            table in session9.md).
          - **R.8.1.6 Demand against supply.** Dropped by the owner (2026-11-25): offsets
            against strikes available, 3 per row, is a budget.
          - **R.8.1.7 The phase law; pinned covering; the small rows** (session 10,
            `work/R1/session10.md`). Pre-registered. Lookups "h mod k squared phase band gaps",
            "covering core small rows": no recorded test.
            Phase law PROVED (h = h - k mod k): row k strikes offset j from h^2 exactly when
            (h - k)^2 + 6j mod k is in {0, 1, 2}; for the band h/2 < k <= h4, D = h - k is a
            signed sum of consecutive prime gaps around h, |D| < k, so the band's strikes on the
            union are set by the gaps around h. Check: 1546 pairs, 0 mismatches.
            Pinned T1: rows above h pinned: 0, 0, 7 covering vectors at 17, 19, 29 (at 29: one
            change 13: 9 -> 1; two changes 13: 9 -> 10 or 12 with 17: 8 -> 9; three and four
            changes, 4 more). Rows above h/2 pinned: 0 at 17, 19, 23, 31, 37; 1 at 29 (13: 1).
            Cores (minimal U1 sets no free-row choice closes): 17, 19: {103}, {107}, {137}
            singly (no free rows; U1 the same three positions at both); 23: ten pairs (row 11
            needs {3, 8} at 103, 107, {2, 4..7, 9} at 137, {1, 5, 6, 10} at 163, {1, 10} at
            233, 277); 31: {313}, an island of both free rows 11 and 13; 37: three cores of
            five ({233, 277, 283, 373, 397} and two more). "Smallest core one offset at 23,
            31, 37" FALSE AS STATED at 23 (2) and 37 (5).
            Small rows, h in [41, 397] (66 primes): a covering choice of rows 11..h/2 exists at
            every h, 0 exceptions. Rule: row k closes j exactly when h mod k is in
            C_k(j) = {c : c^2 + 6j mod k in {0, 1, 2}}, |C_k(j)| in {0, 2, 4, 6}, depending on
            j mod k only: 0 mismatches of 155,173. Survivors 559 (equal to the direct sieve at
            every h), closed U1 offsets 4915. Shared by the survivors (PROVED): u = x mod k =
            (h mod k)^2 + 6j, so survival depends on x = 6p + 1 alone (1470 positions, 0
            inconsistent across runs); every margin u in 3..k-1 occurs (k = 11..23); islands
            over-represented among survivors by 1.61, 1.39, 1.24, 1.28, 1.15 at k = 11, 13, 17,
            19, 23.
          - **R.8.1.8 The level ladder** (session 11, `work/R1/session11.md`). Pre-registered.
            Lookup "level ladder threshold pinned": no recorded test. Read (owner): survival
            depends on the position alone, so a covering choice of free rows describes a machine
            with shifted small rows; the ladder measures how many rows must be held at their true
            phase before an opening is forced. Level m holds rows k > h/m (h mod k = h - mk on
            level m) and frees 11..h/m. Monotone (PROVED). No covering choice, h in [17, 400]:
            m = 1: 17, 19, 23 (H(1) = 23); m = 2: 17, 19, 23, 31, 37 (H(2) = 37; 29 covered);
            m = 3: all primes 17..79 but 71 (H(3) = 79); m = 4: 17..89 all, 103, 107, 109, 113,
            131, 139 (H(4) = 139; 97, 101, 127, 137 covered). Predictions: H(1) = 19 FALSE AS
            STATED (23); H(3) in [53, 113], H(4) in [71, 167] hold. Smallest cores at H(m): 7
            (23), 5 (37), 9 (79), more than 16 (139). Band structure: at m = 1, 2, 4 the next h
            gains a free row (23, 19, 37) and is covered; at m = 3 83 is covered with the same
            free rows (G 22 -> 20, |U| 20 -> 17); G at H(m) = 18, 16, 22, 24; no other band
            feature separates H(m) from its neighbours.
          - **R.8.1.9 Robust openings** (session 11). Pre-registered. Lookup "robust island
            position rows": no recorded test. Robust for K: open, and an island of every row
            11..K. The island classes are law I (R.7, session 6; kernel `island_exact`,
            `island_B13`), not a new law; the record below restates them. PROVED: island classes are fixed in j (A_k = {a : a, a+1, a+2 each 0 or a
            non-square mod k}, a = -6j; |A_k| = 1, 2, 2, 2, 3 at k = 11, 13, 17, 19, 23; classes
            j = 10 mod 11; 10, 12 mod 13; 2, 4 mod 17; 1, 17 mod 19; 8, 12, 16 mod 23); robust
            for K = a single core at the level holding rows > K (0 mismatches); a robust position
            forbids a covering choice of rows 11..K (0 exceptions); robust exactly when an open
            x has x = h^2 - a (mod k), a in A_k, for every row 11..K: |A_k| of the k - 3 open
            residues. Measured, h in [41, 397]: robust for K = 11 at 42 of 66 h (24 lack one, up
            to 383), K = 13 at 17 h (19 positions), K = 17 at 1 (h = 281, p = 14303), K = 19, 23
            none. No K is forced at every h. Clue: 10 of the 19 K = 13 positions sit at j = 285
            from h^2, two at j = 439: the offsets that are islands of rows 7, 11 and 13
            (j = 285, 439 mod 1001); at 285, rows 5 and 19 close only at h^2 = 1. Link (owner,
            session 12): 285 and 439 mod 1001 are law I's combined classes for B = 13
            (`island_B13`); the clue is law I acting on the open positions, not a new offset.
          - **R.8.1.10 The island family** (session 12, `work/R1/session12.md`).
            Pre-registered. Lookup "island family struck member cofactor": no recorded test.
            F_K(h): offsets j < J of the run-of-four union in law I's combined classes of rows
            7..K (B = 13: 285, 439 mod 1001; 17: 5444, 6445, 13298, 14299 mod 17,017; 19: eight
            classes mod 323,323). Strike rule PROVED and exact (6100 pairs, 0 mismatches): row 2
            strikes every even member (s_h is even for every prime h >= 5); row 3 the members
            j = -s_h (mod 3), s_h = 0, 2, 1 as h^2 = 1, 4, 7 (mod 9); row 5 the members j = 1
            (mod 5) always, j = 0, 4 at h^2 = 1, j = 2, 3 at h^2 = 4 (mod 5); rows 7..K never;
            rows above K by law X. Census h in [41, 2000]: F_13 nonempty at all 291 h (|F| 1..62),
            an open member at 52 h; F_17 from h = 503, open at 6 h; F_19 from h = 1109, the even
            member 13298 only, never open. Smallest fully struck h: 41 (K = 13: 565 = 5 x 113),
            503 (K = 17), 1109 (K = 19); fully struck at 239, 183, 72 h, up to 1999. Residual law
            PROVED and exact: rows 2, 3, 5 leave 8 classes mod 30,030 for each class of
            (h^2 mod 9, h^2 mod 5), 2/15 of the family (778 of 5494 members); at h = +-1 (mod 5)
            it starts at 2287 or 4443 (34 h with an empty residual, all fully struck by rows 2, 3,
            5 alone), at h = +-2 at 285 or 439. Open members: 35 of 149 h with h = +-2 (mod 5)
            against 17 of 142 with h = +-1. |F_13| >= 2 at every h from 103 to 2000.
          - Record (session 13). F_17 and F_19 of R.8.1.10 included even classes (row 2 strikes
            them at every h). After rows 2, 3, 5 (law RF): the residual of F_17 is nonempty at 62
            h in [41, 2000] (first 503), fully struck at 56, an open member at 6; the residual of
            F_19 is empty at every h up to 2000. The census answers the family question: F_13 is
            fully struck at 239 of 291 h (44 of 64 in [1500, 2000]); the family by itself is not
            the object in every window. Kept as a tool: its members are the positions with the
            fewest possible strikers.
          - **R.8.1.11 The residual against the rows above 13.** Set aside (owner): a residual
            member's possible strikers are every row 17..r(j) whose island class misses j, and
            their number grows with h. Check: mean 23.8, 59.8, 94.8, 126.2, 159.2, 189.8, 220.7,
            247.2 over h bands of 250 from 0 to 2000.
          - **R.8.1.12 The view from the offset** (session 13, `work/R1/session13.md`).
            Pre-registered. Fixed j: row k strikes j at h exactly when h = +-r (mod k) with
            r^2 = t - 6j (mod k), t in {0, 1, 2}; row 3 when h^2 = 1 - 6j (mod 18); row 2 when j is
            even. Open at h exactly when h avoids every striker class of every row <= r(j); then
            p, 6p - 1, 6p + 1 are prime. Checked for j = 285, 439, 2287, 4443 at every prime
            h <= 20,000 with j inside the union: direct division, class avoidance and primality
            agree, 0 mismatches. Striker classes for rows 2..113 in the session file. H_285: 44 h
            (43, 47, 67, 83, 137, 223, 263, 293, 317, 373, ...); H_439: 16; H_2287: 15; H_4443: 28
            (lists in `s13_Hj.txt`); "100 to 500 each" FALSE AS STATED. j_min(h), the smallest
            open offset of the union, exists at every prime h in [17, 20,000]; in stretch 1 at
            2222 h. Largest j_min/J: 0.851 (h = 29, p = 283, stretch 4), 0.591 (31), 0.491 (17),
            0.444 (83), 0.439 (227), 0.358 (1481), 0.293 (53), 0.287 (101), 0.274 (827), 0.272
            (251); "below 0.6" and "top ten at h <= 300" FALSE AS STATED. Shared by the closest
            approaches: a short union (G at or below the local median at 29 of 30) and, for the
            seven closest with h >= 43, rows 11..23 closing the whole first window of 30 offsets
            (law W30 class with U empty: 7 of 7, base 0.443; 16 of the top 30, so ">= 70%" FALSE
            AS STATED). First-ten closures by rows <= 23: 0.81 in the top ten, 0.694 in the top
            30, 0.678 over all h.
          - Record (owner, measured, session 14): beyond row 229 no two consecutive stretches are
            empty (to row 30,000); no stretch is empty beyond row 6791. R.8.1 needs four; the
            machine has shown no two since 229.
          - **R.8.1.13 The first window against the band** (session 14, `work/R1/session14.md`).
            Pre-registered. h prime in [17, 20,000]: j_min(h) >= 30 at 2172 h, >= 60 at 2086. Rows
            11..23 strike every frame-open offset below T at 0.461 (T = 30) and 0.150 (T = 60) of
            them; where not, one to five offsets are left (T = 60: 802, 696, 237, 33, 6 h), struck
            by middle rows (91%) and band rows (9%). C9: 0 exceptions. Band phases PROVED: a band
            row k = h - D strikes offset j >= 1 of the first T only when D^2 + 6j - t is a positive
            multiple of k, so D^2 > k - 6T; the band rows within sqrt(k - 6T) of h are silent on the
            window (measured: smallest D^2/h 0.914 at T = 60; row h strikes j = 0).
          - **R.8.1.14 Does the start matter** (session 14). Pre-registered. Mechanisms: (a) the
            square start and the primality of h; (b) only the segment length. Four starts per h
            (h^2; n^2, n the nearest composite 1, 5 mod 6; h5^2; the non-square h^2 + 6 floor(J/2)),
            same length and rows. Law SL (MEASURED, 2256 h): no empty segment in any family; mean
            first-open ratio 0.0181, 0.0166, 0.0177, 0.0174; paired share A later 0.518, 0.500,
            0.512; ratios above 0.3: 6, 6, 5, 7; extremes by family 0.851 (h = 29), 0.407, 0.688,
            0.416; same first offset as A at 2, 6, 4 h. Mechanism PROVED: every row k >= 5 strikes 3
            residues of j mod k whatever its phase, so the start moves which offsets are struck,
            not how many. (b) holds for the first opening; (a) places the openings. Refuted: "band
            strikes from h^2 at most 0.8 of a non-square start" (0.997: the silent rows are a few
            percent of the band); "short G in 25 of the top 30" for D (22); "at most 8 shared" for
            B (9).
            Correction (owner, session 15): in shifted segments "open" means a true gear column
            (struck by no row up to its own row); with that, C has one empty segment (h = 17,
            p 160..271, inside the 137 -> 283 gap), D's largest ratio is 0.827 at h = 19, means A
            0.0181, B 0.0166, C 0.0178 over nonempty segments (0.0183 owner, 0.0182 with h = 17 at
            1), D 0.0179. SL stands as a distribution law.
          - **R.8.1.15 Length against rows from any start.** Settled without a test (owner): the
            rows are distinct primes, so every phase vector is that of some start x0, and session 9
            found covering vectors at 17, 19, 29; the worst start strikes the whole segment, and
            length alone does not carry R.8.1. R.8.1 says the phase vector of h^2, with its own J
            and band, stays out of the covering set C(h).
          - **R.8.1.16 The margin** (session 15, `work/R1/session15.md`). Pre-registered. d(h) =
            the fewest rows 11..h4 whose phase must change (any residue; frame fixed) for the run
            of four from h to be fully struck, reopenings counted; d_sq the same with nonzero square
            phases. Exact by integer programming (HiGHS), all 72 primes h in [17, 400]: d = 1 at 29,
            97, 269; 2 at 17 h; 3 at 26; 4 at 16; 5 at 7; 6 at 313, 317, 389. d/|O| near 0.37..0.45,
            d = ceil(|O|/3) at most h. d_sq = d at 48 of 72, else d + 1. Refuted: "|O|/2 <= d <= |O|"
            (below at 50 of 65 h >= 41), "d_sq = d at 80%" (67%). Rule PROVED: rho <= d <= rho_free
            (rho: cover of the openings ignoring reopenings; rho_free: reopen-free changes only).
            Measured: rho 1..4 at every h; d = rho_free at 50 h, rho_free - 1 at 21, rho_free absent
            at 23. Load-bearing closures (law M) set the margin: 90% of rows 11..23 carry one, 80% of
            band rows carry none; small rows close up to 9 openings with one phase but reopen.
          - **R.8.1.17 The reopen-free windows.** Set aside (owner): a larger table of d does not
            move R.8.1. Correction (owner): row h has phase 0 and the rows above h phases (k - h)^2
            fixed by the gaps; the margin is taken on rows below h. d'(h) (session 16): equal to d at
            69 of 71 h; d' = d + 1 at 19 (3) and 97 (2: 11: 4 -> 0, 53: 28 -> 48); no covering by rows
            below h at 17 (any residue) and at 17, 19, 23 (square phases); d' = 1 at 29 (13: 9 -> 2)
            and 269 only; largest 6 (313, 317, 389).
          - **Unstick protocol on R.8.1** (session 16, `work/R1/session16.md`): the wall (every law, what
            it gives, where it stops), the shadow, ideas A (the integer line), B (levels as a rigid
            motion), C (fixed offsets as a sieve on h). Shadow: every stopping point treats the phases
            of the rows below h as free; none uses that they are the residues of one integer. The object:
            C~(h), the integers n whose phases n^2 mod k (rows 11..h-1) with h's band and frame strike
            every frame-open offset of h's union; R.8.1 is h not in C~(h).
          - **R.8.1.18 The integer line** (session 16, run A1). Pre-registered. n in [2, 20,000], h prime
            in [17, 400]: n = h never covers; covering n at 33 of 72 h, none from 271 to 397 (last at
            269, ten of them); their number falls with |U_band| (mean 56.3, 7.4, 2.4, 0.2, 0 over |U_band|
            < 30, 30..59, 60..99, 100..149, >= 150); the nearest is farther than h at 26 of 29 h >= 41,
            within h at 59 (39), 97 (73), 101 (112). "None for h >= 150" FALSE AS STATED. The consistency
            of the phases does not by itself keep integers near h out of C~(h); the count of band-open
            offsets empties it. The scan to h^2 set aside (owner): a longer interval of the same
            frequency, silent on n = h. Shadow refined (owner): mixtures cover (small rows of n with
            the band of h; n = 39 at 59, 73 at 97); composite n with its whole machine (session 14 B)
            gave no empty union; what keeps the union open is the whole machine being one integer's,
            small rows, band and frame from one start, every row up to the root acting.
          - **R.8.1.19 The whole machine in h mod k** (session 17, `work/R1/session17.md`; idea C).
            Pre-registered. Offset j open at h exactly when h avoids the striker classes of every row
            up to r(j); S_j the h whose rows strike j. Overlap law OV PROVED (0 mismatches over
            4,164,600 cases). For primes h in [17, 2000]: the first striking row of the first ten
            frame-open offsets matches the product over rows (row 11: 864 vs 873.2, 13: 499 vs 489.2,
            ..., open 148 vs 168.0; all |z| <= 1.64); the share with the first T offsets all struck,
            T = 1..4: 0.956, 0.912, 0.862, 0.825 measured against 0.957, 0.902, 0.856, 0.812 exact by
            inclusion-exclusion of products over rows; first-open index 1..5 within 1.48 sd. The actual
            h sit in the class space as independent uniform classes; the test places h as a typical
            class vector, not outside C(h).
          - **R.8.1.20 The second moment of the openings.** Set aside (owner): a share over class
            vectors cannot place h, and it is a counting bound.
          - **R.8.1.2 The small-row frame** (session 7, deliverable 2). Pre-registered. Lookup
            "frame 210 gap pattern": no recorded test. Frame: rows 2, 3, 5, 7, period 210 in p
            (1260 in x). Statement F1: the frame leaves 2 (5 - 3)(7 - 3) = 16 open classes per
            period (count_machine); p open exactly when p = 7, 13, 17, 23 (mod 30) and
            p = 2, 3, 4, 5 (mod 7); its gap word (lengths of the struck runs between consecutive
            open classes) is a palindrome (mirror p -> -p) summing to 210. Prediction: 16 gaps,
            palindromic, longest gap >= 13 (the rows-2, 3, 5 gap 24..36 is never shortened by
            row 7). Statement F2: the frame word of stretch h is the window of length
            L = (h' - h)(h' + h)/6 of the frame word starting at s_h mod 210, and s_h mod 210 is
            a function of h^2 mod 1260 (6 s_h = h^2 - 1); h^2 mod 1260 takes exactly 18 values
            for primes h >= 11 (h^2 = 1 mod 4; mod 9 in {1, 4, 7}; mod 5 in {1, 4}; mod 7 in
            {1, 2, 4}), each met (Dirichlet). h^2 mod 210 fixes s_h mod 35 only: prediction that
            the frame word is a function of h^2 mod 210 alone is FALSE AS STATED, instance
            h = 11, 59 (both h^2 = 121 mod 210, s_h = 20, 580, different mod 3). Test: every
            prime row 11 <= h <= 30,000, the stretch's frame word against the window predicted
            from h^2 mod 1260 and L, 0 mismatches predicted. Then the run of four at the
            smallest row (rows 17, 19, 23, 29, positions 48..159, the run F(185) = 4 counts):
            the frame-open positions, the frame gaps, and for each frame-open position the rows
            11..h(p) that strike it (h(p) the stretch's row). Prediction: about 9 frame-open
            positions (112 x 16/210 = 8.5); the ones with no striker are exactly the open gear
            columns 103, 107, 137 of stretch 23. Refuted by a mismatch. Child: the exact
            covering condition on rows 11..h for a run of four.
            RESULT (`work/R1/session7.md`): F1 PROVED (C2, CRT) and exact: open classes 17, 23,
            37, 47, 53, 67, 73, 103, 107, 137, 143, 157, 163, 173, 187, 193 (mod 210); gap word
            5, 13, 9, 5, 13, 5, 29, 3, 29, 5, 13, 5, 9, 13, 5, 33, palindrome, longest 33 (the
            run -16..16 at the origin: row 7's teeth 0, +-1 mod 7 close +-7, +-13), the two 29s
            flank the 3-gap at the mirror point 105; rows 5, 7 alone 8 (C8). F2 PROVED
            (6 s_h = h^2 - 1): the frame word of stretch h is W[r, r + L), r = ((h^2 mod 1260)
            - 1)/6 in {0, 18, 20, 28, 48, 60, 70, 88, 90, 98, 118, 130, 140, 158, 160, 168, 188,
            200}, every value met (published step: Dirichlet 1837); 0 mismatches over every
            prime row 11..30,000. Over h^2 mod 210 alone FALSE AS STATED (three starts r,
            r + 70, r + 140 per class; h = 11, 59). Run of four at 17 (positions 48..159, r = 48):
            8 frame-open positions, frame gaps 13, 5, 29, 3, 29, 5, 13 (lead-in 5, tail 2);
            strikers 53: 11; 67: 13; 73: 19; 143: 11, 13; 157: 23; none for 103, 107, 137, whose
            members are all prime, so only rows 103, 107, 137 and up could strike them.
        - **R.3 The stretch law** (session 4 deliverable 1). Pre-registered.
          Stretch of row h (h' the next prime): positions p with h^2 <= 6p + 1 < h'^2; there
          the acting rows are exactly the primes <= h (law C3). New strike: p in the stretch,
          struck by row h, struck by no row below h.
          Statement: for h >= 7, a new strike of row h in its stretch has 6p - 1 = h m or
          6p + 1 = h m with m prime and h < m < h'^2 / h. At h = 5 the position p = 5 is also a
          new strike (tooth 0: 5 | 5, and 6*5 + 1 = 31 lies in [25, 49)). The square h^2 is never
          a new strike: h^2 = 6p + 1 gives p = (h^2 - 1)/6 = 0 (mod 4), struck by row 2.
          Gate: rows 5 to 113 give 4 new strikes in 28 stretches, at rows 5, 7, 13, 19, none
          from 23 to 113 (owner's measurement). Extension: count for rows up to 10^4.
          Refuted by a new strike outside the form. Child: the exact exceptional class. Kernel.
          RESULT: gate passed (4 new strikes at rows 5, 7, 13, 19 for rows 5..113). Rows 5 to
          30,000: 44 new strikes, all of the form; next rows with one: 139, 229, 277, 293, 307,
          439, 643, 823, 1933, 1999. PROVED for every row h >= 7, law C6, kernel
          `GearColumnRun.stretch_law` (with `square_not_new`); it needs h' only through
          h' <= 2h. m is the next prime in 28 of 44; m - h = 2 never occurs.
        - **R.3.1 The map between scales** (session 4 deliverable 2). Pre-registered.
          Statement: for every row h >= 7 and every p in stretch(h): p is an open gear column
          exactly when p is open under the rows below h and p is not in
          N_h = {p : 6p - 1 or 6p + 1 = h m, m prime, h < m < h'^2/h}. Test: every row h up to
          10^4, every position of its stretch, 0 mismatches predicted. Worked instance h = 23.
          RESULT: 0 mismatches over every position of every stretch for rows 7..2000 (the test
          ran to 2000, not 10^4; the kernel proof covers every row). PROVED for every row
          h >= 7, law C7, kernel `GearColumnRun.stretch_map`. h = 23: stretch p = 88..139,
          openings under rows 2..19 are 103, 107, 137; N_23 = {111, 119}, both already struck
          below; the map is the identity there. The map changes 44 positions in the stretches
          of all rows up to 30,000 and is the identity everywhere else.
        - Kernel while warm, done 2026-11-21 (`GearColumnRun`): period `struck_add_dvd`,
          `open_add_period`; mirror `struck_neg`, `open_neg`; openings `count_rows`
          (prod (h - 3) for any finite set of rows >= 5) and `count_machine` (2 prod (h - 3)
          over the period 6 prod h, rows 2 and 3 added), through `card_filter_mul`; one-way by
          size `one_way` for every q >= 7553. Least period: PROVED, kernel
          `GearColumnRun.least_period` (d is a period of the open set of rows S exactly when
          prod S divides d), session 4.
      - **R.9 The two-tooth machine and the walk** (session 18, `work/R1/session18.md`). Route note (owner):
        GC_q asks for p prime as well as 6p - 1, 6p + 1; the target asks for a twin in (q, q#] or (q, q^2] with
        no condition on the column index. The third tooth x = 1 (mod k) is "k divides the index"; rows 2, 3
        strike only through it. Dropped: rows k >= 5 strike x = 0, 2 (mod k). Carried over with proofs: X2, I2
        (windows {a, a + 2} with no nonzero square), C9-2 (k | (6d - 2)(6d)(6d + 2)), the covering condition
        (frame of rows 5, 7: 15 classes of 35). Census, rows 5..30,000: no empty twin stretch; largest first-open
        ratio 0.375 (h = 11), below 0.086 for h >= 1000; t(h) >= 2 for h >= 7 (PROVED); most common first offsets
        10, 17, 12, 5; largest 402 (h = 8699). "t = 2 at 3% to 15%" FALSE AS STATED (1.8%).
        - **R.9.0 The walk's statement W_q** (session 18). T(q) = 1 at q = 11..23 (gear 5), 2 at every prime q in
          [29, 20,000]. PROVED: W_q holds with T = 2 exactly when a lander g (g^2 + 10, g^2 + 12 prime) has
          g <= q < g^2. Landers to 20,000: 47 (7, 13, 97, 127, 211, ...); the first landing gear above sqrt q is
          7, 13, 97, 127 or 211 for every q to 20,000; consecutive landers have log ratio at most 1.784 (13 -> 97),
          so W_q holds with T = 2 for every q from 29 to 19979^2. Class rule for offset 2 PROVED (g = +-1 mod 7,
          not +-1 mod 11, not +-1, +-4 mod 13, ...; islands at rows 5, 17, 29); exception g = 7 (its own row).
          Offsets 10 and 17 recur by I2 (islands of four small rows; w ranks 1 and 2; most common first offsets);
          2 recurs as the first offset that can open (0, 1 always struck). "2 in the top five by w" FALSE AS
          STATED (21st).
        - **R.9.1 The lander chain.** OPEN, kept as a child (owner): the chain fixes offset 2 (g, g^2 + 10,
          g^2 + 12 prime, one fixed pair of polynomials) and does not use the choice of offset that carries the
          openings (10 and 17 open far more often than 2). Statement: consecutive landers satisfy
          g_(i+1) < g_i^2. Next test: landers to 10^6 and the largest log ratio.
        - **R.9.2 S2: every twin stretch holds a twin column** (session 19, `work/R1/session19.md`).
          MEASURED, rows 5..30,000. Law R2 PROVED (Bertrand, a published step): for q >= 16 the first prime
          h > sqrt q has h' <= q; the window statement at q fails only if all pi(q) - pi(sqrt q) - 1 twin
          stretches of rows in (sqrt q, q) are empty (6 at q = 29, 156 at 1000, 2227 at 20,000; checked to
          q = 20,000). Segment law C7-2 PROVED: the columns the rows below h leave open in stretch h are twins
          or products h m (m prime in [h, h'^2/h), partner prime); row h strikes exactly the products, at most
          pi(h'^2/h) - pi(h - 1) of them. Census to 30,000: 0 mismatches; |P(h)| at most 4 (h = 863), mean
          0.448; fewest twins 2 (h = 5, 11, 17, 29), 21 for h >= 1000 (1151). So stretch h holds a twin when
          |A(h)| exceeds the prime count; it does at every h except 11 and 17 (equality, both columns twins).
          Kernel (session 20): `TwinStretchR2.lean`, `TwinStretch.window_of_S2` (R2: S2 at every h gives a
          twin pair in every (q, q^2], q >= 16; Bertrand from Mathlib) and `TwinStretch.stretch_strike`
          (C7-2), with `exists_next_prime`, `member_product`, `member_prime`; compiled alone, 167 s,
          [propext, Classical.choice, Quot.sound].
          - **R.9.3 The rows below h on their stretch.** OPEN. Statement: |A(h)| > pi(h'^2/h) - pi(h - 1) for
            every prime h >= 19. Session 20: the ten smallest margins (11, 17: 1.0; 29, 41: 1.5; 7: 1.75; 5, 71:
            2.0; 59: 2.5; 23, 37: 2.67) are all at h <= 71, with g = 2 at seven of them; B = 2 at every twin
            row (PROVED); row 5 carries the most load-bearing closures at all nine with closures. Refuted: "all
            ten have g = 2" (7, 23, 37), "level 1 closes the most" (4 of 10). Next test: at the twin rows
            (B = 2, statement |A| >= 3) the fewest phase changes of rows 11..h-1 that leave at most two open
            columns, to h = 30,000.
            - **R.9.3.1 The twin chain and the mirror view** (session 21, `work/R1/session21.md`). Kernel:
              `TwinChain.twins_unbounded` (S2 at every twin row (h, h + 2) gives a twin pair above every N),
              compiled alone, 12 s, [propext, Classical.choice, Quot.sound]. Mirror view of a twin row
              h = 6n - 1: the stretch is the columns 6n^2 + i, -2n <= i < 2n. PROVED and exact (0 mismatches,
              466 twin rows to 30,000): home rows k | n strike i = +-1/6 (mod k), symmetric; row h strikes i = 0
              and -2n; other rows strike 6i = -36n^2 -+ 1, and the mirror acts on them as the shift by 12n^2.
              First open i: median 28 (i > 0), -22 (i < 0). Law MR: the mirror factor of row k is k/(k - 2)
              (k | n), k(k - 3)/(k - 2)^2 (k | 36n^2 + 1), 1 - 4/(k - 2)^2 (other); summed it matches the mirror
              pairs (1107 against 1087.7, z +0.58; per class |z| <= 1.66). Refuted: "home rows alone" (z -5.30).
            - **R.9.3.2 Home-rich twin rows** (session 22, `work/R1/session22.md`). Twin rows with 35 | n (136 to
              200,000) and 385 | n (15: 2309, 9239, ...). The home rows leave exactly 4n prod(1 - 2/k) columns
              (0 mismatches); the other rows act on the rest at their usual rate (open-share ratio 1.007).
        - **R.9.4 The primorial flip in two teeth** (session 22). F1 PROVED: around (6 P_s t)^2 every row of P_s
          strikes column i exactly when it divides 6i +- 1. F2 PROVED: a row k > s strikes a fixed home-open
          column i0 at the t with 36 P_s^2 t^2 = -(6 i0 +- 1) (mod k), at most four classes (4,864,244 cases, 0
          mismatches). Least centre t in (q, q^2]: 1 at every prime q in [211, 20,000]; none for 14 q below 90
          (s = 5). Law FL PROVED: a twin in the home period around (6 P_s)^2 gives a twin in (q, q^2] for every
          prime q in [6 P_s + 1, 6 P_s'). Twins in that period: 4, 14, 91, 1002, 12,338 for s = 7, 11, 13, 17, 19,
          so every window (q, q^2] with q prime in [211, 223,092,870] holds a twin (MEASURED). OPEN: for every
          prime s >= 7 the home period around (6 P_s)^2 holds a twin column.
          Kernel (session 23): `PrimorialFlip.lean`, `F1`, `FL`, `window_of_home_twins` (a HomeTwin at every
          prime s >= 7 gives a twin in every (q, q * q], q >= 211), compiled alone, 19 s, [propext,
          Classical.choice, Quot.sound]. Strikers of the period (session 23): no-striker columns are exactly the
          twins; first striker follows the product rule (summed |z| <= 0.22); mean strikers 2 sum 1/k (s >= 11);
          neighbours of twins are struck more often by the factor k/(k - 1) (PROVED by counting classes; rank 1
          z +4.09 refuted "same distribution"). Phase across scales PROVED: c_k(s') = s'^2 c_k(s); no strike
          persists except through 0 to 4 rows per scale; twins of s' struck at s at the base share (|z| <= 0.94).
          Neighbours of twins (session 24): N1 PROVED (a row dividing the distance never strikes the neighbour), N2
          PROVED (a row with 6d = +-2 strikes it on one member only); 0 exceptions; the islands of the twin's column
          carry no weight on its neighbours (ratio 0.983 against control; "1.1 to 2.0" FALSE AS STATED).
          Partial levels (session 24): centres (6 P_r t)^2, r < s, with periods inside (q, q^2]; levels nest, periods
          of a level disjoint (PROVED); at q = 9,699,667: 323,219 / 46,174 / 4197 / 322 centres for r = 5, 7, 11, 13,
          with a twin at 11,231 / 13,119 / 4054 / 322; consecutive empty centres independent at every level (|z| <=
          1.00).
          SD (session 25, owner; PROVED, kernel `SquareDifference.SD`, `SD_centre`, with `F1`): the column
          i = (1 - a^2)/6 has lower member M^2 - a^2 = (M - a)(M + a), struck at every centre; SD and the home
          pattern are the two t-independent strikes (PROVED: a fixed prime divisor of 36 P^2 t^2 + c divides P and
          c; a factorisation over the integers needs -c a perfect square). SD columns
          per period 1, 1, 5, 17, 54, 216 (s = 5..19); corrected home-open counts 2, 14, 130, 1468, 22,221, 378,459;
          corrections to sessions 22-24 under 1% from s = 13 (6.7% at s = 7). Level 5 after SD (columns +-2,
          323,322 centres): 96.5% empty; empty centres follow the product of the stripes in every class of t mod k,
          k = 7..97 (|z| <= 0.27). Next test: the columns of the period ranked by their stripe classes under the
          small rows, against the twins.
          - **R.9.4.1 The classification of t-independent strikes.** OPEN (owner's correction, session 26).
            Statement: a column of the period is composite at every centre t only through the home pattern (a row
            of P dividing 6i +- 1) or SD (-(6i - 1) a perfect square). The argument of session 25 shows only that no
            single prime outside P divides a member at every t; that the stripes of different primes leave some t
            with both members prime is the statement itself. Next test: none set (it is the twin statement for one
            pair of polynomials in t).
          - **R.9.4.2 Stripe count and weight** (session 26, `work/R1/session26.md`). PROVED: nu_k(i) =
            2 + L(-(6i + 1)) + L(-(6i - 1)) stripe classes of t for column i under row k (0 mismatches). Weight
            w(i) = prod_{s < k <= 97} (1 - nu_k/k) orders the twins (30 deciles within 3 sd; top/bottom 1.664 against
            1.610). At the actual centre t = 1 row k strikes column i exactly when -(6i +- 1) = 36 P_s^2 (mod k); a
            nu = 4 column can be struck at t = 1 only if c_k +- 2 is a square: at s = 17, c_19 = 1, none of 4655 is
            struck by row 19, and "no more twins than the weight" is FALSE AS STATED there (264 against 185.5);
            with the actual phase all strata match (|z| <= 1.95). Next test: the actual phase of every row s < k <= 97
            at once, and the twins against the rows above 97 (not run: owner, session 27).
          - **R.9.4.3 Unstick protocol, second round** (session 27, `work/R1/session27.md`; skeleton
            `work/R1/skeleton.md`). Rule: no count against the product over rows. Condition X(s): every home-open
            non-SD column i has a row s < k <= 6 P_s + 1 with 6i = -(6 P_s)^2 -+ 1 (mod k). Candidates: Y1 universal
            island, Y2 square factorisation, Y3 scale orbit. Run Y1: the longest island run is 2, 3, 7, 7, 10 rows
            (ended by rows 17, 23, 43, 47, 67) against roots 211 .. 9,699,691; Y1 FALSE AS STATED at s = 7..19; every
            column is reachable. Y4 (levels of the centre) not run (owner: it repeats the ladder of sessions 10-11).
            - **R.9.4.4 Y2, the band parabolas** (session 28, `work/R1/session28.md`). PROVED: a member 36 P^2 + u with a
              factor pair a <= b is (6P + j)^2 - y^2, u = j(12P + j) - y^2, j = (a + b)/2 - 6P >= 0, j = 0 exactly SD;
              j(a) = (6P - a)^2/(2a) + u/(2a), decreasing in a, so j_min comes from the largest divisor <= sqrt N.
              The record's construction rebuilt at the centres: band rows remove 77.4%, 80.7%, 79.4% of what the
              middle rows leave (s = 11, 13, 17; record 78.4%); what both leave is a twin at every column. Columns only
              large j reach: no divisor near 6P; semiprimes in 82%, 64%, 53% of band q >= 4 ("at least 85%" FALSE AS
              STATED). The s = 19 run was stopped by the system for low memory, not restarted. Next construction:
              which j can reach a given column at all (u + y^2 = j(12P + j) solvable), from squares mod small numbers
              (owner: the circle, solvable exactly when the member is composite; replaced by R.9.4.5).
              - **R.9.4.5 PB mod m and the near-square law** (session 29, `work/R1/session29.md`). PROVED: parabola j
                hits c_j - Sq_m mod m, half the home-open classes of each home row; a member is reached by
                (p + (N/p))/2 classes of j mod p (0 exceptions, 951 residues). Twin share by that sieve flat at s = 17
                (deciles 0.83..1.18 of the overall). PROVED (NS): above J1 (about 0.185 P) one point per j; the points
                are the runs I_a of the admissible a at (6P - a)^2/(2a), u stepping 2a: the row field read along j.
                Factor pairs = direct enumeration = runs: 17, 329, 4594 (s = 7, 11, 13), 0 differences. Residue rules
                RR (lower members only on j = 0 mod 3) 0 exceptions. s = 17 run stopped by the system for low memory,
                not restarted. Next construction: the small-j bundles (j < J1, u = Q_j - y^2 a quadratic sequence).
                - **R.9.4.5.1 Residue bias of the twins at the centre** OPEN: rho_U quintile 4 at s = 13 holds 10
                  twins against 18.2 (0.55 of the overall); flat at s = 17. Next test: the same sieve at s = 13 on the
                  fresh primes (61, 113].
                - **R.9.4.5.2 Class weights along the runs** PROVED by count, MEASURED at s = 13 (deviation <= 0.011;
                  fresh p = 11, 13: 0.006, 0.005): the share of j mod a home row is set by the member and its partner
                  both home-open. s = 17 done by the owner from the factor pairs
                  (deviations 0.0042, 0.0037, 0.0035, 0.0024 at p = 5, 7, 11, 13).
              - **R.9.4.6 The top rows as their own part** (session 30, `work/R1/session30.md`). PROVED (DT): a point has
                j < J1 iff a > 6P + J1 - sqrt(Q_(J1) - u); a1/P -> (sqrt 153 - 3)/2 = 4.6847; u-free threshold at
                s = 7..17. PROVED (TR, kernel `ParabolaBundles`): an odd row a > 3P - 2 strikes at most once, at
                u = 2ja - d^2; bundles u(d) = 12Pj - 2jd - d^2; skip rule d != 0, -2j mod 3 and the home rows, plus the
                partner; built from TR alone = factor pairs on top rows (4, 39, 401, 5575 points), 0 differences; bundle
                j = 0 is SD. PROVED (M6, AB): two parabolas on one column differ by 1 or 5 mod 6; adjacent ones only via
                t (2y + t) = 12P + 2j + c, at most once per t, and at s = 7..17 never. Kernel: `ParabolaBundles.lean`
                (18 theorems, axioms propext, Classical.choice, Quot.sound). OPEN in this part: a column pattern the top
                bundles never strike in both members. Next construction: the law AB for every gap k = j - j'.
                - **R.9.4.6.1 The gap-k law** (session 31, `work/R1/session31.md`). PROVED: upper on j, lower on j - k:
                  t (y + y') = k(12P + j + j') - 2, t odd, of the sign of k, coprime to k, |t| > |k|; one column per
                  (k, t) (step > 24P > 2W); landing at z* = (k m + |t| sqrt(m^2 + 144(t^2 - k^2)P^2))/(2(t^2 - k^2)),
                  m = k^2 - t^2 - 2. Built from (k, t) alone: 0 / 4 / 21 / 283 columns (333 triples at s = 17), 0
                  differences.
                - **R.9.4.6.2 The lower member next to an upper top strike** (session 31). PROVED: lower on parabola
                  j - k iff y^2 - M(k, j) is a square, M(k, j) = k(12P + 2j - k) - 2 (column-independent); k = j(y - 1)
                  mod 4 for j odd; near side empty for j = 2 and j = 1, 5 with y = 0 mod 4. Checked: 0 differences, 0
                  exceptions, s = 7..17. Residues leave >= 48 gaps per strike at s = 17. OPEN: a condition on (j, d, P)
                  forcing the miss for every s. Next construction: S_j from the divisors of M(k, j) against the bundle
                  y-set Y_j.
                  - **R.9.4.6.2.1 The transpose law** (session 32, `work/R1/session32.md`). PROVED (TL, kernel
                    `TransposeBundles`): lower top-struck through k iff M(k, j) = t s with t + s = 2y and the top
                    conditions; band of (j, k) = pairs with half-sum in W_j (one X for j >= J1); corollary checked
                    (0 exceptions, applies to 86.2% of strikes at s = 17, the per-strike statement for j >= J1). PROVED
                    (BP, T): t/sqrt|M| = sqrt((y - y')/(y + y')); |k| <= 0.354 sqrt|M + 2|; T exchanges factors and
                    gaps, an involution. The recursion to the top-row miss of (M, M + 2) FALSE AS STATED (k < 0.33
                    root on every both-top column). Owner, session 33: the recursion was the owner's proposal; items 2
                    of sessions 30-32 worked the struck side (an upper top strike closes the column); not continued.
            - **R.9.4.7 The top-open columns** (session 33, `work/R1/session33.md`). PROVED: top-open = home-open
              columns with neither member among the admissible bundle images u_j(d) = 12Pj - 2jd - d^2; built
              from TR alone = factor pairs (11, 101, 1128, 17,436 columns; 0 differences); every twin top-open.
              Top-open share flat in u (0.77..0.80 at s = 17). Families F1 (above SD), F3 (centre), F4 (edges),
              F5 (gaps of bundles 0, 1) top-struck at s <= 17; F2 (below SD) closed by row 5 at every s (PROVED);
              F1 never struck by rows 5, 7 (PROVED). OPEN: a family named in (u, j, d) top-open for every s. Next
              construction: the SD-offset columns m above SD, home rows by residues of 6m +- 1, top strikes via
              a' | (d' - d)(d' + d) + 6m +- 1.
              PARKED (owner, session 34): R.9.4 OPEN; inside the top part OPEN: a family named in (u, j, d) top-open
              for every s; proposed next construction the SD-offset columns 36P^2 + c - d^2, whose top strikes
              are factor pairs of Q_(j') - c. Not closed.
      - **R.1.5 One striker at a time**: taken into R.2.1.
      - **R.1.6 The shrinking factor** (owner's step 5). OPEN. Candidate mechanism to
        pre-register: a gap b - a between consecutive open gear columns is a run of struck
        positions of the three-tooth machine with rows h <= isqrt(6b + 1), so
        b - a - 1 <= J3(isqrt(6b + 1)), J3(H) the longest struck run of that machine.
  - **S. Survival** (line 3 of the owner's argument). "no mechanic of the machine blocks the
    gaps permanently". Lines 1, 2 PROVED; line 4 PROVED from line 3 (`OwnerArgument.lean`).
    OPEN at line 3. Card: loop_algorithms.
    FW(q) (owner, session 47): the longest struck run J(q) of the two-tooth machine with rows 5..q (column c struck
    by p iff p | 6c - 1 or p | 6c + 1) is shorter than W(q), the number of columns c with q < 6c - 1 and
    6c + 1 <= q^2. FW(q) gives a twin in the window (PROVED: the window is W(q) consecutive columns, one of them
    is struck by no row 5..q, its members are in (q, q^2] and free of the rows up to q). Position-free and
    residue-only: line X, line S and R.1.6 in two teeth; it is lemma E4 of line F (kernel hypothesis `MaxGapHyp`,
    kernel `windowStatement_of_maxGapHyp`). The CRT brick does not apply: it is about a named origin.
    Session 47 (`work/S/session47.md`): the cards on the run collected (ladder F = J + 1 = 2, 5, 7, 11, 18, 25, 34,
    43, 58, 88, 91, 103, 118, 145, 161 at q = 5..59; J(61) = 179, J(67) = 213 are run values (F = 180, 214; corrected
    session 48), J(71) in [229, 230]; merge law, attainment identity, E4c-f;
    published: Iwaniec q^2 for one class per prime, dimension-2 limit 4.266, Ziller-Morack's conjecture). T1: the
    owner's table reproduced on full periods, q = 5..29: J = 1, 4, 6, 10, 17, 24, 33, 42 against W = 3, 7, 18, 26,
    45, 57, 84, 135; FW MEASURED there. T2: the 58 record runs at q = 13..29 column by column (row 5 at its
    maximum, every row somewhere the only striker, kills of the newest row 1, 2, 1 or 2, 3, 2; at 29 the run is
    9 [k] 9 [k] 22; one record run of q = 19 is the columns 111..134 between the twins 659/661 and 809/811;
    "an old record run inside at 13" FALSE AS STATED). JL PROVED (the one-row step): row p' = 6m -+ 1 joins exactly
    the maximal chains of complete consecutive old runs whose separating openings lie on its teeth +-m; inner runs
    2m - 1 or p' - 2m - 1 (mod p'), alternating; each chain once per starting tooth for which it is maximal (corrected session 48). T3: the whole histogram of the
    new machine predicted from the old gaps, 0 bins differing at the seven steps 5 -> 7 .. 23 -> 29. OPEN, the
    line's statement: LC(q) for every q (every chain of consecutive openings of the rows 5..q whose inner openings
    lie on the teeth of the next row q' has length at most W(q')); LC(q) is FW(q') exactly. Next test: the chains
    with pads (old gaps of length 0 mod q') at 19 -> 23 and 23 -> 29.
    Session 48 (`work/S/session48.md`). Corrections (owner): JL part 3, maximality is relative to the starting
    tooth; J(61) = 179, J(67) = 213 are run values, J(71) in [229, 230]; "no pad in a record chain" and "inner runs
    exactly 2m - 1 or q - 2m - 1" hold to q = 29 only. Owner's runs recorded: A, the padded chains (19 -> 23: 172
    chains, longest 31 against the record 34; 23 -> 29: 12 chains, longest 40 against 43); B, the records at
    q = 43..67 by the top row (kills 2 or 3; pads from 59; first to last kill up to two periods; end runs 87, 85,
    90, 41, 76, 100); C, the step F(M + p') <= F(M) + p' on 249 steps off the ladder (120 with the new row on top:
    0 violations; 23 violations, all with new row 5 or 7); D, slack in E4d (least t = 2, 2, 3, 3, 3, 4, 3). B and C
    reproduced, 0 differences. Unstick round on LC: 17 attacks with the place each stops; three ideas (slide the
    comb; the quotient axis: the tooth positions of q' in order are q'k, k the numbers prime to 6 in order, a kill
    where k and q'k -+ 2 are free of the old rows; ends against the comb). Test T, slide the comb: E_q(a, n) = the
    longest stretch of the machine 5..q whose interior openings lie on a comb {x, x + a} + nZ (F(q') =
    E_q(2m, q')). EL(q): E_q(a, n) <= F(q) + n for every lap n > q and every a (FALSE AS STATED at q = 29,
    lap 30, session 49; EL' below stands). MEASURED: 1086 combs (q = 5..23,
    q < n <= 29), 0 exceptions, tightest 60 against 61 at (q, n, a) = (23, 27, 4), the old word 5, 23, 4, 23, 5.
    The step breaks at the lap n = q (q = 11, 23) and at most laps below q; the tooth distance is not used, and of
    the lap what is used is that it is above every old row and shares no prime factor with one (corrected
    session 49; at lap 29 on the machine 23, a = 4 gives 50, the row's a = 10 gives 43). EL is forced for
    n > 2 F(q) (PROVED), so EL(5..13) PROVED; EL(17), EL(19), EL(23) MEASURED to lap 29. OPEN: LC(q) for every q;
    EL(q) for every q (it contains the budget at every ladder step). Next test: EL at q = 17, 19, 23 on the laps
    30..2 F(q), with the old words within 3 of the bound.
    Session 49 (`work/S/session49.md`). Wording from here on (owner): approach, exception, hit. Corrections: EL(q)
    as stated is FALSE AS STATED at q = 29 (lap 30 = 6 * 5, a = 7: E = 77 against 73; stretch o_0 = 289,373,950,
    gaps 28, 7, 23, 7, 12; owner's run F, checked from the definition and with the comb routine, 0 differences).
    Owner's runs recorded: E (EL on every lap to 2 F(q) at q = 17, 19, 23: 252, 535, 1024 combs, 0 exceptions;
    the words within 3 of the bound), F (EL(29), laps 30..86, 1639 combs, the one exception at lap 30), G (hits
    needed by the 23 exceptions of run C: 2, 3, 4, 5 hits on 1, 7, 11, 4 steps, none at 1 hit), H (F_2 = 4, 7, 11,
    16, 25, 31, 39, 55 and F_3 = 5, 11, 16, 23, 28, 35, 50, 65 at q = 5..29). EL'(q): for every lap n > q that
    shares no prime factor with a row 5..q, and every a, E_q(a, n) <= F(q) + n. Hypotheses, each measured
    necessary: lap above every old row (run C); lap shares no row (run F). A row p that does not divide the lap
    strikes two of every p positions of each tooth class of the comb, a row that divides it strikes all or none
    (PROVED): at lap 30 row 5 strikes no comb position. EL' by the number of hits t (slice t = stretches of t + 1
    gaps). Slice 1, S1(q): F_2(q) <= F(q) + n; slice 2, S2(q): F_3(q) <= F(q) + n; slice 3: four gaps with the lap
    inside one inner gap or across the two (then g_0 + g_3 <= F(q)); slice 4: inner gaps A, B, A with A + B = n,
    g_0 + A + g_4 <= F(q). Slice table (test 2, q = 5..29, every admissible lap to 2 F(q)): 0 exceptions; closest
    margins by slice 1..4 at q = 23: -19, -8, -6, -1; at q = 29: -19, -9, -10, -12; slices 5 and up empty; at
    lap 30 only slice 4 exceeds (+4). PROVED for every machine (both the deletion ladder D02.b.7, not new;
    corrected session 50): EX1, the one-row exchange (for an opening o and a
    row p, the nearest columns p alone strikes on the two sides of o, the neighbouring openings standing in, are
    at most F apart; a stretch of two gaps longer than F holds a column of its own for every row); the lift
    F_(k+1)(q) <= F_k(q'). S1(q): PROVED at q = 5..29, MEASURED at q = 31..61 from the lift and the ladder (0
    exceptions, closest 30 against 32 at q = 31). First slice that does not close: slice 1, OPEN at: two adjacent
    gaps of the machine 5..q, both longer than an admissible lap n, sum to at most F(q) + n; the proof stops at
    building from such a pair a gap of length g_0 + g_1 - n (first pair on record: 102, 63 at the machine 59).
    Test X, the one-row exchange at one hit, EXL(q): some row loses at most q: holds at q = 5..23 (8,354,763
    stretches, 0 exceptions); FALSE AS STATED at q = 29 (hit 219,896,045, gaps 35, 20, best window 23, loss 32;
    4 stretches of 214,708,725 lose more than 29). The exchange returns a record gap from the two-gap record at
    q = 5, 11, 13, 19. Next test: the exchange with two rows, by full search of phases, on the 985 stretches of
    two gaps longer than F (DEP(q): a gap of S - q with at most ceil(S / q) moved rows).
    Session 50 (`work/S/session50.md`). Corrections (owner): the lift is the deletion ladder of card D02.b.7
    taken one row at a time and EX1 is that ladder on the machine without row p; neither is new. Owner's runs
    recorded: I (the 985 long stretches, one and two moved rows: every stretch reaches S - q with one row at
    q <= 29; two rows lose at most 2, 2, 4, 5, 7, 10, 10, 23), J (the three stored stretches above 29: 85, 31 at
    43; 33, 118 at 53, where one moved row loses 56 against q = 53; 102, 63 at 59, closed by EX1 with row 31),
    K (a gain of several moved rows over one needs a moved row on two reopened columns, in one class or a_p
    apart), L (locked gaps: every gap from 26 on at the machine 23), M (the forced range starts at F_2), N (the
    step holds from lap 9, 16, 12, 16, 18 on at q = 11..23), O (folding out one lap; translation by the
    period). Checks: J from the definition, K on 26,980 configurations of two moved rows, N with the comb
    routine: 0 differences; added thresholds 4, 8, 24 at q = 5, 7, 29; lap 27 at the machine 29 holds with
    margin 0 (12, 23, 4, 31). Unstick round at the brick (the table of every approach and where it stops).
    Three ideas: the class machine (along a class of a lap that shares no row the machine is the two-class
    machine T_n with tooth distances a_p / n, PROVED; every two-class machine on the rows is some T_n); a hole
    against a row (the array F_k(q); F_2(M) - F(M) <= F_2(M) - F_2(M - p)); the lap enters through the spectrum
    (slice t holds at every lap n >= F_(t+1) - F, PROVED), with the stretch at the mirror centre. Array:
    F_k(q) to depth 12; "the row on top adds at most its period to F_k" holds at depths 1 to 5 and is FALSE AS
    STATED at depth 6 (19 -> 23: 77 against 73). Test, slide the teeth: EL' on every two-class machine on the
    rows 5..q (EL*) is FALSE AS STATED: 119 of 4,554 machines (all at q <= 17, 2,880 at 19, 16 at 23), first at
    rows 5, 7, 11 with tooth distances (2, 2, 5), lap 12, 22 against 20, one row away from the twin machine.
    Third hypothesis of EL': the tooth distance of the old rows (H3). The brick on the family (BRICK*) holds on
    all 4,554: largest hole 2, 4, 7, 11, 14, 19 against 6, 8, 12, 16, 18, 23. S1 MEASURED at q = 31..53 from the
    exact F_2 of the cards (10, 2, 12, 13, 16, 14). Line S stands at EL'(q), OPEN, and at the brick, OPEN. Next
    test: BRICK* on all 12,960 machines at 19 and on 550 extensions at 23 (F and F_2 only).
    Session 51 (`work/S/session51.md`). Line S moves from the longest run to the count of runs (owner).
    The count form of FW (card docs__covering-bound-route, put on the tree here; the card's halved coordinate
    read in columns). N(L) = the number of columns of the period from which L consecutive columns are all struck
    = the sum over the gaps g of max(0, g - L); FW(q) is N(W(q)) = 0. Hazard h(L) = (N(L) - N(L+1)) / N(L) = the
    share of the runs of length L whose next column is open; h(0) = d. The lemma, OPEN: N(L) <= P (1 - d)^L; it
    follows from the step law h(L) >= d at every L (session 54: the one-tooth form of both, at every L, is
    FALSE AS STATED; the lemma is OPEN on the lengths L >= q). On the card: the step law MEASURED exhaustively to the row
    31 (0 exceptions), PROVED at four halved lengths (the halved first step and the column hazards at L = 1, 2,
    3); the least hazard is the first halved one (rows 7..23, mechanism open); the gear recursion (remove one
    row: the count is the mean over its phases of the count for the other rows on the columns it does not
    strike; JL read on counts); "c(S) <= (1 - d)^|S|" FALSE AS STATED; open leads "the inductive hypothesis must
    be spread-aware" and "prove that min_L h(L) = h(1)". What FW needs (owner): G(q): N(a + q) <= rho N(a) for
    every a, rho = exp(-ln P / floor(W(q)/q)), about 1/400: of the runs that reach a length a, at most a share
    rho last q columns more. G gives N(W) <= 1, and N(L) is even (mirror; the window equal to its mirror holds
    an open column), so N(W) = 0.
    Owner's runs recorded: A (h(L) >= d at q = 5..29, least h/d over L >= 1 at L = 2: 1.167..1.134; the largest
    N(a + q)/N(a) at a = 0: 0.000235, 0.000482, 0.000192, 0.000031 against rho), B (N(a + b) P <= N(a) N(b), 0
    exceptions at q = 11..29, one at q = 7: (2, 2), 0.914), C (the peel by size alone at q = 19, FALSE AS STATED
    from depth 1; not re-run), D (the product inequality for two sets with no shared phase), E (h(L) >= d_up
    pi_L, rows above 3L + 1). Checks of A, B, D, E: 0 differences (D on 7,820 pairs of this session's design:
    688 with no shared phase, 0 above the product).
    PROVED for every q: D, by induction on the rows through the gear recursion, for any rows, strike sets and
    phase laws (the defect at each row is a product of two non-negative gains); E, with the rows above 3L + 1
    exactly the rows with no shared phase; PH0 (a phase that strikes no column of the run has at most its
    share); the need identity s_p - 2/p = n_p (lambda_p - 2/p) (a row is off its share only through the runs
    where it has a column of its own; r_p = 1 - n_p at the rows above 3L + 1); R1, the recursion of the
    covariance of a set and a further column through one row, whose own term is (2/p) d_(R-p) c_R(S)(1 - r_p);
    h(L) = 1 / (mean of what is left of a gap that has passed L columns), so the lemma is B at b = 1.
    Step 2, the first lap N(q) <= rho P by the second moment: N(q)/P <= Var X / (q d)^2 with the exact
    variance from the pair law; the covariances of one lap sum below zero at every prime to 10^7; the bound is
    at most rho at 7,867 and at every prime 7,993 <= q <= 9,999,991 (0 exceptions); Var X <= q (C_q - d^2),
    C_q = prod (1 + 4/p^2) < 1.4174, PROVED for every q, gives the first lap for every q > 10^7 (two published
    estimates). Needed below: the 995 primes 31 <= q <= 7,963 other than 7,867. G(q) follows at the pasts with
    a d <= 1 - chi(q).
    Step 3, where the build stops: G(q) for a >= 1. At a run of length L every row p <= 3L + 1 shares a phase
    with the run; from L >= q every row has a lap inside the run. Test (step 4), the next column row by row,
    q = 7..23, 526 cells: RS (each row at most its share) FALSE AS STATED (machine 5..13, L = 7, row 7: 32 of 104
    runs against 29.7); 28 exceptions, all at rows p <= L, largest 1.253 with 1,000 runs or more (q = 23, L = 21,
    row 7); the tooth whose phase also strikes the first column of the run is above 1/p, the other tooth
    below; the chain CH FALSE AS STATED in both orders (increasing: machine 5, 7, L = 2, row 7 after row 5);
    jointly 0 exceptions (least pi_L ratio 1.073 at q = 23, L = 2). The machine 5, 7: RS holds at every length
    while B fails at (2, 2). OPEN: NC(q), the run and its next column struck together at most as often as
    independently (the lemma); weaker and enough for G from some q on: BF(kappa), every row in the chain at
    most (1 + kappa) times its share, kappa < 3/2. Next test: the rows that are needed (n_p, lambda_p and the
    place of the own columns from the end of the run), LAM(q): lambda_p <= 1.6 times the share at the cells
    with 1,000 runs or more.
    Session 52 (`work/S/session52.md`). Owner's direction: the mechanisms for one prime first, part by part,
    then the lift to the pair. One tooth: rows the primes up to q, row p strikes n iff p | n, period q#.
    Kernel `OnePrimeWalk.lean` (re-created, compiled alone, standard axioms): `home_open`, `mirror_open`,
    `first_open_prime` (the first open column after 1 is a prime above q; no window), `walk_lands` (for q >= 3
    it exists below q# and is the least prime above q): the one-tooth RANGE. The parts side by side and the
    one-prime test of the mechanisms recorded (owner): the walk and W proved in one prime; S2, V, the flip and
    the lander chain not proved in print in one prime; the run against the window in print to an unstated
    constant and explicitly for 50 to 10,000 rows. Owner's runs B1-B5 recorded and checked: B1 (the lap length is
    free; first lap open at no prime), B2 (one tooth: hazard, B, RS and CH fail as in two teeth), B3 (SD, H FALSE
    AS STATED), B5 (GF: E z^X <= (1 - d + d z)^L, with its closure through the rows with no phase on two
    columns of the window): 0 differences but the prime 50,891 for "50,877". B4, the mean law M1: on the
    owner's range L <= q none above zero; "at every L" FALSE AS STATED in two teeth (rows 5, 7, 11, L = 77,
    S = 77/3645).
    The build. C0 PROVED: P (1 - d)^W < 1 for every q >= 5, so the lemma at L = W gives FW at every q. C1 PROVED
    in one tooth with a closed form (P(0 and j open) = sum over g | gcd(j, q#) of c_g / g and the multiples of
    g up to L number at most L/g); the pairs of openings a multiple of an outside prime r apart are at most 1/r
    at every range. Its lift stops: in two teeth the comb of one row is late (W_p(L) <= 4L/p, PROVED), the
    combs of two or more rows are not (rows 5, 7: {0, 5, 7, 12} mod 35). C2 PROVED: the closure of GF on both
    sides of z = 1, both teeth (range: rows p >= L/2 in one tooth with the row 2 below, rows p > 3L - 2 in two
    teeth); with integer certificates GF holds at every L <= 46 (one tooth) and L <= 10 (two teeth) for every
    q, and at every L for the rows 5, 7. C3 PROVED, both teeth: E_(M+r) z^X = E_M w^X - E_M IS + E_M SH,
    w = z + t(1 - z)/r, IS the surplus of independent strikes, SH carried by the windows where a phase of r
    strikes two openings; so GF for every machine follows from IND (E_(M+r) z^X <= E_M w^X) at every top row.
    Test on C3 (machines to 19, both teeth, every L <= 6r + 40): one tooth D3 <= 0 at every cell (58,400 on the
    wide grid); two teeth D3 > 0 only at the row 7 on the row 5 (exact: L = 10, z = 3/4,
    101677/2409451520), 0 of 55,840 cells at the top rows 11..23. IND in two teeth FALSE AS STATED at 5 + 7.
    X_L is below the binomial in the convex order at every L <= 178 on fifteen machines (integers). C4: in
    the first shared case of one tooth (2r < L <= 4r) GF(M + r) follows from GF(M) and PAIR(z): the pairs of
    openings 2r apart, weighted by z to the count of the other openings of the window, are at most 1/r of all
    pairs; PROVED at z = 1, MEASURED below (ratio at most 0.581), OPEN at 0 < z < 1: the build stops at the
    count of the other openings around a pair 2r apart. Next test: the classes given the count, CL(r, L, k).
    Session 53 (`work/S/session53.md`). Owner's runs after session 52 recorded and checked in integers, 0
    differences: IND with any row taken out (one tooth 0 cells above zero; two teeth the row 7 only); the
    count-by-count form and PAIR(z) at small z FALSE AS STATED (M = 2, 3, 5, r = 7, L = 20, k = 4: 2 windows around
    the mirror centre, ratio 1.1667; M = 2..19, r = 23, L = 70, k = 6: 1.5333); the open-against-struck law OS:
    T_k = d E[L - X; X >= k] - (1 - d) E[X; X >= k + 1] >= 0 for every k (the rest of the window holds no more
    openings beside an open column than beside a struck one), 0 exceptions on every machine run but the rows
    5, 7 in two teeth (five cells); SB (U_k >= 0) and the convex order with no exception.
    The build. B1 PROVED: (1 - d + d z) G' - L d G = (1 - z) sum T_k z^(k-1) and the same with U and 1; OS gives
    TS (sum T_k z^(k-1) >= 0) gives GF at every z >= 0; SB gives E z^X <= exp(-L d (1 - z)); at L = W, OS or TS
    gives FW at every q and SB at every q but 7, 13, 19. B2 PROVED, both teeth: OS passes through an easy row
    (T'_k = (1 - (k+1) theta) T_k + k theta T_(k+1) + d theta^2 k [(k+1) a_(k+1) + (L - k) a_k]), through an
    independent row (T becomes (1 - theta)^2 T(w)) and from one period to every length; with the integer
    checks OS holds at every L <= 58 for every q in one tooth and at every L <= 10 in two teeth, and at every L
    on the machines 2..2 to 2..13 and 5, 5..11, 5..13, 5..17; TS at every L on the rows 5, 7. B3 PROVED: through
    any row at any range T'_k = (easy right side) + (1/r) { d'(L - k) V_k - [d'(L - 2k) + k + 1] V_(k+1) +
    k (1 - d') V_(k+2) }, V_j counting the pairs of openings struck by one phase; the only negative part is at
    V_(k+1). B4, the first shared range of one tooth: the build stops at nu_(k+1) = E[N_2; X = k + 1], the
    windows with k + 1 openings that hold a pair 2r apart; the statement needed is UB,
    [d'(L - 2k) + k + 1] nu_(k+1) <= (r - k - 1) T_k + k T_(k+1) + (d/r) k [(k+1) a_(k+1) + (L - k) a_k], or the
    three-term one; tails do not enter with one sign. Test (top rows 7..23, 2,392 cells): the recursion exact;
    T'_k >= 0 at every cell; UB at every cell, largest 0.8025 (r = 7), always at k + 1 = the least count of the
    length; the shared term takes at most 41 per cent of the easy terms at r = 7 and 5 per cent at r = 23. The
    windows of A2 at (23, 70, 6): two mirror pairs near 4,557,144, six openings, the pair 46 apart is the first
    and the last. Two teeth: the same term; the row 7 on the row 5 is an exception of OS. Next test: the
    windows at the least count, LC(r).
    Session 54 (`work/S/session54.md`), one tooth. Owner's runs recorded and checked, 0 differences: the
    aligned windows (three exhibits), the merge law with the tables to 2..31, the recursion of D through an
    easy row, DK and NC at a tilt FALSE AS STATED on 2..7 to 2..13.
    PROVED. Theorem A: on the starts aligned with P_y the mean count is d_q/d_y times the count of the machine
    y; G_q(z; L) >= G_y(z^(d_q/d_y); L) >= (1/P_y) z^(X_y d_q/d_y) at every z > 0. The gate in closed form: a class
    of share 1/P_y with mean count rho L d_q exceeds the exponential form when L d_q (1 - rho + rho ln rho) >
    theta(y) and the binomial form when L K(rho d_q, d_q) > theta(y). The step of rho is the band factor of the
    card anchor_window: rho(L, r) = rho(L, r-)(1 - beta_r/r)/(1 - 1/r), beta_r the strikes of the row r at its
    home phase over the fair share; in one tooth the live factor equals the card's two-teeth values within
    0.02 in every band. Lemma K and theorems F, Z: for L - 1 <= m < q, N_q(L)/P_q lies between
    G_m(1 - (d_q/d_m) e^s; L) minus a tail and G_m(1 - d_q/d_m; L): below the top rows the lemma is GF on the
    machine cut at L, at one tilt.
    FALSE AS STATED as laws for every q (each with 0 exceptions on the machines enumerated): the lemma
    N(L) <= P (1 - d)^L at every L and the step law at every L (every prime q with 231 <= ln q <= 501 at
    L = 1,000,000,001: N(L) >= e^34,057 P (1 - d)^L, from the class centred on a multiple of P_12983); GF, the
    convex order, TS, OS at L <= W(q) (q = 7,559, class of y = 1,153); SB and the exponential form (q = 8,017);
    on one machine at every L (457 and 467 with the count above the mean at L near 2 y^3.1; 739 and 809 with
    the count below); OS in the first shared range of the top row (q = 9,999,991, L = 4q); IND for every case
    and tilt (one of the cases r <= 739 at L = 8,736,007; which one is open); the three-term statement of
    session 53 at every range; the chain at every length (tops with ln q >= 63).
    The chain (owner), PROVED as a frame: z_r = 1 - d_q/d_r; IND at the cells (r, z_r, L), r = 3..q, with the
    row 2 alone, gives N(L) <= P (1 - d)^L. The step law by the same cells through (I3):
    (1 - d + d z) G_L(z) - G_(L+1)(z) = (1 - z)^2 sum D_k(L) z^k, D_k = P(X <= k, next open) - d P(X <= k). The
    recursion of D: through an easy row D'_k = (1 - (k+2) theta) D_k + (k+1) theta D_(k+1) +
    d theta^2 (k+1) a_(k+1), DK (D_k >= 0 at every k) passes, and NC holds at every L <= 57 for every q;
    through any row with the shared term theta { VY_(k+2) - VY_(k+1) - mu_(k+1) - d'(V_(k+2) - V_(k+1)) }; for D_0
    the easy line holds while no gap of M is a multiple of r (to r = 67), the merge law at the count 0.
    Test, the gate on the chain, top 49,999, L = W and L* = 933,651: 0 of 13,171,277 cells broken at each
    length on both windows; least margin 2,910.87 at (r, y) = (3, 2) at L*; the gap of rho over
    (1 - z)/ln(1/z) is 0.0800 at the row 3. On the tops 5..23 every chain cell holds at every L <= L*.
    Line S stands at the lemma on the lengths L >= q, where every row strikes a column of every window:
    FL(q, L): N(L) <= P (1 - d)^L for q <= L <= L*(q), used by the walk at L*(q) alone; frame: the chain at that
    length. Next test: the gate on the lengths L >= q for every top (FG).
    Session 55 (`work/S/session55.md`), one tooth, the cut share kappa: LEM(kappa) N(L) <= P (1 - kappa d)^L,
    GF(kappa) E z^X <= (1 - kappa d (1 - z))^L on [0, 1], NC(kappa) h(L) >= kappa d, EXP(kappa). Owner's runs checked,
    0 differences (the instance of Z against kappa: LEM(0.98) exceeded, LEM(0.97) not; the room on 2..11 to
    2..23; ln P / (W d) = 0.00230 at 49,999).
    PROVED. B1, closed forms: a class exceeds GF(kappa) exactly when rho < kappa and L K(rho d_q, kappa d_q) > theta(y)
    (the machine q = y the worst), EXP(kappa) when rho < kappa and L d_q kappa I(rho/kappa) > theta(y); Z exceeds
    LEM(kappa) only when rho (1 + x/2) < kappa/(1 - kappa d_q) - theta(y)/(L d_q); the classes decide NC(kappa) only
    through LEM(kappa); on the cells of the instances the next column is struck by a fixed row (hazard 0 on the
    class). Proposition R: no class with L <= y^2 (centred h <= y^2) exceeds GF(7/8), EXP(7/8), LEM(7/8), every y,
    every q (prime bounds for y >= 293, exact count below). For every kappa >= 0.895 (each kappa above
    e^gamma/2 = 0.8905 with its own threshold) the machine y at L = y^2 exceeds GF(kappa) and Z exceeds LEM(kappa):
    FALSE AS STATED there, explicit thresholds (kappa = 0.9: ln y >= 71.25 for GF). The row step with a cut share
    through C3; in the first shared range E SH <= (1 - z)^2 c E[(z e^eps)^X] from N_2 <= X/2 and GF(kappa) at a
    higher tilt; for every row with the factor (mu_r - 1) z^(-(mu_r - 2)), mu_r = ceil(L/(2r)).
    MEASURED. Grid to 10^9 (both windows, every prime y to 10^6): least rho 0.923669 (centred, y = 21,391,
    L = 2 * 10^9 + 1); no class exceeds GF below kappa = 0.94157, EXP below 0.94206, LEM below 0.95388. T1: the
    chain at every length q/100 .. L*(q), tops 101 to 10,000,019: 0 broken cells, least margin on L >= q at
    (3, 2, q): 2.62 to 13,366. T2: 0 cells broken at kappa = 7/8.
    FALSE AS STATED: DK(7/8) and NC at a tilt with 7/8 (2..11 at L = 400, 2..13 at L = 224, z = 1/20); NC at a tilt
    with share 1 on 2..17 (L = 168, z = 1/20); the chain with any cut share from kappa = 0.0016 on the grid.
    The build stops at B4: at a row with 4r < L (every row of the machine at the walk's length) the proved
    bound uses up the share by the row 43 to 67 at L = W(49,999); the exact term is the shared strikes with
    openings of the same class between them, E_M[sum over c with m_c >= 3 of sum over i (m_c - 1 - i) z^(X-2-i)].
    Line S stands at LEM(7/8) for every q. Next test: the multi-strike term S(r, L, z) against its proved factor.
    Session 56 (`work/S/session56.md`), one tooth, band classes: the starts s = 0 modulo the rows of a band
    (y1, y2], the rows up to y1 and above y2 free. Owner's runs checked, 0 differences (the five exact counts of
    the fixed columns; the thresholds of the owner's model 23.0, 31.5, 84.5, 235.0; the cell (3, 2)).
    PROVED. Theorem A for any set of rows in phase; the identity of the fixed columns of a band at
    L < nextprime(y2)^2, C = Psi(L, y1) + sum over y1-smooth s <= L/y2 of (pi(L/s) - pi(y2)) (0 differences on the
    five counts); the two-term bound of C (Bonferroni, partial summation over the exact primes to 10^9 and the
    bounds of Rosser and Schoenfeld above); theorem Z with a band. Theorem B: for every kappa > 0, on every large
    machine, a band class exceeds EXP(kappa) and GF(kappa) at a free length and at L*(q); LEM(kappa) and NC(kappa)
    are exceeded through Z with a band at lengths below q. FALSE AS STATED with explicit instances: GF and EXP
    at kappa = 7/8 from ln q = 26 (free length) and at L*(q) for every machine with 33 <= ln q <= 200 (1 from
    24.5, 1/2 from 90.5, 1/4 at 300, 1/8 at 1,150); LEM(7/8) for every machine with 120 <= ln q <= 121 at
    L = e^46.04, LEM(1/2) at 350 <= ln q <= 351; the chain cells at L*(q) for every machine with
    425 <= ln q <= 425.4 (row q^0.97, band (r^0.35, r]) and on every sampled interval to 3,000. The conditional
    step of lemma K with shared phases holds as the owner wrote it (enumeration: 181,623 cells, 0 differences).
    MEASURED: on 2..13, 2..17, 2..19 the exact covering of the fixed columns of every band class at L >= q is
    at most 0.0931 of the independent covering (357 cells, 0 above).
    Line S stands at the lemma at z = 0 on L >= q, N(L) <= P (1 - kappa d)^L for every L >= q (OPEN). The build
    stops at the covering deficit: sum over i of ln((1 - mu_i)/(1 - delta)) against (1 - rho) L d - cost. Next
    test: that deficit, split by its three parts, on the band classes of 2..13 to 2..23.
    Session 57 (`work/S/session57.md`). Part 1, one tooth: the covering deficit of every band class on 2..13 to
    2..23 at every L from q to the first empty length (527 cells): every class obeys the lemma (least slack
    3.68), the need negative at every cell; the shared-class part (rows with an earlier column in the class of
    c_i: forced strikes and certain misses together) carries most of the deficit, 3.4 times the rows used up
    on 2..23; the raised shares are positive. The runs longer than q: the aligned runs (rows up to y in phase,
    fixed columns c +- 1 struck one each) are the gaps 2 p', p' the least prime above y (22, 26, 34, 38); they
    are the longest runs on 2..13, 2..17, 2..19, not on 2..23 (gap 40, 12 runs, mixed, a free row on two or more
    fixed columns in all). Owner's 280 of 376 runs (2..17, gap 18) reproduced.
    Part 2, two teeth. PROVED: theorem A2_R (any rows in phase; the gate with twin products); lemma K2 (rows
    above m >= 3L, tail exp(-(m - 1) s/2 + 2 (e - 1) v)); theorem Z2; the identity of a band in two teeth;
    theorem B in two teeth. Owner's runs (5..10,007 to 5..20,011) reproduced, 0 differences. FALSE AS STATED for
    every q: the twin lemma at every L (every machine with 59.5 <= ln q <= 93.5 at L = 10^9 + 1, centred, rows up
    to 28,109 in phase, margin up to e^6,152), the step law, B, GF of session 52 (5..10,007, L = 16,688,339,
    z = 0.87416), OS at every L. Twin band classes: rho = the square of the one-tooth rho of the same numbers
    within 1 per cent (0.55113 against 0.54585). Not decided by the classes: G(q), BF(kappa), LAM(q), M1 on
    L <= q, EL'(q), BRICK*. The twin line stands at N(W(q)) <= P (1 - d)^W(q) (FW by C0), OPEN; the classes of
    the owner's runs sit e^354,816 and more below it at L = W under the independent covering. Next test: the
    twin covering of the fixed columns on 5..19 to 5..29 at L from q to W, split as in Part 1.
    Session 58 (`work/S/session58.md`), the kernel session. PROVED in the kernel (files in `proofs/`, each
    compiled alone, one thread; 147 theorems, axioms propext, Classical.choice, Quot.sound or fewer, no sorryAx):
    K1 `LineSK1Machine` (rows, the mean over phase vectors, the period link by CRT, the shares 1 - 1/p and
    1 - 2/p, theorem A_R exact); K2 `LineSK2ThmA` (the Jensen bound of A_R and A2_R, over the starts);
    K3 `LineSK3LemmaK` (D, lemma K both sides, the tails of K and K2, the window conditions p >= L and
    p >= 3L + 1); K4 `LineSK4ThmFZ` (theorems F, Z, Z_B, Z2 and their instance forms `exceeds_of_Z_tooth`,
    `exceeds_of_Z_twin`); K5 `LineSK5Step` (the conditional step B6); K6 `LineSK6Band` (the band identity, both
    teeth); K7 `LineSK7Identities`, `LineSK7RowClosure`, `LineSK7EasyRow` ((I1), (I2), (I3), C0 for q >= 101
    conditional on the two Rosserâ€“Schoenfeld bounds, C2 both sides of z = 1, C3, the recursions of T and D
    through an easy row). The owner's `LeftPrimeWalk` rebuilt and audited, nothing to correct. Findings (the
    hypotheses the kernel needed): the left side of lemma K by induction on the rows in the union form
    P(all struck or S > s) >= max(0, 1 - Î´ e^s)^v at every real s; the share 1 - 2/p needs p coprime to 6;
    the A_R bound at every z > 0; (I1), (I2) at any total mass with U_0 = 0; the easy-row recursions of T and D
    hold count by count. The ledger of sessions 50 to 57 sorts every PROVED entry into kernel, written only, and
    resting on computed counts or published bounds (section 4). Next test: the sign steps written only (OS and
    DK through an easy row, TS gives GF, SB gives the exponential form, D1, E) in Lean; the open node stays the
    twin covering on 5..19 to 5..29.
    Session 59 (`work/S/session59.md`). Part 1, PROVED in the kernel (six new files in `proofs/`, each compiled
    alone with one thread; 247 theorems in fifteen files, axioms propext, Classical.choice, Quot.sound or fewer,
    no sorryAx): K8 `LineSK8Signs` (OS and DK through an easy row; OS gives SB and TS; TS gives GF; SB gives the
    exponential form; TS kept under independent strikes); K9 `LineSK9Pairs` (D1 both teeth, PH0, the need
    identity, E, R1; the pair law, M1 with its exact sum, the multiples of r, PAIR(1) on the pair sums); K10
    `LineSK10AnyRow` (the recursions of T and D through any row); K11 `LineSK11Gate` (the gate closed forms and
    the exceeding conditions; Proposition R (a), and (b) with the prime-count bounds as hypotheses; the chain
    frame with its base on the row 2; one period and independent strikes in generating form; the two-term
    bound); K12 `LineSK12TwinCount` (the four-case count); K13 `LineSK13Check` (OS on 2..5 to L = 30 and 2..7
    to L = 58 by kernel evaluation). Findings (the hypotheses the kernel needed): OS through an easy row needs
    d >= 0 and |V| <= L, with t X <= n from the row itself; DK through an easy row needs the next column open at
    the share d on the lower machine; TS gives GF needs the mean, the mass and d < 1; the means of the thinned
    and of the longer law are derived, not assumed; the recursion of T through any row needs only that every
    column is struck at t phases; R1 and the need identity hold for any row; the pair law and D1 in one tooth use
    no primality; Proposition R (b) does not need the 1 of Phi = 1 + pi(L) - pi(y). Stopped: the coefficient
    forms of the independent row and of one period (OS, DK), the run form of E, and the integer checks above 2..7
    (2..23 is 2.4 * 10^6 times the 40 s of 2..7). Part 2, MEASURED: the twin covering of the classes of the rows
    up to y on 5..19, 5..23, 5..29 at L from q to W: exact below independent at 51 of 51 cells; every class below
    the twin lemma (least slack 3.68, 4.35, 5.31); the rows used up (U) the largest negative part at every cell
    (0.62 to 0.68 of the sizes), the shared-class part (SF) positive at 37 of 51 (a phase striking two classes,
    SFp, positive at every finite cell); every class empty before W (first empty L = 25, 33, 43 at y = 5).
    FALSE AS STATED: mu_i >= delta at every column of a class (5..19, y = 5, column 17, mu/delta = 0.116).
    Next test: the coefficient forms in Lean; on the open node, the per-column parts (R_i + U_i <= 0,
    SFp_i <= -U_i) and the R1 peel of the class covering, top row first, for an order with every row term
    nonnegative.
    Session 60 (`work/S/session60.md`). Owner's findings: (F1) `LineSK13Check` proved a Boolean, its link to the
    machine was written only (closed this session); (F2) every class of the low rows (every phase tuple), not
    only the aligned one: D > 0 at 0 of 1,750 cells, least slack 3.680, 4.354, 5.223 (5..29: the row 5 at the
    phase 2, L = 29; the aligned class is not always the least), largest D -0.103 (5..19, y = 11, phases
    (2, 0, 6), L = 19); (F3) the class average N(L)/P = E_low[exact_f], so D_f <= 0 at every class with GF of
    the low machine at z = 1 - delta gives the twin lemma; on a machine above the lemma at L < q a class has
    D_f > 0. Part 1, PROVED in the kernel (five new files, 309 theorems in twenty files, standard axioms, no
    sorryAx): K14 `LineSK14Link` (`osAt_link`: osAt ps L = true gives OS on the machine, d = A/P derived;
    `os_2_3_5_machine`, `os_2_7_machine`); K15 `LineSK15Classes` (`class_average`, `exactC_eq_c`,
    `F3_reduction` for any rows with no other hypothesis, `F3_period`, `F3_twin`, `exists_class_above`;
    `row_five_base`: the row 5 alone obeys GF at every L and every z >= 0, the counts X = 3m + c_f(r) computed in
    the kernel, z^3 <= ((2 + 3z)/5)^5 with the factor (1 - z)^2); K16 `LineSK16Coeff` (one period in
    coefficients with no identity theorem: T_k(L + P) = T_(k-A)(L) + A (1 - d) a_(k-A), 0 below A by the mean;
    D_k(L + P) = D_(k-A)(L); independent strikes by the identity theorem for polynomials: OS and DK kept);
    K17 `LineSK17RunE` (the exact no-share bound in two teeth is p > 3L + 1 on distances <= L, with the
    instance row 7, phase 6, columns 0 and 2 at p = 3L + 1; the 3L + 4 of session 59 was the hypothesis of
    `twin_one_each`, which asks 3L' + 1 where 3L' - 1 suffices; E in run form, NoShare derived); K18
    `LineSK18PairSum` (E C(X, 2) = sum (L - j) P(0, j open), any shift-invariant pair law; one tooth with no
    primality). Not reached: N(L) even, Delta_2, the step of rho, C1 in two teeth. Part 2, MEASURED (every
    class of y = 5, 7 on 5..19, 5..23, 5..29, the chain gated against N(L) by the struck runs of the period, 0
    differences): GF of the rows 5, 7 alone at the three tilts, L <= 200, and on a grid of z: 0 exceptions;
    D_f <= 0 at every class and every L (0 cells with D_f > 0; largest at L >= q: -1.697, -2.349, -3.197 at
    y = 5); the F3 slack (the low GF slack at the tilt) 0.543, 0.531, 0.559 at L = q, the class part carrying
    the rest of the twin slack (2.02, 2.49, 3.39); N(L) <= P (1 - d)^L at every L <= W on the three machines.
    R_i + U_i <= 0 (the miss after the raised shares and the used-up rows is at least delta): 1,536 columns,
    0 exceptions. FALSE AS STATED: SFp_i <= -U_i (5..19, the row 5 at the phase 1, column 19: misses 0.3904,
    0.3904, 0.5333, 0.8750, 0.7031; 150 exceptions, all after SFc has driven the miss to 0.78..0.98); "some order
    of the free rows has every R1 row term >= 0 at every prefix with Delta >= 0" (5..19, the row 5 at the phase
    0, prefix 5; on 5..19 no order at 19 of 54 (y = 5) and 58 of 253 (y = 7) prefixes). The node stands at:
    D_f(W) <= 0 for the five classes of the row 5 (equivalent to FW by F3 and `row_five_base`). Next test: the
    column chain and R_i + U_i <= 0 in Lean; the shared-class part summed over the run, on the five classes of
    the row 5.
    Session 61 (`work/S/session61.md`). Owner's findings: (G1) at L = W the class statement is FW split by the
    phase of the row 5 (with C0, P (1 - d)^W < 1: the lemma at W is N(W) = 0, every class empty, and a class with
    a start left has D_f > 0), so it adds content only through an argument across L from q to W that uses
    L >= q; (G2) SF summed against -(R + U) summed is D_f <= 0 restated; (G3) `F3_twin` and `row_five_base` were
    not composed. PROVED in the kernel (five new files, 353 theorems in 25 files, standard axioms, no sorryAx):
    K19 `LineSK19Compose` (`twin_from_row5`: D_f <= 0 at the five classes of the row 5 gives N(L) <= P (1 - d)^L
    at every L; `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`, `class_left_above` under
    P (1 - d)^L < 1, both directions of G1; `FW_classes_C0` at W with the bounds of Rosser and Schoenfeld as
    hypotheses); K20 `LineSK20Chain` (`muU_twin`: R_i + U_i <= 0, mu^U_i >= delta, at every column of every class
    on every machine; the Harris step row by row with Chebyshev's sum inequality on each row; hypotheses rows
    p >= 2 only, any marking of the old rows, so the shared classes play no part in R + U <= 0); K21
    `LineSK21Split` (`rest_nonneg`: the rows above 3L + 1 cover at most independently); K22 `LineSK22Even`
    (N(L) even for L >= 1, rows p >= 5, no primality: the mirror involution s -> 1 - L - s mod P has no fixed
    struck start); K23 `LineSK23DeltaRho` (`delta_two`: the closed form of Delta_2; `Phi_step`, `rho_step`: the
    step of rho is the band factor). C1 in two teeth not reached. MEASURED (the prefix slack
    s_f(i) = i ln(1 - delta) - ln P(c_1 .. c_i struck) on every class of y = 5, 7, 5..19 to 5..29, gated against
    N(L), 0 differences): spending columns 16, 13, 20, 33, 21, 52; on the classes of the row 5 they come 5 columns
    apart, where the row 7 (h = 5) links c - 5 to c; least slack after the first spending 0.1244, 0.1031, 0.0892
    (the phase 2, column 10), 0.81 delta^2 on each machine; every drop at y = 5 covered by the gains of the
    earlier columns sharing a class or a phase with it (T1h: 57 drops, 0 exceptions; the row 7 alone 54).
    FALSE AS STATED: every drop covered by the gains of the columns sharing a residue class (T1, 53 exceptions;
    5..19, the row 5 at the phase 0, column 17: drop -0.4486 against gains 0.1584); the same per single row (T2)
    and net (T3); T1h at y = 7 on 5..19 and 5..23 (the phases (0, 4), column 7: the only link is to the column 1,
    whose gain is 0). The split at the rows p <= 3L + 1: empty at L >= q; at L < (q - 1)/3 the rest >= 0 at every
    cell (PROVED, `rest_nonneg`), the small-row part negative at the phase 2, L = 3. The node stands at FW(q),
    equivalently every class of the row 5 empty at W. Next test: T3h (each gain paid once to the drops linked by a
    class or a phase) row by row on the five classes of the row 5, L from q to W; kernel: C1 in two teeth.
    Session 62 (`work/S/session62.md`). MEASURED: T3h (each gain paid once, forward, to the drops linked to it by a
    class or a phase of a free row; maximum flow and oldest-first) on the five classes of the row 5, 5..19, 5..23,
    5..29, every L to W: 57 drops, 0 exceptions; every payment is a phase link (flow 3.37, 2.22, 1.88 through the
    row 7 at distance 5; 0.67, 0.83, 0.67 through a link of the rows 11 and 13 at distance 4; 0.81 through the row
    29 on 5..29), none through a shared residue; the row 7 alone pays 54 of the 57, the other three are the phase
    2, column 10 on each machine, paid from the column 6 by the rows 11 and 13; at most 0.30 of the gains used.
    PROVED in the kernel (`LineSK24Link`, 7 theorems, 360 in 26 files): `no_link_no_drop` (a drop needs a link: no
    phase on c and an earlier fixed column gives mu >= delta, by the Harris step with the exact miss; any rows);
    `t3h_prefix` (a forward plan gives s_f >= 0 at every prefix); `FW_of_lt_two`, `Nwin_anti`, `FW_two`,
    `FW_iff_classes_two`, `lt_two_of_rate` (with N(L) even, FW needs the lemma at one L <= W with
    P (1 - d)^L < 2: L = 51, 70, 91 against W = 57, 84, 135). FALSE AS STATED: T3h for every machine (a forward
    plan at W is a plan at every prefix, so it would give the twin lemma at every L; the machines with
    59.5 <= ln q <= 93.5 at L = 10^9 + 1, session 57, with `exists_class_above`). So L >= q enters through payments
    that are not only forward. C1 in two teeth not reached in the kernel (the comb term of g = 35 is positive at
    L = 5). The node stands at FW(q), needed at one L with P (1 - d)^L < 2. Next test: a machine family with a
    negative prefix of a class of the row 5, T3h-W at L >= q (payments both ways inside the window) against T3h.
    Session 63 (`work/S/session63.md`). Owner's notes: (H1) the class covering does not depend on the order of the
    chain, only the prefixes do; T3h-W is T3h for some order; the session 57 refutation touches only the
    left-to-right prefixes. (H2, owner's working, not checked) at L >= p every phase of the row p strikes the window
    at least twice, so no free row is spare; below q some rows strike once or not at all. PROVED in the kernel
    (`LineSK25Order`, 4 theorems, 364 in 27 files): `chainProd_eq`, `chainProd_order` (H1, first part: the product
    of the chain factors along any order is the covering of the set). MEASURED, the test family (search over 587
    sets F of primes 7..53 with prod F <= 2e5, rows {5} âˆª F): 677 negative windows in 225 sets, every one with the
    row 7 (0 of 362 sets without it): the row 7 is the only free row with the link distance 2, and the classes
    2, 3, 4 of the row 5 begin with two fixed columns 2 apart (F = {7}: s = ln(4/7) = -0.5596 at L = 3); two more
    at L = 15 ({7, 11, 17}, {7, 11, 19}, class 2). On eleven test sets (210 windows with a negative left-to-right
    prefix): an order with every prefix >= 0 exists at 176 of the 176 windows that are themselves >= 0 (exact
    subset search), the greedy order (the column with the largest conditional miss next) finds it at 176, and T3h
    holds in the greedy order at 176; forward T3h at 0. FALSE AS STATED: every fixed order rule (right to left 66,
    from both ends 88, centre out 66 of 176; F = {7, 11, 13}, class 3, L = 9); "T3h-W is T3h for some order" (T3h-W
    with the left-to-right increments at 128 of 176; F = {7, 11, 13}, class 3, L = 5: the drop at the column 4 is
    linked only to the column 2, whose gain is 0). H2: every negative window has a free row p > L (677 of 677), a
    weak test (3 of 14,900 windows have every free row p <= L). C1 in two teeth not reached in the kernel. The node
    stands at FW(q); the open piece in the form the family supports: at L >= q, T3h in the greedy order on the five
    classes of the row 5. Next test: that statement on 5..19 to 5..29; H2 on a family reaching L >= max F.
    Session 64 (`work/S/session64.md`). The written proof at the real length, step by step: (1) FW(q) from the
    class bound at one L with q <= L <= W and P (1 - d)^L < 2, (2) the chain in any order, (5) mu^U_k >= delta,
    (6) no link no drop: kernel theorems; (3) at L >= q no row above 3L + 1 (`no_rows_above`, so `rest_nonneg`
    covers no row there) and (4) at L >= p every phase of the row p strikes two columns of the window
    (`twin_two_strikes`, p prime >= 5): PROVED in the kernel (`LineSK26Real`, 5 theorems, 369 in 28 files).
    FALSE AS STATED: (4) on the fixed columns of a class (5..23, L = 23, class 2, row 13, phase 0: window columns
    9, 13, 22, only 13 fixed). Step 7, OPEN, the first step that does not go through: Lambda(L) <= G(L) on each of
    the five classes, Lambda the link term sum ln((1 - mu_k)/(1 - mu^U_k)), G the R + U gain
    sum ln((1 - delta)/(1 - mu^U_k)). MEASURED on 5..19, 5..23, 5..29 at every alive L >= q (136 cells, 0
    exceptions; the losses alone at most 0.784 of G); only the first 1 or 2 columns of a class are link-free;
    every class is empty from L = 21..25, 32..34, 41..43 (direct sieve: longest struck run 24 and 33), below the
    factor-2 L 51, 70, 91; at the death column mu_k = 1 against mu^U_k = 0.36 to 0.53: the end of the class is
    carried by the link term. Next test: step 7 in two halves at L >= q (a union bound on the loss at a linked
    column by the rows on the linking phases; the alive tuples at the death column).
    Session 65 (`work/S/session65.md`). The death of a class. Gate: the longest struck run of 5..29 over its whole
    period (open columns built by the Chinese remainder theorem) is 42, as the chain (24, 33 on 5..19, 5..23).
    PROVED in the kernel (`LineSK27Death`, 20 theorems, 389 in 29 files): U1, the loss at a linked column,
    1 - mu_k <= (1 - mu^U_k) + beta_k (`union_twin`; 0 exceptions at every column of the three machines); the
    death move (`death_move`: at a column every alive tuple leaves open, each one-row move onto it opens a pin of
    that row, a column of E struck by that row alone); rigidity in two teeth (`twin_rigid`: a phase is fixed by
    one column in each of its two classes; `twin_neighbour_minus`, `twin_neighbour_plus`: the other phases on one
    class are the neighbours f -+ 3^-1). The law of the death: the class survives the fixed column c iff some
    alive tuple has a free row on c, a free row with no pin, or a free row with its pins in one class and c in the
    other class of the neighbour phase keeping it. MEASURED at the death columns: every row of every alive tuple
    has a pin at a non-link distance from c* (1,275, 66, 35 pairs); every alive tuple rigid (pins in both
    classes) on 5..23 and 5..29 (11 of 11, 5 of 5), 1 of 255 on 5..19. FALSE AS STATED: every row strikes two
    columns of E at the death (5..19, class 2, row 19); the last strike within p columns at 95 per cent (5..23,
    0.909). Open step: R(q) <= L2(q) - 1 (24, 33, 42 against 51, 70, 91), through a bound on the run of a rigid
    tuple. Next test: the rigid point of each tuple alive at the death; kernel: the death law assembled over
    tuples, the persistence of pins.
    Session 66 (`work/S/session66.md`). The pins of the rigid tuples. PROVED in the kernel (`LineSK28Rigid`, 21
    theorems, 410 in 30 files): the death law over tuples (`death_iff`: the class dies at c iff no valid alive
    tuple has a one-row move onto c keeping E struck; `death_iff_pins`: iff every such move misses a pin);
    `move_keeps_iff` (a move keeps E struck iff the new phase strikes every pin); the persistence of alive and of
    pins (`alive_mono`, `pin_persist`, `rigid_persist`); two teeth: the row strikes c iff c is congruent to one of
    its two pins (`twin_hit_pins`), the phase is the only one on both pins (`rigid_phase_unique`), a rigid tuple
    has no alive one-row neighbour (`rigid_isolated`), and a rigid tuple whose pins are P ends its run at the
    first fixed column congruent to no pin of P modulo its row (`rigid_run`; 17 of 17 rigid tuples); U1 with K20's
    old marking, no hypothesis beyond the rows (`oldOK_of_old`, `union_twin_old`). MEASURED: rigidity comes 2 to
    7 columns before c* (rigid points 28..32 on 5..23, 36..40 on 5..29); the pins are 83 to 92 per cent of E, the
    rest 1 to 4 columns struck two or three times. FALSE AS STATED: R1 (rigid from a column at most q: 0 of 16);
    R3 (placement in first-pin order: 164, 6, 14 exceptions, every one at a column struck by two or more unplaced
    rows; PROVED, written: the placement holds at every pin step); the move components of 5..19 products (a
    component of 6 on three two-phase rows). Open step: R(q) <= L2(q) - 1, in the pins' coordinates the first
    column congruent to no pin at most L2(q). Next test: the run end of every tuple rigid at a column r, against
    "ends before r + q"; kernel: the one-class move, the placement law at the pin steps.
    Session 67 (`work/S/session67.md`), side line: the mirror walk on both legs and the walk steps of
    twins. PROVED in the kernel (`MirrorLegs`, 26 theorems): the mirror walk on the leg e with one proof for
    both legs and no factor step (`leg_walk`: home open; the mirror image 6P + e of the other leg's home open
    on the leg e; the first stop at a column at most P; below (q + 1)^2 a prime above q); the landing below
    (q + 1)^2 iff a prime of the leg in the window (`lands_iff_prime`); one leg lands by Bertrand
    (`one_leg_lands`); both legs for 5 <= q < 788537 (`both_legs_land_upto`); the pair shift, right at n iff
    left at n + h_p (`shift_law`; the brief's n - h_p FALSE AS STATED at row 5, column 4); the twin column in
    the rows' coordinate, d_L outside {0, p - h_p} (`twin_cell_iff`, 0 of 412); row 5 next to every twin
    column (`twin_neighbour_five`, `quad_class_five`, 0 of 112); the columns h_p back and on free of the row
    (`back_column_free`, `fore_column_free`). MEASURED on 5..5 to 5..29: equal stops between twins 0.471,
    alternation 0.226, one-row blocks 0.596 to 1.0. OPEN: (e) for every q >= 5, a prime of each leg in
    (q, (q + 1)^2). Next test: q^2 + q + 1 with a prime factor above q, q prime to 10^6 (the right leg).
    Session 68 (`work/S/session68.md`), main line: the tuples rigid at a column. MEASURED on 5..19, 5..23, 5..29,
    every tuple of every class (1.6e6, 3.7e7, 1.1e9): 3, 28, 60 tuples have a rigid point; every one ends its run
    before r + q (e - r0 at most 2, 5, 7; at most three struck fixed columns after r0; the run ends at the next fixed
    column in 59 of 91). Mechanism: rigidity is a near partition (pins 80 to 95 per cent of E_r0); the strikes after
    r0 are the copies, k p on, of strikes of E_r0, and they reach at most three more fixed columns. PROVED in the
    kernel (`LineSK29Move`, 9 theorems; audit 446 in 32 files): the one-class move and the alive neighbour it gives
    (`one_class_move`, `one_class_neighbour`), the placement law at the pin steps (`placement_pin_step`), 2m
    distinct pins (`pins_card`), every run ends by the class death (`dies_ends`); (e) of the mirror walk under
    `LegsLand` (`MirrorLegs.leg_walk_lands`, KH; prior art Breusch 1932). Written: e - r <= c* - f_2m. OPEN: e - r < q
    for every q; the route through c* stops at c* - f_2m < q (0.42, 0.61, 0.69 of q). FALSE AS STATED: q^2 + q + 1
    with a factor above q (owner, q = 67); the share of rigid tuples 0.01 to 5 per cent. Next test: the copies of
    E_r0 after r0 in the pins' terms; 5..31 by a search over pin covers.
    Session 69 (`work/S/session69.md`), main line. After rigidity, on the 91 tuples with a rigid point: T1 "A <= D"
    (struck fixed columns after r0 at most the multiply struck columns of E_r0) FALSE AS STATED (5..23, class 2,
    (4, 8, 10, 3, 2, 5): A = 2, D = 1; 4 more on 5..29); T2 "A <= R2" MEASURED, 0 exceptions, with no map (the
    striking rows lie inside R2 in 1 of 7 and 9 of 25 tuples with A >= 1). The deaths that are not rigid, every tuple
    with e >= c* - 2: the one-class neighbour ends at or after e (PROVED, `one_class_neighbour`; 0 exceptions in
    1828 moves); it passes e iff e is congruent to the moved row's new residue (u - h, u + 2h), and then ends at c*
    (120 cases); on 5..29 every such tuple is rigid. PROVED in the kernel (`LineSK30Window`, 3 theorems; audit 449
    in 33 files): `rigid_window` (session 68 section 4 steps 1 to 4 in one theorem, no alive hypothesis),
    `death_row_pinned` (at a class death every row is pinned), `twin_phase_on`. Next test: the one-class move graph
    on the tuples with e >= c* - 2.
    Session 70 (`work/S/session70.md`), main line: the peaks (a tuple ending at e with no one-row move that keeps
    the fixed columns below e struck and strikes e). PROVED in the kernel (`LineSK31Peak`, 7 theorems; audit 456 in
    34 files): `neighbour_end_ge` (N1), `peak_row_pinned` (every row of a peak pinned, every phase on e misses a
    pin), `peak_card` (m <= |E|), `exists_peak_above` (KH: every run end lies below some peak end; the walk
    terminates), `death_peak` (c* is the largest peak end). Written: a tuple ending at e is a peak iff every row is
    pinned and every one-class row has its new residue (u - h, u + 2h) off e. MEASURED, every peak of 5..19,
    5..23, 5..29 by a cover search from the pins (5529, 41,730, 400,634): the least peak end is f_{m+1} in all 15
    classes, an exact partition (one pin per row); rigid share 0.054, 0.067, 0.015 per cent; mode of k is m - 1.
    FALSE AS STATED: P1 (5..19, class 0, (3, 2, 5, 6, 7) at c*: two rows A only); M1, a path of one-class moves
    from every non-rigid tuple at c* - 2 to c* (141 and 18 exceptions, all peaks at c* - 2). Next test: the descent
    of the peaks (a one-row neighbour that is a peak with a smaller end).
    Session 71 (`work/S/session71.md`), main line: FW in the class a is exactly "no peak ends at a fixed column >=
    L2". PROVED in the kernel (`LineSK32PeakIff`, 9 theorems; audit 465 in 35 files): `peak_iff` (a tuple ending at
    e is a peak iff every row is pinned and every one-class row has its new residue off e), `both_pinned_passes`,
    `cstar_pinned` (KH: c* is the largest end of a pinned tuple), `peak_local_max` and `no_descent` (the peaks are
    the local maxima of the run end under one-row moves; peaks with different ends are never one-row neighbours).
    FALSE AS STATED: D1 (a one-row descent from every peak to a peak; every peak an exception, by `no_descent`), D2,
    Q1 (D >= e - f_{m+1}; D <= the fixed columns in [f_{m+1}, e), written). MEASURED: the peaks at c* are near
    partitions (D = 1 to 4; on 5..23 and 5..29 every such column a residue repeat of a pin). Next test: the
    two-row neighbours of the peaks.
    Session 72 (`work/S/session72.md`), main line, a written proof attempt for every q, no enumeration: "a peak at e
    has e <= L2(q)". Step 1 (the strike budget of a row on the fixed columns, F1 exact with its rounding) and step 2
    (|E| = sum of S_p - sum over D of (mult - 1)) PROVED in the kernel (`LineSK33Budget`, 6 theorems; audit 471 in
    36 files). The bare count bounds e only for s(q) < 1 (q <= 23: 218, 582) and there above L2 (51, 70). Step 3,
    the overlap bound, OPEN and ROOT: T3 is FW in the class a restated. No peak fact helps (pins, peak_card, the
    one-class residues and the near partition are local or point the other way). Pairs force coincidences only
    when p p' <= N/5. The rows above sqrt(L2) carry a count share 0.56 to 0.84 (q <= 10^6), tending to 2 ln 2. The
    overlaps must come from three or more rows together. Prior art: Iwaniec y^2 (one residue); no known bound
    reaches L2 ~ 0.4 q ln^2 q. Next test: part (ii), a row above sqrt(N) on the open set of the rows below.
    Session 73 (`work/S/session73.md`). The two legs as one walk (owner's question). PROVED in the kernel
    (`LineSK34Legs`, 19 theorems): the turn n -> P - n exchanges the legs; equal steps at the mirror; the step
    difference is a palindrome, D(P - n) = D(n - 1); an aligned column t P/5 strictly inside (0, P); at the first
    aligned column n*, k_L + k_R <= n* + 1. Written: n* is the run end of line S's real tuple, the only tuple
    symmetric under the turn, so FW(q) implies n* <= L2(q). OPEN: n*(q) <= L2(q) for every q >= 5 (T3 at one
    tuple). Part (ii) FALSE AS STATED (q = 29, row 29 phase 22: 5 hits against 4.69); (ii') holds at q = 29 at all
    35 phasings (T3 at q = 29 by count) and fails at q = 31 at 24 of 35, by at most one column. Step 3 stands at
    the joint statement for the near-maximal phases. Next test: (J) at q = 31.
    Session 74 (`work/S/session74.md`). Target corrected: FW is e <= L2, T3 at N = L2. The mirror line at the real
    tuple as a construction: origin pair, rule, first landing at the own column, landings indexed by the cofactor,
    target zone. PROVED in the kernel (`LineSK35Descent`, 5 theorems): in the window zone aligned iff twin primes
    above q; the descent. Written: C(q) for every q >= 7; FW at z_min(q) (about 1.5 sqrt q) at one tuple implies
    n*(q) <= L2(q); every tuple is the real tuple from an origin, and the top tuples start at aligned columns; the
    height lemma. FALSE AS STATED: ordering by the row-wise distances (q = 11, t = Â±1); the pairwise form of (J)
    (q = 31, a = 0, row 7 phase 3). T3 at q = 31 (FW(31)) by count and exact search, 0 covers. Next test: (K).
    Session 75 (`work/S/session75.md`), owner's line: one alignment followed as rows are added, with no window
    condition. PROVED in the kernel (`LineSK36Life`, 8 theorems): B1 blockers, B5 own column or a large cofactor,
    B6 every n >= 1 struck at machine 6n + 1, `unblockable`, `root_iff_twin`, `aligned_add_P`. Written: the
    symmetries of the aligned set are n -> +-n + jP; the B2 carry never reaches its own root (Bertrand); aligned iff
    the left leg is open at n and at -n. The unblockable alignment is exactly a column aligned for its own root
    machine: the window-free statement "for every q such a column above q" is the twin question (OPEN). The
    construction stops at the carry: no construction controls the rows between q and sqrt(6n + 1) except the window
    zone. Next test: a third kind of control, argument first; main line (K).
    Session 76 (`work/S/session76.md`): the third kind of control is silence by the row's residue class on a curve.
    PROVED in the kernel (`LineSK37Curve`, 13 theorems): the step identities of T(x) = x^3 - 3x, `step_coprime`,
    `orbit_coprime` (a row strikes at most one level of an orbit), `linear_live` (affine constructions decide only
    their modulus). Written: the row rules D1, D2 and the level rule (live iff p = +-1 mod 3^(k+1), 3^k classes per
    leg) for every row; the mean of 2 struck classes per row is fixed by the legs' factor count; silent share at most
    1 - 1/d; the orbit in the u-coordinate; the T carry never reaches its root at the level of the family. FALSE AS
    STATED: the T carry decides every row to its root (t = 1, row 53). Stands at (C_k), OPEN. Next test: the
    u-coordinate construction at j = 1; main line (K).
    Session 77 (`work/S/session77.md`): the cubic in the u-coordinate. PROVED in the kernel (`LineSK38Cubic`, 8
    theorems): E1 (turn, S-step, 3-cycle), E2, E3 (squares at struck classes), E4 (band). Written: E2 = the group of u_p,
    E3 = its square class (two controls); exact quadratic-layer count (p - 3 - (3/p) - (-3/p))/4; u is global
    (eta_t, X + 1 = eta^-3 Phi_9(eta)); the quadratic layer is abelian and read from the column as residue classes of
    p, the deeper layers are non-abelian; unit families D_n(x) composite unless n = 3^j. Columns with no row left are
    twin pairs (t <= 60: 1, 2, 5); existence above every bound OPEN. Next test: the cube layer of eta_t on L(t).
    Session 78 (`work/S/session78.md`): the cube layer. PROVED in the kernel (`LineSK39CubeLayer`, 4 theorems): G1
    identity, G2 (a struck u_p is a cube iff 27 | m), the cubic's discriminant, reduced first coefficients below
    sqrt|D|/2. Written: G1 for every row; G3, the cube layer is a cubic character of the form class group of
    discriminant -27(9t^2 - 4) (ring class field, Hasse), trivial iff x = T(y0); binary forms read exactly the cube and
    4th-power layers, the 9th-power and higher are sextic or larger. FALSE AS STATED: reduced first coefficient below
    sqrt(|D|/3) (t = 6, p = 53). No row left after the cube layer: t = 1, 2, 5, 11. Stands at step 5 (OPEN). Next
    test: the 4th-power layer and the joint binary rule.
    Session 79 (`work/S/session79.md`): the 4th-power layer. PROVED in the kernel (`LineSK40FourthLayer`, 4 theorems):
    the 2-part at a strike (right 1, left -1), D_4 identity, quartic split, norm. Written: H2; M_4 cyclic over
    Q(sqrt(4 - x^2)), unramified at odd primes, in the ring class field of conductor 16; 4 | m iff p splits in that
    field; kinds chi_4 = 1, -1, +-i; at rows with 4 exactly dividing m the layer names one leg and never decides the
    row; shares 55/288 and 5/24. The binary layers are complete. Stands at step 5 (OPEN). Next test: the exact 2-adic
    conductor, then the 8th-power layer.
    Session 80 (`work/S/session80.md`): the legs crossing. PROVED in the kernel (`LineSK41Crossing`, 5 theorems):
    the Pocklington row lemma, primality from large factors, the sizes J1. Written: J2, J3 for every t (the
    certificate control: one congruence mod the number decides every row up to the root, given a witness); the leg
    neighbours are cyclotomic values of eta; a = 3 serves the 2-part at odd t; closed-form tests on x + 1 = 4^i
    (Pepin) and x - 1 = 2^j (Lucas (2, 3)); over a twin pair the next level needs a single prime each. Correction:
    session 79's absolute conductor at t = 6, 10 is 2. Stands at: no general closed-form witness (OPEN). Next:
    released step 2 (2-adic conductor, 8th powers), then (K).
    Session 81 (`work/S/session81.md`): released step 2. PROVED in the kernel (`LineSK42EighthLayer`, 7
    theorems): D_8 identities, commutator sizes, norms mod 8. Written, with exact per-class certificates: the least f of
    chi_4 is a function of x mod 2^(v+5), exact table for every t (0 differences from the owner's 63 columns). For
    x = 2 mod 4 it is fixed by c mod 4. The 8th-power layer is cyclic octic over F_8 = Q(sqrt 2, sqrt(-D)); B and C
    hold for every row; no quadratic field reads it, the ring class group of F_8 over Z[sqrt 2] does. 2-power tower:
    rows undecided iff u_2 = +-1, shares 215/1152 and 55/288, limit 5/27. Stands at step 6 (OPEN). Next: (K) at q = 31.
    Session 82 (`work/S/session82.md`): released step 3, (K) at q = 31. PROVED in the kernel (`LineSK43LocalSlack`, 4
    theorems): slack superadditive, CRT uniqueness, pair cap 4. Measured: the least deciding sets at the 4 phasings
    (one configuration under translation by 1 and reflection) are 6 pairs; (11, 13) by slack alone, forced slack 2 >
    delta = 1, and sigma(11, 13) > delta at all 22 phasings. FALSE AS STATED: session 74's "three or more rows
    together". Every-q statement (K_q, g): disjoint groups of size <= g with total forced slack > delta (hypothesis
    delta < 2(g - 1) r); OPEN; g = r is (J'). Next: (K_q, 2) at q = 37, 41 (owner side), with the argument first.
    Session 83 (`work/S/session83.md`): PROVED in the kernel (`LineSK44OddLayers`, 6 theorems): averaging identity,
    group cap, D_9 and D_5 identities, tower shares. Part 1: the size argument. For each fixed g, (K_q, g) with cut
    floor(sqrt N) fails for large q (bound ~ 0.77 ln q). The cut-moved form survives (OPEN). Session 82's two record
    differences corrected. Part 2: A, B, C, C' for every row. The 9th-power and l-layers (l >= 5) are cyclic over CM
    fields F_n of degree phi(n); no quadratic field reads them. The exception x = T(3t') reads the cube layer of t'.
    Odd towers never name a leg; all towers leave exactly the strikes; shares 41/243, 1/6, 2/15, 19/144. The
    construction question in full is the twin column statement over the F_n (OPEN).
    Session 84 (`work/S/session84.md`): PROVED in the kernel (`LineSK45Cut`, 4 theorems). Part 1, the cut moved:
    D(q, z') is non-increasing in the cut, and FW(q) iff D(q, q) < 0; floor |U'| > r'; delta' = E - (1 - s')|U'|;
    z_c(q) >= q^0.6065. Converging target (Z_theta): z_c(q) <= q^theta, strictly stronger than FW, split into an
    open-count law (Z1) and an excess law (Z2), OPEN. Part 2: the least deciding prime is the least l | m with the
    wrong l-part, <= m/18 (m/54 at T(y0)), = m/18 on m = 18l rows; c.R bounds refuted at t = 397 only; the layers
    do not converge (share ~ C/ln L). Next: (Z2), then (Z1).
    Session 85 (`work/S/session85.md`): the sign of a column, a child of U_c. PROVED in the kernel (`LineSK46Sign`,
    8 theorems): flip, carry, sigma(n) = lambda(36n^2 - 1), no double strike, Omega <= 2 below c^3, determinant
    invariance of the combs.
    - On members in (c, c^3): a twin column in I iff sum_U sigma > 2 S2 - |U|. This is an equal statement, OPEN as
      the margin mean_U sigma > 2 S2/|U| - 1 (about -0.73).
    - The sign recursion across the cut closes on the pair machines M(u, v) of determinant 12.
    - The visible link per row is -4/(p + 1)^2 (PROVED).
    - "F3 bias = strike rule": FALSE AS STATED at the q = 53 prefix (strike rule about 5% of the deficit); the
      deficit is MEASURED at 2.0 spreads.
    Next: the margin on U from the depth-1 recursion.
      Session 86 (`work/S/session86.md`): the carry above the cut, a child of the session 85 node. PROVED in the
      kernel (`LineSK47Carry`, 8 theorems).
      - The open-sign F_c is multiplicative.
      - A row p > c carries U_c(I) one to one onto its comb in the open set of the gap-2p machine, sign kept, kinds
        one gear up. A row <= c closes the column.
      - In the gap-2p machine, row p has one tooth and the others two; the machine pairs column n with n + (p -+ 1)/3.
      - The statement left is equal to 85's for every p, with margin 2T/|U|.
      - The comb = all-a/p comparison is FALSE AS STATED at the power cut (q = 101, p = 23): class 0 carries a
        one-member shift.
      - Session 85 corrections entered (row-exact baseline; 3.5(c)2 only for rows up to the cut).
      Next: the comb against matched off-comb classes.
        Session 87 (`work/S/session87.md`): the moving mirror on one leg, a child of the session 86 node (the
        gap-2p machine of 86 is the mirror M_(s_p)); it also reads session 75, 1.3 on one leg. PROVED in the kernel
        (`LineSK48Mirror`, 14 theorems).
        - The mirror family M_s, t = 3s + 1: the rows of t have one tooth, every other row two, the mirror tooth
          -t h_r from the own tooth. M_s keeps the leg's open set iff P | t. The centre is an alignment at every cut
          iff s = 0.
        - The carry by p conjugates M_s to the mirror with t' = p* t, onto p's comb, one to one, for every s. Row p
          replays the leg line from its own column, and M_(s_p) is the reflection about the row's own number.
        - Off the comb: the sum kind (6|d| < p) and the difference kind. A_t is a disjoint union of carries of
          primitive parts.
        - The ladder from M_0 to the whole open set: each rung moves the other rows' mirror teeth by 2 t k_p.
        - Two own wordings are FALSE AS STATED and corrected (the ends of the sum stretch; T_(k_p) needs
          p = +-1 mod each row).
        - The statement left, OPEN, equal to the twin statement: a single-row mirror whose turn-conjugate
          (t = 2 - p*) is again a single carry.
        Next: the turn-conjugate for one row r (the position of -k_p in row r's replay).
          Session 88 (`work/S/session88.md`): the turn against one row's replay, a child of the session 87 node (its
          next test). PROVED in the kernel (`LineSK49Turn`, 28 theorems).
          - The turn sends p's own column into r's replay iff r | p* - 2, at the tooth with p* = 2 + r* x(m); onto
            r's own column iff (p, r) is a twin pair.
          - Along r's replay the turn partner is struck by r' at m = a_r' - h_r'/r*, never by r: the replay read
            through the turn is the mirror with index 1/r*. For every multiplier v the cofactor pair has the index
            iota(v) (1/v off v, 0 on v).
          - Tooth 0: turn partner r* - 2; its blockers are the replays that receive r's own column, and the link
            lines through tooth 0.
          - Two replays: the link line r* m + r'* m' = D; the offsets are the CRT halves of the twin defect D.
          - The alignments at cut c are one to one with two-sided carries across (c, q] of pairs open at q.
          - The index group acts by carries mod P_c and keeps only residue statements.
          - FALSE AS STATED: candidate (a) over all t (c = 5, t = 10); corrected for every t.
          - The statement left, OPEN, equal to the twin statement: above every q a row whose tooth 0 lies on no link
            line from below.
          Next: the teeth of one replay that the turn sends to rows (the set T(r')).
            Session 89 (`work/S/session89.md`): the turn from row to row, a child of the session 88 node (its next
            test, folded in as the reverse step). PROVED in the kernel (`LineSK50Walk`, 19 theorems).
            - The arrow r -> r' (r' | r* - 2): every row has one; every arrow goes down except the lower twin's
              arrow to its upper twin; every walk reaches a twin pair; the minimal closed sets are the twin pairs.
            - One step: the turn on home's carry orbit (u -> 2 - u), then the inverse carry by the cofactor
              multiplier; only the choice of one row is outside the family.
            - Reverse step: rows above a closed set S <-> multipliers u made of S with |2 - u| prime.
            - Along a walk, home and the twin own columns are the unblocked alignments; every other step is a block.
            - The statement left, OPEN, equal to the twin statement: minimal closed sets above every Q, i.e. a
              single row u above Q with 2 - u a single row.
            Next: the carry on a turn pair {u, 2 - u} of home's orbit, for one row s.
              Session 90 (`work/S/session90.md`): the maps that go up, a child of the session 89 node (its next test,
              the carry on a turn pair, with the product and the two cubic steps). Cross-reference: the curve nodes
              of sessions 76 to 81 (the level step is T, the square step is K37's two factorisations at X = 12k).
              PROVED in the kernel (`LineSK51Up`, 6 theorems).
              - Carry by s: 2 - su = s(2 - u) + 12k_s; an arrow r of u is kept iff r | k_s, a common arrow is lost;
                along a progression of carries only the rows of u and of the modulus stay off.
              - Square step: the image at column 144k^3 - 3k has every row on the pairs at columns k and -2k.
              - Level step: column n -> 36n^3 - 3n; new rows only, with named exclusions and congruences; the level
                image of column 2n is twice the square image of column n (both halves of T(12n)).
              - Maps that name a smaller pair's row never yield twin pairs; the level step yields them.
              - FALSE AS STATED: a progression keeping off a row on neither u nor the modulus; every blocker of a
                level image of a twin pair walking back to it (column 2: 19 on 1691, 19 -> 17).
              - The statement left, OPEN: a witness built from the column for a twin base pair (session 80).
              Next: the root classes of one row p on the level step against its own arrow rows.
                Session 91 (`work/S/session91.md`): the climb, up by the level step and down by the walk, a child of
                the session 90 node (its next test folded in as Part 1). PROVED in the kernel (`LineSK52Climb`, 8
                theorems).
                - Step-one law: a base row is an arrow of an image row p iff the image column sits at tooth
                  t = -1/12 (mod L) or 1/4 (mod R) of p's comb; column form k_p = -+n.
                - Level-k rows have own columns on multiples of 3^k.
                - Order law (written): p meets X's orbit at the level fixed by the order of u_X mod p.
                - Climbs: column 2 at level 1 (19), column 23 at level 2 (1621; 1301), column 87 at no level <= 2.
                - FALSE AS STATED: a climb at level 1 (column 23), a climb at level <= 2 (column 87).
                - The statement left, OPEN: C in order form; it implies the twin statement.
                Next: the classes a twin member serves at length 0, as offsets from its own column.
                  Session 92 (`work/S/session92.md`): the stuck rows, what blocks a climb, a child of the session 91
                  node (the served-class cover set aside by the manager). PROVED in the kernel (`LineSK53Stuck`, 11
                  theorems).
                  - Every row of a climbing walk lies above R; from a level row above L a climb exists iff its tree
                    above L is not stopped only at stuck rows; R is stuck.
                  - Stuck row: turned own column in K_L (home carried by rows <= L); for level-k rows, in the
                    columns of G(L, k), nested in k with intersection {home}.
                  - Level-k rows are >= 2 * 3^(k+1) - 1; a prime level number's arrows are its partner's rows.
                  - FALSE AS STATED: stuckness decided by the class mod 2 * 3^(k+1) (1459 against 1801).
                  - The statement left, OPEN: some level row's tree escapes K_L, for every twin base.
                  Next: the generators and columns of G(L, k) as k grows, against the turned columns of level rows.
                    Session 93 (`work/S/session93.md`): G(L, k) read over the whole H-tree, a child of the
                    session 92 node. PROVED in the kernel (`LineSK54Tooth`, 12 theorems).
                    - G(L, k): a lattice of index 3^k (one label congruence; row 5 at column 1 generates the column
                      group), nested by index 3 per level.
                    - Partner tooth: a row of N' is an arrow of a row p of N iff it divides the column of p's
                      cofactor; F4 is tooth 0. These joins stay at depth 0.
                    - Below depth 0: the class is the turn's fixed point on a level row's arrow word, carried along
                      sole H-arrows (k_q = -(k_p + k_s)/s), split at rows with two or more H-arrows.
                    - FALSE AS STATED: the index-3 step per prime (53 lies in G(137, 1) and G(137, 2)).
                    - The statement left, OPEN: some level row's H-tree has a branch avoiding K_L, every twin base.
                    Next: the composed sole-arrow map against the stop depth of its chain.
                      Session 94 (`work/S/session94.md`): the escaping branches in the mirror (column)
                      coordinate, a child of the session 93 node. PROVED in the kernel (`LineSK55Mirror`, 14
                      theorems).
                      - Turn keeps 3-depth; carry takes the minimum when depths differ; a split's shallowest parts
                        come two at a time; the level pair (m_k, -m_k) sits at depth v3(n) + k.
                      - Sole step: v3(k_q) = v3(k_r + k_s). No key in depth, class or cofactor separates twin ends
                        from stuck ends; the end is the split at the turned end column.
                      - FALSE AS STATED: the cofactor word fixes the end (word (-5), columns 58 and 5).
                      - Landing mirror: one word lands on both members of a mirror pair from start columns mirror
                        about the word's point.
                      - The statement left, OPEN: some level pair chain lands on a mirror pair of rows beyond n.
                      Next: the mirror start columns of the landings against the level pair's split.
                        Session 95 (`work/S/session95.md`): alignment of the two legs at a twin pair, a child of
                        the session 94 node. PROVED in the kernel (`LineSK56Align`, 19 theorems).
                        - Word end map S y = g x + C with its composition law; the word-level landing mirror
                          x + x' = -2 g C; the mirror start is always an integer column, x' = x - 2 g S y; |C| < |S|.
                        - Two-word line: walks with words w, w' landing on (y, -y) have starts on
                          g S' x + g' S x'' = -(S' C + S C').
                        - Depth-0 alignment: the partner q of a row of N divides N' iff q divides the cofactor's
                          column t (the partner tooth on the row's own mirror).
                        - MEASURED: the same-word mirror start is a level row in 0 of 147 walks; the 7 pairs with both
                          members reached are the level pair itself; the legs meet only below a prime level number
                          (77 of 77 bases).
                        - The statement left, OPEN: a two-word alignment of rows of N_k and N'_k at a mirror pair of
                          rows beyond n, for every base.
                        Next: the depth-(1, 0) alignment law as a congruence on (t, s).
                          Session 96 (`work/S/session96.md`): the alignment law at every depth, the size law,
                          the one-leg form; a child of the session 95 node. PROVED in the kernel (`LineSK57Size`,
                          13 theorems).
                          - Word constant E (E([]) = 2, E(k :: w) = 2 - (1 - 6k) E(w)); every walk has p* = E - g S q,
                            q = 1 + 6y the number at -y.
                          - Alignment congruence at every depth: q | N' iff q | 2 - E (1 - 6t); the empty word gives
                            q | t. E (1 - 6t) = 2 forces t = 0; with no letter 0 (no cofactor 1) it forces the
                            empty word.
                          - Size law: a nontrivial alignment has (|q| - 2)(|q| - 7) <= 7|N|; the band L < q < about
                            sqrt(7N) is open at every base.
                          - FALSE AS STATED: E = 2 forces the empty word, for every word (instance [k, 0]).
                          - Instance of the congruence with t != 0 at (107, 109), p* = 9739. Its level classes of n
                            mod 1061551 start at 40025, while n <= 18 is needed.
                          - One-leg form: start column and word fix y, q, p* mod q, the 3-depths and the mirror point;
                            a landing adds only q's primality (299 landings, 195 non-landings).
                          - The statement left, OPEN: for every base, some level row's chain of splits ends at a
                            column y with 1 + 6y prime.
                          Next: the order law of the level rows (u^(3^k) for u + 1/u = 6n mod r).
                            - Session 97 (`work/S/session97.md`): the order law of the level rows and the classification over all
                              levels; a child of the session 96 node. PROVED in the kernel (`LineSK58Order`, 23 theorems).
                              - Dickson identity: T_k(X) = V_(3^k) for the Lucas sequence V (V_0 = 2, V_1 = X); V_m = 2 mod q iff
                                u^m = 1 (u + 1/u = X).
                              - Order law: q | N_k iff ord(u) = 2 * 3^(k+1); q | N'_k iff ord(u) = 3^(k+1) (prime q >= 5, u in the
                                algebraic closure of Z/q). k = 0: q | L iff ord 6, q | R iff ord 3.
                              - Classification: q is a level row at some level k >= 1 iff ord(u) is 3^j or 2 * 3^j with j >= 2
                                (k = j - 1); a prime is a level row at most once per base (one level, one side).
                              - Cross arrow law: an arrow p -> r from a row of one leg ends on the other leg's level number iff r | t.
                              - FALSE AS STATED: a depth >= 1 end is never a level row (25 of 147 are, all one-step cross-leg
                                level-1 rows; adjudicated by the cross arrow law; 0 own-leg, 0 at level >= 2).
                              - Measured: 205 of 314 twin bases n <= 3000 have a twin level row at some level below 200,000; 79 of
                                them only at levels >= 2 (base 17: 109 at level 2, ord 54).
                              - The statement left, OPEN: every twin base has a gate p (ord(u_n mod p) = 3^j or 2 * 3^j, j >= 2)
                                with a walk to a twin member above R.
                              Next: the tooth tree of a prime r (classes zeta + 1/zeta, T three to one, x -> -x swaps the sides).
                            - Session 98 (`work/S/session98.md`): the gate tree of a prime and the two trees of a twin pair read as one;
                              a child of the session 97 node. PROVED in the kernel (`LineSK59Pair`, 23 theorems).
                              - The tree of r: layer j = classes u + 1/u with ord u = 3^j or 2 * 3^j; T sends layer j + 1 onto layer j
                                three to one, side kept; x -> -x swaps the sides; the r-th power map sends u to u or 1/u, so a gate of level
                                k has 3^(k+1) | r -+ 1 and sits at a column divisible by 3^k (every prime gate).
                              - The twin pair (6m - 1, 6m + 1): equal depth 1 + v3(m); a 2-cycle of arrows with cofactor 1 on columns m, -m.
                              - Pair form: for q | 6m - 1, q | N_k(6n) iff q | F_k(n, m) and q | N'_k iff q | G_k; for q | 6m + 1 the sides
                                swap. F_k = H_k(n, m) - m^(3^k), G_k = H_k(n, m) + m^(3^k), H_k(a, b) = b^(3^k) T^k(a/b). One integer
                                carries the left leg of one member and the right leg of the other.
                              - Level-1 triangle: F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n); y -> -1/(1 + y) is a 3-cycle on the side-N
                                classes of layer 2 at every prime (142 of 142 measured); it keeps layer 3 at 0 of 47.
                              - The level pair m_k = T_k(6n)/6 holds both legs of the base at every level by construction (N_k, N'_k are its
                                members). Measured: on 314 twin bases the only both-leg hold by a twin pair above the base is the level pair
                                of base 1, (197, 199).
                              - The statement left, OPEN: the converging step in level-pair form (section 5 of the session file).
                              Next: the level-1 triangle on the level pair (F_1(n, m_1) read by the pairs n + m_1 and n).
                            - Session 99 (`work/S/session99.md`): the transfer law at every level and the tree of a prime as one orbit; a
                              child of the session 98 node. PROVED in the kernel (`LineSK60Transfer`, 22 theorems).
                              - Chebyshev maps C_a (K58's lucV): C_a C_b = C_ab, T = C_3, C_a T^k = T^k C_a, C_a(+-1) = +-1 for a prime to 6;
                                so every level row of base n is the same level row of n_a = C_a(6n)/6 (transfer law); C_a is undone on tree
                                classes. FALSE AS STATED: the bare converse (base 1, q = 127, a = 7: ord 63 folds into the tree).
                              - Tower form: level k + 1 of base n is level 1 of base m_k, so the level-1 triangle acts at every level.
                              - One orbit: every class of the tree of r is C_b(s) of one spine s; v3(b) sets the layer, the parity of b the
                                side (75 primes, 0 exceptions).
                              - The maps tie n only to its level pairs and to pairs whose members are multiples of its level numbers; every
                                hold of a twin pair on a base is a cplus-split of the level pair's column m_k or of -m_k (an identity, K55).
                              - The statement left, OPEN: the converging step in split form (a split of m_k or -m_k whose row is a twin
                                member above R, or opens a walk to one).
                              Next: the aligned mirror split (C1-form both-leg holds) as one offset on the composite gear (6M)^2 - 1.
                            - Session 100 (`work/S/session100.md`): the gate law in the twin pair's own column; a child of the session 99
                              node. PROVED in the kernel (`LineSK61Sign`, 16 theorems).
                              - Power test: above R, q is a gate of n iff u_n^(2 * 3^e(q)) = 1 (orders 1, 2, 3, 6 are the classes +-2, +-1).
                              - Sign law, every prime level row: u^q = u iff q = 1 mod 3, so X^2 - 4 is a square mod q iff q = 1 mod 3; a
                                lower member 6M - 1 needs a non-square (torus), an upper member 6M + 1 a square (Z/q*); 3 - 27n^2 is a square
                                modulo every prime row.
                              - In the 6M-group the power test says u_n (the Pell unit of 9n^2 - 1) is a D(M)-th power; D = 1: the sign decides.
                              - The zero class X = 0 is a non-gate class at every prime; it occurs only at primes dividing n.
                              - Measured: 0 exceptions in 224,194 and 419,144 tests; at the 144 bases with no hold the sign passes at 94,889
                                of 189,964 members and the power test at none. The sign is periodic in M, geared by 3n -+ 1.
                              - Correction: session 99's split law is an identity (K55 `cplus_spec`), not a measurement.
                              - The statement left, OPEN: the climb in power-test form (session file, section 5).
                              Next: the power test as a transfer, 6n = C_D(z) mod q, against the tied bases.
                            - Session 101 (`work/S/session101.md`): a law that ties the power test at two different twin pairs; a child
                              of the session 100 node. PROVED in the kernel (`LineSK62Hand`, 17 theorems).
                              - The hand-down: a row p of n at level k with split -N_k = p* (1 - 6t) hands its mirror slot p* - 2 the trace
                                12t - 1; every prime of the slot reads every level of n from k up as the levels of 12t - 1, and the levels
                                below k through 12t + 1 and 12t - 3. The whole gate status at that prime is read from t.
                              - So the power test at a member of pair B (a prime of p's mirror slot) is a power test on the cofactor column of
                                pair A. At the mirror slot the row doubles the cofactor column.
                              - The mirror slot times the cofactor is the other leg displaced by 12t; for t = 0 it is the other leg.
                              - No congruence law ties two unrelated members (Chinese remainder theorem; instance 19 and 197).
                              - Checks: 459 arrows, 0 exceptions. Hits 88, of which 69 at t = 0 (FALSE AS STATED: the under-5% prediction;
                                holds on t != 0, 19 of 390). Hits at twin members above R in other pairs: 12, all at t = 0.
                              - The statement left, OPEN: the climb in hand-down form (session file, section 5).
                              Next: the offset 12t as an object; a walk of length 2 as one offset on N'_k.
                            - Session 102 (`work/S/session102.md`): a whole walk of arrows as one offset and one trace on the level pair;
                              a child of the session 101 node. PROVED in the kernel (`LineSK63Word`, 12 theorems).
                              - Modulo its end member a walk replaces the start row by wE: the end member reads every level of n through
                                Z_w = 1 - wE(1 - 6t), and times wsg wS (1 - 6t) it is the right leg displaced by the offset 2 - wE(1 - 6t).
                              - A walk is the composite of the mirror maps z -> 2 - s z (wE_append); two-cycle detours [k, 0] leave it unchanged.
                              - Offset 0 iff t = 0 and the word reduces to empty: the level number is prime and its mirror slot is the other
                                leg; exact alignment is the level pair m_k being a twin pair.
                              - Every gate is a row: walks add readings, not gates. Checks: 1321 tests, 0 exceptions; 0 new twin members.
                              - FALSE AS STATED: offset-0 words "return to the start" (base 2, word (15, 0) returns to the slot prime 19).
                              - The statement left, OPEN: the climb over all levels (session file, section 5).
                              Next: exact alignment of the transfers C_a(6n): which a give a level pair that is a twin pair above R.
                            - Session 103 (`work/S/session103.md`): mirror walks of the two legs landing on one twin column; a child of
                              the session 102 node. PROVED in the kernel (`LineSK64Meet`, 16 theorems). Correction recorded: sessions 101-102
                              worked a narrowed form (end member a gate of n); the original form does not require it.
                              - Tooth law: the column y carries 1 - 6y as a row of N_k and 1 + 6y as a row of N'_k iff
                                (1 + 6y)(1 - 6y) | m_k - y. The two walk offsets are readings of this one congruence; the word drops out.
                                Cross cofactors t = j(1 + 6y), t' = -j(1 - 6y); off the level pair 36y^2 - 1 <= |m_k - y|.
                              - A same-word mirrored pair is the center walk to the origin plus the displacement wsg wS y; its end members are
                                each other's last rows, so through prime rows it lands on a twin column by construction. Rigid: 0 pairs with a
                                nonzero column in 905 walks.
                              - The bridge: the two legs are the members of the column m_k, each the other's mirror slot; a whole leg's arrows
                                are the rows of the other leg. A prime leg's tree contains the other leg's tree. Both legs met on one twin pair
                                above R at 17 of 55 bases (n <= 300, level 1), all 17 through a prime leg; 0 with both legs composite.
                              - FALSE AS STATED: one leg reaches above R at >= 45/55 (39); meets <= 5/55 (17); same-word pairs above R: 0
                                (12, all zero-column words at exact alignments).
                              - The statement left, OPEN: two legs meet on a twin pair above R at some level (session file, section 5).
                              Next: the bridge across levels (K52 step law 4t = 1 mod r); the 16 bases stopped at level 1.
                            - Session 104 (`work/S/session104.md`): the bridge across levels; a child of the session 103 node. PROVED in the
                              kernel (`LineSK65Cross`, 24 theorems).
                              - The gate is fixed by T: a row of N_k divides Y_K + 2, a row of N'_k divides Y_K - 2, at every K > k
                                (T(x) + 2 = (x + 2)(x - 1)^2). The base pair 6n - 1, 6n + 1 is a gate pair of every level.
                              - Cross-level arrow: a gate is an arrow of a row of a later leg iff one linear congruence on the cofactor column
                                holds: 4t = 1 crossed, 12t = -1 same side; the same at every later level. The whole legs never step to a gate.
                              - Cross-level bridge: a gate joins both legs of a later level iff each leg has a prime row in the class 2 modulo
                                it. Stop object (WRITTEN): the class of one row modulo the gate; the construction fixes only the leg's residue
                                and the rows' orders. Bridges at levels 1, 2: 0 (one-sided 3 and 12).
                              - Level 2 (n <= 300): reach above R 53 of 55; 14 of the 16 stopped bases reach; meets 15, all through a prime leg;
                                composite meets above R 0 of 39. Composite trees share a twin pair at some height 69 of 70, all below R.
                              - FALSE AS STATED: meets at level 1 or 2 <= 25 (27); highest shared composite row "other" >= 80% (75%).
                              - The statement left, OPEN: two legs meet on a twin pair above R at some level (session file, section 5).
                              Next: walks through composite rows (the whole leg as a composite row; which laws need prime rows).
                            - Session 105 (`work/S/session105.md`): walks through composite rows; a child of the session 104 node. PROVED
                              in the kernel (`LineSK66One`, 25 theorems and the definition `creach`).
                              - A step is "mirror, then divide": z is a step of x iff 1 - 6z divides 1 + 6x; the mirror is a step. The tree of a
                                column is the smallest set closed under negation and signed divisors.
                              - The two legs are one mirror pair (-N + N' = 2): their trees are one tree and a meet is a reach, at every level.
                              - A step mirrors or divides the row by at least 5; the column never grows (the tree of a leg lies in |y| <= m_k).
                              - Which laws need prime rows: WRITTEN (the identities do not; `walk_ends`, `stuck`, the order laws do).
                                `walk_ends` FALSE AS STATED for composite walks (25, -23, 25, ...).
                              - n <= 300: one-tree reach above R 49 of 55 at level 1, 55 of 55 at level 2; new reaches use one composite row
                                (12 of 12). Level-2 trees hold nearly every low column (median 100% of 1..300); level 1: 7%.
                              - FALSE AS STATED: level-1 reach >= 50 (49), stopped >= 12 of 16 (10); base column in the level-1 tree 5..30 (3);
                                in the level-2 tree <= 5 (55, held with the low columns).
                              - Stop object (WRITTEN): a complete tree under the top pair with every twin column at or below n (level 1: 23, 25,
                                33, 52, 70, 238). The statement left, OPEN: for every twin base n some level's one tree holds a twin column above n.
                              Next: the layer law (the step row of each twin column above n, its depth below the top, its construction residues).
                            - Session 106 (`work/S/session106.md`): the layer law; a child of the session 105 node. PROVED in the kernel
                              (`LineSK67Layer`, 11 theorems).
                              - The construction-fixed rows of a level's tree are the two legs and 1 (`top_tree` read over polynomials in n;
                                WRITTEN). A twin column with a construction-fixed step row is a twin member that is a row of the level.
                              - Window law: a prime row of level k has 3^(k+1) <= q + 1; from the level with 3^(k+1) >= 6n + 4 on, every such
                                twin column lies above R by construction (`row_above`, `twin_row_above`).
                              - Neighbor teeth: r divides the twin partner of a leg row iff the cofactor column sits on one tooth mod r.
                              - Teeth of a twin gear q: the bases it serves are fixed classes of n mod q (`tooth_period`); 3^v - 3 teeth, the
                                T-preimages of the level-0 teeth +-1 (220 gears checked, 0 exceptions).
                              - n <= 300: leg-step twin columns above R at 24 (level 1) and 26 (level 2) bases; 48 of 55 with every level for
                                q <= 10^6. Construction residues act down to depth 1 only (303 of 303), then the tree's own rate.
                              - FALSE AS STATED: leg-step bases level 1 5..20 (24), level 2 3..20 (26).
                              - Stop object (WRITTEN): the residue of 6n modulo a twin gear against the gear's teeth. OPEN: for every twin base
                                n a twin gear above R with 6n on a tooth.
                              Next: the tooth carry (a tooth of a twin gear above R placed by the base pair, the gates or the order classes).
                            - Session 107 (`work/S/session107.md`): the successor map on twin bases; a child of the session 106 node.
                              PROVED in the kernel (`LineSK68Succ`, 12 theorems).
                              - Edge n -> n': a twin member q = 6n' + eps of a larger twin base is a row of some level of n. An edge is an
                                orbit merge: T^k(6n) = -eps delta 6n' (mod q), then the orbits of 6n and 6n' agree up to sign at every later
                                step (`base_align`, `orbit_sync`, `edge_sync`).
                              - The target fixes the level: rows of the gear only at levels k with 3^k | n'; the telescoped tower gives
                                "edge iff q | T^(v_3(n')+1)(6n)^2 - 4" (`basin_two`, `basin_neg_two`, `edge_level`). No window enters.
                              - The teeth of q with +-1, +-2 are the Dickson image D_r(H_eps), r the 3-free part of n' (MEASURED, 48 gears,
                                0 mismatches; written proof). Edge iff the cofactor c(n, q) = 1 (299260 pairs, 0 mismatches).
                              - The construction-fixed map is the tower map n -> m_k; its edge is the twin property of m_k (`leg_succ`);
                                v_3(m_k) = v_3(n) + k (`level_three_exact`). m_1 twin at 4 of 55 bases, m_2, m_3 at none.
                              - `succ_unbounded`: a successor for every twin base makes the twin bases unbounded; the converging statement is
                                the root statement with the alignment added.
                              - n <= 300, q <= 10^6: 105 edges at 45 of 55 bases; the 10 without have c >= 2 on 2663-2753 candidate gears each,
                                least c = 2 (orbit onto the fixed point 0) at 9.
                              - OPEN: every twin base n has a twin base n' > n with 3 | n' and 6n in D_r(H_eps) mod 6n' + eps.
                              Next: the predecessor side (the bases one twin gear collects: multiples of 6 in D_r(H_eps)), small r first.
                            - Session 108 (`work/S/session108.md`): the basin of a twin gear; a child of the session 107 node. PROVED in
                              the kernel (`LineSK69Basin`, 14 theorems).
                              - Dickson tooth law, both halves: the basin of q = 6n' + eps is D_r of the eps-half, the r-th power image of the
                                torus of order 6n' (`dickson_teeth`, via `frob_fixed`, `half_torus`). The two gears of a pair: the same image in
                                the split and the norm-one torus, same size 3^(a+1) + 1.
                              - Read on the mirror neighbors L = 6n - 2, R = 6n + 2: (L R | q) = eps always; r even: R square, (L | q) = eps;
                                r = 2: exactly these (`tooth_half`, `even_gear`, `two_gear`).
                              - Block by construction: r = 2 mod 4 and 3n + 1 a square give no edge (`square_block`).
                              - The pair 4 * 3^15 -+ 1 collects 21 of 55 bases n <= 300, six of the ten without an edge below 10^6.
                              - Along the family n' = 2 * 3^a a base has good exponent classes G(n) mod P(n) (Jacobi reciprocity; MEASURED),
                                empty exactly when 3n + 1 is a square (55 of 55).
                              - FALSE AS STATED: density of G(n) 0.35-0.55 (0.288).
                              - OPEN: every twin base is collected; per family a twin pair 2r * 3^b -+ 1 at b in the base's good classes.
                              Next: the union over shapes r = 2^j of the good classes; the bases 3n + 1 = w^2 first.
                              - Session 109 (`work/S/session109.md`): the edge condition prime by prime over r; a child of the session 108
                                node. PROVED in the kernel (`LineSK70Split`, 8 theorems).
                                - Power image law: for every d | N = q - eps, X is a d-image of the eps-half iff its root is a d-th power in the
                                  torus (`power_image`). Coprime split: the c1 c2-image is the intersection of the c1- and c2-images; the basin
                                  is one condition per prime power l^e of r (`pow_split`, `image_split`, `basin_split`). 3-part free.
                                - 2-part: X is a 2c-image iff X + 2 = z^2 with z a c-image (`two_step`): a chain of square roots of R = 6n + 2.
                                  For 4 | n', 2 is a square mod q (`four_two_square`): the square_block lifts at r = 0 mod 4.
                                - MEASURED: split exact on 149881 (base, gear) pairs, 0 mismatches; converse of square_block (r = 2 good classes
                                  nonempty when 3n + 1 is not a square) on all n <= 10^6, 0 exceptions; square bases collected by r odd (1),
                                  r = 0 mod 4 (5), both (40), none with q <= 10^6 (33); at 103, 170, 172 a part l >= 5 fails at 0.665 of gears.
                                - FALSE AS STATED: both kinds at >= 3 of the 4 square bases (1 of 4); share 0.25-0.45 (0.665).
                                - OPEN: every twin base has a twin pair above any bound at which every prime part of r holds.
                                - OPEN: the converse of square_block as a law.
                                Next: the 4-part chain z_2^2 = 2 -+ sqrt R over shapes r = 2^j; the Pell-type bases k1 w^2 - k2 v^2 = 2.
                                - Session 110 (`work/S/session110.md`): the 2-part law for every base; a child of the session 109 node.
                                  PROVED in the kernel (`LineSK71Reads`, 6 theorems).
                                  - The r = 2 gear reads A, B: edge iff (A | q) = -1 and (B | q) = -eps (`two_gear_ls`).
                                  - Class zero is blocked at every base: the members read the base as 3 and 5 do (`three_block`,
                                    `five_block`).
                                  - MEASURED: the family reads itself, G(n) = {k : (A | Q_k) = -1, (B | Q_k) = -eps}, Q_k = 4 * 3^k + eps
                                    (177 bases, 0 mismatches).
                                  - FALSE AS STATED: the converse of square_block for every n. Instance: kernels (28009, 494), a Pell family
                                    whose smallest base has 169 digits; it is not a twin base.
                                  - MEASURED: shape r = 1 (one character) has good classes at every n <= 10^6 and at all 795 admissible
                                    kernel pairs.
                                  - The square bases at r = 4: character of 2 + w sqrt 2 (dihedral; 129 agree, 0 disagree). 8 * 3^10 -+ 1
                                    collects 40, 385, 800, 1045, 1160, 1925.
                                  - Correction: the S109 bound "least b <= 23" is FALSE AS STATED (n = 17372 at 30).
                                  - OPEN: every twin base has an r = 1 or r = 2 good class; the converse for twin bases; the cover.
                                  Next: a structural proof for the single r = 1 character, (AB | 2 * 3^k + eps) = eps, from (3n)^2 - 1 = AB.
                                  - Session 111 (`work/S/session111.md`): edge reciprocity between two twin bases; a child of the session 110
                                    node. PROVED in the kernel (`LineSK72Mirror`, 7 theorems).
                                    - The forward half reads the neighbors: (9n^2 - 1 | q') = eps', a union of classes of n' mod 18n^2 - 2
                                      (`half_ls`, `forward_classes`). The neighbors and the members are coprime (`neighbor_member_coprime`),
                                      so the reverse reading (n's own teeth) is independent of the forward one (deviation 0.0001).
                                    - Self class n' = n mod 2AB: always in the half; mirror class n' = -n: never (`self_class`,
                                      `mirror_class`). The two members of n's pair read -3 with opposite signs.
                                    - The 4-part and the l >= 5 parts have no congruence form (Kummer, non-abelian; l = 5 MEASURED, 0
                                      one-valued classes). 101 of the 105 S107 edges use such a part.
                                    - OPEN: a successor at which every part holds; a non-congruence law for the Kummer parts.
                                    Next: the self-class progression n' = n + (18n^2 - 2) t, where the half and the first 2-step are fixed.
                                    - Session 112 (`work/S/session112.md`): the self-class progression; a child of the session 111 node.
                                      PROVED in the kernel (`LineSK73Tower`, 9 theorems).
                                      - The tower lies on the progression: T^k(x) = x mod x^2 - 4, so T^k(6n)/6 = n + 2AB t_k, with
                                        t_1 = 2n (`tower_self`, `tower_class`, `tower_t_one`). Odd Lucas images too (`dickson_self`).
                                      - n odd: every n' odd, no 2-part (`self_parity`). n even, t odd: R is a non-square at both gears, no
                                        edge (`self_odd_block`). n even, t even: the first 2-step holds (`self_even_step`).
                                      - MEASURED (6652 twin n', t <= 3000): the l-parts off the tower hold at rate 1/l; 0 off-tower edges;
                                        8 edges at t = 2n (n = 1, 32, 100, 278).
                                      - OPEN: some tower point T^k(6n)/6 is a twin base; the off-tower Kummer parts.
                                      Next: the rows T^k(6n) -+ 1 of n's own orbit as objects (their factor pattern).
                                      - Session 113 (`work/S/session113.md`): the level legs through the teeth of their gears; a child of the
                                        session 112 node. PROVED in the kernel (`LineSK74Legs`, 9 theorems).
                                        - The legs of all levels and both sides of one base are pairwise coprime, and each gear serves at
                                          most one leg (`legs_disjoint`, `gear_one_leg`).
                                        - The Lucas images V_(3^k a)(6n), a > 1, are never twin (`image_not_twin`).
                                        - Written proof, MEASURED with 0 exceptions: 3^k teeth per leg at level k, nested three-to-one
                                          under T. Side law: plus leg (6n+2 | q) = 1; minus leg -1 iff 4 does not divide q - eps.
                                        - The registered side law had the legs swapped: FALSE AS STATED on 269 of 479 rows.
                                        - Twin levels: level 1 at 4 of 55 bases, levels 2..5 at none.
                                        - OPEN: an empty level fiber of the level map lambda_n. No finite covering blocks it.
                                        Next: the mirror walks of the level-0 legs against the pinned gears (the owner's alignment).
                                        - Session 114 (`work/S/session114.md`): the equivalence chain and the mirror slot of a row; a child of
                                          the session 113 node. PROVED in the kernel (`LineSK75Chain`, 3 definitions, 11 theorems).
                                          - For every integer n: a twin-member row above R, a successor edge, a twin column of a level tree,
                                            and a prime mirror slot 1 + 6y of a signed row 1 - 6y are the same statement
                                            (`chain_ab`, `chain_bd`, `chain_cd`).
                                          - The column of a level-k row has 3^k | y; both slots are 1 mod 2 * 3^(k+1); an edge through level
                                            k has 3^k | n' (`row_column_y`, `mirror_slot_class`, `edge_three`).
                                          - Pins: a divisor of Y - delta excludes one residue of the cofactor column
                                            (`mirror_pin_L`, `mirror_pin_R`).
                                          - Free part: y mod primes l >= 5 that are not pins. P3 pin share 35.47%: FALSE AS STATED against
                                            the 30% registered.
                                          - 56 edges at levels 1, 2 over 34 of 55 bases.
                                          Next: the column y = 3^k w under the level map, from one level's rows to the next.
                                          - Session 115 (`work/S/session115.md`): the carry from one level's rows to the next; a child of the
                                            session 114 node. PROVED in the kernel (`LineSK76Carry`, 10 theorems).
                                            - A prime d of a row's mirror slot pins every later level at T^j(+-(12t - 1)), and fixes the one
                                              forbidden residue of each later row's cofactor column (`carry_LL/LR/RL/RR`).
                                            - At j = 0, the left/right alignment is 12(t + t') = 2 mod d (`row_align_cross`).
                                            - Freedom re-enters at the split of a composite leg. Only whole legs carry fully (the tower).
                                            - The S114 counts were capped: FALSE AS STATED. Complete counts: 522 rows, 64 edges, 37 bases.
                                              Level 3 adds 7 of 18 bases (cap: 20 cofactors).
                                            Next: the split of a leg (its cofactor columns) through the tree walks.
                                            - Session 116 (`work/S/session116.md`): the split as an object and the cross alignment as a shared step
                                              target; a child of the session 115 node. PROVED in the kernel (`LineSK77Split`, 6 theorems).
                                              - The cofactor is fixed by the row, the exchange law holds, and the two-leg sum is 2.
                                              - The cross and same-leg laws are shared one-step targets. The mirror slot is prime iff the row's
                                                step set is trivial.
                                              - Blocking object: the private step targets (67.43% of mirror-slot primes in range), on which no
                                                law in K50-K77 acts.
                                              - Level 3 is complete for the 18 bases: no new edge (P4 FALSE AS STATED); 11 bases without an edge.
                                                Level 4: 30 -> 367335.
                                              Next: the private target set as an object.
                                              - Session 117 (`work/S/session117.md`): the private targets against the base's own tower; a child of
                                                the session 116 node. PROVED in the kernel (`LineSK78Private`, 4 theorems).
                                                - A target pins the later levels to the T-orbit of one residue.
                                                - The 3^(k+j+1) gate applies to any target that the tower reaches.
                                                - The tower reaches a target iff ord(u) is 3^a or 2 * 3^a (K58).
                                                - S116's private set corrected to 544: 104 targets were rows of the same level (K58 cross_arrow_N).
                                                - Of the 544, 543 are never reached: their ord(u) carries a prime >= 5 or a factor 4.
                                                  P3 FALSE AS STATED as registered.
                                                Stop object: the mirror primes are gears off the tower.
                                                Next: the pair (row q, mirror prime d) and ord_d(u).
                                                - Session 118 (`work/S/session118.md`): the private gears across the forest of bases; a child of
                                                  the session 117 node, from primes-ce's brief. PROVED in the kernel (`LineSK79Forest`, 6
                                                  theorems): row_class, tower_point_row, private_tower, transfer_level, transfer_row, six_odd.
                                                  - S_d is the backward tau-tree of 6m = +-1, with 3^j residues per leg at level j and depth s - 1.
                                                  - The tower tie fails by theorem. The transfer reaches d iff v3(ord) >= 1 (31.12%).
                                                  - The successor and self-class ties are blind mod d (13 vs 14.91; 78 vs 82.50).
                                                  - The target property is not a function of n mod d (23 gears).
                                                  - Level 4 gives 4 new edges: 70, 87, 110, 138.
                                                  Stop object: the split {q_i* mod d}, i.e. the cofactor columns mod d.
                                                  Next: cofactor columns mod d through the tree walks.
                                                  - Session 119 (`work/S/session119.md`): the split mod d through the divisor tree; a child of the
                                                    session 118 node. PROVED in the kernel (`LineSK80Split`, 8 theorems).
                                                    - Mod d the step relation is total, so no congruence excludes a target (mod_step_total,
                                                      target_split_mod).
                                                    - The split is held modulo the row primes: an edge is a residue condition (edge_of_residue,
                                                      edge_class).
                                                    - Power law: q = 6n' -+ 1 with n' = c * 3^j is a row of n at a level 1..j iff u_n is a c-th
                                                      power in G_q (power_level; 10.26M checks, 0 exceptions).
                                                    - All 55 twin bases n <= 300 have an edge: 38, 137, 213, 247 by residue at levels 9, 14, 9, 5;
                                                      170, 172 at level 4 (80-bit ECM).
                                                    STRONG. Stop object: twin bases c * 3^j above n with the c-th power character of u_n.
                                                    Next: the c = 2 characters through the K72 classes.
                                                    - Session 120 (`work/S/session120.md`, `work/S/line_S_construction.md`):
                                                      the line written as one construction, box and constraint list; a child of
                                                      the session 119 node. PROVED in the kernel (`LineSK81Dual`, 4 theorems).
                                                      - Duality, both directions, both members: q = 6n' + e, n' = 3^j c, is a row
                                                        of X at a level 1..j iff X is a c-th power trace and q does not divide
                                                        (X^2 - 4)(X^2 - 1) (power_duality, six_iff, twin_duality); for X = 6n,
                                                        n < n', the second condition is automatic (edge_power). 60,984 residues,
                                                        0 exceptions.
                                                      - Edge residues per member: 3^(j+1) - 3, free of c (WRITTEN).
                                                      - Constraint list C1-C11 with theorem names.
                                                      - No K50-K81 object selects divisors of mirror slots; pins are identities in
                                                        the divisor.
                                                      STRONG. Stop object: a selecting relation on the mirror layer
                                                      x -> divisors of 1 + 6x across one level's rows.
                                                      Next: the mirror layer of levels 1, 2 in its own coordinate (factor
                                                      multisets, u-orders of private factors).
                                                      - Session 121 (`work/S/session121.md`): the mirror layer in its own
                                                        coordinate; a child of the session 120 node. PROVED in the kernel
                                                        (`LineSK82Slot`, 6 theorems).
                                                        - The slot is the opposite leg at offset 6tq*:
                                                          2 - q* = L_opp - 6tq* (slot_shift).
                                                        - The opposite-leg divisors of the slot are those of the cofactor
                                                          column t (opposite_slot; 1,264 pairs, 0 exceptions).
                                                        - t = 0 gives slot = opposite leg (slot_prime_leg, the leg_succ case).
                                                        - At a fixed row the base mod any other d is free (slot_free).
                                                        - Departure from the uniform baseline: rows of n among slot factors
                                                          120 against 62.9; 104 of them are t = 0.
                                                        - Off the tower the 991 factors follow the exact null (all bins within
                                                          2.3 sd; row bin z -2.92, open).
                                                        STRONG. Stop object: the factorisation (q*, t) of a leg, i.e. the
                                                        primality of L_opp - 6tq* against the cofactor column t.
                                                        Next: the offsets t_i q_i* of one leg's rows as integers.
                                                        - Session 122 (`work/S/session122.md`): the base set free and the
                                                          size coordinate of one leg; a child of the session 121 node.
                                                          PROVED in the kernel (`LineSK83Free`, 20 theorems).
                                                          - Forms: F1 (mirrorPrime at every n >= 1) is F2 (`levelFree`,
                                                            base fixed, level free) at every base; F2 at one base gives
                                                            F3 (base free), which is "twin bases with 3 | n' unbounded";
                                                            row_exists: in F3 the tower adds only 3 | n'.
                                                          - Box restated as F2 (construction section 13).
                                                          - Size floor (3^k | t, |q*| and |1 - 6t| >= 2 * 3^(k+1) - 1)
                                                            and alignment sizes (an aligned slot needs
                                                            q*^2 - 2|q*| <= |L|).
                                                          - MEASURED, n = 1..300, 2954 rows: twin and other bases alike
                                                            (all |z| <= 1.53); aligned twin pairs at the CRT product (47
                                                            against about 48); every size bin holds composite slots
                                                            except the pair (17, 19).
                                                          - Converging question: no size condition forces a prime slot
                                                            beyond t = 0 (C14).
                                                          STRONG. Stop object: the private part of the slot (factors of
                                                          2 - q* that are not level-k rows of n), at one base across
                                                          the levels.
                                                          Next: the level of each private factor in the tower of n,
                                                          against the exact null.
                                                          - Session 123 (`work/S/session123.md`, `unstick_S.md`): the
                                                            private part of the slot as an object; one prime along the
                                                            levels of one tower. PROVED in the kernel
                                                            (`LineSK84Return`, 10 theorems).
                                                            - Level map of 5748 slot factors: at the sample null every
                                                              bin within 2.30 sd; the S121 deficit is chance (other
                                                              bases z +0.84, all z -0.43).
                                                            - Unstick over C1-C14: twelve constraints point at the
                                                              level moving at a fixed base.
                                                            - Return law: residues mod d of any tower repeat from the
                                                              depth v_3(d^2 - 1) with a period fixed by d; d is a row
                                                              only below its depth; slot divisors recur (C15).
                                                              MEASURED, 428 primes: depth exact, least period
                                                              lcm(ord+-(3 mod A), ord+-(3 mod B)).
                                                            STRONG. Stop object: the row set of a level of one base
                                                            read mod a fixed prime (d | slot iff q* = 2 mod d).
                                                            Next: small rows of levels 1..10 of n = 1, 2, 3 and their
                                                            classes mod d = 5..47.
                                                            - Session 124 (`work/S/session124.md`): the certificate
                                                              regime. PROVED in the kernel (`LineSK85Regime`, 14
                                                              theorems).
                                                              - Below F_k^2 (F_k = 6 * 3^k - 1) leg divisibility is
                                                                primality; twin certificate with no prime in its
                                                                hypotheses; certFree n gives F2 and is F2 on rows
                                                                below F_k^2.
                                                              - Depth: at most v_3(y) for every member; a prime
                                                                reaches it. D4 "depth = j" FALSE AS STATED at y = 18;
                                                                D4' (depth >= j) PROVED.
                                                              - MEASURED: 708 columns, 0 exceptions; 52 rows of
                                                                n = 1, 2, 3 below 10^8, regime prime slots at levels
                                                                1, 2, 5, 6, 11.
                                                              STRONG. Stop object: the tooth pairs of the gears below
                                                              F_j on w = y / 3^j (the two depths share only the
                                                              ceiling v_3(y)).
                                                              Next: the covering of the column window by those tooth
                                                              pairs, scale by scale, as fields.
                                                              - Session 125 (`work/S/session125.md`): the window of
                                                                the regime as fields. PROVED in the kernel
                                                                (`LineSK86Window`, 17 theorems, 1 def).
                                                                - Bridge: open (no gear 5 <= p < F_j strikes) iff
                                                                  both members divide level-j legs (`bridge`).
                                                                - Window W_j = 1..F_j - 2; F_(j+1) = 3 F_j + 2;
                                                                  carry of open columns with 3 | w; joining gears
                                                                  close only two-prime members, as the smaller
                                                                  factor; tooth pair +-N_j^(-1) mod p, divided by 3
                                                                  per scale, return ord+-(3 mod p) <= p - 1;
                                                                  offset law; square and floor columns closed.
                                                                - A twin pair is open exactly on scales
                                                                  [j0(y), v3(y)]: no fixed column persists.
                                                                - MEASURED: open 6, 8, 14, 26, 61 (j = 1..5); scale
                                                                  step 0 exceptions; tooth return vs K84 period:
                                                                  201 of 229 gears neither divides the other.
                                                                STRONG. Stop object: the inverse-class pairing
                                                                a <-> -+a^(-1) mod N_j of gear and cofactor classes.
                                                                Next: its lift from N_j to 3 N_j, on the mirror
                                                                classes -1, +1.
                                                                - Session 126 (`work/S/session126.md`): the box in
                                                                  window form and the pairing as maps on strikes.
                                                                  PROVED (`LineSK87Cells`, 20 theorems, 1 def):
                                                                  - windowFree (no tower): certFree gives it, it
                                                                    gives baseFree; converses OPEN both ways.
                                                                  - V2: the members' product is the left member of
                                                                    the square columns 6w^2 (2j), 2w^2 (2j+1).
                                                                  - P1-P4: orbit = class pair {e, -e} of Z/3^j; one
                                                                    whole Klein cell per pair, columns sum to N;
                                                                    other strikes cut through the origin; identity
                                                                    class clear; floor teeth bracket the window;
                                                                    floor cell over the identity at j + 1.
                                                                  - MEASURED j = 1..3: cells 1, 4, 13; whole 8, 26,
                                                                    70; 0 exceptions.
                                                                  STRONG. No law of the maps keeps a column clear (they
                                                                  preserve closed/open). Stop object: the complement
                                                                  of the cell progressions. Next: the ray of a fixed
                                                                  w, gears blind to it (6w outside +-<3> mod p).
                                                                  - Session 127 (`work/S/session127.md`): unstick
                                                                    round on C15-C18 and the stop objects 124-126
                                                                    (`unstick_S.md` Part 2); the ray selected.
                                                                    PROVED (`LineSK88Ray`): `aligned_iff` (S1: twin
                                                                    iff (M^2-1) | T^k(X) - M, one base carries both
                                                                    members); `ray_cover` ({5, 7, 13, 73} blocks every
                                                                    ray w = 401 mod 33215 at every scale).
                                                                    FALSE AS STATED: rays 1, 3, 7 covered at L <= 360
                                                                    (gears < 10^6); the session-126 bound ord <= 2j.
                                                                    STRONG. Next: the dichotomy of rays (covered, or
                                                                    open at some scale) for w <= 1000.
                                                                    - Session 128 (`work/S/session128.md`): the fixed
                                                                      point filled by the tower. PROVED (`LineSK89Deep`,
                                                                      20 theorems): every T^j(X) with 6 | T^j(X) is a
                                                                      deep twin (legs, and all X in 3Z); deep below
                                                                      F_j^2 is prime; windowFree iff deep twins below
                                                                      F_j^2 at unboundedly many scales; congruence gives
                                                                      deep twin for 6 | M; exact tower values reach the
                                                                      window only at scale 1 (18, 198). FALSE AS STATED:
                                                                      G3b without 6 | M (M = 2). STRONG. Next: the
                                                                      diagonal action of D_k on the fibre of a window
                                                                      center (F1, F2).
                                                                      - Session 129 (`work/S/session129.md`): one base.
                                                                        PROVED (`LineSK90Base`, 10 theorems): a prime is a
                                                                        row of one base at one level at most; every finite
                                                                        set of distinct twin columns is carried by one
                                                                        base (CRT); windowFree iff for all J, r some base
                                                                        has r rows >= J; certFree n iff n itself does. The
                                                                        gap is exactly the quantifier exchange. STRONG.
                                                                        Next: D1, the small deep factor of the legs of
                                                                        one base (W_j(n) nonempty).
                                                                        - Session 130 (`work/S/session130.md`): the
                                                                          located part at one base. D1 FALSE AS STATED
                                                                          (base 14, level 1). PROVED (`LineSK91Floor`, 7
                                                                          theorems): window row iff ord(u) in
                                                                          {3^(j+1), 2*3^(j+1)} and p < F_j^2; floor primes
                                                                          6*3^j -+ 1 rows only at levels <= j, on one side,
                                                                          window iff j <= 2k+1; certFree gives locFree.
                                                                          STRONG. Next: FC, completeness at the floor in
                                                                          the kernel.
                                                                        - Session 131 (`work/S/session131.md`): the
                                                                          blocker of a set of centers. PROVED
                                                                          (`LineSK92Block`, 16 theorems): no finite gear
                                                                          list blocks the line (Dirichlet), a tower
                                                                          (row_once) or a ray with w = 0 mod the list; a
                                                                          blocked line has infinitely many blockers. Local
                                                                          indistinguishability: the composite-member set
                                                                          shares every finite-gear law and is blocked.
                                                                          STRONG. Next: LI-D, depth carried to a second
                                                                          coordinate.
                                                                        - Session 132 (`work/S/session132.md`): the laws
                                                                          on every gear at once. PROVED (`LineSK93Gears`,
                                                                          20 theorems): D (one member composite) is
                                                                          blocked and holds the line's classes modulo
                                                                          every Q with either member prime; twin iff
                                                                          every gear on a member has q^2 > M + 1; side law
                                                                          clears half the gears from a whole tower; the
                                                                          stacked side law is primality (stack_iff).
                                                                          STRONG. Next: DC, deep centers by a walk.
                                                                        - Session 133 (`work/S/session133.md`): the
                                                                          aligned center and the carry. PROVED
                                                                          (`LineSK94Carry`, 39 theorems): aligned at k iff
                                                                          both members deep at k, every size (Hensel,
                                                                          CRT); alignment forces 3^(k+1) | M; twin level
                                                                          v_3(M) - 1; every polynomial step inherits a
                                                                          member (no twin image) or has a support coprime
                                                                          to M's outside a fixed integer. No listed step
                                                                          makes. STRONG. Next: RS, the ray supports.
                                                                        - Session 134 (`work/S/session134.md`): the ray
                                                                          and its periods. PROVED (`LineSK95Period`, 48
                                                                          theorems): a gear strikes one class of positions
                                                                          mod P_q (order of 9); meets 2 P_q classes of w,
                                                                          every ray iff 2 P_q = q - 1; fresh at j iff
                                                                          P_q > j, recurring iff q | 9^d - 1, d <= j; period
                                                                          3-part bounded by depth, else free; cleared rays;
                                                                          twin members block i + t P. No ray law makes: the
                                                                          fresh gears are the line's teeth at scale j.
                                                                          STRONG. Next: RC, the carried covering of a ray.
                                                                        - Session 135 (`work/S/session135.md`): the wall.
                                                                          The four stops K92-K95 are one object, the small
                                                                          gears at one center all at once (the box at one
                                                                          center). C1-C26 fall into six shared edges; each
                                                                          leaves what follows a strike. W3: mirror walks
                                                                          align on the tooth; forced: level and unit pairs.
                                                                          FACT.
                                                                          - S135.1, the twin sink (child). PROVED
                                                                            (`LineSK96Sink`, 11 theorems): a strike is a step
                                                                            down the reach graph; twin columns are its only
                                                                            ends; every column and every leg tree reaches one.
                                                                            C2 (depth 4-7) FALSE AS STATED: depth <= 2 below
                                                                            20000, square law. STRONG as a law; no converging
                                                                            law: the end is forced, its height is not. Next:
                                                                            SH, the sink height of a row.
                                                                            - S136, the floor walk (child of S135.1, from its stop: the height of the twin sink). FACT. PROVED
                                                                              (`proofs/LineSK97Floor`): every floor walk of level k ends at a twin column or a floor stop (above the floor, not
                                                                              twin, each composite member a product of gears below F_k); floorSink n k fails iff every maximal floor walk from the
                                                                              leg column ends at a floor stop; the leg column is never one; levelFree n => floorFree n => highSink n => the twin
                                                                              statement; a slot factor +-1 mod N_k pairs with a cofactor of its class and needs a slot >= F_k^2; a tower prime's
                                                                              slot is 1 mod N_k again. Check: floorSink at 23 of 23 trees, 40 floor stops (one prime member, 2 to 5 gears below
                                                                              F_k). No converging law; stop object: the smooth slot of a tower prime. Next: LW, the largest-row walk.
                                                                              - S137, the slot law (child of S136, from its stop object: the smooth slot of a tower prime). FACT. PROVED
                                                                                (`proofs/LineSK98Slot`): T^k(X) +- 2 = (X +- 2) times a square; every row reads X + 2 and X - 2 by its leg; a gear
                                                                                in the slot has its character at the row fixed by reciprocity; where X^2 - 4, X + 2 or X - 2 is one gear times a
                                                                                square, side or leg cells close (base 3 gear 5 side +; base 11 gear 17 side -; base 7 gear 11 - leg); several gears
                                                                                close joint classes only. Check: 177 rows, 0 exceptions; no fixed lower-leg character. LW of S136 FALSE AS STATED.
                                                                                No converging law; stop object: the open gear (outside X^2 - 4). Next: CL, the 3-power characters.
                                                                                - S138, the reach of the tower (child of S137, from its stop object: the open gear). FACT. PROVED
                                                                                  (`proofs/LineSK99Reach`): every fixed character is N = c y^d at a row; order 2: X +- 2 (level-free) and the
                                                                                  shadow y (3y -+ 1) (new at each level); orders 3^j: the cube of the value one level down, growing with the level;
                                                                                  the root u is a 3^j-th power iff 3^(k+1+j) | r - 1; the slot carries order 2 by reciprocity, order 3 not (norm
                                                                                  against ratio). CL FALSE AS STATED. Found: y^2 -+ y - 1 has the cubic character of 3. No converging law; stop
                                                                                  object: the odd part of a fixed square. Next: SL, the small shadow.
                                                                                  - S139, the floor stop as its own part (child of S138; the floor stop from S136). FACT. PROVED (`proofs/LineSK100Part`):
                                                                                    the slot of a tower prime is the other member of its lattice column; floorStop read through the slot; two-gear floor
                                                                                    stops are unique inverse pairs mod N_k; floor stops keep their kind level to level; 4 * 9^k + 1 prime is a floor stop;
                                                                                    a prime slot holds no gear below F_k. The four stop objects of S135..S138 are one: the floor split s = sigma A B of the
                                                                                    slot. SL decided (level 1 only). Separating statement FALSE AS STATED (base 1, r = 17, the shadow). Found: the depth
                                                                                    law (least depth of the slot gears attained twice), MEASURED. No converging law; stop object: the depth profile of the
                                                                                    floor-stop slot. Next: DL.
                                                                                    - S140, the walk read by depth, base left out (child of S139; the depth law from S139). FACT. PROVED (`proofs/LineSK101Depth`):
                                                                                      the depth law (least depth attained twice) and two gears; the members of a column have its level as depth, so a
                                                                                      step lands on the lattice of the gear's depth; strict descent in the window (`step_down`); 36x^2 + 1 has slot the
                                                                                      members of x; the floor-cell step to the floor columns of level k - 1. MEASURED: 1,009 window walks end below their
                                                                                      start; shapes (members of columns w_i 3^(k-c), 3^c | sum e_i w_i) are slots of depth >= k, the floor cells are order
                                                                                      1; shape walks end at level k - c only at a member column (19/19). LT clause FALSE AS STATED (e = 20, w = 208).
                                                                                      Stop object: twin columns of the lattice of level e as walk ends. Next: the reverse step from a twin column.
                                                                                      - S141, the unstick round, part 3 (child of S140; `work/S/unstick_S.md` sections 7 to 10). FACT. Weak point: the
                                                                                        level read from a given object (12 of 14 sections); companions: alignment at one base (7), teeth (6; the reverse
                                                                                        walk is the strike set, a re-reading). Selected: the keep tree of a base. PROVED (`proofs/LineSK102Keep`): a kept
                                                                                        step costs F_k. Test: keepSink != floorSink at 5 of 26 trees; KS2 FALSE AS STATED (keepSink <=> a row with a
                                                                                        prime slot at every tree). Next: the prime slot of a row with the alignment at the same base.
                                                                                        - S142, the mechanism of the keep tree (child of S141; `work/S/session142.md`, `proofs/LineSK103Shallow`). ROOT.
                                                                                          PROVED: both parts of a slot of depth k are at depth k; a single shallow prime power in the shallow part has its
                                                                                          exponent divisible by 3 (pow_keep); the two teeth of a twin column at a slot (slot_tooth). Level 1, n <= 3000: 230
                                                                                          keep-only bases, 209 by one step, 21 by two or three. The reach is the row's column on two teeth, not a class of
                                                                                          the base. The legs' walks are tied by K82's cross-leg step, by construction only at a prime leg (107 of 124
                                                                                          meetings; of the 17 meets without a prime leg, 15 are C6 instances, n = 1163 and 2755 open). Five level-2 stops:
                                                                                          D = 1 where the walks stop (MEASURED; the row 29717551 at n = 2 has D = 757). ROOT for keepFree n: the gap is the
                                                                                          split of the leg. Its next test (the residue 2 modulo the rows of the other leg) dropped in S143: C12, K82.
                                                                                          - S143, the full reach tree of the leg column (child of S142; `work/S/session143.md`, `unstick_S.md` Part 4,
                                                                                            `proofs/LineSK104Reach`). OPEN. PROVED: highSink n iff its reach form at one base (`high_reach`); highSink n is
                                                                                            the weakest one-base statement on record. Filter: the one input the blocked model does not share is the window
                                                                                            certificate; C27 to C33 reject. FT (the keep tree is complete for deep ends) FALSE AS STATED: 157 of 169 level-1
                                                                                            bases without keepSink reach a twin column of level >= 1 by composite subproducts or detours, 0 of 777 paths
                                                                                            prime-kept, ends to level 7 (n = 1660), 561 of 777 in their own window. Law ZS WRITTEN. Next: DP, does a failing
                                                                                            deepSink at level k carry to level k + 1 (gate: the 12 level-1 bases with no deep end).
                                                                                            - S144, deepFree n and the test DP (child of S143; `work/S/session144.md`, `proofs/LineSK105Deep`). OPEN.
                                                                                              PROVED: deep_high (deepFree n => highSink n), level_deep. DP (a missing deep end is carried up one level)
                                                                                              FALSE AS STATED at all 12 gate bases: R_2(n) holds twin columns of level >= 2 (n = 23: twin row 1621, column
                                                                                              270). Nine first ends are twin rows of the level-2 legs (C3), three cofactor slots (K82). P2 FALSE AS STATED.
                                                                                              Next: TI, the tower inclusion creach m_(k+1) m_k. TI FALSE AS STATED (primes-ce: R_2(23), R_2(69) lack m_1).
                                                                                              - S145, the covering bound B_k(n) of R_k(n) (child of S144; `work/S/session145.md`, `proofs/LineSK106Cover`). OPEN.
                                                                                                PROVED: cover_tooth, miss_factor, cover_link, cover_deep, cover_free. The run below B is filled from above through
                                                                                                teeth, opened by a partner, completed by composite divisors; B_2 = 389, 1536, 15652, 37330, 23061 (n = 23, 69,
                                                                                                184, 377, 422). LA (each leg alone covers the run) FALSE AS STATED. Filter: reject. Left: t_k < B_k(n) at
                                                                                                unboundedly many k; "t_k exists for every k" implies twinUnb. Record point (primes-ce, S146 brief): (a), t_k exists
                                                                                                for every k, is the open statement restated (it gives twinUnb by itself); the filter rejects covering; (b), B_k(n)
                                                                                                outgrows t_k, stays OPEN. The side-bound test is not run.
                                                                                                - S171, the side bound of one leg member and statement (b) (child of S145; `work/S/session171.md`). FACT for the
                                                                                                  side tree; OPEN for (b). PW: the side tree is the mirror walk of numbers (divisors and d -> d +- 2), one web per
                                                                                                  maximal divisor. SL1 (top web) and SL2 (prime webs) FALSE AS STATED: the bound is carried by the fresh partners
                                                                                                  L/q +- 2, not read from the split of L. Measured: B ln B / |R| 0.355 to 0.483; web bound about d^0.14. B_3 > t_3 at
                                                                                                  n = 1, 2, 7; B_4(1) >= 89319. K113 `LineSK113DeepLine` PROVED: deepFree n iff (a) and the reach half; (a) gives
                                                                                                  twinUnb; bandOpen unbounded gives (a). (b) carries no twin content. Next: ZLO(6), test pre-registered (an instance at
                                                                                                  one level, S172 record).
                                                                                                - S172, deepLine as the box (child of S171; `work/S/session172.md`). OPEN (deepLine); CANDIDATE (RFW, not yet shown).
                                                                                                  deepLine (K113): for every j a twin column with 3^j | y; goal test passes (counts to 10^7 at j = 0..6, 0.96 to 1.00
                                                                                                  of the pair estimate, share 3^-j). On the ray y = 3^j w each gear p >= 5 strikes the mirror pair +-(6 * 3^j)^-1
                                                                                                  (C44). Unstick across R, Y, S: below the square of a free gear range the parity, sign margin, teeth and tree drop out;
                                                                                                  the covering is left. Next: RFW (the ray form of FW: J_j(q) < W_j(q) at unboundedly many j), test T172 pre-registered.
                                                                                                  - S173, the origin object on the ray (child of S172; `work/S/session173.md`). FACT (the origin object); no candidate selected.
                                                                                                    Record: RFW stays OPEN, T172 not run (the known run-bound route). On the u-line every gear strikes u = +-1 mod p;
                                                                                                    level j is the sublattice 6 * 3^j Z through the open origin, the level-0 ray dilated by 3^-j, periodic with L_q
                                                                                                    (K95). Offsets (1 + m p)/N_j, m = -p^-1 mod N_j; division map; fold = S75's law on the ray (C45). FOLD, ORUN
                                                                                                    restated; LIFT, HOME, COL fail their goal tests; ORB, ORL pass but excluded. Shadow: the carry (S75), seen at the
                                                                                                    origin as single two-prime teeth (8 at range 29, j <= 6). Next object: the teeth of the carry at the origin.
                                                                                                    - S174, the cap (child of S173; `work/S/session174.md`). FACT (CAP, PROVED, K114 `cap`); goal tests of 48-i, 48-ii fail.
                                                                                                      Record: the manager checked S173; the leg-prime law written strict. CAP: for M >= 361 and 0 < K < M^2 some gear p with
                                                                                                      p^2 <= M does not divide K (`cap_four`: K >= (n + 1)^4, Bertrand halving). Lifts, home images and their compositions
                                                                                                      certify nothing (`cap_lift`, `cap_le`, `cap_union`; C46). 48-i(i) restates the Bezout form; 48-i(ii) diverges at a
                                                                                                      free range (Mertens); 48-ii(i) decided by K95 `meets_pm` (blocking); 48-ii(ii) by `cap_union`. Left: the residue run
                                                                                                      (window), the class-controlled member, primality. Next object: the class-controlled member read against C46.
                                                                                                      - S175, the class door (child of S174; `work/S/session175.md`). FACT (CL, PROVED, written; C47); no candidate selected.
                                                                                                        Record: the manager checked S174. CL: class control at Q (every prime divisor of both members +-1 mod Q) forces
                                                                                                        Q | u (K94 `aligned_three` at Q = N_k); it certifies by size only the window at Q. Towers fail (K89 `window_tower`:
                                                                                                        18, 198 only; one tower's twin count converges, HEURISTIC). A_v door gives no route (window twins 6, 8, 14, 26, 61, 127;
                                                                                                        tension with the generic count from v = 4). No class modulus above N_j on record. Protocol on run, class, primality:
                                                                                                        every idea restated or failing. Shadow: the self-strike field of the level (rows p = N_j a + e, strikes +-a mod p).
                                                                                                        Open on the part: EW (=>) at v = 4; the tooth complex of order 3; the self-strike field in its own coordinate.
                                                                                              - S146, the detour (child of S144, sibling of S145; `work/S/session146.md`). OPEN.
                                                                                                Stops: minimal zero-sum class sequences in G_k = Z/3^k (Law ZS). RZ: return through a class-0 divisor, forced at
                                                                                                >= 3^k factors. Partner law of shortest walks (cwalk step). RT (direct return) FALSE AS STATED: n = 368 and 7 more
                                                                                                of 97 level-1 bases, all partner tails. Filter: reject. Next: the partner chain of a return. Record point
                                                                                                (primes-ce, S147 brief): ST and RZ WRITTEN; RT FALSE AS STATED; the filter rejects RZ (Sh2, Sh4, Sh5); the
                                                                                                partner-chain test reads classes modulo a fixed N_k (Sh2) and is not run.
                                                                                              - S147, the landing read by the window certificate (child of S146; `work/S/session147.md`, `unstick_S.md` Part 5). OPEN.
                                                                                                Filter first: every open item of S143-S146 rejected; the section 14 selection passes (P1) but was never used in a step.
                                                                                                BS (WRITTEN): a member q = +-1 mod 3^(v+1) is under a level-v leg for exactly 3^v base classes mod q on each side.
                                                                                                LNC: at all 14 members of the 10 landings, neither the own base nor a walk column carries the member; the second
                                                                                                member is under a leg iff it is prime (joined to the first only by the centre 6y). OWL (nearest deep twin in its own
                                                                                                window) FALSE AS STATED at k = 1: n = 232, 354, 2209, 2628; at 232 R_1(n) has no own-window deep twin. Next: the
                                                                                                cube-root window on the shared centre (16a(i)) at the out-of-window landings.
                                                                                              - S148, the shared centre read from the walk (child of S147; `work/S/session148.md`). OPEN.
                                                                                                K107 regime_two: a leg divisor below F_k^3 is prime or two leg primes. TT (WRITTEN): band compositeness = w on a
                                                                                                tooth (p+ at abN + e(a+b), p- at abN + (b-a)); 0 exceptions on 1270 members. FW, CW FALSE AS STATED at all seven
                                                                                                out-of-window landings (93 of 140 wide pairs): a walk step is a level-0 certificate (6 at d only); the second
                                                                                                member's level-v base is supplied nowhere. Next: the base on the double tooth against the walk's objects.
                                                                                                - S149, the base on y's double tooth read against the walk (child of S148; `work/S/session149.md`). OPEN.
                                                                                                  K108 tooth_glue_iff (built and audited by the manager): a level-v tower point on y's double tooth exists iff each member lies under a level-v leg of
                                                                                                  its sign (CRT); the alignment of a left leg with a right leg at y is the two depths, forced at every deep column,
                                                                                                  composite members included (60, 105, 282 = T(12)/6). DTO (fixed offset from a walk object to the least
                                                                                                  double-tooth base) FALSE AS STATED at levels 1, 2, 3; the least base is a function of y alone. Next: the aligned
                                                                                                  columns of a tower point in its band against the deep teeth (unstick_S.md section 22).
                                                                                                  - S150, the partner's depth read as a norm from the tower's field (child of S149; `work/S/session150.md`). OPEN.
                                                                                                    22a(i) FALSE AS STATED at b = 6. Legs are norms N(X -+ theta) in Q(theta); all-deep = norm. The aligned cone A_1
                                                                                                    (Q = 0, a conic's worth of twisted towers 6y = A m^3 + B m, both members deep on every line). EM (every level-1
                                                                                                    twin on A_1) FALSE AS STATED at 192 and nine more; holds at 3, 12, 30, 33, 147, 27717. Next: EMU (unit shift).
                                                                                                    - S151, the aligned set at level 2 and the window cone law (child of S150; `work/S/session151.md`). OPEN.
                                                                                                      K109 deep_window_twin (EW <=). EW (=>) MEASURED at v = 1, 2 (every window twin of level >= v on A_v).
                                                                                                      Twisted tower S^v (S = 3x^3 - 3x) gives both depths at every level. Next: EW (=>) at v = 3.
                                                                                                      - S152, lines inside A_v through the window points (child of S151; `work/S/session152.md`). OPEN.
                                                                                                        LCR; LA1 (level 1: lines only through 0, window = rulings T, S, 7-line). LR FALSE AS STATED at v = 2
                                                                                                        (no line through any searched window point). LMAP for X in O_1. Next: conics inside A_2.
                                                                                                        - S153, conics inside A_v through the window points (child of S152; `work/S/session153.md`). OPEN.
                                                                                                          CQR, CAX. Level 1 closed form: CE1 (Eisenstein cone), CR1 (c = A d^3 - 3 N(beta) d), CP1 (conics).
                                                                                                          CW2 FALSE AS STATED in the boxes; CPR FALSE AS STATED at v = 2 (mod-2 certificates, every column).
                                                                                                          Next: the level-2 analog of CE1 in the isotypic coordinates of K_2.
                                                                                                          - S154, the slice of A_2 with no K_1 part as a norm form (child of S153; `work/S/session154.md`). OPEN.
                                                                                                            RN (relative norm), RCN / UCN (unit cone: A_v -> A_(v-1), same members; CE1 at v = 1), RCR1.
                                                                                                            SNF, SNF', RCW, MAP FALSE AS STATED; LIFT18 (the 18 cone points: beta = 1, d a unit, A = lambda).
                                                                                                            Next: the lift set (unit d with 3d - A d^3 on A_1).
                                                                                                            - S155, the lift set L at beta = 1 (child of S154; `work/S/session155.md`). OPEN.
                                                                                                              LDK (cube map in the Dickson coordinate), LTW (S^2 tower), LTT. LCU_S, LCUR MEASURED; LCU FALSE
                                                                                                              AS STATED for the T-type. The window point theta_1 - 1 is a cross-point with L'.
                                                                                                              Next: the cross-point law LXP at every v.
                                                                                                              - S156, the lift to the level-3 columns 135, 270, 378, 432 (child of S155; `work/S/session156.md`). OPEN.
                                                                                                                LTW PROVED at every v (s^(v+1) = s^(v)(1 + theta_v); Q s^(v+1) in A_v, members S^(v)(k) -+ 1, level >= v).
                                                                                                                LEQ (square and cube conditions). LUP_3 OPEN (no lift in the boxes). LXP FALSE AS STATED at v = 3.
                                                                                                                Next: the RCR1 families forwards (beta of small relative norm).
                                                                                                                - S157, EW => at v = 3 by the pair of primes (child of S156; `work/S/session157.md`). OPEN.
                                                                                                                  809, 811 and 1619, 1621 are window points of A_3 (PROVED by instance); 378, 432 none with T2 <= 300.
                                                                                                                  Neither is a UCN lift (sigma non-unit); A_v maps onto H_(v-1) (LHN). Next: the H_2 fibre of 135.
                                                                                                                  - S158, the short form across levels (child of S157; `work/S/session158.md`). OPEN.
                                                                                                                    Six-term window points at v = 1, 2, 3 (7 of 14 columns at v = 3, 378 and 432 among them); none at v = 4:
                                                                                                                    LSF6 FALSE AS STATED. Four-term and product forms empty at v = 4. Next: unit steering at v = 4 (idea 31-i).
                                                                                                                    - S159, unit steering (child of S158; `work/S/session159.md`). OPEN.
                                                                                                                      P above 9719 principal; steering refinds 5 level-3 columns, none at v = 4 for 1620 (LST FALSE AS STATED
                                                                                                                      for the family). Log-unit covering 3.11 per embedding > cap 0.153. Next: descent on f (idea 32-i).
                                                                                                                      - S160, descent on the cancellation sum (child of S159; `work/S/session160.md`). OPEN.
                                                                                                                        EW => at v = 3 for all 14 window twins of level >= 3 (exact instances). At v = 4 for 1620 a floor
                                                                                                                        f = 23.65 > log 9721 (LDS4 FALSE AS STATED for the bounds). Next: two-sided descent (idea 33-i).
                                                                                                                        - S161, the relative-norm image across levels (child of S160; `work/S/session161.md`). OPEN.
                                                                                                                          LCD PROVED (the image keeps the point's prime pair, class mod 3^v). LPP FALSE AS STATED for
                                                                                                                          the points on file (107, 269: images in three classes, A_1 on file in one; 378). Next: C_1(p).
                                                                                                                          - S162, read of S148-S161 together; selection: the window base orbit (child of S161;
                                                                                                                            `work/S/session162.md`). OPEN. LINK, LDF, TSB PROVED (2008 of 2008). Weak point [P].
                                                                                                                            Next: UQS (unit image in F_(p+2)*).
                                                                                                                            - S163, idea 26-i: the level-2 analog of CE1 (child of S162; `work/S/session163.md`). OPEN. KCI, A2E, FG1 PROVED
                                                                                                                              (the fibre of A_v over an image is a genus-1 curve, every level). No producer law pre-registered: T1-T4 blocked.
                                                                                                                              Next: 38-i (the level-1 fibration as the model).
                                                                                                                              - S164, idea 38-i: CE1 in the fibres (child of S163; `work/S/session164.md`). OPEN. RUL, CEF, CHL / CHL+, PN6
                                                                                                                                PROVED; CHL test on the 584 rows 504 of 504. No level-2 producer (u^2/n^3 has degree 6). Next: 39-i.
                                                                                                                                - S165, idea 39-i: the planes of w (child of S164; `work/S/session165.md`). OPEN. PLN, PRL PROVED; 39-i(i)
                                                                                                                                  held on the test pairs; UHY held; TPB FALSE AS STATED. Next: 40-i (horizontal lines).
                                                                                                                                  - S166, the goal test: window points of A_v against the lattice O_v (child of S165; `work/S/session166.md`).
                                                                                                                                    OPEN. DSC, WCV PROVED (Vol(W_v)/covol <= e^-103.5 at v = 5, sum over v >= 5 below 10^-45); level-1
                                                                                                                                    count 19 points (two box sizes); gate passed; outcome against the converging statement from v = 5
                                                                                                                                    (generic). 40-i answered by the manager (12 lines, no producer). Next: bandOpen (goal test), DT2.
                                                                                                                                    - S167, the band step in the kernel (child of S166; `work/S/session167.md`). OPEN. K110 `LineSK110Tooth`
                                                                                                                                      PROVED: TT both ways, the band certificate, TZF (`zone_twin`), bandOpen iff a band twin of level >= v,
                                                                                                                                      bandOpen at unboundedly many v gives twinUnb. DT2 FALSE AS STATED (four columns); DSO PROVED (written).
                                                                                                                                      Next: ZAL (zone segments hold aligned columns; goal test passed).
                                                                                                                                      - S168, the producer tested against the band (child of S167; `work/S/session168.md`). FACT for the record's
                                                                                                                                        constructions; OPEN for the producer. K111 `LineSK111TowerBand` PROVED: both towers leave the band from level 3
                                                                                                                                        (`band_tower`, `band_twist`). No construction on the record supplies depth at a growing level with rho bounded;
                                                                                                                                        the A_1 cone fits the size only at its own level, where its depth sits at level 1. Next: OLE (an own-level band
                                                                                                                                        column of A_1 all-deep at L is a point of A_L), test pre-registered.
                                                                                                                                        - S169, the coupling of the two members read across the devices (child of S168; `work/S/session169.md`). FACT for
                                                                                                                                          the devices; OPEN for the coupling. DTA (one base for both members of every all-deep column, from K94, K108), OLD
                                                                                                                                          (own-level depth is primality or a two-prime tooth), MIR (aligned = L cap (-L)), DGB (polynomial producers of depth
                                                                                                                                          at v have degree divisible by 3^v, written). FBD converges; no new coupling object passes. Next: OLE2 (OLE at 2970
                                                                                                                                          and 128520 by the complete two-unit solution), test pre-registered.
                                                                                                                                        - S170, what tells a prime member from a two-prime tooth member (child of S169; `work/S/session170.md`). FACT for
                                                                                                                                          the separation; OPEN for the producer. K112 `LineSK112GearMirror` PROVED (GMS): a gear a N + e strikes N w + s iff
                                                                                                                                          w = s e a mod (a N + e), the walks from the window column a and its mirror -a; every band tooth carries such a gear.
                                                                                                                                          Twenty objects on 19 core and 891 hold-out columns: square condition and certificate through 6y separate and decide
                                                                                                                                          only; counts see omega; B, witnesses, strips partial; depth, towers, A_v points, unit index blind (CLS). The tooth
                                                                                                                                          side converges (TSC). None passes. Next: ZLO (ZAL at the own level by segment, L = 3, 4, 5), run by the manager: holds.
  - **T. The walk's termination.** "a landing place exists in (sqrt q, q] for every q". The
    walk's steps PROVED; landings MEASURED on every machine to 20000, 0 exceptions. OPEN.
    Two-tooth reading (R.9.0, session 18): the reduced form is the lander chain, law WL.
    Cards: locator, anchors_walk, walk_fields, recursive_walk.
  - **P. The primorial flip.** "the stripes of P_s have a gap at some t at most
    (q^2 - 1)/(2 P_s)". MEASURED: a twin among the landings at all 299 machines 11 to 2000.
    OPEN. Card: recursive_walk.
  - **F. The field proof draft.** Every lemma but E4 in the kernel. OPEN at E4.
    E4 is FW(q) of line S (session 47): the run against the window.
    Card: field_proof_draft.
  - **M. The self-similar map.** "turn m of the manifold at Q is the engine's window at
    sqrt((m+1)Q): the same object at every scale". Session 34 (`work/M/session34.md`). PROVED (SM): the map
    Phi_(Q,m) is the identity on columns and sends rows {5..Q} to {5..y_m(Q)}; it carries the open set of the turn,
    every strike's least prime factor (echo), the placement (turn length Q < y'^2/(m + 1)) and the twins: 0
    exceptions over 79,799 turns, Q <= 400. C7-2 carried as a double strike (h, m'); TR carried for the kept rows
    only. Not carried (FALSE AS STATED, instances): existence over the window, (Q, m) = (5, 4); row identity above
    y_m, (7, 4); the share 1/(m + 1) in columns (rounding, 4295 turns; exact in numbers). OPEN: what a law of
    turn m at Q says about the whole window of y_m. Owner (session 35): as built SM is the square-root bound; aim at
    "the same object at every scale". Session 35 (`work/M/session35.md`): RE PROVED (a window of y is reached by
    turns of rung y exactly at 12k >= y^2 + 3; "every column reached" FALSE AS STATED, (y, k) = (5, 2)); WK PROVED
    (the turns of one Q are a walk, phases -mQ mod p stepped by -Q, rows joining at m_p; 0 exceptions, 79,799
    turns); SO PROVED (same object across rungs, a sufficient condition: mQ = m'Q' mod 6P_y plus absorption; 2272 pairs, 0
    exceptions; smallest (6, 4) / (9, 6)); N3: SO passes to the next turn iff Q = Q' mod 6P_y, failure (8, 3) /
    (9, 6). OPEN: whether walks with Q' = Q + 6P_y t carry openings from scale Q to scale Q'. Next test: the
    tracking walks turn by turn, the first opening of Q struck in Q' by a joining row.
    Session 36 (`work/M/session36.md`): TSG PROVED (twins of a turn = the segment of {5..y_m} at offset mQ mod
    6P; 0 differences, Q <= 150); dictionary DMP with line P (SO = F1 on the centres; tracked walks = chain of
    centres; joining rows = rows (s, y*] of the home period; R.9.4 = joining rows do not strike every
    opening; M3 = FL); JR PROVED (carried past p iff outside two classes mod p; C7-2 form in the stretch, 0
    exceptions; 252 of 276 first strikes past the row's stretch); smallest struck carried opening (Q, y) =
    (8, 5): (17, 19) -> 77 = 7 x 11. Kernel MapWalk.lean (RE, WK, SO). Lines M and P meet at R.9.4 (OPEN).
    PARKED (owner, session 37): M and P meet at R.9.4 (OPEN); in walk coordinates the joining rows s < p <= y* do
    not strike every opening of the home pattern; JR gives each joining row as two forbidden classes mod p moving
    by -Q' per turn. The first-strike split against session 28 is not run. Not closed.
  - **X. Existence without position.** "just knowing there exists any position regardless of
    where it's located would be proof." OPEN: an object the window carries by construction.
  - **V. The blind offset.** "which squared vectors leave a blind offset within
    (g'^2 - g^2)/6 columns". Every earlier arrow exact. Card: fields_construction. Session 37 (`work/V/session37.md`):
    VX PROVED (twin in [g^2, g'^2) iff a blind offset in [1, L - 1]; the square column i = L blind iff g'^2 - 2 prime,
    never a twin; V's steps = JR's walk with origins at the prime squares, turn length 6L, phases squared; V = S2).
    VR: covering, record route, universal blind class. Exact enumeration g = 5..29: nonzero squared vectors fail
    only at 17 (8) and 29 (1792); the real-shaped family S_g (newest gear at phase 0) has a universal blind offset
    at g = 5..17 (structural pass), none from 19; S_g fails only at 29 (382 of 142,560; the real vector passes).
    OPEN: a rule in the roots separating the real vector from the 382 at g = 29. Next construction: the 382 by roots.
    Session 38 (`work/V/session38.md`): no class of any gear separates the real vector from the failing ones at g = 29
    (every phase occurs; FALSE AS STATED); gear 5 in every minimal cover. Lifts: least failing R_6 = 1423 (prime,
    g = 17), 5717 (prime, g = 29), 2117 = 29 x 73 (S_29); scan = CRT. MEASURED: no failing lift R_6 <= g'^2 at
    g = 17, 29, and at 37 none to 2 x 10^7; no law for g < R <= g'^2. The real class is the lift R = g of S_g, its pass
    is S2 at g. PARKED (owner, session 39): OPEN at S2 for every g; VL MEASURED at 17, 29, 37; in S_g the real
    class is R = g exactly; the run census mod 6 P_g not run. Not closed.
  - **Unstick round 3** (session 39, `work/unstick3.md`; wall map `work/R1/skeleton.md` section 4). The parabola
    line, line M and line V end at W(R, segment): the active rows at the phases R^2 mod k do not cover the segment
    after the square R^2 (R = 6 P_s: R.9.4; R = g: S2). Shadow: the size of the root acting inside the residue
    world (residue class plus quotient profile = the integer); size enters through the top rows' phases
    (R - k)^2. Next construction, pre-registered: SE, the separation depth of the real path from the 382 covering
    paths of S_29, predicted at a top gear (17..29).
    Session 40 (`work/V/session40.md`): SE run with the control. Real depth gear 17 (a top gear), but 20.3% of the
    142,178 passing vectors separate at 17 or later (bar 5%): the counting effect; "size acts only through the top
    gears" not supported by depth. Mechanism at 17: the real phase 8 strikes 10 where the 3 covering vectors with
    the real prefix strike 3 or 7 (the twins). Next construction: the fiber over the real low prefix indexed by the
    integer roots R' (16 classes mod 5005), VL inside the fiber.
    Session 41 (`work/V/session41.md`): owner: fiber test not run. Idea built: the transfer automaton over the gears
    with capacity (CA, a phase-free certificate). g = 5..17: every state of S_g safe, and every state capacity-safe
    from gear 7 (CA17, a family statement). g = 29: states 2, 6, 28, 120, 502, 1031, 1395, 741; the real path is
    capacity-safe at 17 (U = {2, 3, 7, 17}, cap 3); no state on a covering path is safe. The certificate uses the
    top gears' capacity, not their phases; for every g it is a survivor count of the low gears (the count again).
    Next construction: prefix-closure certificates from the real low prefix.
    PARKED (owner, session 42): OPEN at S2 for every g, with CA, CA17 and the CRT-symmetry brick (skeleton.md section
    5: residues alone decide a class; the real vector differs only by size, and "no small root covers" is S2).
    The prefix-closure test not run (the real prefix's fiber holds 3 covering vectors at 13). Not closed.
  - **Y. The moves of the Riemann proof.** Six moves, each beside the machine's nearest object,
    in `RIEMANN.md`. Session 42 (`work/Y/session42.md`): the machine over F_q[t] written (rows = monic
    irreducibles of degree <= n/2, two classes f = 0, -c mod P, window by degree n, twins (f, f + c)); proved:
    q -> infinity with n fixed (Bary-Soroker; Bender-Pollack), fixed odd q above an explicit multiple of p^2 and every
    n (Sawin-Shusterman, Annals 2022), and infinitely many twins when q - 1 has an odd prime divisor (Burrin-Issac,
    Capelli tower). Devices listed beside the machine; those breaking the CRT symmetry marked: coefficient variety,
    large q, Pellet's formula, Frobenius, Weil-II Burgess, Capelli tower. First device with no integer counterpart:
    Pellet's formula (parity of the factor count as a character of the discriminant). OPEN, next test (pre-registered
    PL): whether the parity lambda(N) on the window of 11 equals a Jacobi symbol of a low-degree polynomial in N.
    Session 43 (`work/Y/session43.md`): Burrin-Issac record corrected (twins for every q >= 3, Hall and Pollack;
    the Capelli tower is the case l | q - 1). PL0 PROVED (no fixed-polynomial residue symbol is lambda). ST: the
    Stickelberger parity of the digit polynomial mod p is about f_N mod p, a strike is one linear factor. Digit test,
    rungs 5..13, bases 6 and 2: no object agrees with lambda on a whole window; B (factor parity of f_N over Z)
    agrees at every prime (Cohn) and on carry-free products (CF), first disagreement 25. Counterpart requirements
    (i') character of a digit polynomial, (ii') multiplicative across carries, (iii') -1 on primes; none met.
    Next test: the carry vector of N = MK and the exact rule for when a carry changes the factor parity.
    Session 44 (`work/Y/session44.md`): content convention adopted (base 6 rung 13: 67). VF PROVED for b >= 3 (Murty's
    root lemma), MEASURED for b = 2: every nonconstant factor of f_N is worth more than 1 at b, so r <= Omega, hidden
    count h = Omega - r >= 0 (0 exceptions). Carry test: h = 0 iff carry-free is FALSE AS STATED (35 in base 2, 217
    in base 6); the foreign factor always leaves [0, b - 1]. Against W: digit-read objects give "composite" only;
    a twin column needs a two-sided certificate for both members, which nothing here gives. Next: foreign factors.
    Session 45 (`work/Y/session45.md`): foreign-factor test not run; the map finished. VF PROVED for b = 2 (roots of
    0/1 polynomials have Re < 3/2, so |g(2)| > |g(1)| >= 1; Murty's base-2 argument). P3: a member free of the rows
    up to its cube root is prime iff lambda = -1, so a twin column is (S) cube-root sieve plus (P) parity at both
    members; the F_q[t] devices placed on (S), (P). CK: the index 6k certifies both members (N - 1 test above, N + 1
    test below; Pocklington, Morrison, BLS), two-sided, not a residue; checked k = 2..47, certified = twins, 0
    differences; it decides a column and produces none. TW: the integer tower needs h = 0 at every level (Capelli
    gives the polynomial level only: 2^32 + 1, 6^8 + 1 = 17 x 98,801). OPEN: W in certificate form (some k in every
    window with 6k the order of an element mod 6k + 1 and of a norm-one element mod 6k - 1). Next test: the
    certificate with fixed witnesses as a strike rule in k, its false columns.
    Owner's run (session 46, MEASURED, not rerun): fixed witnesses, 6k < 10^4 (upper 2^(6k) = 1 mod 6k + 1; lower the
    Lucas pair P = 1, Q = -1 where (5 | 6k - 1) = -1, else the least Q >= 2 with gcd(Q, 6k - 1) = 1 and
    (1 - 4Q | 6k - 1) = -1): no twin column struck; 15 false columns, first k = 63 (377 = 13 x 29, 379 prime),
    then 156 and 184 ("first at 184" FALSE AS STATED); with the rows up to the cube root 7 remain (63, 305, 450,
    780, 910, 963, 1530), each false member a product of two rows; at 910 both members are false. Prior art:
    base-2 and Lucas pseudoprimes.
    PARKED (owner, session 46): OPEN at W in certificate form; map complete (PL0, VF, P3, CK, TW). Not closed.
  - **U. The tools tally.** Bitwise patterns, transfer matrices, gap-word languages, order theory, the torus,
    generating functions and the other tools the cards name: which have been run on which object, with line Y's
    map as the filter. Session 46 (`work/U/session46.md`): tally made, 13 tools (15 rows) x 5 objects (window,
    twin stretch, home period, walk, turn), 75 cells, 34 run before the session. Readings: residues only for the
    gear masks, transfer matrices, gap-word languages, mex, the torus, generating functions as run, Fourier,
    characters, LP; a non-residue input for bitwise on the digits (digits and carries), the divisibility order
    (the origin), the parity, the digit polynomial, the certificate CK (arithmetic mod the member), the size of the
    root. First not-run cell of a non-residue row: bitwise on the digits x the twin stretch. T1, stretches of
    rungs 5..13 (63 frame-open members: 52 primes, 11 strikes g m; 40 columns): CI PROVED (f_M f_K = f_N +
    (2 - X) c, c the carry polynomial; over F_2, beta(MK) = beta(M) beta(K) + X cbar), CS PROVED (an integer strike
    is a carry-less strike iff the row's string divides cbar), XC, X1 PROVED, Swan's parity: 0 exceptions each;
    carry-free strikes exactly 119 = 7 x 17 and 221 = 13 x 17; carry-less twin columns 10, 24, 32, 40 ("10, 24, 40"
    FALSE AS STATED at 32) against 15 twin columns, common 10, 32, 40; no bit reading (popcount parity, beta
    irreducible, F_2 factor parity) separates the primes from the strikes; F_2 parity = lambda at 34 of 63. The
    bitwise tool reads the residues of beta(N) in F_2[X] plus the carry polynomial. OPEN: a tool reading a
    non-residue input that gives (P) at both members of some column for every machine size. Next test (proposed):
    the certificate CK on the home period, where a home row divides the index of column i iff it divides i.
    PARKED (owner, session 47): as it stands. 12 x H not run: CK is PROVED, so "certified = twins" on any
    subfamily is fixed in advance. Kept, not run: the carry child (the carry polynomial c of the strikes g m of a
    stretch as a function of m - g). Owner's correction: the filter "only non-residue tools can reach W" holds for
    a named origin only, not for the window (FW, line S). Not closed.

## Log

- 2026-11-21. Clean room created from the 51-lane reading of the project. No node worked yet.
- 2026-11-21. Session 1 on R. Chain to K written (`work/R1/chain.md`): every arrow below K
  PROVED, K the first unproved step, OPEN. Opened R.1 (gear columns): GC_q MEASURED to
  q = 10^8 with 0 exceptions; ratio clause refuted at 137 -> 283. Opened R.1.1: law C1, mutual
  strikes between gear columns are exactly five pairs, all with g <= 43; PROVED and in the
  kernel (`GearColumnMutual`). R stays OPEN at K; next test R.1.2.
- 2026-11-21. Session 2 on R.1 (owner's corrections: K and GC_q set to OPEN). R.1.2: laws C2
  (three teeth 0, +-c_h per gear) and C3 (window law) PROVED, kernel `GearColumnThree`.
  R.1.3: the three-tooth machine built in the coordinate p (twin field `gearcol`): period Q#,
  2 prod (h - 3) openings, mirror about 0, origin struck by every row; PROVED by argument,
  exact at Q = 5..17. R.1.4: window table for q = 7, 11, 13, 101; window clears the rows from
  q = 211, clears all back-strikes from q = 7753. Next test R.1.5.
- 2026-11-21. Session 3 on R.1/R.2. Thresholds corrected with primes: rows clear of the window
  from q = 185 (first prime 191), back-strikes impossible by size from q = 7553, last actual
  back-strike q = 7156. Laws C4 (struck-run form of GC_q, q >= 185) and C5 (one row alone)
  PROVED; period, mirror, opening count and one-way put in the kernel (`GearColumnRun`).
  Next test R.2.2 (pairs of rows).

- 2026-11-21. Session 4. Twin field removed from `fields_twin.py` (gearcol3 in work/).
  Least period PROVED (kernel `least_period`). C6 stretch law PROVED (kernel), 44 new strikes
  for rows to 30,000, all of the form. C7 map between scales PROVED (kernel); h = 23 worked,
  identity there. C8 pairs of rows PROVED for every pair (kernel for h, k >= 17 and the gap
  lemmas); 1770 pairs, 0 off. Next test R.2.3, triples.

- 2026-11-21. Session 5. C9 generator, C10 stretch length, residue form PROVED by argument;
  W (GC_q in stretches) exact for q 185..10^5; 33 empty stretches to row 5000; gear-5 lock and
  holder law carried over to the three-tooth machine. Kernel written, compile stopped for
  memory. Next: compile after splitting.
- 2026-11-22. Session 6. Round-5 kernel compiled after the split (C8 for every class, C9, C10,
  residue form). Law X (x = 6p + 1, teeth 0, 1, 2 for every row), law I (offsets no row can
  reach; three-tooth version of the two-tooth island; row 5 has none), law R (GC_q fails only
  if every stretch of the window is empty; F(q) >= 4 for q >= 185). Census to row 30,000:
  34 empty stretches, longest run 3; GC_q MEASURED to 150,110,020. Refuted: the rising
  free-island share for B = 11, 13. Line stands at R.8.1 (no four consecutive empty
  stretches), OPEN.
- 2026-11-22. Session 7 on R.8.1. Kernel of session 6: the restarted compile of
  `GearColumnXCheck` was stopped again by the system for low memory; X, I, R stay not yet
  kernel-checked, `GearColumnX` not started. Dirichlet and Schoenfeld marked as published steps. R.8.1.1:
  closing rule in x exact (158 positions); every empty stretch to 30,000 rests on load-bearing
  closures, five on a single one; survivors of the stretches after the runs listed with x mod
  7, 11, 13, no shared residue. R.8.1.2: frame of rows 2, 3, 5, 7 (16 classes per 210, gap word
  with longest 33) and the frame word of every stretch from h^2 mod 1260 (18 starts), PROVED;
  as a function of h^2 mod 210 FALSE AS STATED. Refuted: the 70% small-row share per stretch,
  lone large closers, no survivor at an island. Line stands at R.8.1, next test R.8.1.3.
- 2026-11-24. Kernel for X, I, R compiled one file at a time on the owner's word
  (`GearColumnXCheck` 513 s, `GearColumnX` 137 s), standard axioms, no sorry.
- 2026-11-24. Session 8 on R.8.1.3. Record corrected: six single-closure empty stretches (29
  added); survivor residues common to all three sets: mod 11 the residue 5, none mod 7, 13.
  Law M (load-bearing closure = two prime members and k^(a+1) q^b) PROVED; 236 closures, owner's
  "m prime" fails at 4 (k^2 divides). One shared load-bearing row across neighbouring stretches
  (11, 31 -> 37). Covering condition for four stretches written and worked at h = 17, 19, 29.
  Refuted: ">= 3 possible strikers per offset". Line at R.8.1, next test R.8.1.4.
- 2026-11-24. Session 9. Kernel: `GearColumnM.lean` (law M, covering condition) written; two
  compiles failed at one case split (fixed), the third was stopped by the system for low memory;
  not kernel-checked. R.8.1.4 restated (a count speaks for one h). Covering vectors: 232, 2157,
  691,714 at h = 17, 19, 29, none realised by a prime (the stretch lengths pin h); at 29 one
  residue change closes 283 (5 ways). R.8.1.5: window of 30 offsets after h^2, inside stretch h
  for h >= 43; the open set left by rows 11..23 is an exact product over rows (0 mismatches,
  427,680 classes); one forced strike (row 11, class 169). Refuted: "a few percent" covering
  share; "2 to 6" frame-open offsets per window. Line at R.8.1, next test R.8.1.6.

- 2026-11-24. Kernel check of `GearColumnM.lean`, alone, one thread (`lake env lean`, 530 s,
  exit 0, no errors): `law_M_unstruck`, `law_M_struck`, `law_M_members`, `dvd_iff_mod_x`,
  `covering_position`, `covering` each depend on [propext, Classical.choice, Quot.sound]. Law M
  and the covering condition are kernel-checked. Two earlier `lake build` runs were stopped by the
  system for low memory. Line at R.8.1, next test R.8.1.6.
- 2026-11-25. Session 10. Owner's correction: rows above h are pinned (h^2 = (k - h)^2 mod k);
  pinned covering vectors 0, 0, 7 at 17, 19, 29 confirmed. Phase law PROVED (0 mismatches, 1546
  pairs). Rows above h/2 pinned: no covering at 17, 19, 23, 31, 37; one at 29. Cores: singletons
  103, 107, 137 at 17 and 19; pairs at 23; {313} at 31 (island of rows 11 and 13); five-sets at
  37. Covering choice of rows 11..h/2 at every prime h in [41, 397]; closing rule exact (0 of
  155,173); survival depends on x alone. Refuted: "smallest core one offset at 23, 31, 37".
  R.8.1.6 dropped (a budget). Line at R.8.1, next test R.8.1.8.
- 2026-11-25. Session 11. Level ladder: H(1) = 23, H(2) = 37, H(3) = 79, H(4) = 139 (monotone,
  every h in [17, 400] decided); "H(1) = 19" refuted. Robust openings: island classes fixed in j
  (|A_k| = 1, 2, 2, 2, 3 at 11..23); robust = single core (0 mismatches); robust for K = 11 at 42
  of 66 h in [41, 397], K = 13 at 17, K = 17 at 1, K = 19, 23 at none. Clue: j = 285 (islands of
  rows 7, 11, 13) carries 10 of 19 K = 13 positions. Line at R.8.1, next test R.8.1.10.
- 2026-11-25. Record (owner): the island classes of R.8.1.9 are law I (session 6, `island_B13`);
  the register entry IS is withdrawn as a duplicate of I; the clue j = 285, 439 (mod 1001) is
  law I's B = 13 combined classes acting on the open positions.
- 2026-11-25. Session 12. Island family F_K(h): strike rule for rows 2, 3, 5 PROVED and exact (0 of
  6100); residual law PROVED (8 classes mod 30,030 per class of h^2 mod 9, h^2 mod 5; 2/15 of the
  family). Smallest fully struck h: 41, 503, 1109 for K = 13, 17, 19; F_13 has an open member at
  52 of 291 h in [41, 2000], F_19 never. All pre-registered predictions hold. Line at R.8.1, next
  test R.8.1.11.
- 2026-11-25. Session 13. Record: F_17, F_19 recounted after rows 2, 3, 5; the family is a tool,
  not the object; R.8.1.11 set aside (possible strikers grow with h). View from the offset:
  striker classes of h for j = 285, 439, 2287, 4443, exact against division and primality (0
  mismatches, h <= 20,000); H_j sizes 44, 16, 15, 28. j_min(h) exists at every h in [17, 20,000];
  closest approaches 29 (0.851), 31, 17, 83, 227, 1481; shared: short union, and the first window
  closed by rows 11..23 for the top seven. Refuted: '|H_j| 100 to 500', 'ratio below 0.6', 'top
  ten at h <= 300', 'U empty in 70% of the top 30'. Line at R.8.1, next test R.8.1.13.
- 2026-11-25. Session 14. Record: no two consecutive empty stretches beyond row 229 (to 30,000), no
  empty stretch beyond 6791 (owner, measured). First window: rows 11..23 close it at 0.461 (T = 30),
  0.150 (T = 60) of the h with j_min >= T; band rows within sqrt(k - 6T) of h silent (PROVED).
  Law SL (MEASURED): the first-open distribution is the same from h^2, a composite square, h5^2 and
  a non-square start (means 0.0181, 0.0166, 0.0177, 0.0174; paired 0.518, 0.500, 0.512; no empty
  segment). Mechanism (b), length, holds. Line at R.8.1, next test R.8.1.15.
- 2026-11-25. Session 15. Correction: shifted segments counted with true gear columns (C empty at
  h = 17; D max 0.827 at 19). R.8.1.15 settled without a test (covering vectors exist; R.8.1 = the
  phase vector of h^2 avoids C(h)). Margin d(h), exact for h in [17, 400]: 1..6, near |O|/3; rule
  rho <= d <= rho_free PROVED, d = rho_free or rho_free - 1 at 71 of 72 h; load-bearing closures set
  the margin. Line at R.8.1, next test R.8.1.17.
- 2026-11-25. Session 16. Margin on rows below h: d' = d at 69 of 71 h (19, 97 move up by one; 17 has no
  covering). Unstick protocol written (wall, shadow, ideas A, B, C). Run A1, the integer line: covering
  integers n <= 20,000 at 33 of 72 h, none from 271 to 397, their number falling with the band-open
  offsets; near h at 59, 97, 101. Refuted: 'none for h >= 150'. Line at R.8.1, next test R.8.1.18.
- 2026-11-25. Session 17. Shadow refined (owner): mixtures cover, the whole machine of one integer does
  not; the scan to h^2 set aside. Idea C run: overlap law OV PROVED (C9 in h mod k); the whole machine
  of h follows the product over rows on the first offsets (first striking rows, shares T = 1..4, first
  open index), all within 1.64 sd over h in [17, 2000]. Line at R.8.1, next test R.8.1.20.
- 2026-11-25. Session 18. Recorded: session 17 stands; R.8.1.20 set aside; the route note (two teeth).
  Two-tooth machine: X2, I2, C9-2, covering condition proved; no empty twin stretch to row 30,000. W_q:
  T(q) = 2 for every prime q in [29, 20,000]; W_q with T = 2 is the lander chain (g^2 + 10, g^2 + 12 prime,
  g <= q < g^2), holding to q = 19979^2. Offsets 10, 17 recur by I2; 2 as the first possible offset.
  Line R.9.1 opened.
- 2026-11-25. Session 19. Line moved to R.9.2 (S2); R.9.1 kept as a child. Law R2 PROVED (Bertrand): the
  window statement at q needs one of pi(q) - pi(sqrt q) - 1 twin stretches nonempty. Segment law C7-2
  PROVED: row h strikes in its stretch only products h m, at most pi(h'^2/h) - pi(h - 1); census to 30,000
  exact; the rows below h leave more open columns than that at every h but 11, 17. Next R.9.3.
- 2026-11-25. Session 20. Kernel: `TwinStretchR2.lean` (R2 `window_of_S2`, C7-2 `stretch_strike`) compiled
  alone with one thread, 167 s, standard axioms. R.9.3 at its smallest margins: all at h <= 71, mostly twin
  rows; B = 2 at twin rows PROVED; row 5 the main load-bearing striker. Refuted: 'all ten g = 2', 'level 1
  closes the most'. Line at R.9.3.
- 2026-11-25. Session 21. Kernel: `TwinChain.twins_unbounded` (S2 at the twin rows gives twins above every
  bound), 12 s, standard axioms. Mirror view of the twin rows: M1-M3 exact; law MR (mirror factor per row by
  n mod k) matches the mirror pairs in every class. Line at R.9.3.
- 2026-11-25. Session 22. Home-rich twin rows: the home rows leave exactly 4n prod(1 - 2/k); other rows at their
  usual rate. Primorial flip in two teeth: F1, F2 PROVED (0 mismatches); least centre t = 1 for every q in
  [211, 20,000]; law FL PROVED; five centres (s = 7..19) give a twin in every (q, q^2], q in [211, 223,092,870].
  New line R.9.4: one twin per s in the home period around (6 P_s)^2.
- 2026-11-25. Session 23. Kernel: `PrimorialFlip.lean` (F1, FL, chain over scales), standard axioms. Period
  strikers: zero-striker columns = twins; first striker by the product rule; twins' neighbours struck by
  the factor k/(k - 1). Phase across scales: c_k(s') = s'^2 c_k(s), no memory of strikes. Line at R.9.4.
- 2026-11-25. Session 24. Twins' neighbours: N1, N2 PROVED and exact; islands of the twin's column carry no weight
  (refuted prediction). Flip back on partial primorials: levels nest, periods disjoint; centre counts as
  predicted; level shares fall with the window; empty centres independent. Line at R.9.4.
- 2026-11-25. Session 25. SD (owner) PROVED and in the kernel (`SquareDifference.lean`, with F1): the only
  t-independent strikes besides the home pattern. Counts of sessions 22-24 corrected (SD columns removed).
  Level-5 empty centres (columns +-2): 96.5% empty; no repetition beyond the stripes. Line at R.9.4.
- 2026-11-26. Session 26. Correction: the classification of t-independent strikes is OPEN (R.9.4.1); SD and the
  home pattern stand. Stripe count nu_k(i) PROVED; weight orders the twins; the actual phase of a row at t = 1
  (c_k = 36 P_s^2) explains the s = 17 departure (row 19 strikes no nu = 4 column). Line at R.9.4.
- 2026-11-26. Session 27. Session 26 recorded as checked. Proof skeleton written (`work/R1/skeleton.md`). Unstick
  protocol, second round, on R.9.4: condition X written; Y1 (universal island) run and refuted at s = 7..19 (runs
  of 2..10 rows); next construction Y4, the levels of the centre. Line at R.9.4.
- 2026-11-26. Session 28. Y2, the band parabolas: parabola form PROVED (u = j(12P + j) - y^2, j = 0 SD); the record's
  78% reproduced at the centres (77-81%); columns only large j reach have no divisor near 6P. s = 19 run stopped for
  low memory. Line at R.9.4.
- 2026-11-26. Session 29. PB mod m PROVED (half the home-open classes per home row; (p + L)/2 classes of j per
  member); the sieve on j is flat against the twins at s = 17. Near-square law NS PROVED: above J1 (about 0.185 P)
  the family is the row field read along j (runs I_a). Residue rules RR, class weights CW. s = 17 run stopped for
  low memory. Line at R.9.4; next construction the small-j bundles.
- 2026-11-26. Session 30. Top rows as a part: dictionary threshold DT (a1 -> 4.6847 P), top-row law TR (built = factor
  pairs, 0 differences, s = 7..17), M6 and AB (no column on adjacent parabolas at s = 7..17); Lean file
  ParabolaBundles.lean (dictionary, NS, RR mod 4/8/3, TR). Line at R.9.4; next construction AB for every gap k.
- 2026-11-26. Session 31. Gap-k law PROVED (one column per (k, t), closed-form landing z*); the both-top columns
  built from (k, t) alone, 0 differences (283 at s = 17). Lower member next to an upper top strike: the ladder
  y^2 - M(k, j) with M column-independent, class rule mod 4, near side empty for j = 2 and j = 1, 5 (y = 0 mod 4);
  0 exceptions. Line at R.9.4; next construction S_j from the divisors of M(k, j).
- 2026-11-26. Session 32. Transpose law TL PROVED and checked (0 differences, per strike and per band); the band of
  (j, k) is the strike's own t for j >= J1; band position t/sqrt|M| = sqrt((y - y')/(y + y')), k <= 0.354 root of
  M + 2; the proposed recursion FALSE AS STATED; T is a factor-gap involution. Kernel TransposeBundles.lean
  (GK with the step bound, L1, L2, L3, corollary). Line at R.9.4; next construction the j < J1 bands.
- 2026-11-26. Session 33. Owner's correction recorded (struck side of sessions 30-32 not continued). Top-open
  columns built from TR alone, 0 differences against the factor pairs; flat in u. Candidate families F1..F5 not
  top-open at every s; F2 (below SD) closed by row 5 for every s; F1 avoids rows 5, 7. Line at R.9.4; next
  construction the SD-offset columns.
- 2026-11-26. Session 34. Parabola line parked (R.9.4 OPEN, SD-offset columns proposed). Line M opened: the map
  turn m of Q -> slice K_m(Q) of the window of y_m(Q) PROVED exact on open sets, least prime factors, placement and
  twins (0 exceptions, Q <= 400); C7-2 and TR carried; existence over the window and row identity not carried
  (smallest instances (5, 4) and (7, 4)). Next test: the cover of a window by its slices.
- 2026-11-26. Session 35. Line M: reach RE PROVED (windows reached by their rung's turns only from y^2/2 up);
  walk WK PROVED (0 exceptions, 79,799 turns); same-object statement SO PROVED (2272 pairs, 0 exceptions after a
  boundary fault in the absorption range was fixed); N3: SO not carried to the next turn unless Q = Q' mod 6P_y.
- 2026-11-26. Session 36. Turn-as-segment law and the dictionary with the primorial flip (SO = F1, tracked walks =
  centres, joining rows = rows (s, y*], R.9.4 = joining rows miss an opening); joining rows built from the walk
  phases, 0 differences; smallest struck carried opening (8, 5): 77 = 7 x 11. Kernel MapWalk.lean. Lines M, P
  meet at R.9.4.
- 2026-11-26. Session 37. Line M parked. Line V opened: objects exact (VX: the stretch's twins are the blind offsets
  in [1, L - 1]; the square column correction); dictionary to JR. Exact enumeration of squared vectors g = 5..29:
  universal blind class carries the real-shaped family through g = 17, lost at 19; at 29, 382 real-shaped vectors
  fail. Next construction: the 382 by roots.
- 2026-11-26. Session 38. Line V: failing vectors by roots (gear 5 in every minimal cover; no shared class at
  g = 29); lifts R_6 = 1423, 5717, 2117 (scan = CRT); no failing lift <= g'^2 at 17, 29, 37 (MEASURED). The real
  class is the lift R = g of S_g. Next construction: long blocked runs of {5..g} against square columns.
- 2026-11-26. Session 39. Line V parked. Unstick round 3 over the parabola line, line M and line V: one wall
  statement W at a square origin; per line the object, vectors, stop and new ideas (bitwise, transfer matrix,
  gap-word, linear algebra, walk as a path); shadow: the root's size inside the residue world; next construction
  SE at g = 29.
- 2026-11-26. Session 40. SE at g = 29 with the control: real separation depth 17, but 20.3% of passing vectors are at
  least as deep: counting effect. Next construction: the real low-prefix fiber indexed by integer roots.
- 2026-11-26. Session 41. Transfer automaton with capacity built (CA): for g <= 17 every state is capacity-safe from
  gear 7 (CA17); at g = 29 the real path is capacity-safe at 17 and no covering-path state is safe; at the real point
  the certificate is a survivor count of the low gears. Next: prefix-closure certificates.
- 2026-11-26. Session 42. Line V parked with CA, CA17 and the CRT-symmetry brick (skeleton.md section 5). Line Y:
  the twin machine over F_q[t] and the devices of its three proofs beside the machine; first device without an
  integer counterpart: Pellet's formula; next test PL (the parity law on the window of 11).
- 2026-11-27. Session 43. Line Y: PL0 proved; the digit form of Pellet tested (no object agrees with lambda on a
  window; B agrees at primes and on carry-free products); the obstruction named: carries. Next test: the carry
  vector rule.
- 2026-11-27. Session 44. Line Y: VF (r <= Omega) proved for b >= 3; hidden count h; the carry converse refuted (35,
  217); digit-read objects certify only compositeness. Next: the foreign factorisations.
- 2026-11-27. Session 45. Line Y's map finished: VF for b = 2; the two-sided requirement (S) + (P); the certificate
  CK through the index 6k (certified = twins on k = 2..47); the tower's requirement h = 0 at every level. Next test:
  fixed-witness certificates as a strike rule in k.
- 2026-11-27. Session 46. Line Y parked (owner's fixed-witness run recorded: 15 false columns to 6k < 10^4, first
  k = 63). Line U: the tally (75 cells, 34 run), the reading of each tool, and T1 (bitwise on the digits x the twin
  stretch): CI, CS; no bit reading separates primes from strikes on the rungs 5..13.
- 2026-11-27. Session 47. Line U parked. Owner's correction recorded: the brick is about a named origin. Line S:
  FW (the run against the window) put on the tree with its proof; it is E4 of line F. Cards collected; the
  owner's table reproduced to q = 29; the 58 record runs listed; JL (one-row step) proved and checked on whole
  histograms at seven steps. Open at LC(q). Next: the chains with pads.

- 2026-11-27, session 48 (`work/S/session48.md`). Corrections taken (JL part 3 by starting tooth; J(61) = 179,
  J(67) = 213 run values; pad statements to q = 29 only). Owner's runs A-D recorded; B (six record certificates,
  q = 43..67) and C (249 steps off the ladder) reproduced, 0 differences. Unstick round on LC. Test T, slide the
  comb: EL(q), E_q(a, n) <= F(q) + n for every lap n > q and every tooth distance a: 1086 combs, 0 exceptions,
  tightest 60 against 61; breaks at n = q and below. EL PROVED for q <= 13, OPEN for every q. Next test: the laps
  30..2 F(q) at q = 17, 19, 23.

- 2026-11-27, session 49 (`work/S/session49.md`). Owner's wording taken (approach, exception, hit). Owner's runs
  E-H recorded; run F checked (78 columns from the definition; laps 30 and 31 at the machine 29 with the comb
  routine), 0 differences. EL(q) FALSE AS STATED at q = 29 (lap 30); EL'(q) stated (laps that share no prime
  factor with a row). EL' by the number of hits: slice table at q = 5..29, 0 exceptions on admissible laps,
  slices 5 and up empty. EX1 (one-row exchange) and the lift PROVED. First slice that does not close: slice 1, at
  two adjacent gaps both longer than the lap. Test X: EXL holds at q = 5..23, FALSE AS STATED at q = 29 (loss 32
  at the pair 35, 20). Next test: the two-row exchange on the 985 long stretches.

- 2026-11-28, session 50 (`work/S/session50.md`). Owner's corrections taken (the lift and EX1 are the deletion
  ladder D02.b.7, not new; the one-row prediction of session 49 is FALSE AS STATED). Owner's runs I-O recorded;
  J, K, N checked, 0 differences. Unstick round at the brick: table of every approach, three ideas. Array
  F_k(q) to depth 12. Test: EL' on every two-class machine on the rows 5..q is FALSE AS STATED (119 of 4,554,
  first at q = 11, one row off the twin distance): the tooth distance is a third hypothesis of EL'. The brick
  holds on all 4,554 machines (largest hole 4 or 5 under the least admissible lap). Next test: BRICK* at 19
  (every machine) and at 23 (550 extensions).

- 2026-11-28, session 51 (`work/S/session51.md`). Line S moves to the count of runs. The count form of FW put on
  the tree (N(L), hazard, the open lemma, the gear recursion, G(q)). Owner's runs A-E recorded; A, B, D, E
  checked, 0 differences. PROVED: D (product inequality with no shared phase), E (rows above 3L + 1), PH0, the
  need identity, the recursion R1, the variance bound Var X <= q (C_q - d^2). First lap by the second moment:
  holds at 7,867 and from 7,993 to 10^7 by the exact variance, above 10^7 by the bound; 995 primes 31..7,963
  left. Test, the next column row by row at q = 7..23: RS and CH FALSE AS STATED (first at 5..13, L = 7, row 7;
  28 of 526 cells, all at rows p <= L); jointly 0 exceptions. The build stops at step 3, G(q) for a >= 1: the
  rows p <= 3L + 1 jointly. Refuted predictions: q_0 in 8,000..20,000 (7,993); RS without exception at L <= 7;
  CH exceptions only at long lengths. Next test: the rows that are needed.

- 2026-11-28, session 52 (`work/S/session52.md`). One prime first, then the pair. Kernel `OnePrimeWalk.lean`
  re-created and compiled alone (standard axioms). The one-prime reading of the mechanisms recorded and
  checked. Owner's runs B1-B5 checked: 0 differences in B1 (but the prime 50,891), B2, B3, B5; M1 "at every L"
  FALSE AS STATED in two teeth (5, 7, 11, L = 77). PROVED: C0 (the lemma gives FW at every q), C1 in one tooth
  (closed form), C2 (closure of GF; GF at L <= 46 and L <= 10 for every q), C3 (the identity with a shared
  phase; GF from IND). Test on C3: one tooth D3 <= 0 at every cell; two teeth positive only at 5 + 7 (IND FALSE
  AS STATED there). The lift of C1 stops at the combs of two or more rows; one tooth stops at C4, the count of
  the other openings around a pair 2r apart (PAIR(z), 0 < z < 1). Refuted predictions: M1 none above zero
  anywhere; D3 > 0 at 1 to 40 per cent of the cells in two teeth. Next test: the classes given the count.

- 2026-11-28, session 53 (`work/S/session53.md`). Owner's runs A1-A7 checked in integers, 0 differences (OS, SB,
  the identities, the recursions of T; the count-by-count form and PAIR(z) FALSE AS STATED). PROVED: B1 (the
  identities; OS gives TS gives GF; SB gives the exponential form; which q each gives FW), B2 (OS through an
  easy row, an independent row, one period; OS at L <= 58 one tooth, L <= 10 two teeth, for every q), B3 (the
  recursion through any row). The build stops at B4: nu_(k+1), the windows with k + 1 openings holding a pair
  2r apart (UB). Test: T' >= 0 and UB at 2,392 cells, top rows 7..23. Refuted predictions: the shared term
  negative at more than half the cells; the least ratio at the least count; UB at most 0.8 (0.8025). Next
  test: the windows at the least count.

- 2026-11-28, session 54 (`work/S/session54.md`), one tooth. Owner's runs A1-A6 checked, 0 differences. PROVED:
  theorem A (aligned classes; G_q(z) >= G_y(z^(d_q/d_y))), the gate in closed form, the step of rho as the band
  factor, lemma K with theorems F and Z (the count of all-struck windows below the top rows), the chain as a
  frame with (I3) and the chain identity of the step law, the recursion of D (easy row, independent row,
  period, any row), NC at every L <= 57 for every q. FALSE AS STATED as laws for every q: the lemma and the
  step law at every L (ln q in 231..501 at L = 1,000,000,001); GF, the convex order, TS, OS (q = 7,559 at
  L = W); SB (q = 8,017); IND for every case and tilt; the chain at every length. Test: the gate on the chain
  at top 49,999, L = W and L*: 0 of 13,171,277 cells broken at each, least margin 2,910.87. Refuted
  predictions: the owner's gap above 0.1 (0.0800 at the row 3); the one-tooth band numbers differing from the
  card's (equal within 0.02); the least machine by its one-sided home window between 1,500 and 2,700 (1,447);
  the count above the mean between 550 and 900 (467, 457); the least q by a centred window in the binomial
  form above 8,000 (7,559); the audit range (from r = 3,617); the least ln q of Z between 80 and 160 (184).
  Next test: the gate on the lengths L >= q.

- 2026-11-28, session 55 (`work/S/session55.md`), one tooth, the cut share. Owner's runs A1-A4 checked, 0
  differences. PROVED: the closed forms of B1 (which class exceeds which statement); Proposition R (no class
  with L <= y^2 exceeds GF(7/8), EXP(7/8), LEM(7/8)); GF(kappa), LEM(kappa), NC(kappa), EXP(kappa) FALSE AS STATED
  for every kappa >= 0.895 and every kappa above e^gamma/2 with its threshold; the row step with a cut share and
  the bound of E SH in the first shared range and for every row. Tests: T1 0 broken cells at every length
  from q/100 to L*(q), tops to 10,000,019; T2 0 cells broken at 7/8 on the grid to 10^9, nearest rho 0.924.
  Refuted predictions: y0 between 300 and 3,000 (293); the least rho on the one-sided window (centred); GF and
  EXP thresholds 0.946, 0.947 (0.9416, 0.9421); DK(7/8) and NC at a tilt with 7/8 without exception; the product
  of kappa'/kappa above 0.98 at z >= 1/2 (0.950); the margin per L d_q at least 0.2 (0.1001). The build stops at
  the rows with 4r < L. Next test: the multi-strike term at a tilt.

- 2026-11-28, session 56 (`work/S/session56.md`), one tooth, band classes. Owner's runs A1-A4 checked, 0
  differences. PROVED: theorem A for any set of rows in phase; the identity of the fixed columns of a band;
  the two-term bound with partial summation; theorem Z with a band; theorem B (every kappa > 0 exceeded at a
  free length and at L*(q) for GF and EXP, at lengths below q for LEM and NC); the conditional step with shared
  phases. FALSE AS STATED: GF(7/8), EXP(7/8) at L*(q) for every machine with 33 <= ln q <= 200; LEM(7/8) at
  120 <= ln q <= 121; the chain cells at L*(q) from ln q = 425. MEASURED: exact covering of band classes at
  L >= q at most 0.0931 of the independent covering on 2..13 to 2..19. Refuted prediction: the chain cells
  about ln q = 1,000 at the row q^0.97 (425). Line S stands at the lemma at z = 0 on L >= q. Next test: the
  covering deficit on 2..13 to 2..23.

- 2026-11-28, session 57 (`work/S/session57.md`). Part 1 one tooth: the covering deficit (527 cells, every band
  class obeys the lemma, the shared-class part carries most); the long runs (aligned runs at the gaps 2 p';
  the longest run of 2..23 is not aligned). Part 2 two teeth: PROVED theorem A2_R, lemma K2, theorem Z2, the
  band identity, theorem B in two teeth; FALSE AS STATED for every q: the twin lemma at every L (every machine
  with 59.5 <= ln q <= 93.5, L = 10^9 + 1), the step law, B, GF of session 52, OS at every L. Refuted
  predictions: the rows used up carry most of the deficit; the longest run of 2..23 aligned; the twin instance
  from ln q >= 70 (59); twin band rho at most 0.5 (0.551). The twin line stands at FW(q) = N(W(q)) <= P (1 - d)^W.
  Next test: the twin covering at L from q to W on 5..19 to 5..29.

- 2026-11-29, session 58 (`work/S/session58.md`), kernel session. PROVED in the kernel, 147 theorems in nine
  files `proofs/LineSK1Machine` .. `LineSK7EasyRow`, each compiled alone with one thread, standard axioms only:
  the machine and its period, A_R and A2_R, D, lemma K and K2 with tails, theorems F, Z, Z_B, Z2 with instance
  forms, the step B6, the band identity, (I1), (I2), (I3), C0 for q >= 101 (conditional on Rosserâ€“Schoenfeld),
  C2, C3, the easy-row recursions of T and D. Findings: lemma K's left side in union form by induction on rows;
  p coprime to 6 for the twin share; A_R at every z > 0; the recursions count by count. Ledger in section 4.
  Next: the written sign steps in Lean; the open node stays the twin covering on 5..19 to 5..29.

- 2026-11-29, session 59 (`work/S/session59.md`). PROVED in the kernel, 100 more theorems in six files
  `proofs/LineSK8Signs` .. `LineSK13Check` (247 in all, standard axioms only): the sign steps (OS and DK through
  an easy row, OS gives SB and TS, TS gives GF, SB gives the exponential form), the generating forms of the
  independent row and of one period, D1, PH0, the need identity, E, R1, M1 and PAIR(1) on the pair sums, the
  recursions of T and D through any row, the gate closed forms, Proposition R with the prime-count bounds as
  hypotheses, the chain frame, the two-term bound, the four-case count, OS on 2..5 and 2..7 by kernel
  evaluation. MEASURED: the twin covering on 5..19 to 5..29 below the independent one at 51 of 51 cells, carried
  by the rows used up; every class below the twin lemma and empty before W. FALSE AS STATED: mu_i >= delta at
  every column. Ledger in section 4 (kernel / kernel with hypotheses / written / computed). Next: the
  coefficient forms; the per-column parts and the R1 peel of the class covering.

- 2026-11-29, session 60 (`work/S/session60.md`). PROVED in the kernel, 62 more theorems in five files
  `proofs/LineSK14Link` .. `LineSK18PairSum` (309 in all, standard axioms only): the link of the integer check
  (OS on 2..5 and 2..7 on the machine), the class reduction F3 in two teeth, GF of the row 5 alone at every L
  and z >= 0, the coefficient forms of one period and of independent strikes (OS and DK), E in run form with the
  exact bound p > 3L + 1, E C(X, 2) = sum (L - j) P(0, j open). With F3 and the row 5 the twin lemma at L reduces
  in the kernel to D_f <= 0 on the five classes of the row 5. MEASURED (every class of y = 5, 7 on 5..19 to
  5..29): D_f <= 0 at every L; GF of the rows 5, 7 at the tilts; R_i + U_i <= 0 at 1,536 columns. FALSE AS
  STATED: SFp_i <= -U_i; an R1 peel order with every row term >= 0. Ledger in section 4. Next: the column chain
  and R_i + U_i <= 0 in Lean; the shared-class part summed over the run on the classes of the row 5.

- 2026-11-29, session 61 (`work/S/session61.md`). PROVED in the kernel, 44 more theorems in five files
  `proofs/LineSK19Compose` .. `LineSK23DeltaRho` (353 in all, standard axioms only): the twin lemma at L from
  D_f <= 0 at the five classes of the row 5; below one start the lemma is every class empty and a class with a
  start left has D_f > 0 (G1, both directions; at W with the Rosser and Schoenfeld bounds as hypotheses);
  R_i + U_i <= 0 at every column of every class (the Harris step); the rows above 3L + 1 cover at most
  independently; N(L) even; Delta_2 in closed form; the step of rho. MEASURED: the prefix slack of every class of
  y = 5, 7 on 5..19 to 5..29, its drops covered by the gains of the columns linked by a class or a phase (T1h, 0
  exceptions at y = 5). FALSE AS STATED: the drops covered by the shared residue classes alone (T1, T2, T3); T1h
  at y = 7 on 5..19, 5..23. Ledger in section 4. Next: T3h row by row on the classes of the row 5; C1 in two
  teeth.

- 2026-11-29, session 62 (`work/S/session62.md`). MEASURED: T3h on the five classes of the row 5, 5..19 to
  5..29, 57 drops, 0 exceptions, every payment a phase link (the row 7 at distance 5 for 54 drops, the rows 11
  and 13 at distance 4 for the other 3). PROVED in the kernel (`proofs/LineSK24Link`, 7 theorems, 360 in all): a
  drop needs a link; a forward plan gives the prefix bound; the factor 2 of N(L) even (FW needs the lemma at one
  L with P (1 - d)^L < 2). FALSE AS STATED: T3h for every machine (session 57 machines, L = 10^9 + 1). Ledger in
  section 6. Next: T3h-W at L >= q on a machine family with a negative prefix; C1 in two teeth.

- 2026-11-29, session 63 (`work/S/session63.md`). PROVED in the kernel (`proofs/LineSK25Order`, 4 theorems, 364
  in all): the class covering does not depend on the order of the chain (H1, first part). MEASURED on a test
  family of row sets {5} âˆª F with negative left-to-right prefixes (all need the row 7, link distance 2): an
  order with every prefix >= 0 exists exactly where the window is >= 0, the greedy order finds it, T3h holds in
  it (176 of 176). FALSE AS STATED: every fixed order rule; T3h-W as T3h for some order (48 cells). H2 held on a
  weak test. Ledger in section 6. Next: T3h in the greedy order on 5..19 to 5..29, L >= q; H2 on a family reaching
  L >= max F; C1 in two teeth.

- 2026-11-29, session 64 (`work/S/session64.md`). PROVED in the kernel (`proofs/LineSK26Real`, 5 theorems, 369
  in all): two strikes per phase at L >= p; no rows above 3L + 1 at L >= q; the split of the C1 comb sum by the
  rows above L. C1 in two teeth: every grouping fixed in L FALSE AS STATED (rows 5, 7 at L = 5 and 7, exact); the
  split by the part of g on the rows above L gives two groups, H_1 (the machine of the rows <= L at the length
  L) and H_rest, both <= 0 MEASURED on every L <= 250, every prime q in [L, 3L + 1] (10,812 cells); OPEN for
  every L. The written proof at L >= q: steps 1 to 6 kernel; step 7, Lambda(L) <= G(L), OPEN, MEASURED on
  5..19 to 5..29 with 0 exceptions; every class empty from L = 25, 34, 43. Next: step 7 in two halves; C1,
  the group H_rest.

- 2026-11-30, session 65 (`work/S/session65.md`). Gate: the longest struck run of 5..29 is 42 by the Chinese
  remainder construction of the open columns. PROVED in the kernel (`proofs/LineSK27Death`, 20 theorems, 389 in
  all): U1, the loss at a linked column; the death move; the rigidity of a phase in two teeth. The death law:
  a class survives c iff some alive tuple has a free row on c, without a pin, or pinned in one class with c in
  the neighbour phase's other class. MEASURED: every alive tuple at the death rigid on 5..23, 5..29. FALSE AS
  STATED: D3 (two strikes on E), D5 (last strike within p). Next: the rigid point; R(q) <= L2(q) - 1 through
  rigid tuples.

- 2026-11-30, session 66 (`work/S/session66.md`). PROVED in the kernel (`proofs/LineSK28Rigid`, 21 theorems, 410
  in all): the death law over tuples (`death_iff`, `death_iff_pins`); pins and alive persist; in two teeth the
  pins fix the phase and the run (`twin_hit_pins`, `rigid_phase_unique`, `rigid_isolated`, `rigid_run`); U1 with
  no hypothesis beyond the rows (`union_twin_old`). MEASURED: rigidity 2 to 7 columns before c*; pins 83 to 92
  per cent of E. FALSE AS STATED: R1 (rigid by q), R3 (placement in first-pin order; holds at the pin steps,
  written), move components of 5..19 as products. Next: run ends of tuples rigid at r against r + q.

- 2026-11-30, session 67 (`work/S/session67.md`), side line. PROVED in the kernel (`proofs/MirrorLegs`, 26
  theorems): the mirror walk on both legs with one set of rules (`leg_walk`), the landing as a prime of the leg
  in the window, one leg by Bertrand, both legs for q < 788537; the pair shift (`shift_law`); the twin column
  in d_L (`twin_cell_iff`); row 5 next to every twin. FALSE AS STATED: the shift n - h_p; equal stops, a stop
  on each leg, alternation between twins; one row per blocked cell. OPEN: (e) for every q on both legs. Next:
  q^2 + q + 1 with a prime factor above q.

- 2026-11-30, session 68 (`work/S/session68.md`). MEASURED on every tuple of 5..19, 5..23, 5..29: a tuple rigid at
  r ends its run before r + q (e - r0 at most 2, 5, 7; 91 tuples, 0 exceptions). PROVED in the kernel
  (`proofs/LineSK29Move`, 9 theorems): the one-class move, the placement law at the pin steps, 2m pins, runs end
  by the death; (e) of the mirror walk under `LegsLand` (KH). OPEN: e - r < q for every q. Next: the copies of E_r0
  after r0; 5..31 by pin covers.

- 2026-11-30, session 69 (`work/S/session69.md`). FALSE AS STATED: T1 "A <= D" (5..23, class 2, (4, 8, 10, 3, 2,
  5)). MEASURED: T2 "A <= R2", 0 exceptions in 91, no map. PROVED: a non-rigid tuple's one-class neighbour ends at
  or after its end; in the kernel (`proofs/LineSK30Window`, 3 theorems) `rigid_window`, `death_row_pinned`,
  `twin_phase_on`. Next: the one-class move graph on the tuples with e >= c* - 2.

- 2026-11-30, session 70 (`work/S/session70.md`). PROVED in the kernel (`proofs/LineSK31Peak`, 7 theorems):
  N1, the peak law, m <= |E| at a peak, every run end below some peak end (KH), c* the largest peak end. MEASURED:
  every peak of 5..19, 5..23, 5..29; least peaks are exact partitions at f_{m+1}. FALSE AS STATED: P1, M1, P4.
  Correction: c* - 1 is fixed on 5..29 in classes 0, 1 (struck by row 13 alone). Next: the descent of the peaks.

- 2026-11-30, session 71 (`work/S/session71.md`). PROVED in the kernel (`proofs/LineSK32PeakIff`, 9 theorems):
  `peak_iff`, `both_pinned_passes`, `cstar_pinned` (KH), `peak_local_max`, `no_descent`. FALSE AS STATED: D1 (no
  peak has a one-row descent to a peak), D2, Q1. MEASURED: the top peaks are near partitions. Next: two-row
  neighbours of the peaks.

- 2026-11-30, session 72 (`work/S/session72.md`). A written attempt at e <= L2(q) for every q. PROVED in the
  kernel (`proofs/LineSK33Budget`, 6 theorems): F1, the strike identity. Step 3 (the overlap bound) OPEN = FW
  restated (ROOT). Next: a row above sqrt(N) on the open set of the rows below.

- 2026-12-05, session 73 (`work/S/session73.md`). PROVED in the kernel (`proofs/LineSK34Legs`, 19 theorems): the
  pair walk of the two legs (swap, equal steps at the mirror, palindrome, alignment inside, steps at n*). FALSE AS
  STATED: (ii), (ii'). T3 at q = 29 by count. Next: (J) at q = 31.

- 2026-12-05, session 74 (`work/S/session74.md`). PROVED in the kernel (`proofs/LineSK35Descent`, 5 theorems): the
  window zone and the descent. Written: C(q), the descent to z_min(q) about 1.5 sqrt q, the origin form of tuples,
  the height lemma. FW(31) by count and search. FALSE AS STATED: the distance ordering, the pairwise (J). Next: (K).

- 2026-12-05, session 75 (`work/S/session75.md`). PROVED in the kernel (`proofs/LineSK36Life`, 8 theorems): the
  life of one alignment (B1, B5, B6, unblockable, root_iff_twin). Written: the symmetry group n -> +-n + jP; the B2
  carry never reaches its root. The window-free statement is the twin question; it stops at the carry. Next: a third
  kind of control; (K).

- 2026-12-05, session 76 (`work/S/session76.md`). PROVED in the kernel (`proofs/LineSK37Curve`, 13 theorems): the T
  step, the orbit coprimality, the linear family. Written: the row rules of the curves for every row, the fixed mean
  2, the silent-share bound 1 - 1/d, the orbit in the u-coordinate. FALSE AS STATED: the T carry reaches its root at
  every column (t = 1, row 53). Stands at (C_k). Next: u-coordinate at j = 1; (K).

- 2026-12-05, session 77 (`work/S/session77.md`). PROVED in the kernel (`proofs/LineSK38Cubic`, 8 theorems): E1 to
  E4. Written: two controls (group, square class), the quadratic-layer count, the global unit eta_t, abelian versus
  non-abelian layers, the unit family. Stands at step 4 (no-row-left columns above every bound, OPEN). Next: the cube
  layer on L(t); (K).

- 2026-12-05, session 78 (`work/S/session78.md`). PROVED in the kernel (`proofs/LineSK39CubeLayer`, 4 theorems): G1,
  G2. Written: G3 (cubic character of C(-27(9t^2 - 4))), the layer table (binary forms read n = 3, 4 only). FALSE AS
  STATED: the sqrt(|D|/3) reduced-form remark (t = 6, p = 53). Stands at step 5. Next: the 4th-power layer; (K).

- 2026-12-05, session 79 (`work/S/session79.md`). PROVED in the kernel (`proofs/LineSK40FourthLayer`, 4 theorems): H1
  for every power of 2, H2 identities. Written: H3 (cyclic quartic over Q(sqrt(4 - x^2)), conductor 2^c <= 16),
  the joint rule and shares 55/288, 5/24. Stands at step 5. Next: the 2-adic conductor, the 8th-power layer; (K).

- 2026-12-05, session 80 (`work/S/session80.md`). PROVED in the kernel (`proofs/LineSK41Crossing`, 5 theorems):
  Pocklington row lemma, prime_of_large_factors, J1 sizes. Written: J2, J3, the certificate control, closed-form tests
  on the power-of-2 families, the crossing on the tower. Next: released step 2; then (K).

- 2026-12-05, session 81 (`work/S/session81.md`). PROVED in the kernel (`proofs/LineSK42EighthLayer`, 7 theorems).
  Written: exact 2-adic conductor table, the 8th-power layer and its field, no quadratic field reads it, 2-part rule
  at every level and shares. Next: released step 3, (K) at q = 31.

- 2026-12-05, session 82 (`work/S/session82.md`). PROVED in the kernel (`proofs/LineSK43LocalSlack`, 4 theorems).
  (K) at q = 31: least sets are pairs; (11, 13) carries T3 at every phasing with delta >= 0. FALSE AS STATED: session
  74's three-row reading. Stands at (K_q, g) (OPEN). Next: (K_q, 2) at q = 37, 41.

- 2026-12-05, session 83 (`work/S/session83.md`). PROVED in the kernel (`proofs/LineSK44OddLayers`, 6 theorems). Size
  of (K_q, g): fixed g refuted for large q at the cut floor(sqrt N); the cut-moved form OPEN. The odd layers
  classified (CM fields F_n, no binary reading for phi(n) > 2); shares match the owner's D. Next: the deciding prime;
  the cut-moved (K).

- 2026-12-05, session 84 (`work/S/session84.md`). PROVED in the kernel (`proofs/LineSK45Cut`, 4 theorems). The cut
  moved: monotone D, the count identity, the converging target (Z_theta), OPEN. The least deciding prime is <= m/18,
  with equality on the m = 18l rows; t = 234 = T(9) explained. Next: (Z2), (Z1).

- 2026-12-05, session 85 (`work/S/session85.md`). PROVED in the kernel (`proofs/LineSK46Sign`, 8 theorems). The sign
  of a column on line S:
  - the flip, the carry, and the comb signs;
  - the kinds T/S1/S2 and the identity 2T = |U| + sum sigma - 2 S2;
  - the recursion on determinant-12 pair machines.
  The strike-rule reading of the F3 bias is refuted at q = 53. Next: the margin on U.

- 2026-12-05, session 86 (`work/S/session86.md`). PROVED in the kernel (`proofs/LineSK47Carry`, 8 theorems): the
  carry above the cut onto the comb of the gap-2p machine; one tooth and two teeth; the margin 2T/|U|. The comb is
  atypical at the power cut. Session 85 corrected: the twin deficit is the strike rule (factor 0.88), the sign deficit
  is not. Next: matched classes.

- 2026-12-05, session 87 (`work/S/session87.md`). PROVED in the kernel (`proofs/LineSK48Mirror`, 14 theorems): the
  mirror family on one leg (one tooth iff r | t), the carry as a mirror move for every s, the row's replay from its
  own column, the primitive decomposition, the ladder. Two own wordings refuted and corrected. The statement left,
  OPEN: the turn-conjugate t -> 2 - t of a single-row mirror is again single-row. Next: the turn-conjugate for one
  row.

- 2026-12-06, session 88 (`work/S/session88.md`). PROVED in the kernel (`proofs/LineSK49Turn`, 28 theorems): where
  the turn puts another row's own column in a replay; the strike rule on the turn partner; the replay read through the
  turn is the mirror with index 1/r* (iota(v) for every multiplier); the link line of two replays and the CRT halves
  of D; the map form of the split across the cut. Candidate (a) refuted over all t and corrected. The statement left,
  OPEN: a row above every q whose tooth 0 lies on no link line from below. Next: the set T(r') of one replay.

- 2026-12-06, session 89 (`work/S/session89.md`). PROVED in the kernel (`proofs/LineSK50Walk`, 19 theorems): the
  arrow graph of the turn (every row has an arrow, arrows go down except the lower twin's, walks end on twin pairs,
  minimal closed sets are the twin pairs); one step as the turn on home's carry orbit and an inverse carry; the
  reverse step above a closed set. No FALSE AS STATED. The statement left, OPEN: a single row u above every Q with
  2 - u a single row. Next: the carry on a turn pair of home's orbit.

- 2026-12-06, session 90 (`work/S/session90.md`). PROVED in the kernel (`proofs/LineSK51Up`, 6 theorems): the
  carry, product, square and level steps on turn pairs with their named and unnamed blockers; maps naming a smaller
  pair's row never yield twin pairs; the square and level steps are the two halves of T(12n). FALSE AS STATED: a
  progression of carries keeping off a row on neither u nor the modulus (u = 1, M = 6, r = 5); every blocker of a
  level image of a twin pair walking back to it (column 2, 19 on 1691). The statement left, OPEN: a witness from the
  column for a twin base pair. Next: the root classes of one row on the level step against its arrow rows.

- 2026-12-06, session 91 (`work/S/session91.md`). PROVED in the kernel (`proofs/LineSK52Climb`, 8 theorems): the
  step-one law (base rows as arrows of image rows at fixed teeth), own columns of level-k rows on multiples of 3^k.
  Written: the root orbits, the order law for orbit membership. FALSE AS STATED: a climb at level 1 from every twin
  pair (column 23); a climb at level <= 2 (column 87). Column 87 at level 3: no climb within trial bounds 10^9 and
  10^7. The statement left, OPEN: the climb statement C in order form. Next: the classes a twin member serves at
  length 0.

- 2026-12-06, session 92 (`work/S/session92.md`). PROVED in the kernel (`proofs/LineSK53Stuck`, 11 theorems): every
  row of a walk to a twin pair above L lies above R; a climb from a level row exists iff its H-tree is not stopped
  only at stuck rows; R is stuck; level-k rows are at least 2 * 3^(k+1) - 1. Written: stuck rows are the rows whose
  turned own column lies in K_L; for level rows, in the columns of G(L, k). FALSE AS STATED: stuckness decided by
  the class mod 2 * 3^(k+1) (1459, 1801). Next: G(L, k) as k grows.

- 2026-12-06, session 93 (`work/S/session93.md`). PROVED in the kernel (`proofs/LineSK54Tooth`, 12 theorems): level
  values stay divisible by 6 and every level number's arrows are its partner's rows; the partner tooth law; class
  inheritance along a sole arrow; the cube lift and the exact 3-adic column of (-5)^(3^k). Written: G(L, k) is a
  lattice of index 3^k nested by index 3; the turn's fixed point on level rows' arrow words. Measured: F1 and F2
  reproduce; depth-1 stuck rows 81 through a sole H-arrow, 9 through a split, 0 through a prime level number or a
  partner tooth; all 35 deeper ones through sole arrows. FALSE AS STATED: index-3 step per prime (53). Next: the
  composed sole-arrow map.

- 2026-12-06, session 94 (`work/S/session94.md`). PROVED in the kernel (`proofs/LineSK55Mirror`, 14 theorems): 3-depth
  of columns under the turn and the carry, the split law, the level pair at depth v3(n) + k, the sole step in v3,
  the landing mirror. Measured: F1 to F5 reproduce (F3, F4 up to ties); 26 of 27 repeated keys hold both twin and
  stuck ends. FALSE AS STATED: the cofactor word fixes the end (word (-5)). Next: the mirror start columns of the
  landings.

- 2026-12-06, session 95 (`work/S/session95.md`). PROVED in the kernel (`proofs/LineSK56Align`, 19 theorems): the
  word end map and its composition, the word-level landing mirror, the mirror start shift, |C| < |S|, the two-word
  line, the depth-0 alignment law (partner q | N' iff q | t). Measured: F1 to F4 reproduce exactly; the same-word
  mirror start holds a prime in 23 of 147 walks and a level row in 0; all 7 aligned pairs are the level pair itself;
  the two legs meet only below a prime level number (77 of 77 bases, 101 entries at depth 1, all tooth 0). Next: the
  depth-(1, 0) alignment law.

- 2026-12-06, session 96 (`work/S/session96.md`). PROVED in the kernel (`proofs/LineSK57Size`, 13 theorems): the word
  constant E and p* = E - g S q; the alignment congruence q | N' iff q | 2 - E (1 - 6t) at every depth (and the
  N' form); the empty word gives q | t; E (1 - 6t) = 2 forces t = 0, and with no letter 0 the empty word; the size
  law (|q| - 2)(|q| - 7) <= 7|N|. FALSE AS STATED: E = 2 forces the empty word (instance [k, 0]). Measured: on 494
  walk prefixes, 0 exceptions; 57 aligned prefixes, all empty-word and t = 0; landings add only q's primality.
  Instance of the congruence at (107, 109): level classes of n start at 40025 (n <= 18 needed). Next: the order law
  of the level rows.

- 2026-12-06, session 97 (`work/S/session97.md`). PROVED in the kernel (`proofs/LineSK58Order`, 23 theorems):
  the Dickson identity T_k(X) = V_(3^k), the Lucas bridge V_m = 2 iff u^m = 1, the order law (q | N_k iff
  ord(u) = 2 * 3^(k+1), q | N'_k iff ord(u) = 3^(k+1)), the classification over all levels, one level per prime,
  the cross arrow law (an arrow p -> r ends on the other leg iff r | t). FALSE AS STATED: a depth >= 1 end is never a
  level row (25 of 147 are, all cross-leg level-1 rows). Measured: order law 0 exceptions on 136,280 triples;
  205 of 314 twin bases have a twin level row at some level below 200,000, 79 only at levels >= 2. Next: the tooth
  tree of a prime r.
- 2026-12-07, session 98 (`work/S/session98.md`). PROVED in the kernel (`proofs/LineSK59Pair`, 23 theorems;
  LineSAxioms 764 in 62 files, 0 sorryAx): the odd symmetry and side swap, the layer map, the depth bound
  3^(k+1) | r -+ 1 through the r-th power map, the gate column law for every prime gate, the fibre identity, the twin
  pair's equal depth and arrow 2-cycle, the pair form (one integer F_k(n, m) or G_k(n, m) read by both members, sides
  swapped), F_k(-n, m) = -G_k(n, m), the level-1 triangle. Measured: the tree laws on 428 primes, 0 exceptions; the
  pair form in 1,155,200 cases, 0 exceptions; the Moebius 3-cycle on layer 2 at 142 of 142 primes, on layer 3 at 0
  of 47; one both-leg hold above the base on 314 twin bases (the level pair of base 1). No prediction refuted.
  Next: the level-1 triangle on the level pair.
- 2026-12-08, session 99 (`work/S/session99.md`). PROVED in the kernel (`proofs/LineSK60Transfer`, 22 theorems;
  LineSAxioms 786 in 63 files, 0 sorryAx): C_a C_b = C_ab, C_a commutes with the level walk and fixes +-1, the
  transfer law (level rows of n are level rows of C_a(6n)/6), C_a undone on tree classes, the tower form of the
  triangle at every level, the layer shift by an offset, every tree class C_b of one spine. FALSE AS STATED: the bare
  converse of the transfer (base 1, q = 127, a = 7). Measured: every hold of a twin pair on a twin base is a split of
  the level pair's column (an identity, K55); holds on tied columns only at base 1 (pair 33); both-leg holds below the base
  63 (any form) and 28 (C1 form). Next: the aligned mirror split on the composite gear (6M)^2 - 1.
- 2026-12-08, session 100 (`work/S/session100.md`). PROVED in the kernel (`proofs/LineSK61Sign`, 16 theorems;
  LineSAxioms 802 in 64 files, 0 sorryAx): above R, gate iff u^(2 * 3^e) = 1; u^q = u iff X^2 - 4 is a square mod q;
  at every prime level row X^2 - 4 is a square iff q = 1 mod 3 (lower member torus, upper member split); the cyclic
  D-th power lemma; D = 1 decided by the sign; the zero class blocks every prime dividing n. Measured: 0 exceptions;
  at the 144 bases without a hold the power test passes at none of the 94,889 members whose sign passes. Correction:
  session 99's split law is an identity. Next: the power test as a transfer against the tied bases.
- 2026-12-08, session 101 (`work/S/session101.md`). PROVED in the kernel (`proofs/LineSK62Hand`, 17 theorems;
  LineSAxioms 819 in 65 files, 0 sorryAx): the hand-down along an arrow. A row with split -N_k = p* (1 - 6t) hands
  its mirror slot the trace 12t - 1, which carries every level of the base at every prime of the slot; the mirror
  slot times the cofactor is the other leg displaced by 12t. The power test at a member of another pair is a power
  test on the cofactor column. Checks: 459 arrows, 0 exceptions. FALSE AS STATED: hits under 5% (88 of 459; 69 are
  t = 0, where the slot is the other leg). Next: the offset 12t as an object.
- 2026-12-08, session 102 (`work/S/session102.md`). PROVED in the kernel (`proofs/LineSK63Word`, 12 theorems;
  LineSAxioms 831 in 66 files, 0 sorryAx): a whole walk is one trace Z_w = 1 - wE(1 - 6t) and one offset
  2 - wE(1 - 6t) on the level pair; words compose as affine mirror maps; two-cycle detours leave the offset unchanged;
  offset 0 only at t = 0 with a word reducing to empty (the level pair a twin pair). Every gate is a row, so walks add
  readings, not gates. Checks: 1321 tests, 0 exceptions. FALSE AS STATED: offset-0 words return to the start. Next:
  exact alignment of the transfers.
- 2026-12-08, session 103 (`work/S/session103.md`). PROVED in the kernel (`proofs/LineSK64Meet`, 16 theorems;
  LineSAxioms 847 in 67 files, 0 sorryAx): the mirror alignment of the two legs as rows is the tooth law
  (1 + 6y)(1 - 6y) | m_k - y, with the word dropping out, cross cofactors and a size law; a same-word mirrored pair is
  the center walk to the origin plus a displacement, its end members swap with the last rows; the bridge: each leg is
  the other's mirror slot, so a prime leg's tree contains the other leg's tree. Checks: tooth law 358 columns,
  0 exceptions; 21 mirrored pairs, all on twin columns; two-leg meets above R 17 of 55, all through a prime leg.
  FALSE AS STATED: one leg above R at >= 45/55 (39), meets <= 5/55 (17), same-word pairs above R 0 (12 detours).
  Correction: sessions 101-102 worked a narrowed open statement. Next: the bridge across levels.
- 2026-12-09, session 104 (`work/S/session104.md`). PROVED in the kernel (`proofs/LineSK65Cross`, 24 theorems;
  LineSAxioms 871 in 68 files, 0 sorryAx): a row of level k divides Y_K + 2 (or Y_K - 2) at every later level, the
  fixed points of T holding it; the cross-level arrow is one linear congruence on the cofactor column (4t = 1 crossed,
  12t = -1 same side); the whole legs never step to a gate; a common arrow carries every walk to both legs (the
  cross-level bridge). Checks: 2266 cross-level arrows, 0 exceptions; cross-level bridges 0 at levels 1 and 2; level-2
  reach 53 of 55, meets 15, all through a prime leg; composite trees meet only below R (69 of 70).
  FALSE AS STATED: meets at level 1 or 2 <= 25 (27); highest shared composite row "other" >= 80% (75%).
  Stop object of the cross-level bridge: the class of one row modulo the gate. Next: walks through composite rows.
- 2026-12-09, session 105 (`work/S/session105.md`). PROVED in the kernel (`proofs/LineSK66One`, 25 theorems;
  LineSAxioms 896 in 69 files, 0 sorryAx): with composite rows a step is mirror-then-divide, the tree is the
  negation-divisor closure, the two legs are one mirror pair and their trees are one tree (meet = reach at every
  level), and a step mirrors or divides the row by at least 5. Checks: one-tree reach above R 49 of 55 at level 1 and
  55 of 55 at level 2; new reaches use one composite row (12 of 12); level-2 trees hold nearly every low column.
  FALSE AS STATED: level-1 reach >= 50 (49); stopped bases >= 12 of 16 (10); base column in the level-1 tree 5..30
  (3); in the level-2 tree <= 5 (55); `walk_ends` for composite walks.
  Stop object: a complete tree under the top pair with every twin column at or below n. Next: the layer law.
- 2026-12-09, session 106 (`work/S/session106.md`). PROVED in the kernel (`proofs/LineSK67Layer`, 11 theorems;
  LineSAxioms 907 in 70 files, 0 sorryAx): the steps of a leg row are the divisors of the other leg; a tree with
  trivial top divisors is the top pair and the unit (read over polynomials: the construction-fixed rows are the legs
  and 1); a prime row of level k has 3^(k+1) <= q + 1, so from the level with 3^(k+1) >= 6n + 4 on its twin columns
  lie above R; the neighbor teeth of a leg row; the bases a gear serves are fixed classes mod the gear. Checks: 0 of
  26665 step rows are another construction value; leg-step twin columns above R at 24 and 26 bases (levels 1, 2), 48 of
  55 with every level for q <= 10^6; a twin gear has 3^v - 3 teeth (220 gears, 0 exceptions).
  FALSE AS STATED: leg-step bases level 1 5..20 (24), level 2 3..20 (26).
  Stop object: the residue of 6n modulo a twin gear against its teeth. Next: the tooth carry.
- 2026-12-09, session 107 (`work/S/session107.md`). PROVED in the kernel (`proofs/LineSK68Succ`, 12 theorems;
  LineSAxioms 919 in 71 files, 0 sorryAx): an edge n -> n' (a member q = 6n' + eps of a larger twin base is a row of a
  level of n) is an orbit merge, T^k(6n) = -eps delta 6n' (mod q), and the orbits agree up to sign from there on; the
  telescoped tower decides the edge at the one level v_3(n') + 1 fixed by n'; v_3(m_k) = v_3(n) + k; the tower map is
  an edge iff m_k is a twin base; a successor for every twin base makes the twin bases unbounded. MEASURED: the teeth
  of a twin gear with +-1, +-2 are the Dickson image D_r(H_eps) (48 gears, 0 mismatches); edge iff cofactor 1 (299260
  pairs, 0 mismatches); 105 edges at 45 of 55 bases (q <= 10^6), the same 10 without; m_1 twin at 4 bases.
  All ten predictions held.
  Stop object: the cofactor c(n, q), 6n against D_r(H_eps). Next: the predecessor side.
- 2026-12-09, session 108 (`work/S/session108.md`). PROVED in the kernel (`proofs/LineSK69Basin`, 14 theorems;
  LineSAxioms 933 in 72 files, 0 sorryAx): the Dickson tooth law for both halves (the basin of a twin gear is the r-th
  power image of the torus of order 6n'); every basin point has (L R | q) = eps; for r even R = 6n + 2 is a square and
  (L | q) = eps, for r = 2 exactly; r = 2 mod 4 and 3n + 1 a square give no edge. MEASURED: the r = 2 pair
  4 * 3^15 -+ 1 collects 21 of 55 bases, six of the ten without an edge below 10^6; along the family n' = 2 * 3^a each
  base has good exponent classes mod P(n), empty exactly when 3n + 1 is a square. FALSE AS STATED: the density range
  of the good classes (0.288).
  Stop object: per family, a twin pair 2r * 3^b -+ 1 at an exponent in the base's good classes. Next: the union over
  shapes r = 2^j.
- 2026-12-09, session 109 (`work/S/session109.md`). PROVED in the kernel (`proofs/LineSK70Split`, 8 theorems;
  LineSAxioms 941 in 73 files, 0 sorryAx): for every divisor d of the torus order, the d-image of the eps-half is the
  set of traces of d-th powers (`power_image`); for coprime parts the image is the intersection (`image_split`,
  `basin_split`), so the edge condition is one l^e-th power condition per prime power of r; the 2-part is a chain of
  square roots of R = 6n + 2 (`two_step`); for 4 | n', 2 is a square mod q (`four_two_square`). MEASURED: split exact on
  149881 pairs; converse of square_block on all n <= 10^6 (0 exceptions); square bases 1, 5, 40 collected by r odd or
  r = 0 mod 4, 33 by no gear q <= 10^6. FALSE AS STATED: both kinds at 3 of 4 square bases (1 of 4); the share of
  l >= 5 failures at 103, 170, 172 (0.665 against 0.25-0.45).
  Stop object: the joint l^e-th power condition on u_n at a twin prime. Next: the 4-part chain; the Pell-type bases.
- 2026-12-09, session 110 (`work/S/session110.md`). PROVED in the kernel (`proofs/LineSK71Reads`, 6 theorems;
  LineSAxioms 947 in 74 files, 0 sorryAx):
  - the r = 2 gear holds 6n iff (A | q) = -1 and (B | q) = -eps;
  - q = 3 mod 4A, or q = 5 mod 4A and 4B, blocks it at every base.
  MEASURED:
  - the small-member law for G(n) (0 mismatches);
  - shape r = 1 nonempty at every n <= 10^6 and at 795 kernel pairs;
  - the square bases at r = 4 read by the character of 2 + w sqrt 2 (0 disagreements);
  - 8 * 3^10 -+ 1 collects six square bases.
  FALSE AS STATED:
  - the converse of square_block for every n (kernels (28009, 494), n of 169 digits);
  - the S109 bound least b <= 23 (n = 17372).
  Stop object: the single r = 1 character on the members 2 * 3^k + eps. Next: its structural proof; the twin bases of
  empty kernel pairs.
- 2026-12-09, session 111 (`work/S/session111.md`). PROVED in the kernel (`proofs/LineSK72Mirror`, 7 theorems;
  LineSAxioms 954 in 75 files, 0 sorryAx):
  - the forward half is (9n^2 - 1 | q') = eps', a union of classes of n' modulo 18n^2 - 2 (the neighbors);
  - 36n^2 - 4 and 36n^2 - 1 are coprime;
  - the self class n' = n mod 2AB is always in the half, the mirror class n' = -n never.
  MEASURED:
  - forward and reverse halves independent (deviation 0.0001 on 306900);
  - l = 5 part not a congruence mod 60AB;
  - 101 of the 105 S107 edges use a non-quadratic part.
  All six predictions held.
  Stop object: the Kummer parts of u_n at q'. Next: the self-class progression.
- 2026-12-10, session 112 (`work/S/session112.md`). PROVED in the kernel (`proofs/LineSK73Tower`, 9 theorems;
  LineSAxioms 963 in 76 files, 0 sorryAx):
  - the tower T^k(6n)/6 lies on the self-class progression (first point at t = 2n);
  - for n odd the progression is odd;
  - for n even, odd t is blocked and even t keeps the first 2-step.
  MEASURED: off-tower l-parts at rate 1/l; 0 off-tower edges in 13304 gears; 8 edges, all at t = 2n.
  All five predictions held.
  Stop object: the tower rows T^k(6n) -+ 1. Next: their factor pattern.
- 2026-12-10, session 113 (`work/S/session113.md`). PROVED in the kernel (`proofs/LineSK74Legs`, 9 theorems;
  LineSAxioms 972 in 77 files, 0 sorryAx):
  - the legs of one base are pairwise coprime over all levels;
  - each gear serves at most one leg;
  - Lucas images off the tower are never twin.
  MEASURED with written proofs: 3^k teeth per leg, nesting, and the side law. The registered side law swapped the legs:
  FALSE AS STATED on 269 rows; the corrected law has 0 exceptions on 479 rows. No twin level at 2..5 for 55 bases.
  Stop object: the level map lambda_n. Next: mirror walks against the pinned gears.
- 2026-12-10, session 114 (`work/S/session114.md`). PROVED in the kernel (`proofs/LineSK75Chain`, 11 theorems;
  LineSAxioms 983 in 78 files, 0 sorryAx):
  - the four forms of the open statement are equivalent;
  - the column of a level-k row is = 0 mod 3^k (so every successor is a multiple of 3);
  - the pin law for the mirror slot.
  MEASURED: 0 exceptions on 433 rows and 2989 pin checks; 56 edges over 34 of 55 bases. P3 FALSE AS STATED (35.47%
  pins). The S113 count of gear 53 is corrected to 17.
  Stop object: the column y mod free primes. Next: y = 3^k w across levels.
- 2026-12-10, session 115 (`work/S/session115.md`). PROVED in the kernel (`proofs/LineSK76Carry`, 10 theorems;
  LineSAxioms 993 in 79 files, 0 sorryAx):
  - the next legs in the product row * cofactor;
  - the hand pin;
  - the carry of mirror-slot primes to every later level, and the alignment of two rows of one level.
  MEASURED: carry 0 exceptions on 3342 checks. Complete counts at levels 1, 2: 522 rows, 144 prime mirrors, 64 edges
  at 37 bases (S114 counts FALSE AS STATED, capped). Level 3 of the 18 bases: 7 gain an edge (10 edges; cap of 20
  cofactors printed). All four predictions held.
  Stop object: the split of a composite leg. Next: cofactor columns through the tree walks.
- 2026-12-11, session 116 (`work/S/session116.md`). PROVED in the kernel (`proofs/LineSK77Split`, 6 theorems;
  LineSAxioms 999 in 80 files, 0 sorryAx):
  - the split is cplus algebra (cofactor uniqueness, the exchange law, the two-leg sum);
  - the cross and same-leg alignments are shared step targets;
  - the mirror slot is prime iff the step set is trivial.
  MEASURED: 0 exceptions (942 exchange pairs, 2532 cross checks); 67.43% of mirror-slot primes are private. Level 3
  complete (FLINT): no new edge, P4 FALSE AS STATED. Level 4: 30 -> 367335 (row 2204009).
  Stop object: the private step targets. Next: private targets against the base's later levels.
- 2026-12-11, session 117 (`work/S/session117.md`). PROVED in the kernel (`proofs/LineSK78Private`, 4 theorems; audit
  998 blocks, 0 sorryAx): target_leg_L/R (pinned orbit) and target_gate_L/R (3^(k+j+1) gate).
  MEASURED:
  - the order classification and the pinned orbit, 0 exceptions on 648 pairs;
  - 104 of S116's private pairs are same-level rows, so the private set is 544;
  - of the 544, the tower reaches 1 (base 220, d = 53) and never reaches 543 (ord(u) has a prime >= 5 in 453, only the
    factor 4 in 90).
  P3 FALSE AS STATED as registered. P4 holds: no inherited 3-depth.
  Stop object: mirror primes off the tower. Next: the (q, d) pair and ord_d(u).
- 2026-12-11, session 118 (`work/S/session118.md`, brief from primes-ce, which called it "session 117"; renumbered
  because S117 had run). PROVED in the kernel (`proofs/LineSK79Forest`, 6 theorems; audit 1004 blocks, 0 sorryAx).
  MEASURED:
  - S_d tree: 107 gears, 0 exceptions;
  - tower-point rows: 0 of 1629;
  - successors: 13 against the twin baseline 14.91; self class: 78 against 82.50; the registered baseline counted the
    level-0 classes, so P3 is FALSE AS STATED;
  - transfer reach 31.12%;
  - mixed classes for every gear 5..97;
  - level 4: edges 70 -> 41877, 87 -> 1620, 110 -> 390987, 138 -> 1305153.
  Six bases are left without an edge (38, 137, 170, 172, 213, 247). Stop object: the split of a fixed residue
  (cofactor columns mod d). Next: cofactor columns mod d through K66 `leg_step_iff` and K77.
- 2026-12-11, session 119 (`work/S/session119.md`). PROVED in the kernel (`proofs/LineSK80Split`, 8 theorems; audit
  1012 blocks, 0 sorryAx):
  - mod d the split is free (mod_step_total, split_mod_free, target_split_mod, crt_free);
  - an edge is a residue condition mod the twin member, carried by its class (edge_of_residue, edge_class);
  - power law: a c-th power root gives a row or a pin (power_level).
  MEASURED:
  - power law both ways: 10,262,510 pairs, 0 exceptions;
  - residue edges equal factoring edges on levels 1, 2 (53 = 53);
  - 55 of 55 bases n <= 300 have an edge (38 -> 78732 L9, 137 -> 9565938 L14, 213 -> 78732 L9, 247 -> 177390 L5,
    170 and 172 at L4).
  P2 coverage and P3 FALSE AS STATED as registered (repeated rows; recurring small rows, which led to the law).
  Stop object: the supply of twin bases c * 3^j above n with the c-th power character. Next: the c = 2 characters as
  K72 classes mod 8AB.
- 2026-12-11, session 120 (`work/S/session120.md`). Line S written as one construction
  (`work/S/line_S_construction.md`).
  - Objects from base to edge; 114 KERNEL labels, all resolving (86 distinct names).
  - The open statement boxed in leg-side form (mirrorPrime) with five readings and their theorems.
  - Constraint list C1-C11.
  PROVED in the kernel (`proofs/LineSK81Dual`, 4 theorems; audit 1016 blocks, 0 sorryAx):
  - power_duality: rows at levels 1..j iff u^(2 * 3^(j+1)) = 1 and u^6 != 1;
  - six_iff: u^6 = 1 iff q | (X^2 - 4)(X^2 - 1);
  - twin_duality: both members, c-th power trace and not a pin;
  - edge_power: for X = 6n below n', the c-th power trace alone.
  MEASURED: 48 members q < 3000, 60,984 residues, 0 exceptions.
  WRITTEN: 3^(j+1) - 3 edge residues per member, free of c; the reading-5 assembly.
  Converging question: no K50-K81 object selects the divisors of mirror slots (pins hold for every divisor).
  Stop object: a selecting relation on the mirror layer. Next: the mirror layer of levels 1, 2 for bases n <= 300.
- 2026-12-11, session 121 (`work/S/session121.md`). The mirror layer of levels 1, 2 for the 55 twin bases n <= 300:
  522 rows and 1105 slot factors, all completely factored.
  PROVED in the kernel (`proofs/LineSK82Slot`, 6 theorems; audit 1022 blocks, 0 sorryAx):
  - slot_shift(') and opposite_slot('): the slot is the opposite leg minus 6tq*, and the opposite-leg divisors of
    the slot are those of t;
  - slot_prime_leg: t = 0 gives the opposite leg;
  - slot_free: CRT freedom at a fixed row.
  FALSE AS STATED: P1 and P2 against the uniform-in-group baseline (row excess z +11.91).
  - 104 of the 120 excess rows are t = 0 (44 prime legs).
  - Against the exact null (n mod d uniform among twin-compatible residues), the 991 remaining factors hold in every
    bin within 2.3 sd. The row bin is 28 against 44.0 (z -2.92), open.
  MEASURED: 144 prime slots in the forced class, 0 exceptions.
  The selecting relation of S120 exists on the tower's own divisors (L82.2) and produces only at t = 0.
  Stop object: the factorisation (q*, t) of a leg. Next: the offsets t_i q_i* as integers.
- 2026-12-12, session 122 (`work/S/session122.md`). The base set free and the size coordinate of one leg.
  PROVED in the kernel (`proofs/LineSK83Free`, 20 theorems; audit 1047 blocks, 0 sorryAx):
  - mirror_unbounded, mirror_iff_level, level_orbit, level_base, base_three, three_base, level_unbounded: F1 is F2
    at every base; F2 at one base gives F3; F3 is "twin bases with 3 | n' unbounded"; no seed, no succ_unbounded;
  - row_exists: every prime 6n' -+ 1 with 3 | n' is a level-1 row of bases at every size;
  - tower_three, cofactor_depth, col_floor, leg_floor: the size floor 2 * 3^(k+1) - 1;
  - align_opp_size, align_same_size: an aligned slot needs q*^2 - 2|q*| <= |L|.
  Box restated as F2, the base fixed and the level free.
  MEASURED: n = 1..300, levels 1, 2, 2954 rows, complete factoring; twin and other bases alike (all |z| <= 1.53);
  0 exceptions to the size laws; least rows 17 and 19 by 6 residues each (106 and 95 bases).
  FALSE AS STATED: P7 (aligned share 11.1% against < 10%); aligned pairs follow the CRT product (47 against about
  48), 66 of the 94 aligned slots being the pair (17, 19).
  FALSE AS STATED: a size condition forcing a prime slot beyond t = 0, apart from (17, 19) (size bins; row_exists).
  Stop object: the private part of the slot. Next: the level of each private factor in the tower of n.
- 2026-12-12, session 123 (`work/S/session123.md`, `work/S/unstick_S.md`). The private part of the slot as an
  object; one prime along the levels of one tower.
  PROVED in the kernel (`proofs/LineSK84Return`, 10 theorems; audit 1057 blocks, 0 errors, 0 sorryAx):
  - tower_return, tower_period: the residues mod a prime d >= 5 of any tower repeat with a period fixed by d from the
    depth v_3(d^2 - 1), at every base;
  - return_no_row: d is a row of no level at or above its depth;
  - hand_return, slot_return, slot_return': a slot divisor holds the handed-down trace again every period.
  MEASURED: 5748 slot factors (n = 1..300, levels 1, 2); the level map follows the sample null (max |z| 2.30);
  the session-121 deficit is chance (other bases z +0.84, all z -0.43); 152 equal-k factors are the shared part,
  0 exceptions; 428 primes below 3000, return 0 exceptions, least depth = v_3(d^2 - 1) at all, least period
  lcm(ord+-(3 mod A), ord+-(3 mod B)) at all.
  FALSE AS STATED: L1 at the uniform null (other bases, below bins z +3.02); adjudicated as the selection of the base
  set (6n -+ 1 composite).
  Unstick over C1-C14 (unstick_S.md): twelve constraints point at the level moving at a fixed base; opened as K84.
  Stop object: the row set of a level of one base read mod a fixed prime. Next: small rows of levels 1..10 of
  n = 1, 2, 3 and their classes mod d = 5..47.
- 2026-12-12, session 124 (`work/S/session124.md`). The certificate regime, where the tower decides primality.
  PROVED in the kernel (`proofs/LineSK85Regime`, 14 theorems, 2 defs; audit 1071 lines, 0 errors, 0 sorryAx):
  - prime_floor, regime_prime: a divisor of a level-k leg below F_k^2 = (6 * 3^k - 1)^2 is prime;
  - twin_cert: two leg divisibilities below the squares of their floors give a twin base, no prime assumed;
  - unit_class, leg_class, leg_column: divisors of a level-k leg are +-1 mod 3^(k+1); member depth <= v_3(y);
  - deep_row, deep_member: a prime with 3^(k+1) | p -+ 1 divides a level-k leg of some base;
  - regime_twin_iff, certRow, certFree, cert_slot, cert_level, cert_iff: the box with no prime in its hypotheses
    gives F2 and is F2 on rows below F_k^2.
  MEASURED: 708 columns (j = 1..4), 0 exceptions to the depth laws; D3 formula exact on 1416 members; 52 rows of
  n = 1, 2, 3 below 10^8 (levels 1..12), 10 prime slots, regime instances at levels 1, 2, 5, 6, 11.
  FALSE AS STATED: D4 with "depth = j" (y = 18, j = 1: 107, 109 of depth 2); D4' with depth >= j PROVED.
  Record: return_no_row is decided by K59 gate_depth; prior art for the return: Qureshi and Panario (arXiv
  1803.06539).
  Stop object: the tooth pairs +-(6 * 3^j)^(-1) mod p of the gears below F_j on w = y / 3^j. Next: their covering of
  the column window, scale by scale.
  Record (session 125): "F2 does not give certFree" and "F3 does not give the base-free form" are not proved in
  either direction (corrected on the peer's check).
- 2026-12-12, session 125 (`work/S/session125.md`). The window of the regime as the machine's fields.
  PROVED in the kernel (`proofs/LineSK86Window`, 17 theorems, 1 def; audit 1088 lines, 0 errors, 0 sorryAx):
  - gear_free_prime, member_floor, colOpen, bridge: in the regime a column is open under the gears below F_j iff both
    members divide level-j legs of some bases;
  - window_eq, floor_succ, strike_step, open_mono, window_carry: W_j = 1..F_j - 2, F_(j+1) = 3 F_j + 2, column w of
    scale j + 1 is column 3w of scale j, open columns with 3 | w carry and the joining gears cannot strike them;
  - three_free: below F_(j+1)^2 an old-open member is a prime or a product of two primes >= F_j, the smaller a
    joining gear; so joining gears close exactly the two-prime members;
  - tooth_return, tooth_fermat, offset_tooth: teeth +-N_j^(-1) mod p, multiplied by 3^(-1) per scale, return after
    ord+-(3 mod p) <= p - 1 scales; gear N - c strikes where p | c w -+ 1;
  - square_column_not_prime, floor_column: square columns and the floor column 2 * 3^j are closed by construction.
  MEASURED: fields j = 1..5 in full; open 6, 8, 14, 26, 61; scale-step rule, carry, two-factor law 0 exceptions;
  tooth return against K84 period on 229 gears: 2 equal, 26 dividing, 201 neither.
  PROVED: a twin pair is open exactly on the scales [j0(y), v3(y)], so no fixed column persists; the converging
  statement is an open column at every scale.
  Stop object: the inverse-class pairing a <-> -+a^(-1) mod N_j (gear class and cofactor class). Next: its lift
  from N_j to N_(j+1) = 3 N_j, read on the mirror classes -1 and +1.
  Record (session 126): the fixed-w statement is not proved in either direction (peer scan: w = 5 open at scales
  2, 3, 21); the 4.3 lift test was decided by strike_step and three_free and is not a test.
- 2026-12-12, session 126 (`work/S/session126.md`). The box in window form and the inverse-class pairing as maps on
  strikes. PROVED in the kernel (`proofs/LineSK87Cells`, 20 theorems, 1 def; audit 1108 lines, 0 errors):
  - windowFree, cert_window, window_base: the box with no tower in its statement; certFree gives it, it gives
    baseFree; the converses OPEN in both directions;
  - small_factor: the last step of the two-factor law L86.4;
  - double_member, double_window, double_open: the members of column w multiply to the left member of the square
    columns 6 w^2 (scale 2j, inside iff w < 3^j) and 2 w^2 (scale 2j + 1, inside iff w < 3^(j+1)); open iff that
    product is free of gears below F_j;
  - strike_p1, strike_p2, strike_p12, strike_p3, strike_p4: the maps; an orbit is a class pair {e, -e} of
    G_j = Z/3^j (generator 7);
  - cell_col, cell_whole, cell_sum, cut_origin: one whole Klein cell per class pair, columns summing to N; strikes
    with cofactor above N cut through the origin and reduce to cell strikes;
  - unit_ge, identity_trivial: the fixed point e = 0 holds only trivial factorizations in the window;
  - floor_teeth, floor_strike, floor_cell: the floor's teeth (columns 1 and F_j - 1) bracket the window; the cell
    over the identity at scale j + 1 has columns 2*3^j, 4*3^j -+ 1, 8*3^j.
  MEASURED (j = 1..3, 0 exceptions in 10 checks): cells 1, 4, 13; whole orbits 8, 26, 70; cut 7, 60, 273; columns
  closed only by depth >= 1 factors 0, 4, 13.
  Converging answer: the maps carry closed to closed and open to the fixed point; no law of them keeps a column
  clear. Stop object: the complement in 1..F_j - 2 of the tooth progressions of the cells' factors. Next: the ray
  of a fixed w across scales; a gear with 6w outside +-<3> mod p never strikes it.
- 2026-12-12, session 127 (`work/S/session127.md`). Unstick round on the regime: C15-C18 and the stop objects of
  sessions 124-126 (`unstick_S.md` Part 2, sections 4-6), each with object, approaches, reason, shadow, ideas,
  realisations and the existence step each would need (E1 prime factor, E2 size, E3 roots of unity, E4 CRT).
  Read together with section 3: the ray (fixed column, moving scale, read at a fixed gear) is population B carried
  onto the window and is the idea most constraints point at.
  PROVED in the kernel (`proofs/LineSK88Ray`, 2 theorems; audit 1110 lines, 0 errors):
  - aligned_iff (S1): in the regime M - 1, M + 1 are both prime iff (M^2 - 1) | T^k(X) - M for some X; X = 6n, one
    base with the two members on its two legs; another form of the box (K35 aligned_iff_twin is the gear-machine
    analogue);
  - ray_cover: {5, 7, 13, 73} (orders 4, 6, 3, 12) strikes a member of the ray of every w = 401 mod 33215 at every
    scale.
  MEASURED: 192 covered classes mod 33215; blind-gear law 0 exceptions.
  FALSE AS STATED: R2, rays 1, 3, 7 covered at L <= 360 with gears < 10^6 (best 198/240, 198/240, 226/240); the
  session-126 ray bound ord+-(3 mod p) <= 2j (53 of 575 closed points, first w = 1, j = 5, gear 31).
  Records: L87.3/L87.4 items marked written or measured; prior art Proth (window form), Sierpinski/Riesel (rays),
  Clement (S1).
  Next: the dichotomy of rays for w <= 1000 (covered at L <= 720, gears < 10^7, or open at some scale <= 60).
- 2026-12-12, session 128 (`work/S/session128.md`). The fixed point filled by the tower. PROVED in the kernel
  (`proofs/LineSK89Deep`, 20 theorems, 2 definitions; audit 1130 lines, 0 errors): six_deep / leg_deep /
  tower_deep / leg_open (G1: every leg and every T^j(X), X in 3Z, j >= 1, is a deep twin, open below the floor);
  deep_floor / deep_prime / deep_open / open_deep / window_deep (G2: deep below F_j^2 is prime; windowFree iff deep
  twins below F_j^2 at unboundedly many scales); congr_deep / twin_congr (G3 with 6 | M); window_tower / leg_window
  (G4: exact tower values in the window only at scale 1, centers 18 and 198). FALSE AS STATED: G3b without 6 | M
  (two_fixed, M = 2); P2 value (least composite-member deep twin of scale 1 is 360, not 630). MEASURED: 668 and 6742
  deep twins below F_j^4 at scales 1, 2 (window 6 and 8; exact tower values 14 and 2); open-but-not-deep 709 and
  15617, least 900; G3a 0 exceptions. Mechanism: the order of the leg's point (E3) excludes every gear below the
  floor; the same Lagrange step through small orders gives ray_cover. Converging answer: no depth-keeping map lowers
  size; the stop object is the fibre of a window center mod M^2 - 1. Next: F1/F2, the diagonal D_k action on the
  fibre and its relative phase. The dichotomy of rays is not run (prior art Sierpinski/Riesel); the ray stays C19.
- 2026-12-12, session 129 (`work/S/session129.md`). One base and the Chinese remainder step. PROVED in the kernel
  (`proofs/LineSK90Base`, 10 theorems, 1 definition; audit 1140 lines, 0 errors): row_once (H1), rows_crt /
  finite_rows (H2: every finite set of distinct twin columns at one base), window_finite / cert_finite (H3: windowFree
  and certFree n differ only in the order of 'for every r' and 'there is a base'), row_square (H4). MEASURED: row
  residues 2 * 3^j at every member of W_1..W_4; least bases with rows at scales {1,2}, {1,2,3}, {1,2,3,4}: 3, 26, 27;
  the CRT construction returns 3 and 26. Converging answer: no law in K50-K90 ties one base to twin columns at
  unboundedly many scales; the stop object is the window part W_j(n) of the legs of one base. Next: D1, the small
  deep factor. Records: the F^4 bound convention; the five-map scope of session 128; F1/F2 not run as posed.
- 2026-12-12, session 130 (`work/S/session130.md`). The located part alone. PROVED in the kernel
  (`proofs/LineSK91Floor`, 7 theorems, 2 definitions; audit 1147 lines, 0 errors): window_order (N1), floor_cap /
  floor_side / floor_window (N3), cert_row_win / cert_loc (N4), finite_rows_pos (record). Written and MEASURED: N2,
  2 * 3^j classes at level exactly j (0 exceptions in 3371); floor completeness (0 exceptions at 11 floor primes).
  FALSE AS STATED: D1 (base 14, level 1; 80 of 320 leg pairs without a factor below F_j^2). Table: bases 1..12,
  levels 1..8, 21 pairs with no window row; floor primes are the least row in all 34 cases they serve. Converging
  answer: no law in K50-K91 puts window rows at unboundedly many levels of one base; the stop object is the small
  primitive divisor of the Lucas sequence of eps_n = 3n + sqrt(9n^2 - 1) along the indices 3^e, 2 * 3^e. Next: FC.
- 2026-12-12, session 131 (`work/S/session131.md`). The unstick round on C19-C22 from the blocker side. Session 130
  record corrected (C4: 32 pairs, not 34 triples; (3, 1, 53, 2) added; 11 floor primes = scales 0..8). PROVED in the
  kernel (`proofs/LineSK92Block`, 16 theorems, 6 definitions, imports Mathlib PrimesInAP; audit 1163 lines, 0 errors):
  B1 line_escape / line_unblocked, B2 tower_levels / tower_unblocked, B3 ray_blocked_iff with period, class and zero
  class, B4 blocker_outside. Check with G = {5, 7, 13, 73}: ray of 401 word period 6, every scale struck; towers 1..12:
  5, 7, 13 at no level, 73 at level 1 of base 8 only; centers 6 * 33215 * t, t = 1..12: no G strike, 0 twins; t = 13
  and 19 are twin centers. Converging answer: no finite-gear law forbids blocking (the composite-member set shares
  them and is blocked); the one growing-range law is depth, which reaches sqrt(M + 1) only in the window. Next: LI-D.
- 2026-12-12, session 132 (`work/S/session132.md`). The laws that act on every gear at once. Session 131 record
  corrected (window_eq bound; L92.5 WRITTEN; the finite-gear sentence FALSE AS STATED for B, repaired as A1; depth
  sentence scoped; C22 negation not a blocked statement). PROVED in the kernel (`proofs/LineSK93Gears`, 20 theorems,
  2 definitions; audit 1183 lines, 0 errors): A1 d_blocked / d_classes / d_prime / line_class_need, A2 twin_iff_gears,
  A3 multiple_twin, A4 side_clear / basin_clear, stack_prime / stack_witness / stack_iff. Written: depth costs size
  (3 + 2 sqrt 2)^(3^k); the gear-product centers are 6, 12, 18, 30; side set infinite with constant range; A5. Check:
  Q1 0 exceptions, Q2 21/17/24/20/20/20, Q3 twins at w = 1, 4, 6, 10, 11, 15, Q4 four centers. Converging answer: no
  size-free law clears a growing range from both members; the stop object is the incidence m | leg(X). Next: DC.
- 2026-12-12, session 133 (`work/S/session133.md`). The aligned center, and whether alignment carries. Session 132
  record corrected (the no-law sentence WRITTEN with its K50-K93 scope; stack forms named; x^3/64; DC (b) prior art,
  replaced by the carry question; DC (a) forward half is congr_deep). PROVED in the kernel (`proofs/LineSK94Carry`,
  39 theorems, 2 definitions; audit 1222 lines, 0 errors): J1 aligned_iff_deep (composite deep members by Hensel at
  the simple roots, tdr_coprime / hensel_pow / deep_root_nat); J2 deep_mod, aligned_three, twin_level, aligned_twin,
  twin_out (the forward window statement FALSE AS STATED at 42); J3 poly_support / poly_inherit / inherit_twin /
  fresh_twin and the tower, ray, doubling, mirror laws with tower_drop, ray_drop, double_drop; J4 edge_aligned,
  box_edge. Check on 18w, w <= 60: 16 aligned at level 1 (12 twins, 360, 630, 702, 1008), as predicted; base counts
  3^omega, 0 exceptions; tower images aligned at 2: 5, predicted 3, refuted at 108 and 270 (fresh supports reached
  level 3). Converging answer: no listed step or polynomial composition makes; the stop object is the support of the
  image against M's. Next: RS.
- 2026-12-12, session 134 (`work/S/session134.md`). The ray, and what it carries from position to position. Session
  133 record labelled (inherit M + 1 side, the K_c reading, the level formula and base counts, "no step does both"
  WRITTEN; covering-set prior art). PROVED in the kernel (`proofs/LineSK95Period`, 48 theorems, 2 definitions; audit
  1270 lines, 0 errors): R1 dist_law, dist_back, period_dvd, strike_class (one class of positions mod P_q); R2
  orbit_roots, meets_iff_orbit, meets_iff_pow, meets_every_iff (2 P_q classes; every ray iff 2 P_q = q - 1); R3
  first_iff, recur_iff, period_le_half (fresh iff P_q > j; history = one fixed integer per position); R4
  period_minus, period_three, period_deep, period_cube, cube_root_one, row_three, period_free; R5 cleared_exists,
  cleared_window, class_free; twin_blocks, member_period, window_member. Check (rays 1, 5, 7, 11, 35, 385, 401, 770;
  j <= 12; complete factorizations): w_6 = 770 as predicted; 405 strikes, 83 recurring, 0 exceptions to R1; 52 deep
  window first appearances = 52 prime members; C5, C6 (2260 primes) 0 exceptions; twin positions held on 7 rays,
  refuted at w = 35 (a twin center at j = 11, predicted none). Converging answer: no ray law makes; the stop object is
  the fresh gears of a window position, the line's teeth at scale j. Next: RC.
- 2026-12-12, session 135 (`work/S/session135.md`). The wall made by the four stops, and the twin sink. Session 134
  record labelled (audit names; L95.2, L95.3, L95.7 WRITTEN steps). Part 1: one entry per fence (K92 to K95) with
  object, what was tried, stop, shape, new objects and ways to build them; four of four fences point at one new object,
  the strike read as a step down the reach graph. W1: the four stops are St(M), the gears q >= 5, q | M^2 - 1,
  q^2 <= M + 1 at one center all at once; windowFree and levelFree n are its emptiness. W2: C1 to C26 as six shared
  edges and five independent constraints. W3: mirror walks align iff the level column lies on the tooth; forced at
  every base: the level pair and the unit pair. PROVED in the kernel (`proofs/LineSK96Sink`, 11 theorems; audit 1281
  lines, 0 errors): strike_descends, strike_step_of, sink_closed, down_step, twin_sink, twin_sink_lt, leg_sink. Check:
  0 of 20000 columns without a twin sink; depths 0, 1, 2 on 1423, 17826, 751 columns (predicted up to 4 to 7: FALSE AS
  STATED; the square law puts depth 3 at |x| >= 121,268); 20 of 20 leg trees hold a twin column, 17 least-gear
  descents end at members <= 19, level 2 has depth-one twin columns at 5 of 10 bases. No converging law: the end of the
  walk is forced and unblockable, its height is not. Next: SH.

- 2026-12-12, session 136 (`work/S/session136.md`). The floor walk. Session 135 record relabelled (depth on prime
  steps; strike depths 1,423 / 17,391 / 1,186; depth 3 found at 219,363 and 125,533). PROVED in the kernel
  (`proofs/LineSK97Floor`, 30 theorems; audit 1303 blocks, 0 errors): floor_end, maximal_end, floor_dichotomy,
  leg_dichotomy, leg_step, leg_not_stop, slot_floor, level_floor, floor_high, level_high, high_twin, twin_iff_reach,
  split_one, split_neg, class_floor, slot_no_deep, deep_slot. Check: 23 leg trees (k = 1, 2 for n <= 10; k = 3 for
  n <= 3, all legs factored): floorSink 23 of 23; level 3 one step at n = 1 only (both predicted); 17 floor-stop rows,
  29 floor stops over the 20 trees, 40 with level 3; least gears 2. Converses of the links OPEN. No converging law:
  the floor is carried by class at the rows and by size after; stop object the smooth slot of a tower prime. Next: LW.

- 2026-12-13, session 137 (`work/S/session137.md`). The slot law. Session 136 record points applied (signed counts;
  LW FALSE AS STATED, 6 instances; floorSink fails at (1, 34), (1, 2600), (2, 11); the F3 (b) sentence FALSE AS STATED;
  deep_slot by its first case). PROVED in the kernel (`proofs/LineSK98Slot`, 21 theorems; audit 1327 blocks, 0
  errors): tower_add_two, tower_sub_two, leg_plus, leg_minus, side_law, three_char, slot_one_four, slot_three_four,
  side_cell, side_cell_eight, side_cell_three, plus_cell, minus_cell, minus_leg_three, base_three_cell,
  base_eleven_cell. Check: 177 rows of bases 1..12, 0 exceptions to the leg law, 0 of 352 slot-law pairs; closed cells
  exactly (3, 5, +), (11, 17, -), leg cells (3, 5, +), (7, 11, -); lower-leg characters not fixed; 22 floor-stop rows,
  0 with a closed-class gear. No converging law: the tower fixes the characters of X +- 2 only. Next: CL.

- 2026-12-13, session 138 (`work/S/session138.md`). The reach of the tower. Session 137 record points applied (the
  closed cells stand on the kernel; base 11 gear 17 - leg r* = 1 mod 4; side_cell for either e; W, V the products of
  the lower legs). PROVED in the kernel (`proofs/LineSK99Reach`, 26 theorems; audit 1358 theorems, 0 errors): the
  transfer step pow_class; the explicit tower squares; the cube laws cube_plus, cube_minus, cube_conj, quot_plus,
  quot_minus; the shadow shadow_ls_plus, shadow_ls_minus; the 3-power laws pow_level, nine_plus, nine_minus; the root
  law cyc_pow, root_depth, root_three; slot_pow. Check: all roots modulo 906 primes at levels 1..3, 0 exceptions to
  every fixed law, every other candidate two values; the record's trial reproduced; test S both cubic values for 7
  gears. CL FALSE AS STATED. No converging law; stop object the odd part of a fixed square. Next: SL.
- 2026-12-13, session 139 (`work/S/session139.md`). The floor stop as its own part. Session 138 record points applied (base
  2 gear 37 in the level-1 list; L99.5 on the - leg; SL decided, level 1 only). PROVED in the kernel
  (`proofs/LineSK100Part`, 19 theorems; audit 1377 theorems, 0 errors): slot_member, above_iff, stop_iff, prod_stop,
  cell_stop, two_big, inv_unique, inv_eq, inv_flip, pair_sign, level_down, floor_up, stop_up, stop_neg, slot_step,
  twin_slot_gear, pow_level_minus. Check: windows k = 1..3 as the record point (12/4/3, 16/12/15, 28/32/47), inverse
  pairs, transitions, teeth 0 exceptions; 177 rows 33/93/51, no law fails at a row. FALSE AS STATED: the separating
  statement (base 1, r = 17, the shadow), my X clause (bases 5, 9 at 89), my J (level 2, bases 1, 2). Found: the depth
  law, MEASURED k = 1..4. The four stop objects are the floor split of the slot. No converging law; stop object the
  depth profile of the floor-stop slot. Next: DL.
- 2026-12-13, session 140 (`work/S/session140.md`). The walk read by depth, base left out. Session 139 record points
  applied (H1 (a) hypothesis and the k = 6 instance; table X in two readings; (5, 7, -); pow_level as the definition;
  DL second half). PROVED in the kernel (`proofs/LineSK101Depth`, 16 theorems; audit 1393 theorems, 0 errors):
  pm_mul, pm_cancel, pm_neg, pm_prod, depth_mono, depth_pair, least_twice, two_depth, member_level, member_level',
  member_prod, gear_level, lattice_above, step_down, floor_col, cell_walk. Check: D1..D4 0 exceptions (2,964 slots,
  2,514 steps); least stay 23, least rise 83; k = 6 instance stays then drops; window walks end below the start
  (1,009); rows rise outside the window (13,751 to level 3). Shapes 560, 0 exceptions; floor cells = order-1 shapes.
  FALSE AS STATED: my LT clause (e = 20, w = 208). Stop object: twin columns of the lattice of level e as walk ends.
  Next: the reverse step from a twin column of level e to the tower primes whose slot holds one of its members.
- 2026-12-13, session 141 (`work/S/session141.md`, Part 3 of `work/S/unstick_S.md`). The unstick round on C19-C32 and
  the stop objects of sessions 128-140. Session 140 record points applied. Weak points: [L] the level read from a given
  object (12 of 14 sections), [A] alignment at one base (7), [T] teeth (6). Selected the keep tree of a base. PROVED
  (`proofs/LineSK102Keep`, 3 theorems; audit 1396 theorems, 0 errors): keep_gear, keep_both, keep_step. Test on 26
  trees: gate passed; the keep tree differs from the floor tree at 5; KS2 FALSE AS STATED. Next: the prime slot of a
  row with the alignment at the same base.
- 2026-12-13, session 142 (`work/S/session142.md`). The mechanism of the keep tree. PROVED (`proofs/LineSK103Shallow`,
  6 theorems; audit 1402 theorems, 0 errors): pow_lift, pow_keep_one, pow_keep, shallow_single, slot_single,
  slot_tooth. KW1(b) as first stated FALSE AS STATED (7^3 = 1 mod 18). Level 1, n <= 3000: 209 of the 230 keep-only
  bases by one step, 21 by two or three; the reach is carried by the row's column (S3b FALSE AS STATED in range at
  the class 41 mod 71, reached at n = 3023); the reach rates, P4 and M2 FALSE AS STATED (partner rows and prime
  legs, K82). Verdict ROOT for the keep tree as a route. Next: the residue 2 of a leg modulo the rows of the other
  leg.
- 2026-12-13, session 143 (`work/S/session143.md`; `work/S/unstick_S.md` Part 4). The unstick round, part 4, on C33
  and the stop object of session 142. PROVED (`proofs/LineSK104Reach`, 1 theorem; audit 1403 lines, 0 errors):
  high_reach. The chain by strength written with every arrow and reverse; highSink n is the weakest one-base
  statement; highSinkV n WRITTEN. The blocked-model filter: shared inputs Sh1 to Sh6, pass only through the window
  certificate; C27 to C33 reject, C16/C17 pass; F-a 0 exceptions (j = 1..5), F-b 386 and 20 non-twin all-deep
  centers. FT FALSE AS STATED, as predicted: 7 of 8 trees in hand, 157 of 169 level-1 bases (n <= 3000); paths
  composite 89, composite with detour 604, detour 84, prime-kept 0; deep ends to level 7. The registered
  mechanism (an all-deep subproduct) is one of two kinds (FALSE AS STATED as the only one). Record points of
  session 142 applied. Verdict: S143 OPEN; the session 142 verdict stands for keepFree n only. Next: DP.
- 2026-12-13, session 144 (`work/S/session144.md`). deepFree n (deepSink n k at unboundedly many k) placed in the
  chain levelFree n => keepFree n => deepFree n => highSink n => twinUnb. PROVED (`proofs/LineSK105Deep`, audit
  1406 lines, 0 errors): deep_size, deep_high, level_deep. DP FALSE AS STATED, as predicted: all 12 level-1 bases
  without a deep end have one in R_2(n) (5 trees complete, 7 cut at 300 s with ends found); nine first ends are twin
  rows of the level-2 legs, three are cofactor slots (K82 slot_shift with the factors swapped, a re-derivation).
  P2 (composite or detour only) FALSE AS STATED. Verdict: S144 OPEN. Next: TI, the tower inclusion.
- 2026-12-14, session 145 (`work/S/session145.md`). The covering bound B_k(n), the least size of a column R_k(n)
  misses. PROVED (`proofs/LineSK106Cover`, audit 1411 lines, 0 errors): cover_tooth, miss_factor, cover_link,
  cover_deep, cover_free. 25 complete trees and 3,000 level-1 trees: M1, M3, M4 0 exceptions; B_2 = 389, 1536,
  15652, 37330, 23061; the run is filled from above by partners and composite divisors. LA FALSE AS STATED (my
  level-2 prediction refuted at all five trees). TI FALSE AS STATED (record point). Filter: reject. Verdict: S145
  OPEN. Next: the side bound B(L).
- 2026-12-14, session 146 (`work/S/session146.md`). The detour read in G_k = Z/3^k. Stops are minimal zero-sum
  class sequences (26 at six trees, all level-1 stops; 0 exceptions). RZ (return through a class-0 divisor, forced
  at >= 3^k factors): 0 exceptions. Partner law of shortest walks. RT FALSE AS STATED, as predicted: 8 of 97 wide
  bases (first 368), all partner tails. No kernel file. Filter: reject. Verdict: S146 OPEN. Next: the partner chain.
- 2026-12-14, session 147 (`work/S/session147.md`, `unstick_S.md` Part 5). Filter applied first to the open items of
  S143-S146: all rejected except the section 14 selection (P1, never used in a step). BS (WRITTEN): 3^v base classes
  per member on each side. LNC: no landing member carried by the own base or a walk column (14 members). WS (K101): 0
  exceptions on 31,368 wide columns. OWL FALSE AS STATED as predicted: 232, 354, 2209, 2628 of 97 level-1 bases; OWL-
  FALSE AS STATED at 232. No kernel file. Verdict: S147 OPEN. Next: the cube-root window on the shared centre.
- 2026-12-14, session 148 (`work/S/session148.md`). K107 regime_two (cube band of the certificate) built and audited.
  TT, the band side law on w, 0 exceptions. FW and CW FALSE AS STATED as predicted: the walk supplies a level-0
  certificate at the landed member only; named level-v bases are residue coincidences (landings <= 612). Verdict: S148
  OPEN. Next: the double-tooth base against the walk.
- 2026-12-14, session 149 (`work/S/session149.md`). K108 tooth_glue_iff, built and audited by the manager after the session's build was stopped for low memory (the double tooth glued from the two members'
  legs). DTO FALSE AS STATED as predicted at levels 1, 2, 3: the least double-tooth base is fixed by the members'
  residues; walk objects on the double tooth only at y = 3, 18, 33. Alignments of the two legs are forced at every deep
  column, composite members included; the certificate is what remains. Verdict: S149 OPEN. Next: aligned columns in
  the band against the deep teeth.
- 2026-12-14, session 150 (`work/S/session150.md`; unstick_S.md Part 6). Selection round on the partner's depth. 22a(i)
  FALSE AS STATED at b = 6. Selected: the norm form of Q(theta) (legs = norms of X -+ theta). The aligned cone A_1 is a
  conic's worth of twisted towers with both members deep. EM FALSE AS STATED as predicted (192 first). No kernel file.
  Verdict: S150 OPEN. Next: EMU.
- 2026-12-14, session 151 (`work/S/session151.md`). A_2 built in K_2: D = N(1 - Z) + N(1 + Z). K109 deep_window_twin
  (built and audited). EW (=>) held at v = 1 and 2 for every window twin of level >= v; 18, 45 are on A_1 outside the
  manager's box. LIN found the twisted tower S^2; S3T written for every v. Verdict: S151 OPEN. Next: EW at v = 3.
- 2026-12-14, session 152 (`work/S/session152.md`). Lines inside A_v. LCR (line criterion), LA1 (level 1: every line
  through 0; window covered by T, S and the 7-line 3m(m^2 - 7), which also carries 18, 45, 333 of level 2). LR FALSE AS
  STATED at v = 2 as predicted: no line through any of 104 searched window points; L20 0 of 2698. LMAP proved. No
  kernel file. Verdict: S152 OPEN. Next: conics inside A_2.
- 2026-12-14, session 153 (`work/S/session153.md`). Conics inside A_v. CQR (conic criterion), CAX (axis Tr(1/U) = 0).
  Level 1 in closed form: CE1 (A_1 is the Eisenstein cone z_0^2 = N(z_1 + z_2 omega)), CR1 (on every ruling
  c = A d^3 - 3 N(beta) d, A a square or three times a square from beta^3), CP1 (conics d phi(beta_0 + m beta_1); the
  parabolas through 30 carry 18). CW2 FALSE AS STATED in the boxes (no conic through 104 window points), CPR FALSE AS
  STATED at v = 2 as predicted (mod-2 certificates with the reduced system at one point per column). CAR OPEN at v = 2.
  No kernel file. Verdict: S153 OPEN. Next: the level-2 analog of CE1 in isotypic coordinates.
- 2026-12-15, session 154 (`work/S/session154.md`). The slice of A_2 with no K_1 part, through the relative norm.
  RN (N_(K2/K1)(1 +- Z) = sigma +- delta in the Kummer coordinate g of gamma), RCN / UCN (on sigma a unit of norm 1,
  A_v reduces to A_(v-1) with the same members; CE1 at v = 1), RCR1 (delta = 3d - A d^3, A = X^2 or 3Y^2 in K_(v-1)),
  all written. SNF and SNF' FALSE AS STATED: sigma is a prime norm on all 108 slice rows. RCW FALSE AS STATED: 18 window
  points of column 18 lie on the relative cone, one orbit (beta = 1, d = theta_1 - 1, A = lambda = 2 - theta_1,
  LIFT18); 68 window points are unit points and lift the A_1 points of 18, 45, 135, 1297. MAP FALSE AS STATED. No kernel
  file. Verdict: S154 OPEN. Next: the lift set.
- 2026-12-15, session 155 (`work/S/session155.md`). The lift set L = {d : 3d - lambda d^3 in A_1} at beta = 1. LDK: the
  lift map is the cube map x -> x^3 through mu d = x - x^-1, mu^2 = -lambda (every v, written). LTW: the tower
  Z(1 + theta) intertwines F_1 and F_2, members S(S(m)) -+ 1. LCU_S MEASURED in [-8, 8]^3: off the tower only the sine
  ratios (trivial pair) and +-(theta_1 - 1) (column 18); the brief's list of ten lacked +-s_1, +-s_2. LCU FALSE AS
  STATED for the T-type (N = 37 point, members -487, 489); LCUR: no line or conic through theta_1 - 1. 45 and 135 not
  reached at beta = 1. theta_1 - 1 is a cross-point with the conjugate set; 1 - lambda_v gives a twin of level v at
  v = 1, 2. No kernel file. Verdict: S155 OPEN. Next: the cross-point law LXP.
- 2026-12-15, session 156 (`work/S/session156.md`). The lift along UCN to A_3 of the A_2 rows of the level-3 window
  columns. LTW PROVED at every v: mu_v/mu_(v+1) = 1 + theta_v gives s^(v+1) = s^(v)(1 + theta_v), and the relative norm
  of d(1 + theta_v) is 1 + 3d - lambda_v d^3, so the line Q s^(v+1) lies in A_v with members S^(v)(k) -+ 1 (at v = 3,
  s^(3) has the characteristic polynomial of the S153 tower W'); every twin on it has level >= v. My prediction that
  LTW_3 fails is refuted. LEQ written and gated at v = 2. LUP_3 OPEN: no lift of the 254 rows in the boxes (no exact
  square of the relative discriminant among about 6 * 10^8 (sigma, z)); the forward route at beta a root of unity gives
  only trivial pairs and (487, 489), (3889, 3891). LXP FALSE AS STATED at v = 3 (D = 8829650; 0 of 162 sine-ratio units).
  No kernel file. Verdict: S156 OPEN. Next: the RCR1 families forwards.
- 2026-12-15, session 157 (`work/S/session157.md`). EW => at v = 3 by complete enumeration of the coset
  {pi in P : pi = 2 mod Q} of PQ up to T2 = 300, gated at level 2 (smallest T2 63 and 144 reproduced, every S152 row in P
  found). 809, 811 and 1619, 1621 are window points of A_3: six-term +-1 vectors at T2 = 243, exact degree-27 norms;
  none for 2267, 2269 and 2591, 2593 in the box. Neither point is a UCN lift (N_2(sigma) = -53 * 4159, 109 * 757), so
  UCN-3 is FALSE AS STATED; the relative norm maps A_v onto H_(v-1) (LHN), and S156's blindness was the unit fibre.
  No kernel file. Verdict: S157 OPEN. Next: the H_2 fibre of 135 and LEQ without the unit condition.
- 2026-12-16, session 158 (`work/S/session158.md`). The short form of the window points read across levels.
  - The five four-term points are the tower 2 s^(2) (v = 1), the triple products s_3 s_11 c_13 (v = 2) and
    -s_9 s_12 c_4 (270), and sums of two sine products (135, 837).
  - Signed sums of at most six cosines, complete for each pair by meet in the middle on the coset condition, give
    window points at v = 3 for 135, 270, 378, 432, 837, 1188, 1755. So 378 and 432, open after S157, are window points
    of A_3.
  - At v = 4 there are none on any of the 26 window twins of level >= 4: LSF6 FALSE AS STATED. The four-term and
    product forms are also empty at v = 4. My prediction of a six-term point for 1620 is refuted.
  - Mechanism: a member below F_v^2 bounds the mean of log|1 -+ Z_J| by 2 log F_v / 3^v, so the window form must be
    multiplicative.
  - No kernel file. Verdict: S158 OPEN. Next: unit steering at v = 4 for 1620.
- 2026-12-16, session 159 (`work/S/session159.md`). Unit steering for EW => at v = 4 (1620).
  - P above 9719 in K_4 is principal: three six-term generators of exact norm +-9719.
  - Steering x = eps pi by Babai in the LLL-reduced log lattice of the cyclotomic units, with moves of at most two
    steps and the congruence x = 2 mod Q by discrete logarithms. At v = 3 it refinds window points for 135, 270, 378,
    432, 837 (GATE3), finds none for the seven open columns, and leaves near-misses with cofactor 3.
  - At v = 4 there is no window point (smallest cofactor 4.68 * 10^21): LST FALSE AS STATED for the family, and my
    prediction is refuted.
  - Mechanism: the per-embedding Babai error, 3.11, against the mean-log cap 0.153. Window points cancel their logs
    across embeddings.
  - No kernel file. Verdict: S159 OPEN. Next: descent on f = Sum log|2 - x_J|.
- 2026-12-17, session 160 (`work/S/session160.md`). Beam descent on f = log|N(2 - eps pi)| over the reduced cyclotomic
  unit steps, with the congruence x = 2 mod Q tested at every state.
  - The gate holds (1188, 1755). 675 has 8 window points (LDS3 PROVED by instance). The descent also reaches 1620,
    2322, 2727 (wider beam), 2943, 3483 and 3510, so EW => at v = 3 holds for all 14 window twins of level >= 3.
  - At v = 4 for 1620 there is a floor f = 23.65 above log 9721 at W 64, T 60 and at W 256, T 150. LDS4 is FALSE AS
    STATED for both bounds, as predicted.
  - The cofactor primes are 3 or = +-1 mod 243 (decomposition law).
  - No kernel file. Verdict: S160 OPEN. Next: the two-sided descent at v = 4.
- 2026-12-18, session 161 (`work/S/session161.md`). The images one level down of the window points on file (2698 level-2
  rows, 43 level-3 points), read against the lower points in the class coordinate d = t_Q / t_P.
  - Gate reproduced: 39 distinct images; 68 unit-sigma rows. 3 | N(delta) holds exactly on the twin rows (PROVED).
  - LCD PROVED: the image's class is the point's class mod 3^v (1377 of 1377).
  - LPP FALSE AS STATED for the points on file, against my prediction. The level-2 points of 107 and 269 fill all nine
    classes and their images all three; the A_1 points on file are in one. At step 3 -> 2 the class matches at 135,
    270, 432 (tau = tau', eps != eps') and fails at 378.
  - No kernel file. Verdict: S161 OPEN. Next: decide C_1(107), C_1(269) exactly from CE1/CR1.
- 2026-12-19, session 162 (`work/S/session162.md`). Read the shadows of sections 21-34 together; selected and tested.
  - Families: [P] 11 of 14 sections, [F] 7, [U] 7, [E] 5, [T] 2. Every construction since S157 takes the pair as input.
  - LINK PROVED (the manager's candidate): a window point's class is an orbit of 3^v double-tooth bases. So the
    double tooth (S147-S149) and the prime pair (S150-S161) are one object.
  - Selection: the window base orbit. LDF PROVED: one shared mu factors both tower legs through Z, mirror cofactors.
    TSB PROVED. Check 2008 of 2008 (51, 1918, 39 points at v = 1, 2, 3).
  - No kernel file. Verdict: S162 OPEN. Next: UQS.
- 2026-12-19, session 163 (`work/S/session163.md`). Idea 26-i on the 1918 level-2 twin rows; read on (107, 109), (269, 271).
  - Gate reproduced exactly (656 images; 556 / 90 / 10 with 1 / 2 / 3 z; sigma = 1 on 18, unit on 66, z rational on 72).
  - KCI PROVED: Z = z + gbar zeta + g zeta^-1, z in O_(v-1), g in Z[zeta_(3^v)], no denominators. A2E PROVED:
    A_v is N(sigma)(1 + e_2(delta/sigma)) = 1. FG1 PROVED (every level): over an image the points are the integral
    points of a genus-1 curve, the twist of the Galois closure of phi(Y) = (Y^3 + (sigma - 1)Y - delta)/(3(Y^2 - 1)).
  - Two-z / three-z: points on one such curve; 6 tangent pairs (N(sigma) = -53), no three-point fibre on one parabola.
  - No producer law could be pre-registered: T1 (18 rows), T2 (60), T3 (lift not a function), T4 (176) of 1334,
    each blocked by a named row. The test on the 584 rows was not run.
  - No kernel file. Verdict: S163 OPEN. Next: 38-i.
- 2026-12-19, session 164 (`work/S/session164.md`). Idea 38-i: CE1 read in the genus-1 fibres; the chord law.
  - RUL, CEF PROVED: at level 1 the cone's lines d Z_beta are the fibres of w = u/z^3 on every C_delta; beta picks the
    pencil member, d the fibre. The (17, 19) fibre over delta = 18: x, -2x, x + R_0, x + 2R_0, x + 3R_0 (MEASURED).
  - CHL / CHL+ PROVED (every level, Weil reciprocity). 60 (level 1) + 1268 (reading) + 504 (pre-registered, 584 rows)
    third points, 0 failures; 28 integral at level 2, 16 new points of A_2 (the manager's four among them).
  - PN6 PROVED: at level 2 the norm-one function u^2/n^3 has degree 6; no ruling off kappa = 0. No level-2 producer.
  - No kernel file. Verdict: S164 OPEN. Next: 39-i.
- 2026-12-19, session 165 (`work/S/session165.md`). Idea 39-i: the level sets and fibres of w = u/ubar.
  - PLN PROVED: the level sets of w are the planes P_beta; a = Phi(1 - z, t), b = Phi(1 + z, -t); degree 6 to the
    images; at level 1 the section is the ruling and its mirror. PRL PROVED: K_1-roots of the 39-i polynomial are
    points on the plane over the same image.
  - 39-i(i) held (pre-registered): 248 test + 518 reading points, no second K_1-root. UHY held (pre-registered): one
    twin point per hyperbola of the unit plane, file and [-5, 5]^6. TPB FALSE AS STATED (N_1(B) = 127, one g, two pairs).
  - No kernel file. Verdict: S165 OPEN. Next: 40-i.
- 2026-12-21, session 166 (`work/S/session166.md`). The goal test: how many points of A_v the window can hold.
  - DSC PROVED: disc O_v = 3^((3^v(2v + 1) - 1)/2) (conductor-discriminant). WCV PROVED (inequality, Rankin with the
    Mellin identity m(s, t)^n): Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5, tending to 0; per-embedding crossover
    v* = 4.07 (m_min = 12.30 against 3^((2v+1)/4)).
  - Level 1: 19 window points of A_1 up to Galois and mirror (10 twin points), the same at N(beta) <= 10^4 and 10^6;
    completeness OPEN. Gate passed within the factor 10 (total 1.15, twin mean 8.4).
  - Estimate (lattice step HEURISTIC): E_v = 21.9, 1870, 4.65 * 10^5, 1.22, 4 * 10^-56; per window twin e_5 =
    2 * 10^-53 against 61 window twins. No contradiction with the record at v <= 3; v = 4 undecided.
  - Pre-registered outcome: against the converging statement from v = 5 as a generic expectation. The converging
    statement and EW (=>) for every v stay OPEN and need a named structure; windowFree and the chain untouched.
  - Idea 40-i answered by the manager (12 lines, D nonzero, no producer line), recorded in `session165.md` section 9.
  - No kernel file. Verdict: S166 OPEN. Next: bandOpen (band twin counts at v = 1..5), then DT2.
- 2026-12-21, session 167 (`work/S/session167.md`). The band step in the kernel: K110 `LineSK110Tooth` (23 theorems,
  built clean, audit 1441 lines, no sorryAx).
  - `deep_two`: an all-deep number below F_v^3 is a prime or a product of two primes +-1 mod N_v. TT both ways: a tooth
    (w = abN + e(a + b) for p+, abN + (b - a) for p-) makes the member composite, and every all-deep composite member
    below F_v^3 is on one. `band_cert`, `band_conv`: in the band an aligned column is a twin column iff w is off the
    teeth. `band_open_iff`: bandOpen v is exactly a twin column of level >= v in (F_v^2, F_v^3); `band_twin_unb`.
  - TZF (`tooth_strip`, `zone_twin`): every tooth lies within o + 1 of its origin o N; an aligned column outside every
    strip is a twin column by construction. Prior art: Brillhart-Lehmer-Selfridge 1975, Theorem 5.
  - The manager's band table recorded (twin columns 32, 180, 1029, 5934, 38967 = aligned off both teeth; bandOpen's
    goal test passed). DT2 FALSE AS STATED at v = 1, 2, 3 (y = 660, 14697, 17640, 629370); holds at v = 4, 5. DSO
    (written): origins of a double strike equal or adjacent; equal origins are integer right triangles, two double
    positions per triangle at every level, oN + h and its mirror oN - h (mirror added in S168; 5-12-13: w = 30N + 13
    is the column 14697).
  - ZAL goal test: aligned zone columns (o <= N/8) 5, 21, 148, 860, 5135 at v = 1..5, all twin columns (0 exceptions),
    estimate within a factor 1.2; v0 = 3.
  - Verdict: S167 OPEN (the band step is closed; the producer of bandOpen is open). Next: ZAL at v = 3, 4, 5.
- 2026-12-21, session 168 (`work/S/session168.md`). The producer tested against the band.
  - K111 `LineSK111TowerBand` (8 theorems, built clean, audit 1449 lines, no sorryAx): `band_tower` (T^j(X) + 1 <
    F_j^3 iff j = 1, X <= 15 or j = 2, X = 3) and `band_twist` (the S-tower: j = 1, m <= 11 or j = 2, m = 2).
  - Closed forms (written): T^d(X) = lambda^(3^d) + lambda^(-3^d), S^d(m) = (mu^(3^d) + mu^(-3^d))/sqrt3, so
    rho_d -> infinity.
  - Own-level law (written): the column T^d(X)/6 has own level v_3(X) + d - 1. T(3^L u), u in {1, 2, 4, 5}, lies
    below F_L^3 at every L. Each level-1 ruling gives a bounded number of own-level band columns per level, all-deep at
    their own level at the rate of chance (7, 2, 2, 0 at L = 2..5).
  - Outcome B, as pre-registered: no construction on the record has depth at a growing level with bounded rho.
    - The A_1 constructions have depth at level 1 only.
    - LMAP gives no point beyond the integer tower (its size law is MISSING).
    - Lifts, chords, planes, short forms and the glue take the pair.
  - WCV holds with F^3 as written (e^-93.4 at v = 5). The gate reproduced the manager's frame exactly.
  - Record points:
    - the manager's check of S167 is in `session167.md` section 9;
    - ZAL held at v = 3, 4, 5 (0 empty segments);
    - DSO (ii) is corrected to two double positions per triangle, oN +- h.
  - Verdict: S168 FACT (the record's constructions read against the band); the producer stays OPEN. Next: OLE, the
    test pre-registered in section 8.5 (six own-level columns at L = 2, 3, 4).
- 2026-12-22, session 169 (`work/S/session169.md`). The coupling of the two members, read across the record's devices.
  - Record: the manager's check of S168 is in `session168.md` section 12. Corrections applied in place: the 7-line
    count (10 signed values, 8 twin; 9 sizes, 7 twin); the estimate beyond L = 5 is 2.4 to 2.5 (HEURISTIC); the child
    of OLE is struck (decided by the kernel); the test of 8.5 is not run (as written it cannot return FALSE AS STATED);
    the shadow is reworded (own-level depth is primality or a two-prime tooth); the cone count replaces sqrt3^L.
  - Gate reproduced: least double-tooth bases 168, 97165, 362947, 934, plus 29, 85438609, 8063391322; 16 twin and 3
    tooth columns of 19; the cone 13, 43, 113-114, 292-293, 720-726 below 10^3..10^7, own level 17, 27, 31, 39-40, 36,
    and the same 19 own-level (S170 record) all-deep columns as the manager.
  - DTA, OLD, MIR PROVED from kernel names; DGB written (Bauer): polynomial producers of depth at v have degree
    divisible by 3^v (C37); C38 (the base for both members is automatic).
  - Ideas: FBD converges (about 0.59/k^2 per base; 15, 3, 1, 0, 0 hits against 12.47, 3.50, 0.71, 0.05, 0.03); PRD
    gives DGB and no twins; MIR is bandOpen in the mirror coordinate. None selected.
  - The unit index is 1 at the eleven prime members (S170 record) of the six OLE columns (65 of 76 members at L = 1, 375 of 376 at L = 2).
  - Verdict: S169 FACT (the devices read together); the coupling stays OPEN. Next: OLE2, the complete solution of
    u pi + u' rho = 2 in Q(zeta_27)^+ at 2970 and 128520 (pre-registered in section 7.5).
- 2026-12-23, session 170 (`work/S/session170.md`). What tells a prime member from a two-prime tooth member.
  - Record: the manager's check of S169 in `session169.md` section 11; eleven prime members of the six OLE columns;
    one-divisibility events 270, 183, 112, 58, 46 (two-event columns 28, 8, 2), reading unchanged; 19 columns; 41-i and
    42-ii struck as run (manager).
  - Gate: hold-out 147 (128 twin, 19 tooth) at L = 2 and 744 (708, 36) at L = 3 reproduced; square condition 0
    exceptions at 1760 prime and 60 tooth members.
  - K112 `LineSK112GearMirror` (6 theorems; audit 1455 lines, 0 sorryAx): GMS, a gear a N + e strikes at the mirror
    offsets +-a of its own column; every composite all-deep member below F^3 is struck so.
  - CLS, ROW, BDN, TSC PROVED (written); FWD written. Separating with 0 exceptions: the square condition and the
    certificate through 6y, both decide only. Tooth share about 1.3 * 3^-L (10/31, 19/143, 36/732, 64/3969, 143/26195);
    tooth gear strike mass 0.315, 0.107, 0.033, 0.0115, 0.0039, summable.
  - Verdict: S170 FACT (the separation is the strikes of G_L); none passes. Next: ZLO, pre-registered in section 7.3.
- 2026-12-29, session 171 (`work/S/session171.md`). The side bound of one leg member, and statement (b).
  - Record: the manager's check of S170 in `session170.md` section 11; ZLO(3..5) COMPUTED, holds (manager); the band
    endpoint w = N - 2 explains the one-column differences; the manager's level-3 goal test of (b) is the gate.
  - Gate in own code (a walk on numbers): 8 trees exact, including B_3 = 542, 327, 9956 at n = 1, 2, 7.
  - PW, WU PROVED: the side tree is the closure of L's proper divisors under divisors and psi(d) = d +- 2. SL1 FALSE
    AS STATED (5 of 14 sides; 1978 of 4991 at level 1), SL2 FALSE AS STATED (every side with Omega >= 3 at the gate;
    2531 of 2676 at level 1). SL3 and WB MEASURED. B_4(1) >= 89319 > t_4 = 1620 (bounded walk).
  - K113 `LineSK113DeepLine` (9 theorems; audit 1464 lines, 0 sorryAx): deep_iff, line_twin, deep_transfer,
    band_line, band_deep, cover_half.
  - Verdict: S171 FACT (the side tree; the split of deepFree); (b) OPEN with no twin content. Next: ZLO(6),
    pre-registered in section 8.2.
- 2026-12-29, session 172 (`work/S/session172.md`). deepLine as the box, the unstick protocol on it, the next statement.
  - Record: the manager's check of S171 in `session171.md` section 12 (K113 rebuild and audit agree, 0 differences; the
    residue route to (b) fails its goal test, COMPUTED; "prime webs" is the union of W(q); ZLO(6) is an instance).
  - The box: deepLine; `line_S_construction.md` section 13 rewritten with levelFree n and the chain kept, each with its
    K113 relation, and reachHalf n beside the box. C44 added (the ray y = 3^j w and its mirror pairs, written).
  - Goal test of deepLine: twin columns of level >= j up to 10^7 are 280557, 93304, 30942, 10367, 3417, 1139, 370 at
    j = 0..6 (COMPUTED), 0.96 to 1.00 of the pair estimate with S = 7.920 (HEURISTIC); t_1 .. t_6 recomputed, 0
    differences; E_j(t_j) = 0.21 to 3.10.
  - Unstick (`unstick_S.md` section 47): line R's FW exception, line Y's (S) without (P) below q^2, and line S's
    S1 = S2 = 0 point at one idea: the covering of the ray window with the gear range free of the level. At q = F_j the
    worst-case run outgrows the window (1.5 to 28 times, fit), at q ~ 3^j ln^2 q it does not.
  - Verdict: S172 OPEN (deepLine); RFW CANDIDATE, pre-registered with T172 (J_j(q), j = 0, 1, 2, q = 5..29; breaking
    instances |J_j - J| > 0.25 J or J_1(29) >= 45). No kernel file.
- 2026-12-30, session 173 (`work/S/session173.md`). The origin object on the ray at every gear at once; the candidates on it.
  - Record: the manager's check of S172 in `session172.md` section 10. RFW stays OPEN and T172 is not run: T172 decides
    no general step, and RFW asks for a run bound below the order of the known bound (RFW(0) is FW, line F).
  - The origin object (WRITTEN; COMPUTED at j <= 6, `session173a.py`): one machine on the u-line, levels as the
    sublattices 6 * 3^j Z through the open origin; the dilation by 3^-j and the period L_q (K95 `strike_class`); the
    Bezout form and class law of the offsets; the division map (0 of 78); the fold (S75 on the ray); the level step
    (0 of 3606). The run from the origin: 33 of 83 struck columns with one real striker, 8 of them teeth above range 29.
  - Candidates: FOLD, ORUN restated; LIFT (3^(L_q) > q^2), HOME (18 M_z + 1 > z^2), COL (count converges, about 3.0)
    fail; ORB (run bound below the known order) and ORL (w_j <= j^3, a required range) pass their goal tests and are
    excluded. C45 added.
  - Verdict: S173 FACT (the origin object); no candidate selected; shadow: the carry (S75). No kernel file. Next object:
    the teeth of the carry at the origin (`unstick_S.md` 48).
- 2026-12-30, session 174 (`work/S/session174.md`). The goal tests of 48-i and 48-ii; the cap law CAP in the kernel.
  - Record: the manager checked S173 independently (`session173.md` section 9); the leg-prime law is written with the
    strict distance (C45).
  - CAP (PROVED, K114 `LineSK114Cap`, 7 theorems, audit 1471 lines, 0 sorryAx): for M >= 361 and 0 < K < M^2 some gear
    p with p^2 <= M does not divide K; the proof gives K >= (floor(sqrt M) + 1)^4 by Bertrand halving. Instances for
    LIFT, HOME and their composition. Threshold exact (333 failing M in 25..360).
  - Goal tests (`session174a.py`, levels 1..6): 48-i(i) the Bezout form restated; 48-i(ii) the carry mass diverges at
    a free range (0.664 to 1.531 at q = 29); 48-ii(i) decided by K95 `meets_pm` (the forced gears block); 48-ii(ii)
    decided by `cap_union`. All four fail. C46 added.
  - Verdict: S174 FACT (CAP, a cap on the constructions through the origin; no rung). Kernel moved (K114). Next object:
    the class-controlled member read against C46 (`unstick_S.md` 49).
- 2027-01-01, session 175 (`work/S/session175.md`). The goal tests of the class door; the unstick protocol on C46's three ways.
  - Record: the manager checked S174 independently (`session174.md` section 8).
  - CL (PROVED, written; C47): for Q >= 5, every prime divisor of u - 1 and u + 1 being +-1 mod Q forces Q | u; at the
    level moduli this is K94 `aligned_three`, `twin_level`. 515 cases at Q <= 120, 0 exceptions.
  - Goal tests (`session175a.py`): (a) the towers fail (K89 `window_tower`; one tower's twin count converges,
    HEURISTIC); (b) the A_v door gives no route (window twins 6, 8, 14, 26, 61, 127 at v = 1..6; tension with the
    generic count from v = 4, 26 against 1.22); (c) no class modulus above N_j on record.
  - Protocol: every idea on the run, the class member and primality is restated or fails its goal test. Shadow: the
    self-strike field of the level, the level's own prime members striking it at +-a mod p.
  - Verdict: S175 FACT (CL, a cap on the class door; no rung). No kernel file. Next: no statement pre-registered;
    open on the part alone: EW (=>) at v = 4, the tooth complex of order 3, the self-strike field (`unstick_S.md` 50).
## Law register

- C1 (R.1.1, PROVED, kernel `GearColumnMutual.mutual_strike_list`). For primes 5 <= h < g:
  h strikes column g and g strikes column h only for (h, g) = (5, 29), (5, 31), (7, 41),
  (7, 43), (11, 13).
- C2 (R.1.2, PROVED, kernel `GearColumnThree.three_teeth`). For a prime h >= 5 and every
  integer p: h divides p(6p - 1)(6p + 1) exactly when p = 0 or +-c_h (mod h), c_h the column
  holding h as a member; the three residues are distinct. Rows 2, 3: one tooth, at 0.
- C3 (R.1.2, PROVED, kernel `GearColumnThree.window_law`). For p >= 7: p, 6p - 1, 6p + 1 all
  prime exactly when no prime h with h^2 <= 6p + 1 strikes p in the three-tooth machine.
- C4 (R.2.0, PROVED for every q >= 185, kernel `GearColumnRun.gc_fails_iff_struck_run`).
  GC_q fails exactly when every p in ((q + 1)/6, q] is struck by a row h with h^2 <= 6q + 1:
  the window lies inside one struck run.
- C5 (R.2.1, PROVED, kernel `GearColumnRun.row_no_two`, `row_run_le_three`). One row alone:
  row h >= 11 never strikes two neighbours; rows 5 and 7 strike the runs jh - 1, jh, jh + 1
  and never four in a row; rows 2, 3 never strike two neighbours.
- Kernel facts of the three-tooth machine (`GearColumnRun`): period and mirror of every row
  and every row set; openings per period prod (h - 3), and 2 prod (h - 3) with rows 2, 3;
  one-way by size for every q >= 7553.
- C6 (R.3, PROVED, kernel `GearColumnRun.stretch_law`). Row h >= 7 newly strikes p in its
  stretch h^2 <= 6p + 1 < h'^2 only where 6p -+ 1 = h m, m prime, h < m, h m < h'^2.
- C7 (R.3.1, PROVED, kernel `GearColumnRun.stretch_map`). In stretch(h), h >= 7: open gear
  column <=> open under the rows below h and not in N_h.
- C8 (R.2.2, PROVED for every pair). Longest struck run of two rows over hk: 8 (5, 7); 6
  (11, 13); 5 for 5 or 7 with 11, 13, 23; 4 for 5 or 7 with any other k >= 11; 3 for 11 or 13
  with k >= 17; 2 for h, k >= 17 (kernel `pair_run_le_two`, `pair_run_two`).
- Gap lemmas (kernel `row_no_gap_two`, `row_no_gap_four`): a row h >= 17 never strikes p and
  p + 2; a row k >= 11 strikes p - 2 and p + 2 only for k = 11, 13, 23.
- Least period (kernel `GearColumnRun.least_period`): d is a period of the open set of rows S
  exactly when prod S divides d.
- C9 (R.2.4, PROVED, kernel `GearColumnRun.pair_generator`, `sparse_row`, `sparse_run`). Row
  h >= 5 strikes x and x + d for some x exactly when h | (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2);
  a row with 6L < h + 4 strikes a run of length L at most once.
- C10 (R.4, PROVED, kernel `GearColumnRun.stretch_length`). Stretch length
  (h' - h)(h' + h)/6, a multiple of 4.
- X (R.6, PROVED, kernel `GearColumnRun.struck_x`, `struck_two_x`, `struck_three_x`, `struck_offset`). With x = 6p + 1,
  row k >= 5 strikes p exactly when x = 0, 1, 2 (mod k); rows 2, 3: x = 1 (mod 12), (mod 18).
- I (R.7, PROVED by argument, reverse direction by the published step Dirichlet 1837; kernel `GearColumnRun.island_exact`,
  `island_lists`, `island_B11`, `island_B13`). Row k never reaches offset i of any stretch exactly when -6i, 1 - 6i, 2 - 6i
  are each 0 or a non-square mod k.
- R (R.8, PROVED, kernel `GearColumnRun.gc_fail_stretch_empty`; F(q) >= 4 by argument). For
  q >= 185, GC_q fails only if every stretch of the window is empty; the window holds
  F(q) >= 4 full stretches (above 2,010,760 by the published step Schoenfeld 1976).
- C11 (R.8.1.2, PROVED by argument). Frame of rows 2, 3, 5, 7: open exactly at p = 7, 13, 17, 23
  (mod 30) with p = 2, 3, 4, 5 (mod 7), 16 classes per 210, gap word 5, 13, 9, 5, 13, 5, 29, 3,
  29, 5, 13, 5, 9, 13, 5, 33. The frame word of stretch h is the window of length L at
  r = ((h^2 mod 1260) - 1)/6, one of 18 starts, each met (Dirichlet 1837).
- M (R.8.1.3, PROVED, kernel `GearColumnRun.law_M_members`). At a frame-open p of stretch h struck by exactly one row
  11 <= k <= h: the two members k does not divide are prime, and the struck member is
  k^(a+1) q^b with b <= 1, q prime >= h'; a >= 1 with b = 1 needs k^2 < h'.
  The covering condition of R.8.1.3 T4 (four stretches from h are empty exactly when every
  frame-open offset j has a row k, 11 <= k <= the row of j's stretch, with h^2 mod k in
  {-6j, 1 - 6j, 2 - 6j}) is kernel `GearColumnRun.covering` (per position:
  `covering_position`; law X on natural numbers: `dvd_iff_mod_x`).
- W30 (R.8.1.5, PROVED by argument). For every prime h >= 43 the offsets j = 0..29 after h^2 lie
  in stretch h; rows 2..23 strike them through h^2 mod 1260 and h^2 mod k; the number of classes
  leaving a set S of frame-open offsets open is prod_k #{nonzero squares mod k outside
  {t - 6j : j in S, t = 0, 1, 2}}.
- PH (R.8.1.7, PROVED by argument). For every prime h and row k: h^2 = (h - k)^2 (mod k); row k
  strikes offset j from h^2 exactly when (h - k)^2 + 6j mod k is in {0, 1, 2}; the closing set
  of offset j for row k in the phase c = h mod k is C_k(j) = {c : c^2 + 6j mod k in {0, 1, 2}},
  of size 2 #{t in {0, 1, 2} : t - 6j a nonzero square mod k}.
- RF (R.8.1.10, PROVED by argument). On offsets j from h^2 (h prime >= 5): row 2 strikes exactly the
  even j; row 3 exactly j = -s_h (mod 3), s_h = 0, 2, 1 as h^2 = 1, 4, 7 (mod 9); row 5 j = 1 (mod 5)
  always, j = 0, 4 when h^2 = 1, j = 2, 3 when h^2 = 4 (mod 5). On law I's B = 13 family they leave 8
  classes mod 30,030 for each class of (h^2 mod 9, h^2 mod 5).
- SL (R.8.1.14, MEASURED, 2256 h in [17, 20,000]; with true gear columns one empty segment, family C at
  h = 17). On a segment of the
  run's length with the run's rows, the first open offset has the same distribution from the start h^2,
  n^2 (n composite), h5^2 and a non-square start (means within 8.3%, paired shares 0.500..0.518);
  each row k >= 5 strikes 3 residues of j mod k at any phase (PROVED).
- OV (R.8.1.19, PROVED by argument; 4,164,600 cases checked). For a row k >= 5 and offsets j, j + d: the
  striker classes C_k(j), C_k(j + d) in h mod k are disjoint unless k divides (6d - 2)(6d - 1)(6d)(6d + 1)
  (6d + 2); when 6d = s (mod k), s in {-2..2}, they share the c with c^2 + 6j in a set of 3 - |s| residues.
- X2, I2, C9-2 (R.9, PROVED by argument; I2 reverse direction by Dirichlet 1837). Two teeth: row k >= 5 strikes
  column c exactly when x = 6c + 1 = 0 or 2 (mod k); it never reaches offset j of any stretch exactly when
  {-6j, 2 - 6j} holds no nonzero square mod k; it strikes x and x + 6d for some x exactly when k divides
  (6d - 2)(6d)(6d + 2).
- WL (R.9.0, PROVED by argument). For q >= 29, W_q holds with T = 2 exactly when some prime g with g^2 + 10
  and g^2 + 12 prime satisfies g <= q < g^2; offsets 0 and 1 after g^2 are struck for every gear g >= 7.
- R2 (R.9.2, PROVED, kernel `TwinStretch.window_of_S2`; Bertrand from Mathlib, `Nat.exists_prime_lt_and_le_two_mul`). For q >= 16 the first prime
  h > sqrt q has h' <= q; a twin pair in (q, q^2] exists unless every twin stretch of a row g with
  sqrt q < g, g' <= q is empty (pi(q) - pi(sqrt q) - 1 stretches).
- C7-2 (R.9.2, PROVED, kernel `TwinStretch.stretch_strike`). In the twin stretch [h^2, h'^2) a column the rows below h leave open is a
  twin or has a member h m, m prime in [h, h'^2/h), the partner prime; row h strikes exactly the latter, at
  most pi(h'^2/h) - pi(h - 1) columns; the stretch holds a twin when the open columns exceed that count.
- MR (R.9.3.1, PROVED by argument; matched on 466 twin rows). At a twin row h = 6n - 1, columns 6n^2 + i:
  row k | n strikes i = +-1/6 (mod k); row h strikes i = 0, -2n; any other row k strikes 6i = -36n^2 -+ 1 and acts
  on -i as on i - 12n^2; per row, the classes with i and -i both missed number k - 2 (k | n), k - 3
  (k | 36n^2 + 1), k - 4 (otherwise).
- TC (R.9.3.1, PROVED, kernel `TwinChain.twins_unbounded`). If every twin pair (h, h + 2) has a twin pair with
  upper member in [h^2, (h + 2)^2), twin pairs are unbounded.
- F1, F2, FL (R.9.4, PROVED; F1, FL and the chain over s in kernel `PrimorialFlip`). Around (6 P_s t)^2, P_s the product of the rows 5..s: a row k | P_s strikes
  column i exactly when k | 6i +- 1, for every t; a row k > s strikes a fixed column i0 (6 i0 +- 1 prime to P_s) at
  the t with 36 P_s^2 t^2 = -(6 i0 +- 1) (mod k), at most four classes; a twin column 6 P_s^2 + i with
  |i| <= (P_s - 1)/2 gives a twin pair in (q, q^2] for every prime q in [6 P_s + 1, 6 P_s'), s' the next prime.
- PX (R.9.4, PROVED by argument). c_k(s') = 36 P_s'^2 = s'^2 c_k(s) (mod k): in the member coordinate u = 6i + e a row's
  struck value moves by u -> s'^2 u from scale s to s'; a row k > s' strikes one column at both scales only when
  (s'^2 - 1) c_k(s) = +-2 (mod k).
- N1, N2 (R.9.4, PROVED by argument). At a twin column i0 of a square centre, a row k dividing d never strikes the
  column i0 + d; a row with 6d = +2 (-2) mod k strikes it only on its upper (lower) member.
- SD (R.9.4, PROVED, kernel `SquareDifference.SD`, `SD_centre`). At a centre M = 6 P t the column i = (1 - a^2)/6 (a = +-1
  mod 6, 1 <= a < M - 1) has lower member M^2 - a^2 = (M - a)(M + a), composite at every t. With F1 these are the
  two t-independent strikes: a fixed prime divisor of 36 P^2 t^2 + c divides P and c; a factorisation over the
  integers needs -c a perfect square. That no other column is composite at every t is OPEN (R.9.4.1).
- NU (R.9.4.2, PROVED by argument). At scale s, row k > s strikes column i at 2 + L(-(6i + 1)) + L(-(6i - 1)) classes
  of the centre index t mod k (L the Legendre symbol, L(0) = 0); at the actual centre t = 1 exactly when
  -(6i + e) = 36 P_s^2 (mod k) for e = +1 or -1.
- PB (R.9.4.4, PROVED by argument). A member 36 P^2 + u with factors a <= b is (6P + j)^2 - y^2, u = j(12P + j) - y^2,
  j = (a + b)/2 - 6P >= 0, y = (b - a)/2; j = 0 exactly for SD; j_min comes from the largest divisor at most sqrt N.
- PBm (R.9.4.5, PROVED). Parabola j hits c_j - Sq_m mod m; (p - 1)/2 of the home-open classes of a home row p; a member
  N is reached by (p + (N/p))/2 classes of j mod an odd prime p not dividing N.
- NS (R.9.4.5, PROVED). At most one point per j once Q_j > (1.5P - 2)^2 + 3P - 2; every point is u = ab - 36P^2 with j in
  I_a, centred at (6P - a)^2/(2a), length (3P - 2)/a.
- RR (R.9.4.5, PROVED). j odd iff u = 1 mod 4; lower members only on j = 0 mod 3, upper only on j != 0 mod 3.
- CW (R.9.4.5.2, PROVED by count). Share of j mod a home row p: (w_up + w_lo)/(2(p - 1)(p - 2)), member and partner
  both home-open.
- DT (R.9.4.6, PROVED). j < J1 iff a > 6P + J1 - sqrt(Q_(J1) - u); a1/P -> (sqrt 153 - 3)/2.
- TR (R.9.4.6, PROVED, kernel ParabolaBundles.tr_one, tr_unique_j, tr_bundle, tr_step, tr_skip). An odd a > 3P - 2
  strikes the period at most once, at u = 2ja - d^2, d = 6P - a; skip rule mod 3 and the home rows plus the partner.
- M6 (R.9.4.6, PROVED). Parabolas on the upper and lower member of one column differ by 1 or 5 mod 6.
- AB (R.9.4.6, PROVED). Adjacent parabolas share a column only via t (2y + t) = 12P + 2j + c, once per (t, c).
- Kernel for NS and RR: ParabolaBundles.at_most_one, step_two, rr4, rr8, rr3 and the integer corollaries.
- GK (R.9.4.6.1, PROVED). t (y + y') = k(12P + j + j') - 2; one column per (k, t); landing root z* in closed form.
- LM (R.9.4.6.2, PROVED). The lower member next to an upper strike (j, y) lies on parabola j - k iff y^2 - M(k, j) is a
  square, M(k, j) = k(12P + 2j - k) - 2; for j odd k = j(y - 1) mod 4.
- TL (R.9.4.6.2.1, PROVED, kernel TransposeBundles). Lower top-struck through k iff M(k, j) = t s, t + s = 2y, top
  conditions; band = pairs of M with half-sum in W_j.
- BP (R.9.4.6.2.1, PROVED). t/sqrt|M| = sqrt((y - y')/(y + y')); |k|/sqrt|M + 2| <= sqrt((1.5P + 2)/(12P)).
- T (R.9.4.6.2.1, PROVED). (x, y; x', y') -> (x, x'; y, y') exchanges factors and gaps; an involution.
- Kernel for GK: TransposeBundles.gk_relation, gk_one; for L2, L3: l2, l3_two, l3_one, l3_five.
- TO (R.9.4.7, PROVED). Top-open columns = home-open columns with neither member in the admissible top images.
- F2 (R.9.4.7, PROVED). The column below an SD column is struck by row 5 at every s.
- SM (line M, PROVED). Identity on columns, rows {5..Q} -> {5..y_m(Q)}: carries open sets, least prime factors,
  placement and twins of turn m of Q. SM-C7: C7-2 on side A is a double strike (h, m').
- RE (line M, PROVED). Turns of rung y reach its window exactly at the columns with 12k >= y^2 + 3.
- WK (line M, PROVED). The turns of one Q are a walk: phases -mQ mod p stepped by -Q, rows joining at m_p.
- SO (line M, PROVED, sufficient). mQ = m'Q' (mod 6 P_y) plus absorption of the rows between the rungs: one
  segment of the periodic machine {5..y}. N3: carried to the successors iff Q = Q' (mod 6 P_y).
- TSG (line M, PROVED). Twins of turn (Q, m) = segment of {5..y_m} at offset mQ mod 6 P_(y_m), length Q.
- DMP (lines M, P, PROVED). SO = F1 on centres; tracked walks = chain of centres; joining rows = rows (s, y*];
  R.9.4 = the joining rows do not strike every opening; M3 = FL placement.
- JR (line M, PROVED). Carried past the joining row p iff n avoids two classes mod p; C7-2 form inside the stretch.
- Kernel for RE, WK, SO: MapWalk.reach, wk_shift, wk_align, wk_join, so_dvd, so_align, so_open.
- VX (line V, PROVED). Twin in [g^2, g'^2) iff the real vector leaves a blind offset in [1, L - 1]; column L blind iff
  g'^2 - 2 prime. V's steps = JR's walk at the prime squares.
- VR (line V, PROVED rules; MEASURED reach g = 5..29). Covering C, record route R, universal blind class U; U for the
  real-shaped family S_g at g = 5..17.
- VL (line V). Lifts: in S_g the real class is R = g, others R_6 >= 5g (PROVED); no failing R_6 <= g'^2 (MEASURED,
  g = 17, 29, 37 to 2 x 10^7).
- VC (line V, MEASURED). Gear 5 in every minimal cover of every failing vector (g = 17, 29).
- CA (line V, PROVED bound). |U| > capacity of the remaining gears (<= 2 per gear above L - 1) makes U safe.
- CA17 (line V, PROVED by the automaton). For g = 5..17 every state of S_g is capacity-safe from gear 7 on.
- CRT (line V, PROVED). Every squared vector is the square of some integer: a residue-decided statement is a
  statement about a class (holds for the family or is a survivor count); the real vector differs only by size.
- PL0 (line Y, PROVED). No Jacobi symbol of a fixed polynomial in N to a fixed modulus equals lambda at every member.
- CF (line Y, PROVED). The factor parity of the digit polynomial equals lambda at primes and on carry-free products.
- VF (line Y, PROVED b >= 3, MEASURED b = 2). Nonconstant factors of f_N are worth more than 1 at b; r(f_N) <= Omega(N).
- HC (line Y). h = Omega - r >= 0; carry-free gives h = 0; the converse fails (35 base 2, 217 base 6).
- VF (line Y, PROVED for every b >= 2; replaces the earlier entry). Nonconstant factors of f_N are worth more than 1 at b.
- P3 (line Y, PROVED). Free of the rows up to the cube root: prime iff lambda = -1. Twin column = (S) and (P).
- CK (line Y, PROVED; Pocklington, Morrison, BLS). The index 6k certifies 6k + 1 (N - 1 test) and 6k - 1 (N + 1 test).
- TW (line Y). The integer tower's requirement: h = 0 at both members at every level; Capelli gives irreducibility only.
- CI (line U, PROVED). N = M K in base 2: f_M f_K = f_N + (2 - X) c(X), c the carry polynomial; pc(M) pc(K) = pc(N) + c(1);
  beta(M) beta(K) = beta(N) + X cbar over F_2; c = 0 iff cbar = 0 iff carry-free.
- CS (line U, PROVED). For M odd: beta(M) divides beta(M K) iff beta(M) divides cbar.
- XC (line U, PROVED). (6k - 1) XOR (6k + 1) = 2^(v+2) - 2 and pc(6k + 1) - pc(6k - 1) = 1 - v, v = v_2(k).
- X1 (line U, PROVED). X + 1 divides beta(N) iff pc(N) is even; a carry-less twin column needs v_2(k) odd.
- FW (line S; MEASURED q = 5..29 on full periods, to 67 on the cards; OPEN for every q). J(q) < W(q); gives a twin in
  the window (PROVED; kernel `windowStatement_of_maxGapHyp` on the cards).
- JL (line S, PROVED; parts in the kernel on the cards: `TwoTeeth.kill_spacing`, `MergeLaw.interior_gap_mod`,
  `WordLegal.chain_iff_word`, `AnchorChain.phase_bijective`). A struck run of M + p' is t + 1 complete consecutive
  struck runs of M joined by t strikes of p' on the teeth +-m; inner runs 2m - 1 or p' - 2m - 1 (mod p'),
  alternating; each maximal chain once per starting tooth; J(M + p') + 1 = the longest chain.
- LC (line S, OPEN; equal to FW at the next row). Every chain of consecutive openings of the rows 5..q with inner
  openings on the teeth of q' has length at most W(q').
- JL part 3 (corrected, session 48): a chain is joined once per period for each starting tooth for which it is
  maximal; maximality depends on the starting tooth.
- EL (line S; FALSE AS STATED at q = 29: lap 30, a = 7, 77 against 73, session 49; replaced by EL'. At q <= 23 it
  holds at every lap: PROVED q = 5, 7, 11, 13; owner's run E at q = 17, 19, 23, 0 exceptions). For every lap n > q and every tooth distance a, the longest stretch of the machine 5..q
  whose interior openings lie on a comb {x, x + a} + nZ is at most F(q) + n. Forced for n > 2 F(q) (PROVED: interior
  gaps are old gaps below n/2, so at most two kills). Contains the budget inequality at every ladder step.
- Budget inequality off the ladder (owner's run C, session 48; MEASURED, 249 steps). New row above every old row:
  120 steps, 0 violations. FALSE AS STATED for two-tooth machines in general: (7, 11, 17, 19) + 5, F 8 -> 21.
- EL' (line S, session 49; third hypothesis measured necessary in session 50: the old rows' teeth a third of the
  period apart; PROVED q = 5, 7, 11, 13; MEASURED q = 17, 19, 23, 29 on every admissible lap to
  2 F(q), 0 exceptions, closest -1 at (23, 27) and -9 at (29, 31); OPEN for every q). For every lap n > q that
  shares no prime factor with a row 5..q, and every tooth distance a, the longest stretch of the machine 5..q
  whose interior openings lie on a comb {x, x + a} + nZ is at most F(q) + n. Contains the step F(q') <= F(q) + q'.
- EX1, the one-row exchange (PROVED, every machine; session 49; not new: the deletion ladder D02.b.7 read on the
  machine without row p, corrected session 50). For an opening o with neighbours o- < o < o+ and
  a row p: the last column of (o-, o) that p alone strikes (o- if none) and the first such column of (o, o+) (o+
  if none) are at most F apart. Proof: a translation by a multiple of P/p moves the comb of p alone onto o.
  Consequence: a stretch of two gaps longer than F holds, for every row, a column that row alone strikes.
- Lift (PROVED; the deletion ladder of card D02.b.7 taken one row at a time, not new; corrected session 50). F_(k+1)(M) <= F_k(M + p') for every prime p' outside M; F_2(q) <= F(q').
- Comb action of a row (PROVED, session 49). A row p that does not divide the lap n strikes exactly two of every p
  consecutive positions of each tooth class x + nZ; a row that divides n strikes every position of a tooth class
  or none.
- S1 (line S, slice 1 of EL'; PROVED q = 5..29; MEASURED q = 31..53 from the exact F_2 of the cards
  (F_2 - F = 10, 2, 12, 13, 16, 14 against 32, 41, 43, 47, 48, 54) and q = 59, 61 from the lift and the ladder, 0
  exceptions;
  OPEN for every q). Two consecutive gaps of the machine 5..q sum to at most F(q) + n for every lap n > q that
  shares no prime factor with a row. Open at: two adjacent gaps both longer than n.
- EXL (FALSE AS STATED at q = 29, session 49; holds at q = 5..23). "Every stretch of two gaps has a row whose
  one-row exchange loses at most q." Refuting instance: machine 5..29, hit 219,896,045, gaps 35, 20, best window
  23 (row 13), loss 32.
- Class machine T_n (PROVED, session 50). Along a class x + nZ of a lap n that shares no prime factor with a
  row, the machine 5..q is the two-class machine with the same rows and tooth distances a_p / n (mod p); every
  two-class machine on the rows 5..q is T_n for some n mod P. At n = q' it is the axis of the cofactor.
- Forced range by slice (PROVED, session 50; owner's M is the case n > F_2). A stretch with t hits is t + 1
  consecutive gaps, so slice t of EL' holds at every lap n >= F_(t+1)(q) - F(q).
- Mirror centre (PROVED, session 50). The column (P + t)/2, t odd, is open iff (3t - 1)/2 and (3t + 1)/2 have
  no prime factor in 5..q; (P - 1)/2 and (P + 1)/2 are open for every q.
- EL* (FALSE AS STATED, session 50). "EL' holds for every two-class machine on the rows 5..q." Refuting
  instance: rows 5, 7, 11, tooth distances (2, 2, 5), F = 8, lap 12, word 2, 5, 7, 8: 22 against 20. 119 of 4,554
  machines run. So EL' has a third hypothesis, H3: the old rows' teeth a third of the period apart.
- BRICK* (line S; MEASURED q = 5..17 on all 1,658 two-class machines, q = 19 on 2,880 of 12,960, q = 23 on 16; 0
  exceptions; OPEN). F_2 - F <= n_min(q) for every two-class machine on the rows 5..q. Largest hole 2, 4, 7, 11,
  14, 19 against 6, 8, 12, 16, 18, 23.
- S2* (FALSE AS STATED at q = 17, session 50). "F_3 - F <= n_min(q) for every two-class machine on the rows
  5..q." Refuting instance: rows 5..17, tooth distances (2, 1, 4, 5, 4), F = 17, F_3 = 37, 20 against 18.
- BUD_k (session 50). "F_k(q') <= F_k(q) + q'." Holds at depths 1 to 5 at every step to 29; FALSE AS STATED at
  depth 6: 19 -> 23, F_6 = 50 -> 77.
- Thresholds of the step on the laps that share no row (MEASURED, owner's N and session 50): the step holds
  from lap 4, 8, 9, 16, 12, 16, 18, 24 on at q = 5..29.
- Count form of FW (line S, session 51; card docs__covering-bound-route). N(L) = sum over the gaps of
  max(0, g - L); FW(q) is N(W(q)) = 0; hazard h(L) = (N(L) - N(L+1)) / N(L) = 1 / (mean of what is left of a gap
  that has passed L columns). N(L) is even for 1 <= L < P (PROVED, mirror).
- NC (the lemma in its step form; line S, OPEN; MEASURED q = 5..29, card to the row 31, 0 exceptions).
  h(L) >= d at every L; the same as N(L + 1) P <= N(L) N(1) (B at b = 1) and as "what is left of a gap is on
  average at most a whole gap". PROVED at L = 1 (D1), and at L = 2, 3 on the card. Session 57: in two teeth at
  every L FALSE AS STATED for every q (theorem Z2: every machine with 59.5 <= ln q <= 93.5, some L <= 10^9 + 1),
  with the lemma at every L and B.
- Theorem A2_R and lemma K2 (PROVED, session 57, two teeth). Any set R of rows in phase: E z^X >= (1/prod R)
  z^(C_R delta_R), delta_R = prod outside R of (1 - 2/p); the gate L K(rho d_q, kappa d_q) > ln prod R. K2: rows
  above m, no phase on two columns of V (every row p >= 3L + 1 on a window of L): (1 - delta e^s)^v -
  exp(-(m - 1) s / 2 + 2 (e - 1) v) <= P(V all struck).
- Theorem Z2 (PROVED, session 57). N_q(L)/P_q >= (1/P_y)[(1 - (d_q/d_m) e^s)^(C d_m / d_y) -
  exp(-(m - 1) s/2 + 2 (e - 1) C)], 3L <= m < q. Instance: centred L = 10^9 + 1, y = 28,109, C = 20,410,209,
  rho = 0.85866, m = 2^j 3L: N(L) > P (1 - d)^L for every machine with 59.5 <= ln q <= 93.5.
- Twin band classes (session 57). Identity (PROVED): for 6L + 1 < nextprime(y2)^2 each of 6n -+ 1 is a y1-smooth
  number times 1 or one prime above y2. MEASURED: rho 0.55113 ((251, 1,000,003], L = 5,270,462), 0.61391
  ((631, 9,999,991], L = 166,666,666), the squares of the one-tooth rho of the same numbers within 1 per cent.
  Theorem B in two teeth (PROVED): every kappa > 0 exceeded on every large machine.
- The covering deficit (one tooth, session 57, MEASURED 2..13 to 2..23, 527 cells). D = R + U + SF; every band
  class obeys the lemma from q to its first empty length (least slack 3.68); need < 0 at every cell; SF
  carries most of D.
- G(q) (line S, owner, session 51; OPEN for a >= 1). N(a + q) <= rho N(a), rho = exp(-ln P / floor(W/q)); gives
  FW(q). MEASURED q = 17..29 (largest ratio at a = 0). PROVED at the pasts with a d <= 1 - chi(q) for the q of
  the first lap.
- B (owner, session 51). "N(a + b) P <= N(a) N(b) for a, b >= 1." FALSE AS STATED at q = 7: (2, 2), 64 against
  70. MEASURED q = 11..29, 0 exceptions, closest 1.035 at (1, 2).
- D (PROVED for every machine, session 51; owner's statement). If no row has a phase that strikes both a column
  of S_1 and a column of S_2, then P(S_1 and S_2 all struck) <= P(S_1 struck) P(S_2 struck). Any rows, any
  strike sets, any phase laws. Prior art: Joag-Dev and Proschan 1983.
- E (PROVED, session 51; owner's statement). h(L) >= d_up(L) pi_L; the rows with no shared phase between the
  run [0, L) and the column L are exactly the rows above 3L + 1.
- PH0 and the need identity (PROVED, session 51). A phase that strikes no column of the run has at most its
  share given the run. s_p(L) - 2/p = n_p(L)(lambda_p(L) - 2/p), n_p the share of the runs in which p has a
  column of its own; r_p = 1 - n_p at the rows above 3L + 1.
- R1 (PROVED, session 51). Delta_R(S) = c_R(S) c_R({L}) - c_R(S u {L}) = (1/p) sum over the phases of p that
  miss L of Delta_(R-p)(S minus the strikes of p) + (2/p) d_(R-p) c_R(S)(1 - r_p).
- First lap (line S, session 51). N(q)/P <= Var X / (q d)^2 with the exact variance of the pair law (PROVED);
  Var X <= q (C_q - d^2), C_q = prod (1 + 4/p^2) < 1.4174 (PROVED). N(q) <= rho P: MEASURED at q = 17..29 on
  the period and at 7,867 and every prime 7,993..9,999,991 by the exact variance; PROVED for q > 10^7 with two
  published estimates; OPEN at the 995 primes 31..7,963 other than 7,867.
- RS (FALSE AS STATED, session 51). "After a struck run every row strikes the next column at most at its share
  2/p." Refuting instance: machine 5..13, L = 7, row 7: 32 of 104 runs against 29.7. MEASURED for the rows
  longer than the run: 256 cells at q = 7..23, 0 exceptions.
- CH (FALSE AS STATED, session 51). "In the chain every row misses the next column at least at its share."
  Refuting instances: increasing order, machine 5, 7, L = 2, row 7 after row 5 (2 of 6 against 2/7);
  decreasing order, machine 5..13, L = 8, row 11 after row 13 (10 of 52 against 9.45).
- BF(kappa) (line S, OPEN, session 51). In the chain every row strikes the next column after a struck run at
  most (1 + kappa) times its share, one kappa < 3/2; gives h(L) >= prod (1 - 2(1 + kappa)/p) and G(q) from some
  q on. MEASURED q = 7..23: least chain factor 0.833 (40 runs), 0.853 with 1,000 runs or more.
- OnePrimeWalk (PROVED, kernel `OnePrimeWalk.home_open`, `mirror_open`, `first_open_prime`, `walk_lands`;
  session 52, owner). One tooth: column 1 and column q# - 1 are open; the first open column after 1 is prime
  and above q; for q >= 3 it exists below q# and is the least prime above q. Prior art: Euclid, Eratosthenes.
- C0 (PROVED for every q >= 5, session 52). P (1 - d)^W(q) < 1: the rate W (-ln(1 - d)) / ln P is at least 1.064
  (q = 19) to 97 and at least 1.746 from 101 on (two published estimates). The lemma at L = W gives FW.
- G_l (owner, session 52). N(a + l) <= rho_l N(a), rho_l = exp(-ln P / floor(W / l)), gives FW for any lap l.
  First lap: full period to 29, exact count 23..79, exact variance 79..60,000 (best l 18 to 120), proved bound
  from 50,891 to 10^7, proof above 10^7. No l reaches the need by the variance at 15 primes 7..73.
- M1 (the mean law). Sum over j <= L of (R_j - 1) <= 0. One tooth: PROVED for every q and L (session 52):
  S(L) = - sum over the even g | q# of (g / phi(g)^2) prod over the rows not in g of (1 - 1/(p - 1)^2) {L/g}.
  Two teeth: "at every L" FALSE AS STATED (rows 5, 7, 11, L = 77, S = 77/3645); on L <= q MEASURED to q = 59,999,
  0 above zero, exact zeros at (5; 5) and (5, 7; 7); OPEN.
- Pairs a multiple of r apart (PROVED, one tooth, session 52). For a prime r that is not a row of M and every
  L: sum over j <= L, r | j, of R_j <= (1/r) sum over j <= L of R_j.
- One row's comb (PROVED, two teeth, session 52). From a tooth of row p the k-th next tooth is at least k p / 4
  away: W_p(L) <= 4L/p. For two or more rows it fails (rows 5, 7: comb {0, 5, 7, 12} mod 35, 3 against 2.29 at
  L = 5).
- GF (owner, session 52; OPEN for every L). E z^(X_L) <= (1 - d + d z)^L for every L and z >= 0. MEASURED
  L <= 178 on fifteen machines (one tooth to 2..19, two teeth to 5..23), on grids and by integer certificate
  (X_L below the binomial in the convex order). PROVED for every q at L <= 46 (one tooth) and L <= 10 (two
  teeth), and at every L for the rows 5, 7. Session 57: two teeth "at every L" FALSE AS STATED for every q:
  5..10,007, L = 16,688,339, z = 0.87416, the class of the rows up to 3,559 above (1 - d + d z)^L by e^464.41;
  and at z = 0 by theorem Z2.
- Closure of GF (PROVED, session 52; owner's argument). R = T u U, no row of U with a phase on two columns the
  rows of T leave open in the window: E_R z^X <= E_T w^X, w = 1 - d_U (1 - z), for every z >= 0.
- C3, the row with a shared phase (PROVED, session 52). E_(M+r) z^X = E_M w^X - E_M IS + E_M SH,
  w = z + t(1 - z)/r; IS >= 0 the surplus of independent strikes; SH >= 0, zero exactly when no phase of r
  strikes two openings of the window.
- IND. "E_(M+r) z^X <= E_M w^X for the top row r on the rows below, every L, z >= 0." IND at every top row
  gives GF. One tooth: MEASURED r = 3..19, 0 of 58,400 cells; OPEN. Two teeth: FALSE AS STATED at the row 7
  on the row 5 (L = 10, z = 3/4: 101677/2409451520); MEASURED at the top rows 11..23, 0 of 55,840 cells.
- PAIR(z) (one tooth, session 52). In a window of L columns, 2r < L <= 4r, the pairs of openings of M 2r apart,
  weighted by z to the count of the other openings, are at most 1/r of all pairs weighted the same. PROVED at
  z = 1; MEASURED at z = 0.25, 0.5, 0.75 (ratio at most 0.581, top rows 5..19); OPEN for 0 < z < 1.
- SD, H (owner, FALSE AS STATED, session 52). SD: rows 5, 7, L = 5, k = 2 (0.600 against 0.686). H: rows 5, 7,
  L = 7, k = 2; one tooth rows 2..13, L = 84, k = 12.
- OS, the open-against-struck law (owner, session 53; as a law for every q FALSE AS STATED, session 54:
  q = 7,559 at L = W; the bounded ranges below stand). T_k = d E[L - X; X >= k] -
  (1 - d) E[X; X >= k + 1] >= 0 for every k. MEASURED in integers: one tooth to 2..23 (L <= 180), two teeth to
  5..29 (L <= 80), 0 exceptions but the rows 5, 7 (FALSE AS STATED there: (L, k) = (11, 5), (12, 5), (15, 7),
  (17, 8), (18, 7)). PROVED at every L on the machines 2..2 to 2..13 (one tooth) and 5, 5..11, 5..13, 5..17 (two
  teeth), and for every q at L <= 58 (one tooth) and L <= 10 (two teeth).
- SB, TS (owner, session 53). SB: U_k = L d P(X >= k) - E[X; X >= k + 1] >= 0; TS: sum T_k z^(k-1) >= 0 at z >= 0.
  PROVED: OS gives SB; OS gives TS; TS gives GF at every z >= 0; SB gives E z^X <= exp(-L d (1 - z)); TS at every
  L for the rows 5, 7. At L = W: OS or TS gives FW at every q, SB at every q but 7, 13, 19.
- (I1), (I2) (PROVED, session 53). (1 - d + d z) G' - L d G = (1 - z) sum T_k z^(k-1);
  G' - L d G = (1 - z) sum U_k z^(k-1).
- OS through a row (PROVED, session 53, both teeth). Easy row:
  T'_k = (1 - (k+1) theta) T_k + k theta T_(k+1) + d theta^2 k [(k+1) a_(k+1) + (L - k) a_k], and OS passes.
  Independent row: T(z) becomes (1 - theta)^2 T(w). One period: T_k at L + P = T_(k-A) at L +
  d (1 - d) P a_(k-A). Any row: the easy right side plus
  (1/r) { d'(L - k) V_k - [d'(L - 2k) + k + 1] V_(k+1) + k (1 - d') V_(k+2) }.
- UB (line S, OPEN, session 53). First shared range of one tooth:
  [d'(L - 2k) + k + 1] nu_(k+1) <= (r - k - 1) T_k + k T_(k+1) + (d/r) k [(k+1) a_(k+1) + (L - k) a_k]; with it OS
  passes through the top row there. MEASURED: top rows 7..23, 2,392 cells, 0 exceptions, largest 0.8025 (r = 7,
  L = 21, k = 3), always at k + 1 = the least count.
- Count by count and PAIR(z) at small z (FALSE AS STATED, owner, session 53). "E(N_2 | X = k) <= C(k, 2)/r":
  M = 2, 3, 5, r = 7, L = 20, k = 4 (1.1667). "PAIR(z)": the same cell at z = 1/1000 (1.1582).
- Theorem A, aligned classes (owner's A1 in class form; PROVED, session 54). Machine q, y <= q: on the starts
  s = c (mod P_y) the mean count is (d_q/d_y) X_y(c); G_q(z; L) >= G_y(z^(d_q/d_y); L) >= (1/P_y) z^(X_y(c) d_q/d_y)
  for z > 0. X_y = Phi(L, y) on the window after a multiple of P_y, 2 Phi(h, y) on the window -h..h about it.
- The gate (PROVED, session 54). A class of share 1/P_y with mean count rho L d_q exceeds exp(-L d (1 - z)) at
  z = rho when L d_q (1 - rho + rho ln rho) > theta(y), and (1 - d + d z)^L when L K(rho d_q, d_q) > theta(y).
  Any new law for every q is put on this gate first (owner).
- The step of rho (PROVED, session 54). rho(L, y) = Phi(L, y)/(L d_y); rho(L, r) = rho(L, r-)(1 - beta_r/r)/(1 - 1/r),
  beta_r = r Phi(L/r, r-)/Phi(L, r-), the band factor of the card anchor_window (D07.b.5). MEASURED: the
  one-tooth live factor at rows to 4,999 equals the card's two-teeth values within 0.02 in every band.
- Lemma K, theorems F and Z (PROVED, session 54). Rows with no phase on two columns of V cover V with
  probability between (1 - delta e^s)^v - P(S > s) and (1 - delta)^v. For L - 1 <= m < q:
  G_m(1 - (d_q/d_m) e^s; L) - exp(-m s + (e - 1) L) <= N_q(L)/P_q <= G_m(1 - d_q/d_m; L). With a class of y:
  N_q(L)/P_q >= (1/P_y)[(1 - (d_q/d_m) e^s)^(C d_m/d_y) - exp(-m s + (e - 1) C)], C = 2 Phi(h, y), L = 2h + 1 <= m + 1.
- The lemma and the step law at every L, one tooth (FALSE AS STATED, session 54). "N(L) <= P (1 - d)^L for
  every q and L": every prime q with 231 <= ln q <= 501, L = 1,000,000,001 (y = 12,983, C = 54,862,052,
  m = 64,000,000,000): N(L) >= e^34,057 P (1 - d)^L. "h(L) >= d at every L": the same q, some L <= 10^9.
- GF, convex order, TS, OS, SB, the exponential form as laws for every q (FALSE AS STATED, session 54; owner's
  A1, sharpened). Binomial form at L <= W(q): q = 7,559 (window of 9,521,819 columns about a multiple of
  P_1153, z = 0.937636, above by e^2.282). Exponential form: q = 8,017 (e^0.105), q = 10,289 one-sided (e^1.625).
  On one machine at every L: 457 (L = 343,842,867, z = 1.005551), 739 (L = 8,736,007, z = 0.954702). At L = 4q:
  q = 9,999,991. MEASURED on the machines to 2..23: 0 exceptions.
- IND for every case and tilt, one tooth (FALSE AS STATED, session 54). With GF on the row 2 it gives GF on
  every machine; one of the cases (2..r-, r), r <= 739, fails at L = 8,736,007 at the tilt
  1 - 0.045298 d_739/d_r; which one is OPEN. MEASURED: 0 exceptions on the grids of sessions 52, 53.
- The chain (owner's A4; PROVED as a frame, session 54). z_r = 1 - d_q/d_r, g_r(L) = E z_r^X on the rows up to r;
  IND at the cells (r, z_r, L): g_r <= g_(r-); with the row 2 alone, N(L)/P = g_q(L) <= (1 - d_q)^L. MEASURED: tops
  5..23, every L <= L*: 2,334 cells, 0 exceptions; the gate at top 49,999, L = W and L* = 933,651: 0 of
  13,171,277 cells broken, least margin 2,910.87. "The chain at every length": FALSE AS STATED (tops with
  ln q >= 63; ln q = 232, r = 12,983, L = 1,000,000,001: the claim g_r <= (1 - d_q)^L fails by e^120,908).
- (I3) and the recursion of D (PROVED, session 54). D_k(L) = P(X_L <= k, next column open) - d P(X_L <= k);
  (1 - d + d z) G_L - G_(L+1) = (1 - z)^2 sum D_k z^k. Easy row: D'_k = (1 - (k+2) theta) D_k + (k+1) theta D_(k+1) +
  d theta^2 (k+1) a_(k+1). Independent row: sum D'_k z^k = (1 - theta)^2 F(w). Period: D_k(L + P) = D_(k-A)(L). Any
  row: plus theta { VY_(k+2) - VY_(k+1) - mu_(k+1) - d'(V_(k+2) - V_(k+1)) }. For D_0 the easy line holds at every L
  while no gap of M is a multiple of r.
- DK and NC at a tilt (owner; FALSE AS STATED, session 54). DK: 2..7 at (L, k) = (30, 7); 2..23 at (82, 6). NC at
  a tilt: 2..11, L = 228, z = 1/20. PROVED: DK passes an easy row; DK at every L <= 57 on the machine of the
  rows 2 and p <= L/2; NC, the step law, at every L <= 57 for every q.
- FL (line S, OPEN, session 54). N(L) <= P (1 - d)^L for q <= L <= L*(q) (every row strikes a column of every
  window); the walk uses L = L*(q). Next test: the gate on these lengths for every top (FG). MEASURED
  (session 55): the gate holds at every length q/100 .. L*(q), tops 101 to 10,000,019, 0 broken cells.
- Cut-share statements (owner, session 55). LEM(kappa): N(L) <= P (1 - kappa d)^L; GF(kappa): E z^X <=
  (1 - kappa d (1 - z))^L, 0 <= z <= 1; NC(kappa): h(L) >= kappa d; EXP(kappa): E z^X <= exp(-kappa L d (1 - z)); each at
  every L. FALSE AS STATED for every q at every kappa >= 0.895 (PROVED, explicit instances: the machine y at
  L = y^2, and Z), and at every kappa above e^gamma / 2 = 0.8905 with its own threshold. OPEN at kappa = 7/8: no
  class exceeds GF(7/8), EXP(7/8), LEM(7/8) at L <= y^2 (Proposition R, PROVED) or on the grid to 10^9
  (MEASURED; the grid's thresholds 0.94157, 0.94206, 0.95388). Session 56: FALSE AS STATED at every kappa > 0
  (theorem B, the band classes): GF(7/8), EXP(7/8) at L*(q) for every machine with 33 <= ln q <= 200; LEM(7/8)
  for every machine with 120 <= ln q <= 121 at L = e^46.04. Proposition R and the bound 7/8 hold for the classes
  of theorems A and Z only.
- Theorem A_R (PROVED, session 56). Any set R of rows in phase (s = 0 modulo R): E z^X >= (1/prod R)
  z^(C_R delta_R), C_R = the columns with no row of R as a factor, delta_R = the product of (1 - 1/p) outside R.
  For a band (y1, y2]: rho = C d_y1 / (L d_y2), cost = theta(y2) - theta(y1).
- The identity of a band (PROVED, session 56). For L < nextprime(y2)^2, C = Psi(L, y1) + sum over the
  y1-smooth s <= L / y2 of (pi(L/s) - pi(y2)). Checked on five exact counts to 10^9, 0 differences.
- Theorem Z_B (PROVED, session 56). N_q(L)/P_q >= (1 / prod of the band)[(1 - delta_1 e^s)^(C d_y1 d_m / d_y2)
  - exp(-m s + (e - 1) C)], L - 1 <= m < q, y2 <= m, delta_1 = d_q / d_m.
- Theorem B (PROVED, session 56). For every kappa in (0, 1], every machine q >= Q(kappa) has a band class above
  EXP(kappa) and GF(kappa) at L = q floor(y1^(kappa/4)), y1 = exp(ln q / (4 ln ln q)) (Rankin's bound for the
  smooth part), and at L*(q) (band up to L*/ln^2 q); with Z_B, LEM(kappa) and NC(kappa) are exceeded at lengths
  below q.
- The chain cells at L*(q) (FALSE AS STATED, session 56). E_r z_r^X <= (1 - d_q)^L at L = L*(q): broken by the
  band (r^0.35, r] at the row r = q^0.97 for every machine with 425 <= ln q <= 425.4 (and on every interval
  [x, 1.001 x], x = 425..3,000 by 25).
- The conditional step with shared phases (PROVED, session 56). Given which rows strike which of c_1 .. c_(i-1),
  c_i is struck for certain if a striking row holds c_i in its class; otherwise it is missed with the product,
  over the rows striking none of them with the class of c_i new, of (1 - 1/(p - k_p)). Enumerated on 2..13,
  2..17, 2..19: 181,623 cells, 0 differences. At L >= q it bounds nothing away from 0 and 1 by itself; the
  covering deficit against the independent covering is OPEN (measured ratio at most 0.0931 on 2..13 to 2..19).
- B1 closed forms (PROVED, session 55). A class of share 1/P_y with rho = X_y / (L d_y) exceeds GF(kappa) at a
  tilt in [0, 1] exactly when rho < kappa and L K(rho d_q, kappa d_q) > theta(y); EXP(kappa) exactly when rho < kappa
  and L d_q kappa I(rho / kappa) > theta(y); both rise with d_q (worst q = y). Z exceeds LEM(kappa) only when
  rho (1 + x/2) < kappa / (1 - kappa d_q) - theta(y) / (L d_q), x = (d_q / d_m) e^s.
- Proposition R (PROVED, session 55). For L < nextprime(y)^2, Phi(L, y) = 1 + pi(L) - pi(y); below
  L1(y) = theta(y) / (-ln(1 - d_y)) no class exceeds any of the cut-share statements; on L1(y) <= L <= y^2
  (centred: h <= y^2) no class exceeds GF(7/8), EXP(7/8), LEM(7/8). rho(y^2, y) tends to e^gamma / 2.
- DK(kappa), NC at a tilt with kappa (FALSE AS STATED at kappa = 7/8, session 55). DK(7/8): 2..11 at (312, 62),
  2..23 at (82, 6); NC at a tilt with 7/8: 2..11, L = 400, z = 1/20. NC at a tilt with share 1: also 2..17,
  L = 168, z = 1/20.
- The row step with a cut share (PROVED, session 55). GF(kappa) on M at w = z + (1 - z)/r and
  E SH - E IS <= c (1 - kappa d'(1 - z))^L give GF(kappa') on M + r at z with
  kappa' = [1 - (1 + c)^(1/L)(1 - kappa d'(1 - z))] / (d'(1 - z)). Bound, any row with the row 2 in M:
  E SH <= (1 - z)^2 (mu_r - 1) z^(-(mu_r - 2)) / (2r) E[X z^(X-2)], mu_r = ceil(L / (2r)); with x <= e^(eps x)/(e eps) and
  GF(kappa) at z e^eps it gives c. MEASURED: the product of kappa'/kappa over the first shared range 0.95 to
  0.9998; over every row at L = W(49,999) the share is used up by the row 43 to 67.

- Kernel of line S (session 58). D: `LineSK3LemmaK.D_product`. Lemma K: `K_right`, `K_left`, `K_left_union`,
  `tail_tooth`; K2: `tail_twin`, `twin_one_each`. Theorem A_R: `theorem_A_exact`, `theorem_A_bound`,
  `theorem_A_starts`. Theorems F, Z, Z2: `theorem_F_tooth`, `theorem_Z_tooth`, `theorem_Z_twin`. B6:
  `step_conditional`, `row_fixed`, `row_free`. Band identity: `band_factor`, `band_count`, `band_twin`. (I1),
  (I2), (I3): `I1`, `I2`, `I1_gen`, `I3`. C0: `C0_conditional` (q >= 101). C2: `C2_le`, `C2_ge`. C3:
  `C3_window`, `C3_mean`. Easy row: `T_recursion`, `D_recursion`. All PROVED, axioms propext, Classical.choice,
  Quot.sound.
- Kernel of line S (session 59). Sign steps: `LineSK8Signs.OS_easy`, `DK_easy`, `OS_gives_SB`, `OS_gives_TS`,
  `TS_gives_GF`, `SB_gives_exp`, `indep_T`, `indep_TS`. D1, PH0, need, E, R1: `LineSK9Pairs.D1_tooth`, `D1_twin`,
  `PH0`, `need_identity`, `E_bound`, `R1`. Pair law and M1: `pair_tooth`, `M1_exact`, `M1_le`, `M1_multiples`,
  `PAIR_one`. Any row: `LineSK10AnyRow.T_any_row`, `D_any_row`. Gate, R, chain, period, two-term:
  `LineSK11Gate.gate_binomial`, `exceed_GF_iff`, `exceed_EXP_iff`, `Z_LEM_necessary`, `PropR_a`, `rho_lower`,
  `PropR_b_LEM`, `tilt_map`, `row_two_base`, `delta_chain`, `period_T`, `period_TS`, `indep_D`, `two_term`,
  `abel_bound`. Four cases: `LineSK12TwinCount.four_case`. Integer check: `LineSK13Check.os_2_7`. All PROVED,
  axioms propext, Classical.choice, Quot.sound or fewer.
- Kernel of line S (session 60). Link: `LineSK14Link.osAt_link`, `os_2_3_5_machine`, `os_2_7_machine`. F3:
  `LineSK15Classes.class_average`, `exactC_eq_c`, `Ex_pow_X`, `F3_reduction`, `F3_period`, `F3_twin`,
  `exists_class_above`; the row 5: `row_five_base`. Coefficients: `LineSK16Coeff.period_Tk`, `period_OS`,
  `period_Dk`, `period_DK`, `coeff_nonneg_of_tilt`, `indep_OS`, `indep_DK`. Run form of E:
  `LineSK17RunE.twin_one_each_sharp`, `sharp_example`, `E_run_twin`, `E_run_tooth`. Pair sum:
  `LineSK18PairSum.choose_two_pairs`, `choose_two_mean`, `choose_two_tooth`. All PROVED, axioms propext,
  Classical.choice, Quot.sound or fewer.
- Kernel of line S (session 61). Composition: `LineSK19Compose.Nwin_row5`, `twin_from_row5`, `FW_iff_empty`,
  `classes_empty_iff`, `FW_iff_classes`, `c_ge_inv`, `class_pow_le`, `class_left_above`, `FW_classes_C0`. The
  column chain: `LineSK20Chain.harris`, `monP_cover`, `Elev_chain_ge`, `chain_ge`, `muU_ge`, `muU_twin`. The
  split: `LineSK21Split.rest_nonneg`. N(L) even: `LineSK22Even.even_card_of_invol`, `Nwin_twin_even`,
  `Nwin_le_one`. `LineSK23DeltaRho.delta_two`, `delta_two_tilt`, `Phi_step`, `rho_step`. All PROVED, axioms
  propext, Classical.choice, Quot.sound or fewer.
- Kernel of line S (session 62). `LineSK24Link.no_link_no_drop`, `t3h_prefix`, `Nwin_anti`, `FW_of_lt_two`,
  `FW_two`, `lt_two_of_rate`, `FW_iff_classes_two`. All PROVED, axioms propext, Classical.choice, Quot.sound.
- Kernel of line S (session 63). `LineSK25Order.c_empty`, `telescope`, `chainProd_eq`, `chainProd_order`. All
  PROVED, axioms propext, Classical.choice, Quot.sound.
- Kernel of line S (session 64). `LineSK26Real.six_ne_zero`, `two_ne_zero_zmod`, `twin_two_strikes`,
  `no_rows_above`, `comb_split`. All PROVED, axioms propext, Classical.choice, Quot.sound.
- Kernel of line S (session 65). `LineSK27Death.union_core`, `union_bound`, `union_twin`, `rowOK_chain`,
  `allOK_twin`, `freshInv_cover`, `death_move`, `strike_has_row`, `twin_rigid`, `twin_neighbour_minus`,
  `twin_neighbour_plus` and 9 helpers. All PROVED; axioms propext, Classical.choice, Quot.sound (`opn_set_pin`:
  propext, Quot.sound).
- Kernel of line S (session 66). `LineSK28Rigid.oldOK_of_old`, `union_twin_old`, `move_keeps_iff`, `death_iff`,
  `death_iff_pins`, `alive_mono`, `pin_persist`, `rigid_persist`, `twin_hit_pins`, `rigid_phase_unique`,
  `rigid_no_move`, `rigid_isolated`, `opn_iff_rows`, `rigid_run` and 7 helpers. All PROVED; 18 on propext,
  Classical.choice, Quot.sound; `set_self_of_get` on propext; `lt_of_get`, `get_some_of_len` on propext,
  Quot.sound.
