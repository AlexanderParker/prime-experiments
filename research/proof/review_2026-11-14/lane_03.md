# Lane 03 reader report (review 2026-11-14)

Reader brief: report what is written; no evaluation, no outside knowledge. Every item carries the
source line number in the document named in the section heading.

## Files and line ranges read (lane list: research/proof/review_2026-11-14/lists/lane_03.txt)

This file was written by two readers. The first was cut off by an outage; the second resumed from
the partial file with a fresh context.

| # | File | Lines in the list | Read by | Section |
|---|------|-------------------|---------|---------|
| 1 | research/proof/objects_ledger.md | 570-815 (file has 815 lines) | first reader | 1, a-g |
| 2 | research/proof/law_register.md | 1-515, whole file | first reader | 2, a-g |
| 3 | research/proof/rule_register_2026-09-20.md | 1-435, whole file | first reader (a, b); second reader, full re-read of 1-435 (c-g) | 3, a-g |
| 4 | docs/proofs/01-the-route.md | 1-147, whole file | second reader | 4, a-g |
| 5 | docs/proofs/02-tooth-rule.md | 1-168, whole file | second reader | 5, a-g |
| 6 | docs/proofs/03-always-open-columns.md | 1-159, whole file | second reader | 6, a-g |
| 7 | docs/proofs/04-alignment-law.md | 1-134, whole file | second reader | 7, a-g |
| 8 | docs/proofs/05-adding-a-gear.md | 1-225, whole file | second reader | 8, a-g |

Was every line in the list read: yes. Every line of every listed range is covered by a section of
this file. The second reader read rows 3-8 line by line and did not re-read rows 1 and 2: their
coverage is taken from the first reader's section headings, as the resume instruction directs.
Nothing in the list was left unread. Nothing outside the list was read, apart from the list file
and the partial copy of this report.

Item counts (numbered items under each letter):

| Section | a | b | c | d | e | f | g |
|---------|---|---|---|---|---|---|---|
| 1 objects_ledger.md 570-815 | 32 | 31 | 22 | 3 | 28 | 12 | 22 |
| 2 law_register.md | 48 | 129 | 19 | 1 | 45 | 24 | 39 |
| 3 rule_register_2026-09-20.md | 50 | 355 | 62 | 2 | 87 | 17 | 114 |
| 4 01-the-route.md | 9 | 5 | 0 | 0 | 2 | 4 | 5 |
| 5 02-tooth-rule.md | 10 | 6 | 0 | 0 | 1 | 4 | 8 |
| 6 03-always-open-columns.md | 9 | 6 | 0 | 0 | 3 | 4 | 6 |
| 7 04-alignment-law.md | 4 | 5 | 0 | 0 | 5 | 4 | 6 |
| 8 05-adding-a-gear.md | 12 | 12 | 0 | 0 | 3 | 7 | 10 |
| Total | 174 | 549 | 103 | 6 | 174 | 76 | 210 |

---

# 1. research/proof/objects_ledger.md - lines 570-815 (the lane's range; file has 815 lines)

The range covers: the exhaust's section 3 "MEASURED, NO PROOF" and section 4 "OPEN" (O-X1 to
O-X6), "THE GATE" (engine, manifold, exhaust verdicts), and "INTERFACE OBJECTS ALREADY VISIBLE"
(six named interfaces and the 36 valve facts C1-C36).

## a. OBJECTS

1. Tier wheels (l.577): "tier 3 obeys the manifold's wheel laws at its own split"; the four tier
   wheels are "`q = 5`: {31, 37, 41, 43}; `q = 7`: {211, 223, 227}; `q = 11`: {2311, 2333};
   control tier 2 {7, 11, 13}".
2. Run-start count and chain count (l.578): "the run-start count `prod(g - 2 - L)`" and "the chain
   count `prod(g - 1 - L)`".
3. Silent gears (l.580, l.614): "silent gears (`g > N/2`) touch exactly the pair positions `g` and
   `g - 2`"; "SILENT gears `g > 6K/q'` strike only their own home column".
4. Home strike / echo (l.581, l.764-768): "the exhaust's action on an open pair of the window is
   exactly two home strikes"; echo set = "on `(C, C^2]`, the numbers an exhaust gear strikes that a
   gear at or below the cut already strikes; the exhaust's whole action there apart from its home
   strikes"; home strike = "a top gear striking its own home column `h(g) = round(g/6)`, a strike
   that is not a kill (the member is the prime `g` itself)".
5. Depth (l.582): "depth at height `x` is `floor(log_{p_1} x)`".
6. The regime law's two records (l.584): "`F_range = max(F_smooth, F_quiet)`".
7. The exhaust's own record / the stack's own record (l.585, l.631-637): "the longest twin-free run
   left by tiers `1..k+1` on the quiet zone `(P_k, P_k^2]`"; "a tier's family `(1, 1)` is the twin
   primes above `Q`".
8. The cut sequence (l.587, l.591-599): "`cut q k <= cut q (k+1)` for all `k`"; "`cut q 1 = q#`";
   scale "`cut_2 = 215,656,441` at `q = 5` (80 digits at 7, 973 at 11, 12,930 at 13)".
9. The three gear zones on a range of `K` columns (l.610-614): "REPEATING gears `g <= sqrt(6K)`
   turn past their own square and have exclusive kills; NON-REPEATING gears
   `sqrt(6K) < g <= 6K/q'` kill only at members `gm` with `m < g` ...; SILENT gears `g > 6K/q'`
   strike only their own home column".
10. The word "record", three existing objects (l.634-636): "the engine's `F`, the manifold's
    longest closed run above the placement prefix, the valves' twin-free run".
11. The crossover height `Q*(C)` (l.654-656): "a tier's record becomes the smooth-zone record above
    a crossover `Q*(C)` set by the tier's `C`-smooth-pair list".
12. The gate (l.667-668): "The owner's criterion for "fully understood": no hidden complexity from
    some aspect we did not properly understand. Read strictly, and separating structural gaps from
    the conjecture itself."
13. `L(M)`, `L_pad`, `L_bare`, the small alphabet and the skip letters (l.675-679, l.690-694):
    "L <= 8 over the small alphabet {a, b, q'}"; "the skip half (letters 2q', a + q', b + q', first
    at m53)"; "`L(M)` bounded, and with it `L_pad` (O-M1). The only unbounded ingredient of the
    engine's own grammar".
14. The monotone functional `Phi` (l.687-690): "Phi = B_{L+1}, the widest span of a level-(L+1)
    admissible fusing word"; the order law "k* = L(M) + 1".
15. The chain statement on the band (l.685-687, l.695-697): "the chain statement on the band
    [15, 36] at 29 -> 31"; "the band is already a certified object".
16. The conjugacy (l.756-759): "`n -> 6^{-1}(n + 1)` ... carries the manifold's open-pair set
    exactly onto the same gears' opening set in the engine's column coordinate".
17. The family decomposition `(s, s')` of the quiet zone (l.760-763): "every open pair of
    `(Q, Q^2]` carries a label of smooth cofactors with `gcd | 2`".
18. The corridor (l.769-771): "the 15 residues `E_35` with its endpoint, adjacency and padding
    laws - the engine's positional interface, which constrains where and never how big".
19. The effective-machine theorem (E) (l.772-774): "a column above `q` is blocked under `{5..q}`
    iff blocked under `{5..floor(sqrt(6k+1))}`, with the exception set exactly the twin gear pairs
    on their home columns".
20. The four cells (C4, l.783): "at `q = 23`: 895,791 / 7,056,384 / 4,150,311 / 25,079,659, with
    all the coupling in the both-open cell".
21. The twisted copies (C6, l.785): "the manifold's action on the engine's openings is a union of
    coherent twisted copies of the engine at separation `2/g`".
22. The survivor curve (C8, l.787): "1.0000 at `s >= 4.27`, minimum 0.8603 at `s = 2.09`,
    `0.79305(1 + c/ln Z)` at `s = 2`".
23. The square gate (C17, l.796): "the deepest hopping layer of the walk from `q^2` is the top gear
    iff `q^2 - 2` is prime".
24. The near-twins (C19, l.798): "a new gear bites at most three isolated spots of its section,
    with new twins between them".
25. The island witness (C20, l.799): "for every integer coprime to 30 above 2849 some island of
    `[1, d)` is open".
26. The reachability landscape (C21, l.800): "the `q`-free set of gears that can reach each offset:
    bar size in closed form, islands as CRT classes, the doubling law".
27. The cover number `K(d)` (C22, l.801): "exact at 23 arcs to `d = 1330`, growth `d/(ln d)^3`; a
    cover is `2^K` classes modulo a product above `q^2`, but there are `2.7^m` covers".
28. The junctions (C29, l.808): "the column of `q'` (iff `q'` is a twin member) and the column of
    `q'^2` (iff `q'^2 - 2` is prime)".
29. `d_0` (C30, l.809): "the column of the first twin pair above the top gear".
30. `F_W` (C33, l.812): "`F_W` is the largest twin gap in `(q, q'^2)`".
31. The faces of the wall (C35, l.814): "A and A4 belong to the method, B and C to the engine, D
    and E to the valves".
32. The adversarial covering number (C36, l.815; also l.703): "an engine-family statement".

## b. EXACT LAWS (with stated status)

1. X9 self-similarity (l.577): MEASURED, "four tier wheels ..., full periods, 18,095,756 residues,
   15 checks each, 0 exceptions"; reading "X1 upgraded from reasoning to measurement".
2. X10 (l.578): MEASURED on "the same four wheels": run-start count `prod(g - 2 - L)` "is false at
   `L = 1` (the count is `prod(g - 2)`) and true for `L >= 2`; the chain count `prod(g - 1 - L)`
   has no exception".
3. X11 zone laws on ranges (l.579): MEASURED, "21,669,556 cells, 0 exceptions"; "`p_1 =
   nextprime(Q)` is the first admissible non-smooth number every time".
4. X15 redundancy lemma in range form (l.580): "PROOF (one inequality, no primality)"; "7,357,725
   strikes, 5,019 silent gears, 0 exceptions"; "the range form is stronger than the kernel's window
   form".
5. X17 (l.581): MEASURED, "windows (30, 900] and (210, 44,100]: 57,344 incidences, all home or
   echo, 0 neither; 2.000 strikes per open pair (60 on 30, 1,242 on 621)".
6. X18 (l.582): MEASURED at two machines, "961 = 31^2 at `Q^2 + 61`; 44,521 = 211^2 at
   `Q^2 + 421`".
7. X19 (l.583): MEASURED, "0.000% on `(Q, Q^2]`, then 36.9, 62.8, 75.0, 82.0, 86.6% by decade at
   `q = 5` (31.0, 54.0, 66.1 at `q = 7`)".
8. X20 regime law (l.584): MEASURED, "9 of 9 machines".
9. X21 / X24 (l.585): status "ROOT"; "twin counts identical across splits at equal `Q`" ("25 twins
   at `Q = 997`, 64 at `Q = 3137` for every split, smooth members 86 vs 528").
10. X22 (l.586): "the U-profile fails at `q = 7` tier 3"; X23 "the gap-3 = gap-5 identity transfers
    verbatim and fails only with gear 7", "three new instances".
11. CutMono / X12 / X13 (l.591-594, l.729-731): "PROVED in exhaust_1.md (X12, `cut_{k+1} > 4 cut_k`
    for every prime `q >= 5` and `k >= 1`, from dyadic Bertrand; X13, the base step
    `prod_{p <= q} p >= 4q` fails at `q = 2, 3, 4` exactly and holds from 5) and KERNEL in round 36
    (`cutMono_of_five_le`)".
12. X14-X16 zones and redundancy lemma (l.606-609): "CLOSED 2026-09-06 on paper ... state and prove
    them in the stack's own coordinate in range form (any `g` with `g^2 > N`; no primality), 0
    exceptions in 7,357,725 strikes; the kernel holds the window form (`exhaust_home_or_echo`)".
13. X3-X6 and the zone laws (l.729): "KERNEL (round 35, `proofs/MachineStack.lean`, 48
    declarations)".
14. E1 (l.675-677): "E1 proves L <= 8 over the small alphabet {a, b, q'} uniformly (0 exceptions on
    14 rungs; every padded word ever measured is in that class)" - status as written: "RESOLVED",
    "ENGINE GATE: YES on paper".
15. `L_bare <= 5` (l.691): "proved"; "`L_pad` uncapped (0..3 measured)".
16. Chain statement on the band [15, 36] at 29 -> 31 (l.685-687): "PASSES by complete enumeration
    (max span 58 at J = 3, 55 at J = 4, against 74; margin 16)".
17. Monotone functional (l.687-690): MEASURED, "bounds the next record (9 of 9) and is
    budget-monotone (8 of 8); the order law k* = L(M) + 1 (0 exceptions)".
18. Manifold closures (l.709-716): "the vanishing moments (O-W1, L73/L74, PROVED, verified to
    `d = 26`)"; "`L31` as a formula (O-W2, the loaded record rule L69, PROVED both ways, KERNEL
    round 36)"; "the non-cancellation of the top moment (W86, PROVED, the cover polynomial)"; "the
    parity-refined capacity bound (W93, PROVED, exact below core density 0.376)"; "the census beyond
    `d = 20` in the universal regime (O-W3, transfer matrix to `d = 60`)"; "the gap census law in
    the kernel (L22 / W22, round 37)".
19. The conjugacy (l.756): "KERNEL `conjugacy`, `exists_column`, `conjugacy_census`".
20. C3 (l.782): "twins = both-open + home-only", "exact over 38,889,216 columns".
21. C7 (l.786): "`|X_g - 2N/g| < 2·3^m` at 2,338 cells, pairs and triples the same; true growth
    `2^m`" (measured).
22. C10 (l.789): "home columns are unstruck on the gear's own side", "0 violations in 15,549
    checks".
23. C14 (l.793): "`E = 2D + Q` exactly at all five `q`".
24. C16 the layer law (l.795): "a composite in `(y^2, y'^2)` has a prime factor below `y` or is
    `y c` with `c` prime" (no status word in this file).
25. C17 (l.796): square gate iff, "(153 open, 514 shut)".
26. C20 (l.799): "0 exceptions to 200,000".
27. C22 (l.801): "exact at 23 arcs to `d = 1330`".
28. C29 (l.808): "0 mismatches at 152 rungs".
29. C30 (l.809): "`d_0 <= q'`" "at every level to 33,317", "inside the window by 10-58x".
30. C1 the route (l.780): "twins infinite iff for every bound some `{5..y}` has an opening in
    `(y, y^2]`; inside the window an opening IS a twin pair" (no status word in this file).
31. Scale row (l.587): "`theta(cut_2) = 215,639,987.078`, so `cut_3` at `q = 5` has 93,651,247
    digits" (segmented sieve).

## c. UNEXPLAINED REGULARITIES (zero or few exceptions, no mechanism given in this range)

1. X10 (l.578): the run-start count is false at exactly `L = 1` and true for `L >= 2`, on four
   wheels; the reading column says only "a sharpening of the manifold's own register, found at a
   raised split".
2. X18 (l.582): "the first strike that is neither home nor echo is exactly `p_1^2`" at both
   machines measured; reading "the cap is the depth-1 statement".
3. X19 (l.583): the exhaust's share is "0.000% on `(Q, Q^2]`" then 36.9 ... 86.6% by decade;
   reading "exactly zero on one stretch, the majority partner one decade later".
4. X20 (l.584): the regime law holds at "9 of 9 machines"; the crossover "between `N = 10^6` and
   `10^7`" at `q = 5` and "not by `10^8`" at `q = 7`; "the `q = 5` list saturates at 423 pairs".
5. The order law (l.689): "k* = L(M) + 1 (0 exceptions)" - stated as measured, no mechanism here.
6. `Phi` (l.687-689): "bounds the next record (9 of 9) and is budget-monotone (8 of 8)".
7. E1's class (l.676-677): "every padded word ever measured is in that class" (0 exceptions on 14
   rungs).
8. C5 (l.784): "the both-closed cell reaches the bottom record to `q = 19` and falls short at 23".
9. C7 (l.786): bound `2·3^m` at 2,338 cells with "true growth `2^m`".
10. C10 (l.789): "home columns are unstruck on the gear's own side - 0 violations in 15,549
    checks".
11. C11 (l.790): "from `q = 19` the longest both-open stretch of the whole period starts there
    [column 0]".
12. C12 (l.791): the twin-free record "24, 82, 153, 254, 501 columns, 1.85-3.66 times the sum of the
    two machines' own closed records".
13. C20 (l.799): the island witness threshold 2849, "0 exceptions to 200,000".
14. C22 (l.801): `K(d)` growth "`d/(ln d)^3`" and "`2.7^m` covers".
15. C23 (l.802): "`K_real` is the mode of the random-separation distribution at all six arcs".
16. C24 (l.803): "real, locally-square and random vectors fail the island witness at the same rate
    (0.9984 ± 0.0033)".
17. C25 (l.804): "the take follows a curve in `ln g / ln Q'` alone, with white residual".
18. C26 (l.805): "`{5..13}`'s openings miss their fair share modulo any higher gear by fewer than 30
    in every window to `Q = 5000`".
19. C28 (l.807): "from `q = 1427` the longest blocked run of `[1, W]` is the initial run".
20. C30 (l.809): "`d_0 <= q'`" at every level to 33,317, "inside the window by 10-58x".
21. C32 (l.811): "the window's longest stretch needs a chosen fifth, ordered by position not size".
22. C4 (l.783): "all the coupling in the both-open cell (0.83-1.02 of independence)".

## d. OWNER'S WORDS

1. l.584: "the owner's saturation prediction O2 refuted as stated" (the prediction itself is not
   quoted in this range). What happened, as written: X20 measured "the regime law `F_range =
   max(F_smooth, F_quiet)`" at 9 of 9 machines; "at `q = 5` tier 3 the record crosses into the
   smooth zone between `N = 10^6` and `10^7` (34 to 210 against 66 to 122), at `q = 7` not by
   `10^8` (40 against 55)"; reading "the split, not the zone, decides where a tier's record lives".
2. l.667-668: "The owner's criterion for "fully understood": no hidden complexity from some aspect
   we did not properly understand." Followed through: the gate section applies it per object
   (engine l.673-704, manifold l.706-725, exhaust l.727-741) and ends with "THE GATE IS OPEN
   (2026-09-07): engine, manifold and exhaust each have no open structural item that is not the
   conjecture in disguise" (l.681-682).
3. l.682-683: "The valves (R4.c) may be opened per the owner's hybrid first step." (also l.745-746:
   "the valves open with the hybrid first step of theory_tree.md R4.c"). The hybrid first step is
   not quoted or described in this range; no outcome is recorded in this range.

## e. CLOSINGS

Classification key: (i) refuting instance in the repo's own data; (ii) proved impossible inside the
repo; (iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Items closed
by a positive proof are marked "resolved by proof" (none of i-v).

1. X20 / owner's prediction O2 (l.584): "refuted as stated" - (i). Instance quoted: "at `q = 5`
   tier 3 the record crosses into the smooth zone between `N = 10^6` and `10^7` (34 to 210 against
   66 to 122)".
2. X21 / X24 (l.585) and O-X4 (l.631-634): "the exhaust's own record is ROOT"; "CLOSED 2026-09-06 as
   ROOT ... it is the twin gap there, because a tier's family `(1, 1)` is the twin primes above its
   top gear" - (iii) label ROOT, with the reason quoted; no refuting instance.
3. X22 (l.586): "the U-profile fails at `q = 7` tier 3" - (i), instance "strata 23, 20, 21, 27, 30,
   35, ..."; reading "no new mechanism".
4. X23 (l.586): transfers "verbatim and fails only with gear 7"; reading "no new mechanism" - (iii)
   (closed with the phrase "no new mechanism").
5. O-X1 CutMono (l.591-598): "CLOSED 2026-09-06: PROVED" and KERNEL - resolved by proof; the
   original statement for all `q` is refuted at small `q`, (i): "**false at `q = 2, 3`** (`cut 3 2
   = 6` while `cut 3 3 = 5`; the stack degenerates there)".
6. O-X2 (l.606-609): "CLOSED 2026-09-06 on paper" - resolved by proof (range form), kernel holds
   the window form only.
7. O-X3 (l.622-629): "by L65 an upper bound there is the twin-gap problem"; "**No, and it must not
   be a gate item** ... it is the target, named, not hidden complexity" - (iii), "this is the
   conjecture", citing L65.
8. O-X4 "Attack" as first written (l.638-640): "the honest outcome is likely that it is the
   conjecture at a sparse set of rungs - which should be recorded rather than discovered twice" -
   (iii).
9. O-X5 (l.646-651): "Eratosthenes/Legendre (sieving `[1, z^2]` by the primes up to `z` leaves the
   primes) - which the exhaust cap IS, in machine form"; "the cap should be recorded as the known
   fact it is" - (iii) outside name.
10. Engine gate item 1, skip half (l.677-679): "the skip half (letters 2q', a + q', b + q', first at
    m53) is ROOT (a constant cap is equivalent to F(M + q') <= C q')" - (iii) label ROOT with a
    stated equivalence.
11. Engine gate item 1, small alphabet (l.675-677): "RESOLVED: E1 proves L <= 8" - resolved by
    proof.
12. Engine gate item 2 (l.685-687): "PASSES by complete enumeration" - resolved by enumeration.
13. Everything else open about the engine (l.702-704): "the conjecture in disguise (the budget
    inequality, the pair statement, `d_0 <= W`, the window statement, the adversarial covering
    number) or strictly stronger than the root (`A(K)`), and none of those can be gate items" -
    (iii), five named statements plus `A(K)`, no refuting instance.
14. Manifold core minimisation (l.712-714): "reduced to a scan of one core wheel with every
    structural ingredient proved (a complexity question, not a structural one)" - (iii) label
    ("a complexity question").
15. O-W4, upper bound on the quiet-zone record (l.723-725): "NOT on the list, deliberately ... L65
    proves it is the twin-gap problem; it is the target, in the manifold's coordinate, and calling
    it a gate item would put the conjecture inside the gate" - (iii), citing L65.
16. Gate verdict (l.743): "superseded 2026-09-07 by the update above: THE GATE IS OPEN" - the
    earlier "the gate is NOT open, on the engine alone" replaced.
17. C9 (l.788): "placement is dimension 1 and double occupancy dimension 2 - the parity barrier,
    named" - (iii) outside name.
18. C13 (l.792): "nothing at the period scale gives the window" - (i), instance "twin-free stretches
    of 502 columns exist inside the period against a window of 83".
19. C14 (l.793): "switching gives an identity, not an inequality" - (i), "`E = 2D + Q` exactly at
    all five `q`".
20. C15 (l.794): "Brun on the valves - the order-2 truncation error equals the order-3 term;
    exactness buys nothing" - stated as an exact equality inside the repo with an outside name in
    the title; nearest (iii)/(ii), no citation in this range.
21. C23 (l.802): "the real separation does not drive `K`" - (i), "`K_real` is the mode of the
    random-separation distribution at all six arcs".
22. C24 (l.803): "the square phase vector is irrelevant" - (i), "fail the island witness at the same
    rate (0.9984 ± 0.0033)".
23. C26 (l.805): the anchor's rigidity "is exhausted at the first gear above the anchor" - closed
    with that phrase; no instance quoted in this range - (v) within this range.
24. C27 (l.806): "every located family carries twins at the window's own rate; a rule written in the
    engine's residues cancels its own saving" - closed as an identity; no instance quoted - nearest
    (iv) (a rate statement).
25. C28 (l.807): "by (E) the manifold is irrelevant inside the window" - (ii), citing (E)
    (position_frontier.md, l.772).
26. C33 (l.812): "the window's longest stretch is a twin-gap statement, not a machine statement" -
    (iii).
27. C34 (l.813): "the second [moment] is dead by proof - a bound below 1 on the failing fraction is
    the conjecture" - (iii) with "by proof" asserted, no citation in this range.
28. X1-X8 register verdicts (l.650-651): "the cap as Eratosthenes/Legendre in machine form" -
    (iii) outside name.

## f. LOOSE ENDS

1. l.609: "the range form is not yet transcribed" (redundancy lemma into the kernel); repeated at
   l.739-740 "the range form of the redundancy lemma into the kernel (the window form is there)".
   Nothing later in this range picks it up.
2. l.651-652: "X10 and X13 are named the two items most likely new and the cheapest to check, prior
   art not yet run for them"; repeated l.737. (law_register.md, same lane, states rows X9-X24 were
   checked 2026-09-07 - see section 2.)
3. O-X6 (l.654-661, l.738-739): "the exact crossover is not in closed form"; "Attack. Cite a
   prime-gap upper bound and compute the list; no new mechanism needed." Not picked up in this
   range.
4. O-X3 (l.622-629): "The exhaust has no in-use theory, because the manifold has none"; "the
   missing instrument is the same at every rung, an in-use bound, found once and carried up".
5. l.679-680: remaining engine items "the skip words at m41..m47 by scan; formalising E1 and E2".
6. l.718-721: "Remaining and NOT structural: the moment vanishing L73/L74 into the kernel (written
   proof exists; needs a Boolean-cube Mobius inversion); L70 into the kernel; W-numbers for
   document 7's L67-L75 and register rows with prior art for W86-W93 (the register lane's current
   work); the small-`q'` rows of documents 1-2 (O-W6, matter only for the conjugacy reading)".
7. l.615: the tree names "the redundancy lemma and the rigidity generalisation as "the first things
   to formalise when the line opens"" - the rigidity generalisation is not mentioned again in this
   range.
8. l.682-683 / l.745-746: "The valves (R4.c) may be opened per the owner's hybrid first step" - a
   next step; no outcome in this range.
9. l.752: interface objects "For the future valves, not to be worked now."
10. C36 (l.815): "the adversarial covering number, an engine-family statement, is what the transfer
    and over-asking faces do not need" - named as what is left; nothing follows in this range.
11. l.584: "the crossover height is O-X6" (X20) - see item 3.
12. l.698-700: gate item 3 "one lane is running on it now ..., its result not counted here" (the
    update at l.687-690 reports the functional found and measured; "formalising" not recorded).

## g. CONSTRUCTION ARGUMENTS

1. Redundancy lemma (l.580, l.611-613): "for any `g` with `g^2 > N`, every multiple of `g` in
   `[1, N]` is `g` or has a prime factor below `g`"; "every such kill coincides with a smaller
   gear's (the redundancy lemma, one line: the smallest prime factor of `m` is a smaller gear
   striking the same column)". Where it stops: l.582, "the first strike that is neither home nor
   echo is exactly `p_1^2`"; "the cap is the depth-1 statement".
2. X17 (l.581): "the cap says the exhaust does no harm; this says what it does instead" (exactly
   two home strikes per open pair of the window). Stops at the window's top (l.582-583: share
   "0.000% on `(Q, Q^2]`", then the majority partner one decade later).
3. X21 (l.585): "the bottom stratum holds primes and cut-smooth numbers only, so a tier's family
   `(1, 1)` is the twin primes above `Q`". Stops at: "the family carrying the obstruction is the
   one the split cannot touch" (l.585).
4. O-X1 as first written (l.594-598): "The first step is Bertrand (`cut q 0 <= cut q 1`, the
   primorial is at least its argument) ... From there on it is a statement about the density of
   primes in `(cut q k, cut q (k+1)]`, and the kernel work carries it as an explicit hypothesis
   exactly where it is used." (Later closed as proved, l.591-594.)
5. O-X1 consequence (l.602-604): "Without it, "the union of tiers `1..k+1` is exactly the primes up
   to `cut q k`" - the statement that makes the stack a stack - is conditional".
6. O-X3 (l.624-627): "Every tier above the first is used far below its period, so tier `k`'s
   behaviour on a range is governed by the manifold's in-use laws - the gear zone, the quiet zone,
   the first-hit record above it - and the one thing those do not give is an upper bound." Stops at
   l.627: "by L65 an upper bound there is the twin-gap problem".
7. Engine grammar (l.693-694): "`L(M)` bounded ... The only unbounded ingredient of the engine's
   own grammar; every finite-depth statement about the engine is conditional on it." Stops at the
   skip half, l.677-679: "a constant cap is equivalent to F(M + q') <= C q'".
8. Order law (l.689-690): "the budget is a bounded-order statement about D_{L+2} once L is capped".
9. Family decomposition (l.760-763): "the engine - whose gears are exactly the primes `<= q` -
   strikes every family but `(1, 1)`, which is the twin primes above `Q`". Stops at family
   `(1, 1)`.
10. Home strikes (l.766-768): "a strike that is not a kill (the member is the prime `g` itself);
    doubly occupied placements number the twin pairs in `(q, Z]`, and "twins = both-open +
    home-only" is exact".
11. Effective-machine theorem (E) (l.772-774): "a column above `q` is blocked under `{5..q}` iff
    blocked under `{5..floor(sqrt(6k+1))}`, with the exception set exactly the twin gear pairs on
    their home columns".
12. C2 (l.781): "a manifold gear's proper strike on an engine-open column has a member above `q^2`,
    so the manifold cannot kill anything in the window".
13. C9 (l.788): "home columns meet each non-tooth class of a bottom gear twice and each tooth class
    once, so placement is dimension 1 and double occupancy dimension 2". Stops at: "the parity
    barrier, named".
14. C16 (l.795): "a composite in `(y^2, y'^2)` has a prime factor below `y` or is `y c` with `c`
    prime".
15. C18 (l.797): "the walk starts on a tooth of the top gear, which strikes it exactly once and is
    inert on it thereafter".
16. C19 (l.798): "a new gear bites at most three isolated spots of its section, with new twins
    between them".
17. C28 (l.807): "from `q = 1427` the longest blocked run of `[1, W]` is the initial run, and by (E)
    the manifold is irrelevant inside the window" - "reduces the window statement to `d_0 <= W`".
    Stops at `d_0 <= W` (listed at l.703 among "the conjecture in disguise").
18. C29 (l.808): "the window has at most two junctions - the column of `q'` (iff `q'` is a twin
    member) and the column of `q'^2` (iff `q'^2 - 2` is prime)".
19. C31 (l.810): "the next level's walk starts at `6k^2 - 2k`; the level-free transfer rule names
    the admissible gears with neither `k` nor `g` in the condition".
20. C32 (l.811): "the period record needs every gear; the window's longest stretch needs a chosen
    fifth, ordered by position not size".
21. The corridor (l.769-771): "the engine's positional interface, which constrains where and never
    how big".
22. C6 (l.785): "the manifold's action on the engine's openings is a union of coherent twisted
    copies of the engine at separation `2/g`".

---

# 2. research/proof/law_register.md - whole file, lines 1-515

The file is a register: one numbering (W1-W102 manifold, X1-X24 exhaust) for laws first numbered in
eight source documents, each row carrying statement, status, prior-art verdict and "use toward the
root". Sections: map and vocabulary (l.1-71), the wheels (l.75-226), the exhaust (l.230-278),
verdict counts and searches (l.282-502), "Where this goes" (l.506-515).

## a. OBJECTS

1. The wheels / the manifold (l.3-4, l.36-38): "the top machine, the primes in `(q, q#]` on the raw
   line, teeth at `0` and `-2`, dominoes `{x, x + 2}`".
2. ENGINE, VALVES, EXHAUST (l.36-40): "ENGINE = the primes up to `q`"; "VALVES = the engine acting
   inside the manifold's open set (formerly "the clutch")"; "EXHAUST = every tier above the
   manifold".
3. Free / loaded manifold, core / tail gears, `D(U)` (l.40-42): "A *free* manifold has every gear
   above `2m`; a *loaded* one has small gears; *core* gears are those `<= L + 1`, *tail* gears the
   rest; `D(U)` is the domino cost."
4. Status vocabulary (l.52-58): KERNEL "proved in Lean with zero sorries"; PROOF "a written proof
   on paper, not in the kernel"; MEASURED "exact computation over the stated range, no proof;
   exception count given"; ROOT "the conjecture in disguise"; REFUTED "false as stated; the row
   stays, with the correction named".
5. Prior-art vocabulary (l.62-66): KNOWN, KNOWN VARIANT, NEW, STANDARD TOOL.
6. Slots, arcs and the shield (W1-W2, l.81-82): "two teeth at `0`, `-2`, separation 2; `g - 2`
   slots"; "the slots form two arcs, `g - 3` and `1`; the singleton is the shield `n = -1`".
7. Domino (W3, l.83): "a gear's struck set is a disjoint union of dominoes `{x, x+2}`".
8. The origin clump (W6, l.86): "every `n` in `[-(q'-1), q'-3]` open except `0` and `-2`, two
   maximal runs of `q' - 3`".
9. The mirror (W7, l.87): "`n -> -n - 2` preserves the open set; unique fixed point the shield".
10. The affine symmetry group (W8, l.88; W70, l.170): "`n -> c(n+1) - 1`, `c = +-1` mod every gear".
11. The run spectrum and `A(L)` (W11, l.91): "the second difference of `A(L) = prod(g - 2 - L)`".
12. The record `F_top(G)` as an exact cover (W16, l.96): "the largest `L` such that `[0, L)` is
    covered by one phase per gear, each contributing a singleton, a domino `{x, x+2}`, or (if
    `g <= L+1`) the long letter `{x, x+g-2}`. No flanks".
13. The conjugacy (W19, l.99): "`n -> 6^{-1}(n + 1)` carries the wheels' open set exactly onto the
    same gears' opening set in the motor's column coordinate".
14. The gear zone (W21, l.101; W55, l.150): "for `1 <= n <= Q - 2` the pair `n` is open iff `n` and
    `n + 2` are both `q`-smooth".
15. The gap census `N_d(G)` and `E_g(S)` (W22, l.107).
16. The universal signature `c_e(d)` (W23, l.108).
17. Moments `M_k(d)` and the covering number `r(d)` (W25-W26, l.110-111; W92, l.206): "`r(d)` the
    least number of pieces `J_p = {p-2, p} n [1, d-1]` (`p != 2, d`) covering `[1, d-1]`".
18. Traces and waste (W29, l.114): "a **perfect tiling for even `m`** and ... exactly one unit of
    waste for odd `m`".
19. The range record `F_range(N)` (W32, l.117): "`F_range(N) = max{d : W/c(d) <= N} - 1`".
20. The corridor of the wheels (W34, l.119): "the smallest gears give a corridor of density
    `>= 0.58`, uniformly filled".
21. The mex form (W39, l.129; W41, l.131; W66, l.166): "the next open pair after `x` is
    `x + mex{(-x) mod g, (-x-2) mod g : g in G}`".
22. The triple record `F_3` (W43-W44, l.133-134): "three teeth `0, -1, -2`".
23. The all-struck count `C(j)` (W45-W46, l.135-136): "`F_top = max{j : C(j) > 0}`".
24. The hop (W47, l.137): "`g` hops at the landing `y` iff `y = 0` or `-2 (mod g)`".
25. The per-gear transform (W49, l.139): "`u_g^(a) = -(1 + omega_g^{2a})/g`".
26. The striker-parity bit (W51-W52, l.141-142): "`#even - #odd = prod(g - 4)` exactly".
27. The correlation `B(d)` (W53, l.143): "`B(d) = prod_g c_g(d)`".
28. `F_zone` and `s(q)` (W56-W57, l.151-152; W64, l.159): "`F_zone = max_i (s_{i+1} - s_i - 1)` over
    the `q`-smooth-pair list below `Q`"; "`s(5)`, the largest `n` with `n` and `n + 2` both
    `{2,3,5}`-smooth".
29. `L*(q)` (W59, l.154): "`exp exp(1/2 + sum_{p<=q} 1/p - M)`".
30. The core/tail rule and domino cost (W62, l.157; W87, l.201): "`D(U) = sum over maximal step-2
    runs per parity class of ceil(run/2)`".
31. Tooth count `t_g` (W68, l.168): "`t_g = |{0,-2} mod g|`".
32. `F_2`, `F_3`, `F_col` in the anchor rescaling (W72, l.172).
33. The certified column mex `M_B(x)` (W73, l.173).
34. Admissible numbers of the zone (W76, l.181): "`n = s P` with `s` `q`-smooth and `P` either 1 or
    a prime `> Q`".
35. The family decomposition (W79, l.184): "the disjoint union, over `q`-smooth pairs `(s, s')`
    with `gcd(s,s') | 2`, of `{(sP, s'P') : s'P' - sP = 2}`".
36. `nextadm` (W81, l.186).
37. Window, core, tail count (l.194-195): "window `[0, L)`, `core(L) = {g <= L + 1}`, `t(L) =
    #{g > L + 1}` the tail count".
38. Pieces, ends-joining pieces (W86, l.200).
39. Pieces `J_p`, covers, `C_t(d)`, `P_G(e)`, `Delta` (l.212-214).
40. The cover polynomial (W97, l.221): "`sum_e c_e(d) z^e = sum_t C_t(d) (1 - z)^t z^{d + 3 - t}`".
41. The half-turn's two windows (W101, l.225): "the even cells of `[0, L)` become the window
    `[0, ceil(L/2))` and the odd cells the window `[H, H + floor(L/2))` at `H = (W_core + 1)/2`".
42. `A_g(L)`, `Lcap2`, core density `rho` (W102, l.226): "`rho = sum_{g <= F+2} 2/g`".
43. The cut recursion (l.246-247): "`cut_k =` the period of tier `k` `=` the lower edge of tier
    `k + 2`".
44. Tier and raised split (l.256-258): "a *tier* is the primes in `(cut_{k-1}, cut_k]` with `cut_k`
    the product of tier `k`'s primes; a *raised split* reads the manifold's laws at a tier above the
    first".
45. The three gear zones of a range (X14, l.268): repeating, non-repeating, silent.
46. Exhaust depth (X18, l.272): "a number carrying `j` exhaust gears is `>= p_1^j`".
47. Real-teeth record vs free-class record (l.353-364, l.425-430): "Call `F_top` the **real-teeth
    record** (or the `D = 2` paired Jacobsthal value) and `h_2` the **free-class record**".
48. Doc 20's `A(K)` (l.382-383): "frees the **primes** and keeps `D = 2`".

## b. EXACT LAWS (number, short statement, stated status; one line each)

W1-W21 (source `top_machine_1.md`):
1. W1 (l.81) two teeth, `g - 2` slots - KERNEL `strikesR_iff`, `card_open_residues`.
2. W2 (l.82) two arcs `g - 3` and 1, shield `n = -1` - KERNEL `open_residues`,
   `not_strikes_neg_one`.
3. W3 (l.83) the partner law - KERNEL `partner`, `strikes_iff_domino`, no hypothesis.
4. W4 (l.84) the forbidden gap 4 - KERNEL `open_of_open_add_four`, `no_gap_four`, no hypothesis.
5. W5 (l.85) wheel count `prod (g - 2)` - KERNEL `wheel_count`, engine `card_filter_crt`.
6. W6 (l.86) shield, antipodes, origin clump - KERNEL `shield_open`, `two_open`, `neg_four_open`,
   `clump_open`, `origin_clump`.
7. W7 (l.87) the mirror - KERNEL `strikes_mirror`, `open_mirror`, `mirror_fixed_iff`.
8. W8 (l.88) affine maps `(Z/2)^m` - KERNEL `affine_group`, `affine_group_form`,
   `exists_symmetry`, `sign_count`; "Corrected at **W70**".
9. W9 (l.89) every gap length has an even count except length 1 - "**REFUTED** as a universal
   statement - false as soon as `N_1 = 0`; PROOF for gears `>= 5` at W27".
10. W10 (l.90) the alignment law (run `q' - 3`, chain `q' - 2`, start counts) - KERNEL `run_lt`,
    `run_attained`, `chain2_lt`, `chain2_attained`.
11. W11 (l.91) the run spectrum - "PROOF + MEASURED, 12 wheels every `L`, 0 mismatches".
12. W12 (l.92) the chain law - KERNEL `chain_law`.
13. W13 (l.93) the merge law - KERNEL `merge_law`.
14. W14 (l.94) letters `{2, g - 2}`, fuel cap vacuous - "PROOF + MEASURED, 816 struck runs, 0
    exceptions".
15. W15 (l.95) adjacent pairs `prod(g - 4)`, member-sharing `prod(g - 3)` - "KERNEL as `pair_corr`
    at `d = 1, 2`".
16. W16 (l.96) the record is an exact cover - "PROOF (exact, by CRT); validated against the
    full-period scan 15 of 15".
17. W17 (l.97) the parity law `F_top = 2m - (m mod 2)` when every gear `> 2m + 1` - "KERNEL, **as
    an equality**: `parity_core`, `parity_upper`, `parity_attained`, `parity_law`".
18. W18 (l.98) universal record multiplicity (18, 24, 480, 720 at `m = 3..6`) - "MEASURED, 14
    large-gear wheels, 0 exceptions; derived from W25, hence conditional on its unproved vanishing".
19. W19 (l.99) the conjugacy - KERNEL `conjugacy`, `strikes_iff_col`, `exists_column`,
    `conjugacy_census`.
20. W20 (l.100) no fold (equidistributed mod 2, 3, 6 "within 2 per class in every wheel") -
    "MEASURED, 12 wheels".
21. W21 (l.101) the gear zone - "PROOF; sharpened and kernel-checked at **W55**".

W22-W38 (`top_machine_2.md`):
22. W22 (l.107) the gap census law - "PROOF (CRT + inclusion-exclusion); **not in the kernel**".
23. W23 (l.108) the universal signature - "PROOF (mechanism) + MEASURED `d <= 16`".
24. W24 (l.109) `N_3` and `N_5` share the universal signature; equal counts iff every gear exceeds 7
    - "PROOF; 16 wheels including a `6.7e9` full period".
25. W25 (l.110) the degree law - "MEASURED; rests on the **unproved** vanishing `M_k(d) = 0` for
    `k < r(d)`, verified to `d = 16` (open item O-W1)".
26. W26 (l.111) `r(d)` is the parity covering number for every `d <= 16` except `d = 4` -
    "MEASURED, `d = 1..16`; census record = cover record 15 of 15".
27. W27 (l.112) `prod (g - e)` odd iff `e` even - "PROOF (second, independent proof of W9),
    `d <= 16`".
28. W28 (l.113) joint census is the CRT product; unique total collision at the origin - "PROOF
    (CRT) + MEASURED, 14 tuples, deviation 0".
29. W29 (l.114) the collision law / zero waste - "PROOF (one line) + MEASURED, 1,354 triples,
    `L <= 12`; waste 11 of 11, `m = 2..12`".
30. W30 (l.115) record of a triple 5 without gear 7 and 6 with; quadruple 8 and 9 - "MEASURED,
    exhaustive: 1,540 triples, 7,315 quadruples, 0 exceptions".
31. W31 (l.116) the sub-threshold reduction - "MEASURED, 90 comparable cases, `m = 3..8`, 0
    exceptions; formula at **W62**".
32. W32 (l.117) the range record is a first hit on the census - "MEASURED, within one unit at 19 of
    21 checkpoints; RIDER (engine_laws_m37.md U5, 2026-09-11): a large-N law only, N >= 10^5 (12 of
    13 on the engine's phase-zero prefix); on the engine's window N = 18..570 it fails (4 of 13,
    misses to +14) by small-N bias and the nested window's inherited record".
33. W33 (l.118) record blocks pinned modulo the small gears - "MEASURED, one wheel, full period".
34. W34 (l.119) no set of top gears can anchor - "PROOF (a count) + MEASURED, 7 wheels; uniform
    descent 5 of 5".
35. W35 (l.120) no direction (palindrome) - "MEASURED, 6 wheels (23 in d5); mechanism = W7".
36. W36 (l.121) the metric anchor - "MEASURED, 14 wheels; components proved at W6/W10/W17".
37. W37 (l.122) the removal law - "MEASURED, 16 steps over four chains".
38. W38 (l.123) removal independence - "MEASURED, 9 of 9; fails at `{7,11,13,17}`".

W39-W54 (`top_machine_3.md`):
39. W39 (l.129) the mex form - KERNEL `mex_form` (`IsLeast`), `mexS_le`.
40. W40 (l.130) location bound in mex form - KERNEL `mexS_le_parity`.
41. W41 (l.131) general mex form - "PROOF; 24,000 in-use walks, 160-443 gears, 0 mismatches".
42. W42 (l.132) the counting bound `L <= 2m/(1 - 2H_S)` - PROOF.
43. W43 (l.133) twin-candidate mex form - KERNEL `triple_mex_form`, `mexT_le`.
44. W44 (l.134) the triple record `F_3(G) = 3m` exactly - KERNEL `triple_law`, `triple_upper`,
    `triple_attained`.
45. W45 (l.135) the `C`-identities - "PROOF; all five identities, 10 wheels, 0 mismatches".
46. W46 (l.136) closed form of `C(j)` - "PROOF; 6 wheels, 0 mismatches; `T` brute-forced to
    `j = 12`".
47. W47 (l.137) the hop law and the collapse - "PROOF; 12 layers, 391,048 positions, 0 exceptions;
    sharp in the other order".
48. W48 (l.138) nested form and lazy cost - "PROOF + MEASURED, 7 wheels".
49. W49 (l.139) the per-gear transform - "PROOF + exact DFT, 5 wheels, 32,077 frequencies, max error
    1.1e-16".
50. W50 (l.140) full spectral support - "PROOF; minima 3.3e-07 to 3.1e-05, never 0".
51. W51 (l.141) the striker-parity bit - "PROOF (one character sum per gear); 10 wheels, exact".
52. W52 (l.142) the XOR run reaches the record - "MEASURED, 10 of 10 wheels, both parities of `m`".
53. W53 (l.143) the correlation is a true product - KERNEL `corr_prod`, `pair_corr`.
54. W54 (l.144) the holes (`d = 4`; triple view `d = 2`, `3`) - KERNEL `no_pair_gap_four`,
    `no_start_gap`.

W55-W65 (`top_machine_4.md`):
55. W55 (l.150) the gear-zone identity - KERNEL `smooth_zone`, `smooth_zone_num`,
    `wheels_smooth_zone` (= X7).
56. W56 (l.151) the in-use record is the largest gap of a finite list - "PROOF (from W55); 36
    machines + 24 sweep points, 0 exceptions".
57. W57 (l.152) the proved lower bound `F_range >= sqrt(N) - s(q) - 2` - PROOF.
58. W58 (l.153) no bound of the parity kind - "PROOF + MEASURED, 36 machines".
59. W59 (l.154) where the covering bound dies - "PROOF (Mertens) + MEASURED"; "classifies 35 of 36
    machines".
60. W60 (l.155) the ceiling on union bounds - PROOF.
61. W61 (l.156) in use the tail is empty - "MEASURED, 26 of 27 in-use machines".
62. W62 (l.157) the core/tail rule - "PROOF from W16 (sketch; being closed in `top_machine_7.md`);
    0 mismatches on 13 known records, 89 sets decided".
63. W63 (l.158) the additive form holds at exactly the sets with an empty core - "PROOF (mechanism)
    + MEASURED, 64 of 89; pre-registered as refuted with `{13..41}` named in advance".
64. W64 (l.159) no saturation, `F_range = Q - 160 - u` at `q = 5` - "PROOF (two exact causes) +
    MEASURED, 24 + 12 points".
65. W65 (l.160) the two regimes and the crossover - "MEASURED, 36 machines; the pre-registered
    ceiling `A <= 400` refuted (419)".

W66-W75 (`top_machine_5.md`):
66. W66 (l.166) the sharp mex criterion - "PROOF (one line) + MEASURED, 94,774 positions, 18 wheels,
    0 exceptions; predicts "0 failures" at 26 of 26 gear sets".
67. W67 (l.167) exactly one gap length has an odd count - "PROOF (from W7) + MEASURED, 15 wheels".
68. W68 (l.168) every counting law is a tooth-count law - "PROOF + MEASURED, 23 wheels, 0
    mismatches everywhere".
69. W69 (l.169) the two ceilings corrected - "PROOF (mechanism) + MEASURED, 14 of 14".
70. W70 (l.170) the symmetry group corrected, order `2^{#odd gears}` - "PROOF + brute force at
    `W = 30, 70, 105, 165, 210, 286, 385`".
71. W71 (l.171) the sharp parity threshold - "PROOF + MEASURED, 35 gear sets, 7 boundary pairs, 0
    exceptions; tiling/parity equivalence 28 of 28".
72. W72 (l.172) the anchor rescaling law - "PROOF (mechanism) + MEASURED, **30 of 30 exact**";
    validation "`6 F(M)` against the **real** twin-candidate max gap at `p_n#` by direct sieve, **7
    of 7 exact**, `n = 3..9`".
73. W73 (l.173) the certified column mex - "PROOF (self-certifying) + MEASURED, 890,501 walks, 0
    mismatches".
74. W74 (l.174) the hop collapse transfers - "PROOF + MEASURED, 18 pair layers, 4 column layers,
    10,860 hits, 0 exceptions".
75. W75 (l.175) the anchoring dichotomy - "PROOF + MEASURED, 23 wheels".

W76-W85 (`top_machine_6.md`):
76. W76 (l.181) the zone rule - "PROOF; KERNEL as `quiet_zone` (= X8); 45 machines, every cell of
    `[1, Q^2]`, 0 exceptions".
77. W77 (l.182) the two edges, no transition band - "PROOF; 45 of 45".
78. W78 (l.183) the stratification - "PROOF; every dyadic stratum of `(10^4, 10^8]`, 0 violations
    among 5.4 million".
79. W79 (l.184) the family decomposition - "PROOF; 1,510 families at `q = 5`, `Q = 10^4`; 0
    forbidden gcds among 5.4 million pairs".
80. W80 (l.185) the exact count; each family's count independent of `q` - "PROOF + MEASURED, 13
    machines, 0 mismatches".
81. W81 (l.186) the walk in the zone - "PROOF (from W76) + MEASURED, 11,489,920 positions, 0
    mismatches; 600,000 pair walks".
82. W82 (l.187) alignments always occur (prime-gap lower bound) - "PROOF; 48 machines, 0
    exceptions; truth is 3.22 to 24.00 times the floor".
83. W83 (l.188) the record profile is a U - "MEASURED, stratum tables at 7 machines, positions at
    48"; "the bottom stratum makes the record at 28 of 48 machines".
84. W84 (l.189) no upper bound on the zone record is available - "**ROOT** - the conjecture in
    disguise, and the record says so exactly".
85. W85 (l.190) W4 and W24 survive onto the range - "PROOF (W4 inherited, the argument is local) +
    MEASURED (the near-equality)"; "0 in 49,433,381 gaps".

W86-W94 (`top_machine_7.md`):
86. W86 (l.200) the piece law - KERNEL `trace_subset_domino`, `trace_card_le_two`,
    `trace_one_parity`, `ends_join_iff`, `trace_crosses_parity_iff`.
87. W87 (l.201) the matching lemma - KERNEL `domCost_union_parity`, `domCost_run`,
    `piece_one_parity`, `card_le_two_mul_of_coveredBy`; "exhaustive `2^L` subsets, `L <= 14`, 32,766
    sets, 0 mismatches".
88. W88 (l.202) the loaded record rule - KERNEL `cost_le_tail_of_coverable`,
    `coverable_of_cost_le_tail`, `loaded_record_rule`, `record_set_eq`, `record_isGreatest_iff`,
    `coverable_mono`; "6,659 gear sets (5,006 loaded) against full-period scans, 13 known records,
    8,855 triples/quadruples, 0 mismatches".
89. W89 (l.203) the capacity bound - "PROOF (one line from W86); 37 sets, 0 violations, equality at
    all 10 free sets".
90. W90 (l.204) the parity law, derived - KERNEL `boundary_cost`, `boundary_greatest`,
    `parity_law_of_rule`, `rule_gives_parity_law`, `parity_law_agrees`.
91. W91 (l.205) the sharp threshold, derived - "PROOF; 8 values of `m`, 3 of `q'` each, 0
    mismatches; 7 boundary pairs of W71 reproduced".
92. W92 (l.206) the moment vanishing - "PROOF (Boolean-cube expansion of `f^k`); `d = 2..26`
    exact".
93. W93 (l.207) `r(d) = D(d - 1)` - "PROOF ...; `d = 2..26`, 0 mismatches".
94. W94 (l.208) the degree law's converse - "MEASURED (24 of 24); **PROVED at W95**".

W95-W102 (`top_machine_8.md`; l.214-215: "None of these rows is in the kernel yet; all are written
in `Finset` shape"):
95. W95 (l.219) the non-cancellation, with the sign - "PROOF ...; `d = 2..26`, 0 mismatches; 34
    minimum covers each with `mu = (-1)^r`".
96. W96 (l.220) the minimum-cover count in closed form - "PROOF ...; `d = 2..26`, 0 mismatches; 8 of
    8 published multiplicities".
97. W97 (l.221) the universal signature is a cover polynomial - "PROOF; every coefficient
    `d = 2..26`, 0 mismatches".
98. W98 (l.222) the universal census as a cover sum - "PROOF ...; 27 universal `(d, G)` cases, 0
    mismatches; transfer matrix to `d = 22` against brute force".
99. W99 (l.223) the bijection - "PROOF; 8 scan/W22 cases, 0 mismatches".
100. W100 (l.224) the second moment - "PROOF; `d = 3..26`, 0 mismatches".
101. W101 (l.225) the half-turn law - "PROOF (CRT) + MEASURED, 19,896 phase vectors, 0 mismatches;
     6,659 records re-decided".
102. W102 (l.226) the parity-refined capacity bound - "PROOF + MEASURED, 6,659 sets, 0 violations".

X1-X8 (`docs/proofs/23-stack-and-exhaust.md`; l.232-233 "Kernel: `proofs/MachineStack.lean`, 48
declarations, zero sorries, no `native_decide`"):
103. X1 (l.237) a gear exceeding a window length has at most one multiple in it - KERNEL
     `card_dvd_window_le_one`.
104. X2 (l.238) at most two pair positions - KERNEL `card_strikes_window_le_two`.
105. X3 (l.239) stride containment - KERNEL `spans_two_below`, `stride_containment`.
106. X4 (l.240) the lower tier's pattern repeats in full - KERNEL `strikes_add_period`,
     `isOpen_add_period`, `tier_pattern_repeats`.
107. X5 (l.241) non-containment - KERNEL `lt_prod_of_two_le`, `not_spans_self`, `not_spans_below`.
108. X6 (l.242) the exhaust cap - KERNEL `exhaust_home_or_echo`, `openNum_iff_prime`,
     `open_iff_twin`, `stack_open_iff_twin`, `wheels_open_iff_twin`.
109. X7 (l.243) the zone law - KERNEL `smooth_zone_num`, `smooth_zone`, `wheels_smooth_zone`.
110. X8 (l.244) the quiet zone - KERNEL `quiet_zone`.

X9-X24 (`exhaust_1.md`):
111. X9 (l.263) self-similarity - "MEASURED, 4 tiers, 18,095,756 residues, 15 checks each, 0
     exceptions; PROOF in one line (each proof mentions only `q'` and `m`)".
112. X10 (l.264) the run-start count has exactly one exception (`L = 1`) - "PROOF (the shield `-1`
     is the only open residue outside the long arc; the step-2 order has one arc) + MEASURED, 4
     tiers, every `L`, 0 exceptions".
113. X11 (l.265) the zone laws at a raised split - "MEASURED, 4 machines, 21,669,556 cells, 0
     exceptions".
114. X12 (l.266) `CutMono` from `q = 5` - KERNEL `four_mul_lt_prod_gearsIoc`, `cut_two_gt_four_mul`,
     `cut_succ_gt_four_mul`, `cutMono_of_five_le`.
115. X13 (l.267) the exact cause of the degeneracy - "PROOF; `q = 2, 3, 4` fail, `q = 5..13` hold".
116. X14 (l.268) the three gear zones, exact counts - "PROOF (counting multiples) + MEASURED, 4
     ranges, identity exact".
117. X15 (l.269) the redundancy lemma, range form - "PROOF ...; 7,357,725 strikes at
     `N = 10^5..10^7`, 0 exceptions; ready for the Formalist".
118. X16 (l.270) silent gears in pair coordinates - "PROOF (one line) + MEASURED, 5,019 silent
     gears, 0 exceptions".
119. X17 (l.271) two home strikes per open pair - "PROOF (X6 plus both members prime) + MEASURED,
     57,344 incidences, 2.000 per open pair, 0 neither".
120. X18 (l.272) the first non-redundant height `p_1^2` and the depth bound - "PROOF + MEASURED (961
     at `q = 5`, 44,521 at `q = 7`, 0 earlier)".
121. X19 (l.273) the exhaust's share above the window - "MEASURED, exact counts to `10^8` at both
     bases".
122. X20 (l.274) `F_range = max(F_smooth, F_quiet)` - "MEASURED, 9 machines, winner predicted at
     all 9".
123. X21 (l.275) the exhaust's own record - "**ROOT**; W78 with 0 exceptions at 4 machines".
124. X22 (l.276) the U-profile is not universal - "MEASURED, 4 machines, full strata tables".
125. X23 (l.277) W24 transfers exactly - "MEASURED, 4 manifolds, 0 exceptions".
126. X24 (l.278) a tier's family `(1,1)` does not depend on the split - "MEASURED, 2 values of `Q`,
     2 splits".

Not numbered:
127. The cut recursion (l.246-249): "**NEW as an object, STANDARD TOOL for every ingredient**, and
     organisational only".
128. The domination `F(M) - 1 <= A072753` (l.363-364): "is a theorem: `D = 2` is one competitor in
     the maximum"; "Verified exhaustively: A072753 = 2, 4, 10, 24, 31 reproduced at `{5}..{5..17}`,
     and `F(M) - 1` = 1, 4, 6, 10, 17 on the same sets" (l.360-362).
129. Verdict counts (l.290-297): KNOWN 20, KNOWN VARIANT 25, NEW 52, STANDARD TOOL 28, REFUTED 1,
     total rows 126.

## c. UNEXPLAINED REGULARITIES

Rows whose status is MEASURED (or a measured rider on a proved row) and for which the register
gives no mechanism:

1. W32 (l.117): the range record matches the first-hit formula "within one unit at 19 of 21
   checkpoints"; "it cannot be a theorem in general - `W/c(d)` is a mean spacing and long gaps are
   not evenly spread - so **the exactness is the finding**, and it is the thing to try to break".
2. W33 (l.118): "eight blocks of `{7..31}` in four mirror pairs summing to `W - 33`, two residues
   mod 1001"; "measured on one wheel; too thin to claim".
3. W20 (l.100): open pairs equidistributed mod 2, 3, 6 "within 2 per class in every wheel"
   (prior-art column: "CRT on coprime moduli").
4. W24 uniqueness (l.109): "`(3,5)` the only coincident pair and `4` the only identically zero
   length, `d <= 16`".
5. W52 (l.142): "the longest run of ones of the striker-parity bit equals `F_top` exactly", 10 of 10
   wheels; "its proof needs the zero-waste statement".
6. W59 (l.154): the closed form "classifies 35 of 36 machines" (the one exception is not
   described).
7. W61 (l.156): "MEASURED, 26 of 27 in-use machines" (the one exception is not described).
8. W65 (l.160): "the zone wins in 26 of 36, and each `q` has one crossover `N` after which it wins
   for good".
9. W82 (l.187): "truth is 3.22 to 24.00 times the floor".
10. W83 (l.188): "the record per dyadic stratum falls then rises; the bottom stratum makes the
    record at 28 of 48 machines" (X22, l.276, later gives a mechanism: "family starvation").
11. W85 (l.190): "the distance-3 / distance-5 counts agree to 0.02% exactly when 7 is not a gear".
12. W88 boundary (l.202): "moving one gear across it breaks the rule at 605 of 6,659 sets".
13. W101 measured part (l.225): "the two windows do not minimise independently (3,611 of 5,006
    loaded sets, all with four or more core gears), counts alone do not decide (1,875 sets), and
    anchoring at the ends fails on exactly the 210 sets `{7} u {four gears > 13}` at `F = 12`".
14. W102 regime (l.226): "exact on all 1,653 free sets and on every set with core density
    `rho ... < 0.376` (3,184 of 3,184 below 0.3), never exact above `rho = 0.7`"; "the first loose
    set is `{9,13,17,19,23,25}`".
15. X19 (l.273): the share "0 on `(Q, Q^2]`, then 36.9, 62.8, 75.0, 82.0, 86.6%".
16. X20 (l.274): winner predicted at 9 of 9; crossover "`Q ~ 2 x 10^3` at `q = 5` tier 3, above
    `10^4` at `q = 7`".
17. Verdict 1 (l.360-363): `F(M) - 1` and A072753 are "**equal at `{5,7}` only, strictly below at
    `{5}` and at every set from `{5,7,11}` on** (6 against 10; 87 against 117 at `{5..37}`)".
18. W72 validation (l.172; l.375-376): `6 F(M)` equals the real twin-candidate max cyclic gap
    "seven times out of seven" ("12, 30, 42, 66, 108, 150, 204").
19. W37 (l.122): "`F_top` falls by 3 at even `m`, by 1 at odd `m`" - MEASURED, 16 steps; the
    prior-art cell calls the `F_top` step "a corollary of W17".

Measured first, mechanism supplied later in the same register (listed for completeness): W18 (l.98)
-> W95/W96 (l.219-220); W25/W26 (l.110-111) -> W92/W93 (l.206-207); W31 (l.116) -> W62/W88
(l.157, l.202); W94 (l.208) -> W95; W30 (l.115) "corroborating W17/W71"; W38 (l.123) "an immediate
corollary of W17"; W64's constant 160 (l.159) -> "IS `s(5)`".

## d. OWNER'S WORDS

1. l.36-43: "**Vocabulary since 2026-09-07 (the owner's, canonical).** ENGINE = the primes up to
   `q`; MANIFOLD = the primes in `(q, q#]` as a machine on the raw line ...; VALVES = the engine
   acting inside the manifold's open set (formerly "the clutch"); EXHAUST = every tier above the
   manifold." Followed through as written: "Rows W86 onward use these words; rows W1-W85 keep the
   words they were written in" (l.42-43); "the Lean namespace stays `TopMachine`" (l.38-39).

No other instruction, idea or prediction is attributed to the owner in this file.

## e. CLOSINGS

1. W9 (l.89): "**REFUTED** as a universal statement - false as soon as `N_1 = 0`"; superseded by W67
   (l.167) - (i) (the condition is quoted; no numeric instance in this file).
2. W16 (l.96): "it is the route that left Ziller-Morack at a conjecture verified to `p = 73`, so it
   is a vehicle, not a lever" - (iii) outside name.
3. `top_machine_1.md`'s "W2" reading (l.47-48, l.117): ""the wheel record is a hard ceiling never
   reached" is *refuted*"; "the wheel record IS reached, at 0.005% to 10.9% of the period"; "an
   artefact of stopping at `N = 10^7`" - (i).
4. W19 (l.99): "it says `F_top` cannot be imported from any other pattern-sieve, which kills a class
   of shortcuts. It does **not** reduce Polignac `2k` to the twin case, because scaling changes the
   difference" - (ii), KERNEL conjugacy cited.
5. W20 (l.100): "closes off "the wheels have their own anchor"" - (i) measured (12 wheels) with the
   label "CRT on coprime moduli".
6. W28 (l.113): "The "unique total collision" reading is presentation, not new mathematics; do not
   put it forward as a finding"; "explains why the clump near 0 is not evidence of anything global"
   - (iii) ("textbook CRT").
7. W34 (l.119): status "PROOF (a count)"; "**no set of top gears can anchor, for any split**";
   "closes a whole family of approaches (no large-prime set anchors)" - (ii), with the status's own
   words "(a count)".
8. W35 (l.120): "forbids any directional or drift argument - kills a family of would-be proofs
   cheaply" - (ii) via "mechanism = W7"; also W7 (l.87) "forbids any drift argument".
9. W39 (l.129): "Not a route to the window: `F_top < q'` fails badly at the real anchor" - closed
   with that phrase; no instance quoted in this file - (v) within this file.
10. W42 (l.132): the counting bound "dies exactly where it is needed - see W59, W60, W61" - (ii),
    cited rows.
11. W50 (l.140): the spectrum "**cannot decide `F_top`** (a signed sum's positivity is not a support
    question)"; "wall-mapping: do not spend rounds on a spectral attack on the blocked record" -
    (ii) PROOF, plus the label "a re-expression of the widely understood reason circle-method
    analysis gives no tuple lower bounds".
12. W52 (l.142): "this is pushing on the parity problem from the inside (Selberg 1949; Tao ...) -
    expect it to bound the sieve record, not the primes" - (iii) outside name.
13. W55 (l.150): "the bottom of the range contains **no twin-prime information at all**" - (ii)
    KERNEL identity, with outside name "the Stormer-Lehmer problem".
14. W56 (l.151): "**any theory that predicts the record from densities is measuring the wrong
    thing**" - (ii) PROOF from W55.
15. W57 (l.152): "a floor, and floors do not deliver twins" - closed with that phrase.
16. W58 (l.153): "kills "extend the parity law to the in-use machine"" - (ii) PROOF + MEASURED.
17. W59 (l.154): the covering bound "never sees the gear-zone record" - (ii).
18. W60 (l.155): "**the in-use next-opening bound is not reachable by counting** - a wall edge,
    stated exactly"; "the in-use record exceeds it by 4 to 520" - (ii) with instances.
19. W61 (l.156): "the parity apparatus measures nothing" in use - (i) measured, 26 of 27.
20. W63 (l.158): the additive form "fails at all 25 with a core"; "pre-registered as refuted with
    `{13..41}` named in advance" - (i).
21. W64 (l.159; verdict 4, l.402-408): "**KNOWN - and demoted. The measured constant 160 IS
    `s(5)`**"; ""No saturation" is not a phenomenon; it is W57's bound running at equality with a
    Diophantine constant" - (iii) outside name (Lehmer), with the instance `160 = 2^5 * 5`,
    `162 = 2 * 3^4`.
22. W65 (l.160): "the pre-registered ceiling `A <= 400` refuted (419)" - (i).
23. W72 (l.172; l.373-377): "the rescaling does **not** put `F` on `h_2`'s normalisation";
    "**W72's "free external check" does not exist as written**" - (i), "A288815 gives 18, 66, 150,
    192, 258, 366 at `n = 3, 5..9` against `6F` = 12, 42, 66, 108, 150, 204".
24. W76 (l.181): "scaffolding, not leverage: it is the reason the window's arithmetic above `Q` is
    entirely prime-distribution arithmetic - precisely the difficulty being routed around" - (iii)
    ("the Legendre-Meissel-Lehmer partial sieve").
25. W84 (l.189): "**ROOT** - the conjecture in disguise"; "it is the parity problem (Selberg 1949;
    Tao ...)" - (iii). The row carries its own correction: "an upper bound needs an open pair from
    *any one* of W79's families, i.e. a **finite disjunction** of binary prime problems ... Still
    parity-blocked, so the reading survives; the sharp phrasing does not".
26. W88 (l.202): "It is exponential in the core, so it decides records, not the window" - closed
    with that phrase.
27. W89 (l.203): "superseded by W102"; W94 (l.208): "superseded".
28. W91 (l.205): "closes the "free tiling iff `q' > F + 1`" guess refuted in d5" - (i) by
    reference; the instance is not quoted here.
29. W101 (l.225): "the minimisation is reduced to a scan of `W_core` and its structure is exhausted;
    what is left is a complexity question, class (b)" - (iii) label.
30. W102 (l.226; verdict 3, l.331-336): "says exactly where capacity counting stops working:
    **before** the window regime. A wall-map entry, not a lever"; "the in-use manifold sits at
    `rho > 1`" - (ii) PROOF + MEASURED; the closed thing is a count ("capacity counting") - (iv) by
    its own description.
31. X5 (l.241): "**NEW as a stated observation, mathematically trivial.** ... **Do not present it
    as a theorem**" - (iii) label.
32. X6 (l.242): "the cap is real, but it is also exactly the shape of the parity obstruction:
    "capped to the motor plus one machine" restates *why* the classical route stalls" - (iii).
33. X18 (l.272): "grades the exhaust by depth; nothing located uses the grading, and nothing here
    does either" - (v).
34. X21 (l.275): "**THE EXHAUST'S OWN RECORD IS ROOT**"; "the root, at the exhaust's rung. Not a gate
    item" - (iii), "the parity problem".
35. X22 (l.276): "it **corrects W83**"; "W83 is not a law of the zone" - (i), "**fails** at `q = 7`
    tier 3 (23 against a maximum of 35 in the sixth stratum)".
36. X23 (l.277): "Three more confirming instances of a proved identity, not new evidence"; "none
    beyond W24" - (iii) label.
37. X17 (l.271): "none beyond X6; handle with the same care" - (iii) ("a restatement of X6, the
    sieve to the square root").
38. Verdict 4 of 2026-09-07 (l.337-343): "**The exhaust's first pass adds no new mathematics and
    says so.** ... nothing here is a lever" - (iii), each row named after an outside result
    (Bertrand, Eratosthenes, Buchstab).
39. Verdict 1 (l.347-351): "The first version of this verdict said `F_top + 1` **is** `h_2` and
    Conjecture 6 **is** the project's window statement. Both identifications are false from the
    third primorial on" - (i), "6 against 10; 87 against 117 at `{5..37}`" (l.363).
40. Verdict 1, doc 20 (l.382-386): "doc 20's Theorem A (`K = 1..10`) is *not* a partial result
    toward Conjecture 6 and must not be filed as one" - (ii)/(iii): reason "They strengthen the
    project's window statement along different axes and **neither implies the other**".
41. Verdict 5 (l.409-414): "It remains parity-blocked (Selberg 1949; Tao 2007), and FKMPT
    arXiv:1802.07604 **Remark 7** already names the `I_p = {0,2}` sieving system, so any asymptotic
    phrasing lands inside their theorem" - (iii).
42. Naming correction (l.425-430): "`F_top` is **not** the paired Jacobsthal function minus one, and
    the name must **not** be adopted ... They agree at `{5,7}` and nowhere else beyond it" - (i).
43. Corrections of earlier rows by later rows: W8 by W70 (l.88, l.170); W10 by W69 at `q' = 2`
    (l.169) and its count column by X10 (l.264); W17's hypothesis by W71 (l.171, "sufficient at both
    parities and **not necessary** at even `m`"); W83 by X22.
44. W3 (l.83): "on its own it proves nothing about windows"; W4 (l.84): "A constraint on the
    complement, not on primality"; W17 (l.97): "Its hypothesis is the opposite of the window regime";
    W29 (l.114): "the hypothesis is the easy regime (no long letters), and it bounds where twins
    *can* be, not that one *is*"; W33 (l.118): "location, not existence" - each closed with the
    quoted phrase, no instance - (v)/(iii) as written.
45. W14 (l.94): "the fuel cap becomes `k <= (x_k - x_0)/2` and is **vacuous**" - (ii) PROOF +
    MEASURED.

## f. LOOSE ENDS

1. W32 (l.117): "the exactness is the finding, and it is the thing to try to break" - the only later
   mention is the RIDER in the same cell (fails on the engine's window `N = 18..570`).
2. W79 (l.184): "This is where to push"; "a referee will call it bookkeeping unless something is
   *done* with the family structure"; verdict 5 (l.409): "that is the one place to push". Nothing
   later in the file does anything with the family structure.
3. W81 (l.186): "it lets the zone be probed at `Q` far past any sieve scan - exactly what is needed
   to test W79's family predictions at large `Q`". No such test is recorded in the file.
4. W18 (l.98): "an exact per-period identity, which survives being combined with a density
   estimate. More promising than the extremal statement alone"; W99 (l.223): "the shape a density
   estimate can be attached to". No density estimate is attached anywhere in the file.
5. W17 (l.97): "the base of any induction that adds small gears to a large-gear core"; W39 (l.129):
   "the right primitive for an induction that adds small gears one at a time, and cheap to
   formalise". No such induction appears in the file.
6. W24 (l.109): "the "same class count implies same polynomial" mechanism generalises" - not taken
   further.
7. W25 (l.110): "the only located mechanism that makes a gap count *not grow* with the gear set - a
   genuine lever on record-stretch questions"; W92 (l.206): "the lever named at W25 is now a
   theorem". No use of the lever on a record-stretch question is recorded.
8. W31 (l.116): "this is where the leverage is"; W62 (l.157): "If anything here reaches the target,
   it goes through W31/W62". Followed to W88 (l.202) "it decides records, not the window" and W101
   (l.225) "what is left is a complexity question, class (b)".
9. W56 (l.151): "What was not located anywhere: any study of the gap structure of the
   Stormer-Lehmer list itself."
10. W22 (l.107): "**not in the kernel**" (the register row; objects_ledger.md l.715 says "the gap
    census law in the kernel (L22 / W22, round 37)").
11. l.214-215: "None of these rows [W95-W102] is in the kernel yet".
12. X15 (l.269): "ready for the Formalist".
13. X6 (l.242): "Read Holt 2026 before writing this up".
14. X10 (l.264): "W10's statement should carry `L >= 2`".
15. l.250-252: "**Bertrand is what is actually needed for tier non-emptiness**, and the file should
    say so."
16. Verdict 5 (l.415-417): "A live neighbour worth reading: **van Doorn & Tang** ...".
17. l.388-389: "What doc 20 **should** cite is **A072753 itself**".
18. W22 (l.107): "**Cite Brown in any write-up**".
19. Coverage limits 2026-09-06 (l.461-472): "Three sources could not be read: Hagedorn's 2009 paper
    ..., Eckford Cohen's *An analogue of a result of Jacobsthal*, and the OEIS pages
    A288815/A048669/A048670"; arXiv PDFs "read via ar5iv HTML ... possibly missing remarks buried in
    proofs".
20. Coverage limits 2026-09-07 (l.488-502): (iv) "whether they normalise by `2^{-1}` (W101's map)
    is therefore not known"; (v) "the counts of minimum edge covers of paths (W96's ingredient) were
    not checked against a sequence page"; (vi) "No search was run for the difference-formula shape
    of W98 outside Brown and Holt"; (vii) "Nothing was searched for X19's Buchstab framing".
21. W52 (l.142): "attractive because the parity bit has a product formula while the record does
    not" - cautioned in the same cell, not taken further.
22. W45 (l.135): "**the sharpest re-expression located**: it makes the real-teeth (`D = 2`)
    two-class record the support edge of an exactly computable function" - no later use recorded.
23. W33 (l.118): "measured on one wheel; too thin to claim" - not extended.
24. W35 (l.120): "Publish as a lemma, never as a discovery".

## g. CONSTRUCTION ARGUMENTS

1. W3 -> W4 (l.83-84): "every strike has a partner strike of the same gear at distance exactly 2";
   "`n`, `n + 4` open implies `n + 2` open; a gap of exactly 4 is impossible". Stops at l.84:
   "local rigidity: a length-5 window with one open pair is forced to contain a second. A
   constraint on the complement, not on primality".
2. W6 / W10 (l.86, l.90): "the clump attains the run ceiling with no search, so W10's lower bound
   needs no CRT"; "longest run of open pairs `= q' - 3`".
3. W7 / W35 (l.87, l.120): the mirror "halves every exhaustive search; forbids any drift argument".
4. W13 (l.93): "every gap of `M + g` is a gap of `M` or a merge of consecutive gaps whose interior
   openings `g` strikes" - "the ladder step".
5. W14 (l.94): "the wheels' grammar puts no brake on one gear's sweep, unlike the motor's" - the
   fuel cap "is **vacuous**".
6. W17 (l.97): "every gear `> 2m + 1` implies `F_top = 2m - (m mod 2)`. The record is decided by the
   parity of the gear COUNT and by nothing else". Stops at: "Its hypothesis is the opposite of the
   window regime".
7. W28 (l.113): "all `m` gears strike on exactly `2^m` classes, of which exactly two (`n = 0`,
   `n = -2`) have every gear on the same tooth - **the origin is the unique total collision, and
   the clump is its shadow**".
8. W29 (l.114): "with every gear `> L + 1`, no three distinct traces pairwise intersect
   (pairwise-intersecting distance-2 dominoes lie in a span of 2). Hence the record cover is a
   **perfect tiling for even `m` and carries exactly one unit of waste for odd `m`**". Stops at:
   "the hypothesis is the easy regime (no long letters), and it bounds where twins *can* be, not
   that one *is*".
9. W34 (l.119): "an anchoring gear needs `g - 2 <= 2`, i.e. `g <= 4`, so **no set of top gears can
   anchor, for any split**".
10. W39 (l.129): "if every gear `> 2m`, the next open pair after `x` is `x + mex{...}`. `O(m)`
    operations, no scan, no period". Stops at: "Not a route to the window: `F_top < q'` fails badly
    at the real anchor".
11. W42 (l.132): "`L <= 2m/(1 - 2H_S)` ... valid when `H_S < 1/2`". Stops at: "dies exactly where it
    is needed - see W59, W60, W61".
12. W44 (l.134): "a solid triomino tiles, a gapped domino does not"; "the defect `-(m mod 2)` is
    caused by the tooth *separation*, not the tooth *count*".
13. W46 / W50 (l.136, l.140): ""All open" is a per-gear condition and gives one product; "all
    struck" is not, and gives a signed sum"; "a product vanishes iff a factor does ... a signed
    sum's positivity is not a support question". Stops at: the spectrum "**cannot decide `F_top`**".
14. W47 (l.137): "if `g > F_G + 3` the hop chain is at most 2, and a double hop occurs iff
    `y = -2 (mod g)` and the lower gap is exactly 2".
15. W55 (l.150): "for `1 <= n <= Q - 2` the pair `n` is open iff `n` and `n + 2` are both
    `q`-smooth". Stops at: "the bottom of the range contains **no twin-prime information at all**".
16. W60 (l.155): "a union bound over covering patterns controls lengths only to
    `d <= 2 log N / log q'`; the in-use record exceeds it by 4 to 520".
17. W61 (l.156): "certified covers give `F_top >= Q`, so every gear is a core gear; the parity
    apparatus measures nothing".
18. W75 (l.175): "a gear folds the line iff `g - t_g = 1`, i.e. `g = 3` or `g = 2`".
19. W76-W78 (l.181-183): "for every `n <= Q^2`, `n` is admissible iff `n = s P`"; "the rule first
    fails at `p_1^2`; **there is no transition band**"; "in `(Q, 2Q]` admissible = prime or
    `q`-smooth".
20. W79 -> W84 (l.184, l.189): the zone's open pairs are "a finite union of **linear twin-prime
    problems**"; "an upper bound needs a lower bound on the density of open pairs in a short
    interval above `Q`, which is a linear twin-prime problem. Bounded below by ordinary prime gaps,
    unbounded above". Stops at l.189: "**ROOT**".
21. W82 (l.187): "any prime gap in `(Q, 2Q]` free of `q`-smooth numbers is a run of struck pairs, so
    the zone record is at least the largest such gap".
22. W86 (l.200): "in a window of length `L` a tail gear (`g > L + 1`) shows a subset of one
    distance-2 domino, inside one parity class; a gear can join the two ends of the window **iff**
    `g <= L + 1`".
23. W88 (l.202): "`[0, L)` is coverable iff `min over core phase vectors of D(U) <= t(L)`"
    ("sufficiency by assigning one piece per tail gear and CRT"). Stops at: "It is exponential in
    the core, so it decides records, not the window".
24. W90 / W91 (l.204-205): "the defect is the one cell with no partner in its own parity class"; "at
    `q' = 2m + 1` the single core gear offers one ends-joining piece; even `m` leaves runs of `m`
    and `m - 1` (cost `m > t`), odd `m` leaves two runs of `m - 1`, even, cost `m - 1 = t`".
25. W101 (l.225): "multiplying by `2^{-1} mod W_core` conjugates teeth `{0, -2}` to `{0, -1}`".
    Stops at: "what is left is a complexity question, class (b)".
26. W102 (l.226): "a capacity bound is a density bound with slack of order `1/(1 - rho)`, and the
    in-use manifold sits at `rho > 1`". Stops there ("**before** the window regime").
27. X1-X4 (l.237-240): "a gear `g` exceeding a window length `P` has at most one multiple in the
    window"; "hence it strikes at most **two** pair positions"; "a gear two tiers up strikes at most
    two pair positions of any window of the lower tier's period"; "the lower tier's pattern repeats
    **in full**". Stops at l.239: "an upper bound on damage, not a lower bound on survivors".
28. X5 (l.241): "`g < prod G` for `|G| >= 2` ... so no gear spans its own tier ... **Room appears
    exactly two floors up and not before**".
29. X6 (l.242): "for `C < n <= C^2` and any divisor `p > C`, either `n = p` (home strike) or `n` has
    a prime factor `<= C` (echo) - **no primality of `p` is used**. Hence on `(C, C^2]` a pair the
    primes `<= C` leave open **is** a twin prime". Stops at: "exactly the shape of the parity
    obstruction ... Any claim that the cap *helps* must say what it does that a sieve weight does
    not".
30. X13 (l.267): "below the threshold `(cut_0, cut_1]` holds at most one dyadic interval, so
    Bertrand supplies one prime, and one prime `<= b` never exceeds `b`".
31. X15 (l.269): "`n = gm <= N < g^2` forces `m < g`, whose least prime factor is a smaller gear".
32. X16 (l.270): "a gear `g > N/2` touches exactly the two pair positions `g` and `g - 2` of
    `[1, N]`, both containing the number `g`".
33. X17 (l.271): "every pair the primes `<= Q` leave open receives exactly two exhaust strikes, both
    home, from the gears `n` and `n + 2` themselves".
34. X18 (l.272): "a number carrying `j` exhaust gears is `>= p_1^j`, so the depth at height `x` is
    at most `floor(log_{p_1} x)`". Stops at: "nothing located uses the grading, and nothing here
    does either".
35. X21 (l.275): "the bottom stratum `(Q, 2Q]` of a tier's quiet zone holds only primes and
    cut-smooth numbers, so its open pairs are the tier's family `(1,1)` - twin primes above `Q` -
    plus pairs with a smooth member". Stops at: "**ROOT**".
36. X22 (l.276): "the bottom stratum is family-starved only while the smooth list is thin".
37. X10 (l.264): "the shield `-1` is the only open residue outside the long arc; the step-2 order
    has one arc".
38. Verdict 1 (l.355-356, l.363-364): "by CRT, `a` and `D` give **any** two residues mod each
    prime, independently"; "The domination `F(M) - 1 <= A072753` is a theorem: `D = 2` is one
    competitor in the maximum".
39. W72 (l.172): "`F(G+{2}) = 2F_2(G)+1`, `F(G+{3}) = 3F_3(G)+2`, `F(G+{2,3}) = 6 F_col(G) + 5`"
    (the sub-lattice coordinate, teeth `{0, -2r^{-1}}`).

---

# 3. research/proof/rule_register_2026-09-20.md - whole file, lines 1-435

The file is a register produced by four reading lanes (A: docs/*.md and the novel index, l.20-136;
B: fields and law files under research/proof, l.140-260; C: top-machine and stack files with Lean
headers, l.264-327; D: theory tree R1-R4, reviews, the wall, l.331-435). Each lane lists rules in
the form "RULE | SCOPE | STATUS | KIND | SOURCE" under three headings (sets/slip/phase,
single-gear, count-based flagged) and ends with "closing lines". Lane A and C rules are numbered;
lane B and D rules are bullets and are cited here by line number.

## a. OBJECTS

1. The register form (l.9): "Form: RULE | SCOPE | STATUS | KIND | SOURCE. Count-based lines are
   flagged."
2. The range of machine q (l.11-12, manager's reading): "the range of machine q, from q to q#, is
   the window of the machine whose gears run to sqrt(6 q#)".
3. Turn (A1, l.26): "from k0 open under set S (period P), gear q strikes exactly the two turns
   t = (±u_q − k0)P^{-1} mod q".
4. The two slips (A2, l.27; C35, l.305): "cycle slip |P_S − P_T| realigns only at P_S·P_T (2·3 vs
   5·7 slips 29); machine slip P_S mod q is what governs blocking"; "Cycle slip (difference of two
   gear-set products) ...; machine slip (period mod a new gear)".
5. Laps (A5, l.30): "adding q' is q' copies of the old pattern each thinned at a different phase".
6. Kill spacings `{a, b}` (A9, l.34): "{a,b} = {2u', q'−2u'}, a+b=q'".
7. The all-gear threat set (A13-A14, l.38-39): "the slots threatened by every gear at once are
   6^{-1}·{X : X² ≡ 1 mod P}, the 2^n sign lifts"; "one coset".
8. Crossed threats and the crossed cloud (A15-A17, l.40-42): "an n-gear machine = one composite
   gear ... + a crossed cloud of 2^n − 2 mixed lifts, mirror-paired".
9. The class tree (A66, l.91): "adding q splits each node into q children, exactly 2 killed at
   closed-form slip positions; never extinct".
10. Shield, killers, misses (A75, l.103): "per lap exactly one shield (q | k), two killers
    (k ≡ ±6^{-1}), q−3 misses".
11. Arcs (A76, l.104; D l.413): "a long arc q−2u−1 ≈ 2q/3 and a short arc 2u−1 ≈ q/3 centred
    exactly on the shield".
12. Root block / root event (A46, l.71; A87, l.115): "unique root (one least prime factor per
    blocked slot, all other hits redundant); first root block is q²".
13. Fragile slots (A48, l.73): "slots ... [with] exactly one exposure-ending".
14. Forcing channels (A88, l.116): "gear q cannot bite whenever q | 6k+c for any c ≢ ±1 mod q".
15. Generating polynomial (A90, l.121): "p(x) = prod(q−2+2x)".
16. Collision count `c(g,h;L)` (B l.145): "c(g,h;L+gh)=c(g,h;L)+4".
17. Phase zero / saturation (B l.153; D l.394): "all phases zero <=> struck set a union of ideals
    <=> open set closed under divisors and under multiplication by numbers coprime to G".
18. Openings as blocks (B l.156): "an opening of L>=2 pairs is a maximal block of L+2 open
    integers".
19. Twisted copies (B l.159): "the top machine is 2(pi(Z)−pi(q)) coherent twisted copies of the
    bottom one".
20. Home columns / placement (B l.160).
21. Squared phase (B l.164): "adding g places every lower gear h's field in (g²,g'²) at the SQUARED
    phase (g mod h)²".
22. Failing vectors (B l.165): "a phase vector fails iff it sits just before a struck wheel run of
    length >= L".
23. Bands and caustics (B l.167): "first strike at e=sh−r² - a parabola per band with apex at
    h=g/q".
24. Gear field (B l.170): "gear g's field is g·(survivors of {5..g−1}), period g·prod h".
25. Field ids (B l.174-176): "higher:g", "higher1:g", "products:j", "squares", "largest-factor
    fields".
26. Dilates `F_j` (B l.172, l.236): "F_{j−1} = (F_j ∩ 5S)/5".
27. CRT glue, shadow, move (B l.177-180): "a two-colouring of the whole gear set with bases x_0+1 /
    x_0+1+v"; "exactly two single-sided offsets, h±v".
28. Half-column and fibre (B l.187): "exactly three distances have half-column c - 2c, 4c−1,
    4c+1".
29. Uncoupled distances (B l.188).
30. Letter gap `a_L`, forced gear, spare gear, sole striker (B l.192-196).
31. Fibres, head, freeze (B l.202-205).
32. Families `A_y`, `B_y`, `O_y` (B l.209-211): "O_y contains every twin of the window and has
    |O_y|/W = prod(1−2/g) exactly".
33. Square-built machine, band, cycle (B l.212-216, l.248).
34. Hinge gear (B l.219-221).
35. The bar (B l.235; C45, l.315; D l.415): "|Bar(g)| = (g+1−χ(2)−χ(−2))/4".
36. Descent teeth on the t-line; the primorial spiral's landing `E` (C32-C34, l.302-304).
37. Junction (C36, l.306; A61, l.86).
38. Prefix `[1,W(q)]`, twin column `d_0`, square column `W` (C31, l.298).
39. Letters PAD/UP/DOWN, legal words, `J_max`, `A_kill`, `PSORD` (D l.338-341).
40. `Q*_J`, `Φ = B_{L+1}`, remainder `R`, `B_k`, `D_k(M)` (D l.342-350).
41. `Leg(v)`, `N(v)` (D l.356, l.359).
42. `A(K)` (D l.368): "A(K) = 2,5,7,16,22,28,37,45,68,88,101,115 at K=1..12".
43. Shift vector, kill distance `d(p)` (D l.370-371).
44. Valve family label, air, onset, port, inventory (D l.390-393): "every open pair of the quiet
    zone carries a label (s,s') with gcd | 2 ... one valve per family".
45. The descent / turn `m` (D l.396): "turn m of Q is the top slice of the window of the machine
    {5..y_m}, y_m = sqrt((m+1)Q)".
46. Frontier constant `c` (D l.397-398).
47. Mirror axes, flips, walk of flips (D l.401); the carry wall (D l.402); landings (D l.403-404).
48. Plug rate (D l.406, l.431).
49. D3 nesting `R_g` (D l.409): "the struck set is the disjoint union over gears of g·R_g".
50. The wall's faces A-E, O (D l.435).

## b. EXACT LAWS (one line each: place, short name, STATUS as written, KIND flag)

### Lane A (numbered 1-103; pattern unless marked count)

1. A1 (l.26) Turn law - "PROVED paper, brute-forced all sub-machines <=3 gears from 5..29, 0
   mismatches".
2. A2 (l.27) Two slips - PROVED paper.
3. A3 (l.28) Slip covers - PROVED paper.
4. A4 (l.29) CRT composition - "PROVED paper + verified".
5. A5 (l.30) Merge/lap law - "PROVED paper, full gap histograms matched, 4 extensions".
6. A6 (l.31) Chain condition - "PROVED paper, exact 15 cases; necessity KERNEL
   (MergeLaw.interior_gap_mod)".
7. A7 (l.32) Deletion spacing - "PROVED paper, tight at q=13,19".
8. A8 (l.33) Saturation - "PROVED paper, 48 pairs, 0 violations".
9. A9 (l.34) Two-teeth kill spacing T1-T4 - "PROVED kernel (TwoTeeth.*); value law MEASURED full
   joint periods 11->13...29->31".
10. A10 (l.35) Alignment law - "MEASURED, 103 sets incl. 5-6 gears, 0 failures".
11. A11 (l.36) Shortest run 1; two consecutive exposed slots - "MEASURED / PROVED".
12. A12 (l.37) k-fold validity - "PROVED + MEASURED".
13. A13 (l.38) Square roots of unity - "PROVED paper, verified n=1..4".
14. A14 (l.39) the threat set is a group - "MEASURED, 8,985 checks, 0 disagreements".
15. A15 (l.40) Crossed threats = slip inverse - "PROVED paper, all 28 pairs to 29, 0 failures".
16. A16 (l.41) Pair coincidence taxonomy - "PROVED paper, 66 pairs".
17. A17 (l.42) Accumulation model - "verified to n=3".
18. A18 (l.43) Lap-phase transfer - "PROVED paper, validated r=1 (5 steps), r=2".
19. A19 (l.44) Deletion ladder - "PROVED paper, 32 (M,j) pairs".
20. A20 (l.45) Q*_J word-legal criterion - "PROVED paper, exact 8 steps 11->13...37->41".
21. A21 (l.46) Phase saturation - PROVED paper.
22. A22 (l.47) Tooth-sharing pinning - "PROVED paper, 60/60 pairs p<2000".
23. A23 (l.48) Mirror/affine group - "PROVED paper + KERNEL pieces, exhaustive at m11/m13".
24. A24 (l.49) Antipode law - "PROVED kernel (antipode_exposed11/29)".
25. A25 (l.50) Reversal law - "PROVED paper, dictionaries m23-m37 exactly reverse-closed".
26. A26 (l.51) Feedback loop / square-root tower - "PROVED paper, exact y=11..1009".
27. A27 (l.52) Bounded-depth blindness - "PROVED paper, constructions z=13..997".
28. A28 (l.53) Phase relation dies at the square root - "MEASURED exactly"; kind "pattern (route
    REFUTED)".
29. A29 (l.54) Gear/cofactor duality - MEASURED.
30. A30 (l.55) Counts are phase-blind - PROVED paper.
31. A31 (l.56) Phase is complete - PROVED paper.
32. A32 (l.57) Sub-machine phase floor is weak - MEASURED.
33. A33 (l.58) mex localisation - "REFUTED to y=509".
34. A34 (l.59) Stride = mex of the union of tooth schedules - "PROVED paper + script".
35. A35 (l.60) Span law - PROVED paper.
36. A36 (l.61) Maximal-chain anatomy - "MEASURED full period".
37. A37 (l.62) No universal chain cap - REFUTED.
38. A38 (l.63) Maximal gaps are strongly isolated - "MEASURED y=19..29".
39. A39 (l.64) No design freedom (CRT collapse) - "PROVED paper, ratio 1.000 at y=7..29".
40. A40 (l.65) Free covering symmetries are translation + reversal - "PROVED, all eleven y=5..41
    recomputed".
41. A41 (l.66) Factorised spectrum + no truncation - "PROVED + MEASURED".
42. A42 (l.67) Gear 3 annihilates the one correlated term - "PROVED, 0 violations to P=4.8e6;
    fails for sets omitting 3".
43. A43 (l.68) Independence / E_q = 0; lockstep - PROVED kernel.
44. A44 (l.69) Class-count floor + periodicity + nesting (L6, L9, L10) - "PROVED kernel / paper".
45. A45 (l.70) External impotence (L4) - PROVED paper.
46. A46 (l.71) Root law in the window - "PROVED + MEASURED" ("4,327 events, 4,327 root, 0
    redundant").
47. A47 (l.72) Which gears can bite - "PROVED + MEASURED".
48. A48 (l.73) Fragile slots - MEASURED ("55 of 1,024 slots").
49. A49 (l.74) Blocked pair = the unique order-2 subgroup; no semigroup - "PROVED / REFUTED as
    lead".
50. A50 (l.75) Gear-restriction dichotomy - PROVED paper.
51. A51 (l.76) Stack non-containment X5, exhaust cap X6 - "PROVED kernel (proofs/MachineStack.lean,
    48 decls, 0 sorries)"; kind "pattern (X6 KNOWN)".
52. A52 (l.77) Record parity law W17/W90 - "PROVED kernel (parity_law)".
53. A53 (l.78) Collision law W29 - "KERNEL + MEASURED 11/11".
54. A54 (l.79) Domino form W3/W4 - PROVED kernel.
55. A55 (l.80) Loaded record rule W88 - "PROVED kernel both directions, 6,659 sets, 0 mismatches".
56. A56 (l.81) Half-turn W101 - "PROVED (CRT) + 19,896 phase vectors".
57. A57 (l.82) Mex walk W39/W66 - "PROVED kernel (IsLeast) + 1.4M positions".
58. A58 (l.83) Anchor rescaling W72 - "PROVED + 30/30 exact".
59. A59 (l.84) Smooth zone W55 - "PROVED kernel (smooth_zone)"; kind "pattern - KNOWN
    (Størmer/Lehmer)".
60. A60 (l.85) Quiet-zone families W79 - "PROVED + 5.4M pairs".
61. A61 (l.86) Junction theorem - EXACT.
62. A62 (l.87) Walk-tooth frame - "PROVED + 832,915 checks, 0 mismatches".
63. A63 (l.88) Square phase vector; QR bar - "PROVED + 493,101,490 checks, 0 disagreements".
64. A64 (l.89) Island witness / reachability - "EXACT, 0 exceptions in 17,748 primes to 200,000".
65. A65 (l.90) Corridor resonance - "MEASURED m17-m31 full period".
66. A66 (l.91) Class tree - PROVED paper.
67. A67 (l.92) Event horizon + layer law - "PROVED + y=13..79 / 9 layers".
68. A68 (l.93) Composite root law - "verified (13-window)".
69. A69 (l.94) Anchor chain law L1-L3 - "PROVED kernel (chain_law, neighbour_of_hit,
    phase_bijective)".
70. A70 (l.95) Phase-vector reordering - PROVED paper; kind "pattern - DEFLATED: the count is blind
    to F".
71. A71 (l.96) Combining more small gears filters out the cheapest candidates - "MEASURED
    k=10^9..10^11".
72. A72 (l.97) Extremal coverings have no pattern across y - "MEASURED y=17..31".
73. A73 (l.101) ±1 walk - "PROVED paper, all sub-machines <=4 gears from 5..59".
74. A74 (l.102) Frame correction - "PROVED + 3,335 comparisons, 0 disagreements".
75. A75 (l.103) Tooth budget - PROVED paper.
76. A76 (l.104) Arcs - "PROVED, 0 failures to 20,000".
77. A77 (l.105) Self-blocking - "PROVED, 0 failures to q=2000".
78. A78 (l.106) u_q = k iff q is 6k±1 - "MEASURED every gear to 60".
79. A79 (l.107) Slot 0 always exposed - PROVED paper.
80. A80 (l.108) Forward schedule closed form - "PROVED + MEASURED (60 of 179,643 gears constrain at
    W=16)".
81. A81 (l.109) One-kill lemma - "PROVED, brute-forced L=5..40, gears to 400".
82. A82 (l.110) Minimal size law - "PROVED, exhaustive to q=19, construction for all 45 odd primes
    <200".
83. A83 (l.111) Factorisation law - "PROVED, 0 exceptions".
84. A84 (l.112) Gear 3 / gear 5 laws - PROVED paper.
85. A85 (l.113) Per-gear usefulness threshold - "PROVED + 4,525 (q,L), 0 exceptions".
86. A86 (l.114) Shield law in one line - "PROVED / MEASURED 8,985 checks".
87. A87 (l.115) L2/L3/L5 - PROVED paper.
88. A88 (l.116) Forcing channels - "PROVED + widened family verified to k=300,000".
89. A89 (l.120) Survivors per period prod(q−2) - PROVED kernel - count.
90. A90 (l.121) Generating polynomial - "MEASURED, 67 sets, 0 failures" - count.
91. A91 (l.122) F_k(y) table; F_k <= (y²−y)/6 "with ratio 0.31-0.71, flat" - "MEASURED exact to
    y=43" - count.
92. A92 (l.123) Increment law F ≈ C·sum q - "MEASURED / REFUTED" - count.
93. A93 (l.124) Capacity barrier - "PROVED arithmetic + MEASURED" - count.
94. A94 (l.125) Overlap counting - "PROVED + MEASURED" - count.
95. A95 (l.126) Hazard - "PROVED (L=1,2,3) / MEASURED to y=100003" - count.
96. A96 (l.127) Covering conjecture N(L) <= P(1−d)^L - "MEASURED, 0 violations to P=4.8e6; fails
    without gear 3" - count.
97. A97 (l.128) Window identity survivors(y,K) = T(6K+1) − T(y) - "MEASURED y=11..1009" - count.
98. A98 (l.129) Forcing budget - "PROVED + MEASURED" - count.
99. A99 (l.130) Spectral L1 ≈ 2.06 per gear - MEASURED - count.
100. A100 (l.131) Band attribution - "MEASURED to 6e6" - count.
101. A101 (l.132) Suppression law, renewal ladder, paired-Holt recursion, depth-sum identity, gap
     census, j2 bounds, twin percentile; "literal-cap <=6, L_bare <= PSORD(q' mod 210) <= 5,
     L <= 2F(M+q')/q' + 1" - "MEASURED / PROVED / KERNEL" - count.
102. A102 (l.133) Conditional density 2C2 = 1.3203 - MEASURED - count.
103. A103 (l.134) First survivor above y at most 169 above y across 5 <= y <= 3163 - MEASURED -
     count.

### Lane B (bullets, cited by line; section A sets/slip/phase l.144-221, B single gear l.225-239, C count flagged l.243-258)

104. l.144 One-orbit reduction - PROVED paper.
105. l.145 Collision period law `c(g,h;L+gh)=c(g,h;L)+4` - "PROVED paper; 248,334 real + 67,400
     random instances, 0 exceptions".
106. l.146 Arc floor - "MEASURED 253 pairs, 0 exceptions"; "fails for random separations at 134 of
     759".
107. l.147 Shared-arc law - "PROVED paper; 14,340 configurations, 0 exceptions".
108. l.148 Twin gears share arc (g+1)/3 - "PROVED paper; 7 of 7 twin, 0 of 246 non-twin".
109. l.149 Block bound; all-pairs form FALSE - "PROVED paper / REFUTED".
110. l.150 Bounded-order obstruction - PROVED paper.
111. l.151 Adding q' contributes (2/q')(1−2 sum 1/g), negative from {5,7,11,13} on - "PROVED paper +
     MEASURED".
112. l.152 Translation lemma - "PROVED paper; 15 of 15 wheels exact translates".
113. l.153 Phase zero = saturation - PROVED paper.
114. l.154 Saturation does not force a twin - "PROVED paper / ROOT".
115. l.155 Period alignment is phase-blind - "PROVED paper (CRT), 0 mismatches".
116. l.156 Openings are blocks - PROVED paper.
117. l.157 Onset - "MEASURED, 0 of 65,115".
118. l.158 "Long openings always hold a twin slot" - REFUTED.
119. l.159 Twisted copies - "PROVED paper; 17,035,903 cofactors, 0 mismatches".
120. l.160 Placement residue law - "PROVED paper, 0 exceptions".
121. l.161 Origin law - "MEASURED, 5 machines".
122. l.162 The window is the clutch's zero-interaction region - "PROVED paper + 5 of 5".
123. l.163 The twin-free record is a joint object - MEASURED.
124. l.164 Machine slip in phase (squared phase) - "PROVED kernel (SquareColumn.offset_strike)".
125. l.165 Failing vectors - "PROVED paper + exhaustive period scans".
126. l.166 Complete location of a new range - "PROVED paper; 233 ranges, 0 disagreements".
127. l.167 Bands and caustics - "PROVED paper, 61,772/61,772".
128. l.168 The predicted twin desert below each caustic apex - REFUTED.
129. l.169 Below the next square the twin locator is CLOSED - "MEASURED exact, machines 5..23".
130. l.170 Gear-field period law - "PROVED kernel (FieldsC)".
131. l.171 No field is periodic while the overlay is - PROVED paper.
132. l.172 Mirror law of a dilate - "PROVED paper, 0 of 171,243 axes".
133. l.173 The mirror about 6gm is carried by the primes dividing 6gm - "MEASURED with mechanism"
     (12 of 12 both ways).
134. l.174 Window-cycle law - "MEASURED, machines 5-31".
135. l.175 Mirror separation of fields - MEASURED ("495/495", "494/495", "products:j mirror at 0.26
     and squares and largest-factor fields at 0").
136. l.176 Order ceiling `j_max = floor(2 log_5 q)` - "PROVED paper + exact".
137. l.177 CRT glue - PROVED paper.
138. l.178 J-run outer law - "MEASURED, 0 of 3,278,972 J-runs".
139. l.179 Shadow lemma - "PROVED paper, 23,880/23,880".
140. l.180 Move lemma - PROVED paper.
141. l.181 "Every 3-run with v>=6, v<min(L,R) admits a glueing colouring" - REFUTED.
142. l.182 Machine slip, concrete - PROVED paper.
143. l.183 No hard attaining run is separable; gears 5,7 in every minimum shared set - "MEASURED
     0/106, 106/106, 0/106, 10/10".
144. l.184 Two diagonals of the rectangle mod gh - PROVED paper.
145. l.185 The machine eats its own denominators - "PROVED paper, 0 exceptions".
146. l.186 Compatibility is not the missing ingredient - REFUTED.
147. l.187 Fibre theorem - "PROVED paper, 0 exceptions".
148. l.188 Uncoupled characterisation - "MEASURED 5,505/5,505".
149. l.189 Twin column = fixed point of the halving descent - PROVED paper.
150. l.190 Pair filter - "PROVED paper, 0 of 872".
151. l.191 Phase-space capacity `prod_p (p−C_p)` - PROVED paper.
152. l.192 Closer law - "PROVED paper, 9/9 rungs".
153. l.193 Forced-gear law - "PROVED paper, 45/45 by class enumeration".
154. l.194 Twin-partner law - "PROVED paper, 4/4 rungs".
155. l.195 Spare-gear lemma - "PROVED paper, 0 of 13,616".
156. l.196 At the attaining 2-run every gear is a sole striker - "MEASURED 90/90".
157. l.197 Correspondence - "PROVED paper, 0 mismatches".
158. l.198 Transfer rule N3 - "PROVED paper, 0 of 832,915".
159. l.199 One-strike rule / pair frame - "MEASURED, 667 walks, 1 exception (q=53), 0 failures".
160. l.200 Square field locates the cuts - "PROVED kernel (Fields.square_column_unique)".
161. l.201 SF-CAP - "PROVED paper; reaches no window from q=17 up".
162. l.202 E2/E3, head and freeze - PROVED paper.
163. l.203 E4 - "PROVED paper, verified g=11,13,17".
164. l.204 Induced-phase law - "MEASURED, 502 sweeps".
165. l.205 The head converts kills into a loss of fibres - PROVED paper.
166. l.206 Fair-rate rule - PROVED paper.
167. l.207 Consequence (no family modulo the lower period pinpoints anything) - PROVED paper.
168. l.208 QR bar law - "PROVED paper, 661/661 and 217/661".
169. l.209 `A_y` contained in the island set or disjoint - "PROVED paper, 661/661".
170. l.210 `k_0 mod 35` takes exactly six values - "PROVED paper, 661/661".
171. l.211 `O_y` is the window in different coordinates - "PROVED paper (identity)".
172. l.212 Band composition S4 - "PROVED paper, 0 failures".
173. l.213 Rough-to-prime law S6 - PROVED paper.
174. l.214 Cross-machine identity S7 - "PROVED paper, 0 mismatches at 16 bands".
175. l.215 Single-gear cycle law S3 - "PROVED paper, minimum 3 in every sample".
176. l.216 S8 (cycle at q# mirrors cycle 0); "open for every machine" - "PROVED paper / REFUTED".
177. l.217 Node 5e - "PROVED paper, exact in all five rows".
178. l.218 Record allocation law - "MEASURED 340 of 348 gear-cells".
179. l.219 Hinge gear non-increasing in q - "PROVED paper + MEASURED, no exception".
180. l.220 Gap spectrum isolates the record - MEASURED exact.
181. l.221 Every length rule tying a stretch to its hinge gear - REFUTED.
182. l.225 Partner law - PROVED kernel.
183. l.226 Forbidden gap 4 - PROVED kernel.
184. l.227 Mirror - PROVED kernel.
185. l.228 Chain law - PROVED kernel.
186. l.229 Piece law - PROVED kernel.
187. l.230 Real separation `3d_g = 6u_g = 1 mod g` - PROVED paper.
188. l.231 Both letters of a gear point at its own home column - "PROVED paper, 1228/1228".
189. l.232 Gear-5 lock - "PROVED paper, >1.7M stretches, 0 exceptions".
190. l.233 Gear 5 owns a flank - "PROVED paper, 8,309 openings, 0 exceptions".
191. l.234 S1 (g² = 1 or 19 mod 30) - "PROVED paper, 23/23".
192. l.235 The bar - "PROVED paper (reciprocity), 0 disagreements to 200,000".
193. l.236 Every field is the primes dilated - PROVED paper.
194. l.237 Confinement - "PROVED kernel (FieldsB.field_confined), 0 of 20 sections".
195. l.238 Neighbour-of-hit - PROVED kernel.
196. l.239 No location rule for the gap - REFUTED.
197. l.243 Quiet-zone opening spectrum exceeds CRT - MEASURED - count.
198. l.244 Alignment fraction 0.78-1.0x uniform - MEASURED - count.
199. l.245 Slice profile - "MEASURED with mechanism" - count.
200. l.246 Clutch coupling - MEASURED - count.
201. l.247 Every joint moment exact to 2^m; level of distribution 1 - "MEASURED, 0 exceptions" -
     count.
202. l.248 Half law S5 - "PROVED paper + MEASURED to 0.5%" - count.
203. l.249 S6's independence ratio - MEASURED - count.
204. l.250 Family-excess identity - "PROVED paper + MEASURED, 130,644 twins" - count.
205. l.251 Location-thickness trade-off - PROVED paper - count.
206. l.252 eta_SF monotone; SF-CAP vacuous from q=17; C* ~ q^{1.30} against q^{0.66} - "MEASURED, 27
     cells / 14 machines / 21 cells" - count.
207. l.253 Twin cell of the joint field-index table = Hardy-Littlewood factor 0.8802 times
     independence - "MEASURED, 5 sections" - count.
208. l.254 Uncoupled sizes are depleted - MEASURED - count.
209. l.255 Counting floor for separability (first reached at y=109) - PROVED paper - count.
210. l.256 The one-third separation maximises expected sharing - MEASURED ("256/256 cells") - count.
211. l.257 Forced-cover count - MEASURED exact - count.
212. l.258 Record capacity A5 - MEASURED exact - count.

### Lane C (numbered 1-52)

213. C1 (l.268) stride containment - "PROVED kernel (stride_containment)".
214. C2 (l.269) non-containment - PROVED kernel.
215. C3 (l.270) Exhaust cap - "PROVED kernel (exhaust_home_or_echo)".
216. C4 (l.271) a pair left open on (cut, cut²] is a twin - "PROVED kernel (stack_open_iff_twin,
     wheels_open_iff_twin)".
217. C5 (l.272) cuts nondecreasing from q = 5; false at q = 2, 3 - "PROVED kernel
     (cutMono_of_five_le)".
218. C6 (l.273) Gear-zone identity - "PROVED paper + kernel (smooth_zone)".
219. C7 (l.274) Zone rule - "PROVED paper + kernel (quiet_zone)".
220. C8 (l.275) The two edges - "PROVED (45 machines, 0 exceptions)".
221. C9 (l.276) Stratification - PROVED.
222. C10 (l.277) Family decomposition - PROVED.
223. C11 (l.278) Alignments always occur - "PROVED (48 machines, 0 exceptions)".
224. C12 (l.279) No upper bound on the zone record - "PROVED (as an obstruction)".
225. C13 (l.280) In-use record = largest gap of the Stormer list - "PROVED paper (36 machines, 0
     exceptions)".
226. C14 (l.281) In use the tail is empty - "PROVED by certificate (26 of 27)".
227. C15 (l.282) No saturation - "PROVED + MEASURED (Q to 10^6)".
228. C16 (l.283) No top-machine anchor exists - PROVED.
229. C17 (l.284) Removal law - "PROVED (16 steps, 0 deviation)".
230. C18 (l.285) Removal independence - "PROVED (9 of 9)".
231. C19 (l.286) Conjugacy - "PROVED kernel (conjugacy)".
232. C20 (l.287) Anchor rescaling - "PROVED paper (30 of 30)".
233. C21 (l.288) Partner law - "PROVED kernel (partner)".
234. C22 (l.289) Gap of exactly 4 impossible - "PROVED kernel (no_gap_four), re-derived from the
     census".
235. C23 (l.290) Alignment law - "PROVED kernel (run_attained, chain2_attained)".
236. C24 (l.291) Piece law - "PROVED kernel (trace_subset_domino, trace_crosses_parity_iff)".
237. C25 (l.292) Matching lemma - "PROVED kernel (lower bound + parity split general)".
238. C26 (l.293) Loaded record rule - "PROVED kernel (loaded_record_rule), 0 of 6,659 sets".
239. C27 (l.294) Parity law with sharp threshold - "PROVED kernel (parity_law), threshold derived".
240. C28 (l.295) Mex form - "PROVED kernel (mex_form) + L50".
241. C29 (l.296) Hop collapse - "PROVED paper (12 layers, 0 exceptions)".
242. C30 (l.297) The zone walk - "PROVED (11.5M positions, 0 mismatches)".
243. C31 (l.298) Prefix inheritance E6/E7 - "PROVED paper (428 rungs; 0 of 8,152 cells)".
244. C32 (l.302) Descent teeth on the t-line - "PROVED kernel (descent_strikes_iff, descent_gap)".
245. C33 (l.303) Landing is column h modulo the base - "PROVED kernel (landing_open_base_iff,
     primorialEnd_modEq)".
246. C34 (l.304) Band gears' forbidden classes; no closed form - "MEASURED (machines 11-2000)".
247. C35 (l.305) Cycle slip / machine slip give no pointer to a twin - "REFUTED (299 machines)".
248. C36 (l.306) Junction theorem - PROVED.
249. C37 (l.307) Arc identity - "PROVED (0 of 10.3M pairs)".
250. C38 (l.308) The origin is the unique total collision - "PROVED (14 of 14)".
251. C39 (l.309) Collision law - "PROVED (0 of 1,354 triples)".
252. C40 (l.310) Half-turn law - "PROVED + MEASURED (3,611 of 5,006 refutations of decoupling)".
253. C41 (l.311) Symmetry group - "PROVED kernel (affine_group_form, sign_count)".
254. C42 (l.312) Spectral - "PROVED paper (32,077 frequencies)".
255. C43 (l.313) Metric anchor - "PROVED (14 of 14)".
256. C44 (l.314) Record blocks pinned modulo the small gears - "MEASURED, exact over a 6.7e9
     period".
257. C45 (l.315) Quadratic-residue bar - "PROVED (0 of 4.9e8 checks)".
258. C46 (l.319) Wheel count, dominoes, chains - "PROVED kernel (wheel_count)" - count.
259. C47 (l.320) Gap census - "PROVED kernel (gap_census)" - count.
260. C48 (l.321) Universal signature = cover polynomial; record multiplicities - PROVED paper -
     count.
261. C49 (l.322) Range record = first hit - "MEASURED (19 of 21 checkpoints within 1)" - count.
262. C50 (l.323) Exact admissible count - "PROVED (13 machines, 0 mismatches)" - count.
263. C51 (l.324) Capacity bounds - "PROVED (0 violations of 6,659)" - count.
264. C52 (l.325) Counting bound dies at `L*(q)`; union bounds 4-520x short - "PROVED, and REFUTED
     as a route" - count.

### Lane D (bullets, cited by line; A l.335-409, B l.413-420, C l.424-431)

265. l.335 The copy law - "PROVED kernel (AnchorChain.copy_phase, phase_bijective)".
266. l.336 CHAIN LAW (machine slip) - "PROVED kernel, no hypothesis (AnchorChain.chain_law,
     TopMachine.chain_law)".
267. l.337 MERGE LAW - "PROVED kernel, no hypothesis (MergeLaw, TopMachine.merge_law)".
268. l.338 Letters PAD/UP/DOWN, realisable words - "PROVED kernel (docs/proofs/05 F, 10 Thm 1)".
269. l.339 Depth cap `J_max = L(M)+2`, `A_kill = L+1` - "PROVED kernel (WordLegal.chain_iff_word,
     jmax)".
270. l.340 BARE-WORD CAP `L_bare(M) <= PSORD(q' mod 210) <= 5` - "PROVED kernel (BareAlt.*,
     docs/proofs/12)".
271. l.341 The merge depth L is fixed by q' mod 210 - "PROVED paper + MEASURED m37-m53".
272. l.342 ATTAINMENT IDENTITY - "PROVED paper, part kernel".
273. l.343 AUTOMATIC FLANKS - "PROVED paper (Lemma 2)".
274. l.344 CLOSED FORM OF THE MONOTONE FUNCTIONAL - "PROVED paper (Theorem A)".
275. l.345 ONE FLANK SUBSTITUTION - "PROVED paper (Cor. B)".
276. l.346 Fusion lemma ≡ budget inequality AND remainder `R <= F(M)+q'` - "PROVED paper (Thm C) +
     MEASURED 11 rungs (margins 3...31)".
277. l.347 `B_k = max(F(M+q'), relaxed terms J>k)` - PROVED paper.
278. l.348 ORDER LAW `k*(M;q') = L(M)+1` - "REFUTED at 43->47 ...; held at 37->41, 41->43, 47->53".
279. l.349 FLANK IDENTITY - "MEASURED exact, 3 rungs, every wider flank refuted".
280. l.350 Local-pattern membership in `D_k(M)` - "PROVED paper, gated 95,204 windows, 0
     disagreements".
281. l.351 Subadditivity `F_j <= F_a + F_b` - PROVED paper.
282. l.352 DELETION LADDER - "PROVED paper (docs/proofs/07)".
283. l.353 SATURATION - "PROVED paper (docs/proofs/06)".
284. l.354 J-RUN OUTER LAW - "MEASURED, 0 exceptions, m13-m31 full periods (3.28M runs) + m37 at
     J=3,4".
285. l.355 "the outer maximum falls with J" - "REFUTED at m31 full period".
286. l.356 `N(v) <= F_2(M)` for every realised gap v >= 6 - "MEASURED, 8 machines to m37 (87 <= 90),
     tight once at m29".
287. l.357 GLUE LEMMA - "PROVED paper (mechanism)".
288. l.358 SHADOW LEMMA and MOVE LEMMA - PROVED paper.
289. l.359 `Leg(v) = {g : g | 3v−1 or 3v+1}` - "PROVED paper, 400/400".
290. l.360 L6 across a gap - "PROVED paper, 0 in 10.3M / 2.39M".
291. l.361 JUNCTION THEOREM - PROVED paper.
292. l.362 SHARED-ARC LAW - "PROVED paper + EXACT 14,340 configs".
293. l.363 COLLISION DEFICIT is linear - "PROVED paper, 315k instances" - count flagged.
294. l.364 ARC FLOOR - "PROVED paper (E4 generalises it to any separations)".
295. l.365 The all-pairs bound is FALSE; block size grows like K−3 - "PROVED paper + REFUTED at
     K=9,10".
296. l.366 SPAN LEMMA - PROVED paper.
297. l.367 TYPE LEMMA - PROVED paper.
298. l.368 The gear SET matters more than gear size; `A(K)` - "PROVED paper (K<=10 certified) +
     EXACT".
299. l.369 De-twinning LOWERS the record - "EXACT, 5,383 sets, no exception".
300. l.370 EVERY SHIFT VECTOR IS A WINDOW OF THE REAL PATTERN - "PROVED kernel
     (RigidShift.window_realises_shift)".
301. l.371 KILL DISTANCE - "MEASURED exact by ILP to p = 109".
302. l.372 THE ZONE / REDUNDANCY LEMMA - "PROVED paper (X15/X16), 7.36M strikes".
303. l.373 EXHAUST CAP - "PROVED kernel (exhaust_home_or_echo, open_iff_twin) + EXACT 57,344
     incidences".
304. l.374 CUTMONO - "PROVED kernel (cutMono_of_five_le)".
305. l.375 SELF-SIMILARITY - "MEASURED 18,095,756 residues, 15 checks × 4 wheels, 0 exceptions".
306. l.376 PARTNER LAW - "PROVED kernel, no hypothesis (TopMachine.strikes_iff_domino)".
307. l.377 FORBIDDEN GAP 4 - "PROVED kernel, no hypothesis (no_gap_four; derived from the census as
     gap_four_zero)".
308. l.378 TWO CEILINGS - PROVED kernel.
309. l.379 PARITY LAW - "PROVED kernel (parity_law, IsGreatest)".
310. l.380 LOADED RECORD RULE - "PROVED kernel both directions, coprimality alone
     (loaded_record_rule)".
311. l.381 PIECE LAW - "PROVED kernel (trace_subset_domino, ends_join_iff)".
312. l.382 GAP CENSUS LAW - "PROVED kernel, gears positive and pairwise coprime only (gap_census)" -
     count flagged.
313. l.383 COVER POLYNOMIAL - "PROVED paper (W95), 0 mismatches to d=26".
314. l.384 MEX FORM - "PROVED kernel (mex_form IsLeast)".
315. l.385 TRIPLE RECORD - "PROVED kernel (triple_law)".
316. l.386 CONJUGACY - "PROVED kernel (conjugacy), 2.2M residues".
317. l.387 ANCHOR RESCALING - "PROVED paper + EXACT 30/30".
318. l.388 REMOVAL LAW - "EXACT, 16 steps / 9 of 9".
319. l.389 ZONE LAW / QUIET-ZONE RULE - "PROVED kernel (smooth_zone, quiet_zone)".
320. l.390 FAMILY DECOMPOSITION / IMPRINT - "PROVED paper (CRT), 0 in 45,358 families".
321. l.391 ONSET - "PROVED paper + EXACT".
322. l.392 PORT - "PROVED paper, 0 in 23,969,812 pairs".
323. l.393 INVENTORY - "PROVED paper (local solvability)".
324. l.394 SATURATION (X) - "PROVED paper (V14)"; "0 violations in 107,750,211 closure tests".
325. l.395 PHASE ZERO is the sole invariant - "PROVED paper (V12), EXACT".
326. l.396 THE DESCENT - "PROVED paper (V6), 0 mismatches in 19,998 cells".
327. l.397 THE FRONTIER CERTIFIES TURNS - "PROVED with hypothesis (V8) + EXACT (V9)".
328. l.398 THE FRONTIER'S CONSTANTS ARE THE FIRST TWIN GAPS - "EXACT (V9)".
329. l.399 NEW GEARS LENGTHEN, NEVER PRECEDE - "PROVED paper (E7), 0 in 8,152 cells over 2,260
     rungs; FALSE on the full period (8 of 11 steps ...)".
330. l.400 THEOREM (E) - "PROVED kernel (blocked_iff_sqrt; E_needs_prefix for the hypothesis)".
331. l.401 MIRROR AXES - "PROVED kernel (flip_carries, walk_eq, openTo_walk_iff)".
332. l.402 CARRY WALL - "PROVED kernel (carried_le_log, silence_costs_primorial,
     free_regime_unreachable)".
333. l.403 ONE-FLIP TEETH LAW - "PROVED kernel (mirror_gear_never_strikes, oneflip_teeth)".
334. l.404 CHAIN OF LANDINGS - "PROVED kernel (chain_covers, mult_chain_window)".
335. l.405 WALK ON THE FIELDS - EXACT.
336. l.406 THE INDEPENDENCE LAW - MEASURED ("all within 1.5σ over 4.27M columns").
337. l.407 STRETCH / LOCATION LAW - "PROVED kernel (plug_law, strike_after_square_isSquare,
     kill_needs_run)".
338. l.408 No field combination forms a blocking state on its own - "PROVED kernel + MEASURED".
339. l.409 D3 NESTING - "PROVED paper, 0 mismatches over 198,798 members".
340. l.413 TOOTH RULE - "PROVED kernel (strikesR_iff, TwoTeeth.kill_spacing), 493M checks".
341. l.414 A gear exposes nothing below its own square - "PROVED kernel
     (Gear.R_eq_zero_of_below_sq)".
342. l.415 QUADRATIC-RESIDUE BAR / BLIND CLASSES - "PROVED paper, kernel (blind_class)".
343. l.416 DOUBLING LAW - "PROVED paper, 0 of 21,531 cells".
344. l.417 GEAR-5 LOCK - "PROVED paper (five cases) + EXACT to L = 2000, 62 records".
345. l.418 A gear dividing q relocates its strikes - "PROVED paper, 13,333/13,333".
346. l.419 The top gear is INERT on its own walk - "EXACT, 0 of 337,011 teeth".
347. l.420 L4 (every gear a sole striker in any above-record stretch) - "PROVED paper
     (docs/proofs/19)".
348. l.424 F/W = 0.25 flat at y = 7..53 - MEASURED - count.
349. l.425 `K(d)` - "EXACT + PROVED" - count.
350. l.426 Level of distribution 1 at period scale - "EXACT, 0 exceptions" - count.
351. l.427 Exact full-period gap census `c(d)` as a covering DP - "EXACT instrument" - count.
352. l.428 W32 first-hit law - "REFUTED on the engine's own window (4 of 13 within one unit, misses
     to +14; sections 5 of 43, −6 to +18); survives as a large-N law (12 of 13 at N >= 10^5)" -
     count.
353. l.429 Turn ledger - "PROVED paper (V1, V2)" - count.
354. l.430 Distortion budget `sum 4/g² < 0.36455`; COLLAPSE LEMMA - PROVED paper - count.
355. l.431 Two-layer plug rate 0.646, twin share 0.355 - "MEASURED, 4.27M columns" - count.

Status as written here differs from the law_register.md row for the same law (both in this lane;
reported, not resolved): removal law "PROVED (16 steps, 0 deviation)" (C17, l.284) against W37
"MEASURED, 16 steps" (law_register l.122); removal independence "PROVED (9 of 9)" (C18, l.285)
against W38 "MEASURED, 9 of 9" (l.123); metric anchor "PROVED (14 of 14)" (C43, l.313) against W36
"MEASURED, 14 wheels" (l.121); tail empty "PROVED by certificate (26 of 27)" (C14, l.281) against
W61 "MEASURED" (l.156); gap census "PROVED kernel (gap_census)" (C47, l.320; D l.382) against W22
"**not in the kernel**" (l.107); arc floor "MEASURED" (B l.146) against "PROVED paper" (D l.364)
inside this file; alignment law "MEASURED, 103 sets" (A10, l.35) against "PROVED kernel" (C23,
l.290) inside this file; CutMono "PROVED kernel" (C5, l.272) against the lane C closing line
"CutMono beyond the first step needed an external Chebyshev-type input" (l.327).

(Subsections c to g of this section were written by the second reader of the lane after a full
re-read of lines 1-435; a and b above are the first reader's. Rows are cited as in b: lane A and C by
number with the line, lane B and D by line.)

## c. UNEXPLAINED REGULARITIES

Rows whose status is MEASURED / EXACT / "verified" with zero or few exceptions and no mechanism in
the row. Rows flagged "count" in the file are marked (count).

Lane A:
1. A9 value law (l.34): "realised values are only a, b, q'" - "value law MEASURED full joint
   periods 11->13...29->31".
2. A10 (l.35): alignment law "MEASURED, 103 sets incl. 5-6 gears, 0 failures" (the row carries a
   reason: "by CRT some phase leaves that arc intact, and added gears cannot remove that position";
   lane C #23, l.290, gives the same law as "PROVED kernel").
3. A14 (l.39): "the all-gear threat set is one coset" - "MEASURED, 8,985 checks, 0 disagreements".
4. A17 (l.42): accumulation model "verified to n=3"; A68 (l.93): composite root law "verified
   (13-window)".
5. A29 (l.54): "gear-side blocks collapse below 1 exactly as q -> sqrt(6m) while cofactor-side
   blocks stay >=1 exactly for q <= sqrt(6m)" - MEASURED.
6. A36 (l.61): "all 62 k=3 runs at (<=19, q=23) have interior word (s,q−s) or its mirror; the first
   k=4 is (10,21,10) at (<=29, q=31), four occurrences in two mirror pairs summing pairwise to P" -
   "MEASURED full period".
7. A38 (l.63): "Maximal gaps are strongly isolated: flanking gaps are minimal ((2,2) in k-units at
   y=29), strengthening with y" - "MEASURED y=19..29".
8. A48 (l.73): "55 of 1,024 slots at k0=10^12+1 have exactly one exposure-ending, closing gears up
   to 353,057" - MEASURED.
9. A64 (l.89): "one class 12 mod 35 suffices from 5477" - "EXACT, 0 exceptions in 17,748 primes to
   200,000".
10. A65 (l.90): "extreme gaps are phase-locked mod 35 ... autocorrelation peaks at separations
    35/70/105, invariant pinned classes {10,12,18}; the process's memory is corridor phase, not the
    last gap" - "MEASURED m17-m31 full period".
11. A71 (l.96): "Combining more small gears filters out the cheapest candidates ...; one gear never
    advances a candidate by more than one step, a group does" - "MEASURED k=10^9..10^11".
12. A72 (l.97): "every divisor is used at every y" - "MEASURED y=17..31".
13. A78 (l.106): "the tooth-index multiset is exactly the slots whose pair contains a prime <= y,
    and it doubles precisely at twin slots" - "MEASURED every gear to 60".
14. A90 (l.121): generating polynomial "every alignment law is one evaluation" - "MEASURED, 67 sets,
    0 failures" (count).
15. A91 (l.122): "F_k <= (y²−y)/6 holds with ratio 0.31-0.71, flat" - "MEASURED exact to y=43"
    (count).
16. A95 (l.126): "k-frame kappa minimum drifts to the exact limit 2−(11/3)C = 0.5448" - "MEASURED
    to y=100003" (count).
17. A96 (l.127): "N(L) <= P(1−d)^L" - "MEASURED, 0 violations to P=4.8e6; fails without gear 3"
    (count).
18. A97 (l.128): "survivors(y,K) = T(6K+1) − T(y) for 6K+1 <= y²" - "MEASURED y=11..1009" (count).
19. A100 (l.131): "{5,7} carry 39.6% of kills; at the twin-deciding margin the lone killer is
    exclusively a fresh semiprime q·r from a far band" - "MEASURED to 6e6" (count).
20. A103 (l.134): "First survivor above y sits at most 169 above y across 5 <= y <= 3163 ...; gain
    side never zero over 429 steps to y=3000" - MEASURED (count).

Lane B:
21. l.146: arc floor "for the real separation c=0 for 2<=L<=max(a_g,a_h); fails for random
    separations at 134 of 759" - "MEASURED 253 pairs, 0 exceptions" (lane D l.364 gives "PROVED
    paper (E4 generalises it to any separations)").
22. l.157: onset "slot-free openings can enter at turn L+2, slot-holding ones not before turn
    6/12/16/18" - "MEASURED, 0 of 65,115"; reason in the row only "by arithmetic".
23. l.161: origin law "from q=19 the period's longest both-open stretch starts at column 0 and ends
    at the first twin above Z; inside its placement prefix the top machine sits at 3% of its own
    density" - "MEASURED, 5 machines".
24. l.163: the twin-free record is "1.85-3.66x the SUM of the two machines' own longest closed
    runs, with the bottom machine closed at 1.005x its average rate inside it" - MEASURED.
25. l.169: "Below the next square the twin locator is CLOSED: the wheel's open columns plus the
    machine's own twin-gear home columns" - "MEASURED exact, machines 5..23".
26. l.174: window-cycle law "its fixed openings are eaten only by higher:g of gears above q, one
    field per opening, first eater always q'; higher:g for g<=q is periodic, higher1:g and
    largest-factor fields never" - "MEASURED, machines 5-31".
27. l.175: "every window kill's mirror is a kill (495/495); the machine's own fields mirror exactly
    (494/495) while products:j mirror at 0.26 and squares and largest-factor fields at 0" -
    MEASURED.
28. l.178 and l.354: J-run outer law "g_1+g_J <= F_2(M)" - "MEASURED, 0 of 3,278,972 J-runs";
    "m13-m31 full periods (3.28M runs) + m37 at J=3,4".
29. l.183: "No hard attaining run is separable; at least one of gears 5,7 in every minimum shared
    set; shared gears never the movable ones; the top gear never shared" - "MEASURED 0/106, 106/106,
    0/106, 10/10".
30. l.188: "v is uncoupled in {5..y} iff y-rough with a twin half-column above y - the even
    distances a machine cannot couple are twice the twin columns above it" - "MEASURED 5,505/5,505".
31. l.196: "At the attaining 2-run of every realised size, every gear of M is a sole striker of some
    interior column - no idle gear to spend" - "MEASURED 90/90".
32. l.199: one-strike rule "its next strike is exactly 2·6^{-1} mod q columns on" - "MEASURED, 667
    walks, 1 exception (q=53), 0 failures".
33. l.204: induced-phase law "no phase can be bad in all of them" - "MEASURED, 502 sweeps".
34. l.218: record allocation law - "MEASURED 340 of 348 gear-cells".
35. l.220: "m29 has no gap of 41 or 42 below its record 43, m31 none of 56 or 57 below 58" -
    "MEASURED exact".
36. l.243: "Quiet-zone opening spectrum exceeds CRT by a factor rising with L: 1.09->1.38 at
    (5,10^4), to 4.2 at L=10; free-phase copy at 1.00" - MEASURED (count).
37. l.244: "Alignment fraction on the zone is 0.78-1.0x uniform |S_L|/q#" - MEASURED (count).
38. l.246: "all bottom/top correlation sits in the both-open cell, 1.02->0.83 falling - the s=2
    handicap" - MEASURED (count).
39. l.247: "Every joint moment of the top machine on the bottom machine's openings is exact to 2^m"
    - "MEASURED, 0 exceptions" (count).
40. l.252: "the needed cross-fibre constant C* grows like q^{1.30} against a measured discrepancy
    growing like q^{0.66}" - MEASURED (count).
41. l.253: twin cell of the joint field-index table is "prod(1−1/(p−1)²)=0.8802 times independence"
    - "MEASURED, 5 sections" (count).
42. l.254: "Uncoupled sizes are depleted, r<1 at 10 of 10 cells - a STEP at zero coupling gears, not
    a gradient" - MEASURED (count).
43. l.256: "The one-third separation MAXIMISES expected sharing, above the family mean at 256/256
    cells" - MEASURED (count).
44. l.257: "forced minima sum to exactly a_L−1 at 6 of 9 rungs, surplus 1,1,3 at the top three" -
    "MEASURED exact" (count).
45. l.258: "sum_g m_g/L at the records is 1.200->1.544 at m13..m31, rising at every rung" -
    "MEASURED exact" (count).

Lane C:
46. C34 (l.304): band gears' forbidden classes "fixed by E mod g; E mod g takes every residue with
    no shape" - "MEASURED (machines 11-2000)".
47. C44 (l.314): "Record blocks are pinned modulo the small gears (two residues mod 1001, mirror
    pair)" - "MEASURED, exact over a 6.7e9 period".
48. C49 (l.322): range record = first hit - "MEASURED (19 of 21 checkpoints within 1)" (count).

Lane D:
49. l.346: remainder "R <= F(M)+q'" - "MEASURED 11 rungs (margins 3...31)"; "failing on 8.6%/18.3%
    of budget-holding tooth families".
50. l.349: flank identity "the deepest term of B_{L+1} is m + a + c ...; a long middle is
    self-limiting (m=106 at m47 forces flanks 15,17, overshoot 0)" - "MEASURED exact, 3 rungs, every
    wider flank refuted".
51. l.356: "N(v) <= F_2(M) for every realised gap v >= 6" - "MEASURED, 8 machines to m37 (87 <= 90),
    tight once at m29".
52. l.368: "F({5,7,11,g}) = 11 for every prime g in [13,103] except g = 17, 19 (arc 6), where it is
    16"; "A(K) = 2,5,7,16,22,28,37,45,68,88,101,115 at K=1..12" - "PROVED paper (K<=10 certified) +
    EXACT".
53. l.369: "De-twinning LOWERS the record at every rung (ratio 1.10...1.70) and mean F rises with
    duplicated arcs" - "EXACT, 5,383 sets, no exception".
54. l.371: kill distance "stretches at p = 7,11,13,19,23,31 are UNKILLABLE by any rigid re-phasing;
    from 37 on d(p) = twins/2 (0.33-0.67)" - "MEASURED exact by ILP to p = 109".
55. l.388: removal law "drops F_top by 3 (m even) or 1 (m odd); F_top(G∖g) is the same whichever
    gear leaves" - "EXACT, 16 steps / 9 of 9".
56. l.397-398: "c = 4.625 measured gives turns 1-4 to Q <= 8×10^7, and no constant reaches turn 5";
    "4.625 = 111/24 is 661->809; 3.25 = 13/4 is 73->101" - "EXACT (V9)".
57. l.406: independence law "12 distance buckets, 13 neighbour patterns, all within 1.5σ over 4.27M
    columns" - MEASURED.
58. l.419: "The top gear is INERT on its own walk - it is the smallest striker of no path column but
    offset 0" - "EXACT, 0 of 337,011 teeth".
59. l.424: "F/W = 0.25 flat at y = 7..53 (the wall's factor of four)" - MEASURED (count).
60. l.425: `K(d)` "growth d/(ln d)³"; "~2.7^m covers" - "EXACT + PROVED" (count).
61. l.431: "Two-layer plug rate 0.646 stable, twin share 0.355 = (log B / log q²)² e^{2γ}" -
    "MEASURED, 4.27M columns" (count).
62. l.435 (face C): "its one-third spacing sits at the 14th-22nd percentile of random spacings, and
    real, locally-square and random phase vectors fail the island witness at the same rate, with
    gluability the single measured exception".

## d. OWNER'S WORDS

1. l.3-6: "Owner's direction: re-read all work to date and surface the relationships between the
   striking patterns of gears acting alone and in sets, the slip between gear patterns, phase laws,
   and any rule for what the phase space of overlapping openings allows at any scale - pattern and
   shape rules, not counts." Followed through as written: "Four Opus reading lanes covered (A) ...
   (B) ... (C) ... (D) ... Their registers are reproduced below unedited" (l.6-8); "Count-based
   lines are flagged" (l.9); each lane has a flagged count section (l.118, l.241, l.317, l.422).
   What happened: "Manager's one-line reading (put to the owner 2026-09-20 23:30): the range of
   machine q, from q to q#, is the window of the machine whose gears run to sqrt(6 q#); the
   composition rules below say exactly how the gears above q thin q's openings (copies, phases, two
   deletions per q', merges only along chains at the two tooth spacings); they do not say where
   within one window-sized piece of the composed period an opening falls, and the record's own
   proved statement (bounded-depth blindness, lane A #27) says no rule from the phases, slips or
   periods of a fixed gear set decides it" (l.11-16). No reply from the owner is recorded in the
   file.
2. l.260 (lane B closing lines; the asker is not named in the file): "Experiments asked for as
   pattern discovery but carried out as counts: structured_families.md 5-6, 8; fields.md 4 and 6;
   fields_construction.md R and S; square_vector.md 3-5; half_column.md 2.3-2.4; separability.md
   2.6 and 2.10; glue_covering.md 2.2, 2.4, 2.7; compatibility_chain.md 2.4-2.5, 5.1-5.2;
   chain_from_teeth.md 2.1-2.2; pinned_arithmetic.md 2.4 and 4.1; stacked_squares.md 4-5;
   gear5_lock.md R1 and R4; submachine_fibres.md R3 and R5." Nothing in the file records these
   being redone.

No other sentence in the file is attributed to the owner.

## e. CLOSINGS

Key as in section 1. "Closed with the phrase" means the row ends a line with those words and quotes
no instance.

Lane A:
1. Manager's reading (l.14-16): the composition rules "do not say where within one window-sized
   piece of the composed period an opening falls, and the record's own proved statement
   (bounded-depth blindness, lane A #27) says no rule from the phases, slips or periods of a fixed
   gear set decides it" - (ii), cited A27.
2. A27 (l.52): "no rule using the positions, cycle lengths, slips, arcs or sub-machine periods of a
   fixed gear set can compute the stride; survives the exposure reframing" - (ii), "PROVED paper,
   constructions z=13..997".
3. A28 (l.53): "Phase relation dies at the square root"; kind "pattern (route REFUTED)" - (i), "at
   m=10^12, 179,643 distinct blocks, 0 with two gears; it links cofactors, never gears".
4. A30 (l.55): "the counts are solved exactly and the phase carries all the remaining difficulty" -
   (ii) PROVED paper; closes the count objects ((iv) by content).
5. A32 (l.57): "Sub-machine phase floor is weak and does not improve" - (i), "the floor from
   (5,7,11,13) is 1 against a true step of 86, unmoved by adding 17, 19".
6. A33 (l.58): "mex localisation REFUTED, with its reason" - (i), "mex 20 vs true 87 at y=509".
7. A35 (l.60): span law "bounds k only when F_k(M) < q/2, never in the live regime" - closed with
   the phrase (PROVED paper).
8. A37 (l.62): "No universal chain cap: k <= 3 is not a law (k=4 at y=29)" - (i).
9. A41 (l.66): "order-<=1 truncation localises perfectly but is just "do all gears expose", no
   compression" - closed with the phrase.
10. A49 (l.74): status "PROVED / REFUTED as lead" - (i), "the survivor set is not multiplicatively
    closed (mod 5: {0,2,3} allowed, 2·3=1 blocked), so no semigroup structure exists".
11. A50 (l.75): gear restrictions "strong enough to close the forcing budget => N a perfect power
    => family {(3,5)}; otherwise the reduction is polynomial against exponential demand" - (ii)
    PROVED paper.
12. A51 (l.76): kind "pattern (X6 KNOWN)" - (iii).
13. A59 (l.84): kind "pattern - KNOWN (Størmer/Lehmer)" - (iii).
14. A70 (l.95): kind "pattern - DEFLATED: the count is blind to F" - (iv).
15. A72 (l.97): "Extremal coverings have no pattern across y ... the record is exact resource
    exhaustion, not a favoured subset" - closed with the words "no pattern"; MEASURED y=17..31; no
    instance quoted.
16. A85 (l.113): "so no per-gear argument can work" - (ii), "PROVED + 4,525 (q,L), 0 exceptions".
17. A92 (l.123): "per-step bounds REFUTED (gear-37 step is 2.432q)" - (i).
18. A93 (l.124): capacity barrier "sum 2/q > 1 from y=13; two-scale repair short by 3-5 and
    worsening; ... so the failure is not slack" - (iv), status "PROVED arithmetic + MEASURED".
19. A94 (l.125): overlap counting "moves the vacuum point 13 -> 37, then needs all but a 1/log y
    fraction of gears - the period scan in disguise" - (iv), closed with a label.
20. A98 (l.129): forcing budget "sqrt k against log log k, permanent from k=50" - (iv).
21. A99 (l.130): spectral "~10^56000 at m=10^12 against resolution 1/2; ... energy is the wrong
    measure" - (iv).
22. A102 (l.133): "the max gap is not a function of density (d=1,2,4 identical densities, gaps 102,
    93, 105)" - (i).
23. Lane A closing lines (l.136): "Everything in section C is the same machine seen through a
    count" - (iv); "the corpus's own verdict is that X6 "is exactly the shape of the parity
    obstruction" and that the exhaust's first pass "adds no new mathematics and says so"" - (iii);
    "the generating polynomial is phase-blind, so everything it discards is phase, and phase is
    where localisation lives (#30, #31)" - (ii), cited.

Lane B:
24. l.149 (also D l.365): "the all-pairs form is FALSE, refuted by the K=9 and K=10 covers" - (i).
25. l.150: "no interaction law of fixed order reaches the lemma for all K" - (ii) PROVED paper,
    "least block size with rho_b<1 is 1,2,2,3,4,5,6,7,8,8 at K=3..12, so b>=K−3 from K=6".
26. l.154: "Saturation does not force a twin: the phase-zero sieve by (q,Q] plus every twin member
    above Q passes every law the real manifold passes with 0 pure pairs - saturation+cut is the
    manifold, its existence consequence the root" - status "PROVED paper / ROOT" - (iii), with the
    constructed counter-model quoted.
27. l.158: ""Long openings always hold a twin slot" fails at every length with >=20 openings; 2,247
    of 3,634 ceiling-length openings hold none" - REFUTED - (i).
28. l.165: "at g=17, 370 of 85,085 fail and 14 are square origins - nothing structural excludes a
    prime's square" - (i).
29. l.168: "The predicted twin desert below each caustic apex is not there: density 1.09, 1.02,
    1.00" - REFUTED - (i).
30. l.171: "an aperiodic partition of a periodic set, and a partition carries no information about
    its complement" - (ii) PROVED paper.
31. l.181: ""Every 3-run with v>=6, v<min(L,R) admits a glueing colouring" is FALSE; refuter m29
    (18,10,30) at x_0=278,620,515" - (i).
32. l.184: "so no compatibility statement constrains the overlaps a violating stretch uses" - (ii)
    PROVED paper.
33. l.186: "Compatibility is not the missing ingredient: fully compatible I=0 members break the
    budget - m17 rational 8/1 gives F(M+19)=40>38" - REFUTED - (i).
34. l.201 and l.252: SF-CAP "reaches no window from q=17 up"; "SF-CAP vacuous at every window from
    q=17 up" - (iv) (the l.252 row is flagged count; "MEASURED, 27 cells / 14 machines / 21
    cells").
35. l.202: "the freeze buys exactly ONE further gear, and from the second big gear CRT says
    nothing" - (ii) PROVED paper.
36. l.207: "no family defined modulo the lower machine's period can pinpoint anything - a location
    rule must involve the gears above y" - (ii) PROVED paper.
37. l.211 and l.251: "it is the window in different coordinates, not a location rule"; "naming a
    location can only lose" - (ii) ("PROVED paper (identity)"); the l.251 row is flagged count.
38. l.216: S8 ""open for every machine" REFUTED, 0 of 16 instances" - (i).
39. l.219 and l.221: "any rule L<=f(g_h) with f increasing must break" - (ii); "Every length rule
    tying a stretch to its hinge gear REFUTED: L<=g_h/3 holds at 63 of 295 rungs, L<=2g_h/3 fails
    at 52, L<=g_h fails at 8" - (i).
40. l.227: the mirror "forbids any drift argument" - (ii) PROVED kernel.
41. l.236: "Every field is the primes dilated: F_{j−1} = (F_j ∩ 5S)/5, so no field has a location
    rule the primes lack" - (ii) PROVED paper.
42. l.239: "No location rule for the gap: all nine candidates named from p and p' alone succeed at
    0.6-10%, the twin density, and each fails by p<=13" - REFUTED - (i).
43. l.247: "the order-2 Bonferroni error IS the order-3 term, so exactness buys nothing" - (iv).
44. l.258: "a coverage profile gives only a bound already 54% loose at m31" - (iv).
45. Lane B closing lines (l.260): "Experiments asked for as pattern discovery but carried out as
    counts" followed by 13 file references - (iv) by the file's own words.

Lane C:
46. C12 (l.279): "No upper bound on the zone record is available, and the reason is exact: the
    bottom stratum is the family (1,1), i.e. twin primes above Q" - status "PROVED (as an
    obstruction)" - (iii).
47. C14 (l.281): "every gear is a core gear and the parity/covering apparatus measures nothing" -
    "PROVED by certificate (26 of 27)" - (ii).
48. C16 (l.283): "No top-machine anchor exists: an anchoring gear needs g − |teeth| = 1, i.e. g ∈
    {2,3}" - (ii).
49. C34 (l.304): "E mod g takes every residue with no shape - no closed form" - closed with the
    phrase; MEASURED; no instance quoted.
50. C35 (l.305): "Cycle slip (difference of two gear-set products) summed over the spiral gives no
    pointer to a twin; machine slip (period mod a new gear), four readings, likewise" - "REFUTED
    (299 machines)" - (i) by the machine count; no single instance quoted.
51. C36 (l.306): junction theorem "the phase condition forces nothing" - (ii).
52. C40 (l.310): "the classes are coupled and provably do not decouple" - (i), "3,611 of 5,006
    refutations of decoupling".
53. C42 (l.312): "the spectrum decides run questions and cannot decide the record" - (ii).
54. C51 (l.324): capacity bounds "both are density bounds, slack ~1/(1−ρ), vacuous at core density
    ρ >= 1 - which is the in-use regime" - (iv).
55. C52 (l.325): status "PROVED, and REFUTED as a route"; "union bounds over covering patterns stop
    at d <= 2 log N / log q', 4-520x short of the in-use record" - (iv).
56. Lane C closing lines (l.327): "What it could not prove: any upper bound on where the openings
    are ... L65 names the obstruction: bounding the zone record above is bounding the gaps of the
    family (1,1), twin primes above Q" - (iii); "the in-use machine has no tail, so every
    parity/covering/capacity bound goes vacuous" - (iv); "nothing in it produces an opening in the
    window, and every route to one (spirals, descents, walks, island frames, junctions) reduces to
    the same joint covering statement" - (iii).

Lane D rows:
57. l.348: "ORDER LAW k*(M;q') = L(M)+1" - "REFUTED at 43->47 (B_3 = 153 > 150, word (45,16,47,45)
    at phase 2; k* = J_max) - held at 37->41, 41->43, 47->53" - (i).
58. l.355: ""the outer maximum falls with J"" - "REFUTED at m31 full period (J=7: 50, J=8: 52, word
    (32,8,8,7,7,6,7,20))" - (i).
59. l.395: "PHASE ZERO is the SOLE invariant the real charge set has that both adversaries lack; its
    existence consequence is the conjecture" - (iii).
60. l.396: the descent "existence in the valve is the disjunction over turns, i.e. the window
    statement at rung Q less a sliver" - (iii).
61. l.397: "no constant reaches turn 5" - closed with the phrase; "EXACT (V9)".
62. l.399: "NEW GEARS LENGTHEN, NEVER PRECEDE" is "FALSE on the full period (8 of 11 steps, every
    exception a merge of order 2-4 beyond W(q))" - (i).
63. l.402: carry wall "the free regime is unreachable: divisibility is the machine's only lever on a
    gear and it is priced exactly" - (ii) PROVED kernel.
64. l.405: "squares, higher:h and products:j are relabellings of the same paint" - closed with the
    phrase (EXACT).
65. l.408: "No field combination - pairs, triples, quads of fields - forms a blocking state on its
    own" - (ii), "PROVED kernel + MEASURED".
66. l.409: D3 nesting "exact, but it relabels the same union and so forbids nothing the teeth do
    not" - closed with the phrase.
67. l.425: covers "vacuous by 10^24" - (iv).
68. l.428: W32 "REFUTED on the engine's own window (4 of 13 within one unit, misses to +14; sections
    5 of 43, −6 to +18); survives as a large-N law (12 of 13 at N >= 10^5)" - (i).
69. l.429: turn ledger "no inequality B_m <= cT_m with c<1 follows from the valve laws
    (counterfactual fuel F has P_m = 0 and satisfies every proved valve law)" - (ii) with a
    counter-model.
70. l.430: distortion budget "localised it dies by the COLLAPSE LEMMA once the product of gears used
    exceeds the interval" - (ii).

Lane D closing lines (l.433, "DEAD / REFUTED branches that concerned set-of-gears patterns, and why
each died"):
71. 2f (adjacent-teeth sub-family): "REFUTED at 23->29 by a member with gears 5 and 7 real, no
    adjacent teeth, pinned incoming tooth, giving F(M+29) >= 62 > budget 61: no ingredient set short
    of the real higher gears' teeth is counterexample-free" - (i).
72. 2f.i (separation compatibility): "DEAD and reversed: three recorded budget violators are FULLY
    compatible, and coherent members violate at 8.0% against a family rate 0.28%, so compatibility
    is a liability" - (i).
73. 2g.i.a and 2g.i.a.i (glue as covering; separability of flanks by gear): "DEAD: the covering
    statement is false exactly where it matters (the glue's whole content is one column, the
    shadow), and gluability is not separability - 0 of 106 hard runs have disjoint flank covers, and
    the shared gears are 5 and 7, the bottom not the top" - (i).
74. R2.b / R2.b.i (count gears, not columns; the arc multiset): "DEAD and reversed: forced strikers
    saturate at spans ≈2q/3, and "which arcs" is worth 0-5 columns while twin gears turn out to be
    the cheapest small gears" - (i) (measured figures; the branch itself is a count, "count gears").
75. R2.d.i (collision laws as an induction): "PROVED in parts, DEAD as a route: the all-pairs bound
    is false at K = 9,10 and the least binding interaction order grows like K−3, so no bounded-order
    law reaches all K" - (i) + (ii).
76. R2.c / R2.c.i / R2.c.ii (distortion, block moment, sub-machine fibres): "DEAD: the fibre form
    collapses to the union bound on an interval, the block form is the trivial criterion, and the
    freeze buys exactly one gear" - (ii) as cited (theory_tree :540-643), with the labels "the union
    bound", "the trivial criterion".
77. The ORDER LAW k* = L+1: "REFUTED at 43->47, because the depth k = L+1 is set by q' mod 210 while
    the thing it must bound is set by the engine" - (i).
78. R4.d.i.i.c (the mirror walk over gear-subset axes): "DEAD BY PROOF: the maps keeping all of q's
    gears are exactly the wheel's own symmetries mod q#, so they change nothing in the window" -
    (ii).
79. R4.d.i.i.n.i.b (the carry wall) and R5.b (the counter-machine): "DEAD: divisibility is the
    machine's only lever on a gear and it is priced exactly; and the counter line has every striking
    mechanic and never survives a stretch, so line 3 is independent of the mechanics of striking" -
    (ii) for the carry wall (kernel, l.402); (i) for the counter-machine as written.

The wall's blockers as the file gives them (l.435):
80. Face A "(counting cannot see it)": "any argument whose only input is how many classes each gear
    removes is a dimension-2 sieve whose lower function vanishes below s = 4.27 while the window
    sits at s = 2, and every rate the machine has is exact while the step from a rate to a maximum
    is never available" - (iv) with an outside name.
81. Face B "(position cannot see length)": "residue arithmetic at any bounded modulus ... certifies
    positions exactly and the record escapes every such constraint by one column" - closed with the
    phrase.
82. Face C "(the real machine is typical)": "its symmetry group is exactly Z/2, its one-third
    spacing sits at the 14th-22nd percentile of random spacings, and real, locally-square and random
    phase vectors fail the island witness at the same rate" - (i) measured.
83. Face D "(transfer: rare is not never)": "counting classes over covers is vacuous by 10^24 and
    the transfer needed is equidistribution far beyond Bombieri-Vinogradov" - (iv) + (iii).
84. Face E "(every local formulation over-asks)": "the per-step ladder contains a twin-Bertrand
    postulate, the chain statement needs the real higher gears' teeth, the section statement is
    stronger than twin primes, and the walk-frame statements are twin-Bertrand at scale q/3" -
    (iii).
85. Face O: "the order of gear interaction needed grows like K−3 so no bounded-order induction
    exists" - (ii).
86. The carry wall: "a mirror fitting the window carries at most log2(q²) gears at a geometric
    price" - (ii).
87. The survival lemma's shape: "line 3 in the form line 4 needs IS the conjecture, and any argument
    that still goes through after the open columns are deleted is wrong" - (iii).

## f. LOOSE ENDS

1. l.11-16: the manager's one-line reading was "put to the owner 2026-09-20 23:30"; the file
   records no answer and no next step.
2. A17 (l.42): "the cloud doubles per gear and its placement is the whole open question"; the model
   is "verified to n=3" only.
3. A68 (l.93): composite root law "verified (13-window)" - one window.
4. A91 (l.122): "F(2,47) >= 354, F(2,53) >= 416" - lower bounds only, beyond the exact table to
   y=43.
5. A96 (l.127): "Covering conjecture N(L) <= P(1−d)^L" - named a conjecture; MEASURED only.
6. l.260: the 13 experiments "asked for as pattern discovery but carried out as counts" - listed;
   nothing later in the file returns to them.
7. l.260: "Vocabulary: "slip" appears nowhere in submachine_fibres, stacked_squares,
   structured_families or gear5_lock; the slip content sits in collision_laws.md ...,
   fields_construction.md K3 ..., short_letter_row.md:170 ... and separability.md:553."
8. l.327: "tier non-emptiness at height >= 2 is unproved".
9. l.327: "CutMono beyond the first step needed an external Chebyshev-type input" (rows C5 l.272
   and D l.374 give "PROVED kernel (cutMono_of_five_le)").
10. l.327: "The super machine whose window reaches the lower range is proved as a construction and a
    window statement ... and is a programme as an existence instrument: nothing in it produces an
    opening in the window".
11. l.327: "Strongest exact rule: top_machine_7.md L69, the loaded record rule" - named, no use
    stated.
12. C34 (l.304): band gears' forbidden classes - "no closed form".
13. l.397: "c = 1.25 proved gives turn 1 for every Q ∈ [30,1859]" under "PROVED with hypothesis
    (V8)"; the hypothesis is not stated in the row.
14. l.435 (face C): "with gluability the single measured exception" - the one exception to "the
    real machine is typical"; nothing in the file follows it.
15. l.435 (face E): "leaving the whole window, with its factor-four slack, as the only formulation
    that does not over-ask".
16. Rows left at MEASURED with no proof recorded in this file: J-run outer law (l.178, l.354);
    `N(v) <= F_2(M)` (l.356); flank identity (l.349, "3 rungs"); kill distance (l.371); independence
    law (l.406); the remainder `R <= F(M)+q'` (l.346, "11 rungs").
17. l.346: "the remainder is a real-teeth fact, failing on 8.6%/18.3% of budget-holding tooth
    families" - which real-teeth fact is not stated in the row.

## g. CONSTRUCTION ARGUMENTS

Each item: the argument as the row states it; "Stops at" gives the line where the file says it ends,
when the file says so.

Lane A:
1. A1 (l.26): "gear q strikes exactly the two turns t = (±u_q − k0)P^{-1} mod q; q−2 of every q
   survive".
2. A2-A3 (l.27-28): "machine slip P_S mod q is what governs blocking"; "gcd(P_S,q)=1, so gear q's
   tooth visits all q residues in exactly q turns of S, each once".
3. A5 (l.30): "adding q' is q' copies of the old pattern each thinned at a different phase; ...
   every phase occurs in exactly one lap and every opening is deleted in exactly 2 of the q' laps".
4. A6 (l.31): "k+1 old gaps merge iff the partial sums of the k−1 interior gaps lie all in {0,+s}
   or all in {0,−s} mod q' ... so F(M+q') is fixed by the old gap word and q' alone".
5. A8 (l.33): "q−1 > F(M) => F(M+q) = F2(M); above threshold the increment is q-independent".
6. A9 (l.34): "an added gear's kill spacings lie in {a,b} = {2u', q'−2u'}, a+b=q', alternate
   strictly in sign, are >= a".
7. A10 (l.35): "the longest exposed run of ANY gear set equals the long arc of its smallest gear ...
   by CRT some phase leaves that arc intact, and added gears cannot remove that position".
8. A11-A12 (l.36-37): "the pattern always contains two consecutive exposed slots, so quadruplets are
   structurally supported at every level"; "any set containing gear 5 caps at run 2".
9. A13-A17 (l.38-42): "an n-gear machine = one composite gear (all single-gear laws lift verbatim)
   + a crossed cloud of 2^n − 2 mixed lifts, mirror-paired". Stops at l.42: "the cloud doubles per
   gear and its placement is the whole open question".
10. A18-A19 (l.43-44): "a window of the machine r gears ahead is a window of this machine plus r
    free, independent CRT phases"; "r new gears buy r rungs, one designated kill each".
11. A21 (l.46): "a word is impossible if some gear has (X mod q) ∪ ((X−s_q) mod q) = Z_q; |FREE_q|
    >= q−2k, so all content sits at gears 5, 7, 11".
12. A23 (l.48): "only c ≡ ±1 mod P preserves adjacency, so the isometry group is {id, mirror} = Z/2
    - one parity unit, never mod-4".
13. A26 (l.51): "the machine resolving band (y, y²] is built from the primes up to y, and the twins
    among those gears are exactly the indices it self-blocks - each level's output becomes structure
    in the next level's machine".
14. A27 (l.52): "for any z, k1 and k1+mP(z) agree at every gear <= z yet differ in twinhood - no
    rule using the positions, cycle lengths, slips, arcs or sub-machine periods of a fixed gear set
    can compute the stride". Stops there (the manager's reading at l.15-16 rests on it).
15. A30-A31 (l.55-56): "the generating polynomial is invariant under relabelling residues, so it
    cannot distinguish two sets of equal sizes but different phases"; "ph(m) = (m mod q)_q walks the
    diagonal of the product of cyclic groups and by CRT covers it exactly once per period - all
    localisation lives in phase".
16. A33 (l.58): "any rule built from a bounded number of threats per gear must under-block, since
    each gear threatens with full periodicity".
17. A35 (l.60): "a run of k qualifying openings has span >= floor((k−1)/2)·q". Stops at: "bounds k
    only when F_k(M) < q/2, never in the live regime".
18. A39 (l.64): "every offset vector is one residue c mod P, so all P configurations are the P
    translates of one pattern".
19. A42 (l.67): "adjacent positions are the only positively-correlated pairs and gear 3's factor is
    1 − 3/3 = 0 exactly"; "fails for sets omitting 3".
20. A43 (l.68): "no two gears cooperate beyond it; lockstep: advancing to the next gear y' destroys
    at most one surviving pair, and only y' itself".
21. A44 (l.69): "no combination of gears removes every class; a class is blocked always or never;
    survivor sets are nested, an infinite tree with a child at every node". Stops at: "but its
    infinite paths are profinite integers, since every m is blocked by itself at level y >= m".
22. A45 (l.70): "no gear above y, no prime power, no composite divisor can root-block inside (y,
    y²] - the window is closed under its own gear set".
23. A46-A47 (l.71-72): "every exposure-ending inside (y,y²] is a root event"; "the gears
    constraining the next W steps are precisely those dividing one of the 2W window numbers
    6(k0+J)±1".
24. A49 (l.74): "Blocked pair = the unique order-2 subgroup of (Z/q)*". Stops at: "the survivor set
    is not multiplicatively closed ..., so no semigroup structure exists".
25. A51 (l.76): "a gear never spans its own tier and spans the tier below only by equalling its
    period - room appears exactly two floors up, not before".
26. A62-A63 (l.87-88): "the walk from q² under {5..q} starts on a tooth of the top gear ..., which
    strikes the whole walk exactly once"; "the phase vector of the walk from q² is a square in every
    coordinate - one part in 2^π(q) of the phase space"; "gear g reaches offset i only if 2−6i or
    −6i is a nonzero QR mod g".
27. A66 (l.91): "adding q splits each node into q children, exactly 2 killed at closed-form slip
    positions; never extinct".
28. A67 (l.92): "the top gear is never the root cause of an interior kill; a new layer's entire
    novel workload is the retiring square y² plus one-to-three semiprimes y·c".
29. A69 (l.94): "the neighbour of a hit is never a hit (from 6u=1 alone); the g copies realise every
    deletion phase exactly once".
30. A73-A74 (l.101-102): "every gear AND every sub-machine steps the 6-cycle by exactly ±1 per
    rotation"; "rotation j puts the block in slot jq mod 6, so four of every six rotations are
    harmless - "two teeth" is derived, not primitive".
31. A75-A76 (l.103-104): "per lap exactly one shield (q | k), two killers (k ≡ ±6^{-1}), q−3 misses
    - universal"; "ratio locked 1:2 at every scale".
32. A77 (l.105): "the lower tooth u_q is the index of the pair containing q, so every gear's first
    tooth kills its own pair; twin gears share that tooth at k ≈ p/6, well inside the window, where
    a generic pair's first coincidence sits at CRT scale qq'".
33. A80-A81 (l.108-109): "it can only matter over the next W steps if d_q <= W"; "in any window of
    L <= 2u_q slots gear q kills at most one slot; so every q >= 3L−1 kills at most one".
34. A82-A83 (l.110-111): "gear q is forced to block one of S only if |S| >= (q+1)/2"; "all
    placement dependence lives in gears at or below span(S)+1".
35. A84 (l.112): "gear 5 blocks one of any three positions spaced 3 apart, so exposed runs have
    length <= 2 - the pattern is exactly isolated points and dominoes".
36. A85 (l.113): "the two offsets blocking position L are jointly below average at covering [0,L)
    only when b >= q/4". Stops at: "so no per-gear argument can work".
37. A86 (l.114): "gcd(36m²−1, m) = 1 identically, so shields and threats are automatically
    disjoint".
38. A87 (l.115): "first root block is q², so only q <= sqrt(m) is root-capable; every block is a
    full residue class, so window growth cannot dilute it".
39. A88 (l.116): "gear q cannot bite whenever q | 6k+c for any c ≢ ±1 mod q - the midpoint shield
    is one channel among many".

Lane B:
40. l.144: "a pair's phases are a diagonal CRT translate, so "over all phases" = sliding a window of
    length L over one fixed pattern of period gh with 2g+2h−4 marks".
41. l.147-148: "a_g=a_h=a forces c(g,h;a+1)>=1 - one place a two-tooth strike can sit, so both gears
    sit there"; "Twin gears share arc (g+1)/3, so every twin pair collides at L0=a+1<g".
42. l.150: "so b>=K−3 from K=6 - no interaction law of fixed order reaches the lemma for all K".
    Stops there.
43. l.152-154: "a free-phase manifold's open set is the real one translated by the CRT t, so every
    translation-invariant law is phase-free - 13 of 24 laws have no phase-zero content"; "all phases
    zero <=> struck set a union of ideals". Stops at l.154: "saturation+cut is the manifold, its
    existence consequence the root".
44. l.155: "openings of length L start in every class mod q# exactly count(L) times, so exactly
    |S_L|/q# hold an engine slot, at every phase".
45. l.156: "an opening of L>=2 pairs is a maximal block of L+2 open integers, per-gear factor
    (g−L−2)/g, ceiling q'−3".
46. l.159-160: "a top gear's strikes on the bottom machine's openings are, in the cofactor, the
    bottom machine with separation 2g^{-1}"; "home columns meet each non-tooth class of a bottom gear
    exactly twice and each tooth class once - the exact 2:1 law, why placement is dimension 1".
47. l.162: "The window is the clutch's zero-interaction region - first proper kill at
    28,60,60,140,140 against window tops 20,28,48,60,88".
48. l.164-165: "adding g places every lower gear h's field in (g²,g'²) at the SQUARED phase (g mod
    h)², so the new range's twins are the lower wheel's openings read at the newest gear's
    squared-residue vector"; "a phase vector fails iff it sits just before a struck wheel run of
    length >= L; when L exceeds the wheel record none fails". Stops at l.165: "nothing structural
    excludes a prime's square".
49. l.166-167: "the twins are the offsets on no progression"; "a parabola per band with apex at
    h=g/q, apexes the harmonics g/3, g/6, g/9 of the newest gear's own first strike". Stops at
    l.168: the predicted desert "is not there".
50. l.170-171: "gear g's field is g·(survivors of {5..g−1}), period g·prod h"; "No field is periodic
    while the overlay is".
51. l.172: "the symmetric pairs of F_j through g about 6gm are the dilates of {6m−i,6m+i} with both
    members in F_{j−1}; radius 1 is a twin column".
52. l.176: "products:j kills in (q,q²] iff 5^j<=q², so j_max = floor(2 log_5 q) exactly".
53. l.177, l.179-180: "a two-colouring of the whole gear set ... certifies F_2 >= L+R from the
    residues x_0 mod g alone"; "the constant colouring covers all else, so the glue's whole task is
    buying one column"; "pads move free but cannot cover the shadow, all others lose everything".
    Stops at l.181 (refuter m29).
54. l.182: "the m31 record class read in {5..29} is exactly the run no local certificate can prove".
55. l.184-185: "Two gears strike a rectangle mod gh with TWO diagonals; coherence fixes only
    d+=3^{-1}, d− is arbitrary"; "1/3 survives only because 3 is anchor, not gear".
56. l.187, l.189: "exactly three distances have half-column c - 2c, 4c−1, 4c+1 - and they are
    exactly the letters of column c's two gears"; "A column is a fixed point of the halving descent
    iff it is a twin column".
57. l.190-191: "every gear p>=7 leaves some class of x_0 open for every (a,v) ... only gear 5 can
    forbid a neighbour"; "joint configurations exist for every gear set however large unless gear 5
    kills it".
58. l.192-194: "only q' itself, and q'+2 when q'=2 mod 3 and q'+2 prime, can close an a_L-gap of M";
    "the bottom half of the machine cannot avoid the letter gap, the top few can"; "the one big gear
    completely pinned, and pinned to "almost never strikes"".
59. l.195: "a 2-run with a gear neither obstructed nor busy has span <= F(M)".
60. l.197-198: "the openings of {5..y} in its window are exactly the columns u_g of the twin pairs
    (g,g+2) with y<g and g+2<=y²; level n's window is the top of level n+1's pre-window"; "neither k
    nor g appears, so the offsets alone decide what carries across a level".
61. l.201-203, l.205: SF-CAP "if every alpha_i<=1/2 and sum alpha_i²<1 the gears do not cover the
    interval"; "the freeze buys exactly ONE further gear, and from the second big gear CRT says
    nothing"; "the joint opening pattern is identical in every fibre and the cross-fibre term is
    purely an interval effect"; "in a live fibre the head has removed nothing". Stops at l.201:
    "reaches no window from q=17 up".
62. l.206-207: "M invertible mod every g>y, so g's take is exactly 2/g with no CRT adjustment".
    Stops at l.207: "a location rule must involve the gears above y".
63. l.208-210: "gear 5 is barred at the column-0 offset for EVERY q, gear 7 iff q=±2 mod 7"; "all-or-
    nothing, because 35 divides P_y"; "k_0 mod 35 takes exactly six values {0,13,18,20,25,28}
    because q² is a square mod 35".
64. l.212-215: band composition S4; "machine k's entire action there is to strike the rough
    composites, every strike new"; "the gears of machine k+1 are exactly the primes of band k, and
    the twins of band k are exactly the slots where k+1 makes two home strikes"; "a machine of gears
    >=11 needs three distinct gears per closed cycle".
65. l.216: "the cycle at q# is the mirror of cycle 0 - q#+e is struck by p<=q iff p divides e".
    Stops at: "open for q<=7, mixed from q=11".
66. l.217: node 5e, "naming which twin slot a record gap can open on".
67. l.219: "a sole column can gain a striker, never lose one - so any rule L<=f(g_h) with f
    increasing must break".
68. l.230-231: "3d_g = 6u_g = 1 mod g, so the teeth divide every gear's period in ratio 1:2"; "Both
    letters of a gear point at its own home column".
69. l.232-233: "gear 5 is automatically at its coverage-maximal phase, leaving exactly floor(3L/5)
    columns for {7..q} in a fixed two-and-one alternation"; "every opening has at least one
    neighbour struck by gear 5".
70. l.234: "for every prime g>=7, g² = 1 or 19 mod 30, so a prime's square is always the upper
    member of a twin slot and a machine's first genuine strike lands on one".
71. l.235: "a gear can never touch an offset at which both −6i and 2−6i are non-residues".
72. l.236-237: "F_{j−1} = (F_j ∩ 5S)/5, so no field has a location rule the primes lack"; "F_j hits
    only the teeth of gears below P^{2/j} in the section under P²".
73. l.238: "a gear's two teeth are never adjacent, so k=c±1 is open for every gear <=y whenever c is
    struck by all of them".

Lane C:
74. C1-C2 (l.268-269): "A gear of tier k+2 exceeds tier k's period, so inside any window of that
    period it has at most one multiple and strikes at most two pair positions"; "spanning begins
    exactly two tiers down".
75. C3-C4 (l.270-271): "on (C, C²] every strike of any divisor above the cut C is a home strike (n
    = p) or an echo"; "A pair left open ... is a twin prime pair". Stops at l.327: "nothing in it
    produces an opening in the window".
76. C6-C9 (l.273-276): zone identities; "the rule first fails at nextprime(Q)²; no transition band
    anywhere".
77. C11-C12 (l.278-279): "any q-smooth-free prime gap in (Q,2Q] is a run of struck pairs, so the
    zone record >= that gap". Stops at l.279: "the bottom stratum is the family (1,1), i.e. twin
    primes above Q".
78. C14-C15 (l.281-282): "every gear is a core gear"; "the record is linear in the largest gear Q at
    fixed N, because the gear zone is [1,Q] not [1,sqrt N]; added gears keep merging blocks above
    the zone".
79. C16 (l.283): "every gear >= 5 leaves >= 3 slots, so the smallest top gears give a corridor,
    uniformly filled".
80. C19 (l.286): "counting/symmetry laws transfer, metric laws do not".
81. C24-C27 (l.291-294): piece law, matching lemma, loaded record rule "hence F_top = max such L",
    parity law.
82. C28-C30 (l.295-297): mex form "sharp hypothesis is F_top(G) < q', not q' > 2m"; hop collapse;
    "the residue mex becomes a next-prime".
83. C31 (l.298): "adding the next gear q' changes the prefix [1,W(q)] at exactly two columns (the
    twin column d_0, the square column W) and every non-initial run of the prefix is inherited
    unchanged".
84. C32-C33 (l.302-303): "two classes t_0, −t_0 fixed by g and P alone"; "base gears' forbidden
    classes of h are ±6^{-1}, independent of E and direction". Stops at C34 (l.304): "no closed
    form".
85. C36 (l.306): "being a tooth of q' is a congruence mod q', coprime to the lower period, so over
    the full period the flank-pair multiset at junctions equals that at all openings, doubled".
    Stops at: "the phase condition forces nothing".
86. C37 (l.307): "b+_g + b−_g ∈ {a_g, g−a_g}; hence both-sides bar ... and umbrella bar".
87. C38-C39 (l.308-309): "the origin clump is its shadow"; "three gears share a position only if
    two do the same job".
88. C40 (l.310): "the two parity classes of [0,L) are two windows of ONE adjacent-teeth core
    wheel". Stops at: "provably do not decouple".
89. C45 (l.315): "|Bar(g)| = (g+1−χ(2)−χ(−2))/4, fixed by g mod 8".

Lane D:
90. l.335-337: copy law, chain law, merge law ("every gap of M+q' is a gap of M or a merge of
    consecutive gaps of M whose interior openings q' strikes").
91. l.338-341: "a word is realisable iff no two equal non-zero letters are adjacent, and a word with
    a non-zero letter has exactly one consistent phase"; "J_max = L(M)+2"; "L_bare(M) <= PSORD(q'
    mod 210) <= 5, PSORD ∈ {1,2,3,5}, never 4"; "The merge depth L is fixed by q' mod 210, not by
    the engine".
92. l.342-347: attainment identity; "the flank openings are unstruck for free, so Q*_{J_max} is
    phase-free"; "The relaxation's whole overshoot is ONE FLANK SUBSTITUTION"; "Fusion lemma ≡
    budget inequality AND remainder R <= F(M)+q'". Stops at l.346: "the remainder is a real-teeth
    fact, failing on 8.6%/18.3% of budget-holding tooth families"; and at l.348, the order law
    refuted at 43->47.
93. l.350: "Local-pattern membership in D_k(M) is one covering problem over free per-gear phases
    (CRT independence); a YES certifies an explicit column of M".
94. l.357-358: "a glued 3-run is an adjacent PAIR bounded by F_2, never by F"; "the glue buys one
    column".
95. l.359-362: "Leg(v) = {g : g | 3v−1 or 3v+1}"; "the left tiling is the negated right tiling gear
    by gear"; "a junction is an ordinary opening ..., so the maximum flank sum at junctions IS
    F_2(M)"; "3a_g = g∓1, so two gears share an arc iff they are a twin prime pair ... every twin
    pair collides at (g+4)/3, the earliest possible".
96. l.366-367: "a distance names at most two primes"; "a gear beyond its umbrella contributes a bare
    domino at distance a_g, its size invisible".
97. l.369: "the machine's own twin gears make it a worse coverer than a free K-gear adversary".
98. l.370: "by CRT the re-phasing adversary never leaves the machine, F_shift = F(M), and a stretch
    is killable in residue space iff its length is below the record".
99. l.372-374: redundancy lemma; "the first non-redundant strike is exactly p_1²"; CutMono "fails
    exactly at q = 2,3,4 because below the threshold only one dyadic interval fits".
100. l.375: "every manifold law is stated in (smallest gear, gear count) only, so tier k+1 obeys
     them at its own split".
101. l.376-381, l.385: "the manifold is a DOMINO machine"; "the metric is fixed by q' alone, the
     record by m alone"; "the record is decided by the parity of the gear COUNT, not by gear sizes";
     "a gear strikes both ends iff g = L+1 exactly"; "the solid triomino tiles, the gapped domino
     does not: the parity defect belongs to the separation, not the tooth count".
102. l.390-393: "one valve per family"; "a family (s,s') has no member before turn max(s,s')"; "a
     family's class mod 6 is fixed by its air"; inventory.
103. l.394-395: saturation (X); "no adversary on record has it". Stops at l.395: "its existence
     consequence is the conjecture".
104. l.396-398: "turn m of Q is the top slice of the window of the machine {5..y_m}"; "a frontier
     constant c at rung y_m certifies exactly the turns m < c"; "they stay the constants of every
     larger machine because new gears lengthen runs rather than precede them". Stops at l.397: "no
     constant reaches turn 5".
105. l.399: "on the PREFIX [1,W] the frontier is inherited exactly up the ladder". Stops at: "FALSE
     on the full period (8 of 11 steps ...)".
106. l.400: Theorem (E), "the exception set is exactly the twin gear pairs on their home columns".
107. l.401-404: "a flip about a multiple of the product M of a gear set S carries the openness of
     every gear dividing 2a"; "a mirror that fits the window carries at most log2(q²) gears,
     silencing gears to X costs X#"; "a gear dividing the mirror never strikes the landing family";
     "a landing t serves every machine sqrt t <= q < t−1, so the construction needs one landing per
     primorial". Stops at l.402: "the free regime is unreachable".
108. l.405: "only the multiples rows paint (two teeth per period h) ...; only a painted run anchored
     at the zone start can stop the walk".
109. l.407-408: "the arriving gear adds only its square; a gear strikes p²+a only if −a is a square
     mod it; a kill needs a struck run from the square as long as the stretch".
110. l.409: "the struck set is the disjoint union over gears of g·R_g". Stops at: "it relabels the
     same union and so forbids nothing the teeth do not".
111. l.413-416: tooth rule; "A gear exposes nothing below its own square; its first non-echo strike
     is g²"; "which gears reach an offset is q-free ... no gear reaches every offset (5 blind at i ≡
     0,2 mod 5; 7 at i ≡ 3,5 mod 7)"; "gear g strikes offset i for exactly 2χ_g(i) residue classes
     of q mod g, never an odd number".
112. l.417-420: gear-5 lock with "slot rule: F ≡ 1 mod 5 starts on slot 11|13, F ≡ 4 on 17|19"; "A
     gear dividing q relocates its strikes onto the classes i ≡ 0 and 2·6^{-1} mod g (why every
     multiple of 5 fails the island witness)"; "q² is the unique tooth of q in its window where q is
     sole striker"; L4 "every gear is a sole striker in any above-record stretch".
113. l.433: "the maps keeping all of q's gears are exactly the wheel's own symmetries mod q#, so
     they change nothing in the window"; "the depth k = L+1 is set by q' mod 210 while the thing it
     must bound is set by the engine"; "the counter line has every striking mechanic and never
     survives a stretch, so line 3 is independent of the mechanics of striking".
114. l.435: "every rate the machine has is exact while the step from a rate to a maximum is never
     available"; "the record escapes every such constraint by one column".

---

# 4. docs/proofs/01-the-route.md - whole file, lines 1-147

The file states and proves four theorems (window lemma, the route, gap form, horizon), with
sections "In plain words", "Vocabulary", "Statement", "Proof", "Status", "Prior art, and what is
new", "Relationship to the conjecture", "Where it is used", "Source".

## a. OBJECTS

1. Column (l.17): "A **column** `k >= 1` is the pair `(6k-1, 6k+1)`."
2. Gear and strike (l.17-18): "A **gear** is a prime `q >= 5`; gear `q` **strikes** column `k` if
   `q` divides `6k-1` or `6k+1`."
3. Machine (l.18-19): "The **machine** `{5..y}` is the set of primes in `[5, y]`."
4. Opening (l.19-20): "column `k` is an **opening** of the machine if no gear of the machine
   strikes it."
5. Window (l.20-21, l.86): "The **window** of `{5..y}` is the set of columns whose members lie in
   `(y, y^2]`, i.e. `y < 6k-1` and `6k+1 <= y^2`"; in columns "`(y+1)/6 < k <= (y^2-1)/6`".
6. `Survivor y m` (l.24-25): "no prime `q <= y` divides `m` or `m+2`" (the kernel's form, for the
   lower member `m = 6k-1`).
7. The record `F(M)` (l.87): "the largest distance between consecutive openings, see file 06".
8. The budget inequality (l.141): "`F(M+q') <= F(M) + q'` (a target, not a law)".
9. The project's target (l.124-126): "`F(y) < y^2/6`", "stated for the realised teeth rather than
   the maximum over class assignments".

## b. EXACT LAWS

1. Theorem 1, window lemma (l.30-31): "Let `y < m`, `m + 2 <= y^2` and `m > 1`. Then `Survivor y m`
   holds iff `m` and `m+2` are both prime." Status: Kernel `BlockedSlots.survivor_iff_twin`,
   `BlockedSlots.twin_of_survivor` (l.94). Check: "the openings of `{5..y}` inside the window and
   the twin pairs there coincide for `y = 11..1009`" (l.102-103).
2. Theorem 2, the route (l.33-37): "The set `{p : p and p+2 prime}` is infinite iff for every `N`
   there are `y >= N` and `m` with `y < m`, `m + 2 <= y^2` and `Survivor y m`." Status: Kernel
   `BlockedSlots.twins_infinite_of_survivor_in_window`,
   `BlockedSlots.survivor_in_window_of_twins_infinite`,
   `BlockedSlots.twins_infinite_iff_survivor_in_window` (l.95-97).
3. Theorem 3, gap form (l.39-40): "Fix `y`. If every interval `(a, a+G]` contains an `m` with
   `Survivor y m`, and `y + G + 2 <= y^2`, then the window of `y` contains a survivor." Status:
   Kernel `BlockedSlots.survivor_in_window_of_gap_bound` (l.98).
4. Theorem 4, horizon (l.42-44): "If `y < m < y^2` and `m` is composite, then `m` has a prime
   factor `p < y` (strictly)", with the twin consequence. Status: Kernel
   `Horizon.exists_prime_factor_lt`, `Horizon.prime_of_no_prime_factor_lt`,
   `Horizon.twin_of_no_prime_factor_lt` (l.98-99).
5. Column form (l.84-86): "With `m = 6k-1`, `Survivor y m` says no prime `q <= y` divides `6k-1` or
   `6k+1`; primes 2 and 3 never do, so this is exactly "no gear of `{5..y}` strikes `k`"" - written
   in the file; no kernel name given for the translation.

(The file lists the kernel names in one run, l.94-100, without mapping each to a theorem; the
mapping above follows the names.)

## c. UNEXPLAINED REGULARITIES

none (the one computed item, l.102-103, is a check of Theorem 1).

## d. OWNER'S WORDS

none (no sentence in the file is attributed to the owner).

## e. CLOSINGS

1. l.126-129: "The record also fixes why no class-count-only route closes it: the window sits at
   sieve dimension two, below the Diamond-Halberstam-Richert sifting limit `beta_2 = 4.2664`
   (`research/proof/iwaniec_two_class.md`), which is where the parity barrier shows up on this
   side." - closes class-count-only routes; (iv) by content, (iii) by the outside names; a repo
   file is cited, no refuting instance is quoted here.
2. l.123-126 ("Not new"): "The forward implication is Ziller-Morack 2017 Theorem 4.1 in gear
   language, and the horizon lemma is the standard least-prime-factor bound; the project's target
   `F(y) < y^2/6` is their Conjecture 6 up to the linear term, stated for the realised teeth rather
   than the maximum over class assignments." - (iii), outside name. (law_register.md, same lane,
   l.347-351 and l.425-430, records the identification of the realised record with the
   class-assignment maximum as false "from the third primorial on"; reported, not resolved.)

## f. LOOSE ENDS

1. l.134: "It establishes no size statement and depends on nothing measured."
2. l.141-142: "the budget inequality `F(M+q') <= F(M) + q'` (a target, not a law)" - named as what
   "the search certifies rung by rung"; not settled in this file.
3. l.124-125: "the project's target `F(y) < y^2/6`" - a target; not settled in this file.
4. l.135-136: "Everything else in this directory is machinery for the record `F(M)`, which enters
   the conjecture only through Theorem 3."

## g. CONSTRUCTION ARGUMENTS

1. The window (l.7-9, proof l.53-57): "For the gears up to some size there is a stretch of columns,
   the window, where a strike is the only way a pair can fail to be twin primes; so an opening
   inside the window is a twin prime pair, with no exceptions." Proof step: "Its least prime factor
   `r` satisfies `r^2 <= m`, so `r <= sqrt(m) <= sqrt(m+2) <= y`".
2. The anchor (l.23-24): "Since 2 and 3 never divide `6k +- 1`, column `k` is an opening of
   `{5..y}` iff no prime `q <= y` divides `6k-1` or `6k+1`."
3. The horizon (l.79): "A composite `m > 1` has a prime factor `r = minFac m` with `r^2 <= m <
   y^2`, hence `r < y`."
4. Why the record is the object (l.86-90): "the openings of `{5..y}` are periodic, every `F`
   consecutive columns contain one, so as soon as the window contains `F({5..y})` consecutive
   columns it contains an opening, and by Theorem 1 that opening is a twin prime pair." Stops at
   l.134: "It establishes no size statement"; and at l.141: "(a target, not a law)".
5. Class counts (l.126-129): "no class-count-only route closes it: the window sits at sieve
   dimension two, below the ... sifting limit `beta_2 = 4.2664`". Stops at: "which is where the
   parity barrier shows up on this side".

---

# 5. docs/proofs/02-tooth-rule.md - whole file, lines 1-168

The file states and proves five parts (a)-(e) about one gear (and, in (e), a twin pair of gears),
with the same section layout as file 01.

## a. OBJECTS

1. Column, gear, strike (l.16-17): "Column `k` is the pair `(6k-1, 6k+1)`; a gear is a prime `q >=
   5`; gear `q` strikes column `k` if `q | 6k-1` or `q | 6k+1`."
2. `u_q` (l.17-19): "the integer `u` with `6u = q - 1` (when `q = 1 mod 6`) or `6u = q + 1` (when
   `q = 5 mod 6`); so `u_q = round(q/6)`, `1 <= u_q`, and `4 u_q < q`".
3. Teeth and openings of a gear (l.19-20): "The residues `+-u_q mod q` are the **teeth** of `q`;
   the other `q - 2` residues are its **openings**."
4. Long arc and short arc (l.34-36): "the **long arc** `u_q + 1, ..., q - u_q - 1` of `q - 2u_q -
   1` residues, and the **short arc** `-(u_q - 1), ..., u_q - 1` of `2u_q - 1` residues, centred at
   `0`".
5. The shield (l.41-42): "`k = 0 (mod q)` is never struck; it is the centre of the short arc."
6. The low tooth / self-blocking (l.42): "The low tooth `u_q` is the column that contains `q`
   itself: `q = 6u_q -+ 1`."
7. Twin gears' shared tooth (l.46-47): "`u := (p+1)/6` is an integer and `u_p = u_{p+2} = u`".
8. The four double-strike classes, product column, split class (l.48-50): "`k = +-u` or `k =
   +-u(p+1) (mod p(p+2))`"; "At `k = u(p+1)` the lower member is `p(p+2)` itself"; "The split class
   "`p | 6k-1` and `(p+2) | 6k+1`" is exactly `k = u (mod p(p+2))`".
9. The letters `a`, `b` (l.140, l.161): "the letters `a = 2u_q'`, `b = q' - 2u_q'` of file 05 are
   the two spacings of (b)".
10. The kernel's definition of a strike (l.124): "`TwoTeeth.Kill q u x := x % q = u or x % q = q -
    u`".

## b. EXACT LAWS

1. (a) Tooth rule (l.30-32): "`q` strikes `k` iff `k = u_q` or `k = -u_q (mod q)` ... So `q`
   strikes exactly two residues per period and leaves `q - 2` open." Status (l.123-127): "The tooth
   rule (a) is not a named theorem: the kernel takes it as the definition of a strike ..., and
   `TwoTeeth.teeth_letters` carries `6u mod q in {1, q-1}`. Steps 1-3 and 7-8 are written here."
   Check: "every gear `5..199` and to `q = 100000`" (l.129).
2. (b) Arcs and spacing (l.34-39): "consecutive struck columns of `q` are spaced alternately `q -
   2u_q` ... and `2u_q` ..., two consecutive spacings sum to `q`, and no two struck columns are
   closer than `2u_q`." Status: Kernel `TwoTeeth.kill_spacing`, `TwoTeeth.kill_spacing_min`,
   `TwoTeeth.kill_period`, `TwoTeeth.next_kill_of_lo`, `TwoTeeth.next_kill_of_hi`,
   `TwoTeeth.teeth_letters`, `TwoTeeth.gear_side`, `TwoTeeth.kill_spacing_gear`,
   `TwoTeeth.kill_spacing_min_gear` (l.116-119).
3. (c) The shield and self-blocking (l.41-42). Status: steps 7-8 "written here" (l.127); kernel
   `Layer.slot_cap` "(a gear never strikes both members of one column)" (l.122-123).
4. (d) Teeth are never adjacent (l.44): "If `q` strikes `k` then `q` does not strike `k + 1`."
   Status: Kernel `AnchorChain.neighbour_of_hit` (l.119).
5. (e) Twin gears (l.46-50): shared tooth, four double-strike classes, product column, split
   class. Status: Kernel `Polignac.twin_product_slot`, `Polignac.twin_mirror_slot`,
   `Polignac.twin_split_class_iff`, `Polignac.twin_pin_le`, `Polignac.twin_pin_self_block`,
   `Corridor.product_slotOf`, `Corridor.product_slotOf_sq`, `Corridor.twin_product_pin`
   (l.119-122). Check: "twin pairs to 3000 (60 pairs to 2000, 81 to 3000)" (l.130).
6. (e) gap-two corollary (l.50-51): "if `q > 3` and `q + g` are prime, `g > 0`, `6k - 1 = q` and
   `(q+g) | 6k+1`, then `g = 2`." Status: Kernel `Polignac.own_slot_pin_gap_two` (l.121).

## c. UNEXPLAINED REGULARITIES

none.

## d. OWNER'S WORDS

none.

## e. CLOSINGS

1. l.147-151 ("Not new"): "The residue arithmetic is a one-line CRT computation and nobody claims
   it: the semiprime square-root core of (e) is standard, Clement 1949 supplies the modulus, and
   "teeth are never adjacent" is just `3^{-1} != +-1 (mod q)`. This file is the two-class form of
   the elementary "each prime removes two residues from the twin candidates" that all
   admissible-tuple counting already uses." - (iii), outside names.

## f. LOOSE ENDS

1. l.123-127: the tooth rule (a) "is not a named theorem: the kernel takes it as the definition of
   a strike"; steps 1-3 and 7-8 exist only as written proof.
2. l.142-145: part (e) "was not located in print: the register's check found the shared-tooth fact
   and the product-slot identity nowhere in the `6k +- 1` frame."
3. l.162-163: "(e) is the one place two gears strike a column deterministically inside every
   window." - named; this file takes it no further.
4. l.156-157: "it establishes nothing about how the openings of many gears space out".

## g. CONSTRUCTION ARGUMENTS

1. Two teeth (l.57-64): "`6` is invertible mod `q` since `q >= 5`. So `q | 6k -+ 1` iff `6k = +-1`
   iff `k = +-6^{-1} (mod q)`"; "`u_q` and `-u_q` are distinct residues because `0 < 2u_q < q`. So
   exactly two residues are struck."
2. Arcs and spacing (l.70-80): "The two teeth `u_q < q - u_q` cut the residues `0..q-1` into the
   run ... and the run ..."; "Since `4u_q < q`, `2u_q - 1 < q - 2u_q - 1`: short and long";
   "Spacings therefore alternate and any two distinct struck columns differ by a positive number
   congruent to `0`, `2u_q` or `q - 2u_q`, hence by at least `2u_q`."
3. The shield (l.9-11, l.84-85): "the column at the exact centre of the short stretch can never be
   struck, because the gear divides the number halfway between the pair"; "If `k = 0 (mod q)` then
   `q | 6k`, so `q | 6k +- 1` would give `q | 1`."
4. Self-blocking (l.86-87): "`q = 6u_q -+ 1` says `q` is a member of column `u_q`; `q` divides
   itself, so `q` strikes `u_q`".
5. Never adjacent (l.91-94): "Subtracting, `1 = 0`, `1 = 2u_q` or `1 = -2u_q (mod q)` ... `3 =
   6u_q = -+1`, so `q | 2` or `q | 4` ... Both are impossible for `q >= 5`."
6. Twin gears (l.98-110): "`p = 5 (mod 6)` and `6 | p + 1`"; "Since `p` and `p+2` are coprime, the
   Chinese remainder theorem gives four classes mod `p(p+2)`"; "`6 u(p+1) - 1 = (p+1)^2 - 1 =
   p(p+2)`, divisible by both gears".
7. Gap two (l.111-112): "If `6k - 1 = q` then `6k + 1 = q + 2`, so `(q+g) | q + 2` forces `q + g
   <= q + 2`, i.e. `g <= 2`; both `q` and `q + g` are odd primes, so `g` is even, so `g = 2`."
8. Where the file stops (l.155-157): "Bookkeeping (exact machinery): a complete description of one
   gear ... it establishes nothing about how the openings of many gears space out".

---

# 6. docs/proofs/03-always-open-columns.md - whole file, lines 1-159

The file states and proves five parts (a)-(e): column 0, the antipode, the mirror, the symmetry
group, and the evenness of gap counts. Same section layout as files 01-02.

## a. OBJECTS

1. `M`, `P`, `O`, `N` (l.15-17): "Let `M` be a finite set of gears, `P = prod_{q in M} q` its
   period (odd), and `O subset Z_P` its set of openings (residues struck by no gear); `N := |O| =
   prod (q - 2)` is odd."
2. Gaps, record, gap count (l.17-18): "The **gaps** of `M` are the distances between consecutive
   openings; the **record** `F(M)` is the largest gap; `W(g)` is the number of gaps of length `g`
   in one period."
3. Column 0 (l.25, l.44): "`0` is an opening of every machine"; "The members of column `0` are
   `-1` and `1`".
4. The antipode (l.27-28): "The columns `(P-1)/2` and `(P+1)/2` are both openings of `M`; the gap
   between them has length 1."
5. The mirror (l.30, l.21): "`k in O` iff `-k in O`"; "the mirror `k -> -k` exchanges the two
   members of a column up to sign".
6. The symmetry group (l.33-37): rotations `k -> k + b`, reflections `k -> b - k`, affine
   bijections `k -> ck + b` preserving `O`.
7. The wrap gap and the gap list (l.91-92): "`0 = o_0 < o_1 < ... < o_{N-1} < P` and put `o_N :=
   P`. Gap `t` ... is `L(t) := o_{t+1} - o_t`; gap `N-1` is the wrap gap."
8. The index involution and the self-mirror gap (l.96-101): "`m(t) := N - 1 - t` is an involution
   on gap indices preserving length"; fixed point "`t* = (N-1)/2`", "the gap is symmetric about
   `P/2`".
9. The endpoint lever (l.134-135, l.152-153): "a configuration counted at most once, and not
   carried by the self-mirror gap, does not occur".

## b. EXACT LAWS

1. (a) Column 0 (l.25): "`0` is an opening of every machine." Status: one-line proof at l.44; the
   Status section names no kernel theorem for (a).
2. (b) The antipode (l.27-28). Status: Kernel `Mirror.antipode_open` (steps 1-2),
   `Mirror.antipode_exposed11`, `Mirror.antipode_exposed29` (l.110).
3. (c) The mirror (l.30-31): "`k in O` iff `-k in O`. Column `0` is the only fixed point". Status:
   Kernel `Mirror.mirror_gear` (step 4), `Mirror.mirror_exposed11`, `Mirror.mirror_exposed29`
   (l.109); `Mirror.periods_odd` (l.111).
4. (d) The symmetry group (l.33-37): "exactly the identity and the mirror"; affine maps "exactly
   those with `b = 0` and `c = +-1 (mod q)` for every gear `q` -- `2^{|M|}` maps -- and among them
   only `c = +-1 (mod P)` ... send adjacent columns to adjacent columns". Status: "Steps 6-9 (the
   symmetry group) ... are written proofs only" (l.115-117). Check: "all `92,400` affine maps at
   m11 and all `2,880` units at m13; all `2P` rotations and reflections at m11 and m13"
   (l.119-120).
5. (e) Gap counts are even (l.39-40): "For every `g >= 2`, `W(g)` is even. In particular the record
   gap `F(M)` occurs at least twice per period, never exactly once." Status: Kernel
   `Mirror.self_mirror_unique` (step 12, uniqueness), `Mirror.even_card_involution` (step 13, the
   pairing), `Mirror.window_count_even`, `Mirror.adjacent_equal_even`, `Mirror.none_of_at_most_one`
   "(the counting half in the abstract form ...)"; "machine-level instantiation only at m11
   (`MirrorM11`)"; step 11 "written proofs only" (l.111-117). Check: "`W_j` parities against
   full-period censuses m11..m29 for every `j <= 12`" (l.120-121).
6. `F(M) >= 2` (l.104-105): "`F(M) >= 2` for any nonempty `M` (a gear strikes some column, so not
   every gap is 1)" - inside step 13 of the written proof.

## c. UNEXPLAINED REGULARITIES

none.

## d. OWNER'S WORDS

none.

## e. CLOSINGS

1. l.7-8 and (d): "this mirror is the only symmetry the pattern has" - (ii), by the written proof
   of (d), steps 6-9.
2. l.146-148 and l.153-154: "It supplies a parity lever worth exactly a factor two in counting
   arguments; it bounds no gap"; "any parity argument from a symmetry of `O` is worth exactly a
   factor 2" - (ii), by (d) ("the symmetry-group computation is what prices that lever at exactly a
   factor two", l.136).
3. l.138-139 ("Not new"): "The reversal symmetry itself is Holt-Rudd remark (v) in gear language,
   at one class; "column 0 is open" is the statement that `+-1` have no prime factors." - (iii),
   outside name.

## f. LOOSE ENDS

1. l.139-142: "Prior art for the parity corollary and for the symmetry-group determination is not
   checked -- `docs/novel/mirror-parity-laws.md` section 6 records the check as not yet run and
   names the terms."
2. l.115-117: "machine-level instantiation only at m11 (`MirrorM11`). Steps 6-9 (the symmetry
   group) and step 11 (identification of the index involution with the mirror) are written proofs
   only."
3. (a) has no kernel name in the Status section (l.109-117).
4. l.154: "column 0 as the anchor of the pair `(d_0, d_0)` in file 19" - a forward reference to a
   file outside this lane.

## g. CONSTRUCTION ARGUMENTS

1. Column 0 (l.44): "The members of column `0` are `-1` and `1`; no prime divides them."
2. The antipode (l.48-51): "For a gear `q` of `M`, `q | P`, so `q | 3P`; if `q` divided `3P + 2` or
   `3P + 4` it would divide `2` or `4`, impossible for `q >= 5`."
3. The mirror (l.57-61): "`(6(P-k) - 1) + (6k + 1) = 6P = q(6c)` ... A gear strikes a column iff it
   divides one of the two members, a condition symmetric in the two, so `q` strikes `P - k` iff it
   strikes `k`."
4. No rotation (l.66-69): "Since `0 in O`, every multiple `jb` lies in `O`. If some gear `q` does
   not divide `b`, then `b` is invertible mod `q` and some multiple `jb` is `= u_q (mod q)`, a
   struck column".
5. Affine maps (l.73-87): "as `k mod q'` runs over `Z_{q'}` so does `ck + b mod q'`, and `q' - 2 >=
   3` residues are not teeth"; "any such `c` maps each gear's tooth pair `{+-u_q}` to itself, hence
   preserves `O`"; "`f(k+1) - f(k) = c`, so `f` sends adjacent columns to adjacent columns iff `c =
   +-1 (mod P)`".
6. Even gap counts (l.8-10, l.93-105): "Because of the mirror, every gap size between openings
   shows up an even number of times in a cycle, except the size-one gap at the halfway point. So
   the longest gap, the record, can never appear just once."; "`m` restricts to a fixed-point-free
   involution of the finite set `{t : L(t) = g}`, which therefore has even cardinality". Stops at
   l.146-148: "worth exactly a factor two in counting arguments; it bounds no gap".

---

# 7. docs/proofs/04-alignment-law.md - whole file, lines 1-134

The file states and proves the alignment law in four parts (i)-(iv) with one lemma. Same section
layout as files 01-03.

## a. OBJECTS

1. Opening and run for a gear set `G` (l.16-17): "an **opening** is a column no gear of `G`
   strikes; a **run** is a maximal set of consecutive open columns."
2. The long arc `A(q)` (l.17-19): "`A(q) := q - 2u_q - 1`, the number of consecutive open residues
   of `q` between its two teeth on the long side".
3. `q_0` (l.26): "`G` a finite nonempty set of gears with smallest gear `q_0`".
4. Dominoes and isolated openings (l.31-32, l.35-36): "the opening set is a disjoint union of
   isolated openings and adjacent pairs ("dominoes")".

## b. EXACT LAWS

1. Lemma (l.43-47): "the long arc is strictly increasing in the gear"; "`A(q) = (2q - 2)/3`" for
   `q = 1 (mod 3)`, "`A(q) = (2q - 4)/3`" for `q = 2 (mod 3)`. Status: written proof.
2. (i) (l.28-29): "The longest run of consecutive openings of `G` has length exactly `A(q_0)`,
   whatever the other gears are: `2, 4, 6, 8, 10, 12` for `q_0 = 5, 7, 11, 13, 17, 19`." Status:
   "Kernel: none (written proof only)" (l.87). Check: "zero failures over 103 gear sets, including
   sets of five and six gears" (l.90).
3. (ii) (l.31-32): "If `5 in G` the longest run is 2". Status: written proof (l.61).
4. (iii) (l.34-36): "The number of adjacent open pairs per period is `prod_{q in G} (q - 4)`";
   isolated openings "`prod (q - 2) - 2 prod (q - 4)`". Status: written proof; "the domino count
   checked at small sets" (l.91-92).
5. (iv) (l.38-39): "If `5 in G`, or `7 in G`, or `|G| >= 2`, isolated openings exist: the shortest
   run has length 1." Status: written proof; with step 9 "(The hypothesis is needed: a single gear
   `q >= 11` has shortest run `2u_q - 1 >= 3`.)" (l.83).

(rule_register_2026-09-20.md, same lane, row A10 l.35, lists this law's status as "MEASURED, 103
sets incl. 5-6 gears, 0 failures"; this file gives a written proof and "Kernel: none". Reported, not
resolved.)

## c. UNEXPLAINED REGULARITIES

none.

## d. OWNER'S WORDS

none.

## e. CLOSINGS

1. l.94-95: "Limitation recorded with the law: it says "somewhere in the period"; the period is the
   primorial while the window of `{5..y}` is the first `~y^2/6` columns." - closes the law's use
   for the window with a stated reason; no refuting instance; none of (i)-(iv) as written.
2. l.109-110: "What it is useful for is negative and load-bearing: it is the strongest positive
   alignment statement the corpus has, and it is about the primorial period, not the window." -
   same closing, restated.
3. l.119-121: "it has no bearing on the open size statement (the budget inequality)" - closed with
   the phrase.
4. l.127-128: "runs of openings say nothing about the spacing between them, which is the whole
   problem" - closed with the phrase.
5. l.99-103 and l.112-114 ("Not new"): "The domino count `prod (q-4)` is the classical
   local-factor count for a prime quadruplet; the record marks that family KNOWN"; "The counting
   corollaries are the standard local-factor counts in gear language, and the argument is the usual
   "CRT realises every relative phase somewhere in the period"" - (iii), outside names
   (Hardy-Littlewood local factor, Schemmel 1869); the closed things are counts ((iv) by content).

## f. LOOSE ENDS

1. l.87: "Kernel: none (written proof only)."
2. l.114-115: "Prior art for the run-length statement itself is not checked; it is not carried as
   an entry in `docs/novel`."
3. l.10-11: "What it says nothing about is how far apart the openings are, which is the real
   question."
4. l.126: "(so the pattern supports prime quadruplets at every level)" - stated; not taken further
   in this file.

## g. CONSTRUCTION ARGUMENTS

1. The smallest gear decides (l.5-8): "it is the long untouched stretch of that gear, and adding
   more gears never shortens it, because somewhere in the cycle all the other gears line up so that
   their strikes miss that stretch."
2. Upper bound (l.51-54): "A run of consecutive openings contains no column struck by `q_0`, so it
   lies strictly between two consecutive struck columns of `q_0` ... so the run has at most `q_0 -
   2u_{q_0} - 1 = A(q_0)` columns."
3. Lower bound (l.55-59): "For every `q in G`, `A(q) >= A(q_0)` by the Lemma ... By the Chinese
   remainder theorem choose `k` with `k = u_q (mod q)` for every `q in G` simultaneously. Then `k +
   1, ..., k + A(q_0)` are open for every gear". Stops at l.94-95: "it says "somewhere in the
   period"; the period is the primorial while the window of `{5..y}` is the first `~y^2/6`
   columns."
4. Gear 5 (l.8-10, l.61, l.70): "With gear 5 present the longest such stretch is two columns, so
   openings come only as single columns and as pairs of neighbours"; "With `5 in G` no run has
   three columns, so every adjacent open pair is a whole run".
5. Domino count (l.65-69): "These four residues are distinct for `q >= 5` ... So each gear admits
   `q - 4` residues, and by CRT there are `prod (q - 4)` adjacent open pairs per period."
6. Isolated openings (l.76-82): "take `k = 0 (mod 5)`; then `k - 1 = 4 = -u_5` and `k + 1 = 1 =
   u_5` are both struck by 5, while `k` is open for 5; choose `k` open for the other gears by CRT";
   for two gears "`k - 1 = u_{q_1}`, `k + 1 = u_{q_2}` are struck".

---

# 8. docs/proofs/05-adding-a-gear.md - whole file, lines 1-225

The file states and proves six parts (A)-(F) and a corollary (R39) about adding one gear `g` to a
machine `M`. Same section layout as files 01-04.

## a. OBJECTS

1. `M`, `P`, `O_M`, gap, `F(M)`, `F_2(M)` (l.16-19): "its openings form a `P`-periodic, unbounded
   subset `O_M` of the naturals; a **gap** of `M` is the difference of two consecutive openings,
   `F(M)` the largest gap and `F_2(M)` the largest sum of two consecutive gaps."
2. The new gear and `M'` (l.19-20): "A new gear `g` (a prime `>= 5`, not in `M`, so `gcd(P, g) =
   1`) is added: `M' := M + g`."
3. `c`, the teeth `T`, `d` (l.20-21): "`c := 6^{-1} mod g`, so the teeth of `g` are `T := {c, -c} =
   {u_g, -u_g}` (file 02), and `d := 2c`."
4. The letters `a`, `b` (l.21-23): "`a := 2u_g` and `b := g - 2u_g`; `a + b = g`, `a < b`, and
   `{a, b}` are the least positive residues of `+-d`."
5. Copies (l.31-32): "The period of `M'` is `Pg`, made of `g` **copies** of the period of `M`: copy
   `j` (`0 <= j < g`) is the block of columns `x + jP`, `0 <= x < P`."
6. Deletion phase (l.33-35): "`r_j := -c - jP (mod g)`"; "the `g` copies realise every **deletion
   phase** `r in Z_g` exactly once".
7. `next_M(x)`, `next_{M'}(x)` (l.38-39): "the least opening of `M` above `x`" and "the least
   opening of `M'` above `x`".
8. Merged J-run (l.49-51): "a **merged J-run** (Lean: `MergedWindow`; a run of gaps, not the
   certified window): a sum of `J >= 2` consecutive gaps of `M` whose `J - 1` interior openings are
   all struck by `g`."
9. Struck run and its spacings (l.53-55): "`x_0 < x_1 < ... < x_k` ... consecutive openings of `M`,
   all struck by `g` (in one copy ...), with spacings `w_i = x_i - x_{i-1}`."
10. Padded, up, down, illegal; legal word (l.70-74): "Call a gap **padded** if its value is `= 0
    (mod g)`, **up** if `= +2c`, **down** if `= -2c`, and **illegal** otherwise"; "A word is
    **legal** if some starting tooth makes the reading consistent."
11. `Q_J(M)` (l.81-82): "the largest sum of `J` consecutive gaps of `M` whose `J - 2` interior gaps
    are all `>= a`."
12. The chain depth `D_g` (l.210-211): "the chain depth `D_g` that the grammar leaves free is
    measured" (named, not defined in this file).

## b. EXACT LAWS

1. (A) Copies and phases (l.31-36): "The map `j -> r_j` is a bijection of `Z_g` ... Each opening of
   `M` is struck in exactly two copies (one per tooth)." Status: Kernel `AnchorChain.copy_phase`,
   `AnchorChain.phase_bijective`, `AnchorChain.teeth_eq_phase` (l.160-161); "The "exactly two
   copies" count (step 3) ... written one-line corollaries of the kernel facts" (l.174-175). Check:
   ""exactly two copies" at m11..m23" (l.178).
2. (B) Hit law (l.38-40): "`next_{M'}(x) = next_M(x)` iff `next_M(x)` is not a tooth of `g`".
   Status: Kernel `AnchorChain.hop_zero` "(B, the direction "not a tooth implies equality")"
   (l.161-162). Check: "hit law and chain law on the full period of every machine `{5..23}`"
   (l.177).
3. (C) Chain law (l.42-45): "two openings `x < y` of `M` are both struck by `g` in some copy iff `y
   - x = 0, +d` or `-d (mod g)`, and a finite set of openings is struck entirely in some copy iff
   all its pairwise differences are `0` or `+-d (mod g)`." Status: Kernel `AnchorChain.chain_law`
   "(C, both directions)" (l.162); the set form, step 6, is a "written one-line" corollary
   (l.174-175).
4. (D) Merge law (l.47-51): "Every gap of `M'` is therefore a gap of `M` or a **merged J-run**".
   Status: Kernel `MergeLaw.MergedWindow`, `MergeLaw.sub_mod_eq`, `MergeLaw.windowSum_telescope`
   (l.163-165), "including the bookkeeping of (D) for two concrete machines" (l.166-167). Check:
   "the merged gap histogram reproduced against direct construction at four extensions and `F = 18,
   25, 34, 43, 58, 88` at the six steps 13->17 .. 31->37" (l.178-180).
5. T1 alphabet (l.57-59): "`a + b = g` and `3a = g -+ 1`". Status: Kernel `TwoTeeth.teeth_letters`
   (l.169).
6. T2 residue necessity (l.60-61): "Every `w_i` is `= 0`, `a` or `b (mod g)`, and a positive gap in
   one of these classes is at least `a`." Status: Kernel `MergeLaw.interior_gap_mod` (T2),
   `MergeLaw.floor_of_mod` "(the floor `>= 2u`)" (l.164).
7. T3 alternation (l.62-66): "the nonzero classes among `w_1, ..., w_k` strictly alternate `a, b,
   a, ...` ..., and two consecutive nonzero-class spacings sum to at least `a + b = g`." Status:
   Kernel `AnchorChain.no_two_up`, `AnchorChain.no_two_down` "(T3, algebraic half)" (l.162-163);
   `TwoTeeth.spacing_from_lo`, `TwoTeeth.spacing_from_hi`, `TwoTeeth.next_kill_of_lo`,
   `TwoTeeth.next_kill_of_hi` (T3) (l.169-170).
8. T4 spacing (l.67): "Any two distinct struck columns of `g` differ by at least `a = 2u_g`."
   Status: Kernel `TwoTeeth.kills_gap_ge`, `TwoTeeth.kill_spacing_min` (l.170-171).
9. T5 fuel cap (l.68): "`x_k - x_0 >= k a`; equivalently `k <= (x_k - x_0)/a`." Status: Kernel
   `TwoTeeth.fuel_span_cap`, `TwoTeeth.fuel_le` (l.171).
10. (F) Legal words (l.70-78): "a word is legal iff no two consecutive nonzero letters are equal;
    equivalently ... iff all its prefix sums lie in an interval of length 1. And a list of residues
    `x_1, ..., x_m` lies in `{r + c, r - c}` for some `r` iff its consecutive differences form a
    legal word ("killable iff legal")." Status: Kernel `WordLegal.Alt`, `WordLegal.Legal`,
    `WordLegal.NoRepeat`, `WordLegal.legal_iff_noRepeat`, `WordLegal.alt_iff_prefixSum`,
    `WordLegal.killable_iff`, `WordLegal.two_mul_ne_zero`, `WordLegal.val_injective` (l.172-174).
11. Corollary (R39) (l.80-82): "Every gap of `M'` is at most `max(F_2(M), max_{J >= 3} Q_J(M))`".
    Status: Kernel `MergeLaw.newgap_le`, `MergeLaw.newgap_le_max`, `MergeLaw.newgap_le_step`,
    `MergeLaw.D_of_qualmax`; `Spectrum.merged_eq`, `Spectrum.windowSum`, `Spectrum.SpectrumBound`,
    `Spectrum.Qualifying`, `Spectrum.QualBound` (l.165-168).
12. `F(M) < F_2(M)` (l.154-155): "a single gap is at most `F(M) < F_2(M)`" - used inside the
    corollary's written proof.

The Status section opens "Kernel (all machine-free unless noted)" (l.160).

## c. UNEXPLAINED REGULARITIES

none stated as a regularity. (One quantity is left to measurement with no values given: "the chain
depth `D_g` that the grammar leaves free is measured", l.210-211.)

## d. OWNER'S WORDS

none.

## e. CLOSINGS

1. l.180-181: "the two recorded failure modes (literal-only merge condition undershoots at 31->37,
   non-alternating condition overshoots at 23->29) are why T2 and T3 are both needed" - two weaker
   merge conditions closed by (i), instances named by rung (the numbers are not quoted in this
   file).
2. l.199-202 ("Not new"): "The copies-and-phases picture is Holt-Rudd's cycle recursion in gear
   language, the merge law (D) is their closure step at two classes, and the CRT copy count is
   their Theorem 2.3; `docs/novel/merge-law.md` and `docs/novel/deletion-spacing.md` both record
   PARTIAL OVERLAP on exactly those points." - (iii), outside name.
3. l.209-210: "By itself it bounds nothing; the budget inequality is not touched." - closed with
   the phrase.

## f. LOOSE ENDS

1. l.202-204: "The spacing and alternation package is recorded as "not found in two classes" rather
   than exhaustively searched: `docs/novel/two-teeth-kill-spacing.md` section 6 still says prior
   art not checked for T1-T5 beyond that adjacency."
2. l.210-211: "Nothing measured enters the theorems; the chain depth `D_g` that the grammar leaves
   free is measured."
3. l.161-162: the kernel's hit law is "the direction "not a tooth implies equality""; the other
   direction is step 4 of the written proof (l.99-100).
4. l.162-163: the kernel's T3 at `AnchorChain` is the "algebraic half".
5. l.166-167: the kernel's bookkeeping of (D) is "for two concrete machines".
6. l.174-175: "The "exactly two copies" count (step 3) and step 6 are written one-line corollaries
   of the kernel facts."
7. l.209-210: "the budget inequality is not touched".

## g. CONSTRUCTION ARGUMENTS

1. Copies and phases (l.5-8, l.88-93): "When a new gear is added, the old machine's cycle repeats
   as many times as the new gear has positions, and in each repeat the new gear's strikes fall on
   the old openings in a different place: every possible placement exactly once, and each old
   opening is struck in exactly two of the repeats."; "`P` is invertible mod `g`, so `j -> -c - jP`
   is a bijection of `Z_g`"; "they differ because `c != -c` (`2c = 0` would give `6c = 0 != 1`)".
2. Hit law (l.97-100): "`next_{M'}(x)` is an opening of `M` above `x` that is not a tooth of `g`.
   If `next_M(x)` is not a tooth, it is such an opening and the least of them, so the two agree. If
   `next_M(x)` is a tooth, then ... `next_{M'}(x) > next_M(x)`."
3. Chain law (l.9-11, l.104-111): "Two old openings can both be struck in one repeat only if their
   distance leaves one of three particular remainders on division by the new gear"; "`x_0 + d`,
   `x_0 - d` cannot both occur since their difference `2d` is not in `{0, +-d}` (`2d = 0`, `d = 0`,
   `3d = 0` are all impossible: `3d = 6c = 1 != 0` ...)".
4. Merge law (l.8-9, l.115-117): "A gap of the new machine is made by merging neighbouring gaps of
   the old machine whenever all the openings between them are struck."; "Openings of `M'` are
   openings of `M`. An opening of `M` strictly between `y` and `z` is not an opening of `M'` (they
   are consecutive), so it is struck by `g`."
5. Alternation (l.11-12, l.127-131): "inside a run of struck openings the distances alternate
   between two letters in a strict rhythm, each letter at least a third of the gear"; "After a
   class-`b` spacing the tooth is `-u_g`, from which the next nonzero-class spacing must be of
   class `a`; and conversely."
6. Spacing and fuel cap (l.132-134): "two distinct struck columns differ by a positive amount in
   class `0`, `a` or `b` (step 8), hence by at least `a`"; "`x_k - x_0 = w_1 + ... + w_k >= k a`".
7. Legal words (l.138-151): "an `up` leaves the tooth at `+c`, so the next nonzero letter must be
   `down`, and vice versa: no two consecutive nonzero letters agree"; "the letter word is exactly
   the reading of the tooth sequence `t_i`, hence legal".
8. The corollary (l.153-156): "By (D) a gap of `M'` is a sum of `J >= 1` consecutive gaps of `M`
   with all interior openings struck ... For `J >= 3` each interior gap has both endpoints struck,
   so by T2 it is `>= a`, and the sum is at most `Q_J(M)`." Stops at l.209-211: "By itself it
   bounds nothing; the budget inequality is not touched ... the chain depth `D_g` that the grammar
   leaves free is measured."
9. Why both T2 and T3 (l.180-181): "literal-only merge condition undershoots at 31->37,
   non-alternating condition overshoots at 23->29".
10. Two classes against one (l.193-195): "strict alternation, which has no one-class counterpart at
    all (there every removed point is `= 0` mod the new prime)".

---

LANE 03 COMPLETE
