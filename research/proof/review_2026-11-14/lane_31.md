# Lane 31 - reader output (review 2026-11-14)

## Files and line ranges read

1. research/alignment/harvest_archive.md : lines 2832-3687 (the listed range; the file has 3687 lines)
2. research/alignment/harvest_lanes.md : lines 1-1542 (whole file)
3. research/alignment/harvest_shared.md : lines 1-946 (the listed range; the file has 1539 lines)

Read status: every line in the lane 31 list was read, in the order listed, with the Read tool in consecutive
chunks (harvest_archive.md 2832-3687 in four chunks; harvest_lanes.md 1-1542 in eight chunks;
harvest_shared.md 1-946 in five chunks). Nothing in the list was left unread. Nothing outside the list was
read: lines 1-2831 of harvest_archive.md and lines 947-1539 of harvest_shared.md belong to other lanes and
were not opened.

Conventions used below. "L" followed by a number is a line number in the document named in the section
heading. Items are numbered per letter per document (a1, a2, ... b1, b2, ...) so they can be counted.
Quotation marks enclose the document's own words. Classification letters under e. are the brief's:
(i) refuting instance in the repo's own data, quoted; (ii) proved impossible inside the repo, cited;
(iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Where the text gives a
correction of an error rather than a closing, the item says "correction" and gives the nearest class.

---

# Document 1: research/alignment/harvest_archive.md, lines 2832-3687

The range starts mid-document, inside a run of law entries (each with the fields STATEMENT / CALCULATES /
STATUS / WHERE / LIMITS, L2832-3286), followed by three list sections: "REFUTED OR SUPERSEDED ALIGNMENT
CLAIMS" (L3290-3536), "EARLY IDEAS NEVER FOLLOWED UP (only those the record itself names as dropped)"
(L3538-3667), "ABSENCES WORTH REPORTING" (L3669-3687).

## a. OBJECTS

- a1. Domino (L2847): "gear q blocks the adjacent pair `{o, o+1}`".
- a2. Spread of an offset (L2858-2860): "every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2`
  positions of a run of length i - A SPREAD OF AT MOST 2, whatever i and q".
- a3. Sub-problems of the smallest-gear-first splitting (L2870-2873): "Removing the smallest gear `q_1`
  splits `[0,L)` into the `q_1 - 2` residue classes it leaves open; each class reindexes to an interval of
  length `L/q_1`, with the remaining gears' SEPARATIONS RESCALED to `s_q q_1^{-1} mod q`."
- a4. Induced adjacency (L2884-2886): "gear q reaches separation 1 exactly when `s_q q_1^{-1} = 1 mod q`".
- a5. Generating polynomial (L2897-2900): "`p(x) = prod over q in S of (q - 2 + 2x)`, whose coefficient of
  `x^j` is the number of columns struck by exactly j gears."
- a6. Isolated points and dominoes (L2914-2915): "THE OPENING SET IS EXACTLY A DISJOINT UNION OF ISOLATED
  POINTS AND DOMINOES - nothing longer."
- a7. Long arc of the smallest gear (L2930-2931): "the LONG ARC OF ITS SMALLEST GEAR, `q_min - 2u_min - 1`".
- a8. Daughter classes (L2947-2948): "an open class `k_0` spawns q daughter classes `k_0 + tP`, of which
  EXACTLY TWO ARE STRUCK".
- a9. Cycle slip and machine slip (L2960-2962): "the CYCLE SLIP `|P_S - P_T|` (how far two cycles drift per
  revolution) and the MACHINE SLIP `P_S mod q` (the phase a composite machine of period P_S presents to a
  new gear)."
- a10. Joint threats / square roots of unity (L2977-2981): "the joint threats are the CRT lifts of the sign
  vectors, `2^n` of them"; "THE COLUMNS STRUCK BY EVERY GEAR AT ONCE ARE THE SQUARE ROOTS OF UNITY MODULO
  THE PERIOD, SCALED BY `6^{-1}`"; crossed threats "governed by the SLIP INVERSE".
- a11. The one gcd, and the shield (L2991-2994): "`m is open to every gear in S <=> gcd(36 m^2 - 1, prod S)
  = 1`"; "Gear q strikes m exactly when `6m` is a square root of unity mod q, and SHIELDS when `6m = 0`."
- a12. Unit pair and the closed-form target (L3004-3010): "two units of `U(P(y))` differing by 2, inside the
  first `y^2` residues"; "minimise `CRT(v)` above a given bound subject to `v_q not in {0, -2}` for every
  gear `q <= y`."
- a13. Forcing channels, self-certifying family, forcing budget (L3019-3028): "Gear q cannot strike column
  k whenever `q | 6k + c` for any c not congruent to `+-1 mod q`"; family "`k = 1, 2, 3, 5, 7, 10, 12, 17,
  18, 33`"; budget "`pi(sqrt(6k))`" gears demanded against "`omega(6k+c) ~ log log(6k)`" supplied.
- a14. Copies of a twin column (L3039-3041): "every `k1 + mP` has THE SAME RESIDUE AT EVERY GEAR AT MOST z".
- a15. Opening signal and its transform (L3058-3060): "`E(m) = prod_q e_q(m mod q)`"; "`Ehat(k) = prod_q
  ehat_q(k t_q mod q)` with `t_q = (P/q)^{-1} mod q`"; the "`t_q` twist" (L3071).
- a16. Small-gear phase floor and hyperbolic block (L3074-3079): "the least open offset is a valid LOWER
  BOUND on the distance to the next opening - a pure table lookup with no stepping"; "the hyperbolic block
  where `c = floor(6m/q)` is constant".
- a17. Constraining gear (L3092-3093): "A gear can only matter over the next W columns if its current
  opening ENDS inside the window, `d_q <= W`."
- a18. Root event (L3105-3106): "every opening-ending has cofactor at least the gear: `j = m/q >= y^2/y = y
  >= q`".
- a19. Fragile column (L3116-3117): columns that "HAVE EXACTLY ONE [ending] - a single gear is all that
  closes them".
- a20. Overlap certificate (L3128-3130): "`f(L) = maxgroupkills(group, L) + sum over remainder of
  maxkills(q, L)`"; "ANY SINGLE L WITH `f(L) < L` CERTIFIES `F_k <= L`".
- a21. Extremal covering and coverage multiplicity (L3140-3144): "THE EXTREMAL COVERING LEAVES NO GEAR
  IDLE"; "56 of 173 positions are covered exactly once and PIN their gear's offset."
- a22. Covering count N(L) (L3155-3156): "`N(L)` counts offset vectors covering a run of length L and
  `d = prod (1 - 2/q)`."
- a23. Translation and reflection of coverings (L3173-3179): "shifting every offset by the same t maps
  coverings to coverings of a translated run"; "the residual involution is `R(o) = (L-2-o) - s (mod q)`,
  `s = (L-2) mod 3`".
- a24. Pin-at-0 lower-bound construction (L3189-3192): "Pin every gear up to z at offset 0 so it blocks
  positions 0 and 1 mod q; the positions still uncovered in `[0,L)` are exactly the openings of `S(2,z)`".
- a25. Increment law and its constant C (L3201): "`F_adjacent(y) ~ C sum_{3<=q<=y} q`".
- a26. Flanking pair of a maximal gap (L3216-3218): "The gaps immediately either side of a maximal gap".
- a27. Hole problem and F2 (L3230-3237): "`F(y) = 1 + max coverable run`; `F2(y) = 1 + max run coverable
  except for one interior position`."
- a28. Minimal admissible diameters (L3245-3247): "computed from the machine's own admissibility rule (the
  offsets must not cover every residue class modulo any prime)"; "`w(k) = 2, 6, 8, 12, 16, 20, 26, 30, 32,
  36, 42` for `k = 2..12`."
- a29. Rule capacity (L3258-3260): "a `T <= y^2` where the candidate columns outnumber the maximum possible
  strikes".
- a30. Class tree and sideways step (L3271-3277): "A node at level i is a residue class mod `P_i`"; "ADDING
  GEAR q SPLITS EACH NODE INTO q CHILDREN"; "when a branch dies and the search steps to a sibling, the
  sibling class's smallest representative can jump by PRIMORIAL-SCALE amounts".
- a31. Square gate (L3308-3310): downward exclusion "halts at the first q with q^2 - 2 prime, because a
  gear's square is its first root kill (q^2 < q*r), met before any coprime."
- a32. Supply and padded link (L3488-3489; L3481): "the SUPPLY (gaps of M equal to exactly q'); a link
  additionally needs its endpoint on a tooth"; "a same-tooth adjacency is a legal PADDED link".
- a33. Suppression-corrected flatness (L3325-3326, L3409, L3412-3413): the repair of raw spectrum flatness
  "which holds at all 15"; "the suppression term kills deep windows automatically".
- a34. Renewal factor (L3562-3564), named and not built: "a closed-form lower bound on `P(no opening
  strictly between | both endpoints exposed)` at separation v."
- a35. `c_q(g1, g2)` (L3552-3553, L3568-3570): "(gear x lag-pair)" autocorrelation, and "the
  autocorrelation at the padded lag q'".
- a36. Full gap correlation function (L3571-3572), not built: "the `(g+1)`-point object: 2 exposed ends plus
  g-1 covered interiors".
- a37. Coverability spectrum COV(M) (L3554-3555): "named construct for the next round, not built inside
  rounds 1-19."
- a38. Single-cycle walk reduction (L3672-3673): "the cap walk's state space `(position mod 105, parity)` is
  a SINGLE 210-cycle".
- a39. Root ordering (L3678-3679): "(\"shadow < q^2, square, then coprimes\")".

## b. EXACT LAWS (with stated status)

- b1. Adjacency annihilated at gear 3 (L2833-2839): at `q = 3` the adjacent factor "is `1 - 3/3 = 0`
  EXACTLY", "giving `h(1) = d/(1-d)` exactly". STATUS "exact; measured" - `Pr[adjacent both open] =
  0.000000` for `{3,5,7}` and `{3,5,7,11}` against `0.166234` for `{5,7,11}`.
- b2. The domino / `rho(L) <= rho(1)` (L2846-2852). STATUS "mechanism statement; `rho(L) <= rho(1)` verified
  at every L up to F_h for y = 7..19, peak always at L = 1."
- b3. Spread lemma (L2858-2864). STATUS "proved and exact; measured for q = 5, 7, 11, 29 - spread 0 at every
  multiple of q, relative spread falling like `q/i`."
- b4. Smallest-gear-first splitting (L2870-2878): "Gear 3 leaves EXACTLY ONE sub-problem ... gear 5 leaves
  three, gear 7 five"; closing chain "`f(L) <= (1-d')^{L(1 - 2/q_1)} <= (1-d)^L`". STATUS "exact algebra;
  sub-problem negative correlation measured with zero violations for `{7,11,13}`, `{7,11,13,17}` and for
  removing gear 7 from `{11,13,17}`."
- b5. Divisor law for induced adjacency (L2884-2891): "GEAR q BECOMES ADJACENT AT LEVEL q_1 IFF `q | 3 q_1 -
  1`." STATUS "exact - verified with zero mismatches for every `q_1` up to 60 against all gears to 200;
  explicitly retained as correct arithmetic after the conclusion built on it was refuted."
- b6. Generating polynomial evaluations (L2897-2906): "`p(1) = P`", "`p(0) = prod(q-2)`", "`p(1-k) =
  prod(q-2k)`", "`p(0) - p(-1)` (number of opening runs)". STATUS "exact - verified over 30 gear sets of
  sizes 1 to 5 with zero mismatches; the derived counts verified over 66 pairs to 45 and 67 gear sets with
  zero failures."
- b7. Points and dominoes (L2914-2923): "dominoes number `n_1 = prod (q-4)`, total runs `prod(q-2) -
  prod(q-4)`, singletons `prod(q-2) - 2 prod(q-4)`"; validity of `prod(q-2k)`: "`q >= 6(k-1)`". STATUS
  "exact corollary."
- b8. THE ALIGNMENT LAW (L2930-2940): "The longest run of consecutive OPENINGS of a gear set equals the LONG
  ARC OF ITS SMALLEST GEAR ... no matter how many other gears are added"; "The shortest run is always 1".
  STATUS "exact, zero failures over 103 gear sets (research/alignment.py)."
- b9. Turn law in closed form (L2947-2955): struck daughters "at `t = (+-u_q - k_0) * P^{-1} mod q`", "`q-2`
  survive". STATUS "exact - verified against brute force over all sub-machines of up to three gears from
  5..29 and all their open classes, zero mismatches (research/slip_algebra.py)."
- b10. Machine slip versus cycle slip (L2960-2964): "THE SECOND IS WHAT COMPOSES". STATUS "standing."
- b11. Refinement law (L2969-2972): "`open(A union B) = CRT(open(A), open(B))`". STATUS "exact (verified as
  sets)."
- b12. Square roots of unity (L2977-2986): admissible X "`= { X : X^2 = 1 mod P }`"; "`X_crossed = 1 +
  q((-2 q^{-1}) mod q')`". STATUS "exact - verified for sets of one to four gears ...; the crossed formula
  verified for all 28 pairs of gears up to 29, zero failures."
- b13. The whole machine as one gcd (L2991-2998): "`m is a twin column <=> gcd(36 m^2 - 1,
  primorial(sqrt(6m+1))) = 1`". STATUS "exact - 11996 checks across five gear sets with zero disagreements;
  `m = 1..3999` against direct primality, zero mismatches; kernel-checked as `centreSurvivor_iff_twin`."
- b14. Closed-form target (L3004-3013). STATUS "exact restatement; the unit-pair count equals the twin count
  below `y^2` exactly at y = 5..29 (2, 4, 7, 9, 15, 17, 21, 28)."
- b15. Forcing channels and the budget (L3019-3031): the widened self-certifying family has 10 columns,
  "every one a genuine twin, and nothing further to `k = 300000`". STATUS "exact / measured to k = 300000;
  the deficit becomes permanent at k = 50 and widens forever."
- b16. Bounded-depth state never determines the next opening (L3039-3048). STATUS "exact, verified by
  explicit construction at five depths (research/navigate.py)."
- b17. Spectrum factorises (L3058-3068): "`ehat_q(0) = (q-2)/q`, `ehat_q(c != 0) = -(2/q) cos(2 pi c u_q /
  q)`"; L1 norm "grows about 2.06 per gear ... approaching `1 + 4/pi`". STATUS "exact - agrees with a direct
  FFT to `1.1e-16` across all 5005 frequencies for `(5,7,11,13)`; full-spectrum reconstruction exact to
  `1.9e-15`."
- b18. Small-gear phase floor; phase relation dies at the square root (L3074-3084): "MAXIMUM GEARS SHARING A
  BLOCK = 1, blocks with two or more gears = 0" at `m = 10^12 + 1` over 179643 gears. STATUS "exact,
  measured (research/phase.py)."
- b19. Constraint concentration (L3092-3100): the constraining gears "are precisely the gears dividing one
  of the `2W` window numbers"; "the biting count grows like `2 W log log y`". STATUS "measured at `k0 =
  10^9, 10^12, 10^14, 10^16` (research/exposure.py)."
- b20. Inside the window every event is a root event (L3105-3110). STATUS "exact law, measured 4327/4327."
- b21. Fragile columns (L3116-3123): in one 1024-column window "9 columns have zero endings and are twins,
  and 55 HAVE EXACTLY ONE". STATUS "measured (one window at one scale)."
- b22. Overlap-counting certificate (L3128-3134): "It bites exactly when `2 * sum over excluded gears of 1/q
  < prod over group of (1 - 2/q)`." STATUS "exact certificate, measured to y = 43
  (research/overlap_bound.py)."
- b23. Extremal covering exhausts every gear (L3140-3149). STATUS "exact witnesses at y = 19, 23, 29, 31."
- b24. Covering-count conjecture `N(L) <= P (1 - d)^L` (L3155-3163). STATUS "CONJECTURED; verified with zero
  violations for every gear set containing 3 up to `P = 4.8` million, and exhaustively at y = 19, 23, 29, 31
  over 4.8e6, 1.1e8, 3.2e9 and 1e11 offset vectors, worst ratio exactly 1.000000 throughout."
- b25. Translation and reflection symmetry; the record table (L3173-3186): "`F_h = 6, 15, 21, 33, 54, 75,
  102, 129, 174, 264, 273, 309, 354` at y = 5..47". STATUS "exact for `y <= 47`; all eleven values from y =
  5 to 41 recomputed from L = 1 with the break in place, every one matching."
- b26. Elementary lower bound by pinning at offset 0 (L3189-3195): "`F(2,y) >= max { L : |S(2,z) cap
  [0,L)| <= pi(y) - pi(z) }`". STATUS "exact / computable by finite check."
- b27. Increment law and proof skeleton (L3201-3208): "`C <= 1.8` SUFFICES FOR EVERY `y >= 29`". STATUS
  "steps 2 and 3 elementary/exact; step 1 open; C measured over thirteen exact values."
- b28. Maximal gaps are strongly isolated (L3216-3223). STATUS "measured (y = 19, 23, 29)."
- b29. Hole mechanism (L3230-3239): "THE HOLE BUYS EXACTLY ONE POSITION of slack". STATUS "mechanical
  account; F2 values validated against the pattern - `F2 = 21, 33, 48, 75, 93, 117, 165` at y = 7..29, exact
  in all seven cases."
- b30. The disjunction, priced (L3245-3252). STATUS "exact, matching known values."
- b31. Rule capacity forces an opening up to y = 88 (L3258-3266). STATUS "exact (corrected figure)."
- b32. Class tree (L3271-3282). STATUS "proven (turn law, non-extinction, sound prune); the sideways bound
  is the open problem."
- b33. Stated inside the refuted list, as the surviving or replacing law (status as written there):
  "prod(q-2) conservation" over full periods (L3292-3293); "Only the u' = round(q/6) identity survives"
  (L3345-3346); mirror theorem "k -> -k swaps omega_L/omega_R and fixes m, so all mirror-augmented moments
  double and every ratio is invariant" (L3322-3324, "a two-line theorem"); suppression-corrected flatness
  "holds at all 15" (L3326); "every fuel site fires exactly once per new-machine period" (L3429); "`span <=
  F + O(q')`, NOT `O(q')`" (L3437); "`T = g(2p+g)/6`" (L3456); cap spectrum over all 1225 residue pairs mod
  35 "{2,3,4,5,6,8,10,140}" (L3469-3470); corrected F2 statement "requires the window to start at an
  OPENING" (L3477); `kappa(2) -> 2 - (11/3)C = 0.54477` "exactly computable" (L3398-3399).

## c. UNEXPLAINED REGULARITIES

- c1. L3186: the record table "`F_h = 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309, 354` at y =
  5..47, all `= 0 mod 3`." No mechanism is given at this place.
- c2. L3161-3163: covering-count bound holds "with zero violations for every gear set containing 3 up to `P
  = 4.8` million ... worst ratio exactly 1.000000 throughout"; status CONJECTURED. The text names what a
  proof must use (L3166-3168) and gives no proof.
- c3. L2877-2880: "sub-problem negative correlation measured with zero violations for `{7,11,13}`,
  `{7,11,13,17}` and for removing gear 7 from `{11,13,17}`"; "the correlation statement it needs is
  unproved".
- c4. L2841-2843: "in the column frame five of the twelve distances 1..12 are positively correlated for
  `{5,7,11,13}` ... and the bound holds regardless."
- c5. L3144-3145: "Average multiplicity matches `2 sum_{q <= y} 1/q` almost exactly (1.973 vs 1.911; 2.139
  vs 2.131)."
- c6. L3140-3141: "At y = 17, 19, 23, 29 THE EXTREMAL COVERING LEAVES NO GEAR IDLE - it exhausts all gears
  up to y." Stated as measured witnesses; no mechanism given.
- c7. L3088-3089: "The phase relation and the certification window fail at the SAME place, which the corpus
  records as \"not a coincidence\"." No mechanism is written beyond the square-root computation.
- c8. L3201-3202, L3210-3211: C "measured between 0.808 and 1.354" over y = 7..43; "C is NOT monotone and
  its supremum is not established".
- c9. L3216-3219, L3223: flanking pairs of a maximal gap are minimal at y = 19, 23, 29 ("measured"); the
  one-sentence reason quoted is "A long blocked run consumes the gears in its neighbourhood, so what follows
  it is dense."
- c10. L3602-3603: "The mechanism behind the residue law of the gap histogram: \"It is not the naive
  endpoint-survival count ... Unexplained.\""
- c11. L3643-3645: "largest consecutive-unit gap is 6, 10, 14, 22, 26, 34 for y = 5..19. No closed form is
  known for that either."
- c12. L3326: suppression-corrected flatness "holds at all 15" machine-depth pairs; no mechanism at this
  place.
- c13. L3329-3330: the monotone envelope "holds WITHIN every step (19/19) but the envelope follows OCCURRENCE
  COUNT, not span."
- c14. L3414-3415: "independence alone clears every constrained case by 170x to 201,381x."
- c15. L3457-3458: "twin density in twin-endpoint bands equals generic density at every matched height".
- c16. L3314-3315: L* = 13 "stands to member 7.2e10 but RECURS six times, and the L->L+1 rate ratio ~0.3".
- c17. L3242: "`F2 - F` reads 2, 4, 5, 7, 6, 5, 12 - DOUBLING at y = 29."
- c18. L3053-3055: at `k0 = 10^12 + 1` "the step count reads 1, 1, 1, 2, 19, 19, 19, 19 for gears to 20, 50,
  100, 200, 500, 1000, 1e4, 1e5 and 86 for the full set" (a plateau at 19 across four depths; no mechanism
  for the plateau value is written).

## d. OWNER'S WORDS

- d1. L3556-3558: "The frequency-space / phase look: \"the earlier frequency-space / phase look was
  ABANDONED EARLY\" - recorded in the round-20 human directive, which asks for it to be re-entered with the
  round-19 objects in hand. [docs/proof-search/agents-shared.md, HUMAN DIRECTIVE 2026-08-23]". Follow-through
  as written in this range: none reported here; the item sits in the list of ideas "never followed up", and
  the archived rounds end before round 20 (L3676-3677).
- d2. L3675-3677: "The matrix/transfer-matrix frame first appears as a HUMAN DIRECTIVE for round 20, i.e.
  after the archived rounds." The directive's words are not quoted in this range. Follow-through as written
  in this range: L3671 "NO MATRIX OR TRANSFER-MATRIX FORMULATION of the machine exists anywhere in the
  archive or the early design docs."
- Note: L3616-3617 attributes one drop to "the coordinator" ("dropped mid-round by the coordinator; nothing
  had been started"); the text does not say this was the human. It is listed under e. and f.

## e. CLOSINGS

From the law entries (L2832-3286):

- e1. L2893-2894: the conclusion "uniform adjacency never occurs, therefore failure is impossible" "was
  refuted". Class (i); instance at L3355-3357.
- e2. L2925-2927 (points and dominoes): "local only - it says nothing about spacing BETWEEN the objects,
  which is the whole problem." No refuting instance; closed by statement. Nearest class (iii).
- e3. L2942-2944 (alignment law): "What it withholds is LOCATION ... its limitation is exactly Reduction A."
  Class (iii), the label being the repo's own "Reduction A".
- e4. L2974 (refinement law): "combining does not reduce cost - the CRT is the primorial." Class (iv).
- e5. L3000-3001 (one gcd): "evaluating the gcd needs the primorial - it is a VALIDATOR, not a constructor."
  Class (iii).
- e6. L3015-3016: "the closed form will not come from refining the slip arithmetic, because the slip
  arithmetic is now fully solved and expressed." No instance. Class (iii).
- e7. L3033-3036 (forcing): "The three restriction mechanisms tried (order `N = a^n`, congruence `N =
  x^2+2`, cyclotomic `q | Phi_k(x)`) give the dichotomy: strong enough to close the budget implies the
  family is `{(3,5)}`; nonempty family implies only a constant or polynomial factor." Class (iv) for the
  budget (L3023-3028, "`sqrt k` AGAINST `log log k`") and (i) for the three tried mechanisms.
- e8. L3045-3048 (bounded-depth navigation): "refutes in advance any navigation rule using gears only up to a
  fixed depth"; explicit copies quoted at L3042-3044 ("`z=13, k1=3 (17,19)` vs `5008 (30047,30049)` broken
  by 151" and four more). Class (i).
- e9. L3063-3064, L3070-3071 (frequency domain): L1 norm "around `10^56000` against a required resolution of
  1/2: NO BEAT CAN BE DROPPED"; "exponentially less compact than the machine it describes." Class (iv).
- e10. L3077-3083 (phase relation across gears): "DIES AT THE SQUARE ROOT"; measured "MAXIMUM GEARS SHARING A
  BLOCK = 1". Class (i).
- e11. L3133, L3136-3137 (overlap counting): "vacuous from y=37"; "OVERLAP COUNTING DONE THIS WAY IS THE
  PERIOD SCAN WEARING A DISGUISE." Class (i) (the table y=23: 34 vs 50; y=29: 43 vs 135; y=31: 58 vs 1043)
  with a label.
- e12. L3146-3152 (capacity bounds): "THE REQUIRED FORCED OVERLAP IS A FACTOR `log log y` ABOVE WHAT
  OCCURS"; "no counting argument of this shape can close it." Class (i) (measured `mult ~ 2`).
- e13. L3197-3198: "the algorithm's structure yields elementary lower bounds easily and upper bounds not at
  all". Closed by statement. Nearest class (iii).
- e14. L3212-3213: "PER-STEP increment bounds CANNOT deliver the constant: the gear-37 step reaches 2.432q,
  so no per-step bound `<= 1.8q` is true". Class (i).
- e15. L3225-3227: "CORRECTED - isolation does NOT explain F2. At y = 29, `F2 = 55` comes from the adjacent
  pair `(30, 25)`". Class (i).
- e16. L3241-3242 (hole mechanism): "It is not an argument for boundedness, and the y = 29 value shows why
  one should not claim boundedness from it." Class (i).
- e17. L3254-3255 (disjunction): "the strongest statement the framework yields without sieve input is a gap
  of 26." Class (iii) ("sieve input").
- e18. L3261-3263, L3268 (rule capacity): "past 88 it never succeeds again, because 11 becomes root-active
  once the window reaches 121 and no window can stay above y while below 121." Class (ii) (argument given in
  the entry; WHERE docs/twin-prime-program.md sections 1e-1f).
- e19. L3277-3280 (class tree): "bounding the SIDEWAYS DISTANCE to the nearest open branch inside the window
  is Reduction A itself. Every route in the programme is an attempt to bound the sideways step." Class
  (iii).

From "REFUTED OR SUPERSEDED ALIGNMENT CLAIMS" (L3290-3536), in order:

- e20. L3292-3295 tooth-sharing changes the survivor count: "REFUTED - over full periods sharing changes
  nothing (prod(q-2) conservation)". Class (ii).
- e21. L3296-3299 real phase vector extremal: "REFUTED by exact full enumeration - it ranks 1716th of 11550
  on overcount and 2536th on lone". Class (i).
- e22. L3300-3302 umbrella nesting a separate mechanism: "REFUTED - any two gears' short umbrellas are
  concentric at joint shields ... One mechanism total." Argument stated, no instance. Class (ii).
- e23. L3303-3305 adjacent-frame chain condition: "WRONG FRAME - its k=2 count is prod(q-4), the domino
  count; the k-frame teeth are never adjacent. Superseded by {phi, phi+s}". Correction; nearest class (ii).
- e24. L3306-3307 `k <= 3` universal chain bound: "REFUTED - k = 4 exists at (gears<=29, q=31), four
  qualifying triples, word (10,21,10)." Class (i).
- e25. L3308-3310 downward exclusion halting rule: "SUPERSEDED by the SQUARE GATE". Correction; class (ii).
- e26. L3311-3313 perfect alternation of the record-run side word: "CORRECTED - none of the six L=13
  instances is strictly L/R alternating (the landmark reads RLLRRLLLLRLRL". Class (i).
- e27. L3314-3316 L* = 13 as a wall: "REFUTED as a wall, kept as a record ... \"Do not build bounds on
  13.\"" Here by recurrence and rate ratio; the instance is at e73. Class (i).
- e28. L3317-3318 drift recursion for near-top addresses: "REFUTED (reachability 18/20 -> 0/4)." Class (i).
- e29. L3319-3321 hub enrichment at the binding loci: "REFUTED - hub-rate/ambient 0.999 / 1.006". Class (i).
- e30. L3322-3324 mirror-awareness at moment level: "REFUTED by a two-line theorem". Class (ii).
- e31. L3325-3327 raw spectrum flatness: "REFUTED at 5 of 15 machine-depth pairs in round 17; REPAIRED (not
  patched) in round 19 by suppression-corrected flatness". Class (i), then repaired.
- e32. L3328-3330 monotone envelope as a machine law: "REFUTED at machine 29 (span 21 -> flank 27 vs span 25
  -> flank 30, k = 133,490,560)." Class (i).
- e33. L3331-3333 gap 24's absence as a covering obstruction: "REFUTED - residual demand vs purchasable
  supply leaves slack 8-16 at every g; the absence is selection plus rarity. \"Don't hunt one.\"" Class (iv)
  (demand-versus-supply slack), ending in the label "selection plus rarity".
- e34. L3334-3336 caps at machine 19 in the tier-C scan: "REFUTED as an ARTEFACT OF THE OLD ENCODING".
  Correction; class (i) (86 min to ~20 min).
- e35. L3337-3339 "F < q is the onset condition": "WRONG NAMING - by onset_gate it is precisely the
  NO-PADDING regime". Correction; class (ii) (`onset_gate`).
- e36. L3340-3342 primorial-scale unwind always yields twins: "REFUTED - nudge home 595 of the {5,7,11,13}
  machine is (3569,3571) with 3569 = 43*83." Class (i).
- e37. L3343-3346 tooth patterns (a) alternation, (b) differences 3,5,7,9,11,13: "BOTH BREAK - at 23->29 and
  31->37 (prime gaps of 6)". Class (i).
- e38. L3347-3350 extending a joint umbrella rightward: "BUG ... one false twin per large window." Correction;
  class (i).
- e39. L3352-3354 mex law: "held to y = 37, FAILED at 41 (gave 20 against the truth 87)." Class (i).
- e40. L3355-3357 "uniform adjacency is the only failure mode": "REFUTED - `{5,7,11}` has 56 failures of
  which 55 are NOT uniformly adjacent". Class (i).
- e41. L3358-3361 gear-3 lemma: "REFUTED by `{3,5,7,11,13,17}` with separations `(1,3,3,3,3,3)` at L = 6:
  `N(6) = 148485 > 147584.435`". Class (i).
- e42. L3362-3363 monotonicity of the margin: "FALSE - `R_1` peaks at 1.705697 near q = 83 then falls to
  1.679767." Class (i).
- e43. L3364-3365 the collapsing margin: "a NORMALISATION ARTEFACT - the exact integer differences were
  GROWING (51555900 at y=19, 350759640 at y=23)." Class (i).
- e44. L3366-3367 log-concavity of N: "FALSE, fails at L = 3"; tail-fraction bounds "too crude from L = 6".
  Class (i).
- e45. L3368-3369 universal hazard bound: "TRUE but CIRCULAR - it presupposes F_h". Class (ii) (argument).
- e46. L3370-3374 finite-automaton / transfer-matrix route over the gap word: "closed for two independent
  reasons - the antidictionary is infinite, and recovering the counts needs the automaton WEIGHTED by the
  CRT measure, whose weights are the counts themselves"; measured "letter 1 at 0.127 in the pattern against
  0.044 in the automaton". Class (ii) with an instance (i).
- e47. L3375-3377 per-gear conditional marginals fall under conditioning: "FALSE and badly - they RISE, by up
  to 63% above `2/q`, failing at 36 of 53 values of L at y = 17." Class (i).
- e48. L3378-3379 weak negative association: "fails narrowly - once at y = 17 (L = 2, short by 2.6%), twice
  each at y = 11 and 13." Class (i).
- e49. L3380-3381 `3q` / `6q^2` reading of the tight block starts: "at y = 71 the predicted 51 and 57 rank
  19th and 21st of 21 (the LOOSEST)." Class (i).
- e50. L3382-3384 "F2 is attained at a maximal gap, and F2 - F is bounded": "BOTH FALSE". Class (i).
- e51. L3385-3386 arguments from "gaps are multiples of 3 and at least 3": "`{3,3,15}` satisfies both and
  violates the claim." Class (i).
- e52. L3387-3388 sub-multiplicativity: "FALSE - `{3,5,7}` at a = b = 6 gives `N(12)*P = 630 > N(6)^2 =
  576`." Class (i).
- e53. L3389-3391 size-only induction on the gear count: "the hypothesis is false - if S lies inside two
  residue classes mod `q_n` the last gear covers it alone". Class (ii) (argument).
- e54. L3392-3394 "the per-J recipe does not scale": "ITSELF REFUTED - 2548 contributing terms at L = 39
  against a predicted `5.5e11`. \"A scaling judgement made without building the thing cost a working route
  for most of the programme.\"" The original closing was class (iv); its reversal is class (i).
- e55. L3395-3397 `min_L h(L) = h(1)` as target: "SUPERSEDED - the adjacent-frame `L = 1` is a grid artefact
  with no column-frame counterpart". Class (iii) ("grid artefact").
- e56. L3398-3399 "kappa settles near 0.68": "SUPERSEDED - it is drifting down to the exactly computable
  `kappa(2) -> 2 - (11/3)C = 0.54477`." Class (ii).
- e57. L3400-3403 pathways 7.2 and 7.3 held together: "THEY CONTRADICT ... AT MOST ONE OF THE TWO IS TRUE".
  Class (ii) (argument).
- e58. L3404 per-step multiplicative bound: "FALSE at 6 of 12 steps." Class (i).
- e59. L3405-3407 double-onset route: "310 of 442 real windows have a twin-free onset prefix". Class (i).
- e60. L3408-3410 deep spectrum flatness: "FALSE at 29->31 (`F_5 - F = 42` against q' = 31); later re-read
  as \"a refutation of the WRONG DEPTH\" and repaired by the suppression law." Class (i), then repaired.
- e61. L3411-3413 round-18's two-part target: "SUBSUMED". Superseded; nearest class (ii).
- e62. L3414-3415 round-19's named target: "OVER-SPECIFIED - independence alone clears every constrained
  case by 170x to 201,381x." Class (i).
- e63. L3416-3417 exposure bound on `p_j` without `1/rho`: "Corrected, it does not." Correction; no instance
  quoted. Nearest class (ii).
- e64. L3418-3421 merge algorithms: literal-only "undershoot 71 vs `>= 88` at 31->37"; fully permissive
  "overshoot 45 vs 43 at 23->29 on the illegal word (10,10)". Class (i).
- e65. L3422-3424 "longer literal words become profitable as lambda grows": "at best half the story - the
  crossover is a PADDING ONSET (the best literal configuration reaches only 71)." Class (i).
- e66. L3425-3427 asymptotic safety argument for lemma 2: "WITHDRAWN - it used the cap-6 theorem, which is
  stated for LITERAL chains". Class (ii).
- e67. L3428-3431 "1 of 4 k=4 fuel sites is phase-aligned" and "site 858111062 is sterile forever": "BOTH
  WRONG, a one-window artefact ... all four fire (j = 12, 30, 0, 18)"; "alignment is a DENSITY factor,
  never a count factor." Class (i).
- e68. L3432-3433 "fuel k_max and the record are decoupled": "WITHDRAWN, same one-window artefact." Class
  (i) by reference to e67.
- e69. L3434-3435 round-14 padding lemma as a general ceiling: "EXPIRES exactly at 37->41". Class (i).
- e70. L3436-3437 round-16's "the ceiling stands on structure": "TOO STRONG - the SHAPE law is permanent but
  the COUNT p is not". No instance quoted here. Nearest class (ii).
- e71. L3438-3440 `p <= 2`: "NOT provable from the AP lemma - the (0,1) and (1,0) triples survive and are
  corridor-feasible first at q' = 43". Class (ii).
- e72. L3441-3444 `supply^2/gaps ~ 5` estimate: "RETRACTED by its own author when `hist_37[41]` gave supply
  ~6.08e4 not ~1e6". Class (i).
- e72b. L3445-3446 sufficiency of the padding onset rule: "FALSE - machine 29 has `F = 43 >= 41` yet
  `supply(29,41) = 0` exactly." Class (i).
- e72c. L3447-3450 `k_max <= 3` everywhere: "CORRECTED - it held only through 23->29; `k_max = 4` at 29->31
  and 31->37"; the k=4 absence at 37->41 "SELF-DEMOTED as evidence". Class (i).
- e72d. L3451-3452 smooth `e^-(q'/lambda)` model: "REFUTED - measured 2.27e-4, 7.54e-7, 9.73e-6, 4.23e-6 is
  erratic and non-monotone". Class (i).
- e73. L3453-3454 "L* = 13 is a wall": "REFUTED - `L = 14` found at `k = 46,133,660,494`,
  Poisson-consistent with the constellation model, no deficit against Hardy-Littlewood." Class (i), with
  outside names attached.
- e74. L3455-3458 thinnest layer bands at twin endpoints as a machine obstruction: "EXACT BUT TRIVIAL (`T =
  g(2p+g)/6`), and the \"hostile thin band\" reading is a DENSITY ARTEFACT". Class (iv) with the label
  "trivial". (The same event is flagged at L3547-3548 as "uninterrogated as a mechanism".)
- e75. L3459-3461 "the open part of (D) is four addresses": "SUPERSEDED within the same round". Nearest
  class (ii).
- e76. L3462-3463 tier B (modulus lifting): "ZERO new exclusions at all 16 word-step pairs". Class (i).
- e77. L3464-3465 both-flanks-maximal exclusion: "correct but OFF-TARGET - the binding flank pairs are
  mid-size." Class (i), no numbers quoted.
- e78. L3466-3468 `FS <= F`: "REFUTED outright by the literal steps (`FS/F = 1.12` at 29->31, 1.09F at
  13->17)". Class (i).
- e79. L3469-3471 "cap <= 6 for ALL (t,s) residue pairs mod 35": "FALSE - over all 1225 pairs the spectrum
  is {2,3,4,5,6,8,10,140}". Class (i).
- e80. L3472-3474 gear 3 as a run-breaker in the cap walk: "WRONG - gear 3 FILTERS the candidate list";
  "the wrong model gives caps 2/4 instead of 6/10/12." Correction; class (i).
- e81. L3475-3477 F2 encoding over ALL window starts: "a REAL ERROR caught by the kernel (`decide` reported
  the proposition false; Python confirmed 1296 counterexamples)." Correction; class (i).
- e82. L3478-3479 "Tier C caps at machine 19": "an ARTEFACT OF THE OLD ENCODING" (second entry for e34).
  Correction; class (i).
- e83. L3480-3482 "Tooth alternation FAILS for `3 | e`" (W3): "the OBSERVATION was real but the law it was
  tested against was the pre-padding one". Correction; nearest class (ii).
- e84. L3483-3485 "compatible-word set is not a function of `q' mod 105`": "own bug ... corrected, zero
  mismatches." Correction; class (i).
- e85. L3486-3487 the "frame conflict": "NOT A CONFLICT - q' in COLUMN units, 3q' halved, 6q' in members."
  Correction; class (ii).
- e86. L3488-3489 "26,366" as a count of padded links: "it is the SUPPLY ... about 1,400 of them."
  Correction; class (i).
- e87. L3490-3492 flag that `gcd(e,105) = 15` and 105 are "exactly where a budget could fail": "the
  computation says the OPPOSITE ... (max 0.632 and 0.483 against 1.235 for twins). DENSITY WINS." Class (i),
  closing words "DENSITY WINS".
- e88. L3493-3495 harvester's prediction on Ziller-Morack Conjecture 6 at y = 17: "REFUTED by its own
  computation in the same round (`h_2(17) = 192`, holds with 29.4% margin)." Class (i).
- e89. L3496-3497 mirror-canonical `o5` halving: "UNSOUND combined with left-tautness". Class (ii).
- e90. L3498-3500 `A(G)` mod-35 endpoint refinement: "deliberately NOT used - it conditions on the gap
  length G and is valid only at the maximum, not per-L." Class (ii).
- e91. L3501-3503 reflection symmetry in centred coordinates: "\"The mirror of the survivor set is the
  survivor set, and the symmetry constrains nothing about position. Closed.\"" Statement, no instance.
  Nearest class (iii).
- e92. L3504-3505 `q = 3` pinning as a descent: "pinning needs `q - 2 = 1`, which happens only at gear 3.
  Recorded as a closed lead." Class (ii).
- e93. L3506-3507 two-scale bound: "the rigorous version's side condition `u < 1/(2 F(2,z))` fails at every
  step and worsens with z." Class (i).
- e94. L3508-3509 single-to-twin transfer: "`F2/F1` climbs 3.00 to 5.61 with no ceiling." Class (i).
- e95. L3510-3512 multiplicity / `omega` extension as the parity input: "\"the extension exists, and provably
  does not help\" - `lambda(m)` is not a function of `m mod P(y)` for any y." Class (ii); the line is named
  with the outside word "parity".
- e96. L3513-3515 low-order spectral truncation: "the spectrum contains no compression of the localisation
  information." Statement, no instance. Nearest class (iii).
- e97. L3516-3520 three coding errors (rotation floor, spectral CRT component, inverse branch swap).
  Corrections; class (i) ("the ceiling emitted `1000000001` as a twin"; "reports a false twin at `k =
  10^12`").
- e98. L3521-3524 `L=6` inclusion-exclusion pruning rule: "a BUG ... negative gap counts (-4 at L = 21)".
  Correction; class (i).
- e99. L3525-3526 `psi` factoriser bug. Correction; class (i).
- e100. L3527-3528 "`C <= 1.10`": "refuted by filling in y = 37, where C = 1.354." Class (i).
- e101. L3529-3530 flank alphabet `{1..5}`: "SCOPED DOWN to a first-flank fact only - the max flank part
  grows 7 -> 13 with y." Class (i).
- e102. L3531-3533 "No smooth law, only the histogram": "\"is not right\" - there is a law, multiplicative
  and arithmetic, with a three-line closed form, accounting for about a quarter of what was called noise."
  A closing that was reversed; the original closing was a label ("no smooth law"), class (iii).
- e103. L3534-3536 near-top word-shape families stabilising across machines: "NEGATIVE - cross-machine
  full-shape recurrence is ZERO at all five machines". Class (i).

From "EARLY IDEAS NEVER FOLLOWED UP" and "ABSENCES" (L3538-3687), items that carry a closing:

- e104. L3546-3549 layer-band descent: "\"STOPPED\" after one page, per caution, at limit event T1 (a prime
  in every band, Legendre class)." Class (iii).
- e105. L3559-3561 half-winding: "the mismatch under attack is e^y against y^2, so the factor 2 is
  CONCEPTUAL rather than asymptotic". Class (iv).
- e106. L3604-3606 double-padding hunt: "plausibly COMPUTATIONALLY OUT OF RANGE rather than merely
  unobserved". Class (iv).
- e107. L3607-3610 formalising the spectrum `F_j`: "assessed, deliberately not built - formalising `F_j`
  would formalise a route already known not to close (D)". Nearest class (iii).
- e108. L3616-3617 tier B (mod 385) for the 19->23 gap: "dropped mid-round by the coordinator; nothing had
  been started." Class (v).
- e109. L3618-3619 the `h(2) >= d` product inequality: "offered as the standing \"alternative\" next target
  in formalist rounds 1 through 7 and never taken." Class (v).
- e110. L3649-3652 cofactor reindexing, exposure-window tables, phase, frequency-space localisation, the
  gcd/order/unit-group validators, forbidden configurations as an automaton route: "each recorded as CLOSED
  as a route while its objects were kept". No reasons given at this place. Class (v) as written here.
- e111. L3653-3655 negative association / Harris / FKG: "\"the wrong tools; the escape indicators for one
  prime come from a CYCLIC SHIFT of a fixed pattern, and cyclic-shift families are not negatively associated
  in general.\"" Class (ii) (argument), outside names attached.
- e112. L3656-3658 generalising the machine further: "abandoned after three failures - \"there is no
  separation-independent generalisation ...\"" Class (i) (the three failures are e40, e41 and L2880-2881).
- e113. L3662-3664 extending the exact record table beyond y = 47: "\"further grinding of this kind has low
  value ... going further needs a better algorithm than pruned depth-first search, not more patience.\""
  Class (iv).
- e114. L3665-3667 exponential-witness construction claim: "an attempt in raw `Nat.mod` arithmetic did not
  go through and was REMOVED from proofs/BlockedSlots.lean". Class (v) for the mathematics (the reason given
  is about the encoding).
- e115. L3674-3675 transfer-matrix route "recorded as REFUTED in both its forms (infinite antidictionary;
  and letter statistics count which words CAN occur, y-independent, while the counts scale with P)". Class
  (ii) (same line as e46).

## f. LOOSE ENDS

Open items inside the law entries:

- f1. L2880-2881: "the correlation statement it needs is unproved, and the sub-problem's own bound genuinely
  FAILS for some induced separations."
- f2. L3161: the covering-count bound is "CONJECTURED"; L3168-3170: "The bound needed is far weaker than the
  one conjectured: only `rho <= exp(-2 log P / y^2)`".
- f3. L3185: "`y = 53` is out of reach this way".
- f4. L3208, L3210-3211: "step 1 open"; "its supremum is not established".
- f5. L3123-3125: fragile columns "measured (one window at one scale)"; "one window."
- f6. L3282: "the sideways bound is the open problem."
- f7. L3052-3053: the bounded-depth result "does NOT rule out a rule that consumes the gear set all the way to
  `sqrt(6k)`, or one expressed directly in k."
- f8. L3033-3034: "Any route to a closed form has to supply a forcing mechanism that is not divisibility by
  a product."

The section "EARLY IDEAS NEVER FOLLOWED UP" (L3538-3667), each item as written:

- f9. L3540-3542 CORR formula-isation to distinct-double counts in closed form: "DEFERRED".
- f10. L3543-3545 and L3620-3621 quantitative half of the g=2 uniqueness theorem (depth ~P/(6g), mod-6
  alignment rate): "PRICED, NOT FORMALISED".
- f11. L3546-3549 layer-band descent: "Flagged as an UNEXAMINED MACHINE EVENT: the thinnest bands sit
  exactly at twin endpoints, \"so far treated only as an obstacle; uninterrogated as a mechanism\"."
- f12. L3550-3553 interior-condition factorisation for the exposed-set autocorrelation: "the interior
  condition is a DISJUNCTION and does not [factorise]."
- f13. L3554-3555 coverability spectrum COV(M): "not built inside rounds 1-19."
- f14. L3556-3558 the frequency-space / phase look: "ABANDONED EARLY"; the round-20 human directive asks for
  re-entry (see d1).
- f15. L3562-3565 THE RENEWAL FACTOR: "That single factor is the ENTIRE remaining gap between the rigorous
  exposure bound and sufficiency. I did not build it this round." "Still open at the end of the archive."
- f16. L3566-3567 anti-correlation law as a formula for `p_j`: "Not built this round because it needs a
  joint gap-pair census at separations 1..5 over whole periods."
- f17. L3568-3570 `c_q(g1, g2)` and the autocorrelation at the padded lag: picked up - "both were built in
  round 20 as the n-point form and the `3q' +- 1` padded-lag law."
- f18. L3571-3573 full gap correlation function: "\"Bigger build, and where the complexity actually lives\",
  explicitly not built."
- f19. L3574-3575 extending the AP lemma to gear 7 ("do SIX openings in q'-AP become forbidden?"): "no round
  in the archive reports it."
- f20. L3576-3578 31->37 site-residue histogram over the full 3.34e10 period: "no result reported later."
- f21. L3579-3581 medium-medium adjacency question for alpha1: "never reported as closed anywhere."
- f22. L3582-3583 Jacobsthal push "does the 32-corridor survive gears <= 100": "the log only ever records
  the check through gear 23."
- f23. L3584-3585 mod-5005 / uniformity-in-y extension of the adjacency certificate: "uniformity-in-y still
  open".
- f24. L3586-3587 uniformity of the near-top word grammar: "\"the one open piece\" of machine-independent
  alpha1; never closed."
- f25. L3588-3589 the 37->41 and 41->43 next-step tests: "priced but not run".
- f26. L3590-3592 falsification criteria (a)-(e) for the k_max census: "filed, not resolved."
- f27. L3593-3594 the `k_win >= 4` hunt at machines 31, 37, 41: "running at filing, outcome not on record."
- f28. L3595-3597 pre-registered predictions for 31->37, 37->41, 41->43: "filed as tests, outcome not on
  record in the archive."
- f29. L3598-3599 L=15 saturated-run hunt: "never landed within the archive; last status 69.5%".
- f30. L3600-3601 closed form for the multiplicity growth `S_pair/n2`: "(candidate: second moment of
  active-pair density)\"; never returned to."
- f31. L3602-3603 mechanism behind the residue law of the gap histogram: "Unexplained."
- f32. L3604-3606 double-padding hunt: "a case where only a structural argument can decide."
- f33. L3607-3610 formalising `F_j`: the reusable piece named - "replacing the literal 2 in
  `Machine17.pair25T` by j gives exactly `F_j(M) <= B`".
- f34. L3611-3613 the `n > 3` gear inclusion-exclusion: "deferred until the team needs it".
- f35. L3614-3615 the (A) word-list ENUMERATION as a kernel object: "\"currently computed, not checked\" -
  proposed as the next target and not executed within the archive."
- f36. L3616-3617 tier B (mod 385) for the 19->23 gap that tier A leaves open: "dropped".
- f37. L3618-3619 the `h(2) >= d` product inequality: "never taken."
- f38. L3622-3623 late steps of the per-gap budget audit: "NOT VERIFIED (stated plainly): steps beyond
  23->29 for any d ... Also unchecked: gcd classes 7, 21, 35 (d = 14, 42, 70)."
- f39. L3624-3626 the y = 19 decision for Conjecture 6: "UNDECIDED ... a sharper attack would enumerate
  candidate delta-profiles directly by CRT - well within reach for a future round."
- f40. L3627-3629 F(2,53) / F(2,59): "the decisive measurement, named as outstanding and never completed -
  standing at `>= 416` (review), `>= 420` (synthesis), `>= 426` (pruned run). Every strategic choice in the
  growth-law question depends on it."
- f41. L3630-3632 multiplicative accounting `F(M+q)/F(M)`: "NEVER TRIED in the corpus"; picked up - "opened
  in round 8 as the tolerance route."
- f42. L3633-3636 reflection pairing and window-and-divisor lockstep ("if the bias has a fixed sign, the
  growth form closes"): "two routes named \"worth trying next\" ... never returned to under those names."
- f43. L3637-3639 the self-reference question: "whether the self-blocked set at a level - which is PRECISELY
  the previous level's twins - CONSTRAINS that level's opening set, rather than merely being subtracted from
  it."
- f44. L3640-3641 the sweep's efficiency fix (a queue keyed on when each gear next shuts): "stated, not
  built."
- f45. L3642-3645 the easier sibling (one forbidden residue per coordinate, Jacobsthal's function): "No
  closed form is known for that either."
- f46. L3646-3648 "Identifying a factor-restriction mechanism that is neither order-type nor congruence-type
  - or showing the two types are exhaustive: the concrete open problem the constructor line left behind."
- f47. L3659-3661 `add_gear` iterating on its own: "it does not yet iterate, because computing F two gears
  ahead needs the new gap WORD rather than its maximum".
- f48. L3665-3667 exponential-witness construction claim: "stated but not machine-checked. It wants `ZMod q`
  as a field".

From "ABSENCES WORTH REPORTING":

- f49. L3671-3677: "NO MATRIX OR TRANSFER-MATRIX FORMULATION of the machine exists anywhere in the archive or
  the early design docs."
- f50. L3678-3680: "NO GEAR-ORDER SORTING RULE exists."

## g. CONSTRUCTION ARGUMENTS

- g1. L2833-2836: adjacent positions forbid three offsets, and "at `q = 3` that factor is `1 - 3/3 = 0`
  EXACTLY. THE POSITIVE CORRELATION IS ANNIHILATED BY THE 6-CYCLE ITSELF". Stopped at L2841: "it controls
  the bound at L = 2 exactly, not at every L".
- g2. L2846-2849: "given position 0 blocked by q, position 1 comes free whenever that gear's domino points
  right ... NO LATER POSITION CAN SHARE A DOMINO WITH POSITION 0, so no later step is cheap in the same
  way." Stopped at L2854-2855: "\"The statement is true jointly and false per gear\"".
- g3. L2858-2862: "WHEN q DIVIDES i THE SPREAD IS EXACTLY 0, so all q offsets are perfectly
  interchangeable"; "no offset of any gear is materially more useful than another, so conditioning cannot
  concentrate." Stopped at L2866-2867: "\"usefulness is not the only thing conditioning responds to: WHERE
  an offset blocks matters as well as how much.\""
- g4. L2870-2876: smallest-gear-first splitting, "each level consumes a gear and shortens the interval", so
  "the entire bound follows from one correlation statement". Stopped at L2880-2881: "the correlation
  statement it needs is unproved, and the sub-problem's own bound genuinely FAILS for some induced
  separations."
- g5. L2884-2888: gear q becomes adjacent at level `q_1` iff `q | 3 q_1 - 1`, "At most `omega(3q_1-1) <=
  log_2(3q_1)` of them." Stopped at L2893-2894: the conclusion "uniform adjacency never occurs, therefore
  failure is impossible" "was refuted."
- g6. L2914-2915: "The gear-5 law forbids three consecutive open columns, so in column space THE OPENING SET
  IS EXACTLY A DISJOINT UNION OF ISOLATED POINTS AND DOMINOES". Stopped at L2925: "local only - it says
  nothing about spacing BETWEEN the objects".
- g7. L2932-2935: "by CRT every relative phase of the other gears occurs somewhere in the period, so there
  is a position at which none of their teeth falls inside the smallest gear's long arc, leaving it fully
  open. Adding gears cannot shorten it because it cannot remove that position." Stopped at L2942-2943:
  "\"What it withholds is LOCATION. The law says SOMEWHERE IN THE PERIOD, and the period is the primorial
  while the validity window is the first `y^2/6` columns.\""
- g8. L2949-2953: "Because `gcd(P,q) = 1`, gear q's tooth visits all q residues in exactly q turns of the
  sub-machine"; "no class can ever be closed out - every gear is at least 5, so `q - 2 >= 3 > 0`." Stopped
  at L2957: "gives the surviving turns of ONE added gear, not the joint answer over all gears."
- g9. L3023-3028: "certifying column k requires every gear to `sqrt(6k+1)` to be forced open ... while each
  fixed channel supplies only `omega(6k+c)`"; "a single channel covering many gears needs `M | 6k+c`, so it
  protects at most `log_5(6k+c)` gears". Stopped at L3033-3034: "\"Any route to a closed form has to supply
  a forcing mechanism that is not divisibility by a product.\""
- g10. L3039-3041: "every `k1 + mP` has THE SAME RESIDUE AT EVERY GEAR AT MOST z, for every m, while not all
  are twin columns. Hence the state of the gears up to z does not determine whether a column is a twin."
  Stopped at L3052-3053: "It does NOT rule out a rule that consumes the gear set all the way to `sqrt(6k)`,
  or one expressed directly in k."
- g11. L3063-3064: the L1 norm factorises and grows about 2.06 per gear, so "NO BEAT CAN BE DROPPED. Exact
  evaluation organised by beat order IS inclusion-exclusion over gear subsets, costing `2^n` terms."
  Stopped at L3070-3071.
- g12. L3077-3081: "on the hyperbolic block where `c = floor(6m/q)` is constant the phase is LINEAR in the
  gear ..., but gears satisfy `q <= sqrt(6m)`, forcing `c >= sqrt(6m)` and block length `< 1`". Stopped at
  L3086-3088: the cofactor side "IS that gear's arithmetic progression of multiples, restated".
- g13. L3092-3096: "A gear can only matter over the next W columns if its current opening ENDS inside the
  window"; "A large gear's open run is about `2q/3`, vastly longer than any window of interest, so it can
  only constrain when we happen to sit within W of one of its two teeth." Stopped at L3102: "knowing WHICH
  gears bite requires factoring the window numbers."
- g14. L3105-3108: in the window "every opening-ending has cofactor at least the gear"; "it is exactly the
  region in which the gear set does no redundant work." Stopped at L3112-3113: "it is NOT a statement about
  overlap".
- g15. L3128-3131: `f(L) >= L` is necessary for coverability, so any single L with `f(L) < L` certifies.
  Stopped at L3133 ("vacuous from y=37") and L3136-3137.
- g16. L3146-3148: a counting bound needs `mult` to exceed `2 sum 1/q ~ 2 log log y`, "while measured `mult ~
  2`". Stopped at L3151-3152: "\"the capacity bound is close to achievable and its failure is not slack\"".
- g17. L3165-3168: the covering-count bound "FAILS for gear sets omitting 3, and the mechanism is the
  adjacency annihilation at `q = 3`. \"Any proof must use the `q=3` adjacency annihilation rather than a
  generic correlation inequality - precisely because it is false without 3\", and must use the SEPARATIONS".
  Stopped there (status CONJECTURED, L3161).
- g18. L3230-3235: "Covering `[0,L)` leaves gear 3 free to choose its offset, so gears `>= 5` must cover one
  whole class mod 3 ... In the HOLE problem gear 3 must AVOID the hole h, which leaves it exactly one
  admissible offset out of 3 ... SO THE HOLE BUYS EXACTLY ONE POSITION of slack". Stopped at L3241: "\"It
  is not an argument for boundedness".
- g19. L3258-3263: candidates outnumber the maximum possible strikes, "so a twin pair MUST exist in `(y,
  T]`". Stopped at L3261-3263: "The mechanism dies exactly when the sixth odd gear becomes root-active ...
  past 88 it never succeeds again, because 11 becomes root-active once the window reaches 121 and no window
  can stay above y while below 121."
- g20. L3272-3275: "the turn law kills exactly 2 of them; `q-2` survive ... The tree is NEVER EXTINCT
  (`prod(q-2) >= 1`)." Stopped at L3274-3275: "following open branches controls OPENNESS, NOT POSITION", and
  L3278-3279: "bounding the SIDEWAYS DISTANCE ... is Reduction A itself."
- g21. L3285-3286: "EVERY INTEGER IS EVENTUALLY BLOCKED BY ITSELF (at level `y >= m` the gear `q = m`
  divides m), so no integer is admissible at all levels." Stopped there.
- g22. L3293-3294: "Both guaranteed wasted kills land on already-decided columns (self-block column, product
  column), so ZERO new openings." Stopped there.
- g23. L3308-3310: "a gear's square is its first root kill (q^2 < q*r), met before any coprime." Stopped
  there.
- g24. L3353-3354: "any rule carrying a bounded number of teeth per gear must under-block." Stopped there
  (mex law failed at 41).
- g25. L3389-3391: "if S lies inside two residue classes mod `q_n` the last gear covers it alone; the
  induction must be SPREAD-AWARE." Stopped there.
- g26. L3429-3431: "every fuel site fires exactly once per new-machine period ... alignment is a DENSITY
  factor, never a count factor." Stopped there.
- g27. L3472-3473: "gear 3 FILTERS the candidate list (a 3-inadmissible kill is skipped and the run
  continues)". Stopped there.
- g28. L3504-3505: "pinning needs `q - 2 = 1`, which happens only at gear 3." Stopped there ("closed lead").
- g29. L3550-3552: "endpoint exposure is a conjunction so it factorises by CRT; the interior condition is a
  DISJUNCTION and does not." Stopped there ("WHY IT STOPPED THERE").
- g30. L3653-3655: "the escape indicators for one prime come from a CYCLIC SHIFT of a fixed pattern, and
  cyclic-shift families are not negatively associated in general." Stopped there.

---

# Document 2: research/alignment/harvest_lanes.md, lines 1-1542 (whole file)

Title (L1): "Alignment of openings — everything on record". Header (L3-7): "READER harvest, 2026-09-04.
Sources read in full: `docs/proof-search/anchor-235.md`, `constructor.md`, `mechanic.md`, `lateral.md`,
`formalist.md`, `harvester.md`, `lp-duality.md`, `human.md`, and the header comments of `proofs/*.lean`.
Nothing here is new; nothing is rederived." Sections A-K of law entries (L25-1340), "REFUTED ALIGNMENT
CLAIMS" (L1344-1467), "GAPS THE RECORD ITSELF NAMES" (L1471-1542).

## a. OBJECTS

- a1. Machine and column (L9-10): "The machine `{5..y}` has one gear per prime; gears 2 and 3 are built into
  the columns (column `k` = the pair `6k-1, 6k+1`)."
- a2. Openings (L10-12): "A gear's OPENINGS are the `g-2` columns of every `g` it does not strike. The
  machine's openings are the columns every gear leaves open: `prod (g-2)` per period `P = prod g`."
- a3. Window and section (L12-14): "The WINDOW is the certified range (columns with `6k+1 < q'^2`); the
  SECTION is its new part `p^2 < 6k+1 < q'^2`."
- a4. Stretch and record (L14-15): "A STRETCH is a run of consecutive columns. The RECORD `F(M)` is the
  longest stretch with no opening, max-gap convention."
- a5. Gap, `F_j(M)`, `F_bc` (L17-21): "\"gap\" means the distance between two consecutive openings, i.e. the
  blocked stretch plus one"; "`F_j(M)` = max sum of `j` consecutive gaps"; "a BLOCKED-COUNT convention `F_bc
  = F - 1`".
- a6. Teeth and literal letters (L28-33): "gear `q` strikes column `k` iff `k = +u_q` or `k = -u_q (mod q)`,
  with `u_q = 6^{-1} mod q = round(q/6)`"; "the two literal letters `a = 2u'`, `b = q' - 2u'` of every merge
  word; `s_min(q') = min(a,b) = a`."
- a7. Anchor 30 and the run of `30q` (L42-47): "anchor 30 (6 anchor-open numbers per cycle: `1,11,13,17,19,29
  mod 30`)"; a gear "hits each twin-slot type (`11|13`, `17|19`, `29|31`) exactly twice per run".
- a8. Anchor-open columns (L59-60): "the slots `k mod 5 in {0,2,3}`".
- a9. Corridor / exposed set E and carrier (L68-71): "`E = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33}`"; "a
  stretch of openings with gaps `g_1..g_l` can sit only at base residues whose partial sums all stay in `E`
  (`carrier`)."
- a10. Both-composite classes and the 32-cap (L93-96).
- a11. Kernel window (L108-110): "`k in (q/6, W]`, `W = (q'^2 - 1)/6`, and it is the OPENING STRETCH of the
  machine's periodic pattern".
- a12. Wrap gap and first gap `d_0` (L126-128).
- a13. Antipodal columns (L136): "the columns `(P +- 1)/2`".
- a14. `W_1(g)` and the mirror (L147-148): "the mirror `k -> -k` fixes only column 0"; "`W_1(g)` (the number
  of gaps of length `g` per period)".
- a15. Self-mirror window (L163-166): "a depth-`j` window of openings is self-mirror iff it is centred on a
  mirror centre - on column 0 for even `j`, on the antipode for odd `j`".
- a16. `FREE_q(X)` (L229-231): "`FREE_q(X) = Z_q \ ((X mod q) u ((X - s_q) mod q))`".
- a17. The walk (L245-246): "every point of the underlying WALK - the deleted interiors included - is an
  opening of `M`".
- a18. Merged window (L261-263): "a run of `j` consecutive old gaps whose `j-1` interior openings are all
  struck by one phase of `q'`."
- a19. `V` and the legal alphabet (L276-278): "`V = {0, +-2u' mod q'}`"; "`Lambda(M) = {v <= F(M) : v = 0 or
  +-2u' mod q'}` (about `3F/q'` letters)."
- a20. Padded and literal letters, T3 grammar (L285-289): "padded letters (`0 mod q'`) being transparent";
  "`pad` keeps the tooth, `up` needs `-` and moves to `+`, `down` the reverse."
- a21. `Q*_J` (L308-309): "the maximal span of a `J`-gap window of `M` whose `J-2` middles form a legal kill
  word"; "`J* = k_win + 1`" (L316).
- a22. `L(M)`, `J_max`, `A_kill` (L326-329): "`L(M)` the length of the longest REALISED legal word"; "`J_max(M)
  = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`."
- a23. Flank envelope `Phi_J` (L356-358).
- a24. Dictionary `D_m(M)` (L410-411): "a realised `m`-tuple of consecutive gaps".
- a25. Copies and the two-class set (L423-424): "copy `i` deletes the openings whose class lies in the
  two-class set at phase `r_i = i P_M mod q'`."
- a26. Fuel site and firing residue (L442-446).
- a27. Padded link and supply (L454-458): "a padded link's interior gap is a positive multiple of `q'` and is
  one of `M`'s own gaps"; "`supply(M,q') = hist_M[q']` is ONE LOOKUP."
- a28. Literal cap `capC` / litcap (L469-472).
- a29. `X_A`, `X_B`, `L_bare`, `PSORD`, set `S` (L484-489): "`S = {c : PSORD(c) <= 2}` has 28 classes
  (density 7/12)."
- a30. `A_relax` (L501-504) and `psMax` (L517-519).
- a31. `CORRCAP(q', F)` (L530-531): "the longest T3-legal word with values `<= F` whose prefix-sum walk stays
  inside `E mod 35`, computed by an automaton on `35 x 3` states."
- a32. `T` and `L_pad` (L546, L559-561): "`T = floor((G-2)/q')`"; "`L(M) = max(L_bare, L_pad)`".
- a33. `N(M)` and the history abstraction `A_m` (L572-573): "the smallest `m` at which the history
  abstraction `A_m` is acyclic".
- a34. Hit / hop (L589-590): "gear `g` hops at the lower landing `x` iff `x = +-u_g (mod g)`".
- a35. `d_g`, hop chain, chain depth `D_g` (L601-605): "the hop chain of `g` from `x` is exactly the maximal
  run of consecutive lower gaps after `x` lying in those classes."
- a36. Nested residue formula (L635-638): "`W_g(s) = W_M(s) + h1 (1 + W_M(x+1)) + h1 h2 (1 + W_M(x1+1)) +
  ...`".
- a37. Phase reduction (L651-654): "the copies realise every deletion phase exactly once".
- a38. `mg r` and `tOf r` at machine 17 (L696-698).
- a39. (D) and the tolerance route (L742-745, L1079): "If (D) holds at every rung then `F(y) <= sum_{q<=y}
  q`"; "`(D)` at `alpha = 3` follows whenever that is `<= F(M) + q'`." (D) is used, not defined, in this
  document.
- a40. Aligned column of a section (L753-754).
- a41. Layered closure (L780): "`W_g = W_{g-} + hits of g`".
- a42. Open cycle (L802-804): "a cycle `j` (three whole twin slots) is untouched by gear `q` iff `j mod q`
  avoids six residues".
- a43. Onset lag `L0(y)`, `L*`, Condition X, `n2` (L815-818); Condition X is named, not defined here.
- a44. Record decomposition: kills and tooth words (L842-847).
- a45. Record genealogy: deleted chain and ancestor (L928-930).
- a46. `W_j(g)`, `N2(g)` (L962-963) and the local factor `c_q(g)` (L976-980).
- a47. Shared-column classes / double kill (L991-995).
- a48. Twin pin (L1008-1010).
- a49. Split representative of the gap-graded split law (L1020-1024).
- a50. End zone `h_q` (L1034-1035).
- a51. `occ(w)` and `Phi(w)` (L1047-1049).
- a52. `qualmax_j` (L1077-1079).
- a53. The potential `h` with (C1)-(C3) (L1123-1126).
- a54. Survivor generator / SIGMA (L1138-1142): "`F_j(M+q') = L (x) K* (x) (SIGMA (x) K*)^(j-1) (x) R`."
- a55. Realisability CSP, open and cover halves (L1156-1161).
- a56. Killer profile `y*` (L1172-1176).
- a57. Case-split covering certificate (L1187-1191).
- a58. Lowest blocker (L1204-1207).
- a59. Mirror orbit of cases and transcription (L1216-1224); value classes under `{mirror, boundary-blocked
  translation}` (L1238-1239).
- a60. Tooth-counterfactual family `V(y)` (L1253-1256).
- a61. Predicate H1 (L1290, L1298): "\"F(M) mod q' in {0, a, b}\"".
- a62. Depth-2 slack `S_2 = F + q' - F_2` (L1481).
- a63. `Ghat(m)` (L1494-1495): "the gap-weighted opening transform `Ghat(m) = sum_o g(o) e(-mo/P)`".

## b. EXACT LAWS (with stated status)

Section A:
- b1. Tooth rule (L28-36). "kernel-checked (`TwoTeeth.kill_spacing`, `kill_spacing_min`, `kill_period`,
  `teeth_letters`, `gear_side`; `LiteralCapTable.tripled_teeth_antipode`); numerically asserted for every
  prime gear 5..199 ... and to `q = 100000`."
- b2. One gear over the 2,3,5 anchor (L42-53). "exact, script-verified for every prime `11 <= q <= 5000`".
- b3. Anchor-open columns (L59-63). "exact, definitional; kernel-adjacent through `Machine19.expT` /
  `Corridor.Exposed`."
- b4. Corridor mod 35 (L68-76). "kernel-checked (`Corridor.exposed_iff_mem`, `endpoint_law`,
  `adjacency_law`, `forbidden_pairs_count = 294`; `TierA.carrier`, `mem_carrier_of_chain`,
  `no_chain_of_carrier_empty`)."
- b5. Completeness lemma (L82-88). "proved (lateral r17)".
- b6. The 32-cap (L93-100). "kernel-checked (`Corridor.exists_class_in_run`, `both_composite_in_run`,
  `double_slot_in_run`, `prime_adjacent_run_le`, `n2_packing`)."
- b7. The window, kernel route (L106-115). "kernel-checked (`Horizon.exists_prime_factor_lt`,
  `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt`; `BlockedSlots.survivor_iff_twin`,
  `twins_infinite_iff_survivor_in_window`)."

Section B:
- b8. Column 0 and the wrap gap (L126-131). "exact, asserted at nine machines".
- b9. Antipodal columns are open (L136-142). "kernel-checked (`Mirror.antipode_open`, `antipode_exposed11`,
  `antipode_exposed29`)."
- b10. Maximal gaps occur an even number of times (L147-156). "proved + measured ...; record multiplicities
  12,20,20,4,2,4,[2],[4] at m13..m41, all even; kernel halves in `Mirror.self_mirror_unique`,
  `Mirror.even_card_involution`, `window_count_even`, `none_of_at_most_one`, instantiated at machine 11".
- b11. Self-mirror stretch located (L163-170). "proved + verified against exact `W_j` censuses at m11..m29
  for every `j <= 12`; kernel `Mirror.self_mirror_unique`."
- b12. Self-mirror window never word-legal at depth >= 3 (L177-185). "proved, gated at m11..m23 for `J =
  2..7` (185 assertions)."

Section C:
- b13. AP lemma (L195-202). "proved, scale-free (lateral r16/r17)."
- b14. Openings AP theorem (L207-212). "proved; verified m13..m29, zero violations."
- b15. Adjacent-gap exclusion law mod 5 (L217-223). "proved; cross-checked against full-period censuses
  m11..m31 (1,589 populated lag-1 cells, zero forbidden; 6.2e9 adjacent pairs at m31)."
- b16. Phase saturation (L229-238). "theorem, no solver; sound (never zeroes any of 37 words known
  realised); reproduces every structural zero on record; reverse-invariant."
- b17. Walk screen (L245-251). "exact; walk-screened == walk+emission at all six steps".

Section D:
- b18. Merge law (L261-268). "exact, verified at six steps 13->17 .. 31->37 (F = 18,25,34,43,58,88);
  kernel-checked as `MergeLaw.newgap_le`, `newgap_le_step`, `Spectrum.merged_eq`."
- b19. Residue necessity T2 (L274-280). "kernel-checked (`MergeLaw.interior_gap_mod`, `floor_of_mod`,
  `TwoTeeth.spacing_from_lo/hi`, `Machine23/29/31/37.merge_alphabet`)."
- b20. T3 alternation (L285-293). "kernel-checked (`WordLegal.Alt`, `legal_iff_noRepeat`,
  `alt_iff_prefixSum`; `AnchorChain.no_two_up`, `no_two_down`); asserted on every window of every full joint
  period at steps 11->13 .. 29->31."
- b21. Fuel-span cap T5 (L298-301). "kernel-checked (`TwoTeeth.kills_gap_ge`, `fuel_span_cap`, `fuel_le`)."
- b22. Attainment theorem / record law (L306-320): "`max(F_2(M), max_{J>=3} Q*_J(M; legal for q')) = F(M +
  q')` EXACTLY". "proved both ways (constructor R68 / R46); computed exactly at eight steps 11->13 ..
  37->41; two out-of-scan confirmations ...; the vehicle then computed `F(59) = 161` ... Verified family-wide
  at 27,570 counterfactual machines."
- b23. Word reduction R89 (L326-335). "proved; kernel-checked over an abstract machine
  (`WordLegal.word_of_window`, `window_of_word`, `qstar_iff_word`, `jmax`, `akill`), instantiated at m11 ...,
  m13, m17".
- b24. Same-tooth lemma R90 (L341-350). "kernel-checked (`WordLegal.same_tooth`, `same_tooth_window`,
  `literal_even_span` ...); checked on every realised legal word at every machine with an exact source (38
  words, 0 violations)."
- b25. Flank envelope must collapse (L356-362). "theorem from T1-T3 (R82 Theorem A); measured `Phi_J <= F_2
  - b` at every non-empty literal even-J cell, margins +5 (m19), +10 (m29), +9 (m31)."
- b26. Peel bound / free reduction (L367-375). "proved (R82 Theorem D, R78); the min-flank necessity
  asserted at all 27,570 counterfactual members."
- b27. Increment law (L381-388): "`F(M + q') - F_2(M) <= s_min(q')`". "holds at 11 of 12 corpus steps ...;
  fails at the padded 31->37 by +8. Kernel-checked at all six literal steps
  (`Increment.increment_law_literal_steps`, 1749 jobs), with LOWER halves as exhibited CRT slots."
- b28. Deletion ladder (L395-403): "`F_j(M) <= F(M + the next j-1 primes)`". "proved; asserted at all 32
  `(M,j)` pairs where both sides are known exactly, one attained with equality (`F_2(17) = 25 = F(19)`)".
- b29. Depth-0 lemma (L410-418). "proved, three lines; checked at arities 2,3,4 at all six exact pairs ...;
  the hypothesis is SHARP (first failure at `m = 6,7,8,9` for `q' = 11,13,17,19`)."
- b30. Two-class copy picture (L423-435). "proposition, three-line CRT arguments, script-verified exactly at
  m11..m23".
- b31. Firing law (L442-448). "exact, zero violations over 13,062 sites."
- b32. Onset gate for padded links (L454-460). "kernel-checked (`TierA.onset_gate`,
  `padding_at_most_one_below_onset`); sufficiency refuted by census."

Section E:
- b33. Literal cap theorem (L469-477): "LITERAL CHAINS HAVE AT MOST 6 MEMBERS, AT EVERY GEAR, FOREVER."
  "kernel-checked BOTH WAYS (`LiteralCap.literal_chain_le_six`, `cap_six_classes_sharp`;
  `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `no_cap_five`, `cap_spectrum_counts`); verified
  against every prime to 5000."
- b34. Bare-alternation admissibility lemma and the set S (L484-495). "kernel-checked (`BareAlt.no_gapWord`,
  `no_bare_run`, `no_bare_run_ge`, `bareAlt_inadmissible_iff`, `S_card = 28`, `psord_le_five`,
  `psord_ne_four`, `inadmissible_iff_capC`); instantiated at m23/m37/m41/m43".
- b35. `A_relax` / PSORD (L501-510). "kernel-checked as 48 classes mod 210
  (`AlternationOrder.ps_min_le_five`, `ps_min_five_iff`, `ps_min_four_iff`, `ps_min_counts`), with `A_relax
  <= psMin` carried as an explicit hypothesis `hred`."
- b36. `psMax = capC` (L517-523). "kernel identity at all 48 classes (`AlternationOrder.ps_max_eq_capC`)."
- b37. CORRCAP (L530-537): "Values 4, 2, 3, 5, 25, 25, 11, 5, INFINITE at 19->23 .. 53->59." "exact
  automaton computation, reproduced at all nine cells by two lanes."
- b38. Spectrum bound on L (L543-552): "`L <= 2F(M+q')/q' + 1`". "theorem given R68 and T3, unconditional;
  verified at all 12 corpus steps and at every one of 165,584 counterfactual rows, 0 violations."
- b39. `L = max(L_bare, L_pad)` (L559-566). "decomposition trivial; the `L_pad(53) = 3` entry is a
  consequence of the theorem plus a recorded `A_kill` ...; `L_pad(47) = 3` measured."
- b40. Cover-half order `N(M)` (L572-579). "exact, decided by CRT at m11..m41".

Section F:
- b41. Hit law (L589-595). "exact, holds without exception over the full period of every machine `{5..23}`;
  kernel form `AnchorChain.teeth_eq_phase`, `hop_zero`."
- b42. Chain law (L600-612). "exact over the full period of every machine `{5..23}`, no exception;
  kernel-checked in both directions and for every gear at once (`AnchorChain.chain_law`)."
- b43. Neighbour-of-a-hit law (L619-627): "`P(x+1 open | x is a g-hit) = P(open) * g/(g-2)`". "exact
  (identity plus full-period measurement); kernel-checked for every gear at once from `6u = 1` alone
  (`AnchorChain.neighbour_of_hit`)."
- b44. Nested residue formula (L635-643). "exact at every column of the full period to `{5..19}`; the
  recursion step is kernel-checked over an abstract machine (`AnchorChain.hop_iter`, `hop_one`, `hop_zero`)."
- b45. Phase reduction (L651-661). "kernel-checked machine-free (`AnchorChain.copy_phase`,
  `phase_bijective`); script-verified exact at `{5..7}` .. `{5..29}` ... and carried to `g = 31, 37, 41`
  (records 58, 88, 91, all matching)."
- b46. Record law at 31, 37, 41 (L668-679). "exact full lower period at 31 and 37; at 41 a deliberate 36.9%
  sweep whose two headline answers are still exact".
- b47. `D_g = A_kill` (L684-691). "identity, not a measurement; two vehicles built four rounds apart in two
  languages agree 7 for 7."
- b48. Phase-reduction record law in the kernel at machine 17 (L696-704): "`F(17) = 18` EXACTLY".
  "kernel-checked at BOTH ends (`AnchorRecord17.record_max`, `surv_shift`, `phase_is_machine`,
  `gap18_realized`, `F17_eq_18`; 17 per-phase `decide +kernel` in `AnchorRecord17Core`)."

Section G:
- b49. The window is the opening stretch of the periodic pattern (L715-722). "exact full-period computation".
- b50. Where the worst stretches sit (L728-735). "measured to `q = 5000`; mirror pairing exact".
- b51. Against the whole window the position drops out (L740-747). "exact arithmetic given the ladder; the
  ladder itself is (D), open." Check: "`F(2,y) <= 354 + alpha(S(y) - 328)` checked at every prime in `[53,
  10^6]`, zero failures, worst ratio 0.6557 at `y = 113`."
- b52. Section view (L753-761): "EVERY section to `q = 5000` holds an aligned column (a twin)". "exact to `q
  = 5000`".
- b53. The walk from `q^2` (L767-774). "exact ...; all landings verified twins."
- b54. Layered walk from `q^2` for every prime to 5000 (L780-787). "exact for 667 primes".
- b55. First opening past `q^2` (L793-797). "measured to `q = 5000`."
- b56. Whole anchor cycles inside sections (L802-809). "exact below `10^8` (156 such cycles, all on the rule
  and none off it)."
- b57. Onset law (L815-823): "`L0(y) <= L* = 27129` for every `y`, unconditionally (via Montgomery-Vaughan
  ...)". "unconditional theorem of the programme (R7); measurements exact."
- b58. The first double column is `k = 20` (L829-833). "exact."

Section H:
- b59. What a new gear must do to lengthen the record (L842-852). "exact at every computable rung".
- b60. Lower side of the record is forced (L859-863): "`F'(M+q') >= F_2(M)` with no computation". "exact at
  every rung `{5}+7` .. `{5..23}+29`".
- b61. Interior gaps of the record chain are minimal-stride (L868-876). "exact over the full period at all
  eight rungs".
- b62. Record gaps are isolated (L881-886). "exact over the full period at seven machines."
- b63. Record stretch ordinary at the bottom, made at the top (L893-901). "exact over the full period at
  `{5..11}` .. `{5..23}`".
- b64. Residues at the top of a record (L907-913). "exact (`record_residues.py`)."
- b65. Where the record first shows (L919-923). "exact." (three machines, L925)
- b66. Record genealogy (L928-938). "exact, computed by residue arithmetic on the column (no scan); the four
  highest record columns lifted and verified at the target machine."
- b67. What `F(M+q')` could be computed from (L945-952). "consequence of R68 plus the counted census; named,
  not built."

Section I:
- b68. Depth-sum identity (L962-969): "`sum_{j >= 1} W_j(g) = prod_q c_q(g) = N2(g)`". "proved, one line;
  integer-exact m11-29 for `g = 1..64`; kernel-checked in both halves (`DepthSum.window_depth_unique`,
  `depth_partition`, `local_factor_{5,7,11,13}`, `depth_sum_at_13`, `depth_sum_hl_form`)."
- b69. Local factor `c_q(g)` (L976-985). "proved; verified gears 5..31 all lags, 0 mismatches; 16,500
  brute-force checks for the `n`-point form ...; kernel-checked at four gears (`DepthSum.local_factor_*`)."
- b70. Slot-level sharing between two gears (L991-1000). "exact (`slot_interact.py`)".
- b71. Twin pin (L1008-1014). "exact (60/60 pairs to 2000); kernel-checked (`Polignac.twin_product_slot`,
  `Corridor.product_slotOf`, `twin_product_pin`, `twin_pin_self_block`)."
- b72. Gap-graded split law (L1020-1027): "`g = 2` is the UNIQUE gap with `b0 = 1`: its split representative
  `x = u' <= K` is IN-WINDOW at every scale unconditionally." "exact for ALL 2850 pairs `5 <= q < q' <= 400`
  and 753,378 pairs at `y = 10007`, zero failures."
- b73. End-zone alignment, a negative (L1034-1041): "EXACT SEARCH over `n in [1369, 10^7]` for all gears `37
  <= q <= sqrt(n)`: ZERO SOLUTIONS." "exact search".
- b74. Counted word census (L1047-1056). "exact full period, gated five ways".
- b75. Flank envelope depends on occurrences, not span (L1061-1066): "`maxflank(w) ~ 2.05 ln(occ(w))` (sd
  0.27), `FS_max(w) ~ 2.77 ln(occ(w))` (sd 0.24)". "measured, exact counts; the monotone-envelope reading is
  REFUTED as a law."

Section J:
- b76. Word-free (qualifying) criterion (L1077-1085). "exact; verified at all eight steps 11->13 .. 37->41
  with equality at 7 of 8; kernel-checked as `MergeLaw.newgap_le_max`, `D_of_qualmax`,
  `Spectrum.merged_le_of_qual_flat_all`, and instantiated at five hypothesis-free rungs (`Ladder.D_at_11_13
  .. Machine23.D_23_29`) plus two dictionary rungs (`Machine31.D_29_31`, `Machine37.D_31_37` under
  `Census29/31`)."
- b77. Word-legal criterion `Q*_J` (L1093-1101). "exact; two-sided anchors `88 = F(37)` at 31->37 and `58 =
  F(31)` at 29->31; the vehicle then delivered `F(59) = 161`."
- b78. Spectrum-plus-depth certificate (L1108-1114). "proved; certifies 8 of 9 steps whose spectrum is
  complete."
- b79. The potential (L1123-1132). "the certificate direction is kernel-checked (`Potential.IsPotential`,
  `chain_le_potential`, `D_of_potential`, `merged_le_of_potential`; `Potential19`, `PotentialLadder`); `(C2)`
  holds with EQUALITY in every branch at every machine and its deepest branch is always that machine's own
  `no_big_run`."
- b80. Survivor generator (L1138-1150). "proved both directions; verified exact, full period, seam-stitched
  at every scannable step ...; kernel first statement at 11->13 (`Gen11.gen_zero = 11`, `gen_one = 16`,
  `Gen11Sound.generator_sound` ...)".
- b81. Realisability CSP (L1156-1165). "exact decider (`research/crt_dict.py`), gated on 2,013 tuples of
  arity 1,2,3 at m11/13/17 against the pruned-IE counts, plus nine published anchors."
- b82. Killer profile of a word extension (L1172-1181). "exact, 0 realised and 0 undecided at the full
  machine at every machine m19..m41."
- b83. Case-split covering certificate (L1187-1197). "exact rational duals, re-checked from their own
  integers; kernel-transcribed at 19->23 (`CaseCert23`), 29->31 (`CaseCert31`), 31->37 (`CaseCert37`, 385
  cases in 35 tiers) and the three increment rungs (`IncCert23/29/31`)."
- b84. Lowest-blocker identity (L1204-1211). "kernel-checked, NO AXIOMS (`CaseSplit.lowest6`, `lowest7`,
  `CaseSplit5.lowest5`, `degpos5/6/7`)."
- b85. Mirror as a symmetry of the certificate (L1216-1227). "theorem with proof; gated at every gear of
  m11..m47 at `W = 74, 95, 104, 132` and on three non-vacuous cell families; 385/385 transcribed
  certificates re-verified from JSON alone at 31->37."
- b86. Translation transcription (L1233-1243). "theorem; gated by 484 translation transcriptions from 330 of
  385 certificates, every one re-verified from JSON."

Section K:
- b87. Tooth-counterfactual family (L1253-1261): "`F(twin)` sits at the 20.0 / 18.1 / 26.4 / 17.1
  percentile (and 11.9% at m23)". "exhaustive and exact at m11..m19; m23 exhaustive in the pinned family
  (12,960)."
- b88. Record law is family-wide (L1266-1272). "asserted at all 27,570 members", "zero exceptions".
- b89. Increment law and (D) are not generic (L1278-1284). "exhaustive at m11..m19 (and the full
  142,560-member 19->23 family)."
- b90. Residual violators are not a congruence on F(M) (L1290-1296). "exact over the pinned family at three
  steps."
- b91. L is not capped on the family by the real machine's constant (L1302-1309). "exhaustive at five steps,
  165,584 rows."
- b92. Where the teeth enter L (L1314-1322). "exact on the family; the necessity direction kernel-checked
  (`BareAlt.no_gapWord`)."
- b93. Depth-2 slack and its one family failure (L1329-1338). "exact, gated at 15,217 old machines."

## c. UNEXPLAINED REGULARITIES

- c1. L880-890, L1498-1499: record gaps have only small neighbours at seven machines; "no explanation on
  record for why a record-size gap of a CRT word has only small neighbours - this is named as \"the part
  with no teeth in it at all\"."
- c2. L1539-1542: "The residue law of the gap histogram and its machine-independent phase - the richest
  classes are `+-s` of the SMALL gears ..., and this is not the naive endpoint-survival prediction.
  UNEXPLAINED."
- c3. L728-731: "the worst runs sit DEEP in the period, in mirror pairs at positions `k` and `P - k`
  (fractions 0.3-0.7 of the period, or at the period's ends), never at the window. The run the pattern has AT
  `q^2/6` is short: at most 0.663 of the section (worst at `q = 137`) to `q = 5000`." Status "measured"; the
  mirror pairing has a mechanism, the placement away from the window has none written.
- c4. L741: "Measured `F/W = 0.25` flat from `q = 5` to 53".
- c5. L749-750: (D) "is measured true at every computable step and is not a law."
- c6. L753-758: "EVERY section to `q = 5000` holds an aligned column"; "the longest blocked run of
  anchor-open columns inside a section grows like `q^0.51` while the section grows like `2q ln q`".
- c7. L781-785: 667 layered walks from `q^2`, "EVERY landing is a twin prime pair; walk length median 19,
  maximum 265 at `q = 4637`".
- c8. L793-795: "the first twin sits a median 18 columns past `q^2`"; "the position of an open whole cycle
  inside a section is uniform (quartiles 0.24, 0.48, 0.74)."
- c9. L820-822: onset lag "max `L0 = 17` (at `y = 13`) ... the first double sits at column ~2-4 with no
  growth in `y`" against the proved bound 27129.
- c10. L385-386, L390-392: increment law "holds at 11 of 12 corpus steps"; "NOT generic - violated by 13-22%
  of the tooth-counterfactual family".
- c11. L1257-1260: "the twin machine's record is in the bottom fifth to quarter of its own family, never the
  minimum"; the three proposed mechanisms are recorded as refuted (L1448-1451).
- c12. L1281: "(D) itself fails at only 0.00-0.56% of the family."
- c13. L1305: on the family "EVERY deepest word at every step is LITERAL."
- c14. L1311: "the real machine is at or below the family median at every step."
- c15. L1331-1334: over 14,616 enumerated old machines the depth-2 half "fails at exactly ONE"; excluding
  wrap-pair members "the minimum slack is 8/6/6/5/4/9 - POSITIVE at every step."
- c16. L1177-1180: "NO extension anywhere was attributed to the open constraint of a gear above 7."
- c17. L1128, L1131-1132: the exhibited potentials' "tail depths do NOT grow with the machine (4, 3, 5, 4)";
  "`(C2)` holds with EQUALITY in every branch at every machine and its deepest branch is always that
  machine's own `no_big_run`."
- c18. L1062: "`maxflank(w) ~ 2.05 ln(occ(w))` (sd 0.27), `FS_max(w) ~ 2.77 ln(occ(w))` (sd 0.24)."
- c19. L930-932: "THE ANCESTOR IS ALMOST NEVER THE `F_J(M)` MAXIMISER (1 of 8) - it is a RUNNER-UP, by 2 to
  14 - but its LARGEST GAP is itself a merged window one level down (7 of 8), and that continues for 1-5
  generations."
- c20. L893-897: record stretches track a random stretch at the bottom layers "and the record is MADE at the
  top three or four layers"; "The three longest gaps of every machine share the same profile to within one
  survivor."
- c21. L919-921: "the records of `{5..13}` through `{5..19}` start at columns 123, 118, 111 ... right after
  `19^2` the periodic word already shows its record."
- c22. L861, L670-672: "The best one-kill run equals `F_2` at every rung."
- c23. L868-869, L872: "the interior gaps of the record chain are exactly `+-2u' mod q'`, NEVER a multiple
  of `q'`" at the eight rungs; "`F' - F_2 = 1,0,0,2,0,3,4` against `s_min = 2,4,4,6,6,8,10`".
- c24. L471, L487-488: "there is no class of cap 5"; "`PSORD` ... 4 at NONE" (kernel facts by enumeration of
  48 classes; no reason is written).
- c25. L505-506: "Adding gears 11 and 13 refutes NOTHING further (60/60 and 720/720 refinements stay at
  order 5)."
- c26. L432-433: the threshold "is SHARP - the smallest span at which two points of one window are hit in
  one copy is 4,6,6,8,10 at m11..m23, exactly the smallest realised legal letter."
- c27. L55-56: "clean ends (first and last cycle of the run untouched) hold from `q = 37` on, with listed
  exceptions at 11,13,17,19,29,31."
- c28. L102-103: "`L0 = 32` survives gears through 23".
- c29. L129, L133 against L1337: "`d_0 = 2,3,3,5,5,5,7,7,7,10` at m7..m41"; "nothing predicts it beyond the
  sieve"; the later entry says "`d_0` is a closed form on the real machine."
- c30. L561-563: "`L_pad = 0,0,0,1,1,1,2,2,2,2,3,3` at m11..m53 - it takes every value from 0 to 3 and it
  grows".
- c31. L1081: the word-free criterion holds "with equality at 7 of 8" steps.
- c32. L1378-1379: "`MF_3 mod 35`, `MF_3 mod 385` and `MF_4 mod 35` are IDENTICAL at every step".
- c33. L1446-1447: every hole lies above `0.70 F` ("the tightest is 0.7059 at m23").
- c34. L805-807: whole anchor cycles against sections to `10^8`: "1226 sections, 1088 with no open cycle,
  121 with one, 16 with two, 1 with three ... longest dry stretch 50 sections (`q = 7079..7549`)."
- c35. L1030-1031: "twin hit rate 100%, non-twin decaying to ~50.8%" (the 100% has the `b0 = 1` reason at
  L1022-1024; the 50.8% has none written).
- c36. L1316-1317: "every `L >= 3` word built from the bare letters is admissible (0 exceptions in 21,357
  rows)" (the necessity direction is kernel-checked, L1322).

## d. OWNER'S WORDS

- d1. L9-15: "VOCABULARY (the human's). The machine `{5..y}` has one gear per prime; gears 2 and 3 are built
  into the columns (column `k` = the pair `6k-1, 6k+1`). A gear's OPENINGS are the `g-2` columns of every
  `g` it does not strike. ... The WINDOW is the certified range ...; the SECTION is its new part ... A
  STRETCH is a run of consecutive columns. The RECORD `F(M)` is the longest stretch with no opening, max-gap
  convention." Follow-through as written: the document is organised in these words (L7: "WHERE and WHEN the
  openings of the gears coincide"; L17: "TRANSLATION NOTE used throughout").
- d2. L5: `human.md` is listed among the "Sources read in full". No entry in this document cites `human.md`
  in its WHERE field and no other passage is marked as the human's.
- Unattributed quoted phrases, reported as written and not assigned to the human by the text: L845 "\"Both
  sides of a stretch\" is the two-kill case"; L631-632 "\"One side of a hit is open\" is not a way to find
  openings."; L889-890 and L1498-1499 "\"the part with no teeth in it at all\""; L1452-1453 "\"The real
  machine grows, untouched happens exactly once\" - WITHDRAWN as overstepping the line of enquiry.
  anchor-235.md 10."

## e. CLOSINGS

From the law entries (LIMITS and STATUS fields):

- e1. L78-79 and L1369-1371 (corridor capping sizes): "corridors constrain WHERE, never HOW BIG (X11): every
  `(G1,G2)` pair is within L1 distance 1 of a corridor-allowed pair at any bounded modulus." Class (ii)
  (cited as constructor.md X11, formalist.md verdict 4).
- e2. L133 (wrap gap `d_0`): "nothing predicts it beyond the sieve." Class (iii).
- e3. L158-160 (mirror as a lever): "worth exactly ONE unit (a factor two) - the full symmetry group of the
  opening set inside `Z_P` is `{id, mirror} = Z/2`, proved, so no mod-4 lever exists from any symmetry."
  Class (ii).
- e4. L187-188 (self-mirror window): "no inequality on `F_J` or `Q*_J` follows - the map is span-preserving".
  Class (ii) (argument).
- e5. L240-242 (phase saturation): "it answers 0 of the 27,197 superset-YES arity-4 queries at 41->43".
  Class (i).
- e6. L270-271 (merge law): "it does not by itself supply the next rung's `F_2` (formalist verdict 9)."
  Class (ii) (cited verdict).
- e7. L295 (T3): "the residue arithmetic alone bounds no length - a run alternates freely." Statement.
  Nearest class (iii).
- e8. L303 (fuel-span cap): "`span/q'` grows without bound along the ladder, so the cap grows." Class (iv).
- e9. L322-323 (attainment theorem): "`Q*_max` EQUALS `F(M+q')`, so the criterion is not a relaxation -
  there is no slack in it to exploit". Class (ii).
- e10. L377-378 (peel bound): "short by exactly `F_2 - a` at `J = 4` - the free reduction does NOT discharge
  `J >= 4`". Class (ii).
- e11. L390-392 and L1286-1287 (increment law from generic properties): "violated by 13-22% of the
  tooth-counterfactual family ..., so no proof from \"same gears, same density, symmetric teeth\" can
  exist." Class (i).
- e12. L405-407 and L1431-1432 (deletion ladder as induction step): "LOGICALLY CIRCULAR ..., and its slack
  thins - `F(M+q') - F_2(M)` is 3 at 29->31, 1 at 37->41, 0 at 41->43." Class (ii) with instance.
- e13. L437-439 (two-class copy picture): "gives NO inequality on `L(M)` - the multiplicity does not
  decrease with `k`". Class (ii) (argument).
- e14. L450-451 (firing law): "alignment is a DENSITY factor, never a COUNT factor - there is no suppression
  multiplier to find." Class (ii) (from the once-per-period law, 13,062 sites).
- e15. L479-481 (literal cap as predictor of arity): "at m41 litcap = 4 while the literal 2-word count is
  exactly 0, and at m37 litcap = 2 while `A_kill = 3`". Class (i).
- e16. L512-514 (`A_relax`): "caps a PROXY ... `N(37) = 3 > A_relax(37) = 2` and `N(41) = 3 > 2`." Class
  (i).
- e17. L535-540 (gears 5 and 7 capping length): CORRCAP "INFINITE at ... 53->59"; "`F/q'` grows without
  bound ..., so this is a statement about small machines only." Class (i).
- e18. L554-556 (L bounded by a constant): "`L` bounded by an absolute constant is probably FALSE - the bound
  grows with `F/q'`". No instance. Nearest class (iv).
- e19. L568-569: "the term that makes `L_pad` the cover half is the ALPHABET SIZE `~3F/q'`, and nothing
  bounds it." Class (iv).
- e20. L614-616 and L1484-1487 (chain depth): "The DEPTH is not an algebraic consequence - a run in a
  two-class set alternates freely, so `D_g` is a fact about the lower gap SIZES, a per-machine measurement".
  Statement, no instance or proof cited. Nearest class (iii).
- e21. L629-632 (neighbour of a hit): "knowing one gear's hit buys the factor `g/(g-2)` and NOTHING else ...
  \"One side of a hit is open\" is not a way to find openings." Basis: rates 0.2342, 0.2481, 0.0881. Class
  (iv).
- e22. L645-646 (nested form): "exponential in the number of layers; no cross-layer cancellation was found."
  Class (iv) for the size; (v) for the cancellation ("was found" gives no account of what was tried).
- e23. L663-665 (phase reduction in the kernel): "CONCEPTUAL, not economic ... (86,173 kernel column tests
  against the direct scan's 85,085 - 1.01x)". Class (iv).
- e24. L724-725, L737: "existence in the section is POSITIONAL"; "positional, so it is a statement about the
  section and not about `F`." Class (i) for the first (17 against 12 at `q = 17`).
- e25. L749-750 (tolerance route): "rests on (D) at every rung, which is measured true at every computable
  step and is not a law." Class (iii).
- e26. L763-764 and L1454-1455 (section statement): "STRONGER than the twin conjecture ... recorded as an
  overstatement corrected." Class (iii).
- e27. L776-777 (walk from `q^2`): "existence for a FIXED gear set is CRT ...; for the GROWING gear set it
  is the conjecture." Class (iii).
- e28. L789-790 (layered walk): "no formula collapsing the recursion has been found." Class (v).
- e29. L799 (first opening past `q^2`): "a measurement, not a law; the maximum is a record on a curve."
  Class (iii).
- e30. L811-812 (whole cycles): "the section is NOT the natural unit for whole cycles; existence for the
  growing gear set is the Hardy-Littlewood sextuplet conjecture, stronger than twin primes." Class (iii).
- e31. L825-826 (onset scale): "310 of 442 real windows have NO twin in the onset prefix (X2), so the onset
  scale is not itself a contradiction." Class (i).
- e32. L854-856 (parity of record gaps): "PARITY IS NOT A CONSTRAINT ... The obstacle is arithmetic mod `q'`,
  never parity." Class (ii) (argument).
- e33. L903-904: "a description of the alignment, not a criterion for it." Class (iii).
- e34. L915-916 (top-of-record residues): "the pattern does NOT repeat from rung to rung in any form found".
  Class (i) (the listed residues), no test described.
- e35. L940-942 (record from top windows): "the ancestor's RANK among `M`'s own `J`-windows by span is 8 to
  219 - so `F(M+q')` cannot be computed from the top-`k` `J`-windows of `M`, nor from `M`'s spectrum
  records." Class (i).
- e36. L971-973 (depth-sum identity novelty): "PRIOR ART - this is Holt arXiv:2502.20470 Corollary 1 ...
  only the novelty label was wrong." Class (iii).
- e37. L987-988 (local factor): "endpoint arithmetic only - dividing out `N2` removes 11-30% of the
  histogram's post-trend residual; the rest is INTERIOR arithmetic." Class (i).
- e38. L1004-1005 (sharing): "sharing moves WHERE, never HOW MANY". Class (ii) (the sharing law).
- e39. L1016-1017 (twin pin as a route): "the net gain from tooth-sharing counts is `O(T(y))` per window
  against the needed `~K/log^2` (refuted angle 2)." Class (iv).
- e40. L1039-1044 (end zones): "ZERO SOLUTIONS"; "the end zones alone are too narrow ever to line up".
  Class (i), with the count "expected fraction 3.1e-2 with 2 gears, 3.8e-14 with 15".
- e41. L1068-1070 (inverting the envelope law): "a LITERAL-letter law ... inverting it at m31 gives
  `occ(37;m31)` in `[2.5e3, 4.0e11]`, eight orders wide." Class (i).
- e42. L1087-1090 (all-depths word-free form): "FAILS from 43->47 on (152 > 150; 177 > 171), with exhibited
  witnesses". Class (i).
- e43. L1116-1120 (spectrum-plus-depth): "FAILS at 29->31 (`F_5(29) = 85` vs budget 74) and at 47->53
  (`F_6(47) = 177` vs 171)." Class (i).
- e44. L1134-1135 (potential): "a potential valid at every machine at once is not known - the generator is
  arity-free but NOT machine-free." Class (v).
- e45. L1199-1201 (case-split certificate): "cost is a PRIMORIAL in `k`"; at 31->37 "no sound method can
  certify at any `k`." Class (iv) and (i).
- e46. L1245-1246: "round 29 wrongly recorded \"it is not a translation\"." Correction; class (ii).
- e47. L1298-1299 (H1): "`H1` HOLDS at m31 while all three of the corpus's failing rows fail there - so it
  is not the separator; killed as an explanation, kept as a per-step condition." Class (i).
- e48. L1306-1308 ((B) from structure alone): "\"(B) L bounded\" does NOT follow from the structural
  theorems alone"; instance "`V(19)`'s `(1,2,5,2,1,5)` with `v_23 = 9`, word `[5,18,5,18,5]`". Class (i).

From "REFUTED ALIGNMENT CLAIMS" (L1344-1467), in order:

- e49. L1346-1347 spectrum flatness: "FALSE at 29->31 (`F_5 - F = 42` against `q' = 31`); raw flatness fails
  5 of 15 machine-depth pairs." Class (i).
- e50. L1348-1350 all-depths word-free criterion: "FAILS from 43->47 on, with machine-verified witnesses
  (`Q_7(43;16) >= 152` at `k = 110,350,776,715,218`, `Q_7(47;18) >= 177` at `k =
  41,120,916,229,562,503`)." Class (i).
- e51. L1351-1352 "k_max <= 4 restores 47->53": "DECIDED NEGATIVE: `A_kill(47->53) = 5` EXACT." Class (i).
- e52. L1353-1354 "Nothing seen contradicts k_max = 3": "FALSE; the first 5-chain `(18,35,18,35)` is
  realised." Class (i).
- e53. L1355-1357 alternation-pair predictor: "REFUTED by its own pre-registered test at 53->59: the pair
  `(20,39)` IS realised and every longer alternation is ZERO by theorem." Class (i).
- e54. L1358-1359 M1: "FAILS at m31 (49 = a+q'), m37 (55, 68) and m41 (57, 72, 86 = 2q')." Class (i).
- e55. L1360-1362 litcap as a predictor of realised arity. Class (i) (same instance as e15).
- e56. L1363-1365 `A_relax` as the order the chain needs: "REFUTED at m37 (`A_relax = 2`, `N = 3`) and at
  m41; the extra order is bought by a PADDED cycle." Class (i).
- e57. L1366-1368 "the truncation arity grows": "self-corrected: the growing sequence was the RESIDUE arity,
  and a residue-qualifying run is not a kill chain (T3 forbids two same-class letters in a row)."
  Correction; class (ii).
- e58. L1369-1371 bounded-modulus residue laws capping sizes. Class (ii) (same as e1).
- e59. L1372-1373 tier B (moduli 385 .. 1616615): "adds EXACTLY ZERO exclusions anywhere tier A did not."
  Class (i).
- e60. L1374-1377 congruence-class potentials at any modulus: "every class mod `m` contains a blocked
  column, so `h(k) >= h(k-1)+1` forces `0 >= m`." Class (ii).
- e61. L1378-1380 machine-free corridor certificate: "IDENTICAL at every step; neither a finer modulus nor
  more history buys one unit." Class (i).
- e62. L1381-1384 histogram / any unitary invariant as supplier of the two-gap fact: "the tight
  rearrangement bound is `F + G_2 = 2F` ..., over budget from 19->23 on; since every unitary invariant of `N
  = BS` is a function of the gap histogram, this is a THEOREM that the invariant route dies." Class (ii).
- e63. L1385-1387 "(D) might be corridor-forced at n = 4": "0 of the 1225 `(span, flank-sum)` classes mod 35
  are blocked". Class (i).
- e64. L1388-1390 both-flanks-maximal exclusion: "the binding flank pairs are MID-SIZE, never maximal, so it
  excludes a configuration that never binds." Class (i), no numbers here.
- e65. L1391-1393 monotone flank envelope: "FALSE, six violations with addresses (m29 span 25 -> flank 30
  beats span 21 -> 27)". Class (i).
- e66. L1394 `FS <= F`: "FALSE: `FS/F = 1.09` at 13->17 and 1.12 at 29->31." Class (i).
- e67. L1395-1397 drift recursion: "0/4 and 1/2 reachability at 19->23 and 23->29; the honest law is LOCAL,
  `address = pin(word)`." Class (i).
- e68. L1398-1400 a-priori stabilisation of the near-top word-shape family: "cross-machine full-shape
  recurrence is ZERO". Class (i).
- e69. L1401-1403 "1 of 4 fuel sites fire" / "double rarity" multiplier: "a one-window artefact; every site
  fires exactly once per new-machine period". Class (i).
- e70. L1404-1406 smooth `supply^2/gaps` prediction: "it predicted ~5 double-padded runs at 37->41 where the
  corridor forbids the adjacent shape outright." Class (i).
- e71. L1407-1409 covering/capacity explanation of absent gaps: "residual interior demand has positive slack
  (8-16 spare strikes) at every `g`; gap 24's absence is arithmetic selection plus rarity, NOT
  impossibility." Class (iv), ending in the label "selection plus rarity".
- e72. L1410-1412 "`#distinct eigenvalues = |Farey(F+1)| - 2`": "true only at the holeless machine 11".
  Class (i).
- e73. L1413-1415 "Gear 5 is the only parity-obstructed gear": "every gear `p >= 5` is parity-obstructed
  (`alpha_1(p)` is odd at every machine and modulus), so the pole phase is never attained anywhere." Class
  (ii).
- e74. L1416-1417 "alpha_1/alpha_2 -> -1/phi": "a CROSSING, not a limit: the ratio crosses `-1/phi` between
  m29 and m31 and is +0.0403 past it at m37". Class (i).
- e75. L1418-1421 the 2n-gap reordering: "the distinct-difference count is `2n` under EVERY admissible
  re-choice of teeth while `F` moves by 1.8x, so the coordinates discard exactly what `F` depends on". Class
  (i).
- e76. L1422-1424 L1 character bound: "provably BLIND to the teeth ... identical at all 30/180/1440
  counterfactual tooth vectors while `F` spreads 1.8-2.5x." Class (ii).
- e77. L1425-1427 moment / PSD / Chebyshev routes: "margins 67.6 .. 4.3e10 and GROWING; ... essentially
  uncorrelated with `F` (spearman -0.038, +0.023, -0.186)". Class (i).
- e78. L1428-1430 `A_4` as carrier of the qualifying-tail potential: "the qualifying sub-digraph has a CYCLE
  at m23, m29, m31, so the longest qualifying path is INFINITE". Class (i).
- e79. L1431-1432 deletion ladder as the induction's supplier of `F_2` (same as e12). Class (ii).
- e80. L1433-1435 "`F_2` needs slack below the budget": "REFUTED by the slack sweep: every `U <= 74`
  certifies, `U in [75,85]` stalls at `U`, `U >= 86` stalls at 86". Class (i).
- e81. L1436-1439 the marked spectrum `Q^[J]` and the "J=5 object": "an implementation artefact ...; the
  29->31 verdict REVERSES." Correction; class (i).
- e82. L1440-1442 the C13 qualifying-spectrum table: "wrong, built before the vacuity fix". Correction;
  class (i), no values quoted.
- e83. L1443-1445 self-mirror window's span `<= 0.8 F_j`: "REFUTED: `span_self(j) = F_j` exactly at m7 (`j =
  3,7,9,11,14`) and m11 (`j = 11`)". Class (i).
- e84. L1446-1447 "every hole lies in the top half" as `> 0.71 F`: "the tightest is 0.7059 at m23". Class
  (i).
- e85. L1448-1451 angular coherence / "m is small" / the `(v_5,v_7)` class as the mechanism of the twin
  machine's low record: "all three REFUTED, all three in the same shape: the twin is a low-`F` outlier INSIDE
  the high-`F` class of the proposed variable." Class (i), no numbers quoted here.
- e86. L1452-1453 "The real machine grows, untouched happens exactly once": "WITHDRAWN as overstepping the
  line of enquiry." No instance and no proof; the reason given is procedural. Class (v).
- e87. L1454-1455 "Every section holds an aligned column IS the twin prime conjecture": "overstated: it is
  STRONGER." Correction; class (iii).
- e88. L1456-1458 `G_2 <= F + q'`: "fails from rung 47 (152 > 149, 174 > 170)". Class (i).
- e89. L1459-1461 the three onset formulas: "all three fail at every out-of-sample step". Class (i), no
  values quoted.
- e90. L1462-1464 peak depth of `Q_J` non-decreasing: "REFUTED: 5,4,6,5,6 at m11..m23, then 5 at m31 and 7
  at m37". Class (i).
- e91. L1465-1467 the linear-close defect: "every full-period table was short by its seam structures; found
  by the mirror parity law on first use." Correction; class (ii).

## f. LOOSE ENDS

Inside the law entries:

- f1. L102-103: "whether `lim L0 = 32` is a finite check nobody has run (B2)."
- f2. L581-582: "the vehicle stops at m43 ...; whether `N` is bounded in general is open."
- f3. L693: "`D_g` bounded is OPEN."
- f4. L706-708: "the identity \"max over phases = F + 1\" is verified at both ends rather than DERIVED from
  one to the other - that needs a correctness proof of the walk against `Machine17.nextOp`, not written."
- f5. L664-665: "to collect the Python saving the kernel needs the opening LIST as an object."
- f6. L676-681: record law at 41 is "a deliberate 36.9% sweep"; "what the remaining coverage would buy is
  only the exact per-`L` rows."
- f7. L747: "the ladder itself is (D), open."
- f8. L835: "the prefix-pigeonhole refutation reaches only `t <= 4`."
- f9. L925: where the record first shows - "three machines."
- f10. L945-952: computing `F(M+q')` from CRT enumeration of the occurrences of realised legal words - "named,
  not built."
- f11. L973: "The kernel GLUE (index range vs residue range) is not built."
- f12. L1058: "m41 is ~40x m37 and is not a one-round job."
- f13. L1134-1135: "the CONVERSE (a potential always exists) is not formalised; a potential valid at every
  machine at once is not known".
- f14. L1183-1184: "10 of 19 classes at m41 are refuted but unattributed ...; m43/m47 not attempted."
- f15. L1274-1275: "whether the record law needs the mirror at all is untested (U18)."
- f16. L554-556: the chain closes "only under a Jacobsthal-square condition `8F <= q'^2 - (eps+12)q' + 16`
  (true at 8 of 13 corpus steps)."

The section "GAPS THE RECORD ITSELF NAMES" (L1471-1542), items 1-20 as numbered there:

- f17. (1) L1473-1476: "`L_pad(M) <= c_pad` uniformly ... What is left is the COVER half at full depth on the
  NON-BARE words only."
- f18. (2) L1477-1480: "`|eps| = O(1)` per literal letter (A-lit) and the padded residual (A-pad) - measured
  `|eps| <= 4` along every literal maximising chain, but the padded letter at m31 has `eps = -17`".
- f19. (3) L1481-1483: "The depth-2 half `S_2 = F + q' - F_2 >= c_A c_B` - measured 9 to 49, growing roughly
  with `q'`, but UNPROVED, and it is R55's 2F wall".
- f20. (4) L1484-1487: "The chain depth `D_g` is not an algebraic consequence ... stays a per-machine
  measurement."
- f21. (5) L1488-1493: "No formula collapsing the layered recursion ... a form would have to compute the
  first integer outside a union of `2 pi(q)` arithmetic progressions from the `pi(q)` residues of `s` alone;
  NONE IS KNOWN HERE AND NONE WAS FOUND."
- f22. (6) L1494-1497: "Is `Ghat` computable below a scan? ... its mean-field part is closed form and carries
  69-77% of the energy, the residual is depth-1 adjacency."
- f23. (7) L1498-1499: "Why a record-size gap of a CRT word has only small neighbours".
- f24. (8) L1500-1502: "The uniform order - nothing says which `m` makes `A_m` nilpotent and tight; `A_relax`
  is non-monotone ...; the cover half is the only supplier."
- f25. (9) L1503-1506: "The query count / decision cost ... a single arity-1 realisability refutation grows
  ~x15 per added gear."
- f26. (10) L1507-1511: "The first-moment transfer - ... what is missing is not a sharper inequality but an
  unconditional TRANSFER of that first moment (a large-deviation bound on the machine's own covering system)
  ... That is Wall V with its scale named."
- f27. (11) L1512-1514: "`Census29P` / `Census31P` are one-period claims and will not be kernel-checked ...
  removing them needs either the dictionary transfer from machine 23 or the sandwich lemma."
- f28. (12) L1515-1517: "The generator's soundness bridge above 11->13, and the depth-sum glue ... not at
  m17+ (machine 17's `ow` base case is a 19,305-step `decide`)."
- f29. (13) L1518-1520: "The exact `L(M)` above the corpus, and whether the spectrum bound is tight
  infinitely often ... if `L = 2F/q' + 1 - o(1)` along the corpus then (B) is definitively false."
- f30. (14) L1521-1523: "The counted occurrence census of realised legal words by CRT enumeration at m41..m47
  - named, not built; it is what would decide the three failing rows at m31."
- f31. (15) L1524-1526: "The exact m41 4-tuple census - complete at every span `<= 80`; the remaining paid
  population is 711,279 reverse classes".
- f32. (16) L1527-1529: "`F_2(59) <= 173` carries a span condition ... the upper half needs `F(61)`, which
  the project does not own".
- f33. (17) L1530-1532: "The mirror lever where it pays - ... at machine 29 the base case `opSeq(N-1)` is not
  reachable by a walk and the lever needs a different route to it."
- f34. (18) L1533-1535: "A mod-4 lever - proved impossible from any SYMMETRY of the opening set ...; the two
  remaining candidates (a free `Z/4` action on a subset of configurations, or a pairing not induced by a map
  of `Z_P`) are untouched."
- f35. (19) L1536-1538: "The 41->43 and 43->47 rungs by the realisability chain - pinned to the ORACLE's
  information content ...: the transfer superset stalls at 222 under three settings."
- f36. (20) L1539-1542: "The residue law of the gap histogram and its machine-independent phase ...
  UNEXPLAINED."

## g. CONSTRUCTION ARGUMENTS

- g1. L82-84: "a shape with `n` prescribed open columns can be blocked by gear `q` only if `q <= 2n`,
  because two teeth forbid at most `2n` of `q` phases and CRT makes the gears independent." Stopped at L90:
  "gives a NECESSARY condition only (the exposed half of realisability)."
- g2. L93-96: gears 5 and 7 "have both-composite classes at `k = 1` and `k = 34 (mod 35)`, whose largest
  cyclic gap is 33; so ANY 33 consecutive columns contain a column with both members composite". Stopped at
  L102: "about prime-carrying columns, not about machine openings".
- g3. L106-108: "inside `(y, y^2]` the gears below `y` decide primality exactly ... so a column of the
  machine `{5..y}` that is open and lies in the window IS a twin pair." Stopped at L117-119: "the kernel
  needs one survivor anywhere in `(q, q'^2)`; the SECTION-only statement is strictly stronger than the twin
  conjecture".
- g4. L126-128: "slot 0 is an opening at every machine (gear `q` blocks `k = +-u_q`, never 0), and because
  the opening set is mirror-closed the largest opening is `P - x_1`; hence the wrap gap equals the FIRST gap
  `d_0`." Stopped at L133: "`d_0` is a per-machine number; nothing predicts it beyond the sieve."
- g5. L136-139: the antipodal column's members are `3P+2` and `3P+4`, "and a gear striking either would
  divide 2 or 4." Stopped at L144: "two columns per period; buys the parity corollary below, nothing about
  size."
- g6. L147-150: "the mirror `k -> -k` fixes only column 0, so `W_1(g)` ... is EVEN for every `g >= 2` ... the
  record gap never occurs exactly once". Stopped at L158-160: "worth exactly ONE unit (a factor two)".
- g7. L163-166: exactly one self-mirror window per depth "(`N = prod(q-2)` is odd)". Stopped at L172-174: "at
  `j = 2` the self-mirror window `(d_0, d_0)` IS legal, so the mirror lever needs the hypothesis `d_0 != F`
  there".
- g8. L177-182: at odd `J` the central middle is the antipodal gap, "length 1, and 1 is a legal letter only
  if `3 = +-1 mod q'` - impossible. At even `J >= 4` its two central middles are both `d_0`, which T3
  forbids". Stopped at L187-188: "no inequality on `F_J` or `Q*_J` follows".
- g9. L195-198: "four terms of an AP with difference coprime to 5 occupy four distinct residues mod 5, and
  three residues cannot hold four. So there are NO four openings in arithmetic progression with common
  difference `q'`". Stopped at L204: "about APs of difference `q'` only."
- g10. L207-209: "an AP of `L` openings has common difference divisible by every gear `q < L+2`". Stopped at
  L214: "equal gaps only."
- g11. L217-220: three consecutive openings are impossible in 6 of 25 classes mod 5, "and the law is
  COMPLETE (by the completeness lemma only gear 5 can block a 3-point shape)." Stopped at L225-226:
  "ADJACENT gaps only - at separation `j >= 2` the same classes carry up to 35.8M counts, so nothing
  follows."
- g12. L229-232: "Since `|FREE_q(X)| >= q - 2|X|`, only gears `q < 2|X|` can ever fire - the whole content is
  at gears 5, 7, 11." Stopped at L240-242: "bounds the ALTERNATION family only - padded letters give words
  the obstruction does not kill".
- g13. L245-247: "every point of the underlying WALK ... is an opening of `M`, so the whole walk must have an
  admissible phase at every gear". Stopped at L253: "a screen, not a decision".
- g14. L261-264: "every gap of `M + q'` is a MERGED WINDOW of `M`". Stopped at L270-271: "one-step and
  structural, not budgetary - it bounds SINGLE new gaps".
- g15. L274-276: "any two openings struck by one phase of `q'` differ by `0`, `2u'` or `q' - 2u'` mod `q'`."
  Stopped at L282: "necessary, not sufficient - realisation is a fact about the old machine."
- g16. L285-287: "within a merged window the nonzero classes STRICTLY ALTERNATE ..., padded letters (`0 mod
  q'`) being transparent". Stopped at L295: "the residue arithmetic alone bounds no length - a run alternates
  freely."
- g17. L298-299: "consecutive kills are at least `2u'` apart, so a chain of `k` kills spans at least
  `2u'(k-1)`". Stopped at L303.
- g18. L310-314 (proof of the attainment theorem): "the joint period is `P(M) q'` with `gcd(P(M), q') = 1`,
  so some translate `x + jP(M)` with `jP(M) = r (mod q')` is a window of `M` with the same gaps in which
  `q'` strikes EVERY interior." Stopped at L322-323: "there is no slack in it to exploit".
- g19. L341-345: "a padded middle leaves the tooth fixed, a literal middle flips it ... the first and last
  struck opening sit on the SAME TOOTH and the middle span is `>= ((J-2)/2) q'`." Stopped at L352-353:
  "literal windows only".
- g20. L356-359: "a literal `J`-window's span exceeds its flank sum by an amount growing by `q'` every two
  levels ... That is why the DEEP layers are the cheap ones." Stopped at L364: "says nothing at the padded
  letter."
- g21. L367-370: "deleting either flank of a legal `J`-window leaves a legal `(J-1)`-window ... Hence a
  violating depth-3 window must have MIN FLANK `> s_min`." Stopped at L377-378.
- g22. L381-383: "one more link buys at most one small letter over the old two-gap maximum, unless the link
  is padded (worth a full `q'`)." Stopped at L386 ("fails at the padded 31->37 by +8") and L390-392.
- g23. L395-398: "`P(M)` is invertible mod each of the next `j-1` primes, so CRT gives a translate in which
  the `i`-th interior opening is congruent to gear `q_i`'s own tooth, for every `i` at once - every interior
  dies." Stopped at L405: "LOGICALLY CIRCULAR as an induction step".
- g24. L410-414: "the tuple's `m+1` exposed offsets forbid at most `2(m+1) < q'` phases of the new gear ...
  every point survives and the `m+1` openings are still CONSECUTIVE (a new opening between them would be an
  old one)." Stopped at L420: "says nothing about which NEW tuples appear."
- g25. L423-430: "EACH LOWER OPENING IS HIT IN EXACTLY TWO COPIES, one per tooth"; a run "is hit ENTIRELY in
  0 copies if its gap word is illegal, 1 if legal with a literal letter, 2 if legal and every letter is
  padded." Stopped at L437-439: "never decides realisation."
- g26. L442-446: "the spacing word's first entry fixes the orientation and hence a SINGLE firing residue ...
  every fuel site fires EXACTLY ONCE". Stopped at L450-451.
- g27. L454-456: "a padded link's interior gap is a positive multiple of `q'` and is one of `M`'s own gaps,
  so `q' <= F(M)` is NECESSARY for any padded link to exist. It is NOT sufficient". Stopped at L462:
  "padding count is bounded only by budget arithmetic `p <= F/q' + 5/6`, which GROWS."
- g28. L469-472: "a literal chain's walk must stay in the corridor `E mod 35`, and the maximal run is a
  function of `q' mod 210` ALONE ... LITERAL CHAINS HAVE AT MOST 6 MEMBERS, AT EVERY GEAR, FOREVER." Stopped
  at L479: "caps only the LITERAL part and never predicts realised arity".
- g29. L484-489 and L502-505: the alternation `X mod g` "is determined by `(a mod g, q' mod g)` and `3a = q'
  -+ 1`, so everything at gears 5 and 7 is a function of `q' mod 210`". Stopped at L497-498 ("bounds
  `L_bare`, NOT `L`") and L512-514 ("caps a PROXY").
- g30. L532-534: "padded letters contribute steps `j q' mod 35` and `gcd(q',35) = 1`, so as `F/q'` grows
  those fill `Z_35` and the corridor stops constraining." Stopped at L535-536: "the exact step at which no
  fixed set of small gears can cap the order again - 53 -> 59."
- g31. L543-548: T3 makes two consecutive nonzero letters sum to `>= q'`, hence "`L(M) <= 2T + 1`". Stopped at
  L554-555: "the bound grows with `F/q'`".
- g32. L573-576: padded 2-cycles "die at order 3 because T3-transparency is not T3-legality once the window
  is long enough to see two literal letters." Stopped at L582: "whether `N` is bounded in general is open."
- g33. L600-605: "a set of openings lies in one two-class set `{r, r+d}` iff every pairwise difference is
  `0` or `+-d`." Stopped at L614-616: "The DEPTH is not an algebraic consequence - a run in a two-class set
  alternates freely".
- g34. L619-622: "the two teeth are `d_g` apart and `d_g = 3^{-1} mod g` is never `+-1` (that would need `g
  | 2` or `g | 4`) - and the other gears do not see `g` at all". Stopped at L629: "buys the factor `g/(g-2)`
  and NOTHING else".
- g35. L635-638: "after a hit the walk re-enters the whole lower machine at the new landing." Stopped at
  L645-646: "exponential in the number of layers; no cross-layer cancellation was found."
- g36. L651-654: "since `P_M` is invertible mod `g`, `j -> -u - j P_M` is a BIJECTION onto `Z_g`, so the
  copies realise every deletion phase exactly once". Stopped at L663: "the reduction is CONCEPTUAL, not
  economic, in a slot-walk kernel encoding".
- g37. L684-688: "Both count maximal runs of consecutive `M`-openings that ONE phase of `g` deletes; the fuel
  legality condition \"prefix-sum range `<= 1`\" IS \"all in one two-class set\"." Stopped at L693.
- g38. L740: "`F(q) < W(q) - q/6` FORCES a survivor in the window whatever the pattern does at `q^2`."
  Stopped at L747 and L749-750: "the ladder itself is (D), open"; "is not a law."
- g39. L776-777: "existence for a FIXED gear set is CRT (`prod (q-2) x 3/5` open columns per period, never
  zero)". Stopped in the same line: "for the GROWING gear set it is the conjecture."
- g40. L842-847: "the record of `M + q'` is an old stretch of consecutive openings ... with every interior
  opening struck by `q'` and both END openings surviving"; same tooth "when the gap is a multiple of `q'`",
  opposite teeth "when it is `+-2u' mod q'`." Stopped at L854-856: "The obstacle is arithmetic mod `q'`,
  never parity."
- g41. L859-861: "the middle opening of any two consecutive old gaps dies in exactly 2 of its `q'` lifts; the
  ends survive (run = both gaps) or die too (run longer)." Stopped at L865: "floor only; the upper side `F'
  - F_2` is the whole content."
- g42. L868-871: "Since `3 x 2u' = 1 mod q'`, `s_min = (q' +- 1)/3`, so a chain of `m` kills spends at least
  `(m-1)(q'-1)/3` columns on its interior." Stopped at L878: "the delta-uniform form fails at small `delta`."
- g43. L962-963: "every ordered pair of openings at lag `g` is the endpoint pair of EXACTLY ONE window, and
  CRT counts the pairs." Stopped at L987-988: "endpoint arithmetic only ... the rest is INTERIOR arithmetic."
- g44. L991-998: two gears share a column "in exactly 4 residue classes mod `q q'`"; "0.512 of the teeth land
  on already-blocked columns, and that waste is ENTIRELY this rigid sharing." Stopped at L1004-1005:
  "sharing moves WHERE, never HOW MANY".
- g45. L1008-1011: "A twin gear pair `(p, p+2)` SHARES a tooth ... Every twin gear pair donates `>= 2`
  deterministic wasted strikes per window." Stopped at L1016-1017.
- g46. L1022-1024: "`g = 2` is the UNIQUE gap with `b0 = 1`: its split representative `x = u' <= K` is
  IN-WINDOW at every scale unconditionally." Stopped at L1029-1031: "all others are alignment-rated".
- g47. L1034-1037: "Two zones drift by `30(q'-q)` per period and realign exactly at `30 q q'`; a set of zones
  stacks exactly at `30 x prod q`". Stopped at L1043-1044.
- g48. L1108-1111: "EMPTINESS IS UPWARD CLOSED ... Hence with `J_max = A_kill + 1`, `F(M+q') <= max_{2 <= J
  <= J_max} F_J(M)`". Stopped at L1116-1120: "Each extra unit of `A_kill` admits one more level of the `F`
  ladder, costing 7-16 units, while the budget gains only `q' - q`."
- g49. L1138-1144: "a window of two consecutive NEW gaps is a window of old openings ALL struck at one phase
  EXCEPT ONE SURVIVOR ... so it DESCENDS rather than being an extra hypothesis." Stopped at L1152-1153.
- g50. L1156-1161: "by CRT a column IS a phase vector `(a_q)` ... The period never appears". Stopped at
  L1167-1169: "SHALLOW queries are dear ... `> 250 s` undecided at m41".
- g51. L1204-1207: "only the LOWEST blocker can be the `a` of such a pair, and it pairs with each other
  blocker exactly once." Stopped at L1213: "says nothing about which phases occur."
- g52. L1216-1221: "Every level has exactly ONE self-mirror case (each `q` is odd), so the mirror halves
  every level to `(cases+1)/2` orbits." Stopped at L1229-1230.
- g53. L1329-1331: "`F_2 >= 2 d_0` at every symmetric two-tooth sieve, because the two gaps around column 0
  are `(d_0, d_0)` by the mirror." Stopped at L1340.
- g54. L1088-1089: the all-depths form fails "because the floor grows with the gear while the mean gap does
  not, so depth-7 runs of qualifying gaps first occur at m43." Stopped there.
- g55. L1374-1377: "every class mod `m` contains a blocked column, so `h(k) >= h(k-1)+1` forces `0 >= m`."
  Stopped there.
- g56. L1381-1384: "since every unitary invariant of `N = BS` is a function of the gap histogram, this is a
  THEOREM that the invariant route dies." Stopped there.
- g57. L1413-1415: "every gear `p >= 5` is parity-obstructed (`alpha_1(p)` is odd at every machine and
  modulus), so the pole phase is never attained anywhere." Stopped there.
- g58. L1422-1424: "`sum_m |Shat(m)|/P = prod_q S_q/q` does not depend on `v_q`". Stopped there.
- g59. L1306-1308: "CRT, the mirror, T2/T3, R89/R90 and the record law hold at every member"; "any proof of
  (B) must use the teeth." Stopped there.
- g60. L1490-1493: "a form would have to compute the first integer outside a union of `2 pi(q)` arithmetic
  progressions from the `pi(q)` residues of `s` alone; NONE IS KNOWN HERE AND NONE WAS FOUND." Stopped
  there.

---

# Document 3: research/alignment/harvest_shared.md, lines 1-946

Title (L1): "Harvest: what the record already says about ALIGNMENT OF OPENINGS". Header (L3-10): "Sources
read in full: `docs/proof-search/agents-shared.md` (all 8,227 lines, every round block, rounds 25-31
verbatim plus the compacted 1-24 summary and the standing laws list) and `docs/novel/`". The range read
covers sections A-E in full and the first entry of section F (L939-945); the rest of the file (L947-1539)
belongs to another lane and was not read.

## a. OBJECTS

- a1. Machine, strike, teeth, openings (L12-16): "Gear `q` STRIKES column `k` iff `k = +-6^{-1} mod q` (its
  two TEETH `+-u_q`, `u_q = round(q/6)`); its OPENINGS are the other `q-2` columns."
- a2. Window, section, stretch, record (L16-19): "WINDOW = the certified range (`6k+1 < q'^2`). SECTION =
  the new part, `p^2 < 6k+1 < q'^2`. STRETCH = a run of consecutive columns anywhere in the period. RECORD
  `F(M)` = the longest stretch with no opening, in the max-gap convention".
- a3. J-run (L21-23): "a run of `J` consecutive gaps of `M` (equivalently a stretch spanning `J+1`
  consecutive openings)"; "reserves \"window\" for the certified range."
- a4. `F_2(M)` against `F(2,y)` (L24-26): "`F_2(M)` is the DEPTH-2 spectrum (longest stretch spanning 3
  consecutive openings) while `F(2,y) = 3F(y)` is the member-unit twin ladder."
- a5. Letters (L28-32): "`u' = round(q'/6)`, `c = 6^{-1} mod q'`, `d' = 2u' = 2c`, `a = d'`, `b = q' - a`";
  "A gap value `v` is a LEGAL LETTER iff `v mod q' in {0, +a, -a}`; `0 mod q'` is PADDED, `+-a` LITERAL.
  `L(M)` = length of the longest realised legal word".
- a6. Laps / copies (L39-41): "The new period `P q'` is `q'` copies (\"laps\") of the old period."
- a7. Two-class set (L55-56): "a common two-class set `{r, r+d_g} mod g`".
- a8. Legal alphabet (L71-72): "`Lambda(M) = {v <= F(M) : v = 0 or +-2c mod q'}`."
- a9. Adjacent frame (L111): "(gear 3 included, teeth `{o, o+1} mod q`)".
- a10. Realisability CSP (L130-133): open constraint and cover constraint on "a phase vector `(a_q)`".
- a11. Sparing count (L146-147): "SPARED in exactly `q' - |X u (X+s)| (mod q')` copies".
- a12. Multiplicity of a chain (L161-164).
- a13. `span(w)` and `FS_max(w; M)` (L178-179): "the run's interior span" and "the largest sum of the two
  flanking gaps over occurrences of `w`".
- a14. Kleene matrix and max-plus identity (L211-215): "`F(M+q') = L (x) K* (x) R` in max-plus"; "its `m`-th
  layer is exactly `Q*_{m+2}`."
- a15. The arity-free dual certificate (C1)-(C3) (L216-218).
- a16. `J_max`, `A_kill` (L228-229).
- a17. Middle sum and flank envelope `Phi_J` (L257-260).
- a18. Par-trading residual (L280-284): "`eps(v) = Phi(u) - Phi(v) - x`"; "`Delta_J = Delta_{J-1} - eps`";
  "`eps(v) = d - g_out`".
- a19. The `F_3` wall (L294-296): "`Phi(q') + q' <= F_3(M)` trivially. At m31 it is EQUALITY".
- a20. Lap-phase transfer (L342-345): "`k |-> (k mod P, (k mod q_1, ..., k mod q_r))` is a bijection".
- a21. SKIP letter SIGMA (L358-361).
- a22. Saturation regime (L374): "If `q - 1 > F(M)` then `F(M+q) = F_2(M)` EXACTLY."
- a23. `D_g` and `F_bc` (L385-388).
- a24. `nextG` / `nextM` (L405-408).
- a25. `FREE_q(X)` (L436-437).
- a26. Alternation ceiling (L451-453): "`ceil(M -> q') = min{k : FREE_q(X(A_k)) = {} for some q <= y} - 1`".
- a27. Literal chain (L464-465): "built purely from the gear's own two teeth, with every member in the
  corridor `E mod 35`".
- a28. Polignac cap (L479-481).
- a29. Bare word, `L_bare`, `PSORD`, `S` (L489-494).
- a30. `L_pad` (L509): "the longest realised legal word using at least one NON-BARE letter".
- a31. `G`, `T` (L523).
- a32. `EXPCAP` and the sub-machine `{g in M : g <= 2m+2}` (L543-545).
- a33. `CORRCAP(q', F)` (L555-556): "the strongest cap gears 5 and 7 can EVER give."
- a34. `A_relax` (L570) and `N(M)` (L584-585).
- a35. Killer profile `y*` (L591-594): "the smallest gear set whose OPEN constraint is needed"; "cover-only
  (`y* = 0`): no column of `M` blocks the punctured interior".
- a36. Independent-letter model / exact null for `L` (L611-613, L627).
- a37. Mirror involution (L649-652): "the machine's opening set is exactly closed under negation"; "on
  indices the map is `o_t -> o_{N-t}`."
- a38. Antipodal column (L661-664).
- a39. Self-mirror run, `t_j`, `g_j*` (L674-679).
- a40. Mirror partner of a record stretch (L704-707): "`k' = (P - k - s) mod P`".
- a41. Word reversal and the palindrome address `k_w` (L719-723).
- a42. `d_0` and the wrap gap (L735-737): "`wrap = P - x_{N-1} = x_1 = d_0`".
- a43. Sign involutions `sigma_S` (L747-752).
- a44. `E_35` and `carrier` (L789-795).
- a45. Corridor resonance (L817-821): "Large gaps RECUR at fixed column distances: multiples of 35."
- a46. `c_q(g)` and `W_j(g)` (L830-832).
- a47. Paired Holt recursion coefficient `coef(w)` (L846-848).
- a48. Ancestor stretch / genealogy (L864-868).
- a49. Dictionary `D_m(M)` (L879-880).
- a50. `onset(M -> q')` (L894-897): "the transfer first over-generates exactly where the NEXT machine's new
  repertoire begins."
- a51. The transfer's walk (L909-910).
- a52. Odometer order and the bijection `Phi` (L920-927): "CRT-lex order IS the mixed-radix odometer"; "`F`
  is literally `P` times a digital sequence's dispersion."
- a53. Layer novelty (L940-941): "`{y^2} u {y*c : c prime in (y, y'^2/y)}`."

## b. EXACT LAWS (with stated status)

Section A:
- b1. Lap/copy structure (L39-49). "kernel-checked (`AnchorChain.copy_phase`, `phase_bijective`,
  machine-free); the \"exactly 2 copies\" count script-verified at m11..m23".
- b2. Chain law (L55-63). "kernel-checked, both directions, every gear (`AnchorChain.chain_law`,
  `teeth_eq_phase`); admissible-gap list script-verified on full periods `{5..23}`."
- b3. T1 (L68-74). "kernel-checked (`TwoTeeth.teeth_letters`); `a = 2 round(q'/6)` with `3a = q' -+ 1`
  asserted at all 2,258 primes `11..20000`".
- b4. T2 (L79-82). "kernel-checked (`MergeLaw.interior_gap_mod`)."
- b5. T3 (L87-95). "kernel-checked (`TwoTeeth.spacing_from_lo/_hi`, `next_kill_of_lo/_hi`,
  `WordLegal.legal_iff_noRepeat`, `alt_iff_prefixSum`)."
- b6. Neighbour-of-a-hit (L100-104). "kernel-checked for every gear from `6u = 1` alone
  (`AnchorChain.neighbour_of_hit`)."
- b7. T4 / deletion spacing (L110-117). "proved (three-line mod-`q` case analysis); tightness
  script-verified; k-frame form kernel-checked (`TwoTeeth.kills_gap_ge`, `kill_spacing_min`)."
- b8. T5 fuel-span law (L122-125). "kernel-checked (`TwoTeeth.fuel_span_cap`, `fuel_le`)."
- b9. Realisability CSP (L130-139). "proved (CRT, one line); script-verified against R43's independent
  pruned inclusion-exclusion counter on every 1-, 2- and 3-tuple at m11/m13/m17, and set-equal to Mechanic's
  full-period censuses (`D_4(23)`, 15,696 tuples, tuple for tuple)."
- b10. Sparing count and the sharp `s_min` threshold (L146-155). "proposition (three-line CRT),
  script-verified exhaustively at m11/m13/m17 (945/10,395/155,925 runs, `j <= 7`) and sampled at m19/m23."
- b11. Multiplicity of a chain (L161-167). "proposition, script-verified on every maximal run of `>= 2` hits
  at m11..m23 (8 / 72 / 1,088 / 11,722 / 243,816 runs; every multiplicity 1 or 2 as predicted)."

Section B:
- b12. Merge law (L177-187): "`F(M+q') = max( F_2(M), max over compatible w of [ span(w) + FS_max(w; M) ] )`
  - an identity, not a ceiling." "proved (elementary) + script-verified (whole gap histogram reproduced at
  four extensions); the BOUND form kernel-checked (`MergeLaw.newgap_le`, `newgap_le_max`) and a four-rung
  hypothesis-free ladder `Ladder.D_ladder` at 11->13 .. 19->23."
- b13. Attainment theorem R68 (L193-203). "proved both ways (r22 Kleene identity; r26 standalone CRT proof);
  verified EXACTLY at eight steps m11..m37 (`qstar.py`), and family-wide at 27,570 counterfactual machines
  with zero exceptions."
- b14. Kleene identity (L211-222). "script-verified exact at m11..m29; the certificate DIRECTION
  kernel-checked (`Potential.IsPotential`, `D_of_potential`, `merged_le_of_potential`), with a concrete
  potential exhibited at 19->23 (`Potential19.lean`). The identity itself is not kernel-checked."
- b15. Word reduction R89 (L228-239). "proved; script-verified 16/16 against the recorded `J_max` and
  `A_kill` rows; kernel-checked over an abstract opening enumeration (`WordLegal.chain_iff_word`, `akill`,
  `qstar_iff_word`, `jmax`) with one named hypothesis (periodicity of the gap residues); instantiated `L(11)
  = 1`, `L(13) = 1`, `L(17) = 1`."
- b16. Same-tooth lemma R90 (L244-252). "proved; script-verified on 38 realised legal words, 0 violations;
  kernel-checked (`WordLegal.same_tooth`, `same_tooth_window`, `literal_even_span` ...)".
- b17. Middle-sum lemma, Theorem A (L257-263). "proved from T1-T3."
- b18. Peel bound, Theorem D (L268-274). "proved, hypothesis-free; the flank consequence asserted at all
  27,570 counterfactual machines."
- b19. Par-trading residual `eps` (L280-289). "identity proved; the decomposition lemma proved and asserted
  30/30; `|eps| <= s_min` MEASURED 14/14 at literal cells and REFUTED 10/16 at padded cells; `max |eps| = 4`
  along maximising chains over 12 cells against `s_min` running 4..14."
- b20. The `F_3` wall (L294-305). "script-verified exact and gated (`f3_middles_r30.py`); the recurrence is a
  residue event with base rate `3/q'`, so it WILL recur - labelled as arithmetic luck per step, not a law."
- b21. Spectrum-plus-depth certificate (L311-322). "proved; the table script-verified at ten steps."
- b22. Deletion-ladder cap (L329-337). "proved (three lines, CRT); asserted at all 32 `(M,j)` pairs where
  both sides are known exactly (`deletion_ladder.py`), one equality (`F_2(17) = 25 = F(19)`)."
- b23. Lap-phase transfer (L342-351). "proved (CRT) + script-verified with two-sided anchors ... Every
  witness CRT'd to the target machine and re-verified slot by slot."
- b24. Survivor identity (L358-368). "proved for every `j`; script-verified exactly at `j = 2` at six steps
  ...; kernel-checked at 11->13 (`Gen11Sound.generator_sound`, ... independence gated by `DepAudit.lean`)."
- b25. Saturation (L374-379). "proved (elementary) + script-verified over 48 `(M,q)` pairs, zero
  violations."
- b26. Phase-reduction record law (L385-397). "script-verified exact at `{5..7}`..`{5..29}` and at 31/37
  (full lower periods) and 41 (36.9% deliberate partial, both answers still exact); KERNEL-CHECKED at machine
  17 at BOTH ENDS (`AnchorRecord17.record_max` ...; `surv_shift`/`phase_is_machine`; `F17_eq_18`), but not
  derived one end from the other."
- b27. Nested next-opening formula (L405-413). "kernel-checked as a theorem abstract in the machine
  (`AnchorChain.hop_zero`/`hop_iter`/`hop_one`); script-verified equal to the walk at every column on full
  periods `{5,7}`..`{5..19}`."
- b28. `D_g = A_kill(M -> g)` (L419-426). "script-verified 7 for 7 by vehicles built four rounds apart in
  different languages; identity by argument, not kernel-checked."

Section C:
- b29. Phase saturation (L436-445). "proved (two lines); gated sound against the project's ENTIRE
  realised-word record (37 words at five steps, none wrongly zeroed; 0 false kills on all 291,675 realised
  m37 4-tuples)".
- b30. Alternation ceiling (L451-457). "script-verified, gated; `A_kill(47->53) = 5` sat EXACTLY at its
  ceiling."
- b31. Literal cap (L464-472). "KERNEL-CHECKED both ways (`LiteralCap.no_run_seven`, `s_eq`,
  `literal_chain_le_six`, `cap_six_classes_sharp`; `LiteralCapTable.cap_table_maximal`,
  `cap_table_realized`, `cap_spectrum_counts`); script-verified against every prime `<= 5000`, 0 mismatches."
- b32. Polignac cap (L479-483): "12 is the absolute ceiling over all Polignac configurations, for every
  gear, forever." "kernel-checked (`PolignacCap.lean`, `cap_gcd_*`, `capOf_le_twelve`); each cap sharp."
- b33. Bare-word uniform cap (L489-503): "`L_bare(M) <= PSORD(q' mod 210) <= 5` at EVERY machine". "PROVED
  (two lines + a 48-class enumeration); KERNEL-CHECKED (`BareAlt.bareAlt_inadmissible_iff`, `S_card = 28`,
  `psord_le_five`, `psord_ne_four`, `psord_eq_one_iff/_two_iff/_five_iff`, `fitsB_of_open`,
  `open_of_gapWord`, `no_bare_run`), instantiated at m23/m37/m41/m43"; also "`c in S <->
  LiteralCapTable.capC c <= 3`".
- b34. Decomposition `L = max(L_bare, L_pad)` (L509-518). "theorem (trivial) + measured row; `L_pad(47) = 3`
  measured".
- b35. Spectrum bound on `L` (L523-534): "`L(M) <= 2 F(M+q')/q' + 1`". "PROVED, unconditional given R68 and
  T3; script-verified at 12 corpus machines (173 gates) and 165,584 counterfactual machines with ZERO
  violations".
- b36. EXPCAP and the sub-machine lemma (L543-549). "proved; asserted numerically at every `(M, m)` cell at
  m11..m53."
- b37. CORRCAP (L555-564): "`4, 2, 3, 5, 25, 25, 11, 5` at 19->23 .. 47->53 and INFINITE from 53 -> 59 on".
  "script-verified by an explicit automaton on the `35 x 3` corridor states with cycle detection".
- b38. Uniform alternation order `A_relax <= 5` (L570-582). "script-verified over all 48 classes and
  cross-checked by a direct sweep of every prime `q' < 20000` with all gears to 100 ... Kernel-checked as
  `AlternationOrder.ps_min_le_five`, `ps_min_five_iff`, `ps_min_counts 24/16/2/6`, `ps_max_eq_capC`."
- b39. Killer profile (L591-605). "measured, exact CRT decisions at m19..m41; every extension refuted at the
  full machine, 0 undecided, 0 realised; cover-only verdicts at m19/m23 re-derived by a direct period scan."
- b40. Length of the longest legal word as a density statistic (L611-620). "measured (exact censuses, exact
  CRT decisions, one model used as an instrument)."
- b41. Exact null for `L` (L627-638). "script-verified exact (two independent routes agreeing to three
  decimals); the m41..m47 rows are labelled PROXY."

Section D:
- b42. The involution M0 (L649-656). "kernel-checked for one gear at any period (`Mirror.mirror_gear`),
  instantiated at m11 (3 gears) and m29 (8 gears)."
- b43. Antipodal columns open at every machine (L661-669). "KERNEL-CHECKED (`Mirror.antipode_open`; five
  lines, no residues ...)".
- b44. Self-mirror stretch: address, span, parity (L674-685). "proved; verified against the exact
  full-period `W_j` census at m11..m29 for every `j <= 12` - the odd column is exactly `{g_j*}`, no
  exceptions. The counting half kernel-checked (`Mirror.even_card_involution`, `window_count_even`,
  `adjacent_equal_even`, `none_of_at_most_one`)."
- b45. Self-mirror stretch never word-legal at depth `>= 3` (L691-699). "proved (elementary) +
  script-verified at m11..m23, `J = 2..7`, 185 assertion gates."
- b46. Mirror on records and in transfer coordinates (L704-714). "proved (one line) + script-verified on all
  24 exact record stretches on file (150 gates), partner always a DIFFERENT column; the two `F_2(59)`
  maximisers are an exact mirror pair ... kernel-checked as `CrtSlots.mirror_59`".
- b47. Word reversal and the fixed-point criterion (L719-730). "proved; gated on the exact 4-tuple
  dictionaries at m23/29/31/37 ... and on the two CRT TRANSFER supersets".
- b48. `F_2 >= 2 d_0` and `d_0` (L735-741). "theorem + closed form; gated at 15,217 counterfactual
  machines."
- b49. Full symmetry group is `Z/2` (L747-756). "proved + brute-forced over all 92,400 affine maps at m11
  and all `2P` rotations and reflections at m11/m13."

Section E:
- b50. Column 0 always an opening; the sharing law (L765-770). "elementary; asserted at every machine."
- b51. Tooth-sharing pinning (L775-783). "proved (elementary); script-verified 60/60 twin pairs to 2000.
  General form (R6): slot `k` is struck by both `q` and `q'` iff `36k^2 = 1 (mod qq')`."
- b52. Corridor and its completeness (L789-798). "kernel-checked (`Corridor.exposed_iff_mem`,
  `endpoint_law`, `adjacency_law`, `forbidden_pairs_count` - 294 of the 1,225 gap pairs mod 35 jointly
  infeasible, `no_chain_of_forbidden`); completeness lemma script-verified."
- b53. Corridor law: adjacent equal padded links forbidden for 12 of 24 classes (L803-811). "KERNEL-CHECKED
  (`TierA.equal_padding_forbidden_classes`, `_card = 12`, `padding_shape_dichotomy`,
  `no_adjacent_equal_padded`)."
- b54. Corridor resonance (L817-823). "measured (full-period exact counts, five machines)."
- b55. Depth-sum identity (L830-840). "PROVED (one line ...) + script-verified exact at m11..m29 for all `g
  = 1..64`; both halves kernel-checked at m13 (`DepthSum.window_depth_unique`, `depth_partition`,
  `depth_sum_at_13`). PRIOR ART: this is Holt, arXiv:2502.20470, Corollary 1".
- b56. Paired Holt recursion (L846-856). "script-verified at four rungs including the full WORD-census level
  ...; paper proof elementary."
- b57. Record's shape and genealogy (L861-872). "script-verified; every record column re-verified at its own
  machine."
- b58. Dictionary-monotonicity (depth-0) lemma (L879-888). "PROVED (elementary) + script-verified at seven
  pairs and arities 2,3,4,5. PRIOR ART (cite it): Ziller 2020, arXiv:2007.01808, Prop. 2.7 is the one-class
  arity-1 case".
- b59. Inflation-onset law (L894-902). "measured (refined form 31 of 31 across six output arities and two
  screens; the simple form 16 of 25); causal version 8/8".
- b60. Walk screen (L909-915). "proved sound; asserted at every step that no realised tuple is removed."
- b61. Two-`n` gap reordering (L920-929). "PROVED; prior art checked and recorded as KNOWN IN MECHANISM
  (Langevin's lex-successor theorem; Fried-Sos)."

Section F (first entry only, in range):
- b62. Horizon theorem and layer law (L940-943). "session-proven (in the \"Established laws\" list)."

## c. UNEXPLAINED REGULARITIES

- c1. L904-906: inflation-onset law, "refined form 31 of 31 ... causal version 8/8"; "not proved; the
  mechanism is closure failure x phase saturation x a near-constant factor (`onset/Y_5` in a band of width
  0.042 at the four largest machines) and the third factor is unexplained."
- c2. L288-291: "`|eps| <= s_min` MEASURED 14/14 at literal cells ...; `max |eps| = 4` along maximising
  chains over 12 cells"; "`eps = O(1)` is a CANCELLATION, not a smallness (`d = 27`, `g_out = 28` at m31)"
  (L285); "unproved in every direction."
- c3. L296-297: "At every other machine m11..m37 the `F_3` maximiser's middle is not a legal letter of any
  class."
- c4. L459-461: "At every step whose ceiling is 2 or 3 the answer is `ceiling + 1` and the lifting word is
  PADDED ... Four steps, recorded as a pattern, not a law."
- c5. L592-598: the killer profile "is BIMODAL and EMPTY IN THE MIDDLE"; "No extension at any machine was
  attributed to the open constraint of a gear above 7."
- c6. L613-619: an independent-letter model "predicts the longest legal run to WITHIN ONE UNIT at every
  scanned machine"; "the free screens ... are exactly ONE LENGTH too generous at 7 of 8 next-prime cells (`V3
  = V4 + 1`)"; "the COUNT of legal runs ... collapses at the top: 4 against 279 at m29".
- c7. L632-633, L640-642: "Dependence between consecutive gaps is the residue, factor 0.43-1.00, NOT monotone
  in the machine"; "at m19 the order-1 null moves only 3% of the way, so the dependence that limits `L` there
  is beyond lag 1."
- c8. L817-821: "The slot-separation autocorrelation of big-gap left endpoints is `3.2-4.4x` flat at
  separations 35, 70, 105 ..., and separation 70 exceeds separation 35 at every machine; ... the SAME classes
  are rich at every machine (m17/m19: `10,12,17,18` in an exact four-way tie)." A closed form is cited
  (L824-826) with "one modelling step" (L827).
- c9. L861-866: "Of the 132 stretches attaining `F_j` at m19/m23/m29 ..., ZERO are literal and ZERO are
  qualifying"; "at 7 of 8 steps the ancestor stretch is a RUNNER-UP ..., at 7 of 8 its largest gap was itself
  merged one machine down"; "For the `F_J` records the largest gap is merged one machine down in 12 of 12."
- c10. L149-151: the sparing threshold is sharp - "`4, 6, 6, 8, 10` at m11..m23 - exactly the smallest
  realised legal letter each time."
- c11. L493: "`PSORD` = 1 on 24 classes, 2 on 4, 3 on 14, never 4, 5 on `{37,53,83,127,157,173}`" (kernel
  `psord_ne_four`; no reason written).
- c12. L805-806: "a perfect DICHOTOMY: the equal shape `(1,1)` is infeasible iff both unequal shapes
  `(1,2)`/`(2,1)` are feasible" (kernel `padding_shape_dichotomy`; no reason written).
- c13. L579-580: "adding gears 11, 13 refutes nothing further (60/60 and 720/720 refinements stay at 5)."
- c14. L511-512: "`L_pad = 0,0,0,1,1,1,2,2,2,2,3,3` at m11..m53 - it takes every value 0..3 and it GROWS."
- c15. L547-548, L551-552: `EXPCAP` row against `L`; "`EXPCAP - L` is NOT bounded along the ladder (16, 11,
  8, 18 at m37/m41/m43/m53). The exposure half over-caps `L` by an arithmetic-selected amount."
- c16. L743-744: "the ONLY depth-2 failure of (D) in 14,616 exhaustively enumerated machines is exactly this
  stretch (`d_0 = 25` against `F = 26`)."
- c17. L307-308: "`Phi(12,37) = 39` and `Phi(37) = 48` each rest on ONE occurrence (a mirror pair); with that
  one stretch removed par trading holds at the padded letter too (`eps = +3`)."
- c18. L530-531: the (PARITY) spectrum bound is "TIGHT at m11, m13, m29".
- c19. L622-624: "the next prime is USUALLY but not always the maximising gear (m23: `L_31 = 2 > L_29 = 1`;
  m37: `L_53 = 3 > L_41 = 2`)".

## d. OWNER'S WORDS

- none marked as the human's in lines 1-946. The vocabulary block (L12-19) is headed "VOCABULARY." with no
  attribution in this document. L8-10 refers to "the brief" ("The round-29 section-view results named in the
  brief ... are harvested here as well because the brief names the scripts by name"); the brief's author and
  words are not given.

## e. CLOSINGS

All from the LIMITS and STATUS fields of the law entries (this file's own list of refuted claims lies after
line 946, outside the range).

- e1. L157-158 (sparing threshold): "`F(M) >= s_min` at every machine from m11 on and `F/q'` grows to 2.5 by
  53->59, so every stretch that matters is above the threshold." Class (i).
- e2. L169-170 (multiplicity): "gated NEGATIVE attached - the multiplicity does not decrease with `k`, so the
  count alone can never bound `L(M)` (see REFUTED list)." Class (ii).
- e3. L189-190 (merge law): "one-step - it consumes an `F_2` and a qualifying spectrum and produces neither,
  so rungs do not chain without a fresh input." Class (ii) (argument).
- e4. L206-208 (word-legal criterion as a route): "because `Q*_max` EQUALS `F(M+q')`, \"the word-legal
  criterion certifies (D)\" is the same statement as \"(D) holds\"; the margins are (D)'s true margins, not
  slack to exploit." Class (ii).
- e5. L241 (R89): "it moves the open question, it does not close it - `L(M)` bounded is still open."
  Statement. Nearest class (iii).
- e6. L276-277 (peel bound): "does NOT reach `J >= 4` - the free reduction gives only `2F_2 - q'`, short by
  exactly `F_2 - a` (R55's 2F wall)." Class (ii).
- e7. L288 (`|eps| <= s_min`): "REFUTED 10/16 at padded cells". Class (i).
- e8. L302-304 (`F_3` wall): "labelled as arithmetic luck per step, not a law." Class (iii).
- e9. L318-320, L324-326 (spectrum-plus-depth): "both failures (29->31 by -11, 47->53 by -6)"; "circular
  below m59 - the `F_J(M)` values are exhaustive only because of deletion-ladder caps taken from `F` at
  machines ABOVE the step (Constructor r29 self-correction". Class (i) and (ii).
- e10. L339 (deletion ladder): "circular if used to bound the very quantity it takes as input at `j = 2`."
  Class (ii).
- e11. L381-382 (saturation): "the compliant regime is PROVABLY DISJOINT from the consecutive chain the
  route needs (`q' < F(M)` always along the ladder)." Class (ii).
- e12. L415-416 (nested formula): "exponential in layers as a flat/nested form (`prod(1+D_g)` terms); the
  scan form is quadratic." Class (iv).
- e13. L428-429 (`D_g` bounded): "OPEN - Formalist's honest boundary: \"a run alternates freely; `D_g` is a
  fact about lower gap SIZES\", not an algebraic consequence." Statement. Nearest class (iii).
- e14. L447-448 (phase saturation as extra information): "it IS the corridor condition mod 35 by CRT, so it
  adds NOTHING to a corridor-built abstraction - it answered ZERO of the 27,197 superset-YES queries the
  41->43 loop asks." Class (i).
- e15. L459-461 (alternation ceiling + 1): "recorded as a pattern, not a law." Class (iii).
- e16. L474-476 (literal cap as a cap on killed runs): "\"killed runs are bounded by 6\" is FALSE. Also: the
  cap is NOT a density fact - over all 1,225 `(t,s)` pairs mod 35 the run spectrum reaches 140." Class (i).
- e17. L505-506 (bare cap as a cap on `L`): "At m37/m41/m43 `PSORD = 1` while `L = 2`; at m53 `PSORD = 2`
  while `L = 3`." Class (i).
- e18. L522, L536 ((B) as posed): the heading reads "the theorem that retired (B) as posed"; "`L` is
  `O(F/q')`, not `O(1)`". Class (ii) (theorem b35); no instance of unbounded `L` is quoted.
- e19. L551-552 (exposure half): "`EXPCAP - L` is NOT bounded along the ladder (16, 11, 8, 18 at
  m37/m41/m43/m53)." Class (i).
- e20. L557-562 (small gears capping depth): "INFINITE from 53 -> 59 on"; "Since `F/q'` grows without bound,
  NO FIXED SET OF SMALL GEARS CAN EVER CAP THE ORDER AGAIN." Class (i) and (ii).
- e21. L584-588 (`A_relax` as the order): "`A_relax` tests ONE candidate cycle. `N(M)` ... is
  `2,2,2,3,2,3,4,3` at m11..m37 and `3` at m41, and the extra order is bought by a PADDED cycle". Class (i).
- e22. L658, L701, L753-754 (mirror): "`Z/2` and nothing more"; "buys ONE UNIT (a factor of two), never
  four"; "there is no mod-4 version to hope for from any symmetry of the machine." Class (ii) (proved and
  brute-forced, L755-756).
- e23. L716 (mirror on records): "no inequality on `Q*_J` or `F_J`." Class (ii) (span-preserving map).
- e24. L732: "word reversal is the SAME involution, not a second one (r28 self-correction)." Correction;
  class (ii).
- e25. L772 (sharing law): "a count, not a position." Class (iv).
- e26. L785-786 (tooth-sharing): "honest negative already recorded - the wasted strikes land on
  already-decided columns, so tooth-sharing COUNT alone gains only `O(T(y))` per window." Class (iv).
- e27. L839-840 (depth-sum identity): "PRIOR ART: this is Holt, arXiv:2502.20470, Corollary 1 specialised to
  one constellation - the novelty label was wrong, the identity and the derivation stand." Class (iii).
- e28. L855-858 (paired Holt recursion): "Correction on record: the `q' - 2j - 2` diagonal is a consequence
  of Holt's point count in his 2025 general dynamics"; "population dynamics, not extremes." Class (iii).
- e29. L869-871 ("records do not recruit records"): "FALSE in the spectrum sense (1 of 8), TRUE in the depth
  sense (7 of 8). Ancestor RANK ... is 8-219, so ancestry is not deterministic by any top-`k` statistic."
  Class (i).
- e30. L886-891 (depth-0 lemma novelty): "PRIOR ART (cite it): Ziller 2020, arXiv:2007.01808, Prop. 2.7 is
  the one-class arity-1 case, framing attributed to de Polignac 1849"; "the two-class arity-`m` statement
  with its sharp hypothesis is the delta." Class (iii).
- e31. L928-933 (two-`n` gap reordering): "prior art checked and recorded as KNOWN IN MECHANISM (Langevin's
  lex-successor theorem; Fried-Sos)"; "CLOSED LINE. Over 60 admissible re-choices of the teeth the count
  stays `2n = 8` while `F` ranges over `[10,18]` - the coordinates discard exactly the arithmetic `F`
  depends on." Class (i), with outside names attached.
- e32. L945 (horizon theorem): "an existence/attribution statement, not a positional one." Class (iii).
- e33. L141-143 (CSP): "the cover half's cost is `2^{|Y|}` in the worst case; shallow queries are the DEAR
  end and deep queries the cheap end (Constructor r28, \"the opposite of the intuition this project carried
  for five rounds\")." Class (iv); the quoted clause records a reversed expectation.
- e34. L52, L65, L76, L84, L97, L119: the single-gear laws each end "says where alignments CAN occur, not
  which of them the old machine realises" / "a condition on ONE gap" / "the alphabet, not which letters occur
  as gaps of `M`" / "necessary only" / "grammar only" / "a lower bound on spacing, not on how many spacings
  chain." Statements of scope; nearest class (iii).

## f. LOOSE ENDS

- f1. L221-222: Kleene identity - "The identity itself is not kernel-checked."
- f2. L224-225: "the open part is a closed form for `h` valid at every machine."
- f3. L241: "`L(M)` bounded is still open."
- f4. L291: par trading - "the six failures all carry the padded letter `q'`; unproved in every direction."
- f5. L304-305: "Prediction on record: `F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)`, `F_3(47)`'s
  `(28,33,84)` have non-legal middles, so the law holds there." No outcome line follows in the range (the
  increment law's corpus row is in Document 2, L385-386).
- f6. L396-397: phase-reduction record law at machine 17 - "not derived one end from the other."
- f7. L426: "`D_g = A_kill`" - "identity by argument, not kernel-checked."
- f8. L428: "`D_g` bounded is OPEN".
- f9. L518: "`(35,71,35)` undecided at `6e7` nodes".
- f10. L520: "nothing on record bounds `L_pad`."
- f11. L538-540: the chain closes whenever "`8F <= q'^2 - (F_2 - F + 12) q' + 16` - true at 8 of 13 corpus
  steps, failing only at the five small ones. `c_A = 4` is a LITERAL-letter constant, so the closure is
  conditional on the open (A-pad)."
- f12. L600-602: "where a proof of `L` bounded must go ... every OTHER extension is refuted by the cover half
  in its purest form (an `F_J`-type statement about `M`'s blocked runs, not a teeth statement about `q'`)."
- f13. L607-608: "m43 and m47 killer profiles NOT delivered (priced, next-round items); 2 at m37 and 10 at
  m41 remain unattributed".
- f14. L638: "the m41..m47 rows are labelled PROXY."
- f15. L642: "the dependence that limits `L` there is beyond lag 1."
- f16. L687-688: the mirror lever's "INSTANTIATION at a machine is built only at m11".
- f17. L758: "a finer parity must come from something that is NOT a symmetry of the opening set."
- f18. L800: "`n <= 3` for completeness (`n <= 5` claimed in one place with the `q <= 2n` bound)."
- f19. L813-814: the corridor law "marks 41->43 as the first step with no obstruction of any kind."
- f20. L827: corridor resonance - "the closed form has one modelling step (columns independent given their
  phases)."
- f21. L842-843: depth-sum - "the glue (the `Finset` re-indexing between period window starts and residues)
  is the only kernel step still missing."
- f22. L904-906: inflation-onset law - "not proved; ... the third factor is unexplained."
- f23. L874-876: "`F(M+q')` is scan-free exactly when the record is carried at depth `>= 3` ...; at short
  words the flank order statistic `Phi(w)` is a scan quantity."
- f24. L353-355: "A soundness trap is on record: with `r >= 2` the survivor-count lower bound is not
  monotone, so the walk must stop on its RUNNING MAXIMUM."

## g. CONSTRUCTION ARGUMENTS

- g1. L39-44: "Since `gcd(P, q') = 1` the map `j -> -u' - jP mod q'` is a bijection of `Z_{q'}`: the `q'`
  copies realise every deletion phase exactly once, and each opening of `M` is deleted in exactly 2 of the
  `q'` copies (one per tooth)." Stopped at L52: "says where alignments CAN occur, not which of them the old
  machine realises."
- g2. L55-57: "two consecutive openings of the lower machine are both struck by gear `g` at some phase iff
  their gap is `0` or `+-d_g mod g`". Stopped at L65: "a condition on ONE gap; says nothing about whether a
  longer run is realised."
- g3. L68-70: "the residues by which two struck openings can differ ARE the literal alphabet, and the smaller
  is `~q'/3`." Stopped at L76.
- g4. L79-80: "Consecutive struck openings sit on `{+-c} mod q'`, so every interior gap of a struck run is
  `0`, `+2c` or `-2c mod q'`." Stopped at L84: "necessary only; the cover half (everything else in the
  stretch blocked) is separate."
- g5. L87-91: "the NONZERO-class spacings of an aligned run STRICTLY ALTERNATE ... Two equal nonzero classes
  in a row would need `3c` or `-3c in {+-c}`, i.e. `q' | 2` or `q' | 4`." Stopped at L97: "grammar only; the
  sizes and the cover half are elsewhere."
- g6. L100-101: "if column `x` is struck then `x+1` is not, because `d_g = 2u = 3^{-1}` and `3^{-1} = +-1 mod
  g` would force `g | 2` or `g | 4`." Stopped at L107: "one gear at a time."
- g7. L110-115: "Every nonzero-class spacing is `>= a = 2u'`; every padded spacing is `>= q'`"; "two
  consecutive deletions inside one lap are at least `q - 1` apart, and that is tight". Stopped at L119.
- g8. L122-123: "at most `~3L/q'` aligned strikes in an interior span of `L`, closed form, every gear,
  forever." Stopped at L127: "saturated only at m11->13 and m19->23; one below elsewhere."
- g9. L130-135: a tuple occurs "iff there is a phase vector `(a_q)`" meeting the open and cover constraints;
  "the period never appears." Stopped at L141-143.
- g10. L146-149: "if its span is `< s_min(q') = min(a,b)` then `|X u (X+s)| = 2(j+1)` and all `2(j+1)`
  hitting copies are distinct". Stopped at L157-158: "every stretch that matters is above the threshold."
- g11. L161-164: a run is struck entirely in 0, 1 or 2 copies according to its word. Stopped at L169-170:
  "the count alone can never bound `L(M)`".
- g12. L177-181: "Every gap of `M + q'` is either a gap of `M` or the merge of a MAXIMAL run of consecutive
  `M`-openings all struck by `q'`." Stopped at L189-190.
- g13. L194-197: "legality gives a tooth assignment, hence a residue `r mod q'` putting every interior on a
  tooth; the joint period is `P(M) q'` with `gcd(P(M), q') = 1`, so SOME translate of the stretch sits at
  that residue and has all its interiors struck". Stopped at L206-208.
- g14. L213-215: "`K` is nilpotent of index `k_max`, so `K*` is a finite sum, but the identity names no
  truncation depth". Stopped at L224-225.
- g15. L229-231: "the `J-2` middles of a word-legal `J`-run are a realised legal word ... (legality
  constrains only the middles)." Stopped at L241.
- g16. L244-247: "A padded middle leaves the tooth fixed, a literal middle flips it ... A LITERAL even-`J`
  chain therefore starts and ends ON THE SAME TOOTH". Stopped at L254: "a padded middle breaks the parity
  bookkeeping."
- g17. L257-262: in a literal run the middles alternate between class `a` and class `b`, so the middle sum
  is `>= k q'`; "why the deep layers are the CHEAP ones." Stopped at L265: "literal middles only."
- g18. L268-272: "Deleting either flank of a word-legal `J`-run leaves a word-legal `(J-1)`-run ... `Q*_3 >
  F_2 + s_min` FORCES min flank `> s_min`." Stopped at L276-277.
- g19. L282-285: "`Delta_J = O(1)` uniformly in `J` is exactly \"`eps` is `O(1)` per letter AND `L(M)` is
  bounded\""; "`eps = O(1)` is a CANCELLATION, not a smallness". Stopped at L288 and L291.
- g20. L294-296: "`Phi(q') + q' <= F_3(M)` trivially. At m31 it is EQUALITY ... the old machine's depth-3
  record has the padded letter as its middle." Stopped at L302-304: "a residue event with base rate `3/q'`,
  so it WILL recur".
- g21. L311-314, L320-322: emptiness is upward closed, so the record is bounded by the old spectrum to depth
  `A_kill + 1`; "one extra unit of `A_kill` admits one more level of the `F` ladder, costing 7-16 units,
  while the budget gains only `q' - q'_prev` (4 to 6)." Stopped at L318-320 and L324.
- g22. L329-335: "by CRT choose the phase tuple that puts interior `i` on a tooth of gear `q'_i` - all `j-1`
  interiors die at once"; "`r` new gears buy `r` rungs of the `F_j` ladder, one designated strike each,
  because the `r` phases are independent." Stopped at L339.
- g23. L342-345: a maximal run of `M'`-openings "is exactly a pair (run of consecutive `M`-openings, phase
  tuple)". Stopped at L353-355.
- g24. L358-364: "Between two aligned runs there is EXACTLY ONE surviving opening (any other would itself be
  struck, contradicting maximality)." Stopped at L370-371: "\"one more order of history per skip\"."
- g25. L374-376: "No chain of two or more strikes can exist (its interior gap would need to be `>= q-1 >
  F(M)`), and every adjacent pair of old gaps IS merged somewhere (each opening is struck in some lap)."
  Stopped at L381-382: "PROVABLY DISJOINT from the consecutive chain the route needs".
- g26. L385-388 and L400-402: the record of the next machine as a maximum over `g` phases on one lower
  period; "mapping residues by `d^{-1}` turns \"`{r, r+d}` for some `r`\" into \"two adjacent values\"".
  Stopped at L396-397.
- g27. L405-408: "`nextG x = nextM^[k+1] x` when the first `k` lower openings after `x` are hits and the
  `(k+1)`-st is not." Stopped at L415-416.
- g28. L419-422: "both count co-deletable runs of consecutive `M`-openings, and word legality (\"prefix-sum
  range `<= 1`\") IS \"all in one two-class set\"." Stopped at L428-429.
- g29. L436-440: "If `FREE_q(X)` is empty for some gear `q <= y`, the word has NO occurrence anywhere.
  `|FREE_q(X)| >= q - 2k`, so only gears `q < 2k` can fire". Stopped at L447-448.
- g30. L464-467: a literal chain "never has more than 6 members, for every gear forever". Stopped at L474:
  "Padded runs escape it".
- g31. L479-481: "12 is the absolute ceiling over all Polignac configurations, for every gear, forever."
  Stopped at L485-486: "literal chains; gear 3 FILTERS the candidate list rather than breaking a run".
- g32. L489-492: "A BARE word ... is forced by T3 to be one of the two alternations, and a realised word's
  prefix-sum offsets are OPENINGS of `M`, so they fit inside the exposed set of every gear ... Hence
  `L_bare(M) <= PSORD(q' mod 210) <= 5` at EVERY machine". Stopped at L505-506: "bounds `L_bare`, NOT `L`
  ... The deep words there are provably not bare."
- g33. L526-528: "class minima are `a`, `b`, `q'`; T3 makes two consecutive nonzero letters sum to `>= q'`;
  the attainment theorem gives `span <= G - 2`". Stopped at L536: "`L` is `O(F/q')`, not `O(1)`".
- g34. L543-545: a word survives phase saturation at `M` iff at the sub-machine `{g in M : g <= 2m+2}` "(a
  gear `g` has `g` translates and the `m+1` points forbid at most `2(m+1)` of them)." Stopped at L551-552.
- g35. L558-562: "padded letters step by `j q' mod 35` and `gcd(q',35) = 1`, so once `F/q'` is large the
  steps fill `Z_35` and the corridor acquires a cycle"; "NO FIXED SET OF SMALL GEARS CAN EVER CAP THE ORDER
  AGAIN." Stopped at L566-567: "the term that makes it infinite is the ALPHABET SIZE `~3F/q'`".
- g36. L572-576: "proved by phase saturation at gears 5 and 7 alone, so the whole statement is a function of
  `q' mod 210` with no machine in it"; litcap "MAXIMISES over starting letters, the order MINIMISES". Stopped
  at L584: "`A_relax` tests ONE candidate cycle."
- g37. L586-588: padded 2-cycles "die at order 3 because T3-TRANSPARENCY IS NOT T3-LEGALITY once the run is
  long enough to see two literal letters." Stopped there.
- g38. L600-602: "The corridor `{5,7}` bounds exactly the pure-alternation family; every OTHER extension is
  refuted by the cover half in its purest form". Stopped at L607-608 (profiles not delivered at m43, m47; 12
  unattributed).
- g39. L628-631: the legal-class probability is 0.19-0.39 of `3/q'` "because gap values pile up below the
  smallest legal letter and `p0 = 0` at seven of eight machines." Stopped at L632-633: the dependence factor
  is "NOT monotone in the machine."
- g40. L649-652: "Column `k` is struck iff some gear divides `6k-1` or `6k+1`, which is invariant under `k ->
  -k`. So the machine's opening set is exactly closed under negation". Stopped at L658: "`Z/2` and nothing
  more".
- g41. L661-665: the antipodal column "is a tooth only if `3 = +-1 (mod q)` - impossible for `q >= 5`."
  Stopped at L671: "one column (plus its mirror); it is where the machine's gaps are SHORTEST."
- g42. L674-679: "`N` odd gives exactly ONE self-mirror run per depth"; "`W_j(g)` is EVEN for every `g` of
  the wrong parity with NO computation". Stopped at L687-688.
- g43. L691-698: the self-mirror run is never word-legal at `J >= 3`, so "\"at most one word-legal `J`-run
  exceeds the budget\" proves there are NONE, unconditionally." Stopped at L701: "buys ONE UNIT (a factor of
  two), never four".
- g44. L708-710: "maximisers come in pairs, so a search that has found one maximiser is provably incomplete
  and the partner's address is `P - k - s`". Stopped at L716.
- g45. L719-724: "realisability is reverse-invariant - kill words included, since both the openings and the
  teeth are negation-symmetric." Stopped at L732.
- g46. L735-737: "By the mirror the two gaps around column 0 are `(d_0, d_0)`, so `F_2 >= 2 d_0` at every
  symmetric two-tooth sieve." Stopped at L743-744.
- g47. L747-754: only `c = +-1 mod P` preserves adjacency of openings, so a parity lever "is worth EXACTLY
  ONE UNIT". Stopped at L758.
- g48. L765-767: "Gear `q` strikes `+-6^{-1} mod q`, never 0, so column 0 is an opening at every machine";
  "sharing moves WHERE the waste lands, never HOW MANY survive." Stopped at L772: "a count, not a position."
- g49. L775-780: a twin gear pair carries the same tooth value, so "every twin gear pair wastes at least two
  strikes per window on already-dead columns, deterministically, at every level." Stopped at L785-786.
- g50. L790-793: "A shape with `n` openings can be blocked by gear `q` only if `q <= 2n`, so for `n <= 3`
  openings the mod-35 test IS the entire corridor". Stopped at L800.
- g51. L803-806: two adjacent equal padded links need "a 3-term AP inside `E_35`. This is IMPOSSIBLE for
  exactly the 12 classes". Stopped at L813-814: "marks 41->43 as the first step with no obstruction of any
  kind."
- g52. L846-852: `coef(w)` is "position-free, so the map is linear with universal coefficients"; "the paired
  system contracts TWICE as fast per unit of word length." Stopped at L858: "population dynamics, not
  extremes."
- g53. L861-864: "the attaining shape is always two near-maximal flanks with the machine's SMALLEST gaps
  interior - which the interior floor `>= 2u'` forbids exactly." Stopped at L870-871 and L874-876.
- g54. L879-881: a realised `m`-tuple survives adding a gear "because the pattern forbids at most `2(m+1) <
  q'` phases and CRT supplies a lap with an admissible one." Stopped at L890-891.
- g55. L909-911: "Every point of the transfer's WALK - the struck interiors included - is an `M`-opening, so
  the WHOLE WALK must have an admissible phase at every gear". Stopped at L917: "2.4-11.7% of the superset."
- g56. L920-925: "CRT-lex order IS the mixed-radix odometer and `d_i = 2` at every gear because the teeth are
  NEVER adjacent (adjacency needs `3 = +-1 mod q`)." Stopped at L931-933: "CLOSED LINE."
- g57. L940-941: "Gears `< y` decide the open interior `(y, y^2)` exactly; the top gear's unique acts are
  boundary only." Stopped at L945: "an existence/attribution statement, not a positional one."

---

# Counts (items as numbered above)

| Document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1. harvest_archive.md L2832-3687 | 39 | 33 | 18 | 2 | 118 | 50 | 30 |
| 2. harvest_lanes.md L1-1542 | 63 | 93 | 36 | 2 | 91 | 36 | 60 |
| 3. harvest_shared.md L1-946 | 53 | 62 | 19 | 0 | 34 | 24 | 57 |
| Total | 155 | 188 | 73 | 4 | 243 | 110 | 147 |

Note on the e count for Document 1: items are e1-e103 with three inserted items e72b, e72c, e72d, then
e104-e115, giving 118.

LANE 31 COMPLETE
