# research/proof/square_vector.md

## Objects

- a1. Phase vector (L7-10, L27): "the real phase vector `(q^2 mod g)`"; "the phase vector is a square in
  every coordinate, a set of density `2^{-pi(q)}`"; phase `r_g = q^2 mod g`.
- a2. Strike rule (L28): "Gear `g` strikes offset `i` iff `r_g = -6i` or `r_g = 2 - 6i (mod g)`". In the
  experiment's form (L77-78): "gear `g` strikes offset `i` iff `i = (2 - r_g) u_g` or `-r_g u_g (mod g)`".
- a3. The bar (L29-30): "a gear can never touch an offset at which both `-6i` and `2 - 6i` have odd index
  (are non-residues). That is the bar (P6)".
- a4. Islands (L30-31, L73): "the islands are precisely the offsets barred at gears 5 and 7 at once";
  island set `I = {i : 1 <= i < d, i mod 35 in {5,10,12,17}}`, `m = |I|`.
- a5. `chi_g(i)` (L36-37): "`chi_g(i) in {0, 1, 2}` counts how many of `-6i`, `2 - 6i` are nonzero squares".
- a6. Strike-set shape (L43-44): "two classes at the fixed separation `d_g = 2 x 6^{-1}`, the phase sliding
  freely over the `(g-1)/2` squares".
- a8. Reachability modulus `M(i)` (L55-57, L225-228): "which gears can reach island `i` is a condition on
  `g` modulo `lcm(24 i, 8 |3i - 1|) ...`, and after cancelling squares it is a condition modulo
  `8 rad(3 i (3i - 1))`"; "reachability of island `i` is decided by `g` modulo the lcm of the two conductors".
- a9. Arc, gear set (L72-73): "the arc `d = 2 x 6^{-1} (mod q_0)`, the gear set
  `G = {primes g : 7 < g <= q_0}`".
- a10. The four kinds of phase vector (L80-85): REAL ("`r_g = q^2 mod g` for an integer `q` coprime to 30 ...
  one integer's square at every gear"), LS locally square ("`r_g` independent uniform on the `(g-1)/2`
  nonzero squares mod `g`"), RANDOM ("independent uniform on the `g - 1` nonzero residues"), LS-INERT ("LS
  at every gear below `q_0`, and `r_{q_0}` set to the real machine's value `0`"). REALNEAR (L213): "the same
  for primes `q_0 < q <= 20 q_0`".
- a11. Measured quantities (L89-91): "open islands (islands struck by no gear of `G`), the failure indicator
  (0 open islands), the walk length `L` (first offset in `[1, d)` struck by no gear), and on a subsample the
  minimum blocking set of the struck islands (exact ILP, HiGHS)".
- a12. Cover and its CRT lift (L64-65, L160-161): "a cover `C` with phases pins `q^2` modulo
  `P = prod_{g in C} g`"; "let `R` be the CRT lift in `[0, P)`".
- a13. QR screen (L163-165): "the fraction of covers whose `R` is additionally a quadratic residue modulo
  the next `t` gears outside `C`".
- a14. Hybrids and swaps (L134, L431-433): "the hybrid 'square below `G*`, random above'"; "`SWAP-IN g` is
  unrestricted everywhere except gear `g`, which is square; `SWAP-OUT g` is square everywhere except gear
  `g`. The quoted swing is `(SWAP-IN - SWAP-OUT)/RND`".
- a15. INDEP (L292): "the parent's C10 model, `prod_i (1 - p(i))` with the exact rates".
- a16. Sifting ratio (L204, L377): "`s = log(q^2)/log(z)`".
- a17. Dispersion budget (L130, L588-589): "`Var_i(2 chi_g(i)/(g-1)) = 2/(g-1)^2`".
- a18. Phase-vector model of the opening count (L341):
  "`E[#open] = sum_i prod_{7 < g < q} (1 - 2 chi_g(i)/(g-1))`".

## Laws, each with its status

- b1. (L26-27) "`q^2` is a square" is "exactly the statement that the phase `r_g = q^2 mod g` has even
  discrete-log index - one bit per gear, `2^{-pi(q)}` of the phase space jointly". Status: stated as exact
  (group argument, L25-27).
- b2. (L35-37) "Gear `g` strikes offset `i` for exactly `2 chi_g(i)` of the `g - 1` nonzero phases"; under an
  unrestricted phase "2 out of `g - 1` at every offset". Status: stated as exact.
- b3. (L37-39) "`chi_g` averages to exactly 1 over offsets - and, by N-R5, exactly 1 over the islands as
  well for every gear above 7 - the mean strike rate is `2/(g-1)` under both laws". Status: cited to N-R5.
- b4. (L50-51) "`gcd(q, 6) = 1` gives `q^2 = 1 (mod 24)`, hence `k_0 = (q^2 - 1)/6 = 0 (mod 4)`". Status:
  stated as exact.
- b5. (L51-53) "Offset 0 needs `q^2 = 2 (mod g)`, so only gears with `chi_g(2) = 1`, i.e. Status: cited P6.
- b6. (L230-234, L692) Reachability of island `i` decided by `g mod M(i)`, exactly 1/4 of classes barred:
  `i = 12` (M = 280, 24 of 96), `i = 47` (M = 39,480, 2,208 of 8,832), `i = 82` (M = 4,920, 320 of 1,280). Status: measured, "checked against every prime gear up to 200,000", inconsistencies 0.
- b7. (L236-238) "gear `g` is barred from island 12 iff `g = 5` or `7 (mod 8)` and `(35/g) = 1` - twenty-four
  classes mod 280, the first being 13, 23, 29, 31, 109, 111, 117, 127". Status: computed, same check as b6.
- b8. (L64-65) "By N-C6/N-C7 a cover `C` with phases pins `q^2` modulo `P = prod_{g in C} g`, and `P > q^2`
  from `d = 70` on". Status: cited N-C6/N-C7.
- b9. N-S1 (L263-269): REAL and LS failure rates "`0.029653` against `0.029700`, a ratio of
  `0.9984 +- 0.0033` (`z = -0.49`)"; "less than 0.7% (95% bound)". Status: measured, 6,300,000 vectors of each
  kind, 30 machines, 5 bands.
- b11. S1 (L278-282, L694): mean open islands across the four kinds "differs by at most 3.12% at any of the
  30 machines". Status: measured.
- b12. (L281-282, L695) Minimum open-island count "identical: 0 wherever failures occur, 3 at
  `d = 1333..1345`, 11-13 at `d = 3329..3341`, in every kind alike". Status: measured, 30 machines,
  exceptions 0.
- b13. S5 (L284-287): "LSI/LS = 0.9778 pooled, a 2.2% difference". Status: measured.
- b15. (L105, L306) "The last real failure of the object is `q = 2849`, arc `d = 950`". Status: stated as
  recorded fact.
- b16. (L316-318) "the failure rate is `exp(-c m)` with `c = 0.097` from `d = 60` to `d = 800` and `0.108`
  out to `d = 1100`, which is just `-log(1 - p)` at the mean opening chance". Status: measured fit.
- b17. (L320-324) INDEP "over-predicts the simulated rate, and increasingly: by 12% at `d = 60`, 26% at
  `d = 200`, 72% at `d = 500` and 126% at `d = 800`". Status: measured, "measured here for the first time".
- b18. (L339-340) "an island `i` is open iff `q^2 + 6i - 2` and `q^2 + 6i` have no prime factor at all in
  `(7, q]` - i.e. iff the pair is a twin prime pair". Status: stated as exact.
- b19. Status: measured, 20 primes per band, 7 bands, `q = 200 .. 80,000` (L203, L345-353).
- b20. N-S4 (L386-393): with gear set and window fixed, the model reproduces the real count "to 0.03% at
  `s = 3.21` and 0.11% at `s = 3.75` - 20,000 primes each. It is 12.6% high already at `s = 2.13`"; "0.9836
  at `s = 2.67`". Status: measured (table L379-384).
- b21. N-S5 (L413-420): "The exact first moment predicts 9.90 prime failures below 6,000 against 17
  observed"; after `p -> p / 4 e^{-2 gamma}` "16.51 against 17". Status: exact rates, 778 machines (L401,
  table L404-411).
- b22. N-S6 (L458-467): "Making one small gear square, with every other gear left free, moves the failure
  rate by 5-25%, and the sign depends on the gear and on the arc"; hybrid ladder at `q_0 = 191` "0.14715
  (all free), 0.13886 ..., 0.12020 (square at 11 and 13), ..., 0.14404 (square everywhere)". Status:
  measured, paired draws, 1,000,000 / 600,000 vectors (L435-440).
- b23. (L498-500, L699) Control: "21 of 24, and the three exceptions are exactly the three covers with
  `P < q^2` (`q = 17, 23, 29`, single-gear covers of a single island)"; at a real failure with `P > q^2`
  the lift is exactly `q^2`. Status: exact ILP, 21 covers `q = 41 .. 1649`, exceptions 0.
- b24. N-S7 (L513-524, L700): "0 of 82" failing locally-square vectors at `d = 954` have a perfect-square
  lift; QR screen "82, 40, 17, 9, 7, 3, 2, 2, 0" at `t = 0..8`. Status: measured, 82 vectors in 8,000,000
  draws.
- b25. N-S8 (L526-531): "The QR screen is implied by '`R` is a perfect square', so it can never be stronger
  than the square condition, and the two must coincide once `2^t` reaches `sqrt(P) = 10^{45.5}`, i.e. at
  `t ~ 151` gears".
- b26. S7 (L538-546, L698): minimum blocking set of the struck islands agrees across REAL/LS/RND "to within
  0.4 gears in the mean". Status: measured, 3 machines x 200 vectors, exact ILP.
- b27. (L548-558, L696-697) Per-offset opening probability REAL vs LS "Identical to within 1% at every
  offset"; walk length "mean 14.562 against 14.561, median 12 against 12, `P(L <= 10)` 0.4977 against
  0.4981". Status: measured, 147,495 real and 200,000 LS vectors at `q_0 = 491`; "The same holds at
  `q_0 = 991` and `q_0 = 1571`".
- b28. (L130-132, L589) Dispersion: "gears 11, 13, 17, 19, 23, 29, 31 carry `0.0568` of a total `0.0582` -
  97.6% of it". Status: computed.
- b29. (L701) "`K(d)` non-decreasing and the failure rate decreasing along the arc ladder", 9 arcs
  `d = 60 .. 1100`, exceptions 0. Status: measured.

## Regularities whose mechanism is open

- c1. (L256-257, L273-276) The sign of the LS-vs-RND effect by band: 2.9% less at band 200 (`z = -8.16`),
  7.0% more at band 500 (`z = +8.71`). The document's account: "in a direction decided by how the bar's
  fixed class list falls on that particular arc's islands"; no rule for the sign is given.
- c2. (L446-456, L458-462) Per-gear swing signs: "at `q_0 = 191` gear 13 lowers it by 22.8% while gear 17
  raises it by 23.0%; at `q_0 = 491` gear 11 raises it by 7.8% while gear 13 lowers it by 18.6%". Called "a
  per-gear, per-arc accident"; gear 13 is negative at all four machines in the table (L449); mechanism: open
  for any sign is given.
- c3. (L463-467) The hybrid ladder "dips 18% below the free-phase value at `G* = 13` and comes back to
  within 2% of it once all the gears are square". Stated reason: "the individual effects cancel"; no
  mechanism for the dip.
- c4. (L521-523) "The failing vectors' covers use 33 to 49 gears where the adversarial optimum at that arc
  is `K(954) ~ 18` - a ratio of 1.8 to 2.7, the same range the parent measured for real failures". No
  mechanism given for the ratio.
- c5. (L281-282, L695) Minimum open-island count identical in every kind ("3 at `d = 1333..1345`, 11-13 at
  `d = 3329..3341`"), 30 machines, 0 exceptions. mechanism: open.
- c7. (L382, L392-393) `model/real = 0.9836` at `s = 2.67` (non-monotone).
- c8. (L418-420) After the correction "the corrected prediction near 14.8 against 17" - a residual left
  standing.
- c9. (L259) Band 2,000: REAL/LS = 1.49 (`z = +1.82`), LS/RND = 0.80; not discussed further.

## Construction arguments

- g1. (L25-32) "evenness forbids one thing and one thing only: a gear can never touch an offset at which
  both `-6i` and `2 - 6i` have odd index ... the whole island frame is a consequence of index parity - the
  target set exists *because* squares are even."
- g2. (L34-48) "It does not reduce the number of strikes. ... Evenness therefore redistributes strikes ...
  without removing a single one; the first moment of the number of open islands is identical for square
  phases and for free phases."
- g3. (L74-76) "Gears 5 and 7 keep their real square phases throughout and therefore strike no island by
  definition of the island set". Stopped there (a design statement).
- g4. (L85, L216-217) The top gear: "`r_{q_0}` set to the real machine's value `0` (so the top gear strikes
  `i = 0` and `i = d` only and is inert on `[1, d)`, as in the real walk)".
- g5. (L63-68) "By N-C6/N-C7 a cover `C` with phases pins `q^2` modulo `P` ..., and `P > q^2` from `d = 70`
  on, so the residue vector determines `q^2` as an integer. A locally-square vector carries no such
  constraint".
- g6. (L116-119) S2 mechanism: "with `sum_i p(i)` fixed, `P(no island open) ≈ prod_i (1 - p(i))` and
  `log(1 - p)` is concave, so spreading the per-island freeness `p(i)` - which is exactly what the bar does
  ... strictly lowers the failure probability."
- g7. (L123-126) S3 mechanism: "the failure event is decided by `K(d) ~ 6-14` gears ... over a range of `q`
  far shorter than that product the vector `(q^2 mod g_j)` is equidistributed over square vectors for any
  *fixed* small set of gears; the global constraint binds only through the CRT lift, which no *statistic of
  the vector* can see."
- g8. (L330-335) "at the real machine the gear set is `{5..q}` and the columns being sifted are `q^2 + 6i`,
  so the machine sifts exactly to the square root of the numbers it is sifting. That is the one place the
  global integer is visible". Continued L339-342 ("that expectation is exact if `q` were uniform modulo
  `prod g` - which it cannot be, since that product is `e^{q}`").
- g9. (L320-323) "Islands sharing a gear are positively correlated in openness (one phase strikes two
  classes), which makes 'every island struck' rarer than independence says." Stopped there.
- g10. (L285-287) "A random phase at the top gear places two classes mod `q_0` of which about `d/q_0` land
  in the arc and `4/35` of those on an island: an expected 0.08 extra island strikes". Stopped there.
- g11. (L526-528) "The QR screen is *implied* by '`R` is a perfect square', so it can never be stronger than
  the square condition".
- g12. (L559-562) "gear 5 alone owns two of every five path columns, so RND's `L` is shorter by 3% for a
  reason that has nothing to do with the islands". Stopped there.
- g13. (L564-568, L579-581) "The bar does not open more columns; it decides which columns are the open
  ones"; "the bar moves strikes between offsets, it does not remove them".
- g14. (L620-626) "The witness holds above `q = 2849` because covers are rare among *all* vectors at those
  arcs, and the object's own 26% handicap is not enough to overcome the exponential decay in the island
  count." Stopped there ("That is Outcome C of the pre-registration").
---

## The owner's words

- d1. (L12) "The owner's suggestion, verbatim: *'squares are even might be the culprit?'*"
- d2. (L157, L483, L532, L680-681, L749-756) "The sharp form of the owner's idea (item: the global-square
  test)" - the document's phrasing of the owner's idea as S10; no verbatim owner sentence is quoted for
  it.
- Not the owner (recorded for attribution): the obstruction "as the manager restated it" (L4-10); "as the
  brief requires" (L95); "the 'how rare' the brief asked for under

## Open leads

- f1. (L758-760) "The next interaction is unchanged from the parent's, minus one candidate explanation -
  bound the number of covers a real machine can produce". Not picked up in this document.
- f2. (L7-8, L424-425) "the honest open question is why the real phase vector `(q^2 mod g)` never realises
  one of those covers"; later "Whatever keeps the island witness alive above `q = 2849`, it is not that the
  phase vector is a square." The document's replacement statement is "covers are rare among *all* vectors
  at those arcs" (L623-624); no proof line follows.
- f3. (L559-562) The RND walk-length comparison with gears 5 and 7 held fixed was not re-run.
- f4. (L187) S11 saturation at `t ~ 151`: "untestable at this sample size".
- f5. (L314-315) "the last rung carries only 1, 8 and 1 failure events and settles nothing between the
  kinds" (`d = 1100`: LS 1/3,000,000, RND 8/3,000,000, REAL 1/663,141, L304).
- f6. (L268-269) "REALNEAR ... agrees too, on its smaller samples" - no numbers given.
- f7. (L443-444) `q_0 = 463` and `1571`: "only ~370 events each and their swings are at the 2-sigma level".
- f8. (L418-420) Residual: "leaves the corrected prediction near 14.8 against 17".
- f9. (L488-489) "the 7 further failures below 3,000 are multiples of 7, where gear 7 itself does the
  covering and is excluded here".
- f10. (L184) S8: proxy against object "factors 1.96, 1.50, 3.3"; attributed to "exactly the
  `4 e^{-2 gamma}` opening handicap of section 4, which does not exist at the proxy's sifting level"; the
  factor 3.3 is not separately reconciled with 1.2619 in the text.
- f11. (L474-476) "leaves the tail able to match a single small gear when the arc is short enough for the
  tail gears to reach the islands at all" - stated, not tested.
- f12. (L682-686) "Filed, not claimed: the exact reciprocity class lists for islands 12, 47, 82 ... the top
  gear's inertness is worth 2.2% of the failure rate; the minimum blocking set ... is the same to 0.4
  gears".
