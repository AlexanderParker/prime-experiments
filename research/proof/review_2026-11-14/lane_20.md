# Review 2026-11-14 - lane 20 (reader report)

Files and line ranges read (paths relative to C:/dev/primes):

1. research/proof/square_vector.md : lines 1-787 (whole file)
2. research/proof/stacked_squares.md : lines 1-839 (whole file)
3. research/proof/step_evidence.md : lines 1-164 (whole file)
4. research/proof/structured_families.md : lines 1-508 (whole file)
5. research/proof/submachine_fibres.md : lines 1-676 (whole file)

Coverage statement: every line in the lane's list was read, in the order listed, in chunks with the Read
tool. Nothing was left unread. No document outside the list was opened (the list file itself excepted).

Convention: "L123" is a line number in the document of the section it appears in. Items are numbered per
letter per document (a1, a2, ...; b1, ...). Quotes are the document's own words.

---

## 1. research/proof/square_vector.md (lines 1-787)

Title (L1): "Branch R2.a.i.a.1.b - SQUARES ARE EVEN". Parent (L3): node R2.a.i.a.1.a, the cover number
`K(d)`, `research/proof/cover_number.md`.

### a. OBJECTS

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
- a7. `k_0` (L51): "`k_0 = (q^2 - 1)/6`".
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

### b. EXACT LAWS

- b1. (L26-27) "`q^2` is a square" is "exactly the statement that the phase `r_g = q^2 mod g` has even
  discrete-log index - one bit per gear, `2^{-pi(q)}` of the phase space jointly". Status: stated as exact
  (group argument, L25-27).
- b2. (L35-37) "Gear `g` strikes offset `i` for exactly `2 chi_g(i)` of the `g - 1` nonzero phases"; under an
  unrestricted phase "2 out of `g - 1` at every offset". Status: stated as exact.
- b3. (L37-39) "`chi_g` averages to exactly 1 over offsets - and, by N-R5, exactly 1 over the islands as
  well for every gear above 7 - the mean strike rate is `2/(g-1)` under both laws". Status: cited to N-R5.
- b4. (L50-51) "`gcd(q, 6) = 1` gives `q^2 = 1 (mod 24)`, hence `k_0 = (q^2 - 1)/6 = 0 (mod 4)`". Status:
  stated as exact.
- b5. (L51-53) "Offset 0 needs `q^2 = 2 (mod g)`, so only gears with `chi_g(2) = 1`, i.e. `g = +-1 (mod 8)`,
  can reach it (P6, Gauss's second supplement - named once as the classical input)". Status: cited P6.
- b6. (L230-234, L692) Reachability of island `i` decided by `g mod M(i)`, exactly 1/4 of classes barred:
  `i = 12` (M = 280, 24 of 96), `i = 47` (M = 39,480, 2,208 of 8,832), `i = 82` (M = 4,920, 320 of 1,280).
  Status: measured, "checked against every prime gear up to 200,000", inconsistencies 0.
- b7. (L236-238) "gear `g` is barred from island 12 iff `g = 5` or `7 (mod 8)` and `(35/g) = 1` - twenty-four
  classes mod 280, the first being 13, 23, 29, 31, 109, 111, 117, 127". Status: computed, same check as b6.
- b8. (L64-65) "By N-C6/N-C7 a cover `C` with phases pins `q^2` modulo `P = prod_{g in C} g`, and `P > q^2`
  from `d = 70` on". Status: cited N-C6/N-C7.
- b9. N-S1 (L263-269): REAL and LS failure rates "`0.029653` against `0.029700`, a ratio of
  `0.9984 +- 0.0033` (`z = -0.49`)"; "less than 0.7% (95% bound)". Status: measured, 6,300,000 vectors of each
  kind, 30 machines, 5 bands.
- b10. N-S2 (L271-276): LS against RND "`0.029700` against `0.030042` pooled - LS fails 1.14% less often
  (`z = -3.51`)"; band 200 "2.9% less (`z = -8.16`)", band 500 "7.0% more (`z = +8.71`)". Status: measured,
  same sample.
- b11. S1 (L278-282, L694): mean open islands across the four kinds "differs by at most 3.12% at any of the
  30 machines". Status: measured.
- b12. (L281-282, L695) Minimum open-island count "identical: 0 wherever failures occur, 3 at
  `d = 1333..1345`, 11-13 at `d = 3329..3341`, in every kind alike". Status: measured, 30 machines,
  exceptions 0.
- b13. S5 (L284-287): "LSI/LS = 0.9778 pooled, a 2.2% difference". Status: measured.
- b14. S9 (L306-312): "At `d = 954` a free phase vector fails `1.467e-5` of the time (44 in 3,000,000) ...;
  a locally-square vector `1.267e-5`; a real one `1.056e-5` (7 in 663,141)". Status: measured. Full ladder
  at 9 arcs `d = 60 .. 1100` in the table L294-304.
- b15. (L105, L306) "The last real failure of the object is `q = 2849`, arc `d = 950`". Status: stated as
  recorded fact.
- b16. (L316-318) "the failure rate is `exp(-c m)` with `c = 0.097` from `d = 60` to `d = 800` and `0.108`
  out to `d = 1100`, which is just `-log(1 - p)` at the mean opening chance". Status: measured fit.
- b17. (L320-324) INDEP "over-predicts the simulated rate, and increasingly: by 12% at `d = 60`, 26% at
  `d = 200`, 72% at `d = 500` and 126% at `d = 800`". Status: measured, "measured here for the first time".
- b18. (L339-340) "an island `i` is open iff `q^2 + 6i - 2` and `q^2 + 6i` have no prime factor at all in
  `(7, q]` - i.e. iff the pair is a twin prime pair". Status: stated as exact.
- b19. N-S3 (L355-365): real open-island count is the Hardy-Littlewood twin count "to within 3% at every
  band and to 0.2% at the top one"; model/real "1.2628 at `q ~ 50,000`" against "`4 e^{-2 gamma} = 1.26190`".
  Status: measured, 20 primes per band, 7 bands, `q = 200 .. 80,000` (L203, L345-353).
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
  `t ~ 151` gears". Status: stated as analytic limit ("Recorded as the limit, not a finding", L681).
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

### c. UNEXPLAINED REGULARITIES

- c1. (L256-257, L273-276) The sign of the LS-vs-RND effect by band: 2.9% less at band 200 (`z = -8.16`),
  7.0% more at band 500 (`z = +8.71`). The document's account: "in a direction decided by how the bar's
  fixed class list falls on that particular arc's islands"; no rule for the sign is given.
- c2. (L446-456, L458-462) Per-gear swing signs: "at `q_0 = 191` gear 13 lowers it by 22.8% while gear 17
  raises it by 23.0%; at `q_0 = 491` gear 11 raises it by 7.8% while gear 13 lowers it by 18.6%". Called "a
  per-gear, per-arc accident"; gear 13 is negative at all four machines in the table (L449); no mechanism
  for any sign is given.
- c3. (L463-467) The hybrid ladder "dips 18% below the free-phase value at `G* = 13` and comes back to
  within 2% of it once all the gears are square". Stated reason: "the individual effects cancel"; no
  mechanism for the dip.
- c4. (L521-523) "The failing vectors' covers use 33 to 49 gears where the adversarial optimum at that arc
  is `K(954) ~ 18` - a ratio of 1.8 to 2.7, the same range the parent measured for real failures". No
  mechanism given for the ratio.
- c5. (L281-282, L695) Minimum open-island count identical in every kind ("3 at `d = 1333..1345`, 11-13 at
  `d = 3329..3341`"), 30 machines, 0 exceptions. No mechanism given.
- c6. (L355-365, L367-371) Real open-island count equals the Hardy-Littlewood count to 0.2% at the top band,
  and model/real sits at 1.2628 against `4 e^{-2 gamma} = 1.26190`. The account given is a named classical
  fact ("Prior art, named once and stopped"), not a mechanism in the machine's terms.
- c7. (L382, L392-393) `model/real = 0.9836` at `s = 2.67` (non-monotone). Account given: "the Buchstab-type
  oscillation of the sifted density - classical, named, stopped".
- c8. (L418-420) After the correction "the corrected prediction near 14.8 against 17" - a residual left
  standing.
- c9. (L259) Band 2,000: REAL/LS = 1.49 (`z = +1.82`), LS/RND = 0.80; not discussed further.
- c10. (L515, L520-521) QR-screen survival exceeds `2^{-t}` at `t = 4..7` ("0.085/0.063, 0.037/0.031,
  0.024/0.016, 0.024/0.008") then "dies at `t = 8`"; described as "within a factor 2 out to `t = 5`".

### d. OWNER'S WORDS

- d1. (L12) "The owner's suggestion, verbatim: *'squares are even might be the culprit?'*" Followed through:
  yes - "This branch takes it literally and separates its three readings with one experiment" (L12-13).
  What happened (L705-711): "reading (b) holds and is already spent - index parity is exactly what defines
  the island set and nothing more; reading (a) is worth about 1% of the failure rate with a sign that
  belongs to the arc; and reading (c), the global integer, matters only where the machine sifts to the
  square root of its own columns, where it costs the real object a fifth of its openings ... and therefore
  works against the witness, not for it." Pre-registered outcome recorded as C (L726-727).
- d2. (L157, L483, L532, L680-681, L749-756) "The sharp form of the owner's idea (item: the global-square
  test)" - the document's phrasing of the owner's idea as S10; no verbatim owner sentence is quoted for
  it. Followed through: yes, "run to the end: 82 explicit failing locally-square vectors ... none with a
  perfect-square CRT lift" (L749-751). What happened: "the owner's sharp test is exactly N-C7 in another
  costume and adds no factor to it" (L531-532); "Recorded as the limit, not a finding" (L681).
- Not the owner (recorded for attribution): the obstruction "as the manager restated it" (L4-10); "as the
  brief requires" (L95); "the 'how rare' the brief asked for under Outcome C" (L669-670).

### e. CLOSINGS

- e1. Reading (b) (L58-60, L239-246): "This is quadratic reciprocity applied to a fixed integer; it is named
  as classical and stopped after the three islands are written out"; "That exhausts reading (b) ... Both are
  `q`-free, so neither can distinguish one `q` from another". Class: (iii) label ("named as classical and
  stopped"), with the document's own reason "`q`-free" attached.
- e2. Dead end (L766-770): "'The phase vector being a square is why the witness holds.' Refuted at 6.3
  million vectors per kind on 30 machines: real and locally-square failure rates agree to
  `0.9984 +- 0.0033`". Class: (i), the refutation being a measured rate comparison in the repo's data
  (table L254-261), not a single instance.
- e3. Dead end (L771-775): "'Index parity acts through the small gears, additively.' Refuted: the hybrid
  ladder is non-monotone (`0.14715` free, `0.12020` at `G* = 13`, `0.14404` fully square at `q_0 = 191`)".
  Class: (i), quoted data.
- e4. Dead end (L776-778): "'The parent's factor-14 miss is island correlation.' Refuted in sign: the
  independent-island model *over*-predicts ... by 12% at `d = 60` rising to 126% at `d = 800`. The miss is
  `4 e^{-2 gamma}` in the opening density." Class: (i) for the sign; the replacement explanation is a named
  constant (see e6).
- e5. Dead end (L779-782; argument L526-534): "The quadratic-residue screen over the gears outside a cover
  as a new counting factor. It is implied by 'the lift is a perfect square' and must saturate at
  `t ~ (log_2 P)/2 = 151` gears; the square condition is in turn weaker than the range condition the parent
  already uses ... no factor gained." Class: (ii) by the document's own argument, and stated in count terms
  (iv): "about `2.7^m = 10^{47.0}` covers at `d = 954` against a cheapest-cover density ... vacuous by
  `10^{24}`" (L533-534).
- e6. (L367-371) "Prior art, named once and stopped: this is the classical fact that the Mertens product
  over-counts the sifted set when the sifting level reaches the square root". Class: (iii).
- e7. Dead end (L783-787; also L392-393): "Extending the `s`-dependence into a Buchstab-function study. ...
  is the classical Buchstab/2-dimensional sieve function ... Named and stopped at the stop line". Class:
  (iii).
- e8. Outcomes A and B (L97-101) closed in favour of C (L625-626, L726-727): "the pre-registered outcome is
  C: at a fixed arc and gear set the square structure is irrelevant, and the witness holds because covers
  are rare among *all* phase vectors". Class: (i), measured (b9, b10, b14).
- e9. (L758-762) "Toward the root: no bound, and one route closed ... the bound cannot come from the phase
  vector being a square, because a real phase vector and an independent locally-square vector are
  indistinguishable on every statistic of the witness that was measured." Class: (i), measured.
- e10. S11 (L167-171, L187): "AS PREDICTED, untestable at this sample size ... Recorded as an analytic
  limit". Class: (ii) by argument only; no measurement (82 vectors "resolve only `t <= 8`").
- e11. S6's RND arm (L182, L559-562): "The RND row of the same table is not comparable: in the walk
  measurement the unrestricted law was applied to gears 5 and 7 as well". Class: (v) in the sense that the
  comparison was set aside and not re-run; a reason (the construction slip) is given.

### f. LOOSE ENDS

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

### g. CONSTRUCTION ARGUMENTS

- g1. (L25-32) "evenness forbids one thing and one thing only: a gear can never touch an offset at which
  both `-6i` and `2 - 6i` have odd index ... the whole island frame is a consequence of index parity - the
  target set exists *because* squares are even." Stopped at L578-579: "So the entire power of 'squares are
  even' has already been spent by the time the island set is written down. Above gear 7 the bit buys nothing
  further in the first moment".
- g2. (L34-48) "It does not reduce the number of strikes. ... Evenness therefore redistributes strikes ...
  without removing a single one; the first moment of the number of open islands is identical for square
  phases and for free phases." Stopped at L44-48: "So index parity can act on the witness in only two ways:
  through the dispersion ... and through the fact that the phases at different gears are not independent";
  from there the document goes to the experiment.
- g3. (L74-76) "Gears 5 and 7 keep their real square phases throughout and therefore strike no island by
  definition of the island set". Stopped there (a design statement).
- g4. (L85, L216-217) The top gear: "`r_{q_0}` set to the real machine's value `0` (so the top gear strikes
  `i = 0` and `i = d` only and is inert on `[1, d)`, as in the real walk)". Stopped at L284-287 (worth 2.2%).
- g5. (L63-68) "By N-C6/N-C7 a cover `C` with phases pins `q^2` modulo `P` ..., and `P > q^2` from `d = 70`
  on, so the residue vector determines `q^2` as an integer. A locally-square vector carries no such
  constraint". Stopped at L531-534: "So the owner's sharp test is exactly N-C7 in another costume and adds
  no factor to it. ... vacuous by `10^{24}`, the parent's number."
- g6. (L116-119) S2 mechanism: "with `sum_i p(i)` fixed, `P(no island open) ≈ prod_i (1 - p(i))` and
  `log(1 - p)` is concave, so spreading the per-island freeness `p(i)` - which is exactly what the bar does
  ... strictly lowers the failure probability." Stopped at L178: "REFUTED on the magnitude, confirmed only
  in the pooled sign".
- g7. (L123-126) S3 mechanism: "the failure event is decided by `K(d) ~ 6-14` gears ... over a range of `q`
  far shorter than that product the vector `(q^2 mod g_j)` is equidistributed over square vectors for any
  *fixed* small set of gears; the global constraint binds only through the CRT lift, which no *statistic of
  the vector* can see." Stopped at L179: "CONFIRMED and far exceeded".
- g8. (L330-335) "at the real machine the gear set is `{5..q}` and the columns being sifted are `q^2 + 6i`,
  so the machine sifts exactly to the square root of the numbers it is sifting. That is the one place the
  global integer is visible". Continued L339-342 ("that expectation is exact if `q` were uniform modulo
  `prod g` - which it cannot be, since that product is `e^{q}`"). Stopped at L367: "Prior art, named once
  and stopped", and at L422-425: "it has a fifth fewer open islands than the model, so it fails *more*
  often, not less. Whatever keeps the island witness alive above `q = 2849`, it is not that the phase
  vector is a square."
- g9. (L320-323) "Islands sharing a gear are positively correlated in openness (one phase strikes two
  classes), which makes 'every island struck' rarer than independence says." Stopped there.
- g10. (L285-287) "A random phase at the top gear places two classes mod `q_0` of which about `d/q_0` land
  in the arc and `4/35` of those on an island: an expected 0.08 extra island strikes". Stopped there.
- g11. (L526-528) "The QR screen is *implied* by '`R` is a perfect square', so it can never be stronger than
  the square condition". Stopped at L531-532 (see g5).
- g12. (L559-562) "gear 5 alone owns two of every five path columns, so RND's `L` is shorter by 3% for a
  reason that has nothing to do with the islands". Stopped there.
- g13. (L564-568, L579-581) "The bar does not open more columns; it decides which columns are the open
  ones"; "the bar moves strikes between offsets, it does not remove them". Stopped at L587-597: "What is
  left for parity to act on is the tail, and it acts on it by accident ... Squareness is not a resource
  that accumulates".
- g14. (L620-626) "The witness holds above `q = 2849` because covers are rare among *all* vectors at those
  arcs, and the object's own 26% handicap is not enough to overcome the exponential decay in the island
  count." Stopped there ("That is Outcome C of the pre-registration").

---

## 2. research/proof/stacked_squares.md (lines 1-839)

Title (L1): "The stack by squares: machines built to the square of their first gear (branch S)". Header
(L3-9): "Builder, round 1 of the stack line, 2026-09-07"; "Parent: the owner's construction of 2026-09-07
(README glossary, 'Machine k, square part, band'), spawned by the observation that the manifold as one
machine is a mess of interactions."

### a. OBJECTS

- a1. Anchor (L141): "the primes 2, 3, 5 as one object, period 30".
- a2. Cycle (L141-144): "Cycle j = the integers 30j .. 30j + 29 with its three twin slots (30j + 11,
  30j + 13), (30j + 17, 30j + 19), (30j + 29, 30j + 31); the six slot numbers are exactly the numbers of the
  cycle coprime to 30 other than 30j + 1".
- a3. Machine 1 (L144-145): "the engine = the primes 7 .. q (g_1 = 7)".
- a4. Machine 2 (L145): "the primes in [q', q'^2], q' the next prime after q (g_2 = q')".
- a5. Machine k + 1 (L145-148): "the primes from the next prime after machine k's largest gear (which is the
  first prime above g_k^2 ...) to the square of that prime (g_{k+1} = nextprime(g_k^2), gears
  [g_{k+1}, g_{k+1}^2])".
- a6. Last machine (L148-149): "the first one whose square exceeds q#; its gears are the primes from g_K to
  q#"; described as "home-and-echo only" (L74-75, L202-203).
- a7. Strike classes (L149-152): "Each machine strikes the multiples of its gears (phase zero); a slot
  (a, a + 2) is struck if a or a + 2 is; a cycle is OPEN for a machine if none of its three slots is struck,
  CLOSED if all three are, MIXED otherwise".
- a8. OWN and NEW strikes (L152-153): "The machine's OWN strikes include its echoes; its NEW strikes are the
  numbers whose smallest prime factor is one of its gears."
- a9. Home strike and echo (L44-46): "a home strike (the number is a gear of k) or an echo (the number is
  p x c with p a gear of k and c < g_k, so c has a prime factor below g_k, in a lower machine or the
  anchor)".
- a10. Square part and band (L155-157): "The square part of machine k is the half-open range [1, g_k^2) and
  its band is [g_k^2, g_{k+1}^2), capped at q# + 1".
- a11. Boundary cycle (L161): "the one cycle that straddles g_k^2 (the boundary cycle)".
- a12. Cycle at q# and top cycle (L162-163): "The cycle at q# is j = q#/30 (numbers q# + 11 .. q# + 31); the
  top cycle inside the period is j = q#/30 - 1 (numbers q# - 19 .. q# + 1)."
- a13. Cumulative cofactor (L169): "A cumulative cofactor R_k (every prime below g_k divided out)".
- a14. Band coordinate (L104): "the coordinate u = ln x / ln g_k (u from 2 to 4 on the band)".
- a15. Independence ratio (L109-110): "The ratio (jointly open slots) / (product of the individual open
  fractions x slots) on a band".
- a16. Double-home slots (L113-114): "the slots of machine k + 1's square part on which machine k + 1 makes
  two home strikes".
- a17. The square map (L688-689): "the map j -> floor((30j + 11)^2 / 30)".
- a18. K_band (L205): "K_band = 1 + floor(log2(theta(q) / ln q'))", "theta(q) = ln q#" (L76).

### b. EXACT LAWS

- b1. Claim A, the band structure (L44-49; proof L215-223; T2 L228-263): below g_k^2 every strike of machine
  k is a home strike or an echo; on the band a slot open under the anchor and machines 1..k is a twin prime
  pair. Status: proved in the document ("Proof (two lines)"), verified "0 exceptions at all 23 machine
  instances" and "0 mismatches at all 16 bands"; "it is the known cap X6 ... It is not new" (L126, L226).
- b2. Law S1 (L265-273): "For every prime g >= 7, g^2 = 1 or 19 (mod 30) ... g^2 is always the upper member
  of a twin slot ... the first genuine strike of machine k is on a twin slot of the boundary cycle."
  Status: argued; "Verified at all 23 instances".
- b3. P1 home-strike classes (L68-70, L130, L230-232): "Home strikes on the square part are exactly the gears
  of the machine in the classes +-1, +-11, +-13 (mod 30)"; "new strikes below the square = home strikes =
  gears in the slot classes, not-home 0 (T2)". Status: verified at every machine.
- b4. Law S3, the single-gear cycle law (L423-434; P4 L88-96): "a gear >= 11 strikes at most one number per
  cycle, gear 7 at most two, and no gear >= 7 closes a cycle alone. A machine all of whose gears are >= 11
  (every machine k >= 2) closes a cycle only with three distinct gears, one per slot." Status: "known,
  README glossary and anchor_cycles.md item 2"; verified, minimum 3 distinct gears in every sample for
  machines 2 and 3 (T8, "500 cycles sampled where there are more"), engine minimum 2.
- b5. Law S4, the band composition law (L451-459): "On the band of machine k >= 2, a slot number n is open
  under machine k iff n is g_k-smooth, or n = m r with m g_k-smooth and r a prime >= g_{k+1}." Status:
  "exact"; proof given L453-455; "Verified as an assertion of the script at every banded machine k >= 2 and
  every q ... 0 failures". Corollary (L458-459): "on its square part a machine's open numbers are exactly
  the g_k-smooth ones".
- b6. Band-profile model (L464-473): "the prime part (30/8)/ln x matches within 0.01 from u = 2.5 on at
  every band and within 0.05 in the first bins of machine 2"; the smooth-times-prime part "matches within
  0.025" and "switches on at u = 2 + ln 7 / ln g_k where 7 x g_{k+1} enters". Status: measured (T4).
- b7. Law S5, the half law (L559-569): "For a machine with gears exactly the primes of [g, g^2],
  prod (1 - 1/p) = ... 1/2 + O(1 / ln g) ... the CRT classification of every machine k >= 2 is
  (open : closed : mixed) = (1 : 27 : 36)/64 in the limit." Status: "Mertens, known, applied to the
  construction"; measured T9 (0.5021-0.5238 at machine 2, 0.5016-0.5026 at machine 3).
- b8. Law S6, the rough-to-prime law (L597-614): "On band k a slot number is open under machines 1..k-1 iff
  all its prime factors are >= g_k (g_k-rough), and open under machines 1..k iff it is prime ... machine k's
  entire action is to strike the g_k-rough composites, and every one of its strikes there is new"; ratio
  "P(prime | rough) / P(open under k)"; "at u = 4 the per-number ratio is ... e^gamma / 2 = 0.89 by
  Mertens, and the per-slot value measured at u = 3.75-4.01 is 0.81-0.87". Status: "exact"; measured T4,
  T5.
- b9. Law S7, the cross-machine identity (L647-658): "For k >= 2, the gears of machine k + 1 are exactly the
  primes of band k ... the twin prime pairs of band k are exactly the slots on which machine k + 1 makes
  two home strikes". Status: "exact by construction, verified"; "0 mismatches" at all 16 bands (T6); "The
  engine is the exception".
- b10. Band starts chain (L654-658): "the start of band k + 1 is the square of the first prime above the
  start of band k: 121 -> 127^2, 169 -> 173^2, ... In log scale band k spans [2 ln g_k, 4 ln g_k] up to the
  gap to the next prime, so each band is twice as long in ln x as the one below". Status: by construction.
- b11. Law S8, the cycle at q# (L703-716; T7): "q# + e is struck by a prime p <= q iff p | e. So under the
  engine it is open for q <= 7 and mixed from q = 11"; "Under the machines k >= 2 the cycle at q# is open at
  0 of 16 instances: mixed at 7 ... and closed at 9". Status: argued for the engine; measured for k >= 2.
- b12. S9, the machine count (L201-207): "K_band = 1 + floor(log2(theta(q) / ln q')) (S9): 2, 2, 2, 3, 3, 3
  at q = 7 .. 23, exact at all six"; "A fourth banded machine first appears when theta(q) >= 8 ln q', at
  q = 41". Status: derived, checked at six q; the q = 41 statement is computed from theta, not run.
- b13. Machine table (L127, T1 L175-199): "g_3 = 127, 173, 293, 367, 541, 853 and g_4 = 134699, 292693,
  727613". Status: exact computation.
- b14. Square part of machine 2 (L377-381): "closed at every cycle but zero to two: 3 of 3, 5 of 5, 8 of 9,
  9 of 11, 15 of 17, 25 of 27 closed at q = 7 .. 23 ... Open cycles: none at any q." Status: measured,
  exceptions named (cycle 0 from q = 13, cycle 3 from q = 17).
- b15. Square part of machine 3 (L383-389): open cycles "5, 11, 13, 18, 36, all of them cycles whose six
  numbers are g_3-smooth"; last at "j = 4 (g_3 = 173), 44 (g_3 = 293, 367, 541 ...) and 4986 (g_3 = 853)".
  Status: measured, with S4 corollary as the reason.
- b16. Engine at CRT on band 3 (L641-643): "0.3564514 measured against 0.3564513". Status: measured.
- b17. Square map at the chance rate (L688-691): "rates 0.50, 0.66, 0.52 against machine 3's closed density
  0.58, 0.59, 0.49". Status: measured (4, 35, 174 mapped cycles).
- b18. Per-slot strike counts (L826-827): "equal across the three slot types to within 3 % on band 2 and
  0.05 % on band 3, as the class-free residue set predicts". Status: measured.
- b19. Jointly open cycles (L415-417): "0, 0, 1, 2, 3, 5 on band 2 at q = 7 .. 23 and 2, 31, 243 on band 3,
  at j = 601, 3261, 5523, 13075, 22119, 33411, ...". Status: measured.
- b20. Longest twin-free runs on band 3 (L417-419): "30 cycles at j = 6264 (q = 17), 50 at j = 95632
  (q = 19) and 100 at j = 4542781 (q = 23; numbers 136,283,430 .. 136,286,460)". Status: measured.

### c. UNEXPLAINED REGULARITIES

- c1. (L833-835) The last open cycle of a machine's square part: "j = 4, 44, 44, 44, 4986 for g = 173, 293,
  367, 541, 853 - finite for every g by Stormer's theorem, with no rule visible in five values".
- c2. (L471-473) The smooth part of S4: "0.00-0.05 on machine 2's band and 0.12 -> 0.03 on machine 3's; no
  model is offered for it".
- c3. (L415-417) Jointly open cycles sit "at j = 601, 3261, 5523, 13075, 22119, 33411, ... - the known
  all-prime cycles of anchor-235.md section 5 (a fact, noted and not pursued)".
- c4. (L709-711, L803) Machine 3 is closed on the cycle at q# "at q = 7 .. 23" (every q run); no mechanism
  given. The only account offered is for openness: "0 of 16 is what chance gives" (L711-712).
- c5. (L713-716) "machine 3's new strikes on the cycle at q# are empty at q = 17, 19, 23 (all its strikes
  there are echoes of the engine and machine 2), and the top cycle is open under the last machine at q = 17
  (510491 .. 510511 are all 134683-smooth) and under no other."
- c6. (L127, L206-207) "the manager's log2(q / ln q) = 1.85, 2.20, 2.34, 2.59, 2.69, 2.87 rounds to the same
  values" as K_band at all six q.
- c7. (L432-433, T8 L440-449) Gear-count histograms of closed band cycles "peaking at 5 gears and reaching
  11"; filed as "Measurement with no structural content" (L824-826).
- c8. (L137, L824-825) Longest closed runs: "4, 5, 8, 8, 9 for machine 2; 15, 30, 25 for machine 3" (not
  monotone in q for machine 3); positions repeat across q ("3573 at q = 17 and 19") "because the numbers
  are the same, which is structure of the trivial kind".

### d. OWNER'S WORDS

No sentence of the owner is quoted verbatim in this document.

- d1. (L7-8) The owner's construction, as cited: "the owner's construction of 2026-09-07 (README glossary,
  'Machine k, square part, band'), spawned by the observation that the manifold as one machine is a mess of
  interactions." Followed through: yes - the whole document builds and measures the machines at
  q = 5 .. 23. What happened (L780-794): claim A "holds exactly", claim B "holds with the exact count",
  claims C and D refuted and "replaced by laws S4, S5, S6"; "the observation that the owner's construction
  is exactly the equal-weight decomposition of the manifold is the new reading" (L761-763); "Nothing in the
  branch is a route to the root" (L790-791).
- Not the owner (recorded for attribution): claims A-D are "the manager's" (L42); the scorecard column
  headed "owner" (L124) holds "manager" or "builder"; "the manager's expectation" (L54); "The brief's
  inclusive square part [1, g_k^2]" (L157).

### e. CLOSINGS

- e1. D1 (L802-803): "'The cycle at q# is open for every machine': DEAD - under the engine q# + 11 =
  11 x 211 at q = 11 (mixed); under machine 3 closed at every q from 7 to 23 (T7)." Class: (i).
- e2. D2 (L804-806): "'The open cycles of a machine on its band follow prod(1 - 6/g)': DEAD - 25 against
  13.0 (machine 2, q = 13), 54 against 200.8 (machine 3, q = 17)". Class: (i).
- e3. D3 (L807-808): "'Independence ratio 1': DEAD - 4.95 in the first bin of band 3 at q = 23, 0.83 at the
  end of band 2". Class: (i).
- e4. D4 (L809-811): "'The band profile is the same function of u for every machine': DEAD - own/CRT per
  slot 1.20 at u = 2-2.25 for machine 2 and 0.57 for machine 3 at q = 23". Class: (i).
- e5. D5 (L812-813; L688-693): "'Closed positions of machine k + 1 relate to those of k through the
  squares': DEAD - 90 of 174 mapped cycles land on closed cycles against a closed density 0.49 (q = 23)";
  "chance. There is no relation through the squares". Class: (i), by one map tested
  (j -> floor((30j + 11)^2 / 30)).
- e6. Verdict (L790-794): "Nothing in the branch is a route to the root: every exact law here is a
  description of what the machines are, and the one statement that would be a route - that band k always
  holds a twin ... - is twin-Bertrand between consecutive squares of the chain (ROOT)." Class: (iii).
- e7. (L829-831) "Root question in disguise: 'every band holds a twin' (joint open > 0 on every band k) - it
  is twin-Bertrand between g_k^2 and nextprime(g_k^2)^2; and any bound on the longest twin-free run of
  cycles on a band." Class: (iii).
- e8. S6 (L769-771): "Use toward the root: none beyond description - it is the twin count on the band
  written as a conditional density, and the twin count is the root." Class: (iii), worded as a count (iv).
- e9. S4 (L758-759): "it is a description of a density, not an existence statement." Class: (iv). Its
  prior-art line (L755-756): "the factorisation is the Buchstab identity for numbers free of primes in an
  interval (standard)".
- e10. S5 (L760-764): "Known (Mertens); ... it is what makes claim B a count (each machine doubles the
  log-length)." Class: (iii) label plus (iv) wording; claim B itself is confirmed, not refuted.
- e11. Claim A (L223-226): "Prior art: this is the sieve to the square root (X6 of the exhaust-stack entry,
  Legendre; Holt's interval of survival) ... It is not new." Class: (iii) label on a statement the document
  proves.
- e12. S1 (L748-751): "Elementary; a definition fact, not a route." No refuting instance; the reason is
  those words. Class: nearest is (v).
- e13. (L416-417) The all-prime cycles: "a fact, noted and not pursued". Class: (v).
- e14. (L824-827) "Measurement with no structural content: the longest closed runs and their positions ...,
  the gear-count histograms of closed cycles, the per-slot strike counts". Class: (v), with the label "no
  structural content".
- e15. (L711-713) Openness of the cycle at q# under machines k >= 2: "The chance of an open cycle under a
  square-built machine is about 1/64 per instance, so 0 of 16 is what chance gives". Class: (iv).
- e16. (L406-407) Band start of machine 2: "The band's start is made of such straddling semiprimes; nothing
  in it is a property of j." Class: (i), instances quoted at L402-406 (cycles 12, 16, 39).
- e17. D6 (L814-816): "Pre-registration misses for the record: P3's 'never closed' (7 of 15 closed); P5's
  numbers ...; P6's interval at the band starts; P8's monotonicity in q for machine 3 (15, 30, 25)." Class:
  (i).

### f. LOOSE ENDS

- f1. (L833-837) "Genuinely open on the part alone: (i) the last open cycle of a machine's square part ...
  an attack would tabulate it for every prime g to 10^4 and compare with the largest pair of consecutive
  g-smooth numbers".
- f2. (L837-839) "(ii) A model for the smooth part of S4 among numbers coprime to 30 at small g (measured
  0.12 -> 0.03 on band 3), where Dickman's rho does not apply; the attack is the saddle-point density with
  the local factors of 2, 3, 5 removed."
- f3. (L829-831) "'every band holds a twin' ... and any bound on the longest twin-free run of cycles on a
  band."
- f4. (L415-417) The jointly open (all-prime) cycles j = 601, 3261, 5523, 13075, 22119, 33411: "noted and
  not pursued".
- f5. (L207-209) "A fourth banded machine first appears ... at q = 41" - stated from theta; no machine above
  q = 23 is built here.
- f6. (L84-85) "For machines k >= 2 the cycle at q# is struck iff a gear of k divides one of the six numbers;
  no closed form".
- f7. (L432) T8 is a sample: "500 cycles sampled where there are more".
- f8. (L713-716) Machine 3's empty new strikes on the cycle at q# at q = 17, 19, 23, and the top cycle open
  under the last machine at q = 17 only: recorded as "One more exact reading of T7", not taken further.
- f9. Numbers that differ inside the document, as written: P3's "never closed" is "9 of 16 closed" at L132
  and L710-711, and "7 of 15 closed" at L814; band-2 twins at q = 17 are 1538 in T5 (L627) and 1539 in T6
  and the S7 text (L679, L653) (T2 gives band slots [4478, 4477, 4477], L253, T5 gives 13431 slots).
- f10. (L9) "Nothing here is committed by the builder."

### g. CONSTRUCTION ARGUMENTS

- g1. Claim A (L215-223): "Let n < g_k^2 be a slot number struck by machine k, so p | n for a gear p of k,
  p >= g_k. Write n = p c. ... c = n/p < g_k^2 / g_k = g_k, so every prime factor of c is below g_k ... the
  strike is an echo. For the band: a slot number n < g_{k+1}^2 with no prime factor below g_{k+1} is prime".
  Stopped at L223-226: "Prior art: this is the sieve to the square root ... It is not new."
- g2. S1 (L265-268, L272-273): g^2 = 1 or 19 (mod 30), "Hence g^2 is always the upper member of a twin slot
  ... the inclusive square part [1, g_k^2] would make claim A false at exactly one number per machine."
  Stopped at L751: "Elementary; a definition fact, not a route."
- g3. P1 (L68-70): "the gears in the class +-7 sit next to a multiple of 5 and never strike a slot at home."
  Stopped there (verified L230-232).
- g4. S3 / P4 (L91-96, L426-430): "A gear closes a cycle alone iff one residue carries all three slots,
  which needs g to divide a difference from each of {4, 6, 8} and {10, 12, 14}: only 2 and 3, both in the
  anchor. So NO gear >= 7 closes a cycle alone; a gear >= 11 strikes at most one slot per cycle". Stopped at
  L431-434 (verified; "known").
- g5. S4 (L453-455): "n < g_{k+1}^2; n free of primes in [g_k, g_k^2] factors as m times primes above g_k^2;
  there is no prime in (g_k^2, g_{k+1}) by the definition of g_{k+1}, so those primes are >= g_{k+1}, and
  two of them would exceed n." Continued L461-464: "The open density of machine k on its band is not
  prod(1 - 6/g) and cannot be". Stopped at L472-473 ("no model is offered for it") and L758-759 ("a
  description of a density, not an existence statement").
- g6. S5 (L98-100, L559-569): "Because machine k is built to the square of its first gear, its Mertens
  product ... is ln g_k / ln g_k^2 = 1/2 up to O(1 / ln g_k)"; "The construction therefore makes every
  machine an equal-weight object". Stopped at L760-764.
- g7. S6 (L597-606): "machine k's entire action is to strike the g_k-rough composites, and every one of its
  strikes there is new (a rough composite has no factor below g_k, and its smallest prime factor is at most
  sqrt n < g_{k+1}, so it lies in machine k) ... At the start of the band every rough number is prime
  except g_k^2 and g_k g_k' (a rough composite is at least g_k^2)". Stopped at L769-771: "Use toward the
  root: none beyond description - ... the twin count is the root."
- g8. S7 (L647-658): "band k = [g_k^2, g_{k+1}^2), there is no prime in (g_k^2, g_{k+1}), and g_{k+1}^2 is
  composite"; "Consequently the twin prime pairs of band k are exactly the slots on which machine k + 1
  makes two home strikes". Chain reading L660-665. Stopped at L691-693: "the relation between consecutive
  machines is S7, through the primes, not through positions."
- g9. S8 / P3 (L79-82, L703-706): "The cycle at q# is the mirror of cycle 0: q# + e is struck by a prime
  p <= q iff p divides e." Stopped at L711-713: "0 of 16 is what chance gives; claim C is refuted as stated
  and the numbers q# + e are not coprime to the primes below q."
- g10. S9 (L203-206): "Since g_{k+1} = nextprime(g_k^2) makes ln g_k double at each step, the last banded
  machine is the largest k with g_k^2 <= q#". Stopped at L656-658: "which is the whole content of the count
  S9".
- g11. Square part of machine 2 (L381-383): "below q'^2 machine 2's strikes are its gears and the echoes
  p x c with c <= q, and the gears are so dense there (three quarters of the primes in [q', q'^2] sit on
  slots) that every slot carries one or an echo." Stopped there.
- g12. Band start (L400-407): closed cycles "whose three composite members are semiprimes with one factor in
  the engine and one in machine 2 ... and they stay closed while a factor of each stays inside the machine".
  Stopped at L406-407: "nothing in it is a property of j."
- g13. Closed cycles against CRT (L591-595): "a cycle is closed when each of its three slots has a struck
  member and the struck members at the start of a band are the rough composites and echoes, fewer than CRT
  for machine 2 (primes dense) and more for machine 3." Stopped there.
- g14. The last machine (L165-169, L209-211): "the cofactor is asserted to be 1 or a prime >= g_K, which is
  the content of the cap"; "every gear above q# is idle". Stopped there.
- g15. Final stop of the document's construction line (L790-794): "the one statement that would be a route -
  that band k always holds a twin, i.e. that the joint open count is positive on every band - is
  twin-Bertrand between consecutive squares of the chain (ROOT)."

---

## 3. research/proof/step_evidence.md (lines 1-164)

Title (L1): "Evidence for the step, generated locally while the lanes are paused (2026-09-08)". Sections 5-7
are dated 2026-09-09 (L82, L112, L146).

### a. OBJECTS

- a1. The stack by squares, in this document's vocabulary (L5-7): "cuts c_1 = base, c_{k+1} = p_k^2 with p_k
  the first prime at or above c_k; section k = [c_k, c_{k+1}); machine k = the primes of section k, machine
  1 taking every prime from 5; a slot is (n, n + 2) with n = 5 mod 6".
- a2. Chain and link (L11-13): "Chain from base 3: cuts 3, 9, 121, 16129, 260,467,321 (first gears 3, 11,
  127, 16139 ...)"; "Twin-gear pairs per link".
- a3. The step (L86): "the step at link k is exactly 'that record is shorter than the section'"; in section
  1's heading (L9): "Every computed link of every chain holds twins".
- a4. The arc (L17-18, L63-64): "the first twin above q^2 lies below the long arc of q"; the interval
  "(q^2, q^2 + 4q]".
- a5. Blind offsets / blind classes (L43-46): "Relative to a prime square, gear g strikes offset i iff -6i or
  2 - 6i is a nonzero square mod g; the blind classes per gear number 1 + (pairs of nonzero squares
  differing by 2)"; "Gears 5 and 7 are jointly blind at i = 5, 10, 12, 17 mod 35."
- a6. Twin gears and their collisions (L31-34): "slots struck only by machine 1's twin gears"; "Collisions of
  a twin pair (slots struck by both members)".
- a7. Control start (L47-49): "The census of ALL twins below the arc against a control start".
- a8. Availability fractions (L50-51): "exact availability fractions (1, 2/3, 1/2, 1/3, 1/6 of the primes q
  per class mod 35)".
- a9. Composite record (L84-86): "the composite record of machines 1..k on the section is the longest
  twin-free run of slots inside it".
- a10. Core leftover and tail strikes (L116-118): "the core's LEFTOVER K(w) on a window w of L slots (slots
  struck by no gear <= 6L + 1) against the tail's strikes T(w) (gears in (6L + 1, cut), at most one slot
  each per window)".
- a11. Leftover types (L150-151): "PP (both prime: a twin), P+C (one prime, one two-prime product), C+C".

### b. EXACT LAWS

- b1. (L11-16) Every link holds twins: chain from base 3 with twin-gear pairs "1 ..., 8, 276, 1,027,948";
  "Chains from bases 5, 7, 11, 13, 17, 19, 23 (cuts to 7,946,761 and 260,467,321): every link holds twins;
  the first twin above a cut is at most 160 numbers above it (5.3 cycles, base 7 at cut 2809)". Status:
  measured.
- b2. (L17-19) First-twin scan: "for every prime q to 200,000 (17,981 primes) the first twin above q^2 lies
  below the long arc of q, 0 exceptions, median 0.09% of the arc, worst 77% at q = 53"; to q = 10^6 (78,495
  primes) "0 exceptions"; to q = 10^7 (664,576 primes) "0 exceptions; ... worst still q = 53 at 77%
  (53^2 = 2809, first twin 2969, 160 numbers above the cut)". Status: measured, exceptions 0.
- b3. (L23-24) Band structure cycle by cycle: "At the start of every section k >= 2, per cycle of 30 for 200
  cycles: twins = slots open under machines 1 .. k-1, cycle by cycle, at every base (base 23, section 2:
  totals 125 = 125)". Status: measured.
- b4. (L24-26) "The newest machine engages only from the NEXT cut (gear g of machine k has its first genuine
  strike at g x p_k >= c_{k+1})". Status: stated as exact.
- b5. (L31-36) Section-2 strike split at base 23: "slots struck only by machine 1's twin gears 23,064, only
  by its other gears 2,782, by both 19,928, open 2,918 (base 23, 48,692 slots)"; collisions "8.6 to 10.8%
  where (5, 7) dominates (bases 5 to 23, section 2), 0.6 to 4.8% on later sections". Status: measured.
- b6. (L36-38) "By arithmetic a twin pair collides on 4 of every p(p + 2) numbers against 4 of every p it
  strikes, a waste near 1/(p + 2); measured on the anchored slots it is 2 to 5 times that for the small
  pairs." Status: arithmetic statement plus measurement.
- b7. (L43-45) Blind-class count per gear: "verified against brute force at 76 primes to 400 with 0
  mismatches". Status: measured, exceptions 0.
- b8. (L46-47) "Among the first twins above prime squares to 50,000, the four most frequent offsets are 10,
  17, 12, 5 (332, 219, 188, 158 of 5,130): the blind classes." Status: measured.
- b9. (L47-51, L70-72) Census: "322,186 twins above squares against 321,052 above controls (ratio 1.0035)";
  "The class census matches the availability fractions exactly (17: 51,698 against 7: 33,700 is 1.53,
  availability 1 against 2/3)". Status: measured, q to 20,000.
- b10. (L69-70) Blind-class share of first twins: "30.0% at 2 x 10^5, 28.9% at 10^6, 28.1% at 10^7, against
  26.7% uniform". Status: measured.
- b11. (L84-106) Composite record per section (table L89-101, sieve to 3 x 10^8): record / length from 0.21
  down to 1.3 x 10^-5; "The record inside a section is the largest twin gap inside it"; "Along the base-3
  chain the record grows 4, 46, 579 slots while the section grows 19, 2,668, 43 million". Status: measured.
- b12. (L121-129) Supply against demand over every window of the record length: windows with T >= K
  "100.00%" (base 3 section, L = 579), "99.95%" (base 7, L = 254); "exactly one window per section is
  twin-free". Status: measured, three sections.
- b13. (L148-150) "A leftover slot's members have no prime factor <= 6L + 1, and every member is below the
  section's top c_{k+2} < (6L + 1)^3, so each member is a prime or a product of exactly two primes above
  6L + 1." Status: stated as exact.
- b14. (L153-156) Leftover types: record stretch "0 / 9 / 3" (base 3, L = 579) and "0 / 1 / 0" (base 7,
  L = 254); 300 random stretches mean "13.9 / 5.6 / 0.7" and "9.4 / 1.0 / 0.07"; twin-free among the random
  0. Status: measured.
- b15. (L63-66) "The expected number of twins in (q^2, q^2 + 4q] by the twin density near q^2 is about
  1.3 q / ln^2 q: 4 at q = 53, 5 x 10^4 at q = 10^7." Status: stated estimate.

### c. UNEXPLAINED REGULARITIES

- c1. (L17-19, L66-67) The first twin above q^2 lies below the long arc for every prime q to 10^7, 0
  exceptions; "the worst case, q = 53 at 77% of the arc, has not moved since 10^4". Account given: "a count
  with a growing margin" (L63).
- c2. (L13-16, L56-57) "the first twin within a few cycles of the cut" at every computed link (offsets 2,
  16, 10 numbers on the base-3 chain; at most 160 numbers).
- c3. (L37-38) Twin-pair collision waste "measured on the anchored slots it is 2 to 5 times that for the
  small pairs" - no mechanism given for the factor.
- c4. (L129) "exactly one window per section is twin-free" in all three sections measured, while "the tail
  has enough strikes to cover the core's leftover in essentially every window".
- c5. (L129-132) The record run "is a window where the core's leftover is below average (12 against 20; 1
  against 10)"; at base 23 section 2, K = 0. Account given: "a coincidence of K independent placements"
  (L134).
- c6. (L69-70) The blind-class share falls 30.0%, 28.9%, 28.1% toward 26.7%; described as "fades with q",
  no mechanism given.
- c7. (L153-156) The record stretches have 0 PP while all 300 random stretches of the same length have PP
  (twin-free among the random: 0), with mean PP 13.9 and 9.4.

### d. OWNER'S WORDS

none. (No instruction, idea or prediction of the human is quoted or attributed in this document. "What
remains for the lanes", L58, and "That is where the Friday lanes go", L79, are the document's own planning
lines.)

### e. CLOSINGS

- e1. (L24-27) "so the 'start-of-section excess' of stacked_squares.md S6 is the gradual engagement of the
  newest machine: a count, not a structure." Class: (iv).
- e2. (L38-39, L73) "Cheapness is real, small, and concentrated in the smallest pairs: it cannot force a slot
  open by itself. Candidate 11a of the skeleton is a density correction, not a forcing." Class: (iv), with
  measured percentages (L33-36).
- e3. (L47-51) "the square is NOT richer: 322,186 twins above squares against 321,052 above controls (ratio
  1.0035)". Class: (i).
- e4. (L51-52) "A score 'how many small gears are blind at offset i' does not separate from the offset's
  position in the arc in the first-twin data; not claimed." Class: (v) - no numbers quoted.
- e5. (L63-68) "The arc bound is a count with a growing margin, not a structure. ... As evidence for the step
  it is strong; as a mechanism it is ROOT (existence by count)." Class: (iv) and (iii).
- e6. (L69-72) "The square fixes classes and adds no preference at large q." Class: (i), data 30.0% / 28.9%
  / 28.1% against 26.7%.
- e7. (L76-80) "every local measurement of the square's structure (blind classes, arc bound, cheapness) is
  either exact-but-a-count or fading. ... the square-start lead is closed as FACT (blind classes exact) and
  ROOT (existence in the arc)." Class: (iv) and (iii).
- e8. (L106-108) "That widening is the count again (the density of twins), stated as a record". Class: (iv).
- e9. (L114-116) "First reading (withdrawn): 'the core leaves 31% of the record run and the tail finishes
  it'. ... record_cover.py counted strikes, not leftovers." Class: withdrawn on a measurement error,
  replaced by the table L121-125 - nearest (i).
- e10. (L133-136) "the exact finish is a coincidence of K independent placements: the count, in the
  construction's own terms. A covering inequality (supply against demand) cannot close the step, because
  supply is never the constraint". Class: (iv) for the first sentence; (i) for the second (100.00% and
  99.95% of windows have T >= K).
- e11. (L161-164) "That is the parity barrier's object stated inside the construction (P against P1 P2), and
  it is where the count stops: a sign-sensitive count cannot separate PP from the P1 P2 pairs." Class:
  (iii).

### f. LOOSE ENDS

- f1. (L58-59) "What remains for the lanes: a property of a section's survivors, not a count, that the
  squaring preserves."
- f2. (L77-79) "The one input no counter-machine reproduces remains the recursion of the construction: a
  machine's gears are the survivors of the machines below. That is where the Friday lanes go".
- f3. (L108-110) "what the recursion would have to supply is a reason the record of machines 1..k, which are
  the survivors of the sections below, cannot reach the length of the section above them."
- f4. (L136-138) "what would have to be bounded is the core's minimum leftover over positions, which is the
  real-phase record of the core machine, the thing the loaded record rule bounds only with free phases."
- f5. (L140-144) "Net for Friday: ... It would have to be in the core's real-phase leftover: why the machines
  below, whose gears are the survivors of lower sections, cannot leave a window of the section's length
  with zero leftover."
- f6. (L161-162) "The step at the core is therefore: among the core's leftover slots of a stretch, whose
  members are all P or P1 P2, at least one is PP." Nothing after L164 picks it up.
- f7. (L51-52) The blind-count score: "not claimed".
- f8. (L37-38) The 2-to-5-times collision excess for small pairs: not followed.
- f9. (L121-125, L153-156) Supply/demand was run on three sections and leftover types on two (base 3 and
  base 7), with 300 random stretches each.

### g. CONSTRUCTION ARGUMENTS

- g1. (L24-27) "The newest machine engages only from the NEXT cut (gear g of machine k has its first genuine
  strike at g x p_k >= c_{k+1})". Stopped at L27: "a count, not a structure."
- g2. (L33, L36-39) "The twin gears dominate because the smallest gears (5, 7, 11, 13, 17, 19) are twins";
  "By arithmetic a twin pair collides on 4 of every p(p + 2) numbers against 4 of every p it strikes".
  Stopped at L38-39: "it cannot force a slot open by itself ... a density correction, not a forcing."
- g3. (L43-46) "gear g strikes offset i iff -6i or 2 - 6i is a nonzero square mod g ... Gears 5 and 7 are
  jointly blind at i = 5, 10, 12, 17 mod 35." Stopped at L49-51 and L57-58: "the square only fixes the
  classes by exact availability fractions"; "The square gives structure to WHERE (the blind classes, exact)
  and nothing to HOW MANY (the control census)."
- g4. (L84-86) "Inside section k+1 the slots struck by machines 1..k are all slots but the twins (band
  structure), so the composite record of machines 1..k on the section is the longest twin-free run of slots
  inside it, and the step at link k is exactly 'that record is shorter than the section'." Stopped at
  L106-110: "That widening is the count again ...; what the recursion would have to supply is a reason the
  record of machines 1..k ... cannot reach the length of the section above them."
- g5. (L116-118, L127-138) "The small gears cover their ordinary share of every window (5 covers 2/5, 7
  covers 2/7). Supply never binds"; the tail gears strike "at most one slot each per window". Stopped at
  L135-138: "A covering inequality (supply against demand) cannot close the step, because supply is never
  the constraint; what would have to be bounded is the core's minimum leftover over positions, which is the
  real-phase record of the core machine, the thing the loaded record rule bounds only with free phases."
- g6. (L148-150, L158-162) "every member is below the section's top c_{k+2} < (6L + 1)^3, so each member is
  a prime or a product of exactly two primes above 6L + 1"; "The step at the core is therefore: among the
  core's leftover slots of a stretch, whose members are all P or P1 P2, at least one is PP." Stopped at
  L162-164: "That is the parity barrier's object stated inside the construction (P against P1 P2), and it
  is where the count stops: a sign-sensitive count cannot separate PP from the P1 P2 pairs."
- g7. (L77-79) "the recursion of the construction: a machine's gears are the survivors of the machines
  below." Stopped at L79 (handed to "the Friday lanes"); restated at L140-144 without a further step.

---

## 4. research/proof/structured_families.md (lines 1-508)

Title (L1): "Structured families of slots: does a location rule beat existence? (branch)". Header (L3):
"Prover (lane: structured families), round 65, 2026-09-06". Parent (L10-12): "node R2 (whole-window
formulation) with ingredients from R2.a.i.a ..., node 3 (always-open columns), node 14 (the corridor), node
7b (the anchor rigid in every window)".

### a. OBJECTS

- a1. Vocabulary (L5-8): "column `k` is the pair `(6k-1, 6k+1)`; gear `g >= 5` strikes `k` iff
  `k = +-u_g (mod g)` with `6 u_g = g -+ 1`, i.e. the teeth of `g` are `+-6^{-1} (mod g)`; machine `{5..y}`;
  window = the certified range `(y, y'^2]` in columns, never a sliding run; section = the window's new part
  `(y^2, y'^2)`".
- a2. Window and section columns at level `q` (L29-32): "`k_lo = floor((q+1)/6) + 1 .. k_hi =
  (q'^2 - 1)/6 - 1`, `W = k_hi - k_lo + 1`"; "`k_s = (q^2 - 1)/6 + 1 .. k_hi`, `S = k_hi - k_s + 1`".
- a3. `P_y`, `m_y` (L38-39): "`P_y = 5 * 7 * ... * y` (the small primorial, gears only - the anchor 2, 3 is
  not in it), `m_y` = the number of gears `5..y`".
- a4. Family (a), primorial multiples (L41-43): "`A_y = { k : k = 0 (mod P_y) }` ... these are the translates
  of column 0 by the small machine's period (node 3(a)). Density `1/P_y`".
- a5. Family (b), neighbours of a full hit (L45-51): "`B_y = { k : k = c +- 1 (mod P_y), 36 c^2 = 1 (mod
  P_y) }` ... `c` is struck by EVERY gear up to `y`"; "`2^{m_y}` classes `c` and hence at most `2^{m_y + 1}`
  classes `k`".
- a6. Family (c)/(e), the small machine's own openings (L53-57): "`O_y = { k : k not a tooth of any
  g <= y }`, `|O_y| = prod_{5<=g<=y} (g-2)` classes mod `P_y`. `y = 7` is the corridor `E_35` (15 of 35),
  `y = 11` the corridor mod 385 (135 of 385), `y = 13` the anchor `{5..13}` of node 7b (1485 of 5005)."
- a7. Family (d), the islands (L59-62): "`I = { k : (k - k_0) mod 35 in {5, 10, 12, 17}, k > k_0 }` with
  `k_0 = (q^2 - 1)/6` the column of `q^2` (R2.a.i.a I6)".
- a8. Fair rate and excess (L68-70): "`rate_y(q) = prod_{y < g <= q} (1 - 2/g)`, excess
  `E = survivors / (n * rate_y(q))`"; normalised excess (L95, L188): "the excess divided by the window's".
- a9. Location rule (L13-16, L72-73): "naming such a set - a location rule"; "the family is open for them by
  construction - that is the whole content of a location rule".
- a10. Thickness (L105, L295): "`s = ln n / ln q`, `n` the family's size in the window".
- a11. Witness threshold (L126-127): "the last rung at which the family has no survivor in the window (and
  separately in the section)".
- a12. Per-gear take (L121, L381): "Take `= fresh_g / N_cur(g)` divided by `2/g`, binned by
  `t = ln g / ln q'` (7b's coordinate)".
- a13. Rungs (L160): "every prime `q` from 23 to 4999 (661 rungs)".
- a14. Matched-rate two-sample form (L212-214): "each family against the REST of `O_y` in the same sections
  ... a plain ratio of twins per member".

### b. EXACT LAWS

- b1. (L34) "Kernel fact used throughout: a column open under `{5..q}` in the window is a twin prime pair."
  Status: kernel fact (as named by the document).
- b2. (L47-49) "a gear's two teeth are never adjacent (`neighbour-of-hit`, kernel): teeth at distance 1
  would need `g - 2u_g = +-1` ... impossible for `g >= 5`". Status: kernel (as named).
- b3. (L64-68) Fair take: "For a gear `g > y`, `M` is invertible mod `g`, so `k mod g` is equidistributed
  over each class of the family; `g` strikes exactly two residues mod `g`; hence the take of `g` on the
  family is exactly `2/g` and NO CRT adjustment arises." Status: argued in the document.
- b4. (L75-86) "E -> e^{2 gamma}/4 = 0.79296 for EVERY family, with the small-gear factor cancelling
  exactly." Status: derived from the Hardy-Littlewood singular series and Mertens (stated as the "central
  prediction"). The same constant is written 0.79305 at L145, L207, L479.
- b5. (L172-173) "The SECTIONS `(q^2, q'^2)` are disjoint and tile `(529, 25030009]` - 4,170,919 columns,
  130,644 twins, each counted once." Status: exact construction, counted.
- b6. (L177-182, L505) "`O_y` ... contains EVERY twin of the window ... its excess is the window's excess
  identically"; "661 of 661 rungs, 5 values of `y`". Status: IDENTITY.
- b7. (L206-210; table L190-204) Section excess: "The common value is `0.7987 +- 0.0022`"; "flat across `q`
  (0.842, 0.798, 0.799, 0.804, 0.797 in the bands `q < 100, 300, 1000, 2500, 5000`)"; "Nothing is 2 sigma
  from 1" in the normalised excess. Status: measured, 661 rungs, 130,644 twins.
- b8. (L216-229) Matched-rate ratios: islands "1.00861 +- 0.00628 (1.4 sigma)", `b7` "1.00210 +- 0.00555",
  `a7` "0.98960 +- 0.01104", and six further rows. Status: measured.
- b9. (L233-240) Per-rung window excess at `q = 4999`: "window and every `o_y` 0.9121 +- 0.0025"; window fit
  "`0.7824 + 1.121/ln q`". Status: measured / fit.
- b10. (L268-274) "The emptiness is Poisson at the fair rate": observed against expected empties "`a7`
  28 / 32.3 (0.87), `a11` 253 / 266.0 (0.95), `a13` 579 / 585.0 (0.99), `a17` 656 / 655.7 (1.00), `a19`
  661 / 660.8 (1.00), `b13` 120 / 115.7 (1.04), `b17` 442 / 445.5 (0.99), `b19` 618 / 623.5 (0.99), `isl`
  3 / 3.0 (1.01)". Status: measured on sections.
- b11. (L276-278) "The window last-0 rung is where the expected count crosses one: `a13` last empty 419
  against `E < 1` last at 379; `a17` 2011 against 1879; ... `b17` 281 against 97; `b19` 1009 against 947."
  Status: measured.
- b12. (L286-291, L152) "`survivors(F) / survivors(window) = density(F) / prod_{5<=g<=y} (1 - 2/g)` ... the
  ratio is at most 1 with equality only for `F = O_y`." Status: "an identity, not a measurement".
- b13. (L316-323) "No row reaches 4.27, and no row reaches 2. The whole window sits at
  `s = 2 - ln 6/ln q`, rising from 1.62 to 1.79 over the range". Status: computed table (L298-314).
- b14. (L354-355, L501) "`A_y` is contained in `I` or disjoint from it, all-or-nothing at 661 of 661 rungs
  for `y = 7, 11, 13`, because `35 | P_y`. Non-empty at 217, 211, 149 rungs." Status: PROVED (`35 | P_y`).
- b15. (L356-360, L499) "gear 5 is barred at the column-0 offset for every `q`, without exception (661 of
  661)". Status: PROVED ("one line from `q^2 = 1, 4 mod 5`").
- b16. (L360-364, L500) "the primorial family is a `B = 7` island family exactly when `q = +-2 (mod 7)` -
  217 of 661 rungs (108 at `q = 2 mod 7`, 109 at `q = 5`, 0 at the other four classes), 0 disagreements".
  Status: PROVED (QRs `{1,2,4}` mod 7).
- b17. (L365-367, L502) "`A_7` is contained in `B_7` always ... `A_13 n B_13` is empty at every rung".
  Status: PROVED (`c = +-1 mod 35` is a full hit).
- b18. (L368-369, L504) "`k_0 mod 35` takes exactly six values - `{0, 13, 18, 20, 25, 28}`, one sixth of the
  rungs each - because `q^2` is a square mod 35." Status: PROVED.
- b19. (L369-372, L503) "`|B_7 n I|` is 1, 1, 3, 2, 4, 2 on them: at every rung at least one of `B_7`'s
  seven classes is an island class, mean 2.145". Status: EXACT (six shifts).
- b20. (L402-408, L508) Per-gear take: "All families with usable statistics agree to within 2% in every bin,
  and the small gears (`t < 0.65` ...) take exactly `2/g` to four decimals on every family". Status:
  MEASURED ("4 decimals, 5 families, 3 rungs").
- b21. (L506-507) "`b7` and every `O_y` have a survivor in the window and in the section", 661 of 661 rungs;
  "`a7` has a survivor in the window", 661 of 661 (28 empty sections). Status: MEASURED.
- b22. (L266) Islands: section last empty at 461, "3 (`q = 29, 41, 461`)" empties. Status: measured.
- b23. (L346-350) "Every intersection excess lies within 2.5 sigma of both family excesses". Status:
  measured (table L333-344).

### c. UNEXPLAINED REGULARITIES

- c1. (L339-340, L348-350) `b11 n isl` excess "0.7756 +- 0.0113", "2.5 sigma below 0.8035"; `b13 n isl`
  "0.7649 +- 0.0264", "1.5 sigma below"; both below. Disposal in the text: "nothing survives a multiplicity
  correction over ten pairs".
- c2. (L370-373) Mean `|B_7 n I|` 2.145 "against 1.867 under a uniform-within-the-corridor null ... the
  residual factor is 1.15 and carries no survival effect" - the residual 1.15 is given as the six-shift
  count, with no further account.
- c3. (L386-391, L397-400) The per-gear take curve at `t >= 0.65`: the `<0.65` bin reads 0.9838 / 0.9838 /
  0.9828 / 0.9835 / 0.9837 at `q = 4999` and 0.9888-0.9926 on sections, the same across families; bins above
  read 1.09, 1.34, 1.21, 0.59 (window) and 1.00, 1.32, 1.60, 1.82 (sections). Account given (L406-408): "the
  window-versus-section geometry (a gear above `sqrt(N)` strikes a survivor only when the cofactor is
  small) ...; this is 7b's curve reproduced".
- c4. (L208, L244) Section excess in the first band `q < 100` is 0.842 against 0.798-0.804 in the others;
  not discussed.
- c5. (L277) `b17` window last-0 "281 against 97" (the other rows agree more closely: 419/379, 2011/1879,
  1009/947); not discussed.
- c6. (L218) Islands against corridor non-islands "1.00861 +- 0.00628 (1.4 sigma)", and normalised 1.0061
  (1.1 sigma, L209-210): the largest tight departure in the table, read as "no excess" (L471-472).
- c7. (L269) `a7` empties 28 against 32.3 expected (0.87), the lowest ratio in the list.

### d. OWNER'S WORDS

- d1. (L13-16) "The question this branch asks is the owner's: does naming such a set - a location rule - buy
  anything over 'somewhere in the window', or is the set's survival decided by the same counting that the
  window is decided by?" (given in the document's words; only "somewhere in the window" is in quotation
  marks). Followed through: yes - five families, 661 rungs. What happened (L456-463): "DEAD as a route;
  FACT, exact, kept. No location rule pinpoints better than the window."; (L289-291) "Naming a location
  cannot gain; it loses exactly the family's density relative to the small machine's own opening set.";
  (L468) "A location rule can beat existence only if its definition involves the gears above `y`."
- Not the owner (recorded for attribution): "the brief's `1.00 +- 0.05`" (L90, L478); "the brief's (c) and
  (e)" (L177); "Item 4's condition" (L377); "The five families of the brief" (L456-457); "The trade-off the
  brief asked to state" (L460); "the round's goal - pinpoint a location inside the window with the lower
  machine only" (L465-466).

### e. CLOSINGS

- e1. Verdict (L456-463): "DEAD as a route; FACT, exact, kept. No location rule pinpoints better than the
  window." Class: (ii) by the document's own identity (L286-289) and mechanism (L410-415), with (i) measured
  data (table L190-204). The stated cause is the Hardy-Littlewood singular series cancelling the small-gear
  factor (L412-415).
- e2. (L465-468) "the round's goal ... cannot be reached by any family whose definition is a residue
  condition modulo the lower machine's period, because that period is invertible modulo every gear above it
  and therefore carries no information about them." Class: (ii), argument inside the document.
- e3. (L469-474) The islands: "the family measured here at 1.0061 +- 0.0054 - order one, no excess ... the
  island advantage is entirely in the SMALL gears' inability to reach, which is already priced into the
  family's density." Class: (i), measured.
- e4. Dead end (L478-481): "The brief's pre-registered `1.00 +- 0.05`. REFUTED at every family: the common
  value on the sections is 0.7987 +- 0.0022". Class: (i).
- e5. Dead end (L482-485): "Pooled window statistics. ... the pooled window excess for `a13` is 1.138 +-
  0.008 by a naive Poisson sigma and 1.017 +- 0.108 on the disjoint sections." Class: (i).
- e6. Dead end (L486-487): "`O_y` as a located family. It is the window; its excess agrees with the window's
  to four decimals by identity, so it can never be evidence of anything." Class: (ii), identity.
- e7. Dead end (L488-490): "The apparent factor 2.7 in the `B_7`/island overlap. 87% of it is the corridor
  ...; the residual is 1.15 and has no survival effect (`b7 n isl` excess 0.8014 +- 0.0058 against
  0.8035)." Class: (i).
- e8. Dead end (L491-493): "The thickness lever. Closed rather than dead: the whole window is at `s = 1.79`,
  short of `s = 4.27` by a factor `1.5e9` in `n` at `q = 4999`, and the gap does not close". Class: (iii)
  (the sieve limit `s > 4.27`, "node 3a, face A1", cited not re-derived, L449-450), with the document's
  numbers.
- e9. (L325-327) "Thickness decides whether a THEOREM can be quoted (never, here); the excess decides whether
  the object is worth naming (it is not, because the excess is 1)." Class: (iv).
- e10. (L271-272, L278, L433) "Not only the mean but the whole probability of missing is what counting
  says"; "The location rule starts working exactly when counting says it should." Class: (iv).
- e11. (L348-350) The low intersection excesses (`b11 n isl`, `b13 n isl`): "nothing survives a multiplicity
  correction over ten pairs". Class: (iv) (a statistical correction; no further test).
- e12. (L246-247) "the thin families' fits are noise." Class: (v).
- e13. (L377-379) "Item 4's condition ('the family with the largest measured excess, if any exceeds 1.05') is
  not triggered ... The per-gear pass is therefore run as the control". Class: a planned step replaced, with
  the reason given.

### f. LOOSE ENDS

- f1. (L468) "A location rule can beat existence only if its definition involves the gears above `y`."
  Nothing later in the document builds such a family; the islands are named as "the closest thing on the
  tree to such a definition" (L469) and measured at no excess.
- f2. (L339-340, L348) `b11 n isl` at 2.5 sigma below and `b13 n isl` at 1.5 sigma below: not re-tested.
- f3. (L336) `a11 n isl` excess "0.8697 +- 0.0464": not discussed.
- f4. (L209, L197-198) `b17` 1.052 and `b19` 1.054 normalised: "usable statistics" only for `b17` (1.0
  sigma); not extended.
- f5. (L321) "`a13` is at `s = 0.79` at `q = 4999` and reaches `s = 1` only near `q ~ 3e5`" - stated, not
  run (rungs stop at 4999).
- f6. (L436-438) The QR law: "This links node 3 and node R2.a.i.a for the first time." No next step named.
- f7. (L441-442) "Every rung has a neighbour-of-a-full-hit class that is also an island class." Recorded; no
  next step.
- f8. (L484-485) "Any branch pooling window counts across rungs must use sections instead." A method
  instruction to later branches.
- f9. (L508, L121-124) The per-gear take is reported at `q = 4999` (window) and pooled sections `q >= 101`;
  the summary row says "3 rungs"; the other "named rungs" are not tabulated in the document.
- f10. (L166-167) "The `a19` row of the matched table ... carries no information."

### g. CONSTRUCTION ARGUMENTS

- g1. Family (a) (L41-43): "Open for every `g <= y` because `0` is not a tooth (`+-6^{-1} != 0`); these are
  the translates of column 0 by the small machine's period". Stopped at L289-291: "Naming a location cannot
  gain ... `a7` 15, `a13` 1485, `a19` 378,675."
- g2. Family (b) (L45-51): "`k = c +- 1` is then open for every `g <= y` because a gear's two teeth are never
  adjacent". Stopped at L289-291 ("`b7` loses a factor 2.14").
- g3. Family (d) (L59-62): "An island offset is one no gear `<= 7` can reach at any `q`, so island columns
  are open for gears 5 and 7 by construction". Stopped at L471-474: "order one, no excess ... already priced
  into the family's density."
- g4. The fair rate (L64-73): "`M` is composed of gears `<= y` only. For a gear `g > y`, `M` is invertible
  mod `g`, so `k mod g` is equidistributed over each class of the family ... The small gears contribute
  nothing because the family is open for them by construction - that is the whole content of a location
  rule, and it is already priced in `n`." Stopped at L410-415: "the small-gear factor the family 'saves' by
  construction is exactly the factor by which its density is reduced. That is why the excess is the same
  number for every family - the location rule cancels itself."
- g5. P8 (L134-139): "the located family therefore beats the window only if
  `delta > prod_{5<=g<=y}(1-2/g)`, which is impossible since the family is a subset of `O_y`, whose density
  IS that product." Stopped at L286-291 (identity).
- g6. (L177-182) "`O_y` ... contains EVERY twin of the window, because a twin is open for every gear".
  Stopped at L182: "`O_y` is the window in different coordinates."
- g7. (L169-175) "consecutive windows share almost everything, so a pooled window statistic over many rungs
  counts the same twins hundreds of times". Stopped there (sections used instead).
- g8. (L236-238) "The window sits above the section (0.912 against 0.799) for a mechanical reason: the window
  reaches down to `q`, where twins are four times denser than at `q'^2`, and the fair rate is a single
  number for the whole range." Stopped there.
- g9. The QR law (L356-364): "the column-0 translates sit at offset `i = -k_0`, so `-6i = q^2 - 1` and
  `2 - 6i = q^2 + 1` ... gear 5 is barred at the column-0 offset for every `q` ... the primorial family is a
  `B = 7` island family exactly when `q = +-2 (mod 7)`". Stopped at L437-438: "is a `B = 7` island family on
  exactly one third of the rungs and never on the other two thirds. This links node 3 and node R2.a.i.a for
  the first time."
- g10. (L365-373) "`c = 1` and `c = 34` are struck by both 5 and 7, so column 0 is a neighbour of a full
  hit"; "`k_0 mod 35` takes exactly six values ... because `q^2` is a square mod 35. The island set
  therefore has only six positions relative to the corridor". Stopped at L372-373: "the residual factor is
  1.15 and carries no survival effect."
- g11. (L406-408) "The departures at `t > 0.8` are the window-versus-section geometry (a gear above
  `sqrt(N)` strikes a survivor only when the cofactor is small), identical family by family". Stopped there.
- g12. (L319-323) "Every proper family is thinner: `b7` by a constant factor (its whole `s` loss is
  `ln 5 / ln q`), the primorial families by `ln P_y / ln q` ... The thickness order is permanent". Stopped
  at L322-323: "the whole table is on the wrong side of the sieve limit by nine orders of magnitude in `n`."
- g13. Final stop (L465-469): "cannot be reached by any family whose definition is a residue condition
  modulo the lower machine's period, because that period is invertible modulo every gear above it ... A
  location rule can beat existence only if its definition involves the gears above `y`."

---

## 5. research/proof/submachine_fibres.md (lines 1-676)

Title (L1): "Fibres of a sub-machine". Header (L3-7): "Prover lane, round 54. Branch node R2.c.ii, child of
`research/proof/distortion_method.md` (R2.c), opened by the unstick file's reading-as-a-whole item 3 and by
R2.c Idea 1 of `research/proof/dead_branches_reopened_2.md`". Sibling (L9-10): `block_moment.md` (R2.c.i).

### a. OBJECTS

- a1. Column, gear, machine, window (L22-26): "Column `k` is the pair `(6k-1, 6k+1)`. Gear `g >= 5` strikes
  `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} mod g`. The machine `M = {5..q}`; the window is the columns
  `k_lo = floor((q+1)/6) + 1 .. k_hi = (q'^2-1)/6`, `L = W(q) = k_hi - k_lo + 1`".
- a2. The engine (L28-38): "BBMST Invent. math. 228 (2022) Theorem 3.1 in the form r51 reduced it to and r52
  proved partition-agnostic: process the gears in some order carrying a probability measure `P_i` on the
  interval; at stage `i` choose ANY partition of the interval into parts ... if `eta = sum_i min{M_i^(1),
  M_i^(2)/(4 d(1-d))} < 1` ... then the gears do not cover the interval."
- a3. Sub-machine (L40-42): "Fix a cut `a` and let `S = {5..a}` be the SUB-MACHINE, `Q_s = prod_{g in S} g`
  its period (a gear-primorial: `1, 5, 35, 385, 5005, 85085, 1616615, ...`), with `Q_s <= L`."
- a4. The sub-machine fibre partition (L42-46): "for a gear `g_i in S` (a small gear): the parts are the
  classes mod `Q_{<i} = g_1...g_{i-1}` (the refining partition ...); for a gear `g_i > a` (a big gear): the
  parts are FROZEN at the classes mod `Q_s`."
- a5. Fibre (L48-49): "A part of the frozen partition is a fibre: an arithmetic progression of step `Q_s`
  inside the window, with `m = L / Q_s` columns (`+- 1`)."
- a6. The budget (L186-187): "`M_g^(1) = E_P[alpha_g]`, `M_g^(2) = E_P[alpha_g^2]`, `term_g = min{M^(1),
  M^(2)}`, `eta_SF = sum_g term_g < 1 ==> the gears do not cover I`".
- a7. (L183-184) "`U_{<g}` for the columns of `I` no gear below `g` strikes, `s_f` for `|U_{<g} ∩ f|` in a
  fibre `f`, and `S_g` for `g`'s strike set."
- a8. `rho_g(f)` (L218): "`alpha_g(f) = (2/g) rho_g(f)`, `rho_g(f) = 1` iff `U_{<g} ∩ f` is equidistributed
  mod `g`."
- a9. Cross-fibre term (L116-119, L227): "`V_g = Var_f(alpha_g)` under the equal fibre weights, i.e. the L2
  discrepancy of gear `g`'s strikes across the residue classes of `Q_s`: with `D_f(g) = (fresh strikes in
  f) - 2 s_f/g`".
- a10. SF-CAP (L105, L335-338): "`alpha_g(f) <= min(1, 2 ceil(m/g) / (m - sum_{a < h < g} 2 ceil(m/h)))`";
  "accepted only while that bound itself stays `<= 1/2`".
- a11. The two cuts (L240-247): "the brief's default (`Q_s` = the largest gear-primorial below `W`)"; "the
  exactness cut (`Q_s` the largest gear-primorial with `Q_s q <= W`, so EVERY gear has whole classes in
  every fibre)".
- a12. N1 (L82-83): "The constraint N1 of the unstick file says a covering argument must keep exact first
  moments."
- a13. The three budgets of R3 (L306-308): "`eta_real` is the machine's own budget; `eta_maxphase` replaces
  EACH gear's tooth pair by the worst of its `(g-1)/2` pairs on the same survivors (a single-phase
  adversary, one gear at a time); `eta_apriori` is the only bound available with no equidistribution input,
  `((2/g)/Pi_{<g})^2`."
- a14. `C*` (L383-384): "`eta <= sum_g (2/g + C/s_min(g))^2`; `C*` is the largest `C` keeping that below 1."
- a15. `L*_SF(q)` (L349-350): "the shortest interval SF-CAP can rule out, minimised over the cut".
- a16. MILP witnesses and the ladder (L128-129, L429-430): "an interval of `A(K) - 1` columns actually
  covered by `K` gears"; `A(K)`, `W_{K+1}` (table L448).
- a17. Room (L628): "`room = 1 - sum_{5<=g<=q} 4/g^2 = 0.6360` at `q = 997`".
- a18. The cross-fibre input (L606-608): "`mean_f (D_f(g)/s_f)^2 <= (C/s_min)^2` with `D_f(g) = |U_{<g} ∩
  S_g ∩ f| - 2 |U_{<g} ∩ f| / g`, uniformly over the gears, with `C <= C*(q)`".

### b. EXACT LAWS

- b1. E1 (L192-201, L639): "The measure is uniform on each part's survivors, and every live part keeps its
  `P_0` mass. Proved by induction with `delta = 1/2`, provided every earlier `alpha <= 1/2`." Status: proved
  by induction.
- b2. E2 (L203-210, L640): "`alpha_{g_i} = 2/g_i + theta`, `|theta| <= 2/m_i`, exactly, no hypothesis,
  whenever `Q_{<i} g_i <= L`." Status: PROVED.
- b3. E3 (L212-222): "the FIRST big gear also has `alpha = 2/g + O(2/m)` exactly, with `m = L/Q_s`. PROVED.";
  "`rho_g(f) = 1` is a THEOREM exactly when ... `Q_{<g} g <= L`". Status: proved for the first big gear;
  hypothesis from the second.
- b4. E4 (L224-232): "`M_g^(2) = (mean_f alpha_g(f))^2 + Var_f(alpha_g)`"; "Over a full period of `Q_s`
  times the gears below `g` times `g`, every `D_f = 0` by CRT (verified exactly, R5), so `eta_SF = sum
  4/g^2 < 0.36455` there." Status: stated with CRT; verified at three gears (b16).
- b5. R1 exactness cut (L257-262): "from q = 23 Q_s = 5; from q = 199 Q_s = 35; from q = 2297 Q_s = 385;
  from q = 29989 Q_s = 5005". Status: computed (predicted 210, 2310, 30030, L149).
- b6. R1 default cut (L264-269): fibre length "1.58, 4.37, 1.48, 8.41, 1.99, 7.85, 2.58" at
  `q = 59 .. 4999`; "The default cut violates N1 at every machine." Status: computed.
- b7. R2 (L296, L641): "The budget is monotone increasing in `Q_s` at every machine, with no exception in 27
  cells." Status: exact, 0 exceptions, `q = 59, 97, 199, 499, 997, 1999`.
- b8. R2 cross-validation (L297-299, L642): `Q_s = 1` "against r52's `0.35816, 0.35855, 0.36523, 0.36586,
  0.36545`, and the refining column against r51's `1.074, 1.224, 1.469, 1.707, 1.905`". Status: exact,
  cross-validated (10).
- b9. R3 (L310-321, L644): "`sum V_g = 0.0041 -> 0.0002` against room `0.636`"; "`sum_g Var_f(alpha_g) <=
  0.0078` at the exactness cut", worst `0.00778` at `q = 199`. Status: measured, 6 machines.
- b10. R3 (L322-324, L645): "`eta_maxphase` falls `0.411, 0.392, 0.392, 0.374, 0.369, 0.367` towards `sum
  4/g^2 = 0.364`." Status: exact, "6 machines, 502 gear sweeps", every gear re-phased one at a time.
- b11. R3 (L327-328): "`eta_apriori / eta_maxphase = 4.65, 5.62, 6.84, 8.10, 8.65, 8.98` ... and it is
  GROWING." Status: computed.
- b12. R3 (L330-331): "The real teeth's rank among all `(g-1)/2` pairs averages `0.48 .. 0.60`". Status:
  measured.
- b13. R4 (L340-347, L646): SF-CAP at `L = W(q)`: eta `1.00 .. 1.72` at 14 primes `q = 17 .. 1999`, "The
  closest any window comes is `q = 37` at `1.0033`"; "the sub-machine fibre engine proves nothing
  unconditional about any window." Status: exact.
- b14. R4 thresholds (L353-370, L647): `L*_SF(q) = 1.30e2 .. 1e39` at `q = 17 .. 1999`; `t = 0` "none";
  `t = all` `8.51e4 .. 1e841`; "better by 3 to 801 orders of magnitude"; "The cut sits at
  `ln a / ln q = 0.517 .. 0.660`, mean `0.583`"; "`L*_SF(q) = exp((1+o(1)) theta(q^{0.60}))`". Status:
  exact computation (the asymptotic form is stated).
- b15. Cut condition (L110-111, L366-367, L523-524): "the cut must make `sum_{a<g<=q} 2/g < 1`, and
  `2(lnln q - lnln a) < 1` gives exactly" `ln a / ln q > e^{-1/2} = 0.6065`. Status: derived.
- b16. R5 full-period control (L374-381, L643): "max|D_f| = 0.000e+00" on the periods of `{5..11}`,
  `{5..13}`, `{5..17}` with `Q_s = 35`. Status: exact, 3 gears.
- b17. R5 pricing (L386-403): `C* = 6.11, 11.35, 4.79, 15.28, 38.11, 94.80` at `q = 59 .. 1999`; "`C*` grows
  like `q^{1.30}` between `q = 199` and `q = 1999`; the measured discrepancy grows like `q^{0.66}` ... the
  machine's headroom widens with `q`, from 1.38 to 5.98." Status: measured.
- b18. R5 against 7b (L405-412): 7b's "`|D_fresh| <= 6.4` ... and `max |D_raw| = 26.3` over all 663 levels";
  "`eta` at `C = 30` is `0.78` at `q = 997` and `0.45` at `q = 1999`". Status: cited (7b) and computed.
- b19. R5 where the variance sits (L419-425): "`V_g` is `0.000000` through `g = 19`, rises to `~5e-6` in the
  middle band, falls back at the top; ... the real pair's rank is at the top (1.000) for the middle band
  `g = 137 .. 419` and at the bottom (0.002) for the top gears". Status: measured, `q = 997`, `Q_s = 35`.
- b20. R6 (L432-444, L648): exact `eta_SF >= 1` on "Nine witnesses, every cut, no failure; the minimum is
  1.21" (`K = 4..12`). Status: exact.
- b21. R7 (L448-465, L649): "`L*_SF >= A(K) - 1` everywhere" (`K = 1..12`), "the unconditional envelope
  proves the open lemma only at `K = 1`". Status: exact.
- b22. R7 (L473-487, L650): engine's `M^(1)` against `2 ceil(L/g)/L` on covered witnesses: "Nine refuting
  instances, ratios 1.80 to 3.63". Status: exact, `K = 4..12`.
- b23. SF-CAP as a statement (L591-596): "If every `alpha_i <= 1/2` and `sum_i alpha_i^2 < 1`, the gears do
  not cover `I`." Status: "What the sub-machine fibre engine proves unconditionally"; "a theorem, not a
  measurement" is said of item 2 (L556-557), "the first fully unconditional localised distortion bound on
  the tree" of SF-CAP (L558).
- b24. The provable head (L619-622): "`Q_{<g} g <= W` holds for `g <= 11, 11, 13, 13, 17, 17` at
  `q = 59 .. 1999`, and for those gears `rho_g(f) = 1` is a theorem by CRT ... worth `0.275 .. 0.312`".
  Status: proved (CRT) for the head.
- b25. The residual (L628-630): "the real machine spends `0.0007` of it, a worst-phase adversary `0.005`,
  and the only input-free bound `2.82` - a factor `4.4` over." Status: computed, `q = 997`.

### c. UNEXPLAINED REGULARITIES

- c1. (L320-321, L537) The real machine's cross-fibre term `sum V_g = 0.0041 -> 0.0002`, "a two-thousandth
  of the room", at all six machines; the document names this as the unproved input (L603-608).
- c2. (L401-403) "the measured discrepancy grows like `q^{0.66}`, the square-root rate" - no mechanism
  given.
- c3. (L422-425) "the real pair's rank is at the top (1.000) for the middle band `g = 137 .. 419` and at the
  bottom (0.002) for the top gears - 7b's band law in the fibre coordinate." Named, no mechanism given
  here.
- c4. (L330-331) Mean rank of the real teeth "`0.48 .. 0.60` - undistinguished, as 7b found on the section".
- c5. (L310-316, L420-421) `max|D_f|` located at `g = 13, 17, 43, 59, 59, 47` for `q = 59 .. 1999`; "peaks
  at `11.2` at `g = 59`" at `q = 997`. No mechanism given for the location.
- c6. (L322-326, L564-567) `eta_maxphase` falls toward `sum 4/g^2` as `q` grows. One sentence of reason is
  given ("the gear has ONE phase and the `Q_s` fibres see `Q_s` different induced phases, so no phase can
  be bad in all of them"); it is not proved.
- c7. (L342-346) SF-CAP eta at the window, `1.08, 1.19, 1.70, 1.34, 1.63, 1.00, 1.05, 1.72, 1.20, 1.08,
  1.21, 1.33, 1.20, 1.17` at `q = 17 .. 1999`: not monotone, closest at `q = 37` (1.0033); no account of
  the pattern.
- c8. (L473-482) The engine's `M^(1)` exceeds the uniform value by `1.80` to `3.63` at the worst gear on
  every one of nine covered witnesses.

### d. OWNER'S WORDS

none attributed to the owner. The one quoted idea (L5-7) is attributed to documents, not to a person:
"opened by the unstick file's reading-as-a-whole item 3 and by R2.c Idea 1 of
`research/proof/dead_branches_reopened_2.md`: *'Collapse happens when the product of gears used exceeds
the interval. Use fibres modulo the product of the small gears only (which fits the window) and treat the
remaining gears as a perturbation inside each fibre.'*" Followed through: yes, the whole branch. What
happened (L585-587): "Outcome (B): the sub-machine cut improves the exponent of the addressable length and
yields the first unconditional localised bound, and it stays super-polynomial. DEAD as a route to
`F(y) < y^2/6`; it leaves a theorem and a sharply located residual." (Not counted as an owner item.)
Also not the owner: "the brief's default `Q_s`" (L85, L240); "The constraint N1 of the unstick file" (L82).

### e. CLOSINGS

- e1. Verdict (L585-587, L598-601): "DEAD as a route to `F(y) < y^2/6`"; "No window of any machine from
  `q = 17` up. Growth `exp((1+o(1)) theta(q^{0.6065}))`". Class: (ii), by the document's own computation
  (table L342-343, L353-361) and the cut-condition argument (L527-533).
- e2. Dead end (L656-659): "'Fibres modulo the largest gear-primorial below the window keep the engine's
  content.' DEAD: those fibres hold `1.48` to `8.41` columns at `q = 59..4999`". Class: (i).
- e3. Dead end (L660-663): "'A coarser congruence partition keeps the second moment fractional and beats the
  collapse.' DEAD as an improvement ... the coarse end is r52's one block, the trivial criterion (wall 5g).
  Refuting instance: the whole monotone table, 27 cells." Class: (i).
- e4. Dead end (L664-666): "'The freeze keeps CRT evaluability above the sub-machine.' DEAD: it keeps it for
  exactly one gear." Class: (ii), argument E3 (L212-222).
- e5. Dead end (L667-669): "'7b's proved rigidity bounds the cross-fibre term.' DEAD: 7b bounds a signed
  aggregate over the window; the budget needs a mean square per residue class of `Q_s`, and no signed bound
  implies an L2 one." Class: (ii) by a stated argument; no refuting instance is quoted.
- e6. Dead end (L670-673): "'The localised distortion budget proves `A(K) < W_{K+1}` for `K <= 10`
  unconditionally.' DEAD as stated, refuted by r50's own covered witnesses ... (nine instances, `K = 4..12`;
  worst `K = 9`, `g = 37`, `0.21667` against `0.05970`)." Class: (i).
- e7. Dead end (L674-676): "'Choose the cut better.' DEAD: the cut is optimised over every admissible value
  at every `q` in both tables; the capacity sum forces `ln a / ln q > e^{-1/2}`". Class: (ii).
- e8. (L610-617) "Is it again a level of distribution? Precisely: ... level 1/2 - the Bombieri-Vinogradov
  range in exponent, but demanded for every modulus and every class ... an average-form input at this level
  is face A from the covering side, exactly as r51 said." Class: (iii).
- e9. (L625-626) "periodic-set-in-a-short-interval for the head (proved, five gears), level-of-distribution
  for everything above it (open)." Class: (iii) for the part above the head; marked open, not dead.
- e10. (L340-347) "On the real window it is vacuous at every machine ... P6 confirmed". Class: (i), table
  L342-343.
- e11. (L301-302, L512-514) "So there is no sweet spot" (Outcome A, L165-166). Class: (i), 27 cells; with
  the argument "what a finer partition buys in CRT it pays in second moment, exactly".
- e12. (L152, L156-159) P4's "`C < 5` needed": "REFUTED" - "`C*` GROWS: `4.8, 15.3, 38.1, 94.8`". Class: (i).
- e13. (L9-10) Reported of the sibling: "`block_moment.md` (R2.c.i), which replaced the congruence fibres by
  arithmetic blocks and died on the conditioning." Class: not classifiable from this document (closing
  made elsewhere).

### f. LOOSE ENDS

- f1. (L603-608) "What it needs" - the cross-fibre input, `mean_f (D_f(g)/s_f)^2 <= (C/s_min)^2` uniformly
  over the gears. Not proved; nothing later in the document attempts it.
- f2. (L625-626) "level-of-distribution for everything above it (open)."
- f3. (L628-631) "Nothing between the two is decided by any counting argument on the tree."
- f4. (L410-412, L572-575) "The branch does not need a saving in the discrepancy - a fixed constant would
  do, for all large `q`"; "the difficulty is entirely at small `q` and entirely in the NORM: signed
  aggregate (7b, proved) against mean square per residue class (needed)."
- f5. (L324-326) "The reason is structural (section 4): the gear has ONE phase and the `Q_s` fibres see `Q_s`
  different induced phases, so no phase can be bad in all of them." Section 4 (L491-540) gives measured
  values for the single-phase adversary (L537-538) and no further argument for this sentence.
- f6. (L306-308) The adversary of R3 is "a single-phase adversary, one gear at a time"; no joint re-phasing
  of several gears is reported.
- f7. (L643) The full-period control is run at three gears (`g = 11, 13, 17`, `Q_s = 35`).
- f8. (L422-425) "7b's band law in the fibre coordinate" - recorded, not taken further.
- f9. (L128-130, L153, L432-441) P5 says "passed at all 12"; the exact-`eta_SF` gate table has nine
  witnesses, `K = 4..12`.
- f10. Values as written that differ: cut exponent mean "0.583" (L366) and "0.59" (L151); the input-free
  bound "`2.82` - a factor `4.4` over" (L630), "5 to 9 times over" (L538), `eta_apriori = 3.1886` at
  `q = 997` (L315).
- f11. (L246-247) The exactness cut "reaches four gears only at `q ~ 3e4`"; the engine tables stop at
  `q = 1999`.

### g. CONSTRUCTION ARGUMENTS

- g1. The head (L56-60, L203-210): "every part is a full class mod `Q_{<i}`, hence entirely surviving or
  entirely dead, and by CRT `alpha_i = 2/g_i` on every live part, exactly, provided ... `Q_{<i} g_i <= L`."
  Stopped at the proviso `Q_{<i} g_i <= L` (L210).
- g2. The freeze (L61-66, L212-222): "a live fibre is a class mod `Q_s` that no small gear strikes, so all
  `m` of its columns survive the sub-machine. The first big gear therefore strikes exactly `2/g` of a live
  fibre". Stopped at L214-222: "From the SECOND big gear on, the fibre is only partly alive; `P` is uniform
  on the fibre's survivors, but those survivors are not a union of classes mod `g` ... THE HYPOTHESIS
  ENTERS HERE, and nowhere else."
- g3. Equal weights (L198-201): "the live fibres carry EQUAL weight `1/N_live`, not weight proportional to
  their survivor counts ... an over-struck fibre is renormalised, not averaged away." Stopped at the proviso
  "provided every earlier `alpha <= 1/2`" (L193).
- g4. The object (L229-232): "Over a full period ... every `D_f = 0` by CRT ... On the window the entire
  content of the branch is `sum_g Var_f(alpha_g)`, and it is an interval discrepancy". Stopped at L538-540:
  "The missing statement is not about size but about norm: 7b proved a signed aggregate, the budget needs a
  mean square per class."
- g5. SF-CAP (L101-105): "In a live fibre the survivor count starts at `m` ... and each big gear removes at
  most `2 ceil(m/g)` columns, so [SF-CAP] is UNCONDITIONAL." Stopped at L340: "On the real window it is
  vacuous at every machine."
- g6. What the freeze buys (L493-504): "Freezing the partition at `Q_s` keeps the fibres long for ever, and
  the head still kills WHOLE fibres ... But the second big gear meets a measure that is uniform on the
  fibre's SURVIVORS, not on the fibre, and the CRT has nothing to say about that." Stopped at L503-504: "The
  freeze buys exactly one gear of exact evaluation and then hands back the same conditioning r52 met with
  blocks."
- g7. The three regimes (L506-514): "Evaluability and budget are the same axis, pulling opposite ways."
  Stopped at L513-514: "There is no sweet spot because there is nothing to trade: what a finer partition
  buys in CRT it pays in second moment, exactly."
- g8. Where the sub-machine wins (L516-525): "In a block, gears 5 and 7 have already removed
  `2/5 + 2/7 = 0.686` of the columns before the first big gear acts, and a theorem cannot say which ... In a
  live fibre the head has removed NOTHING - the fibres it kills are other fibres - so the denominator starts
  at `1` ... The sub-machine converts the head's kills from a loss of density into a loss of fibres".
  Stopped at L522-524: "limited by the capacity of the TAIL alone, and the cut must satisfy
  `sum_{a<g<=q} 2/g < 1`".
- g9. Why super-polynomial (L527-533): "The condition `sum_{a<g<=q} 2/g < 1` forces the sub-machine to
  contain every gear up to `q^{0.6065}`, so `Q_s = exp(theta(q^{0.6065}))`, and the interval must hold
  enough fibres for the ceilings to be free: `L >= Q_s q` times a constant. The capacity sum `2 log log q`
  diverges, so no fixed sub-machine ever suffices". Stopped there.
- g10. One phase (L325-326, L566): "the gear has ONE phase and the `Q_s` fibres see `Q_s` different induced
  phases, so no phase can be bad in all of them." Stopped there (measured in R3, not proved).
- g11. r51's first-moment step (L467-471): "Under the engine's own measure `M^(1)` is `P_{i-1}(B_i)`, and
  `P_{i-1}` is uniform on the LIVE parts only, so that step assumes the gear's strikes are shared fairly
  between live and dead parts. On the covered witnesses it is false". Stopped at L484-487: "conditional on
  an equidistribution step of exactly the kind the wall keeps naming, not unconditional. SF-CAP is what
  remains when that step is removed, and it reaches `K = 1`."
- g12. Against 7b (L413-417): "A signed aggregate bound implies nothing about an L2 spread - cancellation
  across fibres is exactly what the square removes." Stopped there.
- g13. Periodic or not (L619-626): "From the sixth gear the period `Q_{<g}` exceeds the window and `U_{<g}`
  is no longer periodic on the scale of the interval, so 7b's interval-discrepancy argument ... does not
  extend there." Stopped at L625-626 ("open").
- g14. The ladder (L463-465): "`W_{K+1} ~ 300` columns leave `m = L/Q_s` in the tens, and the ceiling `2/m`
  swamps `2/g` for every gear above 13." Stopped there.
- g15. Exactness (L236-243): "Per fibre the first moment is exact up to the ceiling `2/m` iff the fibre holds
  whole classes mod `g`, which needs `Q_s g <= L`"; at the default cut "the first moment is exact for no big
  gear at all, and the engine there is a relabelled collapse." Stopped there.
- g16. P4 reversed (L156-159): "the fibres get longer faster than the gears multiply, so the needed bound
  GROWS like `q^{1.3}` while the measured discrepancy grows like `q^{0.66}`". Stopped there.

---

## Lane totals

Documents: 5.

| letter | doc 1 | doc 2 | doc 3 | doc 4 | doc 5 | total |
|---|---|---|---|---|---|---|
| a. objects | 18 | 18 | 11 | 14 | 18 | 79 |
| b. exact laws | 29 | 20 | 15 | 23 | 25 | 112 |
| c. unexplained regularities | 10 | 8 | 7 | 7 | 8 | 40 |
| d. owner's words | 2 | 1 | 0 | 1 | 0 | 4 |
| e. closings | 11 | 17 | 11 | 13 | 13 | 65 |
| f. loose ends | 12 | 10 | 9 | 10 | 11 | 52 |
| g. construction arguments | 14 | 15 | 7 | 13 | 16 | 65 |

Coverage: every line of every listed range was read with the Read tool, in order (square_vector.md 1-787,
stacked_squares.md 1-839, step_evidence.md 1-164, structured_families.md 1-508, submachine_fibres.md 1-676).
Nothing in the list was left unread. No file outside the list was opened other than the list itself.

LANE 20 COMPLETE
