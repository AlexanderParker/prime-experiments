# research/proof/second_moment.md

## Objects

- a1. The arc `d(q) = 2 u_q (mod q)`: "the top gear's forward tooth arc: `(q+1)/3` if `q = 5 (mod 6)` - the SHORT arc; `(2q+1)/3` if `q = 1 (mod 6)` - the LONG arc" (L21-23).
- a2. The island set: "`I(q) = { i : i = 12 (mod 35), 1 <= i < d(q) }`, `m(q) = |I(q)|`" - "the ONE-CLASS witness set of N-I2 and the FULL arc" (L25-29).
- a3. Open: "Island `i` is OPEN at `q` iff no gear `g` prime with `7 < g <= q` divides `q^2 + 6i - 2` or `q^2 + 6i`" (L37-38).
- a4. The count `N(q) = #{ i in I(q) : i open }`; the witness `N(q) >= 1`; the band `A(X) = { q in [X, 2X] : gcd(q, 30) = 1 }` (L46-50).
- a5. `chi_g(i)` in `{0, 1, 2}` "counts how many of the two targets `-6i`, `2 - 6i` are NONZERO quadratic residues mod `g`"; `a_g(i) = 2 chi_g(i) / (g - 1)` (L60-62).
- a6. The overlap `o_g(i, j) = # classes of q mod g that strike BOTH i and j` (L64-66).
- a7. Densities `rho_2(i, j)`, `rho_1(i)` (L70-73); `C(i,j) = rho_2(i,j) - rho_1(i) rho_1(j)` (L298).
- a8. Per-gear log correction `L_g(i, j) = log[(1 - a_i - a_j + o/(g-1)) / ((1 - a_i)(1 - a_j))]` (L110, L264).
- a9. `mu-hat(q) = m(q) prod_{7 < g <= q}(1 - 2/g)` (L122); `mu* = mu-hat / (4 e^{-2 gamma})` "the mean-rate model with the `s = 2` correction" (L372); `B(X) := (1/|A|) sum_{q in A} (N(q) - mu*(q))^2 / mu*(q)^2` (L447; pre-registered with `mu-hat` at L123).
- a10. `Var_model(q) = mu + sum_{i != j} rho_2 - mu^2 = mu - sum_i rho_1(i)^2 + sum_{i != j} C(i,j)` (L326).
- a11. The equidistributed core: the largest set of gears above 7 with product `<= X` (L129-132).
- a12. The divisor family `g | delta` and the two separation families `g | 3 delta -+ 1` (L95-97, L272-273).
- a13. The version restricted to `q` coprime to 210 (L194-196).
- a14. The twin-certified object: "Take `q = 5 (mod 6)` and `gcd(q, 7) = 1`; then `d = (q+1)/3` ... An open island is then a pair of integers below `(q+1)^2` with no prime factor at most `q`: both are prime, and they are twins." (L474-478); band `A''`.
- a15. `F(X)`: "the number of `q = 5 (mod 6)`, `gcd(q, 7) = 1`, in `[X, 2X]` with no open island of class `12 (mod 35)` in `[1, (q+1)/3)`" (L559-560).

## Laws, each with its status

- b1. N-M1 (the overlap law): `o_g(i,j)` is `2 chi_g(i)` if `g | delta`; `2` if `g | 3 delta - 1` or `g | 3 delta + 1` and the shared target is a nonzero QR; `0` otherwise; "`o_g` is NEVER odd, and the gears that correlate two islands at separation `delta` are exactly the prime factors above 7 of `delta`, `3 delta - 1` and `3 delta + 1`" (L205-214). Derived in 0.2 (L75-84); exhaustive check "359,712,683 cells", 0 exceptions on four checks (L216-224).
- b2. N-M2 (joint density): `rho_2(i, j) = prod_{7 < g <= q} ( 1 - a_g(i) - a_g(j) + o_g(i, j)/(g - 1) )`, "CRT, one factor per gear, exact" (L68-71); "630 checks, worst deviation 1.11e-16" (L249); derived variance matches the full-period variance, worst `dVar` 5.44e-12 (L254-259).
- b3. Doubling law (N-R6, cited): "gear `g` strikes offset `i` for exactly `2 chi_g(i)` classes of `q mod g`" (L60-61).
- b4. Expansion `L_g = o/(g-1) - a_i a_j + O(1/g^3)` (L266-268); measured at `q = 65003`: "The generic deficit is `-4.05/g^2` to within 1% for every gear from 31 to 983"; repayment "89% to 94% while `g` is well below the island count, then falls to exactly 50.0% at `g = 619 = m` and to 32-39% above it" (L283-285).
- b5. "`sum C` is LINEAR in `mu`": `sum C / mu` = -0.1491, -0.1541, -0.1571 at `q` = 15259, 30307, 60727 (L315-321). Measured (exact model sums).
- b6. N-M3: "`Var_model/mu` in [0.7625, 0.8147], never once above 0.82, and split cleanly by arc - 0.802 to 0.815 on the short arc, 0.762 to 0.793 on the long arc" at 42 sampled `q`; "`Var_model/mu = 1 - (mean opening density) - |sum C|/mu`" (L340-348).
- b7. Band moments, every `q` coprime to 30 in `[1000, 128000]` (33,868 machines): table L362-370; failures 52, 37, 12, 3, 0, 0, 0. Exact.
- b8. First moment: `mu*` "lands on the truth to 2% at every band (and to 0.3% once the multiples of 7 of 1.1 are removed) - the `4 e^{-2 gamma} = 1.26190` handicap ... confirmed on 33,868 machines" (L372-375). Measured.
- b9. "`Var/E^2` tends to a positive constant near 0.145" (L387-390); "By `X = 64000`, 85% of the measured variance is the systematic run of `mu(q)` across the band ... and only 12% is fluctuation" (L412-414). Measured.
- b10. `Var[N - mu*]` against the CRT prediction: ratios 0.875, 0.940, 0.835, 0.944, 0.893, 0.926, 0.953 (L423-431).
- b11. Identity: "`#{ q in A(X) : N(q) = 0 } / |A(X)| <= B(X)` ... with no hypothesis at all" (L444-450).
- b12. "`B(X) = 11.4 (ln X)^2 / X` to within 6% over a 64-fold range in `X`"; "falls by a factor 0.58 +- 0.04 per doubling" (L466-468). Measured.
- b13. Twin-certified object: "Same law, `B(X) = 14.2 (ln X)^2 / X`"; failures 37, 29, 11, 2, 0, 0, 0 (L480-490). Measured.
- b14. Equidistributed core: "2, 2, 3, 3, 3, 3, 4 gears - four out of 11,983 at the top band"; gear pairs with `g h <= 2X` are `1.9e-4` of all pairs at `X = 64000`; `ln(2X)/theta(2X)` = `9.2e-5` (L505-518).
- b15. N-M6: "If `F(X) < |A''(X)|` for infinitely many `X` ... then there are infinitely many twin primes." Proved in the document (L559-568).
- b16. N-M5: "The complete failure list of the one-class witness over `[1000, 128000]` is 104 machines, the last seven being 5129, 5429, 5477, 6341, 10403, 11663, 11921"; "the threshold over the integers coprime to 30 is `q = 11921` and over the integers coprime to 210 is `q = 11663`" (L636-639); 0 exceptions in 30,955 / 26,591 / 13,295 machines above (L631-633).
- b17. The `7 | q` degeneracy: "gear 7 divides `q^2 + 6i - 2` at EVERY island of the class"; `sum N / sum mu*` = 1.1189 for least prime factor 7, 0.9898-1.0128 for every other class (L182-193).
- b18. `Var_model(q) < mu(q)` at 42 sampled `q`, 0 exceptions; `Var_model/mu` larger on the short arc than on the long arc, "7 bands, 21 short/long comparisons", 0 exceptions (L629-630).
- b19. Separation profile at `q = 30307`: "those whose smallest correlating gear is 11 (`k = 2, 9, 11, 33`) are the only POSITIVE ones; the most negative (`k = 4, 10, 15, 32, 56, 60`) are exactly those for which `delta`, `3 delta - 1` and `3 delta + 1` have no prime factor above 7 below a few hundred" (L306-309). Measured, "among the separations inspected".
- b20. Twin-product families at `q <= 10^7`: 0.79241 (81 twin products), 0.79362 (88 cousin products), 0.79295 (441 balanced semiprimes) against the matched control 0.79283, `z = -0.10, +0.21, +0.09` (L735-741). Measured.
- b21. "at `X = 64000` the mean of the certified object is 32.0 open twin pairs per machine with standard deviation 7.3, so a failing machine would sit 4.4 standard deviations below the mean" (L578-580). Measured.
- b22. Chebyshev looseness: "loose by a factor 2.6 at `X = 1000` rising to 85 at `X = 8000`" (L469).

## Regularities whose mechanism is open

- c1. "a free island of class `12 (mod 35)` exists in `[1, d)`" at every `q` coprime to 30 in `(11921, 128000]` (30,955 machines), every `q` coprime to 210 in `(11663, 128000]` (26,591), and on the twin-certified object (13,295 machines above 11,663): 0 exceptions (L631-633). mechanism: open (the document identifies it with the target, L570-574).
- c2. "The real fluctuation is 5-17% BELOW the CRT prediction, and the ratio rises monotonically over the last three bands (0.893, 0.926, 0.953) toward 1" (L433-434). mechanism: open for the shortfall.
- c3. The repayment below `g = m` is 89-94%, not 100% (L281, L284). The document explains the drop to 50% at `g = m` (L285-287) but not the residual 6-11% below it.
- c4. Generic-only mean `x g^2` is -9.08, -7.73, -6.05 at `g` = 11, 13, 17 and settles at -4.05 only from `g = 31` (L279, L283). Not discussed.
- c5. `sum C / mu` near -0.15 at three `q` (-0.1491, -0.1541, -0.1571): "what survives is a per-island constant of about `-0.15`" (L321-322). The constant is not derived.
- c6. "the only POSITIVE separations are those correlated by gear 11" (L306-307, L667-669).
- c7. `Var_model/mu` "rising slowly with `q` in both" arcs (L341-342).
- c8. `E[N]/E[mu*]` = 1.0077, 1.0315, 1.0188, 1.0189, 1.0210, 1.0175, 1.0175 (L364-370): a steady 2% above the model, attributed to the multiples of 7 ("to 0.3% once the multiples of 7 ... are removed", L373).
- c9. The last failures are `10403 = 101 x 103`, `11663 = 107 x 109`, `11921 = 7 x 13 x 131` (L382): two are twin-prime products; tested and closed as "Small-sample artefact" (L742-743).
- c10. On the twin-certified object `Var/E` runs 0.906, 1.017, 0.950, 0.962, 1.068, 1.323, 1.682 (L482-488); not discussed separately.

## Construction arguments

- g1. The overlap law from the targets: "Gear `g` strikes `i` at `q^2 in {-6i, 2-6i}` and `j` at `q^2 in {-6j, 2-6j}`. With `delta = j - i`: if `g | delta` the two target pairs coincide ...; else the pairs meet iff ... `3 delta = -+1 (mod g)` ...; else `o_g = 0`. So `o_g` is 0, 2 or 4 - never odd" (L75-84). Complete; exhaustively verified (L216-224).
- g2. Joint density by one factor per gear: "Over a full period of `prod_{7 < g <= q} g` (CRT, one factor per gear, exact)" (L68-71). Complete; verified (L240-259).
- g3. Theory T: "a gear cannot strike two islands at once, which correlates the two islands NEGATIVELY by `-a_g(i) a_g(j) ~ -4/g^2`" and this "is cancelled, to leading order, by the two coincidence families" (L93-97).
- g4. An open island is a twin pair: "For `q = 5 (mod 6)` (short arc) `6i < 2q`, so an open island is a pair of integers in `(q^2, q^2 + 2q) subset (q^2, (q+1)^2)` free of every prime factor `<= q`: both members are PRIME" (L52-54); certified form L474-478. Complete.
- g5. Gear 7 at `7 | q`: "`q^2 = 0 (mod 7)` and `i = 12 (mod 35)` gives `i = 5 (mod 7)`, so gear 7 divides `q^2 + 6i - 2` at EVERY island of the class"; "the cofactor `M ~ q^2/7` is sifted at a smaller size, so the open count runs above the model by `ln(q^2)/ln(q^2/7)`" (L182-186).
- g6. Chebyshev per `q`: "For every `q` with `N(q) = 0` the quantity `(N(q) - mu*(q))^2 / mu*(q)^2` equals exactly 1" hence the failing fraction is `<= B(X)` (L444-450). Complete.
- g7. Equidistribution: "a condition modulo `P` is equidistributed only while `P <= X`. The event 'island `i` is open at `q`' is a condition modulo `P_q = prod_{7 < g <= q} g` ... every class contains 0 or 1 machines, and density says nothing about which." (L498-502). Stopped there ("face D", L528).
- g8. The theorem attempt: "Chebyshev needs `sum_q (N - mu*)^2` bounded ABOVE and `mu*` bounded BELOW, both a priori. The second is where it stops, and it stops before the second moment is reached" - the first moment is "a count of twin prime pairs in the intervals `(q^2, (q+1)^2)`" (L542-550).
- g9. N-M6's proof: "`F(X) < |A''(X)|` gives a `q` in `[X, 2X]` with an open island `i` ... both are prime; they differ by 2 ... all distinct because `q^2 -> infinity`" (L564-568). Complete.
- g10. Arc difference: "The long arc is more sub-Poisson than the short arc for a stated reason: it has twice as many islands, so each island has more partners inside the correlation range, and `|sum C|/mu` is larger." (L350-351).
- g11. Raw Chebyshev: "`mu(q)` itself runs over a factor of about 2 inside the band (short arc against long arc) and over a further factor 2 from `q = X` to `q = 2X`" (L118-119); "Raw Chebyshev on `N` therefore cannot vanish, and any bound that is to vanish must normalise by `mu(q)`" (L414-415).
- g12. "the open-island event is a single product over all gears, not a sum over gear pairs" (L523-524) - why the big-gear-pair part cannot be isolated.
- g13. Separation profile: the most negative separations "are exactly those for which `delta`, `3 delta - 1` and `3 delta + 1` have no prime factor above 7 below a few hundred, so the disjointness deficit is unpaid" (L307-309).
- g14. "`sum C` is LINEAR in `mu`, not quadratic: the `m^2` generic pairs very nearly cancel and what survives is a per-island constant of about `-0.15`. That is why the variance stays positive." (L321-322).
---

## The owner's words

None attributed to the owner. The document refers to "the brief" ("The brief's definition sifts by the gears in `(7, q]` only", L180; "as the brief defines it", L194-195;

## Open leads

- f1. "the exact pair law (N-M1, N-M2) is a new handle on the island process that is not a rate and not a count - it says WHICH gears couple two islands - and the one thing on the tree it feeds is face A's opening ('proofs that use which residues')" (L707-709). Named, not followed here.
- f2. "The sub-Poisson mechanism (N-M3) says the machine's own arithmetic makes openings MORE evenly spread than chance, which is the good direction for the root and is the first measured statement of that kind." (L709-711); "both are inputs to the adversarial covering line, where the same coincidence families (`g | delta`, `g | 3 delta -+ 1`) are what makes covering harder than counting" (L712-713). Named, not followed here.
- f3. "the third moment, or a Janson/Suen inequality on the island indicators ...; the pairwise data of section 2 is already the input Suen needs, and the correlation is NEGATIVE (`sum C = -0.15 mu`), which is the good direction" (L588-591). Not opened.
- f4. "Filed, not claimed: the balanced-semiprime measurement of section 10." (L684) - the measurement is written in section 11 (L733-743).
- f8. The long-arc identification's "negligible exception class (a member could be a product of two primes both in `(q, q+4)`); it is reported, not used" (L55-56).
- f9. The separation profile is given for `q = 30307` and "among the separations inspected" (L299-309); the limit of `Var_model/mu` ("rising slowly", L341) is not determined.
- f10. Slack: "a failing machine would sit 4.4 standard deviations below the mean - and none of the 7,315 machines in that band is even close" (L579-580). Stated as the slack "a proof would have"; nothing follows.
