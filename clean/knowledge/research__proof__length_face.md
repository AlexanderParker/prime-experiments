# research/proof/length_face.md

## Objects

- a1. The line and the column: "**The line** is the counting numbers. **Column** `k` is the pair
  `(6k - 1, 6k + 1)`; column 0 is `(-1, 1)`." (L18-19).
- a2. Gear, strike, teeth: "**Gear** `g` (a prime `>= 5`) **strikes** column `k` iff `g` divides `6k - 1`
  or `6k + 1`, i.e. iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`. The two residue classes `+-u_g`
  are the gear's **teeth**." (L20-22).
- a3. `k_g`: "the smaller of `u_g`, `g - u_g` is `k_g`, the column that holds `g` itself"; "**each gear's
  tooth is its own column**, and the distance between the teeth is `2 k_g = 3^{-1} (mod g)`" (L22-25).
- a4. Engine: "**Engine** `{5..q}` = the gears that are the primes from 5 to `q`; period `P_q = prod g`;
  the struck/open pattern is periodic with period `P_q` and symmetric under `k -> -k`." (L28-29).
- a5. Open column: "open under the engine if no gear strikes it; column 0 is open under every engine"
  (L30).
- a6. Run and `F(q)`: "A **run** of length `L` at `x`: the columns `x, ..., x + L - 1` all struck. **`F(q)`** = the largest distance between consecutive open columns = (longest run) + 1." (L31-32).
- a7. The target (the length face): "`F(q) < q^2/6` for every prime `q`. In numbers: among any
  `ceil(q^2/6)` consecutive columns one is open" (L34-36).
- a8. Phase vector: "of a stretch `[x, x + L)`: `(x mod g)_{5 <= g <= q}`" (L42).
- a9. The fixed-separation family: "the machines with gears `{5..q}`, teeth `t_g +- k_g (mod g)` for
  arbitrary phases `t_g`; its record `F_sep(q)` is the longest run over all phase vectors" (L44-45).
- a10. Smooth and rough parts: "`s(n)` = the product of the prime powers of `n` with prime `<= q` (the
  engine's part), `r(n) = n / s(n)` the rough part. `n` is struck iff `s(n) > 1`." (L46-47).
- a11. Signs: Liouville sign `lambda(n) = (-1)^{Omega(n)}`; "**Column sign** `sigma(k) = lambda(6k - 1)
  lambda(6k + 1)`"; sieve-visible parity `(-1)^{Omega(s(6k-1)) + Omega(s(6k+1))}`; striker parity
  `(-1)^{number of gears striking k}` (L48-50).
- a12. The opening set and its parity twin: "`O(q)` = the open columns; `O^+ = {k in O : sigma = +1}`
  (with column 0), `O^- = {k in O : sigma = -1}`. `b := (q'^2 - 1)/6` is the column whose upper member is
  `q'^2`." (L51-53).
- a13. Sieve data of an interval: `A_d(I)`, `S_d(I)`, plain remainder `r_d = A_d - 2^{omega(d)} |I| / d`
  (L54-56).
- a14. The free-phase adversary: "(Ziller-Morack's `h_2`, OEIS A072753) chooses two arbitrary classes per
  gear" (L167).
- a15. The twist sequence `a_k = (1 - sigma(k))/2` on `I` (L260).
- a16. Controls RAND ("300 stretches of the same length at uniformly random columns of `[1, P/2]`") and
  RUNS ("fully struck runs of length `>= 20, 28, 36, 45` at m23..m37 ...: 200, 200, 136, 11 runs")
  (L303-306).
- a17. Fair half-thinnings of `O`, 20 seeds (L97, table header L364); one-sided twins (`lambda(6k-1) = -1`,
  `lambda(6k+1) = -1`) (L364).
- a18. The missing lemma: "For every prime `q` and every phase vector `(t_g)_{5 <= g <= q}`, the union of
  the residue classes `t_g + k_g` and `t_g - k_g (mod g)` misses some integer in every `floor(q^2/6)`
  consecutive integers." (L454-456).
- a19. The exponent map: the lemma `F(q) < C q^2` sorted by `C` (L441-450).

## Laws, each with its status

- b1. LF1 (the length face is the fixed-separation family): "`F(q) = F_sep(q)`"; "*Proof.* The
  definitions. QED" (L171-176). Status: "PROVED (in writing) ... Kernel: none." (L522).
- b2. LF2 (multiplicativity is invisible above height `L/4`): "If `x > L/4 + 1`, no member of the stretch
  `[x, x + L)` is a multiple of another member of it." Proof L179-181. Proved in writing; kernel none
  (L522).
- b3. LF3 (the twin is empty at the origin): "`O^- cap [0, b) = {}` for every `q`, `b = (q'^2 - 1)/6`."
  Proof L252-253. Proved in writing; kernel none.
- b4. LF4 (the twin's sieve data): the twist's remainder "differs from the plain one by `S_d / 2`"
  (L260-262). Status: proved "(given the measured tolerance)" (L522). Measured on the prefix `[1, b)` at
  `q = 23..53`: "never 3 standard deviations, 11 of 1,326 cells above 2" (L279-280); max 2.89 (L277).
- b5. Teeth distance: `2 k_g = 3^{-1} (mod g)`, "which is `(g + 1)/3` for `g = 2 (mod 3)` and `(g - 1)/3`
  for `g = 1 (mod 3)`: one third of the gear" (L24-26). Stated by construction.
- b6. Certified `F = 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145` at `q = 11..53` (L32-33).
- b7. `O^+ cap [0, b)` is the set of twin prime pairs below `q'^2`: `29, 30, 41, 48, 50, 61, 74, 87`
  columns at `q = 23 .. 53` "(measured; and every one of them is a twin prime pair, 8 of 8 cuts" (L256-258).
- b8. The first `O^-` column "is the column `(r^2 - 2, r^2)` of a prime `r` with `r^2 - 2` prime, at 12 of
  12 cuts" (L288-289).
- b9. P4: first `O^-` element is `b` exactly when `q'^2 - 2` is prime; "CONFIRMED 8 of 8 at 11..37 (and 4
  more at 41..53)" (L532; L291-294).
- b10. P2: invisible signs balanced at the four high records: "CONFIRMED 12 of 12 cells, max `|z| = 1.85`"
  (L530; L343-345). Measured, m23, m29, m31, m37.
- b11. P3: "The visible parity is odd-biased in EVERY fully struck run, record or not: `-0.33` to `-0.46`
  per column pooled over the RUNS controls, against `+0.006` to `+0.045` in random stretches" (L345-347). Measured, RUNS 200, 200, 136, 11 runs; mechanism given (near-tiling, L349-353).
- b12. P5: "twist remainders `max |S_d|/sqrt(A_d) <= 3` on the prefix: CONFIRMED 8 of 8 cuts, max 2.89"
  (L533).
- b13. P6: "twins' records inside the fair-thinning range: CONFIRMED 16 of 16 values at 8 engines" (L534; L377-381). Measured on `[0, 10^8]`, `q = 11..37`.
- b14. P7: prefix records signed by height: "`sigma = -9/17, -14/24` at the records; RUNS `-0.009, +0.002`"
  (L535; L355-360).
- b15. P1 gates: "CONFIRMED 6 of 6 `F`; both first record starts exact; m31, m37 records verified in
  place" (L529).
- b16. Exact-cover capacity: "gear `g` covers at most `2 ceil(L/g)` offsets"; "BOUNDS only while
  `2 sum 1/g < 1`: ... gives `L <= 45` at `q = 11` ...;
- b17. Joint counts: "in any `L` consecutive columns `g` and `h` both strike `4L/(gh) +- 4` columns, for
  EVERY choice of teeth (CRT); the same for triples" (L223).
- b18. Budget summed (hypothesis "the conjecture at every step"): "`F(q) <= 34 + sum_{29 <= g <= q} g`,
  which is `124 < 140` at 29, `155 < 160` at 31, `192 < 228`, `233 < 280`, `276 < 308`, `323 < 368`,
  `376 < 468` at 37..53" (L228). Conditional on R1.
- b19. Exponent map: "every `C < 1/6` is the target and more" (L445-446); by argument
  (L441-445).
- b20. The phase-0 restriction: "there is a twin prime pair in `(q, q^2 + 1]`" (L434-436); by argument.
- b21. `O^-`'s origin gap "exceeds `q^2/6` at all twelve cuts 11..53 (28, 60, 60, 140, 140, 228, 228, 308,
  308, 368, 620, 620 against 20, 28, 48, 60, 88, 140, 160, 228, 280, 308, 368, 468)" (L390-392). Measured;
  follows from LF3.
- b22. `O`'s record against its twins': "2.4 to 11 times SHORTER than its twins' on the same range"
  (L382-384). Measured, `X = 10^8`.
- b23. Share of `O` with `sigma = -1` by dyadic band (m37): "0.239 on `[280, 560)`, 0.294, 0.421, 0.471,
  0.471, 0.496 on the next five bands, 0.500 from `[8,960, ...)` on" (L395-396). Measured.
- b24. Free run (A072753) against real run `F - 1`: free / real 1.34 to 1.82 at `{5..23}` to `{5..53}`
  (table L195-204).
- b25. Tiling numbers: "mean strikers per column 1.394, 1.452, 1.491, 1.552 at the four records"; odd-
  striker columns 26 of 33, 31 of 42, 41 of 57, 65 of 87 (L336-339). Measured.
- b26. "the gears 5 and 7 force an opening within every 35 columns" (L385). Stated.
- b27. Laws on record as cited in section 2, with the document's verdict on each for a run at height:
  W17 "DOES NOT APPLY" (L224), W39 "DOES NOT APPLY" (L225), arc floor "POSITIONAL" (L226), merge / chain /
  saturation "BIND ONLY IN THE FREE REGIME" (L227), record law and fusion lemma "EXACT RECURSION, NO BOUND"
  (L229), origin clump "POSITIONAL" (L230), mirror "NOTHING ON LENGTH" (L231), V14/V17 "INVISIBLE at
  `x > L/4 + 1`" (L232), census `c(d)` "DECIDES" (L233).

## Regularities whose mechanism is open

- c1. Real run / (`q^2/6`) stays between 0.30 and 0.38 over `{5..23}` to `{5..53}` (0.37, 0.30, 0.36, 0.38,
  0.32, 0.33, 0.32, 0.31; table L197-204); "the certified maximum of `6F/q^2`" is 0.42 (L444). No
  mechanism given.
- c2. Free / real stays 1.3 to 1.8: "The separation buys a factor 1.3 to 1.8 in length ... A constant,
  never an exponent" (L207-210). mechanism: open for the size of the constant.
- c3. `S_1` on the prefix is negative at all 8 cuts (-17, -21, -17, -21, -21, -19, -33, -51;
- c4. "`lambda` of rough parts of struck members" in the controls at m23: RAND mean -0.0674 (z -6.78), RUNS
  -0.0533 (z -3.76) (L316). No remark in the text; the row is given for m23 only.
- c5. Sieve-visible parity in RANDOM stretches is positive at all four engines: +0.0309 (z +3.08), +0.0451
  (+5.06), +0.0292 (+3.82), +0.0408 (+6.60) (L318, L323, L328, L333). The text gives the period mean of
  the striker parity (`prod(1 - 4/g) = +0.019` at m23, L347-348); mechanism: open for the
  sieve-visible parity's size.
- c6. Above the origin the twin "is a fair coin on `O`" (L381): 16 of 16 record values inside the 20-seed
  range, share 0.500 from column 8,960 on (L395-396). A mechanism is given for the unfairness below
  about `32 b` ("where rough members are still mostly prime", L397-398); none for the fairness above.
- c7. The invisible signs are balanced inside fully struck runs (12 cells `|z| <= 1.85`, L343-345). Stated
  as T3 and confirmed; mechanism: open for the balance (the mechanism paragraph L349-353 explains the
  visible parity).
- c8. Both-struck columns "5 of 33, 7 of 42, 12 of 57, 22 of 87 against 7.7, 10.6, 15.4, 25.0 in random
  stretches" (L337-338), "two thirds of a random stretch's" (L350). Described as near-tiling; the ratio
  is not derived.
- c9. In table 3.3 the one-sided twins' records repeat across adjacent engines: "133, 123" at `q = 23` and
  `29`; "144, 182" at `q = 31` and `37`; the `O^-` record is 132 at both 23 and 29 (L370-373). No remark.
- c10. The first `O^-` column is a square column `(r^2 - 2, r^2)` at 12 of 12 cuts, with `r` = 13, 19, 19,
  29, 29, 37, 37, 43, 43, 47, 61, 61 (L288-291). The document gives a mechanism in one parenthesis
  (L297-298) and files it "not a law".

## Construction arguments

- g1. Each gear's tooth is its own column (L22-27): "`6 u_g -+ 1` is a multiple of `g` below `6g`, and the
  smaller of `u_g`, `g - u_g` is `k_g`, the column that holds `g` itself ...; so the teeth are `+-k_g`". Complete as stated.
- g2. T1 / LF1 (L60-65, L171-176): "The strike pattern on `[x, x + L)` is a function of the phase vector
  alone, and every phase vector is realised, so `F(q) = F_sep(q)`". Complete; where it stops: "any proof
  of `F(q) < q^2/6` proves that **no choice of one phase per gear, with the teeth at the fixed distance
  `2k_g`, covers `q^2/6` consecutive integers.**" (L174-176), i.e. the missing lemma (L454-456).
- g3. LF2 (L178-181): "A member is at least `6x - 1`; its smallest proper multiple coprime to 6 is
  `5(6x - 1) = 30x - 5`; the stretch ends at ... `6x + 6L - 5`; and `30x - 5 > 6x + 6L - 5` iff
  `x > L/4`." Complete; where it stops: "It acts inside the construction's sections, which are LOW
  stretches" (L184-186).
- g4. Why the target gives step 8 (L36-41): the section's "length in columns is `(p_{k+1}^2 - p_k^2)/6 >
  (q'^2 - q')/6 > q^2/6` ...; a run shorter than `q^2/6` cannot cover it, the open column is a twin prime
  pair (skeleton 5), and the sections tile the line (skeleton 9)". Conditional on the target.
- g5. LF3 (L251-256): "A column `k < b` open under `{5..q}` has both members `q`-rough and below `q'^2`,
  hence both prime (skeleton 3), hence `sigma(k) = (-1)(-1) = +1`." Complete; consequence: "the parity
  twin of the opening set violates the target at every `q`" (L255).
- g7. Capacity of the exact cover (L222): "gear `g` covers at most `2 ceil(L/g)` offsets".
- g8. Joint counts (L223): "`g` and `h` both strike `4L/(gh) +- 4` columns, for EVERY choice of teeth
  (CRT)".
- g9. Merge / chain / saturation (L227): "a gap of `M + q'` is a merge of gaps of `M` whose interior
  openings `q'` strikes, kills at least `(q' -+ 1)/3` apart".
- g10. The budget (L228, L429-431): "`F(M + q') <= F(M) + q'`" summed from `F(23) = 34`.
- g11. Record law / fusion lemma (L229): "`F(M + q')` is an exact function of the `(L+2)`-windows of `M`'s
  gap word".
- g12. Origin clump (L230): "the columns `1..` holding the gears themselves are struck (run of `2, 2, 4, 4,
  4, 6, 6, 6, 9` at m11..m41)".
- g14. Why the engine's record is short (L384-386): "The engine's record is short because of the exact
  positions (the gears 5 and 7 force an opening within every 35 columns), and the sign twist erases
  that." Not taken further.
- g15. The prefix bias (L359-360): "The bias is the height's (below `q'^2` rough means prime, and the rough
  parts of struck members are below `q'^2/5`), not the run's."
- g16. First `O^-` column (L294-298): "the first place where a rough member is composite and its partner
  prime ... (the candidates between `q'^2` and the next square are the few products `q' q''` and their
  partners are struck)".
- g17. Attempt C (L432-437): "By LF3 `O^-` misses `[0, b)`, so at the origin the target is ... **there is a
  twin prime pair in `(q, q^2 + 1]`** ... an open one has both members `q`-rough hence prime and above
  `q`."
- g18. Attempt D (L441-446): "If `C < 1/6`: the section at link `k` has length `> (q'^2 - q')/6 > (q^2 -
  q)/6 >= C q^2` for every `q >= 1/(1 - 6C)`, so every link with such `q` holds and twin primes are
  infinite".
- g20. "that is the
  consequence of phase zero (struck = multiple; rough below the square = prime) at the phase vector 0".
---

## The owner's words

No sentence in this document is quoted from the human. What is attributed:
- d3. No owner reply in this document.

## Open leads

- f1. "(i) `F(61) < 620` as a finite instance: an exact-cover search over 15 gears at length 620 with the
  r34 CRT+SAT instrument (no capacity pruning; feasibility unknown); success closes one more link's
  engine, nothing more." (L562-564). `q = 61` is clean and open: `F(61) >= 171`" (L458-460).
- f3. "the twins' full-period records at `q <= 31` (a measurement: whether a fair thinning of `O` ever
  reaches `q^2/6` inside a period, expected of order one at `q = 53`)" (L468-470; L559).
- f5. "the first `O^-` column beyond 53" (L560).
- f6. `{5..73}`: real run "not certified" (L205).
- f7. Table 3.3: the record of `O` is not reached inside `X = 10^8` at `q = 29, 31, 37` ("38 (43; record
  beyond `X`)", "45 (58)", "63 (88)", L371-373); the twins' records there are on the same truncated range.
- f8. "over the full period a thinning's record is about `2 F`, `0.62 q^2/6` to `0.78 q^2/6` at 29..53,
  still below" (L389-390): stated without a measurement in this document.
- f9. "Kernel: none." (L522): LF1 to LF4 proved in writing only; "the manager assigns" register numbers
  (L10).
- f10. The missing lemma of 4.3 and "its phase-0 instance" (L454-463, L561).
- f11. "the form of the first `O^-` column at the larger cuts" recorded as "Not pre-registered" observation
  (L103-104); given a one-line mechanism (L297-298), no proof.
