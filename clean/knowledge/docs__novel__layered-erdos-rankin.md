# docs/novel/layered-erdos-rankin.md

## Objects

1. **j_k(m), the k-class Jacobsthal function** - L17-19: "the longest run of consecutive integers that can be covered by choosing at most `k` residue classes modulo each prime `p | m` (one class only at p = 2)."
2. **Coordinates** - L23: "`x = p_n`, `A = log x`, `B = log A`, `C = log B`."
3. **c_1 and Pi(t)** - L27-33: "c_1 be any constant for which the twin count satisfies pi_2(t) <= c_1 t/(log t)^2 for all t >= t_1"; "Pi(t) = 2 C_2 t/(log t)^2 = 1.3203236 t/(log t)^2".
4. **The restated covering quantity** - L193-194: "j_2(P(x)) - 1 = the longest interval coverable by <= 2 arbitrary classes mod each odd p <= x, and one class mod 2."
5. **Parameters** - L198-203: "L := B (the split point is x/L); P := A^3 (small-prime cut; log P = 3B); u := theta B / C, theta = 2 + 4(log C + 1)/C -> 2; z1 := x^(1/u) (medium-prime cut ...); y := K x A^3 C^2 / B^4 (the interval length ...); sigma := log P/log z1 = 3 theta B^2/(A C)".
6. **The four layers** - L210-213: "LAYER 1 class 0 mod p for p = 2 and for p in [3,P) u (z1, x/L]; LAYER 2 class -2 mod p for p in [3,P) u (z1, x/L]; LAYER 3 two classes, chosen greedily, at each p in [P, z1]; LAYER 4 two classes, used for matching, at each p in (x/L, x]".
7. **Survivor sets T, S_0, S_2** - L228-230: "T = {n <= y : n and n+2 both prime}, S_0 = {n <= y : n z1-smooth}, S_2 = {n <= y : n+2 z1-smooth}."
8. **Sigma** - L262: "Sigma := prod_{P<=p<=z1} (1 - 2/p)".
9. **The capacity condition (\*)** - L277: "Sigma ( |T| + |S_0| + |S_2| ) <= 2(pi(x) - pi(x/L))."
10. **R** - L282: "`R := A^2 rho(u_y)`", with `rho` Dickman's function and `u_y = log y/log z1` (L238-240).
11. **The extreme-value model** - L304-305: "The `~2.56 z (log z)^2` extreme-value model is the largest gap in a RANDOM set of density `prod(1-k/p) ~ 1/A^k`".
12. **(P3)** - L370: "is `h_2(P(z)) = O(z (log z)^a)` for some `a`?"
13. **FKMPT's system** - L78-79 (quoted from their Remark 7): "a two-dimensional system in which I_p = {0 (mod p), 2 (mod p)} for all primes p."

## Laws, each with its status

1. **Theorem (P2')** - L27-30: "j_2(P(x)) >= ( 1/(18 c_1) + o(1) ) * x A^3 C^2 / B^4". Riesel-Vaughan, "effective for t >= e^42"); "**the headline constant is 0.0127524**".
2. **Consequences** - L46-48: "any bound h_2 = O(z (log z)^a) forces a >= 3; and the round-24 extreme-value model ~2.56 z (log z)^2 is NOT a ceiling (it is exceeded by a full log)."
3. **General k** - L50-53: "j_k(P(x)) >= ( k/((k(2k-1))^k c_1^(k)) + o(1) ) * x A^(2k-1) C^k/B^(2k)"; "same proof".
4. **Restatement** - L186-194; "round 23, brute-forced at z = 3,5,7" (L184), "against the known values 6, 18, 30" (L22).
5. **Parameter inequalities** - L205-206: "`P < z1 < x/L`, `u > 1`, `y > x`, and `L y/x = K A^3 C^2/B^3 < P` - all four asserted in the gate."
6. **Layer bookkeeping** - L215-218: "Every prime `<= x` is used in exactly one layer, and no prime is given more than two classes. Layers 1 and 2 collide only where `p | 2` ... so **the shift c = 2 costs nothing**".
7. **Survivors are twins-or-smooth** - L228: "survivors subset T u S_0 u S_2"; argued L222-226; "Checked exactly ... at five parameter sets in `j2_layer_proof.py` section B: **0 violations**" (L232-233).
8. By citation (Hildebrand; elementary `rho(v) <= 1/Gamma(v+1)`).
9. **Greedy lemma** - L250-256: "some two DISTINCT classes mod `p` contain together at least `2N/p` elements." Proved;
11. **Layer 4 capacity** - L271: "2(pi(x) - pi(x/L)) >= (2x/A)(1 - 1.1/B) (Dusart)".
13. **Calibration at k = 1** - L168-173: "it returns `j(P(x)) >= (1+o(1)) x A C/B^2`. Rankin's proved theorem in these coordinates is `(e^gamma + o(1)) x A C/B^2` ...
14. **The small-prime cut is forced** - L318-324: "`P` must exceed `L y/x`, which is of order `A^(2k-1)`. So `P = A^5` is admissible only for `k <= 3` ..., and is **INADMISSIBLE for k >= 4**"; L66-68: denominator improved "to `(k(2k-1))^k` - a factor 2.778 at k = 2".
15. **Comparison with FKMPT Remark 7** - L92-110: their trivial bound "is `>> z log z`"; "`x A^3 C^2/B^4` over `x A` is `A^{2-o(1)}` - asserted numerically"; pigeonhole on the sifted set "gives only `>> A^2 = (log x)^2`". "all three asserted arithmetically in the gate, section F0" (L90).
16. **(P3) lower constraint** - L375-377: "**`a >= 3` is forced** ... and `a >= 2k-1` for the general `j_k`."
17. **Finite-z boundary** (measured, round 25) - L164-165: "the parameterisation admits no choice at all below `log x ~ 300`."
18. **Pre-registration** - L450: "G (pre-registration scored: PR1-PR5 all confirmed)".

## Regularities whose mechanism is open

2. L175-177: "Round 25 could only check the SHAPE (residual spread 0.072 over eight decades)". Stated as a measurement, no further account.

## Construction arguments

1. **The restatement** - L186-191: "Killing `n` requires `p | n` or `p | n+E` for some `p | m`, so the killed classes mod `p` are `{-t, -t-E}` ... By CRT `t` and `E` may be prescribed independently at every prime, so `{-t, -t-E} mod p` realises **any ordered pair of classes mod each odd p**, and at `p = 2` (where `E` is even) a single class."
4. **The shift costs nothing** - L216-218: "Layers 1 and 2 collide only where `p | 2`, i.e. only at `p = 2`, where the paired problem has one class anyway".
5. **Twins-or-smooth** - L222-226: "If some `q | n` with `q > x/L` then `n/q <= yL/x < P`, and `n/q` is `P`-rough, so `n/q = 1` and `n` is prime. Otherwise `n` is `z1`-smooth."
6. **Unconditional because only an upper bound is used** - L245-246: "**Only an UPPER bound for twins is used.** That is the whole reason the construction is unconditional and parity-free."
7. **Greedy lemma** - L253-256 (two largest class counts).
8. **Matching** - L273-275: "Each of the `2(pi(x)-pi(x/L))` classes is set to `n mod q` for a distinct remaining survivor `n`".
9. **theta must exceed 2** - L291-294 (quoted under e.8).
10. **P is forced** - L319-320: "`P` must exceed `L y/x`, which is of order `A^(2k-1)`."
11. **Model vs maximum** - L304-306: the model "is the largest gap in a RANDOM set ...; `j_k` is a MAXIMUM over choices, and at `k = 2` this construction exceeds the model by a log."
13. **Where the construction stops** - L326-333: it "IS PARITY-FREE *BECAUSE*
14. **(P3) cannot be easier at k = 2** - L389-390: "`j_2 >= j` (the collapse transfer, `b - a = p#`), so a polylog bound for `j_2` implies one for `j`."
15. **Pigeonhole on the sifted set** - L106-110: "the SIFTED SET of the covering problem has density `~1/A^2` inside its period, so the same pigeonhole gives only `>> A^2 = (log x)^2`, which this theorem beats by a full power of `x`."

## Open leads

1. L339-341: "Whether a DIFFERENT parameterisation gives a finite-`z` statement is open and would be genuinely useful".
2. L342-344: "**The exponent 4 of `loglog`.** `4 = 2k`; it comes from `sigma ~ B^2` and is not optimised." Also L161-162: "Optimality of `(loglog)^4` or of `1/(18 c_1)`" not delivered.
3. L174-175: "(The shortfall is the crude greedy and the elementary `rho <= 1/Gamma` bound, both known to be improvable.)"
5. L365-366: "**The upper side of the family.** Is `j_k << x A^{2k-1+eps}`?
6. L378-380: "**The matching conjecture is now sharp and falsifiable**: `h_2(P(z)) = z (log z)^{3 + o(1)}` ... That is a statement someone can attack from either side." (jk-growth-discriminator.md measures against it; not picked up inside this document.)
7. L425-427: Maier-Pomerance's idea "worth naming in the paper so a referee does not confuse them." No record here that it was done.
8. L412-414: FKMPT Remark 7 "must appear in the paper's related-work section, quoted." (j2-upper-bound.md L1435 records "FKMPT Remark 7 quoted and addressed | DONE"; no paper text is in this document.)
9. L439-441: "Items I did not re-read myself are labelled as such in `docs/proof-search/harvester.md` section 10."
