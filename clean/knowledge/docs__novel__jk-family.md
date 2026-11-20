# docs/novel/jk-family.md

## Objects

1. **Admissible k-tuple E** - L28-30: "`E = (0 = E_0 <= E_1 <= ... <= E_{k-1})` be an **admissible** `k`-tuple: for every prime `p`, `E` does not meet every residue class mod `p`."
2. **j_E(m)** - L32-35: "the largest gap between consecutive integers n with gcd( (n+E_0)(n+E_1)...(n+E_{k-1}), m ) = 1, the gap taken cyclically over one period `m`".
3. **j_k(m), the k-class Jacobsthal family** - L37: "j_k(m) = max over admissible k-tuples E of j_E(m)." k = 1 is "the **ordinary Jacobsthal function** `j(m)`" (L21-23), k = 2 is "**Ziller-Morack's paired Jacobsthal function** `j_2 = h_2`" (L24-26).
4. **Covering form (S_p)** - L46-50: "the length of the longest interval coverable by choosing, at each prime p <= z, a set S_p of residue classes mod p with |S_p| <= min(k, p-1)."
5. **omega_p and V_k(z)** - L151-152: "`omega_p = min(k, p-1)` and `V_k(z) = prod_{p<=z}(1 - omega_p/p)`".
6. **beta_k** - L163 / L170: "beta_k = 1 + 2(e^{1/(2k)} - 1)^{-1}".
7. **K_k and A, B, C** - L209-212: "`A = log x`, `B = log A`, `C = log B`"; "K_k = k / ( (k(2k-1))^k c_1^{(k)} )"; `c_1^{(k)}` from "`pi_E(t) <= c_1^{(k)} t/(log t)^k`" (L208).
8. **M_k** - L269: "`p <= M_k := max_{i<j}(E_j - E_i)`, **a constant depending on `k` alone**".
9. **The layered construction** - L252-253: "the layered construction puts class `-E_i mod p` in layer `i`"; L270-276: greedy layer "over `[P, z1]` with `P = A^{2k-1} → ∞`", Eratosthenes layers below `P`, "`Sigma = prod_{P<=p<=z1}(1 - k/p)`".
10. **Example admissible tuple for every k** - L263-266: "`E = {q_1,...,q_k} - q_1` for the `k` least primes `q_i > k`".
11. **The covering search algorithm** - L91-93: "`rust2/src/bin/jkcov6.rs`; the reduction, the canonical form and the prefix-window bound are described in `docs/novel/jk-growth-discriminator.md` §3".
12. **The sandwich at every k** - L220-221: "x A^{2k-1} C^k / B^{2k} << j_k(P(x)) << x^{beta_k + eps}, beta_k ~ 4k".

## Laws, each with its status

1. **Proposition 1 (covering restatement)** - L44-57: "j_k(P(z)) - 1 = the length of the longest interval coverable by choosing, at each prime p <= z, a set S_p ... |S_p| <= min(k, p-1)." Status: proved ("Both directions are the Chinese Remainder Theorem"); "Both forms were brute-forced independently and agree at every case computable by exhaustion (`jk_family.py` section A)" (L67-68).
2. **Exact values, round 27** - L70-80: k = 1: 4, 6, 10; k = 2: 6, 18, 30; k = 3: 6, 24, 78 at z = 3, 5, 7, with witnesses (0,0,2), (0,2,6), (0,2,18). Shift form = covering form at all nine.
3. **Exact values, round 28** - L98-106: j_3 = 180, 306, 612, 972 at z = 11, 13, 17, 19; j_4 = 30, 150, 420, 1230 at z = 5, 7, 11, 13; j_5 = 180, 930, 2070, 5490 at z = 7, 11, 13, 17. Status L108-110: "Every bold entry is exact in both directions: an explicit witness ... independently re-verified, plus an exhaustive proof that one more position cannot be covered."
4. **Algorithm validation** - L93-96: "it validates by reproducing **fourteen** published `A048670` values and **nine** published `A288815`/`A072753` values exactly, by a different algorithm from the published ones."
5. "the bound holds at every computed case, with ratios `0.24 - 0.007`"; equals Unit 1's Theorem 1 at k = 2 "(asserted at `z = 3, 5, 7`)".
6. **The family's polynomial rung** - L167-173: "For every k >= 1, j_k(P(z)) <<_{k,eps} z^{beta_k + eps}, beta_k = 1 + 2(e^{1/(2k)} - 1)^{-1}, 4k - 1 < beta_k < 4k + 1". Status: theorem by ODC Corollary 6.13; values L175-177 (beta_1 = 4.082988, beta_2 = 8.041623, beta_3 = 12.027765, ...).
7. **Hypotheses (5.38), (6.69) hold at every k** - L182-199: "`alpha = 1/4` **identically in `kappa`**. So (6.69) holds for every `kappa > 0`"; asserted in `research/j2_odcpages.py`.
8. **Remainder at general k** - L201-203: "`|r_d| <= k^{nu(d)}`, so `sum_{d<D} k^{nu(d)} << D (log D)^{k-1}`".
9. **Theorem (P2') at every k** - L207-216: "j_k(P(x)) >= ( K_k + o(1) ) x A^{2k-1} C^k / B^{2k}"; "At `k = 1` ... a factor `e^gamma = 1.781` below Rankin's proved constant - the correct side. At `k = 2` it is `1/(18 c_1) = 0.0127524` with Lichtman's record twin constant." Status: theorem, round 26, proof in layered-erdos-rankin.md §4.
10. **Consistency check supplied by (P2')** - L242-243: "**Any claimed upper bound `j_k << x A^{f(k)}` with `f(k) < 2k-1` is contradicted outright by (P2') at that `k`**".
11. **Shift-set collisions cost nothing** - L267-281: collisions "only at `p <= M_k`"; "`Sigma = prod_{P<=p<=z1}(1 - k/p)` needs no correction and `K_k` stands as printed"; threshold "`x > exp(M_k^{1/(2k-1)})`, which is under `e^4` for every `k <= 12` (tabulated in the gate)". Status: argued; tabulated to k = 12 in `jk_family.py` section E (L392-394).
12. **General-k greedy lemma** - L288-292: "*some `k` distinct classes mod `p` contain together at least `kN/p` elements of any `N`-element set*". Status: one-line proof given; "40,000 random distributions" (L394). "The `k = 2` statement `2N/p` was and is exact." (L294-295)
13. **Fitted exponents along k** (measured, round 28) - L227-229: "`a_k = 0.921, 2.614, 3.556, 4.757, 6.724` for `k = 1..5`, i.e. an excess `a_k - k` of `-0.08, 0.61, 0.56, 0.76, 1.72`."

## Regularities whose mechanism is open

1. L225-232: the fitted excess `a_k - k` = "-0.08, 0.61, 0.56, 0.76, 1.72" - "**It is real (the `k = 1` calibration ... gives `-0.08`) but it does not grow with `k`.**" The conjecture needs `k-1 = 0, 1, 2, 3, 4`. mechanism: open for the measured excess; the document only bounds what it can mean ("evidence about the *computed range only*", L232-233).
2. L39-40 with L78: "Repeats among the `E_i` are permitted and are sometimes optimal at small `m`" (witness (0,0,2) at k = 3, z = 3; j_3(P(3)) = j_2(P(3)) = 6, L100). Stated without further account.

## Construction arguments

1. L52-54: "The classes killed by `E` at `p` are `-t + {E_i mod p}` for the interval's translation `t`; that set has size at most `k`, and at most `p-1` by admissibility." (Proposition 1; complete.)
2. L59-65: "**The single expression `min(k, p-1)` is the whole content of the family.** ... it is what makes **the sifting dimension of the `k`-th member equal to `k`**, which is where every bound below comes from."
3. L40-42: "The `k = 2` maximum is over even `E` precisely because an odd `E` gives an inadmissible tuple at `p = 2`."
4. L263-266: the tuple of the k least primes above k is "admissible because no `q_i` is divisible by any `p <= k` (so the tuple misses class `-q_1` there) and because it has only `k <= p-1` elements for `p > k`."
5. L267-277: "a collision `E_i ≡ E_j (mod p)` can occur only at a prime dividing a pairwise difference ... **every colliding prime lies below `P`**, i.e. inside the Eratosthenes layers, never inside the greedy layer. And a collision inside the Eratosthenes layers costs nothing: layers `i` and `j` coincide at that `p`, which uses *fewer* than the `k` available classes".
6. L290-292: "the `p` class counts average `N/p`, so the `k` largest of them average at least `N/p` and sum to at least `kN/p`."
7. L311-315: "the conjecture asks for exponent `k` at dimension `k` - the level at which a survivor in `(y, y^2]` is a prime `k`-tuple."
8. The family says the one-log separation between `j` and `j_2` is the first step of an arithmetic progression in `k`."
9. L333-335: "`j_2 >= j` by the collapse transfer, so a polylog bound at `k = 2` gives one at `k = 1`".
10. L201-203: "The one arithmetic change with `k` is the remainder ... The level is still `D = m^{1-o(1)}` and the exponent is still exactly `beta_k`."
11. L110-111: "`j_4(P(5)) = 30` is the degenerate case where every prime `<= 5` is peeled by the reduction."
---

## Open leads

1. That moves the constant `K_k` and nothing else." Not picked up.
2. L337-339: "`h_2` beyond `p_n = 73` remains the single most decisive purchasable number for the `k = 2` growth law (it now separates `z(log z)^2` from `z(log z)^3`)." Not picked up in this document.
3. L336-337: "`j_3(P(z))` for `z >= 11` is a finite computation nobody has run." This sentence is contradicted inside the same document by §1a (L98-106, j_3 computed to z = 19); the sentence was left standing.
4. L340-342: "**The `loglog` exponent `2k`** in (P2'). It comes from `sigma ~ B^2` and is not optimised".
5. L105-106: table cells left as "–": j_4 at z = 17 and 19, j_5 at z = 19. No statement in this document of why (pointer to jk-growth-discriminator.md).
7. L326-331: "Erdős problems #687 (with a $1000 prize) and #970 - both open, both the `k = 1` case of the family's upper question".
8. L3-4: the note itself is a draft - "Standalone, publishable as a short note or as the closing section of Unit 1"; which of the two is not decided here.
