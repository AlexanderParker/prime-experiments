# docs/novel/walk-path-parts.md

## Objects

- a1. Column: "a column `k` is the pair `6k-1, 6k+1`" (L8).
- a2. The walk from q^2: "Take a prime `q` and start at the number `q^2`, walking upward in columns ... until both members of a column are prime." (L7-8).
- a3. "`u_g = 6^{-1} mod g`, `k_0 = (q^2-1)/6`, and let `L` be the least `i >= 1` with column `k_0 + i` unstruck by every gear `5..q`" (L17-18).
- a4. Strike rule: "Gear `g` strikes offset `i` iff `i = (2-q^2) u_g` or `i = (-q^2) u_g (mod g)`" (L18-19).
- a5. lambda(i): "The mean strike depth at offset `i` is therefore a fixed arithmetic function `lambda(i) = sum_g 2 chi_g(i)/(g-1)` of the offset alone" (L28-30).
- a6. The character sub-torus: named in the title (L1) and at L77-78; the quadratic-residue restriction on the gears' phases ("each gear sees a quadratic residue, so it can act only on some of the offsets", L10-11).
- a7. Counterfactual tooth family (L79); re-phasing a single gear (L68-69).
- a8. "the minimum set of gears needed to certify the blocked run" (L82-83).

## Laws, each with its status

- b1. (W.a-1) Forced anchor phase: "For `q >= 7`, gear 5's strike offsets are `{1, 4} mod 5` if `q = +-1 (mod 5)` and `{1, 3} mod 5` if `q = +-2 (mod 5)`. Offset 1 is always struck." (L21-22). "PROVED, one line ... SCRIPT-VERIFIED at every prime `q = 7..19997` (2,259 paths, 0 exceptions)" (L50-53).
- b2. (W.a-2) Forbidden walk lengths: "`L != 1 (mod 5)` for every `q >= 7`; `L mod 5 in {0,2,3}` or `{0,2,4}` by the class of `q mod 5`; and `L >= 2`" (L23-24). "PROVED, immediate from (W.a-1). SCRIPT-VERIFIED, 0 exceptions in 2,259 paths." (L54).
- b3. (W.a-3) The fifteen-class law: "`L mod 35` lies in the 15-element set of offsets left open by gears 5 and 7, which is one of exactly six sets, fixed by `q^2 mod 35`" (L25-26). "PROVED ... SCRIPT-VERIFIED at every prime `q = 11..19997` (2,258 primes, 0 exceptions)" (L55-57).
- b4. (W.a-4) The offset character law: "Whether gear `g` can strike offset `i` **at all** is independent of `q`: it requires `-6i` or `2-6i` to be a quadratic residue mod `g`." (L27-28). "PROVED (the necessity half is Euler's criterion). The quantitative half - measured mean depth against `lambda(i)` - is MEASURED: Spearman 0.9985 over offsets `1..79`, values within 2%, 2,260 primes" (L58-60).
- b5. (W.a-5) The top gear is inert on its own walk: "`q` is the smallest striker of no column of the walk except offset 0 - including at `q = 53`, where `q` does strike a second column" (L31-32). "MEASURED, 0 exceptions in 2,260 paths ... Mechanism (a proof sketch, not written out)" (L61-63).
- b6. Landing distribution: "0 landings on the eight highest-`lambda` offsets of `1..79` against 500 of 2,260 on the eight lowest" (L40-41). Measured.
- b7. "the walk from `q^2` is longer than walks from the top gear's other teeth in the same window (median percentile 0.600 over 412 machines, mean ratio 1.243, and 0 of 412 square starts have `L = 1` against 4.80% of 57,125 tooth starts)" (L65-67). Measured.
- b8. "the quadratic-residue restriction costs the machine 13.4% of the maximum walk length reachable by re-phasing a single gear (39.18 free against 33.93 by a real residue of `q`, over 13,861 gear cells)" (L68-70). Measured.
- b9. "the minimum set of gears needed to certify the blocked run has median 9 and maximum 43 over 667 paths, and 88.3% of paths contain a column blocked only by a gear above `sqrt(q)`" (L82-84). Measured.

## Regularities whose mechanism is open

- c1. (W.a-5): 0 exceptions in 2,260 paths; the mechanism is "a proof sketch, not written out" (L61-63).
- c2. "the walk from `q^2` is longer than walks from the top gear's other teeth in the same window (median percentile 0.600 over 412 machines, mean ratio 1.243 ...)" (L65-67) - mechanism: open for the length part (the `L = 1` part follows from (W.a-2)).
- c3. Quantitative half of (W.a-4): measured mean depth tracks lambda(i), "Spearman 0.9985 ... values within 2%" (L58-60) - measured only.

## Construction arguments

- g1. "Because `q^2` is a *square*, the gears cannot be in arbitrary phase: each gear sees a quadratic residue, so it can act only on some of the offsets, and the smallest gear of all is pinned completely." (L10-12). Ran to completion for (W.a-1) to (W.a-4): "`q^2 = 1` or `4 (mod 5)`; the two targets at offset 1 are `-6 = 4` and `-4 = 1 (mod 5)`, so one of them is `q^2` whichever square it is" (L50-51).
- g2. Top gear inert: "for `q` to be the smallest striker of a later column, that column's member is `q m` with `m` free of primes below `q`, so `m >= q+2`, which is another tooth arc away" (L62-63).
- g3. "(W.a-5) removes the top gear from the shaping question entirely, so the walk from `q^2` is a statement about the machine `{5..q-}` only." (L76-77). Rests on the measured (W.a-5).
---

## Open leads

- f1. (W.a-5) proof: "Mechanism (a proof sketch, not written out)" (L61).
- f3. `L < d = 2u_q` "stays open" (L89-90).
- f4. Terms a checker should run: ..." (L96-101).
