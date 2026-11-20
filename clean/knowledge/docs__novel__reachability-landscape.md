# docs/novel/reachability-landscape.md

## Objects

- a1. The walk from q^2 under the machine {5..q}: "runs along columns k_0 + i, k_0 = (q^2-1)/6, whose members are q^2 + 6i - 2 and q^2 + 6i. Gear g strikes the column at offset i iff q^2 = 2 - 6i or -6i (mod g)" (L9-11).
- a2. Bar(g): "the offset classes mod g that g can never reach" (L14-15).
- a3. Island for bound B: "an offset barred by every gear 5 <= g <= B" (L15-16).
- a4. Landscape mirror: "The map i -> d_g - i (mod g), d_g = 2 * 6^{-1} the gear's own tooth separation" (L29-30).
- a5. Island system: "a union of exactly prod_{5<=g<=B} |Bar(g)| residue classes modulo P_B = prod_{5<=g<=B} g" (L35-36); "explicitly {0, 2} mod 5 and {5, 10, 12, 17} mod 35" (L45).
- a6. The -6t^2 family: "the columns k_0 - 6t^2 whose member factors as (q-6t)(q+6t), all behind the walk" (L46-47).
- a7. Landing offset L (L51) and the order-one first-passage null: "each gear independent, p_g(i) = 2 chi_g(i)/(g-1)" (L54-55).
- a8. d = "2*6^{-1} mod q ... the top gear's forward tooth arc" (L60).
- a9. B = 7 island witness: an offset "= 5, 10, 12 or 17 (mod 35) inside [1, d)" that "is struck by no gear of {5..q} at all" (L58-61).
- a10. lambda(i), the parent branches' per-offset depth function: "this landscape's relief" (L123-124).

## Laws, each with its status

- b1. (A) |Bar(g)| = (g + 1 - chi_g(2) - chi_g(-2))/4; by g mod 8: (g-1)/4, (g+1)/4, (g+3)/4, (g+1)/4 for g = 1, 3, 5, 7 (mod 8). "Exact for all 2,260 gears to 20,000, 0 exceptions" (L18-25). PROVED and SCRIPT-VERIFIED (L108-110). "gear 5 can reach only the offsets 1, 3, 4 (mod 5) and gear 7 only 0, 1, 2, 4, 6 (mod 7), and no gear reaches every offset" (L26-27).
- b2. (B) Bar(g) "preserved exactly when g = 1 (mod 4) (1,125 of 1,125 gears) and is carried entirely into the reachable set when g = 3 (mod 4) (1,135 of 1,135)" (L31-33). PROVED (L108).
- b3. (C) Island counts 2, 4, 12, 48, 192, 960, 5,760 for B = 5..23; densities 0.4 .. 0.000155; max gap 3, 23, 77, 313, 1,687, 12,882, 49,357 (L38-43). PROVED (CRT) and "computed exactly by iterated CRT to B = 23" (L111-112).
- b4. "The only offsets reachable by every gear are i = -6t^2 (with g | 6t and g != +-1 mod 8 the sole exception)"; "No forward offset below 20,000 is reachable by all 2,260 gears." (L45-48). PROVED (L108).
- b5. (D) Landing is an island for B = 5, 7, 11, 13 at rates 0.6681, 0.3226, 0.1473, 0.0960 over 2,260 walks (q = 5..20000); "The four smallest islands 5, 10, 12, 17 are the four commonest landings and take 472 of 2,260 = 20.9%"; against the null "0.99, 0.93, 0.88, 0.92 of prediction" (L50-56). MEASURED (L115-116).
- b6. (E) "For every prime q in (1487, 20000] - 2,026 primes, 0 exceptions - at least one offset = 5, 10, 12 or 17 (mod 35) inside [1, d) ... is struck by no gear of {5..q} at all" (L58-61). MEASURED, "Open" (L117-119). Failing primes below the threshold: 17, 23, 29, 41, 53, 73, 113, 137, 173, 197, 233, 263, 353, 461, 683, 1151, 1487 (L64-65).
- b7. (F) "a large gear strikes islands at exactly the machine's own rate 2/g"; identity (strikes by gears > B on the islands of [1,d)) / (islands of [1,d)) = sum_{B<g<=q} 2/g (L67-74). Rate identity PROVED (CRT), four-digit agreement SCRIPT-VERIFIED (L113-114): mean ratio 0.9956 over 103,899 island sightings, 40 gears 17..199; "measured 2.703, 2.5212, 2.3616, 2.2426 against the exact sums 2.699, 2.517, 2.363, 2.246 at q ~ 15,000" (L69-77). Counting margin "crosses 1 at q = 53, 79, 113, 163 for B = 7, 11, 13, 17" (L79).
- b8. (G) "the number of classes r = q mod g at which gear g strikes offset i is exactly 2 chi_g(i), and is never odd. Exhaustive over every gear 5..500 and every offset class - 21,531 cells, 0 exceptions of either kind"; "sum_i chi_g(i) = g - 1" (L81-85). PROVED and SCRIPT-VERIFIED (L108-110).
- b9. "86.9% of its variance comes from the four gears {5, 7, 11, 13} alone" (variance of lambda(i); L124). Stated, no script named.

## Regularities whose mechanism is open

- c1. (E): 0 exceptions in 2,026 primes above 1487; "The slack grows: the minimum number of free islands by q band is 0, 0, 0, 4, 12 ...; median 38 in the top band" (L58-64). "Open" (L118).
- c2. The 17 failing primes (L64-65): listed with no rule.
- c3. (D) ratios to the order-one null 0.99, 0.93, 0.88, 0.92 (L55-56): read as "nothing above order one"; the shortfall below 1 at B = 7, 11, 13 is not discussed.
- c4. Island max gap column 3, 23, 77, 313, 1,687, 12,882, 49,357 (L43): no formula given.
- c5. Counting-margin crossings q = 53, 79, 113, 163 (L79): values only.

## Construction arguments

- g1. "Since q^2 is a nonzero square modulo every gear below q, gear g can strike offset i for no prime q at all unless one of the two targets is a nonzero quadratic residue mod g. Which gears can ever reach an offset is therefore a property of the offset alone - a landscape free of q." (L11-14). Complete.
- g2. Hence Bar(g) is preserved exactly when g = 1 (mod 4)" (L29-32). Complete.
- g3. "Because the phase enters only as the square q^2, an admissible target contributes exactly its two square roots ... never odd"; "the bar concentrates a gear's strikes, it does not reduce them" (L81-87). Complete.
- g4. "By CRT the island set is a union of classes mod P_B and every gear g > B is coprime to P_B, so a large gear strikes islands at exactly the machine's own rate 2/g" ... "Restricting to islands divides targets and strikes by the same rho_B: the counting margin is identical to the unrestricted covering problem" (L67-79).
- g5. "Such an offset is an opening, so this witnesses the walk's L < d on a fixed set of density 4/35 that does not depend on q" (L61-62).
- g6. "The only offsets reachable by every gear are i = -6t^2 ... the columns k_0 - 6t^2 whose member factors as (q-6t)(q+6t), all behind the walk" (L45-47). Complete as stated.
---

## Open leads

- f1. "Terms a checker should try" (L152-154).
- f2. "What survives as a route-shaped object is (E) ... The smallest statement that would have to be proved becomes > for every prime q there is an i = 5, 10, 12 or 17 (mod 35) with 1 <= i < d such that q != +- s (mod g) for every gear g in (7, q] and every square root s of -6i or 2 - 6i modulo g" (L126-132); "a covering statement in which the sifted variable is q itself" (L134). Nothing later in the document works on it.
- f3. "L < d is itself open" (L119).
