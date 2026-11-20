# research/proof/reachability.md

## Objects

- a1. The machine and the offset coordinate (L28-30): "Fix a prime `q >= 5`; the machine is `M = {5..q}`. `k_0 = (q^2-1)/6` is the column of `q^2`; the column at **offset** `i` is `k_0 + i` and carries the members `q^2 + 6i - 2` (lower) and `q^2 + 6i` (upper)."
- a2. The tooth rule in the offset coordinate (L30-36): "Gear `g` strikes offset `i` iff q^2 = 2 - 6i (mod g) [lower member] or q^2 = -6i (mod g) [upper member]".
- a3. The quadratic-residue bar (L6-8): "gear `g` can strike offset `i` **for some `q` at all** only if `2 - 6i` or `-6i` is a square mod `g` - the QUADRATIC-RESIDUE BAR. Which gears can ever reach an offset is therefore a property of the offset alone, free of `q`".
- a4. Admissible gear, G(i), Bar(g) (L40-43): "**`g` is ADMISSIBLE at offset `i`** iff `x` or `x + 2` is a **nonzero quadratic residue mod `g`**."; "`G(i)` = the set of admissible gears; `Bar(g)` = the set of offset classes `i mod g` at which `g` is **barred**".
- a5. The depth function lambda (L44-45): "`lambda(i) = sum_g 2 chi_g(i) / (g - 1)`, `chi_g(i)` = how many of the two targets are nonzero residues mod `g`".
- a6. Island, S_B, P_B, rho_B (L46-47): "**island for bound `B`**: an offset `i` barred for **every** gear `5 <= g <= B`. `S_B` = the island set; `P_B = prod_{5<=g<=B} g`; `rho_B` = the island density."
- a7. d and L (L48-49): "`d` = the top gear's forward tooth arc, `d = 2 * 6^{-1} mod q`"; "`L` = the walk length (the first offset `>= 1` no gear strikes)".
- a8. The anchor (L51-52): "The **anchor** 2, 3, 5 is one object: gears 2 and 3 are already inside the column frame, gear 5 is the first gear of the machine and is treated like every other gear here."
- a9. The q-free landscape (L12-13): "the offsets form a **`q`-free landscape**; its low points are **islands** - offsets that no gear up to a bound `B` can ever reach, at any `q`".
- a10. The landscape mirror (L81-82, L268): "`i -> d_g - i (mod g)` (with `d_g = 2 * 6^{-1}`, the gear's own tooth separation)".
- a11. Fully reachable offsets (L75-79, L261-262): "`i = -6t^2`"; "the parent's forced-composite columns `k_0 - 6t^2` (member `(q-6t)(q+6t)`), all behind the walk".
- a12. The two nulls (L333-338): the "naive conditional `P(barred | not struck) = |Bar(g)|/(g-2)`" and the "first-passage computation with every gear independent (`p_g(i) = 2 chi_g(i)/(g-1)`, `pi(i) = prod (1 - p_g)`, `P(L = i) = pi(i) prod_{j<i}(1 - pi(j))`)".
- a13. Free island and the island frame (L129-131, L419-420): an island "struck by no gear at all - hence is an opening, hence `L < d`"; "the island set turns the covering question into: *do the large gears cover a fixed sparse set?*"
- a14. The doubling (L116-118): "the number of residue classes `r = q mod g` in `(Z/g)^*` at which `g` strikes offset `i` is **exactly `2 chi_g(i)`**".
- a15. The smallest interaction (L558-560): "Fix `B = 7`. For every prime `q` there is an offset `i` with `i = 5, 10, 12` or `17 (mod 35)` and `1 <= i < d` such that, for every gear `g` in `(7, q]` and every square root `s` of `-6i` or of `2 - 6i` modulo `g`, `q != +- s (mod g)`."

## Laws, each with its status

- b1. N-R1, the bar-size closed form (L200, L206-208, L599-602): "|Bar(g)| = ( g + 1 - chi_g(2) - chi_g(-2) ) / 4", i.e. "(g-1)/4, (g+1)/4, (g+3)/4, (g+1)/4" for g ≡ 1, 3, 5, 7 (mod 8). Status: derived from "the standard character sum `sum_x chi(x(x+2)) = -1`" and "Gauss's second supplement" (L196-204); measured "**0 mismatches over all 2,260 gears.**" (L212); scorecard "CONFIRMED" (L157).
- b2. I2 (L228, L583): "**No gear reaches every offset**: `|Bar(g)| >= 2` for every gear, minimum 2 at `g = 5` and `g = 7`." Bar sets written out for gears 5 to 23 (L218-226). Status: 2,260 gears, 0 exceptions.
- b3. I3 (L257-262): "**Every gear is admissible at `i = -6t^2`, except a gear `g | 6t` with `g != +-1 (mod 8)`.**"; "`2 - 6i` is never a perfect square"; "**0 of the 20,000 forward offsets is admissible for all 2,260 gears**". Status: argument plus measurement; "CONFIRMED" (L159).
- b4. N-R2, the mirror (L268-272, L603-606): "`g = 1 (mod 4)`: `Bar(g)` is **preserved** - **1,125 of 1,125 gears, 0 failures**";
- b5. N-R3, the island system (L284-294, L607-611): "The island count is exactly `prod_{5<=g<=B} |Bar(g)| = 2, 4, 12, 48, 192, 960, 5760`"; densities, first islands, max and min gaps tabulated for B = 5..23. Status: "By iterated CRT ... exact"; "CONFIRMED exactly, all six bounds" (L161).
- b6. I6 (L299, L162): "B = 7 : 5, 10, 12, 17 (mod 35)"; first island past 0 is 5. Status "CONFIRMED exactly".
- b7. N-R6, the doubling (L398-406, L621-624): "cells where the number of striking classes `r = q mod g` differs from `2 chi_g(i)`: **0**; cells with an **odd** number of striking classes: **0**" over "every gear `5..500` and every offset class - **21,531 (gear, offset) cells**". Status: argument ("the square phase forbids an odd count") plus exhaustive check.
- b8. Corollary of the doubling (L408-412): "`sum_i chi_g(i) = g - 1` for every gear (checked, 0 exceptions in the first 60 gears), so **the mean strike rate of gear `g` over all offsets is exactly `2/g`**".
- b9. N-R4 (L438-441, L612-615): "For every prime `q` in `(1487, 20000]` at least one offset `= 5, 10, 12 or 17 (mod 35)` inside `[1, d)` is struck by no gear of `{5..q}` at all." Status: measured, "2,026 primes, 0 exceptions"; "The 17 failures at `B = 7` are exactly 17, 23, 29, 41, 53, 73, 113, 137, 173, 197, 233, 263, 353, 461, 683, 1151, 1487" (L429-433).
- b10. N-R5 (L495-500, L616-620): "every gear `g > B` is coprime to `P_B`, so `g`'s two strike classes mod `g` meet the island classes in exactly the proportion in which they meet all offsets. A large gear therefore strikes **islands at exactly the machine's own rate `2/g`**". Status: "a CRT identity"; measured "to **four significant figures at every `B`**" (L492-493); per-gear "**mean 0.9956**, min 0.8517, max 1.1613" over "the 40 gears `17..199`" and "103,899 island sightings" (L502-504).
- b11. The exact sum crossing 1 (L506-507): "the exact sum `sum_{B<g<=q} 2/g` first exceeds 1 at `q = 53` (`B=7`), `79` (`B=11`), `113` (`B=13`) and `163` (`B=17`)".
- b12. I14 (L513-514): "Gear `g` strikes island `i` iff `q = +- s (mod g)` where `s^2 = -6i` or `s^2 = 2 - 6i (mod g)` - **a condition on `q`, not on the island**." Status: "CONFIRMED as the formulation" (L170).
- b13. The landing is never below the first free island (L453-461, L589): "< L" column "**0**" at B = 7, 11, 13, 17; "2,240 walks (a gate: offsets below `L` are struck)".
- b14. Landing island rates (L322-329): measured "1,510 / 2,260 = **0.6681**", "729 / 2,260 = **0.3226**", "333 / 2,260 = **0.1473**", "217 / 2,260 = **0.0960**" at B = 5, 7, 11, 13; against the order-one null "0.987", "0.930", "0.882", "0.919". Status: measured over 2,260 walks; a rate.
- b15. I9 (L363-366): "**The four smallest `B = 7` islands, `5, 10, 12, 17`, are the four commonest landings and take 472 of 2,260 landings = 20.9%**"; "Landings at offsets `= 1 (mod 5)`: **1**, the degenerate `q = 5`".
- b16. The landscape as a whole (L239-243): "`|G(i)|` ... min **1,623** (`i = 18983`), max **1,768** (`i = 14967`)"; "`lambda(0)`, `|G(0)|` | 1.5595, **1,121** = exactly the gears `= +-1 (mod 8)`"; "variance of `lambda` from gears `<= 13` alone | **0.21801 of 0.25099 = 86.9%**".
- b17. Section 6 table of exception-free statements (L580-589): eight rows, each with range and "**0**" exceptions (bar size; every gear barred somewhere; no forward offset admissible for every gear; mirror; island count; doubling; free B = 7 island in (1487, 20000]; landing never below the first free island).

## Regularities whose mechanism is open

- c1. (L435, L588) N-R4: "above `q = 1487` there are none: 2,026 primes, 0 exceptions." mechanism: open; the document names it as the statement "that would have to be proved" (L556).
- c4. (L339, L354-357) The measured island rate "is **below**" the order-one null "in every case at `B <= 13`" (0.987, 0.930, 0.882, 0.919); the four commonest landings 10, 17, 12, 5 have measured/null 0.85, 0.80, 0.83, 0.80. mechanism: open for the deficit.
- c5. (L328-329) At B = 17 and B = 19: "31 / 2,260 = 0.0137" against null "0.0092", ratio "1.491" and "1.492". Not discussed in the text.
- c6. (L342-343) "the null's mean `L` is 32.3 against the measured 39.2 (the null has no gear-to-gear correlation and so lands slightly early)".
- c7. (L475-478) "The free fraction sits 20-25% **below** the independent-gear product `prod_{B<g<=q}(1 - 2/g)` (0.04984 measured against 0.06299 at `q = 10000..20000`, `B = 7`; 0.07262 against 0.09099 at `B = 13`)".
- c8. (L449) "Only `q = 53` has `L >= d` in the whole sweep (parent P3)".
- c9. (L314-315) "The maximal gap grows faster than the mean (313 against 104 at `B = 13`; 12,882 against 1,684 at `B = 19`)".

## Construction arguments

- g1. The bar is absolute (L531-532, L40-42). Argument: "Because `q^2` is a square modulo every gear below `q`, the bar is absolute: no prime `q` whatever can make gear `g` strike a barred offset."; "For a gear `g != q` the value `q^2 mod g` is a nonzero square, so a target `= 0` cannot be met."
- g2. No gear reaches every offset (L228-231). Argument: "`|Bar(g)| >= 2` for every gear"; for gear 5 "the pair `{0,2}` is unreachable at every prime."
- g3. No forward offset is reachable by every gear (L254-264). Argument: "`-6i` is a perfect square iff `i = -6t^2` ..., and `2 - 6i` is never a perfect square (`m^2 = 2 (mod 3)` is unsolvable)."
- g4. The doubling (L398-412). Argument: "Because the phase enters only as the square `q^2`, an admissible target contributes exactly its **two** square roots as classes of `q mod g`"; "the square phase forbids an odd count"; "The bar does not cost the gear any strikes; it concentrates them."
- g5. Why the landing prefers islands (L335-336, L538-543). Argument: "The landing is not a random missed offset, it is the **first** missed offset, and an offset that more gears are barred from is likelier to be missed by all of them."; "An offset from which four gears are permanently barred starts with those four misses free."
- g6. Large gears on the island set (L495-500). Argument: "The island set `S_B` is a union of residue classes mod `P_B`, and every gear `g > B` is coprime to `P_B`, so `g`'s two strike classes mod `g` meet the island classes in exactly the proportion in which they meet all offsets."
- g7. The landscape mirror (L268-277).
- g8. Which large gear strikes an island (L513-514, L524-525). Argument: "Gear `g` strikes island `i` iff `q = +- s (mod g)` ... **a condition on `q`, not on the island**."; "**Nothing decides which gear strikes an island except that gear's own residue condition against `q`.**"
- g9. Target count against per-gear reach (L573-576). Argument: "each gear `g > 7` reaches at most two offsets per period `g` and so at most `2d/g + 2` islands."
- g10. Gear 5 and the landing (L365-366, L390). Argument: "gear 5 strikes every other such offset at every `q`"; "The `B = 5` rate is flat at `2/3` (it is fixed by gear 5's three-class law and nothing else)".
- g11. The first free island cannot precede the landing (L453-454). Argument: "it can never be below `L`, since every offset below `L` is struck".

## The owner's words

The document quotes "the brief" and refers to its numbered items; the human is not named. Items attributed to the brief:

## Open leads

- f1. (L556-560) "**The smallest interaction that would have to be proved**" is written out and not attempted.
- f4. (L429-433) The 17 failing primes at B = 7 are listed; no analysis of the list beyond q = 53.
- f5. (L328-329) The B = 17 and B = 19 rows (measured/null 1.491, 1.492) are tabulated and not discussed.
- f6. (L568-572) "**The unknown has moved.** ... It is a covering statement in `q`-space, not in offset space": recorded as "worth recording"; nothing later uses it.
- f7. (L573-576) "**The target count grows and the per-gear reach does not.** `|S_7 ∩ [1,d)| = 4d/35 + O(1)` grows linearly in `q`, while each gear `g > 7` reaches at most two offsets per period `g` and so at most `2d/g + 2` islands. That is the only asymmetry the frame supplies": recorded; closed by the count at L575-576.
- f8. (L408-409) "`sum_i chi_g(i) = g - 1` for every gear (checked, 0 exceptions in the first 60 gears)": stated for every gear, checked on 60.
- f9. (L186, L514-515) Smallest striker computed only "for `q <= 3000`".
- f10. (L18-19) "Result outputs (untracked): `research/anchor235/r39/results/rl_*.txt`."
- f11. (L171 against L580-589) The scorecard says "seven, listed in section 6"; the section 6 table has eight rows.
- f12. (L342-343) The gap between the null's mean L (32.3) and the measured mean L (39.2) is given a one-clause reason and not tested.
