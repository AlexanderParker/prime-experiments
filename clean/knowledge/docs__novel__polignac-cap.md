# docs/novel/polignac-cap.md

## Objects

1. The twin literal cap - "for TWIN pairs, a run of consecutive same-gear kills built from exact tooth spacings never exceeds 6 members" (L5-6).
2. Halved-coordinate frame - "For gap d = 2e, position n denotes the pair (2n+1, 2n+1+2e). Gear q blocks n = 0 and n = -e (mod q)." (L12-13).
3. Literal chain - "a maximal run of consecutive frame-admissible q'-kills - kills that survive gear 3 - all of which are exposed to gears 5 and 7" (L13-15).
4. Gear 3 as a filter - "Gear 3 FILTERS the candidate list rather than breaking a run: a 3-inadmissible kill is skipped and the run continues across it." (L15-16).
5. Exposed set E_e - "The exposed set E_e for gears {3,5,7} satisfies |E_e| = prod over q in {3,5,7} of (q - r_q), r_q = 1 if q | e else 2" (L17-19).
6. capOK - "`capOK e L B` the Boolean scan asserting that no literal chain exceeds L over every invertible gear class t mod 105, every exposed start, and both parities" (L22-24).
7. capOf - the function gcd class -> cap, "| 1 => 6 | 3 => 6 | 5 => 6 | 7 => 6 | 15 => 10 | 21 => 6 | 35 => 6 | 105 => 12 | _ => 0" (L32-34).

## Laws, each with its status

1. The eight class caps - "gcd(e,105) 1 5 7 3 21 35 15 105 / cap 6 6 6 6 6 6 10 12", theorems `cap_gcd_1 : capOK 1 6 26 = true` ... `cap_gcd_105 : capOK 105 12 26 = true` (L26-28). Status: KERNEL-CHECKED, "by decide +kernel" (L81-82), "depend on NO AXIOMS AT ALL" (L60-62, L86-87).
2. `capOf_le_twelve` - "∀ g ∈ [1, 3, 5, 7, 15, 21, 35, 105], capOf g ≤ 12" (L36). Status: kernel, "by `decide`" (L85), no axioms.
3. "the analogous literal-chain cap depends only on gcd(e, 105) where d = 2e - eight possible values" (L8-9). Status: stated; the kernel theorems are per class.
6. `exists_mul_mod_eq` - "surjectivity of coprime multiples mod n; standard three axioms; the prerequisite of the single-cycle reduction, proved for reuse though the cap did not need it" (L77-79). Status: kernel.
7. "The twin row (e = 1) reproduces the mod-35 literal-cap table, cross-validating the frame change." (L42-43).
8. "Modelling gear 3 like gears 5/7 gives wrong caps 2/4 - a recorded modelling trap the kernel caught." (L16-17).
9. "gcd = 3 - the d = 0 (mod 6) case, the densest Polignac gaps - still caps at 6." (L41-42).
10. Cited measurements - "twins at the 13.3rd percentile of difficulty in their own family; F ranging 30..75 across the 2,880 coprime differences at gears <= 13" (L100-102).

## Regularities whose mechanism is open

1. The cap spectrum 6 / 10 / 12 by gcd class is established by kernel scan (L26-28, L81-82); the only reason written is "The two rows exceeding 6 are exactly where e absorbs the small gears (5 and 7 both divide e), enlarging the exposed set." (L39-41). The table itself gives 6 for gcd = 35 and 10 for gcd = 15 (L26-27).
2. "gcd = 3 ... the densest Polignac gaps - still caps at 6" (L41-42). reason: open.

## Construction arguments

1. "Gear 3 FILTERS the candidate list rather than breaking a run: a 3-inadmissible kill is skipped and the run continues across it." (L15-16). Supported by the kernel catching the alternative model (L16-17).
2. "|E_e| = prod over q in {3,5,7} of (q - r_q) ... which is why e's interaction with {3,5,7} is summarised by gcd(e, 105)." (L18-20). Leads to "Every even gap d falls into one of the eight classes, so the cap statement covers all of Polignac's family." (L38-39).
3. "The two rows exceeding 6 are exactly where e absorbs the small gears (5 and 7 both divide e), enlarging the exposed set." (L39-41).
4. Scope stop: "the cap covers LITERAL chains only" (L92).
---

## Open leads

1. "the cap covers LITERAL chains only - padded structure is bounded separately (count/onset arithmetic, docs/novel/corridor-law.md)" (L92-93) - pointer; not treated here.
2. "The route is a theorem schema over all even gaps: part (B) of the factorisation is now universal, not twin-specific." (L99-100) - no follow-through in this document.
3. `exists_mul_mod_eq`: "the prerequisite of the single-cycle reduction, proved for reuse though the cap did not need it" (L78-79) - the single-cycle reduction is not carried out here.
4. Sharpness is "checked numerically" (L39, L89), not kernel-checked.
5. The third argument of `capOK e L B` (26 in every theorem, L26-28) is not explained in this document.
