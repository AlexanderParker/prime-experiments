# docs/gear-at-infinity.md

## Objects

- Gear: "Each prime `q` is a wheel of circumference `q`, turning at the same rate as every other, carrying its blocking teeth." (L9-10).
- Machine state: "The state of the machine at a position is the vector of all gear phases at that position." (L13-14).
- Reset: "after the least common multiple - the primorial - every gear is simultaneously back where it began. Infinite rotation resets the machine to its state at 0." (L17-19).
- Slot 0, the complete-shield position: "every gear divides the midpoint, so none can reach either member" (L48-49).
- Base cycle: "Gears 2 and 3 make a 6-cycle leaving slots 1 and 5." (L24-25).
- The +/-1 walk: "Every gear and every combination of gears walks the 6-cycle at exactly `+/-1` per rotation" (L39-40).
- Admissible pattern: "the slots left open by gears up to `y`" (L94).
- Validity window: "the region in which those gears can decide primality is only `(y, y^2]`" (L75).
- Window identity: "`survivors(y, K) = T(6K+1) - T(y)`" (L97).
- Closed-form next-twin method: "each gear's distance to its next tooth is `min((u_q - m) mod q, (-u_q - m) mod q)`, which is exactly 'read the gear's phase'" (L57-58).

## Laws, each with its status

- The +/-1 walk law (step 5): "Successive multiples of `q` land in successive slots stepping by `q mod 6`, and every prime gear is `1` or `5 mod 6`, so the step is `+1` or `-1`. The same holds for composite sub-machines, since the units mod 6 are closed under multiplication." (L40-43). Status: "exactly right, and provable"; "Measured for every sub-machine of up to four gears from 5 to 59: periods mod 6 are always 1 or 5, never anything else" (L43-44); cited to `twin-prime-program.md` sections 26a, 32a, 18a.
- Step 4: "Slot 0 is exposed for every gear set, since a gear's teeth sit at `+/- 6^{-1} mod q` and `6^{-1}` is never `0`." (L47-48). Status: "right".
- Step 3: "The pattern is exactly periodic with period `P = prod q`, and the exposed set is a union of complete residue classes mod `P` ... the threat set is symmetric under `m -> -m`" (L51-53). Status: "right".
- Steps 1 and 2: "the correct model"; the closed-form next-twin method "(`research/jump_distance.py`, verified to `k = 10^16`)" (L55-56).
- "**gear 3 blocks one of any two adjacent positions**, so every gap in the admissible pattern is a multiple of 3 and `F_h(y) = 0 mod 3` - checked against all thirteen known values" (L62-63). Status: "proved in `covering-bound-route.md` section 18a" (L67).
- "**gear 5 blocks one of any three positions spaced 3 apart**, so exposed runs have length at most 2 and the pattern is exactly isolated points and dominoes." (L64-65). Status: proved, same citation.
- "The exposed set is never empty in a period, `prod (q-2) > 0` always" (L75-76).
- "`F_k(y) <= (y^2 - y)/6` ... holds with a factor of 2.3 to 3 for every gear set measured, and the ratio is falling" (L83-85). Status: measured.
- Window identity "verified exactly at `y = 11` through `1009` (section 17d)" (L97-98).
- "Four of the six steps are theorems in this programme" (L36).

## Regularities whose mechanism is open

- "It holds with a factor of 2.3 to 3 for every gear set measured, and the ratio is falling" (L84-85), about F_k(y) against (y^2 - y)/6. Measured; open.

## Construction arguments

- Return to start: "the phases are integers modulo integer circumferences, so after the least common multiple - the primorial - every gear is simultaneously back where it began" (L16-18). Stated complete (L51-53).
- Alignment at 0: "Every gear divides 0, so every gear shields rather than threatens. Slot 0 is exposed, in every gear set, always." (L21-22). Stated complete (L47-49).
- No gear outpaces the base cycle: "A later gear cannot outpace it, because a larger circumference means a slower walk across those slots. So the 1 and 5 slots keep being presented, forever, at the fastest rate in the machine, and the later gears can only ever sample them." (L25-27). Proved form at L40-43.
- Recurrence of the structure near 0: "If the machine's state recurs, so does its behaviour, and twins recur with it." (L30).
- Pattern against twins: "membership in the pattern is certified only inside the window. The two coincide exactly on `(y, y^2]` ... Outside it they diverge" (L95-98).
- Blocking laws as step 5 asked of single gears: "both are statements about what the fastest gears do to the 1 and 5 slots" (L67-68). Complete as stated.
---

## Open leads

- "Two routes to proving it. The covering route reduces it to a hazard claim ... The gear-recursion route reduces it to a bound on how far the maximum gap grows when one gear is added, where a crude constant suffices" (L87-91). Both are pointers; neither is advanced here.
- "that formulation is in adjacent-frame units and is stronger than needed, since the real frame only requires `h(L) >= d`" (L88-89). Nothing later in this document.
- "that divergence is where the argument needs the missing bound" (L98-99); "that remains open" (L111).
