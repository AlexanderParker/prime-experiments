# docs/novel/dictionary-monotonicity-onset.md

## Objects

1. Machine `M`: "the slot sieve by all gears `5 <= q <= M`; its *openings* are the surviving slots and its *gaps* the differences of consecutive openings" (L9-10).
2. `D_m(M)`: "the set of gap `m`-tuples that actually occur at machine `M` - the machine's realised `m`-tuple dictionary" (L11-12).
3. Dictionary transfer (construct K4): "computes a certified SUPERSET of `D_4(M + q')` from `D_4(M)` alone, by taking the order-4 closure of `M`'s dictionary and running one free phase mod `q'`" (L22-24).
5. Inflation onset: `onset(M -> q') = min { |t| : t in the screened superset, t not in D_4(M+q') }` (L26-28).
6. The refined law's right-hand side: "min span of [ (D_4(q'') \ D_4(q')) ∩ (emissions of the M -> q' transfer) ]", `q''` the next prime after `q'` (L35-38); the simple form drops the intersection (L45-46).
7. `nu(41 -> 43)`: "the min span of a screened `41 -> 43` transfer candidate that is not already in `D_4(41)`" (L107-108).
8. Depth of an emission: "number of interiors deleted by `q'`" (L205-206).
9. `X_5(M)` = "min span of a 5-walk both of whose 4-windows are realised at M but which is not itself realised at M" (L210-211).
10. `Y_5`: `X_5` after "Removing the saturated walks ..., a lower bound on the screened onset" (L218).
11. The WALK screen: the phase-saturation screen applied to the whole underlying walk, deleted interiors included, instead of the emitted tuple (L242-246).
12. Multiplicity residue: the factor `onset / Y_5` (L230-236).
13. `A = (u' - y_0) mod q'`, `s = 2u' mod q'`: "the point at offset `d` is deleted iff `d mod q' in {A, A - s}`" (L163-165).

## Laws, each with its status

1. Lemma (depth 0): "For every prime `q' > 2(m+1)`, `D_m(M) ⊆ D_m(M + q')`. In particular `D_4(M) ⊆ D_4(M + q')` for every `q' >= 11`" (L16-18). Status: "PROVED (elementary) + SCRIPT-VERIFIED at seven pairs" (L158); chain `D_4(13) ⊆ D_4(17) ⊆ ... ⊆ D_4(37)` and `D_4(37)|span<=77 ⊆` the machine-41 shard asserted (L189-192); "asserted at arities 2, 3, 4 and 5" (L89).
2. Sharpness of `q' > 2(m+1)` (L174-187): first `m` at which `D_m(M)` is not contained in `D_m(M+q')`: 7->11: 6, witness `(2,1,2,2,1,2)`; 11->13: 7, `(3,2,2,1,2,2,3)`; 13->17: 8, `(5,2,2,1,2,2,1,4)`; 17->19: 9, `(2,5,5,2,1,2,5,2,5)`. "at `q' = 17` and `q' = 19` the first failure is at exactly the first `m` the proof does not cover ... and at `q' = 11, 13` it has slack 1" (L184-186). Script-verified.
3. Measured onsets at arity 4, eight steps 11->13 ... 37->41: 13, 15, 17, 25, 31, 41, 53, 68 (L32-33). "Measured exactly at eight steps (each from two exact dictionaries)" (L30).
4. The inflation-onset law (refined form) (L35-43). Status: "MEASURED (refined form 8/8, simple form 7/8), open" (L194); "(b) MEASURED / OPEN" (L238). Arity table: refined 25/25, simple 16/25 over output arities 2-7 (L70-78); with the walk screen "31 of 31 across six output arities (2, 3, 4, 5, 6, 7) and two screens" (L96-97). Zero exceptions.
5. "`D_3(M)` is the induced 3-tuple dictionary of `D_4(M)`, EXACTLY (every realised 3-tuple sits inside a realised 4-tuple)" (L55-57).
6. Arity-3 onsets 17, 14, 20, 25, 36, 44, 57 (L60); arity-2 onsets "-, -, -, 27, 41, 50, 66"; arity-5 onsets "13, 17, 18" (L84-85); "`onset(23 -> 29, arity 5) = 30`" (L81).
7. Arity 2: "the transfer has NO onset at all (it is exact) at `11->13`, `13->17` and `17->19`" (L66-67).
8. "The walk screen ... moves exactly one onset, `13 -> 17` from 15 to 17" (L91-92).
10. Out of sample: "nu(41 -> 43) = 68, witness (5, 36, 2, 25). PREDICTED CORRECTLY." (L111), against the round-27 measured 37->41 onset 68 (L105-106).
12. "`X_5 = 9` at machines 13, 17, 19, 23 - the same value with the same witness `(1,2,3,2,1)` at every machine - and that witness is phase-saturated at gear 5 (`X = {0,1,3,6,8,9}`, `X mod 5 = {0,1,3,4}`, `(X-3) mod 5 = {0,1,2,3}`, union `= Z_5`), hence zero at every machine by the phase-saturation theorem. This exactly explains the UNSCREENED onset, which is 9 at all seven steps." (L213-217). (The table at L225 lists `X_5 = 9` at m13..m31.)
13. Table (L224-228): `Y_5` = 10, 17, 18, 22, 30, 38; onset = 15, 17, 25, 31, 41, 53; `onset/Y_5` = 1.50, 1.00, 1.39, 1.41, 1.37, 1.40 at m13..m31. Measured.
14. Machine 29's "exact 5-tuple dictionary, 208,668 tuples, is new, and its induced 4-tuple dictionary is EXACTLY the round-25 full-period census - two independent scans agreeing cell for cell" (L220-222).
15. The walk screen is "sound ..., strictly stronger ... and a prefix prune"; it "SUBSUMES the emission screen (identical output when both are applied, at all six steps)"; table of superset sizes at 19->23, 29->31, 31->37 (L245-255). "proved in passing" (L240).
16. "The depth-0 lemma decides 145,907 of the 874,087 reverse classes of the machine-41 arity-4 superset - 16.7%, i.e. 291,675 tuples - as YES with no solver call" (L260-262); "The walk screen removes a further 2.4-11.7% of the superset by arithmetic" (L265-266).

## Regularities whose mechanism is open

1. The onset law itself: 31 of 31, zero exceptions, "open" (L96-97, L194). A mechanism sketch is given (L119-129) but not a derivation.
2. The multiplicity residue: "at the FOUR largest machines where both quantities are known it is 1.389, 1.409, 1.367, 1.395, i.e. `onset / Y_5` sits in a band of width 0.042. ... the third factor is the only part still unexplained." (L233-237). The two smallest rows are 1.50 (m13) and 1.00 (m17) (L228).
3. Sharpness slack: the hypothesis is tight at `q' = 17, 19` and "has slack 1" at `q' = 11, 13` (L184-186). reason: open for the difference.
4. "Every witness is a dense small-gap pattern, which is what saturates the new gear's phase set." (L186-187). One-clause account.
5. Arity-3 onsets "mostly HIGHER" than arity 4 (L64) with one exception (13->17: 14 < 15, L60-61); the account given is "a shorter pattern is pinned by the same order-4 closure for more span" (L64-66).

## Construction arguments

1. The depth-0 proof: "`w` survives intact at the occurrence `y_0` iff `A` avoids the set `(X mod q') ∪ ((X + s) mod q')`, which has at most `2(m+1) < q'` elements - so an admissible `A` exists. Finally `P(M)` is invertible mod `q'`, so as `y_0` runs over the `q'` translates `y_0 + jP(M)` inside the new period, `A` runs over ALL residues mod `q'`; pick the lap with an admissible `A`. Then every point of `X` survives and the `m+1` consecutive openings are consecutive at `M + q'` too (any opening between them at `M+q'` is an opening at `M` between them, and there are none)." (L165-172). Completed. It stops exactly at the hypothesis: "monotonicity holds exactly as far as the proof reaches and then breaks" (L176).
2. The onset mechanism: "The order-4 closure admits walks the machine does not realise, and a walk with `k` kills emits a 4-tuple whose gaps are merges of `k+4` of `M`'s gaps. Gear `q'` alone can only delete along ONE phase, so the merges it can produce are constrained; the closure, by allowing an unrealised walk, effectively buys the transfer a little more deletion than one gear is entitled to - and 'a little more deletion' is precisely what the NEXT gear supplies. So the transfer's first mistake should be a tuple that becomes realisable at `q''` and not before." (L119-126).
4. The walk screen: "every point of the underlying walk - the deleted interiors included - is an `M`-opening, so the WHOLE WALK must have an admissible phase at every gear `q <= M`. Screening the walk is sound (a realised walk has an actual phase), strictly stronger (it sees obstructions the emission has forgotten) and a prefix prune (the bad-phase set only grows)." (L243-247). Completed.
5. "a walk of span `s` has every 4-window of span `<= s`" (L114-115), used to cap the out-of-sample transfer at span 75. Completed.
---

## Open leads

1. "Open: prove the onset law, or find its first failure. The natural next test is 41 -> 43, which needs `D_4(43)` or a further extension of the m41 shard." (L285-286).
2. "Turning it into a theorem means bounding, for the smallest over-generated span, the deletion budget of a closure walk against the deletion budget of one extra gear." (L127-129).
3. "the third factor is the only part still unexplained" (L236-237).
4. Arity 3 at 31->37: "needs `D_3(41)`, which does not exist" (L63-64).
5. "so a future superset can be split into a 'certainly exact' region and a 'must decide' region before any decision is paid for" (L270-272). No use recorded.
6. "The (D) chain: rung nine of the Constructor's certificate chain consumes the machine-41 arity-4 dictionary; both findings shrink its oracle gap directly." (L280-281).
