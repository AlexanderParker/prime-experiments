# docs/gear-recursion.md

## Objects

- The real frame (k-space): "A pair is `(6k-1, 6k+1)`. A prime `q >= 5` divides one member exactly when `k = +- 6^{-1} mod q`, so gear `q` blocks two residues separated by `2 * 6^{-1}`. Gear 3 never acts" (L12-14).
- The adjacent frame: "Each odd prime `q`, gear 3 included, blocks the adjacent pair `{o, o+1} mod q`. This is the frame of `maxgap.rs`, `coverbound.rs --adjacent`, `hazard.py` and everything in `forbidden-configurations.md`." (L16-18).
- F_adjacent and F_k: maximum gap in each frame (L24-26).
- The requirement: "**`F_k(y) <= (y^2 - y)/6`.**" (L52).
- Merge transform: "E' = { x in [0, Pq) : x mod P in E, x mod q not in {0, 1} }" (L71); laps: "Lap `l` covers `[lP, (l+1)P)` and holds the points `e + lP`" (L73-74).
- Deleted points and merges: "Deleting a point merges the two gaps either side of it; deleting `k` consecutive points merges `k+1` gaps." (L86).
- Chain: "A new gap merges `k+1` consecutive old gaps `g_i .. g_{i+k}` when the `k` exposed points between them are all deleted in one lap." (L110-111); `chain_max` (L125).
- F2(M): "the largest sum of two adjacent old gaps" (L146); "F2(y) = 1 + max length of a window coverable except for one interior position" (L258).
- The hole problem: covering a window with one position forced to stay uncovered; `rust2/src/bin/holegap.rs` (L242-248, L261-262).
- Excess: `F(M+q) - F2(M)` (L172, L335).
- Flanking gaps of a maximal gap; isolation (L208-219).
- Increment and C: "`F_adjacent(y) ~ C sum_{3<=q<=y} q`" (L301); C = F/sum of q (L299).
- The proof skeleton, three steps (L312-329).

## Laws, each with its status

- Frame scaling: "every adjacent-frame gap is 3 times a real-frame gap" (L21-22); F_adjacent = 3 F_k "**equal in all seven cases**" y = 7..29 (L24-28). Status: argued from the gear-3 law and measured. "`3 F2_k = F2_adjacent` for six gear sets" (L206).
- Hazard tables agree: min h/d adjacent at L = 6 equals real frame at L = 2 for y = 7..23: 1.1667, 1.2162, 1.2002, 1.1787, 1.1602, 1.1455 (L31-33).
- "The adjacent-frame case `L = 1` has **no counterpart in the real frame** ... In the real frame the minimum of `h/d` sits at `L = 2`, and `h(1)` is *not* the minimum there: `kappa(1) = 0.748` against `min kappa = 0.68`." (L37-40). Status: measured.
- Real-frame minimum of kappa: "`0.3889, 0.6167, 0.6749, 0.6824, 0.6840, 0.6805` at `y = 7 .. 23`" (L43-44).
- The requirement, measured y = 7..43 (L56-60): F_k = 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103; ratio to (y^2-y)/6 = 0.714, 0.382, 0.423, 0.397, 0.439, 0.403, 0.318, 0.374, 0.396, 0.333, 0.342. "holds with a factor of about 2.5 in hand, and the ratio is flat rather than climbing" (L54).
- "`F(2,37) = 264`, `F(2,41) = 273` and `F(2,43) = 309` are new" (L62); "`F` is non-decreasing in `y`" (L63).
- Merge transform: "**each lap is `E` with two residue classes mod `q` deleted, and the deleted pair shifts by `-P mod q` per lap.** ... each exposed point of `M` is deleted in exactly 2 of the `q` laps." (L78-81). Status: derived; "Verified against direct construction for four extensions ... matching not only the maximum gap but the **entire gap histogram**." (L83-84).
- "Every new gap is a sum of consecutive old gaps, so the maximum gap grows only by merging." (L87).
- Deletion-spacing lemma: "**Within one lap, consecutive deleted points are at least `q - 1` apart.**" (L91). Status: proved (L93-96); "Tight: the bound is attained, at `q = 13` and `q = 19`" (L98); measured minima "`12` vs `12`, `18` vs `16`, `18` vs `18`, `24` vs `22`" (L99).
- "a stretch of length `G` contains at most `1 + G/(q-1)` deleted points" (L101).
- Chain condition: "the partial sums of the interior gaps must all fall in `{0, 1} mod q`, or all in `{0, -1} mod q`" (L112); "**`F(M + q) = max over chains of the merged length`, computable from the old gap word and `q` alone.**" (L116). Status: "Verified against the transform in 15 cases spanning gear sets to 19 and added gears to 31 - **exact agreement every time**" (L122-123); table L125-134.
- "Along the consecutive chain, which is what `F(y)` actually is, every ratio measured is at most `1.29`." (L137-138). Status: measured at that point; the gear-37 step later reads 2.432 (L343).
- Saturation theorem: "**If `q - 1 > F(M)` then `F(M + q) = F2(M)`**" (L146). Status: proved (L148-150); "Checked over 48 pairs with zero violations." (L152). "**above the threshold the increment does not depend on `q` at all.**" (L152-153).
- Anatomy of maximising chains (L161-169): "Every interior gap is within 1 of a multiple of `q`, as required, and **`k` never exceeds 3** in any maximum observed. The excess `F(M+q) - F2(M)` is small where it is nonzero: `15, 6, 6, 0, 3, 9, 18`." (L171-172).
Status: measured at one (M, q).
- F2 table in k-units, y = 7..29 (L208-215): F_k 5, 7, 11, 18, 25, 34, 43; F2_k 7, 11, 16, 25, 31, 39, 55; F2-F 2, 4, 5, 7, 6, 5, 12; flanking pairs of a maximal gap (2,2) (2,3) (2,5) at y=19, (1,5) (3,3) (5,1) at y=23, (2,2) at y=29; best adjacent pair (21,10), (34,5), (30,25).
- "**Maximal gaps are strongly isolated.** The gaps immediately either side of a maximal gap are minimal - at `y = 29` the only flanking pair is `(2, 2)`" (L217-218). Status: measured.
- "`F_k` goes `43, 58, 88, 91` at `y = 29, 31, 37, 41`, so `F(41) - F(37) = 3` forces `F2(M_37) - F(M_37) <= 3`" (L234-235).
- The hole: "the hole buys exactly **one position** of slack in the sub-problem, at the cost of losing the choice of class and of every gear `>= 5` losing 2 of its `q` offsets" (L246-248). Status: argued.
- F2 values: "`F2 = 21, 33, 48, 75, 93, 117, 165` at `y = 7, 11, 13, 17, 19, 23, 29` - exact in all seven cases" (pattern against `holegap.rs` search) (L262-264). "`F2(31) = 204` against `F(31) = 174`" (L274). "`F2(2,37) = 270`" (L347).
- (F2-F)/y in adjacent units: 0.857, 1.091, 1.154, 1.235, 0.947, 0.652, 1.241 at y = 7..29 (L270-272); "at `y = 37` it drops to about `0.19`" (L276).
- Increment law (L285-299): increments 9, 6, 12, 21, 21, 27, 27 for q = 7..29, incr/q 0.545 to 1.286; C = F/sum of q: 1.000, 0.808, 0.846, 0.964, 1.000, 1.041, 1.016, 1.101, 1.354, 1.157, 1.108 at y = 7..43. "`C` measured between `0.81` and `1.354`" (L301-302). "`F_adjacent ~ 0.68 y^2 / log y` at these sizes" (L308).
- Skeleton step 2: "sum_{3 <= q <= y} q <= (y^2 + 2y - 3)/4" (L319). Status: elementary. Step 3: "**A bound `C <= 1.8` suffices for every `y >= 29`**" (L327-328).
- Increment split table (L337-345): add q = 11..43; increment 6, 12, 21, 21, 27, 27, 45, 90, 9, 36; F2-F 6, 12, 15, 21, 18, 15, 36, 30, 6; excess 0, 0, 6, 0, 9, 12, 9, 60, 3; incr/q up to 2.432 at q = 37 and 0.220 at q = 41.
- "Over `y = 13 .. 19` the excess never exceeded `0.581 q` across 24 `(M, q)` pairs, but at `(M_31, 37)` it is `1.622 q`." (L356-357).
- "the largest `C` measured is `1.354` at `y = 37` against a threshold of `1.85`, a margin of `1.37`" (L361-362).

## Regularities whose mechanism is open

- The ratio F_k / ((y^2 - y)/6) "is flat rather than climbing", 0.32 to 0.44 for y = 11..43 (L54-60).
- "the increments are lumpy - `+90` at gear 37, then `+9` at gear 41, then `+36` at gear 43" (L64). mechanism: open.
- "`k` never exceeds 3 in any maximum observed" (L171, L197) and "of three never" at gears to 19, q = 23 (L386).
- "the running total tracks `sum_{q <= y} q`" with C in [0.81, 1.354] (L294-302); "At `y = 29`, `sum q / 3 = 42.3` against the true `F_k = 43`" (L302). mechanism: open.
- "the measured minimum of `kappa` settles at about `0.68`" in the real frame (L42-44).
- Maximal gaps flanked by minimal gaps, "it strengthens with `y`" (L217-219). A reason is stated ("A long blocked run consumes the gears in its neighbourhood, so what follows it is dense", L218-219) and qualified ("That much the data supports").
- "`F2 - F` tracks `y`" through y = 31 and then drops (L268-277); "the two pieces trade off rather than each staying small" (L277); "what neither supplies is a reason the *sum* stays near `q` on average" (L280-281).
- "`C` rises to its peak at `y = 37` and falls back to `1.108` by `y = 43`, so the peak is a spike rather than a trend." (L302-303).
- Deletion-spacing bound attained exactly at q = 13 and q = 19 and not at the other two measured (16 against 18, 22 against 24) (L98-99).

## Construction arguments

- Gear 3 in the two frames: "Gear 3 never acts: `6k +- 1` is never divisible by 3." (L13-14); "Gear 3 in the adjacent frame blocks one of any two adjacent positions, which confines the exposed set to a single class mod 3, so every adjacent-frame gap is 3 times a real-frame gap." (L20-22). Complete.
- The requirement: "Slot `k = 0` is always exposed, and gaps of the exposed pattern are at most `F_k(y)`, so there is an exposed slot in `(y/6, y/6 + F_k(y)]`. For it to lie inside the certified window, `F_k(y) <= (y^2 - y)/6`." (L48-52).
- Merge transform: "Since `gcd(P, q) = 1` that shift generates, so across the `q` laps every phase of gear `q` occurs exactly once. Adding a gear is `q` copies of the old pattern, each thinned at a different phase, laid end to end" (L79-81). Complete.
- Growth only by merging: "Every new gap is a sum of consecutive old gaps, so the maximum gap grows only by merging." (L87). Complete.
- Deletion spacing: "Deleted points lie in two residue classes `{phi, phi+1}` mod `q` ... Old gaps are at least 3 ... So `delta >= q - 1`." (L93-96); "long merges are rare, and the growth of the maximum gap is governed by `q` rather than by the old maximum. That is the mechanical reason an increment law in `q` is possible at all." (L101-103).
- Chain condition: "Since every exposed point is deleted in exactly 2 of the `q` laps, every chain meeting that condition is realised in some lap." (L113-114).
- Saturation: "No gap of `M` reaches `q - 1`, so only `k = 1` chains exist, and their maximum is `F2(M)`." (L149-150). Complete above the threshold.
- Bounding k: "the span `p_k - p_1` contains exactly `k` exposed points and its interior gaps are genuine gaps of `M`" (L177-178).
- Isolation: "A long blocked run consumes the gears in its neighbourhood, so what follows it is dense." (L218-219).
- No geometric growth: "Since `F(M+q) >= F2(M)`, a persistent ratio of `0.28` would give `F -> 1.28 F` per gear and hence superpolynomial growth. Instead the measured increments are lumpy" (L233-234). Rests on measurement.
- The hole: "In the hole problem gear 3 must *avoid* the hole `h`, which leaves it exactly one admissible offset out of 3, so the class left to gears `>= 5` is forced to be `h mod 3` - and the hole itself is one position of that class which no longer needs covering." (L244-246).
- The skeleton (L312-329): steps 2 and 3 complete; step 1 "is the one open link" (L315). Exact stopping lines L351-354 ("no per-step bound ... is true ... the skeleton has to be argued in aggregate") and L363-364.
- Forced value: "the increment `F(41) - F(37) = 9` forces `F2(M_37) <= 273`, and the search had already passed 268, so only `269 .. 273` was possible" (L347-349). Complete.
---

## The owner's words

No statement is attributed to the human by name. The document says what it is following:

## Open leads

- "Open: step 1 of section 6, a proved bound on `C`." (L406); "the constant has to be argued as a property of the running total or of the average increment" (L407-408). Nothing later.
- "what neither supplies is a reason the *sum* stays near `q` on average" (L280-281).
- "since `C` is not monotone its supremum is open - **this is the weak point of the skeleton**" (L363-364).
- "It does not yet iterate on its own, because computing `F` two gears ahead needs the new gap *word* rather than its maximum" (L140-142).
- "Bounding `k` needs the *arithmetic* of which gaps fall within 1 of a multiple of `q`, that is the joint behaviour of consecutive gaps modulo `q`." (L189-190). Picked up in docs/chain-conditions.md (census and fuel tables; k = 4 found at gears<=29, q = 31).
- The Status statement "by census `k <= 3` *everywhere* in the pattern" (L384) is for gears to 19 and q = 23 only; docs/chain-conditions.md L80 reports k = 4 at a larger machine. This document is not updated for that.
- "Isolation is real; what it explains is not `F2`." (L403-404). What it does explain is not stated.
- The gear-37 step (+90, 2.432 q, excess 1.622 q) (L64, L343-345). No explanation here; docs/chain-conditions.md L91-95 states a hypothesis.
- "Using the sharp `sum_{q <= y} q ~ y^2/(2 log y)` instead gives more room" (L366-367). Not developed.
- "the ratio is falling" (L391, Status) against "the ratio is flat rather than climbing" (L54): both wordings are in the document.
