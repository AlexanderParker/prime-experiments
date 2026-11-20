# research/proof/deletion_profile.md

## Objects

- 4.a1 Column, strike rule, machine, period, opening (L8-10): "Column k = (6k-1, 6k+1); gear g strikes k iff k = +-u_g (mod g), u_g = 6^{-1} mod g; machine M = {5..q}; period P = prod g; an opening is a column no gear strikes".
- 4.a2 F(M) (L10-11): "the longest gap between consecutive openings (max-gap convention, wrap included)".
- 4.a3 Window at rung q; stretch (L11-12): "The window at rung q is the columns (q/6, W], W = (q'^2-1)/6, q' the next prime. Window = the certified range, never a sliding run; a stretch is a sliding run."
- 4.a4 Deletion profile and deletion lattice (L16-17): "drop(g) = F(M) - F(M minus g), and more generally the deletion lattice F(M minus S) over every subset S of gears".
- 4.a5 F_W(q) (L18-19): "the longest opening-free stretch that lies inside the window at rung q, measured in the same max-gap convention between consecutive openings both of which lie in the window".
- 4.a6 drop_W(g) (L20, L22): "drop_W(g) = F_W(M) - F_W(M minus g) taken on the same column range"; "A gear with drop 0 is one the record does not need".
- 4.a7 Sole column / sole striker (L91-95, L131): "a column with count 1 names its sole gear"; "removing g re-opens exactly g's SOLE columns of the record stretch".
- 4.a8 Holder set N and zero set Z (L96, L178): "|N|, the count of gears with a non-zero drop"; "the zero set Z, the joint deletion F_W(M minus Z)".
- 4.a9 Sole-column density (L139): "sole columns / interior columns".
- 4.a10 Minimum blocking set / MIN COVER (L101-102): "its exact MINIMUM BLOCKING SET (branch and bound set cover, columns as bitmasks)".
- 4.a11 Square gate and square-gate set (L47-50, L263): "gear g's first exclusive kill in the window is at its own square, column (g^2-1)/6, because below g^2 every cofactor is smaller than g and already strikes"; "the square-gate set {g : g^2 > 6*top + 1}"; "top the last column of the window's record stretch".
- 4.a12 Effective machine (L51-52, L277-278): "{5..sqrt(6*top+1)}"; "the machine {5..z}, z = sqrt(6x+1)".
- 4.a13 (5,7) phase (L67, L232): "the pair ((x+1) mod 5, (x+1) mod 7)".
- 4.a14 Smallest initial segment that blocks the record (L266-267): "The smallest INITIAL SEGMENT {5..y} that blocks the window record".

## Laws, each with its status

- 4.b1 Period drop table at m7..m23 (L117-123), exact on full periods; "The g >= 7 columns are arithmetic on node 5d's F(M minus g) table and are not a new measurement; the gear-5 column and the shape are" (L113-115).
- 4.b2 Shape of the period profile (L125-129): "The profile FALLS with g. Gear 5 is the argmax at every level (tied with gear 7 at m7, m11, m13, m23); the TOP gear is at or near the minimum from m13 on." Measured at six levels.
- 4.b3 Sole counts (L133-137): "Every gear owns at least TWO sole columns except one gear per level -- sole-count multisets [2,2], [2,2,1], [4,2,2,1], [5,4,2,2,1], [6,5,2,2,2,1], [6,4,3,3,3,2,2] at m7..m23. That every gear owns at least one is not new: it is node 5d's F(M minus g) < F(M) restated, and L4's sole-striker corollary".
- 4.b4 Sole-column density of the period record (L139-140): "1.00, 0.83, 0.90, 0.82, 0.75, 0.70 at m7..m23".
- 4.b5 Deletion lattice subadditive (L143-147): "F(M minus S) over all 127 subsets at m23 (and all subsets at the smaller levels): NO subadditivity violation anywhere"; tightest pairs "(13,19) and (19,23) 16 against 18 (... slack 2)". Measured, 0 exceptions.
- 4.b6 F_W inherited (L159-162): "Over the 165 rungs there are only THIRTEEN distinct stretches (x = 12, 52, 58, 110, 397, 980, 2233, 3090, 4070, 10383, 31318, 114742, 141725 with F_W = 5, 6, 12, 25, 28, 35, 47, 62, 83, 105, 154, 168, 242)".
- 4.b7 F_W as a twin gap (L162-163): "F_W is exactly the largest gap between consecutive twin prime pairs in (q, q'^2), which is what node 7d's kernel identity says it must be". Status: node 7d's kernel identity, cited.
- 4.b8 F_W against F (L166-168): "F_W < F(M) at 13 of the 14 rungs where F is on record, the exception being equality at q = 7 (both 5)"; ratio falls 1.00 to 0.17 at q = 7..59; "the upper half of the window at 101 of 165 rungs".
- 4.b9 Square gate (L192-198; scorecard L388 "HELD, and it is a theorem"): "a gear with g^2 > 6*top + 1 can be the sole striker of no column of the stretch, so drop_W(g) = 0. Measured: max(N) <= sqrt(6*top+1) at every one of the 165 rungs, no exception."
- 4.b10 Minimum blocking sets (L202-215): window MIN COVER 2, 6, 10, 14, 20, 22, 27, 34, 32 at the listed stretches; "the period record ... min cover = the WHOLE machine at every level (2, 3, 4, 5, 6, 7 gears at m7..m23) and sole density 0.70-1.00"; "the period record needs every gear; the window record needs a fifth of them."
- 4.b11 Window profile not ordered by size (L184-190): "Gear 61 drops 49 at rung 499 while gear 23 drops 4; gear 269 drops 74 at rung 997 while gear 29 drops 22"; "in the window most holders own EXACTLY ONE sole column (15 of 22, 21 of 27, 18 of 26 ...; 15 of 23 ...)".
- 4.b12 Holder set nested-decreasing (L242-245; L343 "one-line proof, measured at every rung"): "Within one stretch the holder set is NESTED-DECREASING in the machine at every one of the 165 rungs".
- 4.b13 Gear 5 (L250-254): "a holder of all 13 distinct window record stretches; it has a non-zero drop at 164 of the 165 rungs (the exception is rung 13 ...); and it is the largest drop at 151 of the 165 rungs. Gear 7 is next at 157 of 165." Status: "measured, not forced".
- 4.b14 Never set (L255-258): "No fixed gear is never needed: 55 distinct gears (max 877) hold up one of the 13 stretches."
- 4.b15 Joint redundancy (L259-265): "Removing the whole zero set Z at once destroys the record stretch at 157 of the 165 rungs"; "The one set that IS jointly droppable is the square-gate set ... verified at all four focus rungs, and a theorem, since every blocked window column has a prime factor at most its own square root."
- 4.b16 Two reductions (L266-272): smallest initial segment "y = 43, 151, 311, 877 at rungs 59, 173, 499, 997 -- close to the square gate (50, 157, 434, 922)"; "The smallest ARBITRARY subset is 32 of 166 gears."
- 4.b17 Effective-machine bound (L276-278): "a window stretch ending at column x is a blocked stretch of the machine {5..z}, z = sqrt(6x+1), and F_W <= F({5..z}) exactly"; attained at the first stretch (table L280-285).
- 4.b18 (5,7) phases (L232-237): window record "7 distinct ... values over the 13 stretches"; period record "8 values over the six levels, and at m19 all 20 record stretches share the single phase (1,6) (node 5d)".

## Regularities whose mechanism is open

- 4.c1 (L250-254, L321-326) Gear 5 holds all 13 distinct window records and has a non-zero drop at 164 of 165 rungs, largest at 151 of 165; "a strong measured regularity, not a forced object".
- 4.c2 (L253) "Gear 7 is next at 157 of 165."
- 4.c3 (L133-135) "Every gear owns at least TWO sole columns except one gear per level"; the "one gear per level" is not explained.
- 4.c4 (L125-126) Gear 5 "tied with gear 7 at m7, m11, m13, m23".
- 4.c5 (L128-129) "The profile is not monotone: gear 17 beats gear 13 at m17 (7 against 2) and at m23 (11 against 9)." mechanism: open.
- 4.c6 (table L117-123, L147) drop(5) = 9 of F = 18 at m17 and 17 of F = 34 at m23 ("removing only gear 5 leaves 17"); the halving is in the table and is not remarked on.
- 4.c7 (L213-215) Period record's minimum cover is the whole machine at every level m7..m23; attributed to L4 (L75, L351-352) for "every gear is a holder", the set-cover result itself is measured.
- 4.c8 (L185-190) In the window most holders own exactly one sole column; in the period "at most one gear per level owns a single sole column. That is the sharpest single contrast this branch found."
- 4.c9 (L202-211) Window sole density falls 1.00, 0.75, 0.59, 0.41, 0.37, 0.32, 0.25, 0.23, 0.22 and MIN COVER is about a fifth of the machine.
- 4.c10 (L234-235) "at m19 all 20 record stretches share the single phase (1,6)"; explained only as "a property of extremal phase selection" (L237-238).
- 4.c11 (L166-168) "The ratio F_W/F falls: 1.00, 0.71, 0.45, 0.33, 0.48, 0.74, 0.58, 0.43, 0.28, 0.27, 0.24, 0.24, 0.19, 0.17".
- 4.c12 (L266-270) The smallest blocking initial segment is "close to the square gate ... because the stretch always contains one column whose two numbers both have a large smallest prime factor"; the "always" is illustrated at rung 997 only.
- 4.c13 (L257-258) "gear 31 is needed at rungs up to 827 and never after; gear 43 up to 431."
- 4.c14 (L168) "Position: the upper half of the window at 101 of 165 rungs"; the four focus stretches sit at fractions 0.636, 0.761, 0.742, 0.835 (L154-157).

## Construction arguments

- 4.g1 (L47-52, L192-198, L315-319) The square gate: "Gear g's strikes in the window are the columns of g*m; while m < g every prime factor of m is below g and strikes the column already, so g can be nobody's sole striker below g^2. Hence the support of the window profile lies in {5..sqrt(6*top+1)} at every rung".
- 4.g2 (L276-291) "A blocked column k of the window has 6k-1 or 6k+1 composite and below q'^2, hence with a prime factor at most sqrt(6k+1). So a window stretch ending at column x is a blocked stretch of the machine {5..z} ... the window is entirely blocked only if F({5..q'}) >= W - q/6".
- 4.g3 (L242-246) "adding a gear can give a sole column a second striker but can never take one away, so holders only shrink."
- 4.g4 (L131-133, L300-304) "removing g re-opens exactly g's SOLE columns of the record stretch, so F(M minus g) is the longest surviving piece, and the small gears own more sole columns"; "gear g owns about 2F/g columns"; "two gears' sole columns are different columns, so removing both cuts the stretch at the union of two cut sets".
- 4.g5 (L93-95, L251-252) "it can be non-zero only for a gear that is the sole striker of an interior column of EVERY record stretch (removing g must split all of them)"; at rung 13 "two stretches tie at F_W = 5 so no single gear can split both". Used as the exactness argument of the script.
- 4.g6 (L159-160) "F_W is INHERITED: the window at rung q is (q, q'^2], so the longest blocked stretch below q'^2 stays the record until a longer one appears."
- 4.g7 (L75-77, L297-299, L306-307) "the period record needs every gear (L4, a re-phasing argument that requires a full period), the window record needs only the gears below the square root of its position (the square gate), and the difference is exactly that re-phasing moves the window"; "The period record is chosen: it is the maximum over all P phases ... The window record is not chosen -- it is one fixed stretch of the period, at the phase the primes give it".
- 4.g8 (L261-265) "Each zero gear is droppable alone because another gear covers its columns; dropping them together removes both coverers of the doubly-struck columns." And the square-gate set is jointly droppable "since every blocked window column has a prime factor at most its own square root".
- 4.g9 (L321-326) "every column of the window's longest stretch of the form (5m, p) or (p, 5m) would have to have its 5-multiple carry a second prime factor below q, or its partner be composite. That is not impossible -- it happens at rung 13 ... The machine can do it; nothing forbids it."
- 4.g10 (L39-42) "the window is a short piece of the period and the period record is the maximum over all of it, so this is expected but not forced -- the window is not a uniformly random stretch".

## The owner's words

No direct quotation of the human appears. Statements attributed to "the caller":

## Open leads

- 4.f1 (L370-373) "What survives for the tree: the redundancy contrast as a FACT under node 5d ..., the nested-decreasing holder law, and the negative that the zero-drop gears are jointly essential." No next step attached.
- 4.f2 (L245-246) The limit of the holder sets, "the set of gears owning a column (g^a, prime)", "noted and not re-derived".
- 4.f3 (L196-198) The 132 zero drops "by arithmetic accident (no sole column)": not examined further.
- 4.f4 (L189-190) "That is the sharpest single contrast this branch found" (one sole column per window holder against at most one such gear per level in the period): nothing later uses it.
- 4.f5 (L321-326) What would make gear 5 stop being the always-gear is stated; "it is only unlikely at length 242"; left there.
- 4.f6 (L397) The 8 of 165 rungs at which Z is jointly droppable are not identified in the text.
- 4.f7 (L268-270) "the stretch always contains one column whose two numbers both have a large smallest prime factor": stated with one example (column 141928).
- 4.f8 (L128-129) The non-monotone step (gear 17 above gear 13): recorded, not followed.
- 4.f9 (L287) "the measured F ~ y^2/24": used once, not sourced or continued here.
- 4.f10 (L6) "Nothing committed"; the full per-gear table "is in the results file" (L170).
