# research/proof/top_machine_2.md

## Objects

1. The real triple (l. 34-39): "The top machine's gears have **no free phase**. Every gear's two teeth are pinned at `n = 0` and `n = -2` of the *same* raw line ... A **real triple** is three distinct primes `g < h < k` ... with those pinned teeth, considered modulo `g h k`."
2. The joint census of a tuple (l. 41-49): residues split by "struck by all three / exactly two / exactly one / none (open)".
3. Total collision and mixed collision (l. 55-58, 304-309): all `m` gears strike on `2^m` classes, of which two, `n = 0` and `n = -2`, "have every gear using the *same* tooth, so that all `m` dominoes coincide"; "Every other all-struck class is a *mixed* collision, where the gears share the position but not the domino."
4. Trace (l. 61-63, 313-314): "In a window of `L` consecutive positions with every gear `> L + 1`, a gear's trace is empty, a singleton (cut by the window edge) or a domino `{x, x + 2}`."
5. Waste in a record cover (l. 66-68, 322-338): multiply-covered positions; table of pieces, coverage, waste by `m`.
6. The long letter as the parity-crossing piece (l. 79-82, 355-358): "`g - 2` is **odd** for every odd gear, so the long letter is the only piece in the machine that crosses parity."
7. The small part `S` (l. 368-369): "`S = {g in G : g <= F(G) + 1}`".
8. Gap of length `d` at `n`, forbidden set, marked/required classes (l. 95-108): "`n` open, `n + d` the next open pair"; per-gear forbidden classes and "some gear at class c" requirements.
9. `N_d(G)` and `E_g(S)` (l. 401-408): number of gaps of length `d` per wheel, as an inclusion-exclusion "over the set `S` of interior positions left uncovered".
10. Universal signature `c_e(d)` (l. 415-416, 486-488): "If every gear exceeds `d + 2` no class collapses, `|E_g(S)|` is the same integer `e(S)` for every gear, and `N_d` is a universal polynomial in the gears".
11. Moments `M_k(d)` and `r(d)` (l. 486-490): "`M_k(d) = sum_e c_e(d) e^k`"; "`r(d)` is the number of **vanishing moments**".
12. The parity covering number (l. 504-508): "the number of distance-2 dominoes needed to cover `d - 1` consecutive positions."
13. Free versus closed boundaries (l. 510-513): "the **record's** covering problem (L16) has *free* boundaries ... the **gap's** covering problem has *closed* boundaries".
14. `c(d)` and `F_range(N)` (l. 540-542): "`c(d)` the number of gaps `>= d` per period"; "`F_range(N) = max { d : W / c(d) <= N } - 1`". (Pre-registered form l. 154-158 uses gaps of length `> L`.)
15. Record blocks and first-occurrence positions (l. 569-573): the eight record blocks of `{7..31}` listed by position.
16. The corridor (l. 614-615): "Every open pair of every larger wheel must sit in an open residue of the smallest gears' wheel; that corridor is exactly the small wheel's own slot set".
17. Anchoring gear (l. 638): "An anchoring gear needs `g - 2 <= 2`, i.e. `g <= 4`." (l. 805: "one that folds the line").
18. Uniform descent (l. 190-192, 645-649): each corridor slot "carries exactly `prod_{g outside the small wheel} (g - 2)` open pairs of the larger wheel".
19. The cyclic gap word (l. 194-195, 651-654): "The cyclic gap word of the small wheel, read from the shield `n = -1`".
20. The metric anchor (l. 199-203, 665-667): "`q'` alone fixes every local metric quantity, and `m` alone fixes the record."
21. Removal and nesting (l. 208, 226-227): "`G' = G \ {q'}` (raising the split)"; "`Open(G) subset Open(G')`".
22. The in-use machine, extended (l. 589-590): "gears `(q, Z]`, `Z = floor(sqrt N)`, at `N = 10^7, 10^8, 10^9`".

## Laws, each with its status

1. L22 the gap census law (l. 708-718): formula for `N_d(G)`. "*Proof:* ... inclusion-exclusion over the uncovered interior positions, then CRT. *Verified:* 15 wheels, every gap length, and the exact full-period census of an eight-gear wheel to `d = 16` - **0 mismatches**." Not in the kernel (l. 991-994).
2. L23 the universal signature and collapse threshold (l. 720-723): "*Verified for `d <= 16`. New.*" Universal polynomials `N_1..N_7` written out at l. 418-424.
3. L24 W1 closed (l. 725-733): `N_3` and `N_5` same universal signature; "16 of 16 wheels including the eight-gear full period"; "`(3, 5)` is the **only** pair of gap lengths with identical universal polynomials, and 4 the only identically zero length, for `d <= 16`. *The first pass's W1 is proved.*"
4. L25 the degree law and universal record multiplicity (l. 735-742): "`N_d` has degree `m - r(d)` in the gears"; gear-independent "exactly when `r(d) = m`, with value `(-1)^m M_m(d)`"; "*Verified:* 0 mismatches over `m = 3, 4, 5`, `d = 1..14`, three disjoint gear sets each." The vanishing of the moments is "verified to `d = 16` and open" (l. 995).
5. L26 `r(d)` is the parity covering number; L4 is a boundary condition (l. 744-750): "For every `d <= 16` except `d = 4`"; "the two agree on the record itself in 15 of 15 wheels."
6. L27 L9 by arithmetic (l. 752-754): "`N_d` is odd iff `sum over even e of c_e(d)` is odd, which happens only at `d = 1`. `d <= 16`. *Second, independent proof of L9.*"
7. L28 joint census = CRT product; origin the only total collision (l. 756-762): "deviation 0 in 14 tuples"; `2^m` all-struck classes, exactly two with every gear on the same tooth. "*The count is standard CRT bookkeeping; the identification of the origin as the unique total collision is new.*"
8. L29 the collision law and the waste in a record (l. 764-771): proof given; "0 exceptions over all windows `L <= 12` and 1,354 triples"; waste rule "11 of 11, `m = 2..12`."
9. L30 the record of a triple or quadruple (l. 773-781): 5 / 6 and 8 / 9 by whether 7 is a gear; 1,540 triples and 7,315 quadruples of odd primes 7..97; "**0 exceptions.**"
10. L31 the sub-threshold reduction (l. 783-786): "`F_top(G)` is a function of `m = |G|` and of the sub-multiset `{g in G : g <= F_top(G) + 1}` alone"; "**90 comparable cases, 0 exceptions**, `m = 3..8`, large gears from four disjoint pools." Measured; the function is "tabulated, not derived" (l. 1000-1001).
11. L32 the range record is a first hit on the wheel's census (l. 788-794): "Agreement within one unit at 19 of 21 checkpoints over three eight-gear machines and `N = 10^4 .. 10^10`; first-occurrence positions within a factor of about 3 of `W / c(d)`." Wheel record reached at "10.9% of the period for `{7..31}`, 0.037% for `{13..41}`, 0.005% for `{19..47}`."
12. L33 the record blocks are pinned modulo the small gears (l. 796-799): "exactly **two** residues mod 1001 (a mirror pair, 308 and 660), one residue mod 11, one mod 17; the twelve blocks at `F - 1` occupy two residues mod 1001 and one mod 13. They form mirror pairs summing to `W - 33`. *Measured, exact over a full period; new.*"
13. L34 the corridor, and no anchor (l. 801-808): corridor `= prod (g - 2)` slots (7 small wheels, l. 950); uniform descent "5 of 5 wheels, 0 deviation"; "**No set of top gears can anchor, for any split.**"
14. L35 no direction (l. 810-811): gap word a palindrome; "6 of 6 wheels."
15. L36 the metric anchor (l. 813-818): "14 of 14 wheels, 0 exceptions."
16. L37 the removal law (l. 820-825): "16 removal steps over four chains and 3 of 3 nesting tests, 0 deviation."
18. L5 over a full period (l. 957): "open pairs `= prod (g - 2)` over a full 6.7e9 period | 1 eight-gear wheel | **0**".
19. In-use machine, measured (l. 592-605): "at `q = 5` the record run is `[161, 31,721]`, which is 99.8% of `[1, Z]`"; record "at `10^-5` to `10^-7` of the range" (8 machines tabulated).
20. Section 8 (l. 931-960) repeats each law with range and "**0**" exceptions; the one stated with slack is L32 (l. 959-960).

## Regularities whose mechanism is open

1. Vanishing moments (l. 995-997): "`M_k(d) = 0` for `k < r(d)` is verified to `d = 16` and open".
2. `r(d)` equals the parity covering number (l. 504-508): "15 of 15" for `d = 1..16`, `d != 4`. The equality of the moment count and the domino count is measured; no derivation written.
3. The top moments `(-1)^r M_r` (l. 496): 1, 2, 2, -, 2, 18, 96, 24, 24, 480, 6480, 1440, 720, 25200, 645120, 120960. Tabulated; no formula.
4. Signature sum over even `e` (l. 519-520): "`1` at `d = 1` and `0, 2, 0, 2, -4, 0, -8, 8, 0, 32, 0, 32, -64, 0, -128` afterwards - **even at every `d > 1`**". Computed to `d = 16`; no general argument.
5. `(3, 5)` the only coincident pair and 4 the only zero length (l. 476-478): by comparison of signatures over `d = 1..16`; no general argument.
6. L31's function (l. 380-397, 1000-1001): e.g. `m = 6`, small part `7, 11, 13` gives 19; `m = 8`, small part `7, 11, 13, 19, 23` gives 31. "tabulated, not derived".
7. L33 pinning (l. 579-587): single residue mod 11 and mod 17, two values mod 7, 13, 19, 23, four mod 29, 31; at `F - 1` single residue mod 13, six mod 17, 29, 31. One sentence of mechanism ("the record tiling assigns each small gear one specific piece, and that fixes its phase", l. 586-587); which gears are single-valued is measured at one wheel.
8. L32 scatter (l. 556-559): ratio `first / (W/c)` "runs `0.26, 1.91, 0.52, 0.89, 1.46, 0.93, 1.52, 2.78, 0.87` over `d = 25..33` - exponential-waiting scatter about 1, and nothing else."
9. In-use record start positions (l. 594-601): 161 at `q = 5` for all three `N`; 8,749, 19,601, 21,295, 13,311, 13,719 at `q = 7..19`, `N = 10^9`. No rule given for the positions.
10. Slope of the fixed-machine range record (l. 566-567): "about `+3` per decade for `{7..31}` and `+1.5` per decade for `{13..41}`".

## Construction arguments

1. Pinned phases (l. 34-39, 50-52, 279-281): "The top machine's gears have **no free phase** ... The only place the pinning is visible is the **origin**, where all three gears' teeth coincide; everywhere else CRT decouples them." The joint census must equal the CRT product "because CRT is a bijection `Z_{ghk} -> Z_g x Z_h x Z_k` and the pinned phases are carried along by it."
2. Origin as the unique total collision (l. 304-309): only `n = 0` and `n = -2` have every gear on the same tooth; "The origin clump (L6) is therefore not a separate fact: it is the shadow of the machine's single point of total collision."
3. Collision law (l. 63-66, 316-320): "pairwise intersecting distance-2 dominoes at positions `a <= b <= c` force `c - a <= 2`, so all three positions lie in `{a, a + 2}` and two of the three traces are the same trace ... **three gears can share a position only if two of them are doing exactly the same job.**" Hypothesis where it stops: "every gear `> L + 1`" (l. 313).
4. Waste (l. 322-338): with every gear large the record window is covered by `r` distance-2 dominoes, so even `m` is "a perfect tiling with no collision at all; the odd case carries exactly one unit of waste." Checked "11 of 11 cases".
5. The long letter breaks the parity bound (l. 355-362): "It breaks exactly when a gear is small enough to show its **long letter** `g - 2` inside the window, i.e. when `g <= L + 1`; and `g - 2` is **odd** for every odd gear, so the long letter is the only piece in the machine that crosses parity." Worked instance: "`[0, 6)` is covered by 7's long letter `{0, 5}` plus two dominoes `{1, 3}` and `{2, 4}`; at `L = 7` gear 7 repeats but still contributes only 2 positions, so `7 > 2 + 2 + 2` and the record
7. Gap 3 and gap 5 forced classes (l. 100-108, 427-432): e.g. "`n + 1` struck needs `n = -1` or `-3`; `-3` would strike `n + 3`, so **`n = -1`**"; for `d = 5` "a gear at `n = -3`, which then strikes `n + 1` and `n + 3`, and a gear at `n = -4`, which then strikes `n + 2` and `n + 4`".
8. Why 7 and only 7 (l. 436-439): "A gear `g` can change `|E_g(S)|` only by dividing a difference of two of the classes involved ... For `d = 5` they are `2, 3, 5, 7`, so among gears (`g >= 7`) **only `g = 7`**, where `-7 = 0`."
9. Census law (l. 401-410, 714-716): open/struck conditions are per-gear residue conditions; each interior position needs some gear on one of two classes; inclusion-exclusion then CRT.
10. Degree law (l. 482-490): expanding in elementary symmetric polynomials, `N_d` "is a pure constant, independent of the gears entirely, exactly when `r(d) = m`".
11. Gap 4 as a boundary condition (l. 510-514): "`L = 3` is coverable by a domino plus a singleton, while the **gap's** covering problem has *closed* boundaries - the singleton's partner would have to fall on `n` or `n + 4`, which must be open."
12. L9 by arithmetic (l. 517-520): "Every gear is odd, so `prod (g - e)` is odd iff `e` is even."
13. Range record as first hit (l. 540-544, 161-162, 566): "the record climbs when the prefix is long enough to expect one block of that length"; "a prefix record cannot fall".
14. Record blocks pinned (l. 584-587): "This is the covering formulation read backwards: the record tiling assigns each small gear one specific piece, and that fixes its phase."
15. In-use record in the gear zone (l. 603-608): "At larger `q` the record starts further into the zone and covers less of it ..., because more small primes are left out of the gear set and more `q`-smooth pairs survive."
16. No anchor (l. 180-187, 638-643): "The primes that can anchor are exactly 2 and 3, and 2 only because it is the unique prime dividing the tooth separation, which collapses its two teeth into one. Every top gear has `g >= 7`, hence `g - 2 >= 5` slots ... **No set of the lowest top gears can play the role 2, 3, 5 play**".
17. No direction (l. 654-655): "The mirror fixes the shield and reverses the cycle, so the top machine's small wheel has no left/right asymmetry at all."
18. Uniform descent (l. 648-649): "the small gears constrain *where* the open pairs are and not at all *how many* sit in each place." Rests on 5 of 5 wheels.
19. Removal (l. 698-700): "`N_1 = prod (g - 4)` divides exactly, by `q' - 4`. `N_2, N_3, N_5, ...` are sums of several products and do **not** divide by anything - their removal rule is term by term".
20. Removal independence (l. 690-696, 829): "**The record does not know which gear left, only that one did.**"

## The owner's words

1. (l. 7-8) Reported: "the owner's direction of 2026-09-06: **understand the wheels fully before the clutch**."
2. (l. 15-16) Reported: "Construction rule (R4, owner): the top machine on the **raw line**, on its own, with the bottom machine as inspiration only."

## Open leads

Section 10 (l. 987-1002) is headed "Left open, stated plainly and not worked":
1. "**L22 in the kernel.** ... the natural next Lean target: it would carry L4, L9, L15 and L18 with it, and it needs the same `Finset`-indexed CRT lemma that the first pass's two open items (L8's group count, L17's attainment) are blocked on." (l. 991-994)
2. "**The vanishing moments.** `M_k(d) = 0` for `k < r(d)` is verified to `d = 16` and open; a proof would make L25 (and therefore L18) a theorem, and would probably also give `r(d)` in closed form and hence a second proof of the parity law." (l. 995-997)
3. "**The census beyond `d = 20`.** Both known routes are exponential in `d`; the long tail of a wheel's census is currently only obtainable by scanning the period." (l. 998-999)
4. "**L31 as a formula.** ... the function itself is tabulated, not derived. The mechanism (only the odd long letter crosses parity) suggests a parity-refined covering bound per small gear, which was not attempted." (l. 1000-1002)
Elsewhere in the document:
6. L23, L24's uniqueness clause, L26 and L27 are stated "for `d <= 16`" only (l. 723, 731-733, 744, 753).
7. L33 is measured at one wheel (`{7..31}`); no general statement of which gears pin (l. 796-799).
8. L32's two checkpoints off by two units are left as slack (l. 556, 959-960).
9. Two figures for the wheel of gears `7..31` are written: "`W = 6,692,988,905`" in P10 (l. 164) and "`W = 6,685,349,671`" in the results (l. 412, 530).
