# docs/novel/walk-path-transforms.md

## Objects

- a1. The path: "The walk from `q^2` under the machine `{5..q}` starts at column `k_0 = (q^2-1)/6` and crosses a run of blocked columns before it lands on a twin. This entry is about that run - the **path**" (L18-20).
- a2. Start slot (anchor-30 coordinate): "the walk begins on the twin slot `29|31` when `q = +-1, +-11 (mod 30)` and on `17|19` when `q = +-7, +-13 (mod 30)`, and **never** on `11|13`" (L24-25).
- a3. Smallest-striker word (L31-33).
- a4. Offset transform: "gear g strikes offset i iff i = i_lo or i = i_hi (mod g), i_lo = (2 - q^2) 6^{-1}, i_hi = -q^2 6^{-1}, i_lo - i_hi = d_g = 2 * 6^{-1}" (L38-41); "The path is therefore exactly the covering of `[0, L)` by two progressions per gear, of difference `g` and separation `d_g`, whose common phase is a function of `q^2 mod g` alone." (L43-44).
- a5. The quadratic-residue bar: "Gear `g` can strike offset `i`, for any `q` whatever, only if `2 - 6i` or `-6i` is a nonzero quadratic residue mod `g`." (L47-48).
- a6. The square phase vector: "Both phases are functions of `q^2 mod g`, a square in every coordinate, so the walk's phase vector lies in the image of the squaring map - one part in `2^{pi(q)}` of the phase space" (L53-55).
- a7. Sole-striker tooth: "`k_0` is the only column of the whole window at which `q` is the sole striker of its member" (L59-60); "`dep(k_0) = 1 +` (the gears dividing `q^2-2`), which is 1 exactly when `q^2 - 2` is prime (the square gate)" (L60-61).
- a8. "`L`, `L^-` are the forward and backward walk lengths and `d = 2*6^{-1} mod q` is the forward tooth arc. The arcs are `(q+1)/3` forward and `(2q-1)/3` backward for `q = 5 (mod 6)`, and `(2q+1)/3` and `(q-1)/3` for `q = 1 (mod 6)`" (L67-70).
- a9. Depth profile: dip, plateau, spike (L75-80).
- a10. Forced-composite square columns: "column `k_0 - 6t^2` is blocked at every `q > 6t+1` (its member is `(q-6t)(q+6t)`)" (L84).
- a11. Tooth-counterfactual family (L135) - named.

## Laws, each with its status

- b0. Header claim: "Five statements, all exact and all with zero exceptions over every prime gear `q = 5..19,997` (2,260 walks)." (L20-21). (Statement (D) is later given with "Exactly two exceptions in 2,260 walks", L70-71, and as "MEASURED, open", L117.)
- b1. (A) Start slot pinned by q mod 30 (L23-25). "PROVED (elementary)" (L107-108); "0 exceptions to (A)" in 2,260 walks (L110-111); "0/49 starting on `11|13`" over 49 chain levels (L115-116).
- b2. (A) consequences: "gear 5 never strikes the walk's first column"; "gear 5 strikes offset 1 at every prime `q > 5` and the walk always has length at least 2"; gear 5 "takes the offsets `i = 1, 4 (mod 5)` in the first class and `i = 1, 3 (mod 5)` in the second, exactly `2/5` of the path (measured 0.4025 of 88,677 path columns)"; "`k_0 - 1` is a gear-5 tooth only in the first class" (L26-31).
- b3. "In the smallest-striker word this forces `P(next letter = 5 | this letter is not 5) = 2/3` against the letter's own share `2/5`." (L31-33).
- b4. (B) offset transform (L35-44). PROVED (L107-108); "`pt_qr.py` (**493,101,490** (gear, offset) checks with 0 disagreements between the offset-progression form and divisibility" (L112-113).
- b5. QR bar: "Generic offsets admit `3/4` of the machine (median 0.7473 of 2,260 gears over the 192 nonzero offsets checked, min 0.7323); the offsets `i = -6t^2` admit all of it ...; and **offset 0 admits exactly the gears `g = +-1 (mod 8)`** (0.4960 of the machine)." (L48-51). Script: "0 strikes by a barred gear, 0 of 3,212 first-column strikers outside `+-1 mod 8`" (L113-114).
- b6. (C) "The `q^2` tooth is the unique sole-striker tooth of the top gear." (L57). PROVED (L107-108); "0 exceptions to ... (C) at 337,011 teeth" (L111); "49/49 with the square-gate depth identity" (L116).
- b7. (C) measured consequences: "mean depth 2.4212 at `k_0` against 3.2692 at a random blocked column of the same section, depth-1 share 0.1996 against 0.1381, and the path's minimum depth sits at offset 0 in 666 of 2,212 paths (30% against 4.8% for a uniform position)" (L62-64).
- b8. (D) One tooth per run, two-sided: "`L < d` and `L^- < q - d`" (L67). "**Exactly two exceptions in 2,260 walks - `q = 53` forward and `q = 31` backward - and each is in the short direction of its own class.** Maximum of (path)/(arc) over all walks: 1.5000 in the short direction, 0.7692 in the long one." (L70-73). "(D)'s frame" PROVED (L107); "(D) as an inequality (`L + L^- < q`) is **MEASURED**, open: 2 exceptions in 2,260, none above `q = 53`" (L117-118); "49 chain levels: 48/49 with `L < d`" (L115).
- b9. (E) depth levels: "Mean depth along the path by normalised position (21 bins, 2,260 paths): 3.05, then 3.24-3.39 across the interior, then 3.75 at the last blocked column ... the plateau is `sum_g 2/g = 3.1805` (measured 3.2692 on a random blocked column), the end spike is `sum_g 2/(g-2) = 3.7007` (measured 3.7668 at the last column, 3.6934 just above the landing) - the neighbour-of-an-opening law applied gear by gear" (L75-80). "(E)'s two independent-gear values" PROVED (L107).
- b10. (E) per-offset law: "the mean depth is a function of `i` alone, given by the root counts of `-6i` and `2-6i`: correlation 0.9694 across 193 offsets, from 2.0465 at `i = 87` to 5.8209 at `i = -54` (the largest values sitting exactly at the offsets `-6t^2`, where `q^2 - 36t^2` splits)" (L80-83). Measured.
- b11. Forced square columns: "column `k_0 - 6t^2` is blocked at every `q > 6t+1` ..., while forward the first such column is at offset `>= (2q+2)/3`, beyond the tooth arc: the forced-composite square columns lie entirely behind the walk" (L84-86). PROVED ("the `-6t^2` family", L107); "9,021 forced square columns all blocked" (L114-115).
- b12. "the transition matrix with 12 zero diagonal cells and 132 non-zero off-diagonal cells" (L111-112). Script result.
- b13. Measured; "named and not claimed" (L102).
- b14. Null on L: "`L` sits at percentile 0.5270 among 1,000 random blocked-column walks of the same section, 47.34% of the walks from the other teeth of `q` are longer, and `L` is at percentile 0.505 among the section's blocked runs" (L131-133). Measured.

## Regularities whose mechanism is open

- c1. (D): `L < d` and `L^- < q - d` with "Exactly two exceptions in 2,260 walks - `q = 53` forward and `q = 31` backward", "none above `q = 53`" (L70-71, L117-118). Measured, open.
- c2. Both exceptions of (D) are "in the short direction of its own class" (L71-72) - mechanism: open.
- c3. "Maximum of (path)/(arc) over all walks: 1.5000 in the short direction, 0.7692 in the long one." (L72-73) - mechanism: open.
- c4. The square-phase restriction (density `2^{-pi(q)}`) has no visible effect on L: "the length statistic does not notice - `L` sits at percentile 0.5270 ..." (L130-133) - mechanism: open; the document leaves the two readings open (L133-135).
- c5. "the transition matrix with 12 zero diagonal cells and 132 non-zero off-diagonal cells" (L111-112) - reported, mechanism: open.

## Construction arguments

- g1. (A): "Since `q` is coprime to 30, `q^2 = 1` or `19 (mod 30)`, so `k_0 = 0` or `3 (mod 5)`: the walk begins on the twin slot `29|31` ... and **never** on `11|13`" ... "`k_0 + 1` is a tooth of gear 5 in both classes, so **gear 5 strikes offset 1 at every prime `q > 5` and the walk always has length at least 2**; gear 5's whole contribution to the path is fixed in advance" (L23-28). Ran to completion.
- g2. (B): "The members of column `k_0 + i` are `q^2 + 6i - 2` and `q^2 + 6i`, so ... The path is therefore exactly the covering of `[0, L)` by two progressions per gear ... whose common phase is a function of `q^2 mod g` alone." (L35-44).
- g3. (B) QR bar: "Gear `g` can strike offset `i`, for any `q` whatever, only if `2 - 6i` or `-6i` is a nonzero quadratic residue mod `g`" (L47-48). Ran to completion.
- g4. (B) square phase vector: "the walk's phase vector lies in the image of the squaring map - one part in `2^{pi(q)}` of the phase space" (L54-55).
- g5. (C): "Every other tooth of `q` inside its own window `(q, q^2]` carries the member `q m` with `1 < m < q`, and every prime factor of such an `m` is a gear of the machine; so `k_0` is the only column of the whole window at which `q` is the sole striker of its member." (L57-60). Ran to completion.
- g6. (D): "The maximal blocked run containing the column of `q^2` holds exactly one strike of the top gear, i.e. `L < d` and `L^- < q - d`" (L66-67).
- g7. (E): "column `k_0 - 6t^2` is blocked at every `q > 6t+1` (its member is `(q-6t)(q+6t)`), while forward the first such column is at offset `>= (2q+2)/3`, beyond the tooth arc: the forced-composite square columns lie entirely behind the walk" (L84-86). Ran to completion.
---

## Open leads

- f1. "The sharp new question it leaves: the walk's phase vector is confined by (B) to a set of density `2^{-pi(q)}`, and the length statistic does not notice ... Either the square-phase restriction is the reason the walk is short (and then it is a route to the root) or it is inert, and that is directly testable on the tooth-counterfactual family." (L130-135).
- f2. (D) as an inequality is "MEASURED, open" (L117).
- f3. "The only feature left unexplained is the length `L` itself" (L125-126).
- f6. The (D) exceptions `q = 53` forward and `q = 31` backward (L71) - no account given of why these two.
