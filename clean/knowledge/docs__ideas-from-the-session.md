# docs/ideas-from-the-session.md

## Objects

- a.1 Hazard (L7): "h(L) = G(L)/N(L) is the hazard of the gap distribution."
- a.2 The remaining gap (L6-7): "prove min_L h(L) = h(1)".
- a.3 The gear at infinity (L9-11): "the machine as gears turning together forever, and the gear at infinity - is recorded separately in docs/gear-at-infinity.md."
- a.4 Antidictionary / minimal forbidden gap words (L19-24): "gear 5 forbids ten minimal gap words"; "The antidictionary is not finite".
- a.5 Forbidden configuration, minimal size and span (L20-21): "The exact minimal size for gear q is (q+1)/2 positions, and the minimal span grows like 1.9 q."
- a.6 Step form (L39-40): "G(L) = N(L) - N(L+1), so min_L h(L) = h(1) is exactly rho(L) <= rho(1) with rho(L) = N(L+1)/N(L)."
- a.7 Points and dominoes (L47-48): "in k-space the exposed set is exactly a disjoint union of isolated points and dominoes - nothing longer."
- a.8 The prod (q - 2k) family (L52-54): "it counts k-consecutive exposed positions".
- a.9 The spectrum (L62): "Ehat(k) = prod_q ehat_q(k t_q mod q)".
- a.10 Pair correlation (L65-66): "C(g) = sum_m E(m) E(m+g) equals P sum_k |Ehat(k)|^2 omega^{kg}".
- a.11 N(L) (L67): "N(L) = sum_{g>L} (g-L) n_g and each n_g is an alternating sum of correlations".
- a.12 Blocks and tight starts (L81-83): "h rises within each block {1,2}, {3,4,5}, {6,7,8}, ..., so the minima of h/d sit at the block starts"; "the tight starts are 1, 6, 3, 9, 21, 24 with 15, 39, 54 behind them".
- a.13 kappa (L94-95): "kappa(L) = (h(L)/d - 1)/d, for which kappa(1) = 1/(1-d) exactly".
- a.14 The two frames (L109-111): "The adjacent frame - gear 3 included, each gear blocking {o, o+1} - and the real k-space frame - gears q >= 5 only, teeth at +- 6^{-1}, gear 3 inert".
- a.15 The transform (L116-117): "Adding gear q is q copies of the old pattern, each thinned at a different phase of q, laid end to end - and each exposed point is deleted in exactly 2 of the q laps."
- a.16 Deletion-spacing lemma (L120-121): "consecutive deletions are at least q - 1 apart".
- a.17 The skeleton (L123): "F_adjacent(y) ~ C sum_{3<=q<=y} q with C measured in [0.81, 1.10]".
- a.18 The per-j recipe and c_j(L) (L87, L132-133): "c_j(L) sums over 2^L subsets".

## Laws, each with its status

- b.2 (L18-19) "gear 13 has a forbidden configuration of span 24." Status: correction to an earlier figure, stated as fact.
- b.3 (L19-20) "gear 5 forbids ten minimal gap words, not just 11 (11, 13, 16, 24, 31, 42, 61, 121, 151, 222); gear 7 forbids seventeen, not just 121." Status: stated as correction.
- b.4 (L33-35) Minimal size law: "gear q can force a block only in a configuration of at least (q+1)/2 positions, and that bound is attained. Equivalently, in exposure form: any (q-1)/2 positions can be simultaneously exposed to gear q." Status: "all verified and all new" (L31).
- b.5 (L36-38) "large gears force nothing new - within a box of length 16 and letters to 6, gears 29 through 47 contribute zero minimal forbidden words beyond what gears to 23 already forbid". Status: verified (L31), within the stated box.
- b.6 (L39-41) Step form: "Verified at every L up to F_h, not just the block starts, for all gear sets to y = 19."
- b.7 (L45) "The gear-5 law forbids three consecutive exposed slots." Status: "Known".
- b.8 (L47-50) Counts: "dominoes number n_1 = prod (q-4), total runs are prod (q-2) - prod (q-4), so singletons number prod (q-2) - 2 prod (q-4). Checked at {3,5,7}: 9 singletons and 3 dominoes, 15 points in 12 runs, matching A = 15 and n_1 = 3." Status: heading "(immediate corollary, exact)" (L43).
- b.9 (L62-63) "The spectrum factorises exactly ... and every beat matters - the L1 norm grows like 2.06^n (section 36b)." Status: "Known".
- b.10 (L81-85) Tight starts "the same small absolute values for every gear set, not a fixed fraction of F_h, stable from y = 13 through y = 23. The four tightest are 1, 6, 3, 9, exactly the four already proved." Status: measured ranking; four cases "already proved".
- b.11 (L88-91) Pruned recipe: "2548 contributing terms at L = 39 instead of 5.5 * 10^11 ... all of them check out from closed forms alone for y = 23 through 199."
- b.12 (L94-97) "kappa(1) = 1/(1-d) exactly"; "Measured to y = 100003 at 80-digit precision, kappa(1) -> 1 while every other kappa(L) settles above it, the smallest being kappa(6) -> 1.67, and kappa grows with L to 7.58 at L = 63."
- b.13 (L109-112) Frames: "the same problem scaled by 3, verified as F_adjacent = 3 F_k for seven gear sets."
- b.14 (L112-114) "h(1) = d/(1-d) is a grid artefact and the real minimum sits at L = 2"; the conjecture "only wants h(L) >= d, that is kappa >= 0, with measured room 0.68."
- b.15 (L117-120) "each exposed point is deleted in exactly 2 of the q laps"; the partial-sum condition "gives F(M + q) exactly from the old gap word, verified in 15 cases."
- b.16 (L120-121) Deletion-spacing lemma: "proved and tight."
- b.17 (L123-128) Skeleton: "C measured in [0.81, 1.10]"; "sum q <= (y^2+2y-3)/4 with no prime counting"; "measured ratios there are all at most 1.29, though skipping a gear reaches 1.59."
- b.18 (L133) "the number of conditions grows like F_k ~ 0.055 y^2."
- b.19 (L160-163) Per-gear usefulness: "the offsets that block position L are jointly below average at covering [0, L) only when L mod q >= q/4 ... Exact, checked over 4525 pairs (q, L) with zero exceptions."
- b.20 (L164-165) Per-gear conditional marginals: "measured directly, they rise under the conditioning rather than fall, by up to 63%".

## Regularities whose mechanism is open

- c.1 (L82-84) Tight starts "1, 6, 3, 9, 21, 24 with 15, 39, 54 behind them - the same small absolute values for every gear set ... stable from y = 13 through y = 23." mechanism: open for why these values.
- c.2 (L21) "the minimal span grows like 1.9 q". mechanism: open.
- c.3 (L96-97, L101-102) "kappa(6) -> 1.67"; "it has not [drifted] through nine thousand gears." mechanism: open.
- c.4 (L123, L127-128) "C measured in [0.81, 1.10]"; increment ratios "all at most 1.29, though skipping a gear reaches 1.59." mechanism: open.
- c.5 (L36-38) gears 29 through 47 contribute zero new minimal forbidden words in the box. Stated as verified; mechanism: open.
- c.6 (L39-41) rho(L) <= rho(1) "Verified at every L up to F_h ... for all gear sets to y = 19": this is the remaining gap itself, open.
- c.7 (L63) "the L1 norm grows like 2.06^n". mechanism: open here.
- c.9 (L114) "kappa >= 0, with measured room 0.68."

## Construction arguments

- g.1 (L116-120) "Adding gear q is q copies of the old pattern, each thinned at a different phase of q, laid end to end - and each exposed point is deleted in exactly 2 of the q laps. Deleting k consecutive points merges k+1 gaps, and the deleted points must lie in {phi, phi+1} mod q, so the partial sums of the interior gaps stay in {0, 1} or {0, -1} mod q. That condition gives F(M + q) exactly from the old gap word".
- g.2 (L45-48) "The gear-5 law forbids three consecutive exposed slots. ... So in k-space the exposed set is exactly a disjoint union of isolated points and dominoes - nothing longer."
- g.3 (L33-35) "gear q can force a block only in a configuration of at least (q+1)/2 positions".
- g.4 (L24-29) "its letter statistics count which words can occur, a quantity independent of y, whereas the n_j count how often they do occur and scale with P ... Getting n_j out would need the automaton weighted by the CRT measure, and those weights are the n_j - circular". Stopped there.
- g.5 (L88-94) "the head gears annihilate almost every term, and pruning on the first fully covered gear visits only survivors ... So each tight case is an explicit finite inequality between products over the gear set".
- g.6 (L135-140) "Adding gear q deletes the exposed positions in two residue classes mod q and merges the gaps on either side of each deletion. By CRT the deleted positions are equidistributed across the existing pattern, so the new gap distribution is an explicit transform of the old one".
- g.7 (L160-163) "the offsets that block position L are jointly below average at covering [0, L) only when L mod q >= q/4, so for gears with L mod q < q/4 the conditioning pushes the wrong way."
- g.8 (L124) "the odd primes sit inside the odd numbers so sum q <= (y^2+2y-3)/4 with no prime counting".

## The owner's words

none (no instruction, idea or prediction is attributed to the human in this document).

## Open leads

- f.1 (L6-7) "The remaining gap throughout is section 26c ...: prove min_L h(L) = h(1)". Not closed in this document.
- f.2 (L56-58) Idea 2 "Use": "The gap distribution is the distribution of spacings between these objects, which is a one-dimensional arrangement problem with two object types." Nothing follows.
- f.3 (L60-77) Idea 3, the frequency route: "Falsifies quickly. Write n_3 and n_4 as spectral sums and check they reproduce the verified closed forms." No result recorded in this document.
- f.4 (L99-100) "the target is a uniform lower bound, not an exact minimisation: kappa(L) >= 1.1 for L >= 3 closes the whole thing for every y >= 13". Open here.
- f.5 (L125-126) "the requirement F_k <= (y^2-y)/6 then follows from any proved C <= 1.8 for y >= 29". The constant is measured, open.
- f.6 (L127-128) "skipping a gear reaches 1.59": noted, not followed.
- f.7 (L163) "Any proof has to treat the gears jointly." No joint treatment follows in this document.
