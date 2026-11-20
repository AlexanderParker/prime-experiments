# research/proof/anchor_window.md

## Objects

- D07.a.1 **Anchor A, P_A** (L7-9): "the anchor is a machine A = {5..a} whose period P_A = prod(5..a) is compared with the window length".
- D07.a.2 **Window columns, section columns, W, S** (L21-25): "window columns k_lo = floor((Q+1)/6) + 1 .. k_hi = (Q'^2 - 1)/6 - 1 (6k-1 > Q and 6k+1 < Q'^2 ...)"; "section columns k_s = (Q^2 - 1)/6 + 1 .. k_hi (6k-1 > Q^2)"; "W = k_hi - k_lo + 1 (window length), S = k_hi - k_s + 1 (section length)."
- D07.a.3 **A_min** (L31-32): "the smallest {5..a} with P_A >= W (so one repeat of A_min's pattern covers the window)". Values L155.
- D07.a.4 **N_A, raw_g, fresh_g, N_cur(g)** (L37-39): "N_A = anchor openings in the window; for each gear g in (a, Q] ascending, raw_g = anchor openings struck by g, fresh_g = currently surviving openings struck by g (the survivors are then removed), N_cur(g) = survivors before g".
- D07.a.5 **D_raw, D_fresh** (L39-40): "D_raw = raw_g - 2 N_A / g, D_fresh = fresh_g - 2 N_cur / g."
- D07.a.6 **N_live(g), D_live** (L41-42): "N_live(g) = survivors at columns k >= (g^2 - 1)/6 and D_live = fresh_g - 2 N_live / g".
- D07.a.7 **delta_M(g)** (L53-54): "delta_M(g) = n_P(u_g) + n_P(-u_g) - 2 N_P / g, the full-period deviation of gear g's teeth on M. It is a fixed number for (M, g), independent of Q."
- D07.a.8 **R(Q), R_sec** (L83): "R(Q) = twins / (N_A prod_{a<g<=Q} (1 - 2/g))".
- D07.a.9 **Statement E(Q), e_g, E_win, E_live, E_sec, room** (L108-109, L150-152): "Statement E(Q): fresh_g <= (2/g + e_g) N_cur(g) for every gear, with E = sum_g max(e_g, 0)"; "room = ln(N_A prod_{a<g<=Q}(1-2/g)), the amount sum_g e_g could reach before the product predicts fewer than one survivor."
- D07.a.10 **Multiplier column K** (L256-259): "Write m = 6K -+ 1 for its own column K = the \"multiplier column\". Then gear g's fresh strikes in the window are in bijection with the multiplier columns K in (g/6, x/(6g)) whose relevant member is open under {5..g-1} one-sidedly, with the partner g m -+ 2 open under {5..g-1} too."
- D07.a.11 **Dead zone, N_dead(g)** (L260-264): "Nothing below (g^2 - 1)/6 ...
- D07.a.12 **Scale variable t** (L279-280): "t = ln g / ln Q': the multipliers sit at size x / g = g^{2/t - 1}."
- D07.a.13 **beta(t)** (L203, L285-286, L298): the ratio "fresh_g / (2 N_live / g)" as "a function of t alone"; size of the bias "(beta(t) - 1) 2 N_live / g".
- D07.a.14 **Thin zone** (L277-278): "THINNER near g^2 (the one-sided openings there are the thinnest: primes have run out and the two-gear products have not yet arrived)".
- D07.a.15 **Rank / counterfactual teeth** (L97-99, L185-186): "rank = percentile of |D_live(real teeth)| among the (g-1)/2 symmetric pairs +-v mod g on the same survivor set."
- D07.a.16 **Re-toothed anchor** (L335-336): "a RE-TOOTHED anchor (gear q's teeth at spacing d_q g^{-1} mod q) over an interval of length W / g in the multiplier coordinate t of k = r + g t."
- D07.a.17 **C, z** (L198, L302): "C = D_fresh / sqrt(2 N_cur / g)"; "z = (fresh - beta(t) 2 N_live / g) / sqrt(2 N_live / g)".

## Laws, each with its status

- D07.b.1 **Kernel fact** (L27-28): "a column open under {5..Q} in the window is a twin prime pair". Used as the correctness test: "at all 663 levels and all three anchors the survivors equal the twin count in the window and in the section, and N_A - sum fresh = survivors" (L126-127).
- D07.b.2 **Anchor independence** (L131-134): "the survivor set before gear g is the opening set of {5..g-1} in the window, whatever anchor was used, so fresh_g, N_cur, D_fresh and D_live are IDENTICAL across the three anchors for every g above the largest anchor gear (here g >= 29)." Stated as a structural fact.
- D07.b.3 **Dead zone identity** (L260-264): "zero fresh strikes below (g^2 - 1)/6, 400,000 gear-rows ... the identity D_fresh = -2 N_dead / g + D_live is exact." Argued + measured, 0 exceptions (also L128-129).
- D07.b.4 **Dead zone totals** (L265-266): "At Q = 1499, 227 of 233 gears have a non-empty dead zone; the dead zones remove in total sum_g 2 N_dead / g = 0.025 N_A (0.015 N_A at Q = 4999)". Measured.
- D07.b.5 **The t-law (band law)** (L285-290): "The ratio fresh_g / (2 N_live / g) is a function of t alone, the same at every level from 173 to 4999: 1.000 for t < 0.55; a dip to 0.957 at t = 0.62 ...; back to 1.000 at t = 0.68; then 1.12, 1.25, 1.40, 1.55, 1.72, 1.87 for t = 0.72, 0.77, 0.82, 0.87, 0.92, 0.97 (tables.py T2, 230,000 gear-rows pooled over Q >= 500 ...)". Measured; compared (L355-357) with computed Buchstab curves: "match the measured bands to 0.5% in every band".
- D07.b.6 **Sign map of D_live** (L294-297): "negative for t in (0.55, 0.67), positive above 0.7, zero below 0.55." Measured.
- D07.b.7 **White residual** (L302-304): "z ... has mean +0.02, std 1.004, max |z| 4.02 over 105,919 gear-rows at Q in [3000, 5000]". Measured.
- D07.b.8 **Anchor rigidity** (L337-341): "Computed exactly for {5..13} over every interval of every length (mechanism.py M5): 7.54 for the real teeth (at length 868; percentile 0.128 among the 180 symmetric re-toothings), 14.09 at worst over the family. Hence |D_raw(g)| < 30 for every gear g and every window, a theorem for the fixed anchor {5..13}; measured maximum 11.1." Status: "the one proved bound" (L334).
- D07.b.9 **First gear over any anchor** (L198-200, L327-328): "|C| <= 0.59, 0.48, 0.38, 0.24, 0.11 for a = 11, 13, 17, 19, 23 (D between -18.1 and +17.0 at a = 23, W ~ 4e6)". Measured; A_min max |D_raw| 26.3 (L171, L369-370).
- D07.b.10 **Anchor openings mod any gear** (L325-327): "deviate from fair by at most 9.68 (Q = 1499, all 233 gears, all residues) and 11.40 (Q = 4999, 663 gears), against fair shares of 13,274 and 145,588 at g = 17". Measured.
- D07.b.11 **Copies rotate** (L342-344): "copy j of the anchor lands on residue phase -jP mod g, so the g consecutive copies cover the g phases once each and the per-copy deviation cancels; that is the stride result of lower-sieve.md section 5". Stride result as cited (L51-53): "the openings in residue class r mod g number N_M / g with error below 3^m".
- D07.b.12 **Real teeth vs counterfactual** (L226-230, L313-316): "mean percentile 0.95 on the live share (0.998 for Q/4 < g <= Q/2, where the real pair is the most struck of all pairs in 99.9% of rows), 0.89 on the whole window, 0.54 on the section"; "the LEAST struck at the thin-zone gears (rank 0.005 at Q = 4951, g = 197)". Measured.
- D07.b.13 **No g mod 30 class structure** (L221-224, L320-321): "class means of D_fresh 16.9 .. 18.7 with SE 0.65, of D_live 37.5 .. 38.8 with SE 0.63; largest between-class difference 1.9 SE." Measured (every fifth level, n ~ 5,500 per class).
- D07.b.14 **R(Q)** (L209-214): "1.133, 1.072, 0.992, 0.965, 0.940, 0.943, 0.925, 0.912 - decreasing"; margin / N_A "1.0, 0.514, 0.305, 0.207, 0.165, 0.147, 0.121, 0.105". Measured at eight named levels.
- D07.b.15 **Statement E on the record** (L237-243, L407-410): "E_win = 0.09, 0.108, 0.123, 0.124, 0.137, 0.147 at Q = 173 .. 4999 (max 0.148 over all levels), room 6.2 .. 11.9: the statement holds with a factor >= 65. E_live = 0.32 .. 0.39, flat. E_sec reaches 1.12 (Q = 461) and 1.073 at Q = 269 against room_sec = 2.58"; "The signed sum is the exact quantity: sum_g D_fresh / N_cur = -ln R". Measured, 663 levels.
- D07.b.17 **Top gear g = Q** (L208, L347-351): "fresh = 1, 2, 0, 1, 0, 0 with N_live = 26, 28, 193, 225, 54, 200"; "\"at most three in-window hits\" (lower-sieve.md section 5) is the g = Q statement only."
- D07.b.18 **Extremes over 663 levels** (L161-171): window |D_fresh| -187.4 (Q = 4951, g = 197); live +189.7 (Q = 4987, g = 577); section +18.6 (Q = 4919, g = 59); |D_raw| +11.1 / -20.7 / -26.3.
- D07.b.19 **Opening density by position** (L270-278): "below column g^2 / 6 the openings of {5..g-1} are exactly the twin pairs (both members prime), between g^2 / 6 and g^3 / 6 they are twin pairs plus pairs with one member g'-times-prime for a gear g' >= g, and only far above g^3 / 6 does the density reach what the period would give."
- D07.b.20 **Survivor classes mod g** (L309-311): "the survivors mod g at the argmax gear have class std 8.2 against sqrt(mean) 12.4 at Q = 1499, g = 211, and 22 against 43 at Q = 4951, g = 197". Measured at two gears.
- D07.b.21 **Section** (L231-236): "max |D_fresh_sec| = 18.6 over all levels"; "R_sec range 0.457 .. 1.339 (Q < 100), 0.55 .. 1.02 for Q >= 500, band means 0.86, 0.80, 0.80, 0.80, 0.80". Measured.

## Regularities whose mechanism is open

- D07.c.1 (L302-304, L358-359) The white residual: "mean +0.02, std 1.004, max |z| 4.02 over 105,919 gear-rows".
- D07.c.2 (L309-311) "the lower machine's classes mod g are more even than random" (class std 8.2 against 12.4; 22 against 43). mechanism: open.
- D07.c.3 (L339-340, L367-369) The real teeth sit at "percentile 0.128 among the 180 symmetric re-toothings" -- "the same favourable direction as the tooth-counterfactual-percentile entry, on a new statistic". mechanism: open.
- D07.c.4 (L198-200) First gear over the growing anchor: |C| falls 0.59, 0.48, 0.38, 0.24, 0.11 as a = 11 .. 23; "the anchor is far MORE rigid than sqrt: bounded error". Proved only for {5..13} (L403-404: "theorem for {5..13}, measured for all anchors").
- D07.c.5 (L238-239) "E_live = 0.32 .. 0.39, flat." mechanism: open for flatness.
- D07.c.6 (L237-238, L407-409) Statement E holds at every level to 5000: "sum e_g^+ <= 0.15 in the window"; 663 levels, 0 exceptions in the window; no proof ("Nothing measured here bounds the noise part from the teeth", L410).
- D07.c.7 (L285-290) The t-law: "a function of t alone, the same at every level from 173 to 4999". Given names (Buchstab, L353-357), "provable as an asymptotic by the standard route" (L380-382); no machine-side derivation beyond item 1's density description.
- D07.c.8 (L81) "the margin is the twin count, never zero on the record".
- D07.c.9 (L289-290) "per-level top-band ratio 1.52, 1.47, 1.46, 1.44, 1.44, 1.44 at Q = 173, 499, 997, 1499, 2999, 4999".

## Construction arguments

- D07.g.1 Fresh strikes and the dead zone (L252-264): "The tooth condition k = +-u_g (mod g) is, member by member, \"g divides 6k -+ 1\". So a strike is a column holding a multiple g m of the gear ... and the strike is FRESH iff no lower gear already struck that column ... Nothing below (g^2 - 1)/6. A multiplier m < g has a prime factor below g ... The survivors below that column are twin pairs by the kernel fact one level down, and g cannot strike a twin pair above g."
- D07.g.2 Multipliers sit lower (L267-278): "The multiplier columns sit g times LOWER in the window than the struck columns ... Whether these agree is a question about how the lower machine's opening density varies with POSITION in the window, and it does vary".
- D07.g.3 Anchor independence (L131-134): "the survivor set before gear g is the opening set of {5..g-1} in the window, whatever anchor was used".
- D07.g.4 Re-toothed anchor (L334-345): "The anchor's openings in residue r mod g are the openings of a RE-TOOTHED anchor ... over an interval of length W / g ... So the in-window deviation is bounded by the interval discrepancy of the re-toothed anchor ... The deviation does not grow with the number of repeats of the anchor because copy j of the anchor lands on residue phase -jP mod g, so the g consecutive copies cover the g phases once each and the per-copy deviation cancels".
- D07.g.5 Real pair different in kind (L311-313): "its classes hold exactly the columns of multiples of g, and by item 1 those are empty below (g^2 - 1)/6 and over-filled by the factor beta(t) above."
- D07.g.6 Half-window anti-correlation (L216-218, L329-331): "the reason is the bounded total (a surplus in one half is paid back in the other)". Stated; stops there.
- D07.g.7 The gap (L404-410): "the higher gears act not on the anchor's pattern but on each other's survivors, and the amount they remove from those survivors is set by where the multiplier columns sit (item 1) plus noise".
- D07.g.8 Top gear (L347-349): "Its live share is the section; its multipliers are the primes in (Q, Q'^2 / Q), an interval of length ~ 2 (Q' - Q)".
- D07.g.9 Setup exclusions (L22-23, L34-35): "the column whose upper member is Q'^2 is excluded since it is never a twin and no gear of {5..Q} strikes it"; "the anchor must lie inside the machine or its openings are not a superset of the twins". Complete as stated.

## The owner's words

- D07.d.1 (L11-14) Attributed, in the document's paraphrase: "The line of enquiry (the human's): the anchor's pattern repeats by CRT and one repeat covers the window; the kernel fact says an opening of the whole machine {5..Q} inside the window is a twin prime pair. The open part is what the gears ABOVE the anchor do to the anchor's openings inside the window."

## Open leads

- D07.f.1 (L363-364) "(no web access this round; harvester to check)"; L411: "items 1 - 4 above are for the harvester to price". Not picked up here.
- D07.f.2 (L410) "Nothing measured here bounds the noise part from the teeth."
- D07.f.3 (L403-404) Equidistribution of the anchor's openings: "theorem for {5..13}, measured for all anchors". No theorem for other anchors.
- D07.f.4 (L309-311) "the lower machine's classes mod g are more even than random".
- D07.f.5 (L339-340, L367-369) Real teeth "at the 12.8th percentile of the family - the same favourable direction as the tooth-counterfactual-percentile entry, on a new statistic".
- D07.f.6 (L96) "for the others the sign is 50/50 and I name no structure." (Pre-registration; the sign was later given by the t-law, L294.)
- D07.f.7 (L407-410) Statement E "at every level to 5000 (rooms 6 - 12 and 2.6 - 5)" stays a record fact.
- D07.f.8 (L7) "Nothing here is committed."
