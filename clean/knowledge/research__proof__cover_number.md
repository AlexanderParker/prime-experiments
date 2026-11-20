# research/proof/cover_number.md

## Objects

- 3.a1 Islands of [1, d) (L21-23): "the offsets `i` with `1 <= i < d` and `i mod 35 in {5, 10, 12, 17}` (the `B = 7` island classes, R2.a.i.a item (ii)); write `m = m(d)` for their number."
- 3.a2 Gear, phase, strike classes, fixed separation (L23-32): "A gear is a prime `g > 7`. Gear `g` at phase `r` (any nonzero quadratic residue mod `g`; that is exactly the freedom a real `q` has, since `r = q^2 mod g`) strikes the offsets i = (2 - r) u_g (mod g) and i = -r u_g (mod g), u_g = 6^{-1} (mod g), two classes mod `g` at the fixed separation `d_g = 2 u_g` ... Each gear may be used at one phase."
- 3.a3 K(d) (L34): "`K(d)` = the fewest gears that, at phases of their choosing, strike every island of `[1, d)`." "`K(d)` is `q`-free" (L36).
- 3.a4 Counting requirement (L7, L321): "the smallest `K` with `sum 2/g >= 1` over the `K` cheapest gears"; in the table "`K` largest achievable set sizes summing to `>= m`".
- 3.a5 Record ladder F_K (L76-78, L315-316): "`K(d) = min{K : F_K >= d}` where `F_K` is the longest run of offsets, starting at 1, whose islands are all struck by the best `K`-gear machine".
- 3.a6 Tooth-counterfactual family (L79-83, L348-350): "the family fixes the gear set `{5..y}` and lets the tooth position `v_g` range over `1..(g-1)/2`, so its two classes `+-v_g` have a free separation `2 v_g`".
- 3.a7 K_free(d) (L84, L197): "the same with the separation FREE (any two classes per gear)".
- 3.a8 K_multi(d) (L198): "the same with the one-phase-per-gear rule DROPPED".
- 3.a9 Budget of a cover (L98): "The total budget `sum_j |S_j|` of an optimal cover".
- 3.a10 Prefix and tail of a cover (L93-94, L306-307): "a consecutive prefix `11..G(d)` of the gears plus a short tail of larger gears".
- 3.a11 R(q) (L414-416): "the exact minimum number of gears of the real machine, at the real phases `r_g = q^2 (mod g)`, that cover every island of `[1, d)`. It exists only at a failing `q`."
- 3.a12 K_B(d), K_7, K_11, K_13 (L203, L416, L472-476): the cover number at bar B (at `B = 11` the adversary "must start at 13; at `B = 13` at 17", L480).
- 3.a13 MBS(q) (L488-489): "the minimum blocking set `MBS(q)` of the struck islands (the parent's 4.2)".
- 3.a14 First-moment model (L512-520): "p(i) = prod_{7 < g <= q} (1 - 2 chi_g(i)/(g - 1)) island i free; E(q) = sum p(i) expected free islands; P_fail = prod_i (1 - p(i))".
- 3.a15 Depth function lambda (L575-578): "lambda(i) = sum_{7 < g <= q} 2 chi_g(i)/(g-1)", "the depth function of R2.a.i".
- 3.a16 Cover modulus P (L143, L600-601): "`P = prod g_j`".
- 3.a17 Statement (S) (L659-660): "For every integer `q` coprime to 30 above some bound, no cover of the islands of `[1, 2 u_q)` by gears of `(7, q]` has its CRT lift equal to `q^2`."
- 3.a18 Failing q and its arc (L36-38, L415, L615): a real machine `{5..q}` "that defeats the island witness"; arc `d`; "`q` taken at the short arc, `q = 3d`".

## Laws, each with its status

- 3.b1 K(d) is a lower bound on the real cost (L36-39; L416; table L666 "proved (real phases are a legal play)"): "`K(d) <= (the real minimum cover at any q with arc d)`". Measured: "`R(q) >= K_B(d)` at all 197 failures, 0 exceptions" (L465).
- 3.b2 Enumeration bounds (L207-212): "a gear covers `>= 3` islands only if `g < d`; it covers two islands `i, j` only if `g | 3(i-j) - 1`, so `g <= 3d`; a singleton is available above `3d`"; "only a phase `r` with `r = -6i` or `r = 2 - 6i` for some island `i` can strike an island at all". Status: "The parent's exact-enumeration argument is reused unchanged ... It reproduces every previously computed `K(d)` and every candidate count exactly."
- 3.b3 The ladder (L218-244): K(d) exact at 23 arcs `d = 35 .. 1,330`, "Every row is HiGHS-certified optimal"; values 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 22 (L828).
- 3.b4 N-C8 growth law (L260-264, L810-815): "`K (ln d)^3 / d` is flat at 6.15 +- 0.20 over every `d` from 315 to 1,330 (16 values, no drift)". Status: measured; "no lower bound proved for any `d` not computed" (L667). Upper bounds `K(2240) <= 32`, `K(3360) <= 40`, `K(4480) <= 46` (L280-283).
- 3.b5 N-C1 (L330-337): "with a free separation the cover is a PERFECT PACKING and covering IS counting ... at `d = 35, 70, 140, 280` (4 arcs, 0 exceptions). The perfect packing breaks first at `d = 560`".
- 3.b6 N-C2 (L339-345): "`K/K_free = 1.5, 1.33, 1.5, 1.5, 1.556` at `d = 35, 70, 140, 280, 560`. Dropping the one-phase-per-gear rule instead collapses `K` from 20 to 12 at `d = 1,120`". Measured.
- 3.b7 N-C3 (L360-366): "The optimal cover returned at every arc `d >= 385` contains all of 11, 13, 17, 19, 23, 29, 31 - 16 arcs, 0 exceptions"; at `d = 560` "11, 13, 17, 19, 23, 29 are in every one of twelve, and 31 in ten of them".
- 3.b8 N-C4 (L375-378): "In every optimal cover from `d = 70` on, every gear takes at least two islands: 20 of 22 covers have minimum set size 2, one has 3 (`d = 105`), and only `d = 35` uses a singleton."
- 3.b9 Budget (L388, L757): "the budget excess is 0-30%, never above 30%"; "at most `1.31 m` | all 23 covers | 0".
- 3.b10 N-C5 (L468-484): "the cover number is a function of the ISLAND COUNT and of the smallest gear left, not of the arc ... At every one of the eleven comparisons the three agree to within 1, and the sign is systematic: the higher bound is never cheaper." Measured, 11 comparisons, 0 exceptions.
- 3.b11 Failure lists (L420-421, L449): B = 7, `q` coprime to 30 in [5, 3000]: "31 failures, largest 2,849"; B = 11, [5, 9500]: "175 failures, largest 9,443".
- 3.b12 R/K (L443-445, L463-464): B = 7 "min 1.00, median 1.50, max 2.25"; B = 11 "min 1.00, median 1.60, max 2.64, again not monotone".
- 3.b13 Non-failing q (L505-508): "`MBS > K(d)` at every sampled `q` from 199 on (10 of 10; the single exception `q = 101` is below the threshold I named, 200)".
- 3.b14 Doubling law N-R6 (cited, L512-513): "Gear `g` strikes offset `i` for exactly `2 chi_g(i)` of the `g - 1` residues of `q` mod `g` (the doubling law N-R6; exact, not modelled)."
"Largest `q` with `P_fail > 10^-3`: 1,589; above `10^-4`: 2,339"; "under-predicts by a factor of about 2 in the three low bands and by a factor of 14 in `[1000, 3000)`" (L548-549).
- 3.b16 Cover-side first moment (L571-579, L587-589): "sum over covers = prod_{i island} lambda(i)"; "exceeds 1 by `10^19` at the last coprime-to-35 failure and by `10^39` at the last failure"; "`sum 2/g > 1` from `q = 53`".
- 3.b17 N-C6 the cover class count (L597-602; table L664 "proved (N-C6; doubling law once per gear), brute-force verified on 324 million residues"): "the (cover, phase vector) pair is realised by exactly `2^K` residue classes of `q` modulo `P = prod g_j`, and distinct phase vectors give disjoint class sets." "324 million residues checked, 0 exceptions" (L611).
- 3.b18 N-C7 the square pin (L628-638; table L665 "proved for each cover found ... 21 of the 22 optimal covers, all `d >= 70`"): "When `P > q^2` the residue vector `(r_1, ..., r_K)` determines `q^2` as an integer"; "for a fixed cover and phase vector there is at most one `q` in the whole range `q^2 < P` that realises it".
- 3.b19 Number of covers (L642-647, table L668): "`prod lambda(i) ~ 2.7^m` ..., which at `d = 1,120` is `10^54`"; "measured, and it is the obstruction".
- 3.b20 Small-gear take at failures (L704-708): "The nine failures sit at percentiles 0.34-0.96 (median 0.61) of their own small-gear coverage distribution, and the seven non-failures at 0.07-0.93 (median 0.68)."
- 3.b21 Section 9 table of exception-free statements (L748-762), thirteen rows, each with range and "0" exceptions; includes "`K(d)` non-decreasing in `d` | 23 arcs | 0" and "no island struck three times in an optimal cover | `d = 35 .. 280` | 0 (one island at `d = 560`, four at `d = 1,120`)".

## Regularities whose mechanism is open

- 3.c1 (L360-366, L753-754) N-C3: all of 11..31 in the optimal cover at 16 arcs, 0 exceptions; six gears in every one of twelve optimal sets at d = 560. The document says "Compulsory gears appear as the arc grows" (L409); mechanism: open for which gears or from which arc.
- 3.c2 (L375-378, L755) N-C4: every gear takes at least two islands, 22 covers, 0 exceptions. mechanism: open beyond "The adversary never spends a gear on one island once it has more than four to cover."
- 3.c3 (L330-337, L758, L760) N-C1: free-separation optimum is a perfect partition and equals the counting requirement at d = 35, 70, 140, 280, failing first at 560. Why a partition exists up to 280 and not at 560 is not given.
- 3.c4 (L341) `K/K_free = 1.5, 1.33, 1.5, 1.5, 1.556`; "the second is worth a factor 1.5" (L345). mechanism: open for the factor.
- 3.c5 (L388-389, L756-757) Budget between 1.000 m and 1.295 m at all covers; "Triple coverage is essentially absent".
- 3.c6 (L391-396) The optimum spends 30 repeat strikes against a CRT-independent expectation of 50: "the deviation it buys is a factor 1.7 in repeats, not an order of magnitude". The factor is stated, not derived.
- 3.c7 (L370-371) Prefix top "`G ~ 1.7 sqrt d` (1.76 at `d = 1,120`)".
- 3.c8 (L443-445, L463-464, L816-817) `R/K` between 1.00 and 2.64 at all 197 failures, medians 1.50 and 1.60, "not monotone in `q`"; "Filed, not claimed".
- 3.c9 (L505-508) `MBS/K` "climbs from 1.45 to 2.00 across the sample".
- 3.c11 (L248-250) "One extra gear buys the adversary about 87 more columns - ten more islands - at `d ~ 1000` ..., against 6.4 islands per gear at `d ~ 300`: the marginal value of a gear rises, slowly."
- 3.c12 (table L689-702) The real take by 11..31 is 0.46-0.63 m at every row, failing or not (L706-707). In the same table the failures at q = 1,151, 1,649, 2,849 stand at percentiles 0.897, 0.961, 0.939 and the non-failing q = 5,003 at 0.070; the text reads the table as "A failure does not require the small gears to do anything unusual" and does not comment on those rows separately.
- 3.c13 (L548-552) The first moment "under-predicts by a factor of about 2 in the three low bands and by a factor of 14 in `[1000, 3000)`"; attributed to "the positive correlation between neighbouring islands (they share their small strikers)", with no measurement of that correlation reported.
- 3.c14 (table L472-476, L481-484) "Losing 11 and 13 costs exactly one extra gear all the way to `m = 96`"; a reason is given (the bar removes gears), the "exactly one" is measured at eleven comparisons.

## Construction arguments

- 3.g1 (L24-32) "the phase moves the pair, the separation is arithmetic and cannot be chosen. Each gear may be used at one phase." Carried to L343-345 and L720-722: "the growth of `K(d)` is caused by (i) each gear having exactly one phase and (ii) the two classes of a gear sitting at a separation the gear cannot choose - and by nothing about how many strikes the machine has."
- 3.g2 (L36-39, L416) "A real machine `{5..q}` that defeats the island witness supplies a legal adversarial cover (each gear `g` not dividing `q` has `q^2 mod g` a nonzero QR), so `K(d) <= (the real minimum cover at any q with arc d)`".
- 3.g3 (L61-66, L306-311, L733-737) "an optimal cover spends its cheap gears on a prefix `11..G` and then pays one gear per leftover island. The overlap between two gears' strike sets is forced by CRT (`|A ∩ B| ≈ |A||B|/m`, phases cannot change it beyond fluctuations), so the leftover after the prefix is ..." giving `K ≍ d/(ln d)^3`.
- 3.g4 (L207-212) "a gear covers `>= 3` islands only if `g < d`; it covers two islands `i, j` only if `g | 3(i-j) - 1`, so `g <= 3d`; a singleton is available above `3d`"; "only a phase `r` with `r = -6i` or `r = 2 - 6i` for some island `i` can strike an island at all". Used to make the candidate list complete; stops there.
- 3.g5 (L141-145, L597-602) "A cover ... forces `q^2 = r_j (mod g_j)` for each `j`. Each such congruence has exactly two solutions `q` mod `g_j` ..., so the cover is realised by exactly `2^K` residue classes of `q` modulo `P = prod g_j` - no island counting anywhere." Proved (N-C6).
- 3.g6 (L146-151, L628-638) "Because `q^2` is determined modulo `P` and lies in `[0, q^2]`, if `P > q^2` the cover determines `q^2` as an integer: at most one `q` in the whole range realises a given (cover, phase) pair."
- 3.g7 (L79-83, L347-354) "the family's ... two classes `+-v_g` have a free separation `2 v_g`; here the separation `d_g = 2 x 6^{-1}` is fixed by arithmetic and only the phase is free".
- 3.g8 (L479-484) "The reason is not the arc but the gears the bar removes. At `B = 7` the adversary may start at gear 11; at `B = 11` it must start at 13; at `B = 13` at 17."
- 3.g9 (L556-559) "The events `q^2 = r (mod g)` are independent across `g` by CRT, but a single gear's condition at two different islands is the SAME event (one phase strikes two classes), so the island events are not independent even for one gear".
- 3.g10 (L563-566) "When `P > X` a residue class modulo `P` contains 0 or 1 integers below `X`, and density says nothing about which."
- 3.g11 (L653-657) "at a real `q` the phases of 11, 13, 17, 19, 23, 29, 31 are fixed by `q^2` modulo their product, 955,049,953, so if a failure forced those seven gears near their best joint coverage, the failure condition would be a condition on `q` modulo `9.55 x 10^8` - finite, `q`-free, exhaustively checkable, and containing no density."
- 3.g12 (L677-682) "The adversary chooses phases freely; the machine has one phase vector, and its covers are not free choices but consequences of `q^2`."

## The owner's words

No direct quotation of the human appears. Items attributed to "the brief":

## Open leads

- 3.f1 (L676-682, L861-865) "The lowest-order interaction open, named for the next child: bound the number of covers the REAL machine can produce ...
- 3.f2 (L669) "the CRT lift is not a square | open".
- 3.f3 (L667) "`K(d)` grows, and how fast | measured ...; no lower bound proved for any `d` not computed".
- 3.f4 (L171, L290-292) Point values `K(2240)`, `K(4480)` "not settled"; "A 3-hour exact ILP at `d = 2,240` was still running when this document was closed"; its outcome is not recorded here.
- 3.f5 (L268-269) "The ILP closes at `d = 1,330` and stops closing at `d = 1,400` (incumbent 23, dual bound 21 after 900 s) and `d = 1,470` (24 against 20)."
- 3.f7 (L450-451) `B = 13` failures not attempted.
- 3.f8 (L449-450) Of the 175 `B = 11` failures "the 168 with `d <= 3200` are taken apart"; the remaining seven are not.
- 3.f9 (L402, L177) Optimal gear sets at `d = 140` "`>= 40` (cap)" and at `d = 560` "`>= 12`": enumeration capped.
Four places, all of them live": dependence between the gears; the number of covering classes; the "+1 per class" problem; the sum over covers.
- 3.f11 (L549-552) The 14x under-prediction is assigned to "the positive correlation between neighbouring islands"; nothing later measures it.
- 3.f12 (L360-366, L409) N-C3's compulsory gears: used only for the lever of 7.1-7.2; no explanation or proof of the compulsion is attempted after the lever is closed.
- 3.f13 (L185 against L748-762) The scorecard says "eleven, listed in section 9"; the section 9 table has thirteen rows.
