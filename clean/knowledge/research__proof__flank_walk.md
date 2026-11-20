# research/proof/flank_walk.md

## Objects

1. **Machine, period, next prime** (L22-23): "Machine `M = {5..q}`, gears the primes `5 <= g <= q`, `u_g = 6^{-1} mod g`, teeth `+-u_g`. Period `P = prod_{g <= q} g`. `q'` = the next prime after `q`."
2. **Short arc and long arc** (L23-25): "`d_g = 2 u_g mod g`; `a_g = min(d_g, g - d_g)` is the gear's **short arc** and `g - a_g` its **long arc** (`3 a_g = g -+ 1`; kill-spacing law)."
3. **Opening** (L27): "a column no gear of `M` strikes."
4. **Junction** (L28-29): "an opening `x` of `M` that is also a **tooth of `q'`**: `x = +u_{q'}` or `x = -u_{q'} (mod q')`. Both teeth are used throughout."
5. **Flanks, span, two-sided stretch** (L30-33): "`L^+(x)` = (next opening of `M` above `x`) `- x` and `L^-(x)` = `x -` (previous opening of `M` below `x`). They are the two consecutive gaps of `M` at `x`; `S = L^- + L^+` is the **span** and the two-sided stretch is the blocked run `(x - L^-, x + L^+)` minus the single opening at `x`."
6. **Buckets** (L34-36): "The **forward bucket** `b_g^+(x)` = distance from `x` to gear `g`'s next tooth above `x`; the **backward bucket** `b_g^-(x)` = distance to its previous tooth below. Both are `>= 1` because `x` is open."
7. **Strike table, smallest-striker word, depth profile** (L37-39).
8. **The pair statement in this language** (L41-42): "`S <= F(M) + q'` at every junction".
9. **The flank brick** (L4-10): "`F = flank + letters + flank` with only the two flanks free"; "a flank is a walk - from a junction column `x`, walk in the old machine `M = {5..q}` to the next old opening, backward (length `L^-`) and forward (length `L^+`)."
10. **The both-sides bar** (L200-202): "a gear can act on both flanks only if `a_g <= S - 2`, i.e. `g <= 3(S-2) + 1`."
11. **The umbrella bar** (L204-206): "`g - a_g >= S + 2` for every gear that misses the stretch."
12. **The anchor coupling** (L212-214): "Openings sit in three classes mod 5 (`{0, 2, 3}`; the teeth are `+-1`). Since `x`, `x + L^+` and `x - L^-` are all openings, the pair `(L^-, L^+)` is coupled mod 5".
13. **The three bands** (L241-247): I `g - a_g < S + 2` "must strike"; II `a_g <= S <= g - a_g - 2` "may strike, at most once per side"; III `a_g > S` "at most one strike in the whole stretch".
14. **Shared gears** (L231): "gears striking both flanks".
15. **Layer nest, `k_g`** (L335-336): "`k_g` = pieces of the flank at layer `g`"; "closed by", "pieces joined".
16. **The L4 certificate and its loss** (L428-430, L440): "Re-phasing one gear `q0` so that a tooth lands on `x` turns `M` into a translate of itself, so the blocked run through `x` in the re-phased machine is a genuine gap of `M`"; "loss `= S - cert`".
17. **The window and its two junctions** (L176, L396-398): columns `q//6 + 1 .. (q'^2-1)/6`; the bottom junction "the column of `q'` (present iff `q'` is a member of a twin pair)" and the top junction "the column of `q'^2` (present iff `q'^2 - 2` is prime, which is W.a's SQUARE GATE)".
18. **`d_0` and the wrap pair** (L182, L325): `d_0` = 3, 3, 5, 5, 5; "the twin-Bertrand instance of the pair statement, which sits at `x = 0` with flanks `(d_0, d_0)` and correlation `+1`".
19. **`G_miss(x)`** (L502-503): "the smallest gear that strikes no column of the two-sided stretch at `x`."
20. **(PS-walk) and (H)** (L488-489, L507): "For every machine `M` and every opening `x`, the two-sided walk from `x` has `L^-(x) + L^+(x) <= F(M) + q'`"; "at every opening `x`, `(2/3) G_miss(x) <= F(M) + q'`".

## Laws, each with its status

1. **The arc identity** (L188-196, L530-531): "`b_g^+(x) + b_g^-(x) in {a_g, g - a_g}` for every gear g and every opening x". Status: "CONFIRMED and proved in one line" (L140); "0 exceptions in 10,341,945 (opening, gear) pairs"; "Tool: L6 + kill-spacing".
2. **The both-sides bar** (L200-203, L532-533): `a_g <= S - 2`. Status: "Proved from 1"; "0 exceptions in 4,048,942 junction-gear cells".
3. **The umbrella bar** (L204-207, L534-536): `g - a_g >= S + 2` for a missing gear; equivalently `S <= min_{g misses} (g - a_g) - 2` (L381-382). Status: "Proved from 1; the umbrella fact"; "0 exceptions; attained with slack exactly 2 at every machine and every window rung".
4. **Band I strikes** (L245-249, L537-538): "band I's 1.0000 is proved, not measured"; "100.00% of 2,281,412 cells at m23 and of every one of the 18 deep window rungs".
5. **Opposite teeth at a shared gear** (L237-239): "For a shared gear the two nearest strikes are always on **opposite** teeth (that is what `b^+ + b^- =` an arc says); the arc used is the short one at 691,957 of 1,332,987 shared cells at m23 (51.9%)." (The scorecard at L142 writes "short arc 52.0%, long arc 48.0% at m23".)
6. **The anchor coupling of the pair** (table L216-222, L539-542): "`L^+ = 1 (mod 5)` forces `L^- = 0, 2, 4 (mod 5)`; `L^+ = 4` forces `L^- = 0, 1, 3`; `L^+ = 2` forbids `L^- = 4`; `L^+ = 3` forbids `L^- = 1`; `L^+ = 0` free. 0 exceptions in 8,354,745 period openings and 462,727 window openings. With gear 7: 931 of 1,225 pair classes mod 35 admissible, 0 exceptions." Status: "a corollary of the anchor's three open classes, order 0" (L229).
7. **Exchangeability** (L301-303, L543-545): "`(L^-, L^+)(-x) = (L^+, L^-)(x)` and junctions map to junctions. 0 exceptions in 235,470 junctions".
8. **The junction theorem** (L312-315, L546-548): "Over the period of `M + q'` the multiset of flank pairs `(L^-, L^+)` at junctions is exactly the multiset over all openings of `M`, each with multiplicity 2. In particular `max_{junctions} (L^- + L^+) = F_2(M)` exactly". Status: proved (CRT, L307-310); measured in one `M`-period "`|mean difference|` at most 0.49 s.e. at m11..m23, no consistent sign".
9. **Column 0** (L324-328): "`q'` never strikes column 0"; the wrap pair `(d_0, d_0)` "is realised at 0, 1, 62, 959 and 15,107 junctions of m11..m23".
10. **The window's two junctions** (L396-399, L549-550): "0 mismatches over 152 rungs; 28 bottom junctions, 42 top junctions, 70 in all, and 0 of any other kind."
11. **The top junction is the square walk** (L403-408, L551-552): "Flanks at the `q'^2` column under `{5..q}` equal the two-sided walk from `q'^2` under `{5..q'}`. 0 mismatches of 42." Reason given: N-W5.
12. **The bottom junction carries `d_0`** (L409-413, L553): "`L^- = u_{q'} = round(q'/6)` at all 28 occurrences".
13. **The pair statement at junctions** (table L256-262, L554-556): "0 violations at 583,881 period junctions (slack 9, 12, 12, 17, 26) and at 70 window junctions; and over all window openings `max S <= F_W + q'` at 152 of 152 rungs" (window slack "min 54, median 446, max 928", L416). Status: measured.
14. **Maximum span over junctions in one period** (L145, L264-266): "equals `F_2(M)` at m11, m13, m17, m19 and is `F_2 - 2` at m23". Status: measured.
15. **The L4 certificate** (table L432-438, L557-558): "Loss `<= q'` at every junction with `S >= F - 4`: 0 exceptions in 1,034 cells"; max loss 4, 6, 12, 13, 18 against `q'` = 13, 17, 19, 23, 29. Status: measured. As written, the certifying gear at the worst cell is "11, 5, 13, 17, 17 - the top gear at none of the five" (L441) and in the scorecard "not the top gear at 4 of the 5 worst cells" (L153).
16. **Band II and band III rates** (L246-252): band II 0.7273, 0.7312, 0.7562, 0.7646, 0.7791 at m11..m23; in the window "constant at 0.796 +- 0.004 across a factor of 17 in `q`"; band III in the window "0.3588 falling to 0.1843". Status: measured.
17. **Junction strike census at m23** (L231-236): shared gears mean 2.431 (max 7); "96,607 of 548,411 junctions (17.6%) have **no** gear acting on both sides, and 282,098 (51.4%) have every gear striking"; mean depth "12-22% deeper than the machine average".
18. **The correlations** (table L285-291; L419-422): junction `r` = -0.3190, -0.0754, -0.0516, -0.0399, -0.0438; all openings -0.1177, -0.0622, -0.0398, -0.0421, -0.0453; within `x mod 35` -0.0714, -0.1180, -0.1105, -0.1025, -0.0892; window raw +0.0479 over 462,727 openings, detrended -0.0233. Status: measured.
19. **The ends of the maxima** (L280-281): "At all five maxima the outermost blocked column of each flank is held by a gear at or below 13." Status: measured (5 of 5).
20. **The flank recursion** (L349): "20 of 20 flanks in the top ten are themselves fusions, closed by 17, 19 or 23, joining 2 or 3 pieces". Shared gears at the top ten: "six or seven of the seven gears strike both flanks; the largest shared gear is 23 at nine of the ten" (L356-357). Status: measured at m23.
22. **Recomputed ladder** (L181-182): "`F(M)` = 7, 11, 18, 25, 34 and `F_2(M)` = 11, 16, 25, 31, 39 at m11..m23".

## Regularities whose mechanism is open

1. Band II's participation rate "constant at 0.796 +- 0.004 across a factor of 17 in `q`" (L250-252, L462-463, L573). mechanism: open.
2. The anti-correlation of the two flanks: "conditioning on `x mod 5` leaves it unchanged, and conditioning on `x mod 35` **doubles** it" (L295-297); "the anti-correlation is neither" L6's nor the anchor's (L626-627). mechanism: open.
3. The pair statement `S <= F(M) + q'`: 0 violations at 583,881 period junctions and 152 of 152 window rungs (L554-556). Open.
4. The L4 certificate loss `<= q'`: 0 exceptions in 1,034 cells, with "`max loss / q'` runs 0.31, 0.35, 0.63, 0.57, 0.62 ... its margin is not shrinking" (L442-443). Open.
5. "At all five maxima the outermost blocked column of each flank is held by a gear at or below 13." (L280-281). Recorded as "the same signature R3.h found"; mechanism: open.
6. 20 of 20 top-ten flanks at m23 are 2- or 3-piece fusions closed by 17, 19 or 23 (L349). mechanism: open.
7. The maximum span over junctions inside a single period of `M` equals `F_2(M)` at four of five machines (L265-266). (The junction theorem gives equality over the period of `M + q'`; the single-period fact is measured.)
8. The short arc is used at 51.9% of shared cells at m23 (L238-239). mechanism: open.

## Construction arguments

1. **The arc identity** (L188-192): "The tooth of `g` immediately above `x` and the tooth immediately below are *adjacent* teeth of `g`, so their separation is one of `g`'s two arcs, and that separation is `b_g^+ + b_g^-`."
2. **The both-sides bar** (L200-202): "If `g` strikes a column of the forward flank and a column of the backward flank then `b_g^+ <= L^+ - 1` and `b_g^- <= L^- - 1`, so `a_g <= b_g^+ + b_g^- <= S - 2`". Did not stop (proved).
3. **The umbrella bar** (L204-206): "If `g` strikes nothing in the two-sided stretch then `b_g^+ >= L^+ + 1` and `b_g^- >= L^- + 1`, so the arc containing `x` is `>= S + 2`, and since the short arc is the smaller one, `g - a_g >= S + 2`".
4. **The anchor coupling** (L212-214): "Since `x`, `x + L^+` and `x - L^-` are all openings, the pair `(L^-, L^+)` is coupled mod 5".
5. **The junction theorem** (L307-315): "The first condition lives modulo `P = prod_{g <= q} g`; the second modulo `q'`, which is coprime to `P`. Over one period of `M + q'` (length `P q'`) every opening class mod `P` occurs `q'` times, of which exactly two are teeth of `q'`. Therefore ..."
6. **Neighbour-of-hit cannot act on the old walks** (L320-322): "the neighbour-of-hit law, which governs `x +- 1` relative to a `q'`-hit, acts on the machine `M + q'`, not on `M`: it changes which columns are open *after* `q'` is added and cannot change the old walks at all."
7. **Column 0 is never a junction** (L324-331): "`q'` never strikes column 0 (the shield: `q'` divides the midpoint `6*0`) ... It recurs verbatim: the CRT translate `x = 0 (mod P)`, `x = +-u_{q'} (mod q')` is a junction with the same flanks ... The **only** difference at column 0 is that `q'` is at zero phase there too, which is a codimension-one extra condition on a point that already has every gear of `M` at zero phase".
8. **Exchangeability** (L301-303): "`x -> -x` maps openings to openings and junctions to junctions (`+-u_{q'}` swap), and swaps the flanks ... So the pair distribution is exactly symmetric and any asymmetry in a measurement is sampling."
9. **Sharing is forced from below and permitted from above** (L358-361): "The sharing is forced from below by the umbrella bar (band I must strike, and a band-I gear whose one arc is shorter than each flank strikes both) and permitted from above by the both-sides bar (`a_g <= S - 2`); between the bars, band II shares at a rate that is constant in `q`."
10. **The window has at most two junctions** (L392-394): "Inside the window both members of an opening are prime, so a member divisible by `q'` must **be** `q'` or `q'^2` (a larger multiple of `q'` has a cofactor `>= q'`, putting it above the window)." Did not stop.
11. **The top junction is the walk from a square** (L403-406): "The reason is N-W5: `q'` strikes no other column within its arc, so adding it changes no opening of the stretch." Did not stop.
12. **The bottom junction's backward flank is `d_0`** (L409-412): "the previous opening of `M` is column 0 itself, because every column strictly between 0 and the first prime above `q` has a member with a factor `<= q`."
13. **The re-phasing certificate** (L428-430): "Re-phasing one gear `q0` so that a tooth lands on `x` turns `M` into a translate of itself, so the blocked run through `x` in the re-phased machine is a genuine gap of `M`."
14. **Why no bucket statistic bounds the walk** (L463-468): "the two-sided stretch is covered by a bottom that is forced, a top that is nearly inert, and a middle whose participation rate is constant - and the length is decided in the middle. That is why no bucket statistic bounds the walk: the bucket vector is the state of the bottom (gear 5 or 7 is the nearest tooth most of the time), while the length is decided by which of the band-II and band-III gears happen to align, and the number of them needed grows with the machine". Stops there.
15. **From the umbrella bound to (H)** (L502-510): "The umbrella bound is exact and tight: `S(x) <= (G_miss - a_{G_miss}) - 2 ~ (2/3) G_miss`. The record's own `F(M)` obeys the same bound with its own missing gear. So PS-walk would follow from (H)".
16. **The flank recursion** (L349-354, L477-482): "*a flank of a record of `M + q'` is itself a record-shaped object of `M`, made at ITS top layers*, and `F = flank + letters + flank` recurses one level down"; "the recursion bottoms out only at the gears 5 and 7 that end every long walk".
17. **The column-0 configuration** (L517-519): "At `x = 0` every gear of `M` is at zero phase: `b_g^+ = b_g^- = u_g` for all `g`, the flanks are `(d_0, d_0)`, and the mirror makes the correlation `+1`."
18. **The window correlation's sign** (L419-422): "The cause is the twin-density trend across the window (gaps near `q'^2` are longer than gaps near `q`), and it is not a property of the pattern".

## The owner's words

1. L6-10: "The observation that spawned this branch is the owner's reading of that answer, recorded as W5 in `research/proof/the_wall.md`: bricks and mortar are proved objects (merge law, chain law, kill-spacing, the bare-word cap); **the one unfitted brick is the flank**, and a flank is a walk - from a junction column `x`, walk in the old machine `M = {5..q}` to the next old opening, backward (length `L^-`) and forward (length `L^+`)."

## Open leads

1. **(H)**: "at every opening `x`, `(2/3) G_miss(x) <= F(M) + q'`" (L507); "Everything below (H) is proved" (L509-510). Open; nothing later in the document attacks it.
3. Band II's constant rate 0.796 (L250-252): mechanism: open, not followed further.
4. The source of the flank anti-correlation: "The suppression is not a residue artefact - the residue structure was partly *masking* it." (L297). Not followed further.
5. The L4 certificate's margin: "the certificate's loss is a statement about where one gear's sole columns sit, and its margin ... is not shrinking with the machine." (L525-526). Not followed further.
6. The flank recursion: "`F = flank + letters + flank` recurses one level down" (L352); "the recursion bottoms out only at the gears 5 and 7 that end every long walk" (L480-481). No statement or bound is drawn from the recursion. The layer-nest table shows four of the ten junctions (L340-347).
7. The window's junction classification "links R3.h, W.a/W.t and node 1e into one object" (L585-586); "this branch supplies its second side" (L407-408). No further use here.
8. The bottom junction: "the twin-Bertrand quantity is literally one of the two flanks of the window's own bottom junction" (L521-522). Not followed further.
9. The ends of the maxima held by a gear at or below 13 (L280-281). Not followed further.
