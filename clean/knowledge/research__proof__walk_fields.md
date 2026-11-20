# research/proof/walk_fields.md

## Objects

- [5.a.1] The walk's landing: "One flip from home about the axis k M, M = 6: landing (12k - 1, 12k + 1), the column 2k" (L11).
- [5.a.2] Landing zone: "The landing zone of machine q is the run of k with q < 12k - 1 and 12k + 1 <= q^2 (78 columns at 31, 842 at 101, 13,367 at 401)" (L11-13).
- [5.a.3] The rule: "The rule takes the first k of the zone whose landing no gear up to q strikes" (L13-14).
- [5.a.4] The m-line: the line of k on which "every gear h >= 5 has its two teeth (12 is invertible mod h)" (L30-31).
- [5.a.5] Zone start and L(q): "the zone start k_0 = the first k with 12k - 1 > q"; "Let L(q) be the painted run at the zone start (the k the rule steps past)" (L47-50).
- [5.a.6] Mirror-carried gears (S): table row "their rows are removed from the zone | passage by mirror, exact, capped by the primorial below q^2/2" (L77).
- [5.a.7] Zone-start field: "Origin q, columns the numbers q + d, row h painted where h divides q + d (one class of d per row, d = -q mod h: the top gear fixes every row's phase, as the square fixed it at the square origin)" (L83-85).
- [5.a.8] Sub-machine: "the sub-machine B(q) = the gears up to sqrt(2q)" (L119).
- [5.a.9] Sub-machine record: "R_B, the m-line record of the sub-machine (its longest painted run over a full period)" (L121); "opens = the CRT survivors, prod (h - 2) per period; the record = the largest gap between consecutive opens" (L125-126).
- [5.a.10] Record field: "The wheel of the gears 5..y on the m-line at its worst phase, the longest painted run R_y, drawn as rows (gears) against the columns of the run" (L171-173).
- [5.a.11] Double teeth: "every row paints in 'double teeth': two columns close together, once per period h" (L189-190).

## Laws, each with its status

- [5.b.1] multiples of h: "row h paints k = -+12^-1 (mod h), two teeth per period h; on the zone the painted share is 2/h to the third decimal at every machine"; "row h leaves h - 2 of every h consecutive k, and never paints two adjacent k unless h = 5 (teeth 2, 3 mod 5)" (L18-22). Status "exact" (L72).
- [5.b.2] squares: "12k + 1 = g^2 (the left member 12k - 1 is never a square); one k per gear g, and each lies in the row of its g. Contained in the multiples field" (L23-24). Status "exact" (L73).
- [5.b.3] higher:h: "contained in row h; the union over h is exactly the painted set ... they add no paint" (L25-27). Status "exact" (L74).
- [5.b.4] products:j: "the union is exactly the painted set (31: j = 2: 57, 3: 10, 4: 2; 401: 9125, 5355, 1490, 215, 28). No paint of its own" (L28-29). Status "exact" (L75).
- [5.b.5] blind gears: "none ... Every gear of the machine acts on the zone" (L30-32). Status "exact" (L76).
- [5.b.6] Joint fact "(exact, not statistical)": "in every full period of P consecutive k there are exactly prod (h - 2) unpainted k" (L40-41). Zone against the period share: "14 against 14.5 (31), 100 against 94.8 (101), 906 against 913.2 (401)" (L42-43); status "measured" (L78).
- [5.b.7] What stops the walk: "It is stopped only if every k from k_0 to the zone's end is painted: a painted run anchored at the zone start spanning the whole zone. Nothing else can stop it" (L48-49).
- [5.b.8] L(q) on machines 11 to 20000: "mean 8.7, median 6, largest 55 (q = 13007, zone length 14,097,420); the first column above q already lands at 208 machines" (L50-52). Status "measured to 20000" (L79).
- [5.b.9] "L(q) is the distance from q to the first twin above q with midpoint a multiple of 12, in columns of the m-line" (L57-58).
- [5.b.10] "The walk lands for machine q iff L(q) is below the zone length (q^2 - q)/12 ... Kernel: MirrorWalk.walk_lands_of_record already gives the landing from any anchored stretch (take x = k_0); the sharpened hypothesis is the run at k_0 alone" (L62-66).
- [5.b.11] Zone-start exact facts: "only the gears h <= (q + d)/5 can reach offset d. Gears above 2q/5 paint nothing below 2q" (L89-91); "as long as the run at the zone start stays below q offsets, it is painted by the gears up to sqrt(2q) as smallest factors" (L92-95).
- [5.b.12] "Machines 11 to 20000: the run at the zone start spans at most 0.36 q (q = 431) for every q >= 29, and every painted member's smallest gear is at most 0.78 sqrt(2q); the five machines 11 to 23 are the exceptions" (L96-99). MEASURED.
- [5.b.13] "Exact chain": "below 2q, painted by the machine = painted by the sub-machine B(q) ... L(q) <= R_B ... whenever R_B < q/12. More generally, with B the gears up to sqrt(q + l): if R_B < l/12 the run cannot reach l" (L117-123).
- [5.b.14] Sub-machine records "exact over full periods": R_y = 2, 4, 7, 9, 17, 19, 34, 43 at y = 5..29, with R_y / (y^2/24) = 1.92 .. 1.23 (L128-137).
- [5.b.15] "L(q) <= R_{B(q)} at 73 of the 77 machines with sqrt(2q) <= 29 (the four misses are q = 11 .. 23, where the run overshoots 2q)" (L140-141).
- [5.b.16] Phase -q against all phases, primes q to 200,000: y = 13: mean run 1.94 / 2.09, max 9 / 9; y = 17: 2.32 / 2.50, max 17 / 14; y = 19: 2.70 / 2.89, max 19 / 19 (L154-158). MEASURED.
- [5.b.17] Record-field table: R_y, period, record runs in a period (2, 4, 12, 4, 68, 2), first run, single-painter columns, paint per column 1.00 to 1.38, y = 7..23 (L175-182).
- [5.b.18] Tooth separations: "5 at 2, 3 (adjacent); 7 at 3, 4 (adjacent); 11 at 1, 10 (distance 2 across the period); 13 at 1, 12 (distance 2); 17 at 7, 10 (3); 19 at 8, 11 (3); 23 at 2, 21 (4)" (L186-189).
- [5.b.19] "The record runs come in mirror pairs about half the period (the wheel is symmetric about every multiple of every gear): y = 23 has exactly two ... None of the runs from y = 7 up is its own mirror image" (L196-199).

## Regularities whose mechanism is open

- [5.c.1] The zone holds the period share: "14 against 14.5 (31), 100 against 94.8 (101), 906 against 913.2 (401)" (L42-43); "the zone holds the period share to within a few percent | measured" (L78).
- [5.c.2] "L(q) tracks the twin-gap scale near q (ln^2 q / 12: 1.8, 4.0, 7.1, 8.2 at q = 101, 1009, 10007, 19997 against L = 0, 0, 4, 12)" (L52-53).
- [5.c.3] "the run at the zone start spans at most 0.36 q (q = 431) for every q >= 29, and every painted member's smallest gear is at most 0.78 sqrt(2q)" (L96-97); five exceptions q = 11..23.
- [5.c.4] "R_y grows like y^2 (between y^2/20 and y^2/12 here), the same growth as the certified records F(q) of the full machine (6F/q^2 between 0.28 and 0.42)" (L139-140).
- [5.c.5] "L(q) is far below R_B at every one (at q = 419: L = 0, R = 34)" (L142).
- [5.c.6] "A record run is a tiling by double teeth with little overlap: single-painter columns 68 to 100 percent, total paint 1.00 to 1.38 per column" (L191-192).
- [5.c.7] "The centre of the record run sits at a fixed class for the smallest gears (5 at 0 or 2.5, 7 at 0, 2.5, 3 or 4)" (L200-201).
- [5.c.8] "None of the runs from y = 7 up is its own mirror image" (L198-199); record runs per period 2, 4, 12, 4, 68, 2 (L177-182).

## Construction arguments

- [5.g.1] One row (L20-22): "row h alone can force at most two consecutive skips per period... exactly, row h leaves h - 2 of every h consecutive k, and never paints two adjacent k unless h = 5 (teeth 2, 3 mod 5)." Completed for one row.
- [5.g.2] Which fields act (L34-36): "the only fields that act on the landing zone are the multiples rows, one per gear ... A step of the walk passes through exactly the rows whose teeth fall on the k it steps over." Completed.
- [5.g.3] Joint period (L40-42): "The rows are independent modulo the product P of the gears: in every full period of P consecutive k there are exactly prod (h - 2) unpainted k."
- [5.g.4] What can stop the walk (L47-49): "It is stopped only if every k from k_0 to the zone's end is painted: a painted run anchored at the zone start spanning the whole zone. Nothing else can stop it."
- [5.g.5] Just above q (L55-58, L89-95): "every number in (q, 2q) is prime or has a factor below q, so the run at the zone start is decided by the primes just above q"; "The machine of size sqrt(2q) lays the paint at the start of the zone of the machine of size q."
- [5.g.6] Sub-machine chain (L117-123): "below 2q, painted by the machine = painted by the sub-machine B(q) ... L(q) <= R_B ... whenever R_B < q/12."
- [5.g.7] Paint budget of a record run (L204-210): "In a run of R columns each gear h places about 2R/h teeth, so the paint available is about 2R (sum of 1/h over the gears) + 2 pi(y) ... each gear contributes its double tooth about once, and the run length is of the order of the number of teeth the machine can bring to one place".
- [5.g.8] Mirror pairs of record runs (L196-197): "the wheel is symmetric about every multiple of every gear". No continuation.
---

## The owner's words

Identify which fields each step of the walk passes through, and for each field prove why it steers toward the landing zone."
- [5.d.2] L81: heading "The paint just above q (owner: let's do that; 2026-09-13)".
- [5.d.3] L113: heading "The sub-machine's wheel at phase -q (owner: go; 2026-09-13)".
- [5.d.4] L169: heading "The record as a field (owner: go the field; 2026-09-13)".

## Open leads

- [5.f.1] L65-66: "the sharpened hypothesis is the run at k_0 alone" - the kernel name given (MirrorWalk.walk_lands_of_record) is for the anchored-stretch form; no kernel entry is named for the sharpened hypothesis.
- [5.f.2] L77: the "mirror-carried gears (S)" row of the table ("passage by mirror, exact, capped by the primorial below q^2/2") has no section in this document.
- [5.f.3] L107-108: "the open statement, read at the zone start: the gears up to sqrt(2q), phased by q, cannot paint every aligned column from q up to q^2."
- [5.f.5] L200-202: "the run is placed where the double teeth of 5 and 7 interleave with no slack, and the larger gears fill the remaining columns one double tooth each." Read off the field; nothing later uses it.
