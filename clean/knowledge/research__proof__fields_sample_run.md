# research/proof/fields_sample_run.md

## Objects

- [2.a.1] New row and old rows of a layer: "Between consecutive prime squares g^2 and g'^2 the gear rows that can strike are the gears up to g. The rows of the gears below g are already running; the only NEW row is g, whose field `higher:g` enters at g^2 (its square)" (L10-12).
- [2.a.2] Old-open column: "A column (n, n+2) in the layer is open to the old rows iff no gear below g divides n or n+2" (L12-13).
- [2.a.3] Toll of the new row: "The new row takes, among those old-open columns, exactly the ones where g divides a member; that strike is g m with m a survivor of the gears below g in [g, g'^2 / g]" (L13-15); "twins in (g^2, g'^2) = old-open columns - toll of the new row, toll <= #survivors m in [g, g'^2/g]" (L18).
- [2.a.4] Flank pair: "for each column k, the row of the smallest gear striking column k-1 and column k+1" (L61-62).
- [2.a.5] Layer: "A layer is window(g') minus window(g) = (g^2, g'^2] for consecutive primes g, g': the numbers the next machine's window adds" (L91-92).
- [2.a.6] Layer grid: "rows the old gears and row g, columns the natural numbers of the layer, x where the gear divides a twin-slot member, - where it divides an even or 3-multiple, T twin members, p single primes" (L93-94).
- [2.a.7] Closing row: "the smallest old gear on a struck member" (L124).

## Laws, each with its status

- [2.b.1] "twins in (g^2, g'^2) = old-open columns - toll of the new row, toll <= #survivors m in [g, g'^2/g]" (L18). MEASURED: "layers.py, 166 layers, g from 5 to 997; the assertion 'every old-open column not in the toll is a twin' checked at every layer" (L20-21).
- [2.b.2] Toll statistics over the 166 layers: "toll share of the old-open columns mean 0.015, maximum 1/3 (at 5 -> 7); toll zero in 118 layers; toll never reaches its bound; twins per layer minimum 2, median 41; old-open share of the layer's columns mean 0.076" (L38-40). MEASURED.
- [2.b.3] Flank pairs: "The twins' flank pattern is the wheel's open-column pattern to three decimals" (L77). MEASURED on "numbers 1000 .. 201000, 33,334 columns, 2,129 twins; the wheel prediction over a full period of the gears 5 .. 23" (L66-67).
- [2.b.4] "Row g in its own layer: its strikes on twin-slot members are g p for p the primes in (g, g'^2 / g], nothing else (5: 35; 7: 77, 91, 119; 13: 221, 247; 31: 1147, 1271, 1333; 61: 4087, 4331, 4453; every layer to 3000). Closed form, located." (L108-110). Read off 428 layers, g from 5 to 2999 (L106).
- [2.b.5] "Row h < g in the layer: h times the survivors of the gears below h in (g^2/h, g'^2/h), the nesting D3 read in the layer; for h > g^(2/3) that stretch lies below h^2, so row h's strikes are h p with p prime in (g^2/h, g'^2/h)" (L111-113).
- [2.b.6] "First twin after g^2: offset (left member - g^2) at most 3.05 g (g = 19: 58; g = 53: 160), within g of g^2 in 415 of 428 layers, within 2 g in 426, mean 0.20 g" (L114-115). MEASURED, 428 layers.
- [2.b.7] "Last twin before g'^2: at most 938 below it (g = 2203)" (L118). MEASURED.
- [2.b.8] "Closing row ...: 5 closes 0.250, 7 0.143, 11 0.078, 13 0.060 of the struck members; the wheel's shares" (L124-125). MEASURED.
- [2.b.9] "every old row's strikes are known progressions in offset (phase (-g^2) 6^-1 and (2 - g^2) 6^-1 mod h)" (L131-132).

## Regularities whose mechanism is open

- [2.c.1] "toll zero in 118 layers; toll never reaches its bound" (L39), 166 layers. mechanism: open for the bound never being reached.
- [2.c.2] "twins per layer minimum 2" (L39), 166 layers, g from 5 to 997.

## Construction arguments

- [2.g.1] L10-18: "the only NEW row is g, whose field `higher:g` enters at g^2 ... The new row takes, among those old-open columns, exactly the ones where g divides a member ... Every other old-open column of the layer is a twin (a number below g'^2 with no factor up to g is prime)."
- [2.g.2] L108-110: "Row g in its own layer: its strikes on twin-slot members are g p for p the primes in (g, g'^2 / g], nothing else". Completed ("Closed form, located").
- [2.g.3] L111-113: "for h > g^(2/3) that stretch lies below h^2, so row h's strikes are h p with p prime in (g^2/h, g'^2/h)".
- [2.g.4] L119: "a column mirrors to a column only about a multiple of 6 (the fold has parity)".
- [2.g.5] L127-131: "the layer's composites are fully located in closed form (row g by the next primes, row h by D3)".

## The owner's words

- [2.d.1] L4-6: "The owner's request: pick one or two items closed as 'a count, not a location', 'just CRT' or 'no pattern' and see whether the construction gives a lead."
- [2.d.2] L85-87 (the owner's prediction as reported): "The construction did what the owner said it would: it split a count into a located part and a periodic part, and it showed at once when a candidate is only the wheel."
- [2.d.3] L89: owner: "try that next", 2026-09-12.

## Open leads

- [2.f.1] L47-49: "Step 8 (the section form) needs the same for the section's first layer only, since a twin in (p^2, p'^2) is in the section [p^2, P^2) with P the first prime at or above p^2." Nothing later in the document uses it.
- [2.f.2] L54-57: "the lead is the object to work on next in the construction: the old wheel's open columns between g^2 and g'^2 as offsets from g^2, by row (which gear closes each column of the layer, from which origin), against the caustic law of part Q." The continuation (L89-125) does the grids by row; the comparison "against the caustic law of part Q" is not reported.
- [2.f.3] L130-132: "OPEN stays on the node, with the lead narrowed: the only unlocated quantity in a layer is how many columns the old rows leave open, and every old row's strikes are known progressions in offset (phase (-g^2) 6^-1 and (2 - g^2) 6^-1 mod h)." The document ends here.
