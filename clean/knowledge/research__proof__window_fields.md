# research/proof/window_fields.md

## Objects

- [6.a.1] "machine q, gears the primes up to q, window (q, q^2], cycle q# (the product of the primes up to q), cycle c = the window shifted by (c - 1) q#" (L11-12).
- [6.a.2] "layer = window(q) minus window(p) = (p^2, q^2]" (L12-13).
- [6.a.3] "mirror of n = q# - n" (L13); "Mirror about q#/2: the column (n, n+2) goes to (q# - n - 2, q# - n)" (L100).
- [6.a.4] "A kill = a composite twin-slot member (n = 1 or 5 mod 6)" (L13-14).
- [6.a.5] "Fields as in the explorer: multiples, squares, products:j, higher:g (kills whose smallest gear is g), higher1:g (g once), lower:g (largest gear g), lower1:g" (L14-15).
- [6.a.6] Openings and eaters: "the machine's open columns, which in cycle 1 are exactly the window's twins" (L30-31); "the eaters are the smallest gear of the member that fell" (L37-38).
- [6.a.7] Order and order ceiling: "Order j = the number of prime factors with multiplicity"; "j_max(window of q) = floor(log_5 q^2) = floor(2 log_5 q)" (L151-155).

## Laws, each with its status

- [6.b.1] Cycle 1: "every kill has a gear factor at most q, so the killing fields are exactly higher:g for g = 5 .. q (each one kills, since g^2 is in the window), higher1:g for g < q, squares of the gears 5 .. q, products:j for j up to log_5 (q^2), and lower:g for the largest factors that occur (g up to q^2 / 5). No higher:g with g > q, no square of a gear above q, and no product count beyond log_5 (q^2) can kill in cycle 1, at any size" (L23-27). Stated exact.
- [6.b.2] Cycles 2 and on: "the machine's rows repeat exactly ... Each of them is, in cycle c, a twin again or a kill of one field higher:g with g > q, and no other field can touch it" (L29-32).
- [6.b.3] Openings across cycles, machines 5 to 31, 12 cycles: table of twins-again counts and eaters (L40-50). MEASURED.
- [6.b.4] "the first eater is always the next prime, with the largest count" (L54); zero twins-again "in some cycles (machine 23 cycle 2, machine 31 cycles 3, 4, 12)" (L56-57). MEASURED on the nine machines.
- [6.b.5] Rows of higher:g in a layer: "the rows are g, the primes in (p^2 / g, q^2 / g] (the cofactors of g's strikes in the layer), and the factors of the composite cofactors" (L64-68).
- [6.b.6] "The newest gear q kills in its own layer only at q^2 in the layer (p^2, q^2] (its next strike q q' lies above q^2), so its row set there is {q}: every layer to 31" (L69-70).
- [6.b.7] Verdict table over machines 5 to 31 and 12 cycles (L83-91): higher:g, g <= q "PERIODIC in every machine"; higher:g, g > q "never kills in cycle 1 (exact, all sizes); after that sporadic, never periodic"; higher1:g, g <= q "not periodic"; lower:g, lower1:g "never periodic; each stops killing after a few cycles"; multiples "never periodic; restricted to the machine's rows it is the wheel, periodic by construction"; products:j "never periodic"; squares "kill only in cycle 1 for every machine from 7 on".
- [6.b.8] "No field kind never kills at any scale ... No field genuinely becomes periodic" (L93-96).
- [6.b.9] Mirror of the window's twins: "every window twin's mirror is open to the machine; it is a twin again iff no gear above q strikes it" (L101-102); table of twins again at the mirror: 2 of 2, 3 of 4, 2 of 7, 2 of 9, 2 of 15, 3 of 17, 1 of 21, 4 of 28, 1 of 30 at machines 5..31 (L105-115). MEASURED.
- [6.b.10] Which fields mirror (machines 5 to 31): higher:g, g <= q "494 of 495 (exact)"; multiples, machine rows "494 of 495 (exact)"; higher1:g "331 of 405 = 0.82"; products:j "127 of 495 = 0.26"; squares "0 of 43"; lower:g, lower1:g "1 of 232, 0 of 263" (L126-133). "Every window kill's mirror is a kill (495 of 495 composite): the mirror keeps the small gear" (L135).
- [6.b.11] Order ceiling: "products:j kills in the window (q, q^2] iff 5^j <= q^2 ... (exact; equal to the measured largest killing order at every machine checked: q = 5 .. 59, 101, 211, 401)" (L152-156); "The whole cycle (up to q#) has ceiling floor(log_5 q#), about 0.62 q"; "The window's order steps up by one each time q crosses 5^(k/2): 5, 13, 29, 59, 128, 280, 626" (L158-162).
- [6.b.12] Window kills by order at q = 31, 101, 211: order 2 share 0.82, 0.70, 0.65; "gear x prime above q" 87, 1218, 5578; order 3 share 0.16, 0.25, 0.29; orders >= 4 share 0.01, 0.04, 0.07 (L167-171). MEASURED.

## Regularities whose mechanism is open

- [6.c.1] "the first eater is always the next prime, with the largest count" (L54; again L144), nine machines, no exception stated, mechanism: open (in the table machine 13 shows "17: 12, 19: 12", L45).
- [6.c.2] squares under the mirror: "0 of 43 | q# - g^2 is never a square in range" (L132).
- [6.c.3] "The order-2 kills are mostly a gear times a prime ABOVE q, i.e. a gear times a prime of the window itself (87 of 131 at q = 31, 5578 of 6590 at q = 211)" (L177-179).

## Construction arguments

- [6.g.1] Cycle 1 (L23-27): "every kill has a gear factor at most q, so the killing fields are exactly higher:g for g = 5 .. q ... No higher:g with g > q, no square of a gear above q, and no product count beyond log_5 (q^2) can kill in cycle 1, at any size." Completed.
- [6.g.2] Later cycles (L29-33): "the machine's rows repeat exactly ..., so the only change from cycle to cycle is on the machine's open columns ... Each of them is, in cycle c, a twin again or a kill of one field higher:g with g > q, and no other field can touch it."
- [6.g.3] Newest gear in its layer (L69-70): "its next strike q q' lies above q^2", so its row set is {q}. Completed.
- [6.g.4] Periodicity reasons (L85-91): "'smallest gear is g' depends on n mod g#, and g# divides q#"; "'g exactly once' depends on n mod g^2, and g^2 does not divide q#"; "'largest gear is g' is not a residue property of any period"; squares "a square lands in a shifted window only by accident". Completed as verdicts.
- [6.g.5] Mirror (L100-102): "The machine's rows are symmetric under it (g divides n iff g divides q# - n, for every gear up to q), so every window twin's mirror is open to the machine; it is a twin again iff no gear above q strikes it."
- [6.g.6] Order ceiling (L152-153): "Every gear in a twin slot is at least 5 and 5^j is itself a twin-slot composite ..., so products:j kills in the window (q, q^2] iff 5^j <= q^2".

## The owner's words

- [6.d.1] L3-7: "Owner's request: run the layers again but look at what fields kill in the window over many cycles, note how the fields appear, then which rows are the killers in those fields; summarise which fields never kill, which are periodic, which become periodic, which never; list the gears that killed under each field per machine layer; check the window's twins at the window's mirror; and find which fields mirror."
- [6.d.2] L149: heading "The order ceiling: which composites can kill in the window (owner's question, 2026-09-12)".

## Open leads

- [6.f.1] L33-35 and L86: higher:g with g > q "appear sporadically"; "where it lands is decided by primes above q". Nothing later gives a rule for which cycles a given higher:g kills in.
- [6.f.2] L54, L144: "the first eater is always q' with the largest count". Recorded as new; no later step.
- [6.f.3] L56-57: cycles with zero twins-again "(machine 23 cycle 2, machine 31 cycles 3, 4, 12)". Recorded; no later step.
