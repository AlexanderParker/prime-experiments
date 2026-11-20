# rust3/README.md

## Objects

- D04.a.1 **Slot frame / slot** (L14-16): "Every prime `> 3` is `6k-1` or `6k+1`. Call `k` a **slot**; it carries the pair `(6k-1, 6k+1)`. A twin pair is a slot whose members are both prime."
- D04.a.2 **Corridor as a wheel** (L34-36): "gears 5 and 7 are never struck in the inner loop, their pattern is a 35-entry table, and twin search skips 20 of every 35 slots with no work at all."
- D04.a.3 **gapsuite commands** (L41-48): `next`, `prev`, `gaps`, `twins`, `maxgap`, `ladder` ("record gaps F of machines {5..y}"), `merge` ("F(M(y) + q) from the old machine alone"), `bench`.
- D04.a.4 **Adjacent frame vs slot frame** (L62): "(adjacent frame = 3x the slot frame)".

## Laws, each with its status

The document states the suite is "built only from laws this project proved" (L3-4); the table gives the code location, not a kernel name.
- D04.b.1 Tooth law (L22): "gear `q >= 5` blocks slot `k` iff `k = ±u (mod q)`, `6u = 1 (mod q)`" -- `slot::teeth`.
- D04.b.2 Closed-form tooth (L23): "`u' = round(q/6)` — no modular inversion needed" -- `slot::tooth_offset`.
- D04.b.3 Slot cap (L24): "no gear divides both members (it would divide 2)" -- two independent bitsets in `sieve`.
- D04.b.4 Reflection (L25): "the two teeth sum to `q`" -- asserted in `slot` tests.
- D04.b.5 Onset (L26): "gear `q` blocks nothing below `q^2`" -- `sieve::Segment::sieve`.
- D04.b.6 Horizon (L27): "gears `< y` decide the window `(y, y^2)` exactly" -- `sieve::gears_for`.
- D04.b.7 Corridor mod 35 (L28): "gears 5,7 leave exactly 15 twin-eligible residues, `15 = (5-2)(7-2)`" -- `corridor`, `sieve::twin_eligible`.
- D04.b.8 Self-blindness (L29): "twin `(6m-1, 6m+1)` blocks slot `6m^2`" -- `slot::product_slot`.
- D04.b.9 Merge law (L30): "`F(M+q')` computable from the **old** machine alone" -- `machine::f_next`.
- D04.b.10 Literal cap (L31): "a literal chain has at most 6 members, every gear, forever" -- `machine::LITERAL_CAP`.
- D04.b.11 Tooth separation (L32): "`3^-1 (mod q)` is the correct k-frame separation" -- `slot::tooth_separation`.
- D04.b.12 Verification (L53-67), "24 tests, all green": segments agree with trial division at the origin and at offset `10^6`; "`pi(10^8) = 5761455`"; "twin pairs below `10^6`: **8168** in the frame"; ladder "`F(2,y) = 6, 15, 21, 33, 54, 75`"; gap spectra "`[11,16,23,26,28,31]` at machine 13 and `[25,31,35,38,47,50]` at machine 19"; merge law "cross-checked against brute-force construction of the new machine at four steps"; "known maximal gap: 132 after 1357201."
- D04.b.13 Measured (L73-78): "sieve to `10^8` | 177 ms"; "`next_prime(10^12)` | 1000000000039"; "`F(M(13) + 17)` via merge law | 18, in 0.26 ms, without touching the new period"; "`F(M(19) + 23)` via merge law | 34, in 35 ms; the new machine's period is 37 million".

## Construction arguments

- D04.g.1 (L24) "no gear divides both members (it would divide 2)". Complete as stated; no
- D04.g.2 (L58-60) "The standard count is 8169 because it includes `(3, 5)` — which has no slot at all, since 3 is divisible by 3. The difference is a property of the frame, not a miss". Complete as stated.
- D04.g.3 (L80-82) "the new machine's period is the old one times `q'`, so constructing it directly costs a factor `q'` more than reading the answer off the old machine." Complete as stated; no
