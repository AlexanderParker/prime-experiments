# research/proof/phase_zero.md

## Objects

- a1. **ENGINE** (line 20): "the primes <= q."
- a2. **MANIFOLD; domino; smooth zone; quiet zone** (lines 20-24): "the primes in (q, Q] as a machine on the raw line with teeth 0 and -2: gear g strikes the pair (n, n + 2) iff g | n or g | n + 2, i.e. the domino {x, x + 2} of pair positions with x = -2 mod g; on [1, Q^2] a number is open iff it has no prime factor in (q, Q] (smooth zone [1, Q]: open iff q-smooth; quiet zone (Q, Q^2]: open iff s x P with s q-smooth and P = 1 or a prime above Q)."
- a3. **VALVES; CHARGE, AIR, FUEL; FAMILY; PURE CHARGE; EMBER; PORT; IMPRINT; ONSET, TURN** (lines 25-28): "the engine acting inside the manifold's open set: a CHARGE s x P with AIR s and FUEL P; a charge pair (n, n + 2) has a FAMILY (s, s'); the PURE CHARGE (1, 1) = the twins; EMBER = a q-smooth number above Q; PORT = the class mod 6; IMPRINT = the residues mod q# a family occupies; ONSET = a family's first member and its TURN m = (mQ, (m + 1)Q]."
- a4. **EXHAUST** (lines 28-29): "the primes above Q."
- a5. **PHASE; phase zero; FREE-PHASE manifold** (lines 31-34): "A gear g at phase c strikes the NUMBERS n = c (mod g); on pairs that is the domino {c - 2, c}. Phase zero is c = 0: the gear strikes its multiples. A FREE-PHASE manifold is the same gear set with a phase vector (c_g) of its choice".
- a6. **The slice** (lines 46-48, 377-380): "Phase zero is not visible on the period; it is visible only in WHICH SLICE of the period the zone (Q, Q^2] shows. The real manifold shows the slice next to the origin."; "the quiet zone is a slice of length Q^2 - Q of a period W = prod G of about 10^4300 at Q = 10^4."
- a7. **SATURATED** (lines 50-54, 276-277): "closed under taking divisors, and closed under multiplication by every integer coprime to G."
- a8. **The CUT** (lines 78, 369-371): "no gear above Q"; "the manifold's gears are the primes in (q, Q] and nothing above Q strikes below Q^2 except at its own multiples of smooth numbers (the exhaust cap)."
- a9. **REAL** (line 176): "phase zero; n is struck by g iff g | n."
- a10. **RAND** (lines 177-178): "every gear at an independent uniform random phase c_g ... This is the free-phase manifold proper."
- a11. **ADV2, the two-tooth free-phase adversary** (lines 179-182): "the phases c_g chosen greedily so that the dominoes cover every pure-imprint pair ... in the first 60 turns; unused gears at phase zero ... 776 of 1,226 gears used at (5, 10^4)".
- a12. **ADV1, the one-tooth adversary** (lines 183-186): "the same phases, applied to the FUEL: n = s f is open iff f = 1 or f > Q, f coprime to q#, and f avoids every class c_g."
- a13. **PARITY** (lines 64-66, 187-189): "the real open set restricted to the numbers with an even number of prime factors (Liouville +1) ...; no prime is in it, so its pure charge is empty in every turn."
- a14. **TWINSIEVE** (lines 190-192): "phase zero with the gear set enlarged by every prime P in (Q, Q^2] with P - 2 or P + 2 prime (880,214 extra gears at Q = 10^4, 16,268 at 10^3) ...; a saturated set with no pure pair."
- a15. **SAT-up, SAT-down, module closure** (lines 111-112, 237-239): "SAT-up (every s x f with f pure fuel and sf <= Q^2 is open) and SAT-down (the rough part of every open number is 1 or open)"; "module closure (open n, smooth s, s n <= Q^2 => s n open)".
- a16. **The count identity as numbers; `N_pure`** (lines 120-121, 342): "T - E = sum over smooth s < Q of N_pure(Q^2 / s), N_pure(x) = pure fuel in (Q, x]".
- a17. **Burn as a map** (lines 337-339): "burn(s, P) = s P is a bijection from {(s, P) : s >= 2 smooth, P pure, s P <= Q^2} onto the burnt fuelled charges".
- a19. **Core, tail, boundary cost (record rule on the slice)** (lines 384-387): "the core (gears <= L + 1)", "the tail count (gears > L + 1)", "boundary cost 2 floor(L/4) + min(L mod 4, 2)".
- a20. **The slice profile** (lines 440-449): the per-turn open density and per-gap census of the real slice against the period values.
- a21. **The Liouville-weighted count** (lines 321-323): "sum over the real charge pairs of lambda(n) lambda(n + 2)".
- a22. **Wheels (free / loaded)** (lines 87, 168, 228-231): full periods of five small gear sets (periods 20,677 to 215,656,441).

## Laws, each with its status

- b1. **V13, the translation lemma** (lines 202-212, 476-479): "the free-phase open set is the real open set translated by t, on numbers and on pairs. QED." "PROVED, EXACT"; "15 of 15 free-phase wheels are exact translates (0 mismatches over periods 20,677; 1,363,783; 7,436,429; 95,041,567; 215,656,441)."
- b2. **V14, phase zero = saturation** (lines 272-286, 480-486): "(a) every phase is zero; (b) the struck set is closed under multiplication by every integer (a union of ideals g Z); (c) the open set is SATURATED" are equivalent. "PROVED" (proof in writing).
- b3. **V15, the slice profile** (lines 440-463, 487-491): "MEASURED, mechanism stated": turn 1 at 0.107 = 47 % of the period density; turn 60 at 0.291 = 127 %; "pairs per turn 817 against 468, 175 %"; turn 9999 at 0.226; RAND "56 census cells within 2.5 sqrt(N), per-turn density within 0.005 of 0.2283".
- b4. **V16, the number-level count identity** (lines 340-354, 492-494): "exact at all four real (q, Q) (23,899,705; 28,331,388; 325,572; 380,893) and at the two other saturated models".
- b5. **V17, the saturated adversary** (lines 250-255, 495-498): TWINSIEVE "passes every row of table 1 that the real manifold passes and has 0 pure pairs in every turn (880,214 gears above Q at Q = 10^4)." "EXACT".
- b7. **Table 1, phase-free rows on the real set** (lines 224-233, 240): domino form (L3) "by definition"; no gap 4 (L4) 0; run ceiling q' - 3 open pairs (L10) "6 = 6; 10 = 10 at q = 7"; chain ceiling q' - 2 (L10); parity law F = 2m - (m mod 2) (L17) "5, 8, 9"; loaded record rule (L69) "records 20, 26 on the loaded wheels"; census law (L22 / W98) "exact on 5 full periods (formula = count at d = 1..12, 60 cells)", kernel `gap_census` (line 196); mex closed form (L30/L31) "lower half 20,000 of 20,000; upper half 20,000 of 20,000 on free wheels, 19,650-19,768 of 20,000 on loaded wheels"; wheel count prod (g - 2) and pair correlation product (L5, L44) "71,569,575 on {7..29}"; symmetry group (Z/2)^m (L8) "128 of 128 maps"; family decomposition, imprint, port, inventory "0 exceptions" ("V2's proof").
- b8. **Table 1, position row** (line 234): "position laws (L6: shield -1 open, antipodes 2 and -4 open) | open on every wheel"; under RAND "-1 open in 9 of 15 trials, 2 open in 8 of 15; the translates t - 1, t + 2 open in 15 of 15".
- b9. **Table 1, phase-zero rows on the real set** (lines 235-246): smooth zone (L46) "175 = 175 (338 at q = 7)"; quiet zone only-if "0 of 23,900,635" (kernel `quiet_zone`, line 290); SAT-up "0 of 18,139,479"; SAT-down "0 of 18,140,409"; module closure "0 of 71,470,323"; onset "0 of 5,376,052"; air cap "0 of 23,899,705"; ember law "15 burnt pairs, 0 violations (3 in turn 1, 12 in turn 2; embers 37 and 21)"; count identity "0 (23,899,705 = 23,899,705; also 0 at the other three (q, Q))"; pure charge = the twins "440,107 = 440,107 as sets, 0 symmetric difference"; W103 "420 after 26,261 (turn 2), a twin gap; 372 after 18,539 (turn 1) at q = 7".
- b12. **No gap 4 as a tautology** (line 225): "it is a tautology of pairs for ANY set of numbers (n, n + 4 open pairs make n + 2 one)".
- b13. **Spacing is phase-free** (lines 293-295): "The first strike of g above Q is at g ceil((Q + 1)/g) <= Q + g under phase zero and at the first n > Q with n = c_g (mod g), also <= Q + g, under free phase".
- b14. **What saturation forces** (lines 362-367): "the fuel is a set of primes above Q, and the pure fuel is non-empty whenever a burnt fuelled charge exists.
- b15. **The record rule on the slice** (lines 387-404): zone records 120, 120, 420, 372; slack 78, 78, 937, 969; "core alone at a greedy phase: uncovered / cost 0 / 0" at all four; "tail-only lower bound on the period record" 233 and 1,880;
- b16. **The Liouville-weighted count** (lines 321-325): "-6,635 at (5, 10^4) against 5,376,501 pairs and 440,107 pure (-5,229 at (7, 10^4); -282 and -82 at Q = 10^3)". Measured.
- b17. **Pure charge per turn** (lines 465-469): "137, 125, 124, 106, 108, 100, 89, 79, 84, 64, 55, 33, 36 (REAL) against 44-63 pairs of air-1 open numbers per turn under RAND"; "Over the zone the twins are 0.90 of the random slice's pure pairs."
- b18. **ADV1 breaks the run ceiling** (lines 153, 226): "runs of 10 and 13 open numbers at (5, 10^3) and (7, 10^3) against ceilings 6 and 10; 11 and 12 at Q = 10^4".
- b19. **Scorecard Z-P1..Z-P9** (lines 151-159): all "HELD" / "EXACT"; Z-P8 "HELD, with the surplus half unforeseen".
- b20. **Kernel names cited** (lines 196, 290-291): `gap_census`, `quiet_zone`, `exhaust_home_or_echo`.

## Regularities whose mechanism is open

- c1. Line 248: "mirror closure of the family set (V12) | 1,451 of 1,510" on the real set (RAND 2,621 of 3,030; ADV1 1,363 of 1,434; PARITY 380 of 390). Described as "a set property every model has to the same degree"; mechanism: open.
- c2. Line 247: "balance of the pure fuel on the engine's teeth (V12) | gear 3: 2,879,906-2,880,320". Described as "a count; every fuel-set model has it"; mechanism: open.
- c3. Line 231: mex closed form, upper half "19,650-19,768 of 20,000 on loaded wheels" (20,000 of 20,000 on free wheels). "the loaded-regime failures are the regime, not the phase"; mechanism: open for the 232-350 failures.
- c4. Lines 245, 469: "the twins are 0.90 of a random slice's pure pairs (0.94 at Q = 10^3)".
- c5. Lines 321-325: "the signed census cancels to 0.1 % while the pure charge is 8.2 % of the pairs".
- c6. Lines 417-420, 443-444: in turns 1-2 the census ratio is 0.000 at d = 5, 8, 10 (q = 5) while d = 6 is at 0.372 and d = 12 at 0.747 ("gap 5, 8, 9, 10 absent there"). mechanism: open for which gap lengths are absent and which are present at the bottom.
- c7. Lines 387-392, 402-404: the real core at phase zero from the origin leaves "12 / 8", "22 / 14", "13 / 9", "26 / 18" (uncovered / cost) at the zone record, while "a greedy phase" leaves 0 / 0; "the difference between the two is exactly the position content of phase zero at that length". No account of the 13 cells.
- c8. Lines 465-470: "the real bottom has three times the random slice's pure pairs" (137 against 44-63). Given as "the same Buchstab factor squared"; listed again as open at lines 577-580.
- c9. Line 246 (W103): the real record "420 after 26,261 (turn 2), a twin gap; 372 after 18,539 (turn 1) at q = 7" sits in the bottom turns and is a twin gap, while RAND records are "not twin gaps" at turns 4,242-9,283. The position has a stated density mechanism (lines 459-460); that the record is a twin gap has none.
- c10. Line 243: on the real set the burnt pairs of turns 1, 2 number 15 "(3 in turn 1, 12 in turn 2; embers 37 and 21)" against 917 under RAND.

## Construction arguments

- g1. Lines 204-212 (V13): "Take t with t = c_g (mod g) for every g (CRT). Then n is struck at phase (c_g) iff n - t is struck at phase 0, for every gear; so the free-phase open set is the real open set translated by t".
- g2. Lines 274-286 (V14): "(b) => (a): if c_g != 0, choose n = c_g (mod g) and, by CRT, n avoiding the one class c_h g^(-1) (mod h) for every other gear h; then n is struck (by g) and g n is struck by no gear ..., contradicting (b)."
- g3. Lines 290-299 (smooth zone, quiet zone, exhaust cap): "their proofs use exactly (b): n = p m with p a gear forces n struck ... That is the ideal property, not the order of the multiples ... what phase zero adds is that the strikes are the multiples, so the strikes on the charges are at s x P with the factor structure (a burnt charge is struck by the gears dividing its air, and by nothing else)."
- g4. Lines 300-305 (onset, air cap, ember): "their proofs use only 'fuel above Q' (V2), and 'fuel above Q' is the smooth-zone law: an open number below Q is smooth. So they are saturation + cut too, but through the weakest clause, and any model that puts its fuel above Q by fiat ... or takes a subset of the real fuel ... has them."
- g5. Lines 64-66 and 306-313 (the parity adversary): "A ... is multiplicatively closed (Liouville is completely multiplicative) but NOT saturated: 3P is in A and P is not (a prime has one factor)";
- g6. Lines 337-360 (burn as a map): "burn(s, P) = s P is a bijection ... onto the burnt fuelled charges (unique factorisation ...). Hence the count identity".
- g7. Lines 362-373 (what saturation forces): "A saturated open set on the zone whose open numbers below Q are the q-smooth ones is exactly {s x P : P in F} for a set F of PRIMES above Q ... (every gear above Q strikes only itself and its smooth multiples inside (Q, Q^2], by the exhaust cap)."
- g8. Line 225 (no gap 4): "a tautology of pairs for ANY set of numbers (n, n + 4 open pairs make n + 2 one)".
- g10. Lines 449-457 (the slice profile): "in turn m the open numbers are the charges s x P with s <= m (the air cap), so the bottom holds only the primes and the embers (density 1/log(1.5 Q) = 0.104 at turn 1, measured 0.107) and the families open in air order (onset); above the onsets the rough part is a single prime at scale x = Q^2/s ...; the slice returns to the period value only where u = 2, at the top."
- g11. Lines 457-460: "it EMPTIES the bottom (the families are closed) and it OVERFILLS the middle (single primes are denser than period-rough numbers). The record sits in the emptied bottom (turns 1-2 at Q = 10^4, turn 1 at Q = 10^3): W103 in density terms."
- g12. Lines 394-404 (record rule on the slice): "The rule certifies the zone record's length coverable with the core contributing nothing ... and the core alone at a greedy phase covers the whole window".
- g13. Lines 333, 187-189: "the fuel is the set of irreducibles vacuously (a product of two fuels exceeds Q^2)"; PARITY: "no prime is in it, so its pure charge is empty in every turn."
- g14. Lines 469-472: "The pure charge's excess at the bottom is the same Buchstab factor squared, and it is where the record is: the real slice is poor in charges and rich in pure ones at the bottom, both because the burnt families have not opened."

## The owner's words

- d1. Lines 6-7: "The owner's direction (2026-09-07): the proof space is the valves' domain (Q, Q^2] with the manifold's and the valves' laws on the raw line; no descent to the engine's coordinate."
- d2. Lines 20-29: "Vocabulary (the owner's, canonical)." ENGINE, MANIFOLD, VALVES, CHARGE, AIR, FUEL, FAMILY, PURE CHARGE, EMBER, PORT, IMPRINT, ONSET, TURN, EXHAUST. Used throughout.
- d6. Lines 315, 402 ("the brief", not marked as the owner's words): "the brief's sharper question" (answered at lines 315-319); "The free-core record the brief asks for is 0 at L = 420".

## Open leads

- f1. Lines 576-580: "The one object this branch adds that is not a count is the profile's shape (poor bottom, rich middle) ...; whether the pure charge's bottom excess (three times a random slice's pure pairs in turn 1) has a structural expression that survives the cut is the same question as the root." Not worked further.
- f4. Lines 400-401: "The period record is unknown and far above the slice's".
- f5. Line 575: "any bound on the zone record from the period record".
- f6. Lines 559-564: a correction to V12's table ("the 'one tooth per manifold prime' row of V12 should read as a property of the adversary's STRIKE ..., not of its fuel's factorisation"); whether V12's document was edited is not stated here.
- f7. Lines 443-444, 417-420: the absent gap lengths (5, 8, 9, 10) and present ones (6 at 0.372, 12 at 0.747) in turns 1-2 are recorded and not examined.
- f8. Lines 402-404: the 13 cells (cost 9) the real core at phase zero leaves at L = 420, "the position content of phase zero at that length", are not examined.
- f9. Line 231: the loaded-wheel mex failures (232 to 350 of 20,000) are attributed to "the regime" and not examined here.
- f10. Lines 356-358: "the pair identity T_pairs = sum over families N(s, s') (V1) has the burnt families as independent prime-pair counts, not determined by the pure one." No work on the pair system follows.
- f11. Line 543: "No CANDIDATE."
