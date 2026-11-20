# research/proof/turn_ledger.md

## Objects

- a2. MANIFOLD (L13): "primes in (q, Q]".
- a3. VALVES (L13-14): "the engine acting inside the manifold's open set".
- a4. EXHAUST (L14): "primes above Q".
- a6. CHARGE (L15): "s x P (air s q-smooth, fuel P = 1 or a prime above Q)".
- a7. FAMILY (s, s') (L15-16): "the charge pairs (sP, s'P') at distance 2".
- a8. PURE CHARGE (L16): "family (1, 1) = the twins".
- a9. EMBER (L16-17): "a q-smooth number above Q".
- a10. TURN m (L17): "(mQ, (m + 1)Q]; a pair (n, n + 2) belongs to the turn of its lower member n."
- a11. The onset law (L3-5): "a family (s, s') has no member before turn max(s, s')".
- a12. T_m, B_m, P_m (L28-29): "T_m = charge pairs (n, n + 2) with n in turn m; B_m = those with air on either member; P_m = those with none."
- a13. B_m^fuel, B_m^ember (L30): "B_m^fuel = burnt pairs with both fuels > 1; B_m^ember = burnt pairs with an ember member."
- a14. pi_{m,s}, E_m (L26-28): "pi_{m,s} = the primes in (mQ/s, (m + 1)Q/s]"; "E_m = the embers in turn m".
- a15. A_m, A'_m (L31-32): "the primes P in turn m with P + 2 manifold-open (the prime-led charge pairs); A'_m the same with P - 2."
- a16. I(m), A(m) (L155-156): "the admissible fuelled families with max(s, s') <= m (INVENTORY: q-smooth, gcd | 2, same parity, 4 dividing exactly one of an even pair); A(m) = |I(m)|."
- a17. N_m(s, s') (L157, L227): "the family's count in turn m"; "#{P in pi_{m,s} : (sP + 2)/s' is an integer in pi}".
- a18. Density weight w(s, s') (L481-482): "(2^{[s even]} / (s s')) prod over odd p | s s' of (p - 1)/(p - 2)".
- a19. Scale factor L_m(s, s') (L255-260): "int_{mQ}^{(m + 1)Q} dn / (log(n/s) log((n + 2)/s')) divided by int dn / log^2 n"; "the one non-arithmetic ingredient of the ledger".
- a20. Sigma_inf(q), Sigma(m), Sigma^log(m), Sigma_1(m), Sigma_1^log (L74, L93, L100, L485, L492, L505).
- a21. Charge set C_m (L222-223): "the disjoint union C_m = union over smooth s <= m of s pi_{m,s}, union E_m".
- a22. M_m(d1, d2), the alternating expression (L239-243).
- a23. The counterfactual fuel F (L310): "F = {n > Q : gcd(n, q#) = 1, n = 1 (mod 3)}".
- a25. The ledger instruments (L143-150): ledger.py, first_turns.py, valve_count.py, yield_check.py, inequalities.py, counterfactual.py; runs (q, Q) = (5, 7, 11) x (10^3, 10^4, 3 x 10^4) and (5, 10^5), turns 1..60 (L151-152).

## Laws, each with its status

- b1. V1, the turn ledger identity (L532-537): "PROVED, 0 exceptions in 600 turns". P_m = T_m - sum over I(m) \ (1, 1) of N_m(s, s') - B_m^ember, 0 <= B_m^ember <= 2 E_m; for m <= 2 the sum is empty.
- b2. V2, structural laws blind to the fuel's primality (L538-544): "PROVED by construction"; "measured: (5, 10^3) m = 1..12 and (7, 10^4) m = 1..6, 0 violations".
- b3. V3, the valve count (L545-550): "PROVED from the inventory, presence measured"; none present earlier "(0 exceptions in 600 turns)"; all present from onset up to m = 8 (Q = 10^3), 19 / 19 / 15 (10^4), 26 / 25 / 22 (3 x 10^4), 49 (5, 10^5).
- b4. A(m) recursion (L464-466): "Closed form as a recursion (exact): A(m) = A(m - 1) unless m is q-smooth, in which case A(m) = A(m - 1) + 2 #{s' q-smooth, s' < m : (m, s') admissible} + [m = 1]." Tables L454-462.
- b5. V4, the yield per turn (L551-559): "MEASURED"; "aggregated over turns 30..60, within 2.2% (T/P) and 1.3% (P/A) at every run with Q >= 10^4, within 4% at Q = 10^3; per turn, square-root scatter."
- b6. Limit share (L505, L511, L515-518): Sigma_inf(q) = 2 prod p/(p - 2) = 10, 14, 154/9; "P_m / T_m -> 1 / Sigma_inf = (1/2) prod (1 - 2/p)"; P_m / A_m -> prod (p - 2)/(p - 1); B/T -> 0.900, 0.929, 0.942. Status: derivation given; "Not new" (L527).
- b7. V5, the first two turns (L560-565): "EXACT scan, every Q <= 10^5, q = 5, 7, 11, 13. P_1 = 0 iff Q in {1, 5}; P_2 = 0 iff Q in {3, 9}." Min P_1 = 25 at Q = 1,031; min P_2 = 17 at Q = 1,071.
- b8. Ember bound C2 (L130, L272): "EXACT, 0 exceptions in 600 turns"; "structural (proved: an ember carries at most (e - 2, e) and (e, e + 2))".
- b9. B_m = B_m^ember for m <= 2 (L55, L130): "the scratch lane's proof"; "in turns 1 and 2, B_m^fuel = 0" (L185).
- b16. Scorecard V-P1 (L129): "EXACT ... in all 600 turns (10 ledgers x 60); 0 fuelled burnt pairs with max(s, s') > m; the ember term is nonzero in 50 of 60 turns at (5, 10^4), 47 at (5, 3 x 10^4), 51 at (5, 10^5), all 60 at every q >= 7 run".
- b21. Pure column independent of q (L181): "The pure column is the same for every q at fixed Q (786; 5,205; 13,318): the count identity turn by turn."
- b22. Unique decomposition (L221-223): "The decomposition n = s P (smooth part times rough part) is unique".
- b23. Prime-led identity (L233-237, L293-294): A_m = P_m + sum N_m(1, s') + #{P : P + 2 in E}; "the engine gear p puts P into a burnt family iff P = -2 (mod p): one class per gear". Listed as structural.
- b24. Alternating expression (L246-248): "the double Mobius sum telescopes to N_m(1, 1) exactly ... an identity with no content of its own."
- b25. Scale factor bound (L260-262): largest L at m = 60 against "the bound ... (log(61 Q)/log Q)^2 = 2.54, 2.09, 1.96, 1.84".
- b26. Ledger self-check (L144-145): "checks every fuel is 1 or a prime above Q: 0 failures in 10 runs".
- b27. Status for the tree (L601-603): "V1, V3 FACT (exact bookkeeping, not routes); V5 FACT (measurement)."

## Regularities whose mechanism is open

- c1. L271, L64-65: P_m > 0 in every one of 600 turns ("min P_m = 6 at (q, 10^3, 24)").
- c2. L341-343: "P_1 > 0 for every Q from 6 to 10^5 ... P_2 > 0 for every Q from 10 to 10^5." Document: "The scan is a record, not an argument" (L444-445).
- c3. L277, L279-280: C7 holds at Q >= 10^4, 0 exceptions in 420 turns;
- c4. L349: "On [10^3, 10^5]: yes for q = 5, 7, 11 (0 failures in 99,001 Q each)" for P_1 >= B_1 (growth-rate account at L353-356: "the embers grow like (log Q)^{pi(q) - 1} while the twins grow like Q / log^2 Q").
- c5. L361-362: "B_1 = 0 never happens on [10^3, 10^5] for any q (some ember always has an open neighbour)."
- c6. L129: the ember term nonzero in "all 60 at every q >= 7 run".

## Construction arguments

- g1. Onset (L3-5, L535-537): "a fuelled burnt pair (sP, s'P') in turn m has sP > sQ so s <= m, and s'P' <= (m + 1)Q + 2 with P' > Q gives s' <= m for m >= 2 and, for m = 1, s' = 2 only with n = 2Q an ember". So only families with max(s, s') <= m can be present. Stop (L131): "presence per turn is a density, the onset bound is the law".
- g2. Ember bound (L54, L119, L272): "an ember carries at most (e - 2, e) and (e, e + 2)", so B_m^ember <= 2 E_m. Stop (L297-298): "E_m is a smooth-number count, elementary but a count"; and (L353-356) the embers "outnumber the twins in the first two turns until Q is in the hundreds or thousands."
- g3. First two turns (L336-339): "In turns 1 and 2 the only fuelled family is (1, 1) (proved), so T_m = P_m + B_m with B_m the ember charges". Stop (L444-446): "The scan is a record, not an argument: P_1 = 0 at Q = 5 is the one place ... and no structural law forbids it anywhere."
- g5. Alternating expression (L239-253): "Terms with an odd prime dividing both d1 and d2 vanish (p cannot divide n and n + 2)"; the sum telescopes. Stop (L251-253): "That is face A verbatim ... Nothing in the turn structure changes the dimension: the families with p | s and the families with p | s' are the two removed classes of p."
- g6. V2 (L306-323): "Every proved valve law (imprint, port, inventory, onset, air cap, ember law) is proved from three properties of the fuel: it is an integer above Q, it is odd, it is coprime to q#. Primality is never used. So every such law holds verbatim when the exhaust is replaced by any set F of odd integers above Q coprime to q#". Stop (L317-323): "no inequality of the form B_m <= c(m) T_m with c(m) < 1, and no lower bound on P_m, is a consequence of the structural laws ...
- g7. Valve count (L464-466): "A(m) = A(m - 1) unless m is q-smooth ...
- g8. The limit share (L499-519): the sum over all admissible pairs is an Euler product; "once every valve is open, the fraction of the manifold's open pairs that the engine leaves open is the fraction of all pairs it would leave open." Stop (L518-519, L527): B/T tends to 0.900, 0.929, 0.942 "never to 1 ... It tends to 1 in q, not in m"; "Not new".
- g9. Unique decomposition (L221-223): "The decomposition n = s P (smooth part times rough part) is unique, so the charge set of turn m is the disjoint union". No stop stated.
- g10. Engine-independence (L181, L199-200): "The pure column is the same for every q at fixed Q"; "(1, 3) and (3, 1) are the same families whatever the engine; only the ember term grows with q."
- g11. Even-family doubling (L133, L483-484): "for an even pair the class also fixes the partner's parity, which doubles its prime chance: the factor 2^{[s even]} that my pre-registration missed".
---

## The owner's words

- d1. L13-17: "Vocabulary as fixed by the owner: ENGINE = primes <= q; MANIFOLD = primes in (q, Q]; VALVES = the engine acting inside the manifold's open set; EXHAUST = primes above Q; quiet zone (Q, Q^2]; CHARGE s x P ...; FAMILY (s, s') ...; PURE CHARGE = family (1, 1) = the twins; EMBER ...; TURN m = (mQ, (m + 1)Q]".
- d3. O1 (L50, L111-112): "The owner's brief writes B_m as the family sum alone"; "(O1) B_m equals the sum over families with max(s, s') <= m of their turn count".
- d5. O3 (L71-72, L86-87, L115): "Owner's brief: 'it should rise with m as valves open'"; "Owner's brief asks whether B_m / T_m tends to 1"; "(O3) B_m / T_m rises with m as valves open and may tend to 1".

## Open leads

- f1. L634-636: "An attack, if any, would be on the counterfactual: characterise the fuel sets F (odd, above Q, coprime to q#) for which P_m > 0 is forced in every turn, i.e. which property beyond equidistribution mod small moduli separates the primes from F." Nothing later in the document picks it up.
- f3. L279-280: C7 at Q >= 10^4 holds with 0 exceptions;
- f4. L551: V4 is "MEASURED" (the per-turn yield law with the scale factor), open.
- f5. L445-446: "P_1 = 0 at Q = 5 is the one place (with Q = 1) where the pure charge is absent from a first turn, and no structural law forbids it anywhere."
- f6. L627-628: "Measurement with no structural content: ... the crossovers Q where embers stop outnumbering twins; the extremes of B_1, B_2."
- f7. L355: "the embers' charges are the manifold's record-shorteners (W103)" - cited, not developed here.
