# docs/novel/mirror-parity-laws.md

## Objects

1. Slot and machine - "Slot `k` = the pair `(6k-1, 6k+1)`. Machine `M_y` has gears the primes `5..y`; gear `q` blocks slot `k` iff `6k = -+1 (mod q)`" (L71-72).
2. P, N, openings - "`P = prod q`, `N = prod (q-2)` = number of openings per period, `o_0 = 0 < o_1 < ... < o_{N-1}` the openings" (L73-74).
3. W_j(g) - "number of depth-`j` windows (`j` consecutive gaps) of total length `g`" (L74-75).
4. F and k_1 - "`F` = maximal gap, `k_1 = o_1` = the first opening after 0" (L75-76).
5. M0, the involution - opening set "exactly closed under `k -> -k`"; "On indices the map is `o_t -> o_{N-t}`" (L78-81).
6. Self-mirror (exceptional) window and g_j* - "the single length `g_j*` of the window starting at `t_j = -j/2 (mod N)`" (L88-89).
7. Antipodal gap / antipodal slot - "the gap straddling the antipode of 0" (L91); "the antipodal slot `s = (P+1)/2`" (L291).
8. Exceptional palindromic word - "every PALINDROMIC word count is EVEN except exactly one word per depth" (L101); at j = 2 "it is `(k_1, k_1)`, the pair of gaps flanking slot 0" (L103-104).
9. Aff(O) - "The affine maps `k -> ck + b` of `Z_P` that carry the opening set onto itself" (L228-231).
10. The lever - "cap at one, parity gives zero" (L263); kernel form `Mirror.none_of_at_most_one`: "parity plus a counting bound of `<= 1` gives `= 0`" (L50-51).
11. Address (replacing index) - "Round 26 replaces it by an **address**" (L221-224); `b_1 < b_2 < ...` "those just above `(P-1)/2`" (L278-279).
12. Fixed-point address of a palindromic tuple - "`k_w = -s * inverse(2) (mod P)`" (L310-311).
13. Qualifying windows - "those whose middle gaps all clear the next gear's tooth floor `a = 2u'(q')`" (L321-322).
14. Merge kill words (L338-340).
15. hexc - "`hexc : L t0 <> 2 * F` -- the self-mirror window does not itself carry the length being counted" (L370-371).
16. span_self(j) and M = (N-1)/2 - "j = 2i (EVEN): t_j = -i, W = [o_{N-i}, o_i], SPAN = 2 * o_i; j = 2i+1 (ODD): t_j = M - i, W = [o_{M-i}, P - o_{M-i}], SPAN = P - 2 * o_{M-i}" (L383-387).
17. The two mirror centres - "the slot `0` (an opening, the involution's only fixed slot) and the antipode `P/2` (not a slot, `P` odd)" (L394-396).
19. d_0 - "`span_self(2) = 2 * o_1 = 2 * d_0`, twice the FIRST GAP" (L444).
20. Sign involutions sigma_S - "for each subset `S` of the gears, `sigma_S : k_q -> -k_q` for `q in S` (identity elsewhere)" on exposed sets `A_q` (L465-468).
21. CRT transfer supersets - "built by a completely different route (emission from the previous machine, no scan)" (L507-508).
22. Backlog U10 - ""where could a mod-4 lever come from?"" (L526-527).
23. Word-legal windows / family Q*_J - "middles `0` or `+-2u'` mod `q'` with the nonzero classes strictly alternating, padded middles transparent" (L557-559); conditions T2, T3 (L570-572).
24. R_J - "`R_J(t) = -(t + J)  (mod N)`, on addresses `k -> -(k + span)`, on gap words `w -> reverse(w)`, on killing residues `r -> -(r + span)`" (L567-568).
25. Mirror partner of a record window - "`k' = (P - k - s) mod P`" (L669).
26. Transfer coordinates - "`x = k + j P0` with `c_q = -j P0 (mod q)`"; mirror "`(k, c_q)  ->  (P0 - k - s,  (P0 - c_q) mod q)`, marks reversed" (L692-696).
27. Tooth-counterfactual family - "14,616 exhaustively enumerated" members (L715-716).

## Laws, each with its status

1. `Mirror.mirror_gear` - "M0 for ONE GEAR, any period: with `q | P` and `1 <= k < P`, `q | lo (P - k) <-> q | hi k` and `q | hi (P - k) <-> q | lo k`"; instantiated `Mirror.mirror_exposed11` (3 gears), `Mirror.mirror_exposed29` (8 gears) (L11-15). Status: kernel (`proofs/Mirror.lean`, axioms `[propext, Quot.sound]`, L7-9).
2. `Mirror.antipode_open` - "`g_1* = 1`, in five lines and with no residues"; `antipode_exposed11 : Exposed11 193`, `antipode_exposed29 : Exposed29 539141103` "both by ARITHMETIC, no scan and no `decide`" (L16-21). Status: kernel.
3. `Mirror.self_mirror_unique` with `Mirror.periods_odd` ("`N` odd at m11..m31") - "at most ONE self-mirror window per depth" (L22-26). Status: kernel.
4. `Mirror.even_card_involution` - an involution of a `Finset s` with no fixed point gives `s.card % 2 = 0` (L37-41). Status: kernel.
5. `Mirror.window_count_even` - "EVERY WINDOW LENGTH OCCURS AN EVEN NUMBER OF TIMES, except possibly the one carried by the self-mirror window" (L42-46). Status: kernel, over an abstract index involution (L53-55).
6. `Mirror.adjacent_equal_even` - "(F, F)" pair "occurs an even number of times whenever the exceptional window's length is not `2F`" (L47-49). Status: kernel (abstract).
7. `Mirror.none_of_at_most_one` (L50-51). Status: kernel (abstract).
8. M0 (L78-81). Status: "PROVED (elementary...)" (L142-144); one-gear form kernel (item 1).
9. M1 window parity law - "`W_j(g)` is EVEN for every `g` except the single length `g_j*` ... where it is ODD" (L83-89). Status: proved elementary + script at m11/m13/m17/m19, j = 1..12 (L142-150), "9 assertion gates green" (L159-160).
10. M2 gap-word reversal law - "`W_j(g_1,...,g_j) = W_j(g_j,...,g_1)`, and every PALINDROMIC word count is EVEN except exactly one word per depth" (L96-101). Status: proved + script at m11..m19, depths 2, 3, 4 (L151-154). Wording corrected in 8.5 (item 23).
11. M3 adjacent-gap corollary - "any adjacent configuration with `g_1 = g_2` ... occurs an EVEN number of times in every period" (L108-114), premised on "`k_1 < F` at every machine" (L109). Status: proved from M1/M2 with that premise.
12. THEOREM A - "`Aff(O) = { k -> ck : c = +-1 (mod q) for every gear q }  =  (Z/2)^m`"; "only `c = +-1 (mod P)` preserve adjacency of openings" (L228-235). Status: proof L237-242, with "Adjacency: brute-forced"; gated "at `m11` over **ALL 240 units x 385 shifts = 92,400 affine maps**, at `m13` over all 2,880 units" (L244-246).
13. THEOREM A2 - "the full symmetry group of the opening set inside the circle `Z_P` is `{identity, mirror} = Z/2`, exactly" (L256-258). Status: proof L248-254; "brute-forced over all `2P` rotations and reflections at m11 and m13".
14. THEOREM B - self-mirror iff "`2x + g in {P, 2P}`"; "`j` even: `g_j* = 2 o_{j/2}`", "`j` odd: `g_j* = 2 b_{(j+1)/2} - P`"; "COROLLARY: `g_j* = j (mod 2)`" (L269-281). Status: proved; "verified against the exact full-period `W_j` census at m11..m29 for every depth `j <= 12`: the set of `g` with `W_j(g)` odd is exactly `{g_j*}`, no exceptions" (L284-286).
15. 7.3 - "THE ANTIPODAL SLOTS `(P+-1)/2` ARE OPENINGS AT EVERY MACHINE, so the antipodal gap has length 1 and `W_1(g)` is EVEN for EVERY `g >= 2`" (L297-298); "the number of **maximal gaps is even at every machine, unconditionally**" (L300-302). Status: proved (L290-294); kernel as item 2.
16. THEOREM C - "`#occ(w)` is ODD iff `w` occurs at `k_w = -s * inverse(2) (mod P)`, and EVEN otherwise - an `O(#gears)` test" (L310-311). Status: proved; "Gated at m11..m23 against the exact period census: the criterion predicts the parity of **every** palindromic 2- and 3-tuple count" (L316-317).
17. 7.5 - the exceptional window "is **never qualifying**: checked at every ladder rung `11->13 .. 47->53` and every depth `j <= 7`, verdict `n` in all 66 cells" (L323-325). Status: measured, 66 cells, 0 exceptions.
18. THEOREM D - "`#occ(w) = #occ(reverse w)` exactly, at every machine and every arity, and realisability is reverse-invariant"; same for merge kill words (L335-341). Status: proved; gated on "realised 4-tuple dictionaries at m23/m29/m31/m37 ... exactly reverse-closed (15,696 / 45,854 / 115,193 / 291,675 tuples)" and "82 word decisions, every reverse pair agreeing" (L343-346). "THEOREMS A-D are elementary and proved. Every numeric claim in 7.1-7.6 is assertion-gated ... (52 gates, exit 0)" (L353-354).
19. 8.1 address formula (L383-392) and geometric statement "THE SELF-MIRROR WINDOW AT DEPTH `j` IS THE BALL OF `j+1` CONSECUTIVE OPENINGS CENTRED ON A MIRROR CENTRE" (L396-398). Status: "PROVED (elementary) + SCRIPT-VERIFIED exactly at m7..m23, all depths j = 1..30" (83 gates) (L362-365).
20. 8.2 exception list - "m7 : j = 3, 7, 9, 11, 14"; "m11 : j = 11"; m13, m17, m19, m23 "none" (L429-431); "from m13 upward the lever is available at every depth up to 30" (L433-434); for j = 2..6 "the exception list is EMPTY from m11 up" (L435-437). Status: measured exactly, m7..m23, j <= 30; 6 exception cells.
21. 8.3 - "hexc  <=>  d_0 <> F", with "`d_0 = 2, 3, 3, 5, 5, 5` against `F = 5, 7, 11, 18, 25, 34` at m7..m23" (L446-449). Status: script-verified measurement (L541-542); `d_0` "already a closed form (Mechanic's wrap-gap identity, r25)" (L450-451).
22. 8.4 - "#fix(sigma_S) = N / prod_{q in S} (q-2)" "(verified directly on the opening set at m23 for `|S| = 1, 2, 7`)"; "EXACTLY ONE of the `2^n - 1` sign involutions has a single fixed point, and it is the full mirror"; "only `S = all gears` is an ISOMETRY of `Z_P`" (L471-478). Status: "elementary theorems with proofs above" (L541); labelled "A REPLICATION OF SECTION 7's ITEM 51, NOT A NEW RESULT" (L454).
23. 8.5 - "the census is exactly reversal-symmetric, exactly ONE PALINDROME has odd multiplicity, and **it is the self-mirror window's own word**" at m7/m11/m13, depths 2, 3, 4 (L488-491); "the safe universal form is "AT MOST one palindrome of odd multiplicity, and only the self-mirror word can be it"" (L498-499). Status: script-verified measurement (L541-542).
24. 8.6 - exact and transfer 4-tuple dictionaries are reversal-closed; table of #tuples / #palindromes / orbits for m23, m29, m31, m37 (exact), m37 (31->37 transfer), m41 (37->41 transfer) (L512-518). Status: script-verified measurement.
25. 9.1 - "`R_J` preserves DEPTH, SPAN, the INTERIOR OPENING COUNT `J-1`, condition T2 ... and condition T3"; "the word-legal family is `R_J`-invariant and `R_J` preserves span on it" (L570-575). Status: elementary theorem (L650).
26. 9.2 THEOREM - "FOR EVERY `J >= 3` THE SELF-MIRROR WINDOW IS NEVER WORD-LEGAL" (L577-591); COROLLARY "`R_J` is FIXED-POINT-FREE on the word-legal depth-`J` family for every `J >= 3`, so **every span count over that family is EVEN, with no exceptional class, no exception list and no census**" (L598-602). Status: "PROVED (elementary) + SCRIPT-VERIFIED at m11..m23, J = 2..7" (185 gates) (L549-551).
27. 9.2 J = 2 - "every 2-window is word-legal and the self-mirror one is `(d_0, d_0)`"; hypothesis "exactly `d_0 != F`" (L593-596). Status: stated with values at m7..m23.
28. 9.3 gate table (L619-624); "Every `Q*_J` reproduces Constructor's independently computed R68 table exactly ... as do the emptiness verdicts `Q*_4(23)` and `Q*_5(19)`. ZERO literal palindromes at even `J >= 4` (Constructor's Theorem B), verified." (L626-628); "the number of windows attaining `Q*_J` is EVEN at every `J >= 3`" (L617). Status: script-verified at m11..m23.
29. 9.4 - at even J the maximisers come in reversal pairs: "Theorem B forbids a literal word-legal even-`J` palindrome, so an attaining window is never its own mirror image and the attaining set has even cardinality (gated at every non-empty cell)" (L632-635). Status: proved from Constructor's Theorem B + gated.
30. 10.1 - mirror of a window: "`k' = (P - k - s) mod P` is an opening; the openings in `[k', k'+s]` are exactly the reversed offsets ...; the flanks reverse ...; for any gear `q''` not dividing `P` the residue of an interior opening maps `r -> (P - r) mod q''`; and `k + k' + s = P`" (L669-674). Status: "PROVED (one line) + SCRIPT-VERIFIED on all 24 exact record windows on file" (150 gates) (L658-661); list of records gated L680-688.
31. 10.2 - mirror in transfer coordinates (L694-696). Status: gated on `F_6(47)`, the `F_5(41)` pair and the `F_2(59)` pair (L698-701).
32. 10.3 - "`F_2 >= 2 d_0` at every symmetric two-tooth sieve" (L714-715). Status: stated as consequence of 8.3.
34. Census consistency application - "every full-period `ghist` row in `research/data/gap_pair_hist.csv` carries `N-1` gaps, not `N`" (wrap-around gap "`k_1` = 3,3,5,5,5,7,7 at m11..m31") (L178-181). Status: found by the M1/M2 identities; `mirror_cells.load_ghist` "repairs it and asserts the repair" (L182-183).
35. `research/spiral29.py` "re-derives the `j = 1` consequences (`N_2`, `N_3` even ...) independently at m11..m29 including the full-period machine 29 (`N = 214,708,725`)" (L155-157). Status: script.
36. Cited from elsewhere: "the uniform-order theorem caps the alternation at `A_relax <= 5`" (L435-436). Status: cited only.

## Regularities whose mechanism is open

1. 8.2 - "the worst ratio falls monotonically in the machine: 0.913 (m11), 0.750 (m13), 0.750 (m17), 0.660 (m19), 0.600 (m23)" (L436-438). Measured at 5 machines; the reason offered is the "TYPICAL ... about `j * P/N`" versus "MAXIMUM" comparison (L411-414), followed directly by "Measured, exactly" (L415); no proof given.
2. 8.2 - "from m13 upward the lever is available at every depth up to 30" (L433-434): zero exceptions at m13, m17, m19, m23 for j <= 30; measured, no theorem for the even/odd span comparison with F_j (superseded for word-legal windows at J >= 3 by 9.2, L598-602; the F_j version stays a table).
3. "`d_0 = 2, 3, 3, 5, 5, 5` against `F = 5, 7, 11, 18, 25, 34` at m7..m23" (L448-449; repeated L596): d_0 != F at 6 of 6 machines; the text says "discharged by a one-line inequality at every machine" (L449-450) and cites a closed form for d_0, but the inequality itself is not written out in this document.
4. 9.3 table - the word-legal family at J = 4 is empty at m11, m13, m17, m23 and has 62 members at m19 (L619-624; "the emptiness verdicts `Q*_4(23)` and `Q*_5(19)`", L627). mechanism: open.
5. 10.3 - "Excluding wrap-pair members the family's depth-2 slack is positive at every step" (L719-720): 14,616 members, the single failure being the wrap-pair case d_0 = 25, F = 26 (L716-718). mechanism: open for positivity of the slack.

## Construction arguments

1. M0: "`k` is blocked iff some gear divides `6k-1` or `6k+1`; that condition is invariant under `k -> -k`, so the opening set is exactly closed under `k -> -k`. `k = 0` is always an opening, and `P` is odd, so `0` is the involution's only fixed slot." (L78-81). Kernel form: "The mirror EXCHANGES the slot's two members, and blocking is symmetric in them" (L13-14). Complete.
2. M1: "Because `N = prod (q-2)` is odd, `2t = -j (mod N)` has exactly one solution, so **each depth has exactly one self-mirror window**." (L84-86).
3. M3: "Since `k_1 < F` at every machine, the unique self-mirror adjacent pair is never `(F,F)`. Therefore ..." "A "big next to big" event of equal size can never happen exactly once." (L109-116).
4. Antipode: "`6s = 3P + 3`, so the antipodal slot's members are `3P + 2` and `3P + 4` and gear `q` would have to divide `2` or `4`" (L17-19); 7.3: "`s` is a tooth iff `3 = +-1 (mod q)`, i.e. `q | 2` or `q | 4` - impossible for `q >= 5`" (L293-294), "so the maximal gap never occurs exactly once" (L302). Complete.
5. Theorem A: "An affine map preserves `O` iff for every gear it carries the tooth pair `{+-u_q}` onto itself. Adding the two requirements `cu + b = -+u` gives `2b = 0 (mod q)`; `q` is odd so `b = 0`. Then `cu = +-u` ... gives `c = +-1 (mod q)`." (L237-240).
6. Theorem A2: "Anything acting on windows preserves the *circular order* of `Z_P`, and the order-preserving bijections of a cycle are exactly the rotations ..., the reversing ones exactly the reflections" (L248-251) ... "`4u = 0 (mod q)`, impossible" (L253-254). Consequence and
7. Theorem B: "self-mirror iff `x + y = 0 (mod P)`, i.e. iff `2x + g in {P, 2P}`. So it is **centred on the antipode** (`2x+g = P`, forcing `g` odd) or **centred on slot 0** (`2x+g = 2P`, forcing `g` even)." (L269-272). Complete.
8. Theorem C: "an occurrence at `k` is self-mirror iff `2k = -s (mod P)`. `P` is odd, so there is exactly one candidate address." (L306-308). Complete.
9. 7.5: "The exceptional window sits against slot 0 or the antipode, where the gaps are the machine's shortest (`k_1 = 3..10`), so it is **never qualifying**" (L322-324).
10. Theorem D: "The same argument covers **merge kill words** (the old machine's openings and the new gear's teeth are both negation-symmetric)." (L338-340). Complete.
12. 8.4: "only `S = all gears` is an ISOMETRY of `Z_P`: the others permute openings but move distances, so they do not preserve window length and cannot support a length-counting parity argument at all." (L476-478). Ends at the stated negative (L480-483).
14. 9.2, J odd: "its central gap is the one straddling the antipode - and by 7.3 both antipodal slots `(P+-1)/2` are OPENINGS, so that gap has length `1`. For `J >= 3` the central gap is a MIDDLE, so T2 requires `1 = 0` or `1 = +-2u'` ... impossible for `q' >= 5`" (L579-585). J even >= 4: "its two CENTRAL gaps are both equal to `d_0 = o_1` ... Two equal adjacent middles are either both of the same NONZERO class - which T3 forbids - or both padded, which needs `q' | d_0`, impossible since `0 < d_0 < q'`." (L587-591).
15. 9.4: "`R_J` is span-preserving, so the only object it adds to a counting argument over the word-legal family is the QUOTIENT by an involution, of cardinality `|family|/2`; every consequence is therefore the same ONE UNIT" (L637-640).
16. 9.4: "Theorem B forbids a literal word-legal even-`J` palindrome, so an attaining window is never its own mirror image and the attaining set has even cardinality" (L633-635). Complete.
17. 10.1: "`k + t` is blocked by `q` iff `k + t = +-u_q (mod q)`; the tooth pair is closed under negation and `q | P`, so `k + t` is open iff `P - k - t` is open." (L676-678); 10.3: "a search that has found ONE maximiser is provably incomplete and the partner's address is `P - k - s`" (L708-710). Complete.
18. 10.3: "The self-mirror 2-window is `(d_0, d_0)` (8.3), so `F_2 >= 2 d_0` at every symmetric two-tooth sieve" (L713-715).

## The owner's words

none quoted. (The document refers to instructions without quoting or attributing them: "(Reported for the route, not developed here - mandate.)" L331; "the machine instantiation the round-27 handover asked for" L451-452; "Suggested search terms for the manager" L204-205. None is given as the human's words.)

## Open leads

1. Kernel instantiation at a machine: "What is NOT kernel-checked is the INSTANTIATION at a particular machine ... requires composing `mirror_gear`/`mirror_exposed29` with the opening ENUMERATION (the `Periodic.lean` machinery), and that composition is not built ... the project does not yet supply them from a machine." (L55-61). Section 8.3 discharges `hexc` by script and inequality (L440-452); the kernel composition is not reported as built anywhere later in the document.
2. "not yet checked" again at L355, L542, L651, L724.
3. Holt (arXiv 2502.20470): "whether the PARITY corollary and the located odd class appear is the question" (L208-211).
4. The cap-at-one bound the lever needs is never supplied in this document: "Any counting/covering argument that caps the number of `(F,F)` adjacencies at ONE therefore proves there are NONE." (L173-175); "an exact bound "at most one qualifying depth-`j` window exceeds the budget" proves there are none" (L327-329); ""At most one word-legal `J`-window exceeds the budget" therefore proves there are NONE" (L600-602).
5. U10 - "A finer parity must come from something that is not a symmetry of the opening set at all." (L264-265); "its surviving candidate (a) is a free `Z/4` action on a SUBSET OF CONFIGURATIONS"; "**U10 remains open on both candidates.**" (L534-537).
6. "the small observed asymmetry in the round-7 SIDE-word study must therefore come from the L/R labelling, not from position" (L186-188) - an inference; no test reported.
8. J = 2: "the only depth at which the lever needs a hypothesis, and there it is exactly `d_0 != F`" (L594-596); 10.3 ends "the hypothesis `d_0 != F` that the lever needs at `J = 2` is also the depth-2 half's arithmetic input, and on the real machine `d_0` is a closed form." (L720-722). Nothing after this line.
9. One-representative-per-orbit savings stated as available, no run reported: "need only decide ONE WORD PER REVERSE CLASS" (L340-341); "need only visit the orbit representatives" (L520-522); "Every transfer sweep can therefore decide one representative per orbit and copy the verdict." (L701-702).
11. `research/data/gap_pair_hist.csv`: the loader "repairs it and asserts the repair" (L182-183); the file itself is not said to be corrected.
12. "Kernel handoff (proposed, not done): M1 at `j = 1` is a natural Lean target" (L162-164) - the abstract lever was later kernel-checked (L34-51); the machine-level statement falls under f1.
