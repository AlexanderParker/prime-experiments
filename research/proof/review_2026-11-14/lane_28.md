# Lane 28 - reader report (review 2026-11-14)

## Files and line ranges read

READ-STATUS: EVERY LINE IN THE LANE-28 LIST WAS READ. 14 documents, 4,323 lines, each read in full with the
Read tool in the order listed (the three longest in consecutive chunks covering every line). Nothing in the
list was left unread. Nothing outside the list was read (apart from the list file itself,
research/proof/review_2026-11-14/lists/lane_28.txt).

| # | file | range listed | range read |
|---|------|--------------|------------|
| 1 | docs/novel/merge-law.md | 1-214 | 1-214 |
| 2 | docs/novel/mirror-parity-laws.md | 1-726 | 1-726 (chunks 1-250, 250-499, 499-726) |
| 3 | docs/novel/moment-degree-ceiling.md | 1-304 | 1-304 |
| 4 | docs/novel/nilpotent-invariants.md | 1-232 | 1-232 |
| 5 | docs/novel/nontensor-sector.md | 1-211 | 1-211 |
| 6 | docs/novel/old-machine-spectrum.md | 1-491 | 1-491 (chunks 1-250, 250-491) |
| 7 | docs/novel/paired-hlb-cycles.md | 1-354 | 1-354 |
| 8 | docs/novel/paired-holt-recursion.md | 1-187 | 1-187 |
| 9 | docs/novel/paired-jacobsthal-values.md | 1-539 | 1-539 (chunks 1-270, 270-539) |
| 10 | docs/novel/per-j-window-analogues.md | 1-282 | 1-282 |
| 11 | docs/novel/phase-saturation-arity.md | 1-194 | 1-194 |
| 12 | docs/novel/pole-phase-law.md | 1-173 | 1-173 |
| 13 | docs/novel/polignac-cap.md | 1-164 | 1-164 |
| 14 | docs/novel/potential-arity-ladder.md | 1-252 | 1-252 |

Conventions used below.
- Line numbers are source line numbers in the named document ("L39" = line 39). Quotes are verbatim.
- Items are numbered per letter so they can be counted.
- Letter d counts only words the document itself attributes to the human. These fourteen documents quote
  the human nowhere; one (document 8, L107) refers to "The HUMAN DIRECTIVE" without quoting it, and that
  is the single counted item. Instructions, questions and predictions that a document attributes to "the
  manager", "the round's brief", "the seed", "the project" or a lane are listed in parentheses under d for
  traceability and are not counted.
- Under e, classes are (i) refuting instance in the repo's own data, (ii) proved impossible inside the repo,
  (iii) closed by a label, (iv) closed as "a count", (v) dropped without a reason. Where a document's own
  wording does not fit one class cleanly, the wording is quoted and the nearest class is named. No closing
  in these fourteen documents was found worded as "a count"; class (iv) is therefore not used.
- Under g, "Complete" means the document carries the argument to its stated conclusion; otherwise the line
  at which the document itself stops the argument is quoted.

---

## 1. docs/novel/merge-law.md (lines 1-214, whole file)

### a. OBJECTS

1. Machine M(y) - "the set of "gears" q = 5, 7, ..., y (odd primes), acting on slot space: slot k stands for the pair (6k-1, 6k+1), and gear q blocks slot k exactly when k = +-6^{-1} mod q (its two "teeth")" (L5-7).
2. Openings / exposed set E and period P - "The unblocked slots ("openings") repeat with period P = product of the gears" (L7-8); "exposed (opening) set E" (L16).
3. F(M) - "the largest gap between consecutive openings - the paired / twin Jacobsthal function in the 6k+-1 frame" (L8-9).
4. Gap word g_1, g_2, ... - "the cyclic sequence of differences of consecutive openings" (L16-17).
5. Teeth of the new gear - "q' be a prime coprime to P with teeth {c, q'-c} mod q', c = 6^{-1} mod q'" (L17-18).
6. E' (the new exposed set) - "E' = { x in [0, Pq') : x mod P in E, x mod q' not a tooth }" (L18-19).
7. Lap l - "Lap l covers [lP, (l+1)P) and is E with two residue classes mod q' deleted (the teeth as seen from lap l); the deleted pair shifts by -P mod q' per lap" (L21-23).
8. Chain / run of k consecutive openings deleted together, with "padded" and "literal" links - "0 mod q' = both kills on the same tooth, a "padded" link; +-2c mod q' = opposite teeth, a "literal" link" (L27-31).
9. F2(M) - "the largest sum of two adjacent old gaps" (L35).
10. span(w) and FS_max(w; M) - "for a word w (a chain's interior-gap sequence), span(w) = its sum and FS_max(w; M) = the largest sum of the two flanking gaps over occurrences of w in the old gap word" (L35-37).
11. Adjacent frame - "gear 3 included, teeth {o, o+1} mod q, all lengths x3; there the tooth-difference set is {0, +-1} mod q'" (L47-48).
12. Merged window / qualifying spectrum Q_j - "every gap of M+q' is a window sum of old gaps whose interiors are killed (merged window), hence residue-qualifying" (L74-76); "the old machine's `F_2` and qualifying-spectrum scan" (L95).
13. The ladder - "a LADDER of FOUR CONSECUTIVE STEPS, all hypothesis-free (proofs/Ladder.lean ...)" (L83-85), collected as `Ladder.D_ladder` (L92).
14. `f_next` - "Production reimplementation: `rust3/src/machine.rs` `f_next` (returns F(M+q') plus a witness Merge)" (L117-118).

### b. EXACT LAWS

1. (a) Lap structure: "every phase of gear q' occurs in exactly one lap, and **each opening of M is deleted in exactly 2 of the q' laps** (once per tooth)" (L23-25). Status: paper proof, `docs/gear-recursion.md` sections 3-4a (L105-106); "the lap structure and chain-condition exactness are NOT formalised" (L124-125).
2. (b) Chain condition: a run of k consecutive openings is deleted together in some lap iff "the partial sums of the k-1 interior gaps all lie in {0, +-2c} mod q'"; "the condition is exact, not merely necessary" (L27-33). Status: paper proof (L105-106); "verified against the transform in 15 cases spanning gear sets to 19 and added gears to 31 - exact agreement every time" (L111-112); at scale "predicted F(M+q') = 58 (29->31), 88 (31->37), 90/91 (37->41 probes), 92 (q = 53)" (L115-116); not formalised (L124-125).
3. (c) The law: "F(M+q') = max( F2(M),  max over compatible w of [ span(w) + FS_max(w; M) ] )" (L39), "an identity, not a ceiling" (L41). Status: "**PROVED (elementary paper proof) + SCRIPT-VERIFIED (finite, exact); the law itself is not kernel-checked**" (L69-70); "verified exactly at all six consecutive steps 11->13 .. 29->31, and consistent with the padded winner at 31->37" (L113-114).
4. "the word list and compatibility depend on q' mod 210 alone, only occurrences and flanks come from M" (L41-42). Status: cited to constructor.md R21; no separate status given here.
5. "The k = 1 case (no interior gaps, always available) gives F(M+q') >= F2(M) unconditionally." (L44-45). Status: part of the paper-proved law.
6. Same statements "hold verbatim in the adjacent frame" (L47-48). Status: stated; no separate verification cited.
7. Bound form, kernel: `MergeLaw.newgap_le` / `newgap_le_max` / `D_of_qualmax` (proofs/MergeLaw.lean): "`F(M+q') <= max(F2, max_j Q_j)` - merge law + residue necessity, abstract in the machine" (L72-77), with `interior_gap_mod`, `floor_of_mod` (L75-76). Status: "KERNEL-CHECKED since round 21".
8. `Machine23.g23_le` "(every machine-23 gap <= 47)" and `Machine23.D_at_19_23` "((D) at alpha=3, no hypotheses)" (L78-79). Status: kernel.
9. Ladder rungs, kernel, "all hypothesis-free" (L83-90): `Ladder.D_at_11_13` g13 <= 20 = F(11)+13 "(criterion 20, TIGHT)"; `Ladder.D_at_13_17` g17 <= 28 = F(13)+17 (criterion 26); `Ladder.D_at_17_19` g19 <= 37 = F(17)+19 (criterion 35); `Machine23.D_at_19_23` g23 <= 48 = F(19)+23 (criterion 47); collected as `Ladder.D_ladder` (L92).
10. `MergeLaw.newgap_le_step` - "locate both endpoints of a new gap in the old enumeration, check the interior is killed, telescope" (L93-94). Status: kernel.
11. Hypothesis-explicit rungs: `Ladder.D_at_23_29` "(Mechanic's corrected F_2(23)=39, max_j Q_j(23;10)=60, budget 63)" and `Ladder.D_at_37_41` "(F_2(37)=90, max_j Q_j(37;41)=91, budget 129)" (L95-98). Status: kernel, conditional on stated hypotheses.
12. Transform equals direct construction "for four extensions (gears to 7 plus 11, to 11 plus 13, to 13 plus 17, to 17 plus 19), matching not only the maximum but the **entire gap histogram**" (L108-110). Status: script-verified (`research/gear_recursion.py`), 4 cases, 0 exceptions.
13. `rust3` `f_next`: tests `merge_law_matches_known_ladder` (5 ladder steps) and `merge_law_agrees_with_direct_construction` (brute-force cross-check at 4 steps); "24 gearsuite tests green" (L117-120). Status: tested.
14. `proofs/Spectrum.lean` - `merged_eq` ("a merged run of l interior gaps plus two flanks spans exactly l+2 consecutive gaps, i.e. merged length IS a window sum"), `merged_le_spectrum`, `merged_le_of_shallow`; "These formalise "new gap = window sum of old gaps" and F(M+q') <= F_{k_max+1}(M)" (L121-125). Status: kernel-checked fragment.
15. "literal chains have at most 6 members, every gear, forever - constructor.md R20" (L133). Status: cited, no status given in this document.
16. Tolerance theorem (constructor.md R14): the increment statement "F(M+q') - F(M) <= alpha*q'" ... "closes the route for any fixed alpha at the measured scale" (L129-131). Status: cited as a theorem of another document.

### c. UNEXPLAINED REGULARITIES

1. The four ladder rungs each satisfy g_{q'} <= F(M)+q' (L87-90), and only 11->13 is marked "TIGHT" (criterion 20 = bound 20) while the others have criterion below the bound (26/28, 35/37, 47/48). Each rung is a separate kernel scan; no mechanism for the bound holding at every rung is given, and L100-103 records that the law "is ONE-STEP".
2. "the word list and compatibility depend on q' mod 210 alone" (L41-42) - stated with a pointer to constructor.md R21; no mechanism given in this document.
3. "consistent with the padded winner at 31->37" (L113-114) - the winner at 31->37 being a padded chain is stated, not explained here.

### d. OWNER'S WORDS

none

### e. CLOSINGS

1. Chaining the ladder by the merge law alone. "HONEST LIMIT recorded with the ladder: the law is ONE-STEP. It consumes an F_2 and a qualifying spectrum and produces neither, so rungs cannot be chained without a fresh scan of each machine in turn - the merge law alone gives only F_2(23) <= 2*47 = 94 against the 63 the next rung needs." (L100-103). Class: (i) - a numerical instance from the repo's own data is quoted (94 against 63); no impossibility proof is cited.
2. Novelty of the transform itself. "The transform itself (laps + closures + CRT) must be called a known idea in the one-class frame" (L212-213); "**Verdict: PARTIAL OVERLAP** (Holt & Rudd ...)" (L206). Class: (iii) - closed by an outside name (Holt & Rudd; CRT).

### f. LOOSE ENDS

1. "the law itself is not kernel-checked" (L69-70); "The exact-computation form of the law (the full histogram transform) remains paper+script only." (L80-81).
2. "the lap structure and chain-condition exactness are NOT formalised" (L124-125).
3. Rungs above the scannable range are "recorded hypothesis-explicitly" - `Ladder.D_at_23_29`, `Ladder.D_at_37_41` (L95-98); the hypotheses are not discharged in this document.
4. "the one open link (a proved bound on the aggregate increment constant C)" (L144-145).
5. One-tooth specialisation: "the identical argument with one tooth instead of two computes the ordinary Jacobsthal g(p_{k+1}#) from the gap word of p_k# - which, as far as searched, no published algorithm does either" (L138-140; again L148-149). Stated as an implication; no run of it is reported here.
6. "Ziller-Morack Conjecture 6 ... the merge law is a new computational route to its values" (L146-147) - no follow-up in this document.
7. "Polignac gap questions: the same machinery runs for any even difference class (see the project's polignac-cap and twin-percentile entries)" (L150-151) - pointer only.
8. "90/91 (37->41 probes)" (L116) - two values from "probes", not resolved to one here.
9. 31->37 checked only as "consistent with the padded winner" (L114), not listed among the exactly verified steps (L113).

### g. CONSTRUCTION ARGUMENTS

1. "Adding a gear only deletes openings, deletions merge the gaps either side" (L12-13), hence "every new gap is a sum of consecutive old gaps" (L27-28). Carried to: kernel `merged_eq` "merged length IS a window sum" (L121-123). Does not stop.
2. "Since gcd(P, q') = 1 the shift generates, so every phase of gear q' occurs in exactly one lap, and **each opening of M is deleted in exactly 2 of the q' laps**" (L23-25). Stops at: paper proof only - "the lap structure and chain-condition exactness are NOT formalised" (L124-125).
3. "By (a) every run meeting the condition is realised in some lap, so the condition is exact, not merely necessary." (L31-33). Stops at the same line (L124-125).
4. "The k = 1 case (no interior gaps, always available) gives F(M+q') >= F2(M) unconditionally." (L44-45). Complete as stated.
5. "the law is ONE-STEP. It consumes an F_2 and a qualifying spectrum and produces neither, so rungs cannot be chained without a fresh scan of each machine in turn" (L100-102). Exact stopping line: "the merge law alone gives only F_2(23) <= 2*47 = 94 against the 63 the next rung needs." (L102-103).

---

## 2. docs/novel/mirror-parity-laws.md (lines 1-726, whole file)

### a. OBJECTS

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
18. The exception list - "the `(machine, depth)` pairs with `span_self(j) = F_j` exactly, i.e. where `hexc` FAILS" (L425-427).
19. d_0 - "`span_self(2) = 2 * o_1 = 2 * d_0`, twice the FIRST GAP" (L444).
20. Sign involutions sigma_S - "for each subset `S` of the gears, `sigma_S : k_q -> -k_q` for `q in S` (identity elsewhere)" on exposed sets `A_q` (L465-468).
21. CRT transfer supersets - "built by a completely different route (emission from the previous machine, no scan)" (L507-508).
22. Backlog U10 - ""where could a mod-4 lever come from?"" (L526-527).
23. Word-legal windows / family Q*_J - "middles `0` or `+-2u'` mod `q'` with the nonzero classes strictly alternating, padded middles transparent" (L557-559); conditions T2, T3 (L570-572).
24. R_J - "`R_J(t) = -(t + J)  (mod N)`, on addresses `k -> -(k + span)`, on gap words `w -> reverse(w)`, on killing residues `r -> -(r + span)`" (L567-568).
25. Mirror partner of a record window - "`k' = (P - k - s) mod P`" (L669).
26. Transfer coordinates - "`x = k + j P0` with `c_q = -j P0 (mod q)`"; mirror "`(k, c_q)  ->  (P0 - k - s,  (P0 - c_q) mod q)`, marks reversed" (L692-696).
27. Tooth-counterfactual family - "14,616 exhaustively enumerated" members (L715-716).

### b. EXACT LAWS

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
33. 10.3 - on the tooth-counterfactual family "the ONLY member (of 14,616 exhaustively enumerated) at which the depth-2 half of (D), `F_2 <= F + q'`, fails is one where `F_2 = 2 d_0` with `d_0 = 25`, `F = 26`"; "Excluding wrap-pair members the family's depth-2 slack is positive at every step" (L715-720). Status: measured, 14,616 members, 1 exception (`research/d0_family_r30.py`, 13 gates).
34. Census consistency application - "every full-period `ghist` row in `research/data/gap_pair_hist.csv` carries `N-1` gaps, not `N`" (wrap-around gap "`k_1` = 3,3,5,5,5,7,7 at m11..m31") (L178-181). Status: found by the M1/M2 identities; `mirror_cells.load_ghist` "repairs it and asserts the repair" (L182-183).
35. `research/spiral29.py` "re-derives the `j = 1` consequences (`N_2`, `N_3` even ...) independently at m11..m29 including the full-period machine 29 (`N = 214,708,725`)" (L155-157). Status: script.
36. Cited from elsewhere: "the uniform-order theorem caps the alternation at `A_relax <= 5`" (L435-436). Status: cited only.

### c. UNEXPLAINED REGULARITIES

1. 8.2 - "the worst ratio falls monotonically in the machine: 0.913 (m11), 0.750 (m13), 0.750 (m17), 0.660 (m19), 0.600 (m23)" (L436-438). Measured at 5 machines; the reason offered is the "TYPICAL ... about `j * P/N`" versus "MAXIMUM" comparison (L411-414), followed directly by "Measured, exactly" (L415); no proof given.
2. 8.2 - "from m13 upward the lever is available at every depth up to 30" (L433-434): zero exceptions at m13, m17, m19, m23 for j <= 30; measured, no theorem for the even/odd span comparison with F_j (superseded for word-legal windows at J >= 3 by 9.2, L598-602; the F_j version stays a table).
3. "`d_0 = 2, 3, 3, 5, 5, 5` against `F = 5, 7, 11, 18, 25, 34` at m7..m23" (L448-449; repeated L596): d_0 != F at 6 of 6 machines; the text says "discharged by a one-line inequality at every machine" (L449-450) and cites a closed form for d_0, but the inequality itself is not written out in this document.
4. 9.3 table - the word-legal family at J = 4 is empty at m11, m13, m17, m23 and has 62 members at m19 (L619-624; "the emptiness verdicts `Q*_4(23)` and `Q*_5(19)`", L627). No mechanism given in this document.
5. 10.3 - "Excluding wrap-pair members the family's depth-2 slack is positive at every step" (L719-720): 14,616 members, the single failure being the wrap-pair case d_0 = 25, F = 26 (L716-718). No mechanism given for positivity of the slack.
6. 8.5 - the self-mirror word's own multiplicity "is 3 at m7 depth 2 and 1 at m7 depth 4, but nothing forces it odd" (L499-501).

### d. OWNER'S WORDS

none quoted. (The document refers to instructions without quoting or attributing them: "(Reported for the route, not developed here - mandate.)" L331; "the machine instantiation the round-27 handover asked for" L451-452; "Suggested search terms for the manager" L204-205. None is given as the human's words.)

### e. CLOSINGS

1. A lever larger than one unit from symmetries. "**This is a ceiling, not a bonus.** ... the lever "cap at one, parity gives zero" is worth **exactly one unit** - a factor of two in a counting argument, never a factor of four. A finer parity must come from something that is not a symmetry of the opening set at all." (L260-265). Class: (ii) - proved inside the repo, Theorems A and A2 (L228-258).
2. A second mod-2 lever inside (Z/2)^n. "**Conclusion, stated as a negative with its proof: the machine's own symmetry group supplies exactly ONE parity lever.**" (L480-481). Class: (ii) - 8.4 (L465-478).
3. Round-25 phrasing "exactly one word of odd multiplicity". "That is FALSE and my own gate caught it: ... m7 depth 2 has five words of odd multiplicity." (L493-497). Class: (i) - refuting instance quoted.
4. The lever at the F_j target at small machines. Exception list "m7 : j = 3, 7, 9, 11, 14 ... m11 : j = 11" where "`hexc` FAILS ... and the lever is NOT available" (L425-431). Class: (i) - instances quoted.
5. Inequality on F_J or Q*_J from the mirror. "**It yields no inequality on `F_J` or `Q*_J`.**" (L637), "(PROVED for counting arguments over the word-legal family; **JUDGMENT, NOT RESULT** for "no argument of any kind".)" (L645-646); repeated L710-711. Class: (ii) for counting arguments over the word-legal family (cites Theorem A2, L641-642); for "no argument of any kind" the document's own label is "JUDGMENT, NOT RESULT" - no refuting instance and no proof.
6. Section 8.7's claimed closing of half of U10. "**The claim was wrong and is withdrawn.**" (L527); "That is true, and it does not touch U10 ... **U10 remains open on both candidates.**" (L533-537). A closing that was reversed; the line is open again (see f5).
7. Development of the 7.5 lever on the qualifying family. "(Reported for the route, not developed here - mandate.)" (L331). Class: (v) - not developed, the reason given being "mandate"; section 9 later replaces the 66-cell check by a theorem (L553-559).
8. Depth-2 half of (D) on the whole tooth-counterfactual family. "the ONLY member (of 14,616 exhaustively enumerated) at which the depth-2 half of (D), `F_2 <= F + q'`, fails is one where `F_2 = 2 d_0` with `d_0 = 25`, `F = 26`" (L715-718). Class: (i) - refuting instance quoted.
9. Novelty of the j = 1 statement and the involution. "The involution itself is folklore" (L120); "a careful reader of Hagedorn or Ziller-Morack might regard it as immediate" (L134-137). Class: (iii) - outside names.

### f. LOOSE ENDS

1. Kernel instantiation at a machine: "What is NOT kernel-checked is the INSTANTIATION at a particular machine ... requires composing `mirror_gear`/`mirror_exposed29` with the opening ENUMERATION (the `Periodic.lean` machinery), and that composition is not built ... the project does not yet supply them from a machine." (L55-61). Section 8.3 discharges `hexc` by script and inequality (L440-452); the kernel composition is not reported as built anywhere later in the document.
2. Prior-art check: "**Not yet checked** (this lane has no web access)" (L204); "not yet checked" again at L355, L542, L651, L724. "Standing lesson: prior-art checks expire - recheck before publication." (L211-212).
3. Holt (arXiv 2502.20470): "whether the PARITY corollary and the located odd class appear is the question" (L208-211).
4. The cap-at-one bound the lever needs is never supplied in this document: "Any counting/covering argument that caps the number of `(F,F)` adjacencies at ONE therefore proves there are NONE." (L173-175); "an exact bound "at most one qualifying depth-`j` window exceeds the budget" proves there are none" (L327-329); ""At most one word-legal `J`-window exceeds the budget" therefore proves there are NONE" (L600-602).
5. U10 - "A finer parity must come from something that is not a symmetry of the opening set at all." (L264-265); "its surviving candidate (a) is a free `Z/4` action on a SUBSET OF CONFIGURATIONS"; "**U10 remains open on both candidates.**" (L534-537).
6. "the small observed asymmetry in the round-7 SIDE-word study must therefore come from the L/R labelling, not from position" (L186-188) - an inference; no test reported.
7. "JUDGMENT, NOT RESULT for "no argument of any kind"" (L645-646, L710-711) - left as judgment.
8. J = 2: "the only depth at which the lever needs a hypothesis, and there it is exactly `d_0 != F`" (L594-596); 10.3 ends "the hypothesis `d_0 != F` that the lever needs at `J = 2` is also the depth-2 half's arithmetic input, and on the real machine `d_0` is a closed form." (L720-722). Nothing after this line.
9. One-representative-per-orbit savings stated as available, no run reported: "need only decide ONE WORD PER REVERSE CLASS" (L340-341); "need only visit the orbit representatives" (L520-522); "Every transfer sweep can therefore decide one representative per orbit and copy the verdict." (L701-702).
10. "Outside: any primorial-sieve gap census inherits the same parity laws." (L190) - no follow-up.
11. `research/data/gap_pair_hist.csv`: the loader "repairs it and asserts the repair" (L182-183); the file itself is not said to be corrected.
12. "Kernel handoff (proposed, not done): M1 at `j = 1` is a natural Lean target" (L162-164) - the abstract lever was later kernel-checked (L34-51); the machine-level statement falls under f1.

### g. CONSTRUCTION ARGUMENTS

1. M0: "`k` is blocked iff some gear divides `6k-1` or `6k+1`; that condition is invariant under `k -> -k`, so the opening set is exactly closed under `k -> -k`. `k = 0` is always an opening, and `P` is odd, so `0` is the involution's only fixed slot." (L78-81). Kernel form: "The mirror EXCHANGES the slot's two members, and blocking is symmetric in them" (L13-14). Complete.
2. M1: "Because `N = prod (q-2)` is odd, `2t = -j (mod N)` has exactly one solution, so **each depth has exactly one self-mirror window**." (L84-86). Stops at: machine instantiation in the kernel "is not built" (L59-60).
3. M3: "Since `k_1 < F` at every machine, the unique self-mirror adjacent pair is never `(F,F)`. Therefore ..." "A "big next to big" event of equal size can never happen exactly once." (L109-116). Stops at: it needs a cap of ONE on `(F,F)` adjacencies (L173-175), which is not supplied.
4. Antipode: "`6s = 3P + 3`, so the antipodal slot's members are `3P + 2` and `3P + 4` and gear `q` would have to divide `2` or `4`" (L17-19); 7.3: "`s` is a tooth iff `3 = +-1 (mod q)`, i.e. `q | 2` or `q | 4` - impossible for `q >= 5`" (L293-294), "so the maximal gap never occurs exactly once" (L302). Complete.
5. Theorem A: "An affine map preserves `O` iff for every gear it carries the tooth pair `{+-u_q}` onto itself. Adding the two requirements `cu + b = -+u` gives `2b = 0 (mod q)`; `q` is odd so `b = 0`. Then `cu = +-u` ... gives `c = +-1 (mod q)`." (L237-240). Exact stopping line: "Adjacency: brute-forced. []" (L242) - the adjacency clause is a brute-force gate at m11 and m13 (L244-246), not an argument.
6. Theorem A2: "Anything acting on windows preserves the *circular order* of `Z_P`, and the order-preserving bijections of a cycle are exactly the rotations ..., the reversing ones exactly the reflections" (L248-251) ... "`4u = 0 (mod q)`, impossible" (L253-254). Consequence and stopping line: "A finer parity must come from something that is not a symmetry of the opening set at all." (L264-265).
7. Theorem B: "self-mirror iff `x + y = 0 (mod P)`, i.e. iff `2x + g in {P, 2P}`. So it is **centred on the antipode** (`2x+g = P`, forcing `g` odd) or **centred on slot 0** (`2x+g = 2P`, forcing `g` even)." (L269-272). Complete.
8. Theorem C: "an occurrence at `k` is self-mirror iff `2k = -s (mod P)`. `P` is odd, so there is exactly one candidate address." (L306-308). Complete.
9. 7.5: "The exceptional window sits against slot 0 or the antipode, where the gaps are the machine's shortest (`k_1 = 3..10`), so it is **never qualifying**" (L322-324). Stops at: "checked at every ladder rung ... verdict `n` in all 66 cells" (L324-325) and "(Reported for the route, not developed here - mandate.)" (L331).
10. Theorem D: "The same argument covers **merge kill words** (the old machine's openings and the new gear's teeth are both negation-symmetric)." (L338-340). Complete.
11. 8.2: "Because the self-mirror window is centred on a FIXED point of the geometry rather than chosen for its size, its span is a TYPICAL `j`-window span, i.e. about `j * P/N`, while `F_j` is the MAXIMUM over all `N` windows. So the lever should fail only where typical and extremal nearly coincide - small machines." (L411-414). Exact stopping line: "Measured, exactly (`span_self(j) / F_j`):" (L415) - the argument hands over to a table.
12. 8.4: "only `S = all gears` is an ISOMETRY of `Z_P`: the others permute openings but move distances, so they do not preserve window length and cannot support a length-counting parity argument at all." (L476-478). Ends at the stated negative (L480-483).
13. 8.7 (withdrawn): "the sign group is elementary abelian, so every non-identity element has order exactly 2 ..., and the isometries of `Z_P` preserving the opening set are `{k -> +-k}`, of order 2; hence no `Z/4` action can be restricted from the machine's automorphism group." (L528-531). Exact stopping line: "The argument above only rules out the sub-case already covered. **U10 remains open on both candidates.**" (L536-537).
14. 9.2, J odd: "its central gap is the one straddling the antipode - and by 7.3 both antipodal slots `(P+-1)/2` are OPENINGS, so that gap has length `1`. For `J >= 3` the central gap is a MIDDLE, so T2 requires `1 = 0` or `1 = +-2u'` ... impossible for `q' >= 5`" (L579-585). J even >= 4: "its two CENTRAL gaps are both equal to `d_0 = o_1` ... Two equal adjacent middles are either both of the same NONZERO class - which T3 forbids - or both padded, which needs `q' | d_0`, impossible since `0 < d_0 < q'`." (L587-591). Exact stopping line: "*`J = 2`.* There are no middles ... **This is the only depth at which the lever needs a hypothesis, and there it is exactly `d_0 != F`**" (L593-595).
15. 9.4: "`R_J` is span-preserving, so the only object it adds to a counting argument over the word-legal family is the QUOTIENT by an involution, of cardinality `|family|/2`; every consequence is therefore the same ONE UNIT" (L637-640). Exact stopping line: "(PROVED for counting arguments over the word-legal family; **JUDGMENT, NOT RESULT** for "no argument of any kind".)" (L645-646).
16. 9.4: "Theorem B forbids a literal word-legal even-`J` palindrome, so an attaining window is never its own mirror image and the attaining set has even cardinality" (L633-635). Complete.
17. 10.1: "`k + t` is blocked by `q` iff `k + t = +-u_q (mod q)`; the tooth pair is closed under negation and `q | P`, so `k + t` is open iff `P - k - t` is open." (L676-678); 10.3: "a search that has found ONE maximiser is provably incomplete and the partner's address is `P - k - s`" (L708-710). Complete.
18. 10.3: "The self-mirror 2-window is `(d_0, d_0)` (8.3), so `F_2 >= 2 d_0` at every symmetric two-tooth sieve" (L713-715). Exact stopping line: "on the real machine `d_0` is a closed form." (L721-722).

---

## 3. docs/novel/moment-degree-ceiling.md (lines 1-304, whole file)

### a. OBJECTS

1. Covering question and coverable width - "is there a window of W consecutive slots in which every slot is blocked by some gear?" (L51-52); "max coverable width  =  F(M) - 1        (EXACT, not a model)" (L69).
2. A_q(i) - ""gear q blocks slot i"" (L66).
3. Degree-l cut - "any polynomial g of degree <= l in the indicators with 1{union A_q} <= g pointwise" (L71-72).
4. Degree-l relaxation at width W - "keeps, per l-subset of gears, a joint phase distribution, and imposes E[g] >= 1 at every position for every degree-l cut g" (L72-74).
5. Uniform product measure - "every gear's phase independent and uniform" (L59-60).
6. S1(y) - "the expected number of gears blocking a slot, S1(y) = sum_{5<=q<=y} 2/q" (L60-61).
7. Ceiling test - "The relaxation is vacuous at machine M - feasible at every width, integrality gap infinite - as soon as the uniform product measure satisfies every degree-l cut"; equivalently the moments "m_S = prod_{q in S} 2/q extend to SOME distribution nu on {0,1}^gears with nu(empty atom) = 0" (L77-82).
8. Sharp (multivariate) ceiling machine and aggregated ceiling machine - "AGGREGATED ceiling machine (binomial moments only; a LOWER bound on the sharp one - the aggregated relaxation is weaker)" (L90-97).
9. Chain / Kounias cut family and its slope - "s(chain)  =  S1 * prod_{k in chain} (1 - 2/q_k)  +  beta(chain)" (L114-118).
10. Rung width B(y) - "a certificate of width exactly B(y) = F(prev) + y, i.e. an integrality gap no worse than B(y)/F(y)" (L21-22).
11. Consistent degree-l relaxation - "the Sherali-Adams-style consistent hierarchy at that degree" (L44-46).
12. Farkas vector lam - "lam.m > 0 and sum_{S subset x} lam_S <= 0 for every nonempty atom x" (L170-171).
13. Composed Costello-Watts row and its width threshold W_u(y) - "E_uniform[f](y, W)  =  W * Pi(y)  -  Delta(y, W), Pi(y) = prod_{5<=q<=y} (1 - 2/q)" (L285-295).

### b. EXACT LAWS

1. IP exactness - "CRT realises every phase tuple, so max coverable width = F(M) - 1. Asserted against period sieves at machines 7..19." (L161-162).
2. Relaxation validity - "LP infeasibility at W implies F(M) <= W" (L163-164). Status: proved (validity chain (b)).
3. Vacuity criterion - "if the uniform product measure's degree-<=l moments admit a completion nu with nu(empty) = 0, then for every degree-l cut g, E_product[g] = E_nu[g] >= E_nu[1{union}] = 1" (L165-168). Status: proved; "The completion is exhibited as an exact rational vector and all its moments are asserted equal" (L168-169).
4. Sharp ceilings (exact): degree 1 -> 13 "(S1 = 5112/5005 >= 1: the density bound dies)"; degree 2 -> 29 "(bites at 23, vacuous at 29, 31, 37)"; degree 3 and 4 -> ">= 151" (L90-94). Status: "SCRIPT-VERIFIED with EXACT rational arithmetic, both directions" (L3-7).
5. Aggregated ceilings: 1 -> 13; 2 -> 19; 3, 4 -> 151 "(bites at 127, vacuous at 151)"; 5, 6 -> "between 3000 and 5000"; 7, 8 -> "> 12000" (L96-102). Status: exact computation of a relaxation; lower bounds on the sharp ceilings (L185-186).
6. THE DEGREE LAW - "l(y)  ~  2 * S1(y)  ~  4 log log y            (measured, exact points)"; S1 at the aggregated ceiling "1.02 (l=1), 1.24 (l=2), 2.12 (l=3,4), 3.14 (l=5,6)" (L104-108). Status: "a MEASURED law on those lower bounds, not a theorem" (L186-187).
7. Chain slope identity "s = S1 * prod + beta" (L118). Status: "exact closed form" (L114); "asserted equal to the term-by-term chain slope for chains of depth 1..3 at machines 19..37" (L176-177).
8. Chain death machines - "depth t: 0 1 2 3 4 5 6 / dead from y: 13 53 277 1553 13997 156131 > 10^6" (L125-126). Status: "a rigorous death machine for EVERY depth-t chain" (L123).
9. "the chain must reach z ~ exp(sqrt(2A log log y)) - an EXPONENTIALLY higher degree than the sharp requirement 4 log log y" (L130-131). Status: stated.
10. Round 23 (1) - B(y)/F(y) "Measured exactly at the steps 7->11 ... 37->41: 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42"; "asymptotically 1, since B(y)/F(y) = 1 + (y - (F(y) - F(prev)))/F(y) and y/F(y) -> 0" (L22-26). Status: measured exactly at 9 steps; the limit is asserted with that identity.
11. Round 23 (2) - Costello-Watts transferred to the two-teeth machine: "F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322, i.e. 3.2x to 7.5x above the true F, where the dual certificate is at 1.14x-1.82x and proves the rungs" (L37-41). Status: measured (`research/cw_transfer.py`).
12. Round 23 (3) - "every ceiling machine below is also the ceiling machine for the Sherali-Adams-style consistent hierarchy at that degree. Consistency buys WIDTH, not MACHINES." (L42-47). Status: argued (product measure is a feasible point).
13. "aggregated-BITES implies sharp-bites (asserted at every machine where both are computed), but aggregated-VACUOUS does not prove sharp-vacuous" (L183-185).
14. "for weights 4/(q_i q_j) the maximum spanning tree is the star at the smallest gear, so Hunter-Worsley collapses to Kounias with k = 5 here" (L253-255). Status: "Noted in passing".
15. Round 25 - composed Costello-Watts row: "E_uniform[f](y, W)  =  W * Pi(y)  -  Delta(y, W) ... Delta >= 0, Delta = o(W)"; "NO CEILING MACHINE AT ALL - only a width threshold W_u(y), exactly 10 / 48 / 83 / 135 / 211 / 362 / 558 at y = 29 / 31 / 37 / 41 / 43 / 47 / 53" (L290-296). Status: closed form; "proof of the identity ... in `product-measure-frontier.md`" (L297-299).
16. "its Farkas extraction is itself checked on 400 random systems with exact verification of every certificate" (L156-158). Status: script check of the LP core.
17. Cited measurement: "the arity Constructor measured going 3 (m19/23) -> 4 (m29)" (L198-199).

### c. UNEXPLAINED REGULARITIES

1. The constant in the degree law: "l ~ 2 S1 is a MEASURED law on those lower bounds, not a theorem" (L186-187); "measured c ~ 2" (L220). Four measured points (L105).
2. B(y)/F(y): "After the first step it never again exceeds 1.48 and it dips to 1.08 at 31->37 - it is NOT monotone" (L24-25). The dip at 31->37 has no reason given.
3. The aggregated ceiling is listed jointly for degrees "3, 4", "5, 6", "7, 8" (L100-102), and S1 at the ceiling jointly for "(l=3,4)", "(l=5,6)" (L105). No reason for the pairing is stated.
4. "the aggregated relaxation goes vacuous for every l tested, which is necessary but not sufficient" (L218-219).

### d. OWNER'S WORDS

none attributed to the human. (Two prompts are quoted without attribution: "The seed's "the moment degree needed grows with the machine" is right, but the growth rate it exhibits is an artefact of the chain family, not of the problem." L132-134; "the round-22 spine question "does the truncation arity stabilise?": IT DOES NOT" L196-197.)

### e. CLOSINGS

1. Fixed-degree LP certificates as a general vehicle for (D). "This is a NEGATIVE result with a proof: it closes a route with a reason." (L11); "It closes, with a reason, the hope that LP duality over the covering IP is a general vehicle for (D). Any certificate of fixed arity has a computable last machine." (L194-196). Class: (ii) for degrees 1 and 2 (exact rational feasible point, L5-7, L91-92). For higher degrees the document itself says: "There is no proof here that every fixed degree l eventually goes sharp-vacuous; that is established degree by degree (done for l = 1 and l = 2)." (L187-189); the general statement rests on the measured degree law (L186-187). The mechanism is named by outside labels: "the reason is Mertens" (L60), "this IS the covering-dual form of the reason Brun's pure sieve must let its truncation level grow" (L138-140).
2. "does the truncation arity stabilise?": "IT DOES NOT" (L197). Class: same basis as e1 - measured law plus exact results at l = 1, 2.
3. The chain / Kounias family. "every fixed chain dies once S1 is large enough" (L121), death-machine table (L125-126). Class: (ii) - closed form, "rigorous" (L123).
4. Fixed-degree certificates for (D) rungs specifically. "the rung-proving range ends FAR below the vacuity ceiling. Degree 2 is vacuous only from machine 29, but its rung-proving range ends much earlier." (L27-29). Class: (i) - measured ratios quoted (L23); the machine where the range ends is not quoted.
5. Costello-Watts as a route on this problem. "that escape hatch is nevertheless FAR weaker than the dual certificate on this problem: F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322, i.e. 3.2x to 7.5x above the true F" (L37-41). Class: (i) - instances quoted.
6. Novelty of the mechanism. "Nothing in the MECHANISM is new." (L142); "VERDICT: PARTIAL OVERLAP. The machinery (Boole-Bonferroni LP, Kounias / Hunter cuts, Brun truncation growth) is all classical" (L270-271). Class: (iii).
7. Scope restriction placed on closing 1 (not a new closing): the recursive row "has NO CEILING MACHINE AT ALL" (L294); "it governs the moment families, and it does not govern this one" (L304); round 23: "the ceiling closes the fixed-degree LP route and Costello-Watts is the escape hatch from it" (L35-37).

### f. LOOSE ENDS

1. "Open: is the sharp ceiling machine finite for EVERY degree l? (Verified for l = 1, 2; the aggregated relaxation goes vacuous for every l tested, which is necessary but not sufficient.)" (L217-219).
2. "Open: the exact asymptotic constant in l(y) ~ c * S1(y); measured c ~ 2." (L220).
3. Sharp ceiling for degrees 3 and 4 known only as ">= 151" (L93-94); "The sharp (multivariate) ceiling test costs 2^n, so it is computed only to y = 37 (n = 10)." (L181-182).
4. Aggregated ceilings not pinned: "5, 6     between 3000 and 5000"; "7, 8     > 12000" (L101-102); chain depth 6 "> 10^6" (L126).
5. "its rung-proving range ends much earlier" (L28-29) - the machine is not given here.
6. "NOT independently confirmed." (L276).
7. "a degree-10 certificate would still be reaching machines around y = 10^6" (L111-112) - extrapolation, no follow-up.
8. "It gives a cheap pre-flight check for any future certificate scheme of this type: compute S1(y), read off the degree it must carry." (L202-203) - no use reported.
9. "the STAR-k family that pushes the threshold down, in `product-measure-frontier.md`" (L298-299) - pointer only.

### g. CONSTRUCTION ARGUMENTS

1. "By CRT, choosing the window position is exactly choosing one phase per gear independently, so max coverable width  =  F(M) - 1 (EXACT, not a model)." (L66-69). Complete.
2. "the expected number of gears blocking a slot, S1(y) = sum_{5<=q<=y} 2/q, diverges, so low-order inclusion-exclusion overshoots 1 and every degree-l inequality is satisfied with room to spare." (L60-63). Exact stopping line: "There is no proof here that every fixed degree l eventually goes sharp-vacuous; that is established degree by degree (done for l = 1 and l = 2)." (L187-189).
3. "Because a cut is a pointwise inequality, that happens exactly when the product measure's degree-<=l coverage moments ... extend to SOME distribution nu ... with nu(empty atom) = 0." (L79-82). Complete (validity chain (c), L165-169).
4. Chain family: "beta depends only on the chain, not on the machine - so the slope is AFFINE in S1 and every fixed chain dies once S1 is large enough. Because beta >= 0 and (1 - 2/q) increases in q, s >= S1 * prod_{t smallest gears}" (L120-123). Complete.
5. Rungs: "B(y)/F(y) = 1 + (y - (F(y) - F(prev)))/F(y) and y/F(y) -> 0. So the certificate must be near-tight at every step, and the rung-proving range ends FAR below the vacuity ceiling." (L26-28). Stops at L28-29 ("ends much earlier", no machine named).
6. Costello-Watts: "its pair term is the EXACT survivor count of a smaller machine, obtained by recursion, so its effective degree is unbounded. The ceiling therefore does not apply to it" (L33-35). Stops at the measured weakness (L37-41).
7. Consistency: "The uniform product measure is a global distribution, hence a feasible point of the CONSISTENT degree-l relaxation too, so every ceiling machine below is also the ceiling machine for the ... consistent hierarchy at that degree." (L43-46). Complete.
8. "a mechanism whose required arity grows cannot be a fixed rule." (L201). Stated; no further step.
9. Recursive row: "its margin is positive at EVERY machine once the width is large enough. It therefore has NO CEILING MACHINE AT ALL - only a width threshold W_u(y)" (L293-294). Stops at: "Details, proof of the identity, and the STAR-k family ... in `product-measure-frontier.md`." (L297-299).

---

## 4. docs/novel/nilpotent-invariants.md (lines 1-232, whole file)

### a. OBJECTS

1. Blocked walk N - "with `S` the slot shift and `B = diag(blocked)`, the blocked walk `N = BS` satisfies `N^n = diag(v_n) S^n` and `N^F = 0`, where `F = F(M)` is the machine's maximal gap" (L14-16).
2. Jordan decomposition - "a direct sum of nilpotent Jordan blocks, one block of size `g` for each gap of `g` slots: N ≅ ⊕_g J_g^{⊕ W_1(g)}" (L26-29).
3. Rank ladder - "rank(N^n) = Σ_g W_1(g) (g-n)_+ (the gap histogram's TAIL SUM)" (L36); "`r_L = rank(N^L)`" (L121).
4. Hermitian A = N + N^T - "a disjoint union of PATH graphs `P_g`" (L49-50).
5. Norm cliff - "‖N^n‖_op = 1 for every n < F, = 0 for n ≥ F" (L59).
6. Numerical radius w(N) - "max_{‖x‖=1} |⟨Nx, x⟩|" (L71).
7. Pseudospectral radius r_ε(N) and resolvent norm (L84-86).
8. Potential h - "`h : Z_P → R` with (*) h(k) - h(k-1) ≥ 1 for every BLOCKED slot k" (L95-97); osc(h) (L100).
9. Multiplicative certificate - "`w = exp(h/t)` ... a SCHUR TEST on `A`"; "`β = max_{k blocked} w_{k-1}/w_k`, `κ = max w / min w`" (L101-105).
10. Kernel flag - "`ker N ⊂ ker N^2 ⊂ …` is a nested family of SUBSETS of `Z_P`" (L110-111).
11. m_t(L) - "counts closed `2t`-walks on `Z` of range `L`" (L120-121).
12. Δ on the merge step - "the edges whose right endpoint is newly blocked by `q'`" (L127-128).

### b. EXACT LAWS

1. THEOREM (JORDAN = GAP HISTOGRAM) - "N ≅ ⊕_g J_g^{⊕ W_1(g)}"; "#{Jordan blocks of size exactly L} = W_1(L), largest block = F" (L25-37). Status: PROVED (L157); script: exact integers at machines 11/13/17/19, "the explicit permutation is built at machines 11 and 13 and the permuted matrix asserted EQUAL to `⊕_g J_g` entry by entry" (L163-166).
2. COROLLARY (INVARIANT COMPLETENESS) - "Every UNITARY INVARIANT of `N` is a function of the gap histogram `W_1` alone" (L39-42). Status: PROVED, "a corollary of unitary equivalence" (L157-158).
3. Path decomposition upgrade - "the Hermitian `A = N + N^T` being a disjoint union of PATH graphs `P_g` is exactly the symmetrised shadow of this Jordan decomposition" (L48-51).
4. (a) Norm cliff - "‖N^n‖_op = 1 for every n < F, = 0 for n ≥ F, ‖N^n‖_{S_p} = rank(N^n)^{1/p}"; "any envelope `‖N^n‖ ≤ C λ^n` with `λ < 1` forces `C ≥ λ^{1-F}`" (L56-65). Status: PROVED; script at machine 11, all n (L167-168).
5. (b) Numerical radius - "w(N) = ... = cos( π / (F+1) )   EXACTLY, F = π / arccos( w(N) ) - 1" (L71-72). Status: PROVED; script: "direction-independence ... to 6.7e-16 at machine 11"; Schur test "to 1e-9 at every machine" 11-19 (L169-172).
6. (c) Pseudospectrum - "‖(zI - N)^{-1}‖ = |z|^{-F} (1 + O(|z|)), r_ε(N) = ε^{1/F} (1 + o(1)), F = lim_{ε→0} log(1/ε) / log(1/r_ε)" (L84-86). Status: PROVED; script: "25.782, 25.107, 25.005 at machine 19 for `ε = 1e-6, 1e-12, 1e-24`" (L173-176).
7. Dequantisation - "`t · log ‖(zI-N)^{-1}‖ → F`. So THE (+,×) RESOLVENT COMPUTES THE (max,+) LONGEST PATH" (L88-90). Status: stated as consequence of (c).
8. (d) Potential bound - "`F ≤ 1 + osc(h)`, and it is TIGHT: `h(k) =` (distance back to the previous opening) achieves `osc = F - 1` exactly"; "`F ≤ 1 + log κ(w) / log(1/β(w))`" (L99-104). Status: PROVED (L160); script: "the additive and multiplicative certificates both asserted EXACTLY equal to `F` at machines 11-19" (L177-178).
9. (e) Kernel - "`ker N^n` is a COORDINATE subspace"; "`dim ker N^n` asserted equal to `P - Σ_g W_1(g)(g-n)_+`, and the kernel asserted to be a coordinate subspace at machine 11" (L109-110, L179-180).
10. (f) Moments reduce - "`tr(A^{2t}) = Σ_L m_t(L) r_L`"; "Verified `t = 1..6` at machine 11" (L120-123). Status: PROVED identity (L160) + script.
11. (f) Weyl on the merge step - "Measured: the longest run of consecutive newly-blocked slots is 1 at every step 11→13, 13→17, 17→19, 19→23, so `λ_max(Δ) = 1` and the Weyl bound is `2cos(π/(F_old+1)) + 1 = 2.85, 2.93, 2.97, 2.99 > 2`" (L128-131). Status: measured at 4 steps, 0 exceptions.

### c. UNEXPLAINED REGULARITIES

1. "the longest run of consecutive newly-blocked slots is 1 at every step 11→13, 13→17, 17→19, 19→23" (L128-130) - measured at 4 steps with no exception; no mechanism given.

### d. OWNER'S WORDS

none attributed to the human. (A brief is quoted without attribution: "answering the round's brief "when the spectrum is empty, what carries the information?"" L8-9; "The natural next question - which the round-23 brief asked - is what the OTHER operator invariants see there" L17-20. Followed through in this document: answer is the Jordan theorem and the potential, L190-193.)

### e. CLOSINGS

1. Operator invariants as a bound on F. "Nothing in the operator's invariant world carries information the histogram does not already carry - so no operator invariant can bound `F` except circularly." (L43-45). Class: (ii) - Jordan theorem and corollary (L25-46).
2. Analytic decay-rate frames. "THE WHOLE OF `F` SITS IN THE CONSTANT. That is a precise reason why every analytic decay-rate frame the project has tried has stalled." (L64-66). Class: (ii).
3. Trace/moment/exponential-sum attack on λ_max(A). "every trace/moment - equivalently every exponential-sum - attack on `λ_max(A)` is a POSITIVE combination of the `r_L` ladder ... No new information." (L123-126). Class: (ii) - identity proved (L160), verified t = 1..6 at machine 11.
4. Weyl perturbation across the merge step. "vacuous at every step" (L131-132). Class: (i) - numbers quoted "2.85, 2.93, 2.97, 2.99 > 2".
5. The round-23 brief. "it closes the round-23 brief with a theorem: ... the only non-circular frame is a CERTIFICATE (the potential)" (L190-193). Class: (ii).

### f. LOOSE ENDS

1. "Open here: does the numerical-radius SDP admit any tensor-structured dual certificate at all (the arity ladder measures exactly this)" (L215-216).
2. "and does a bound proved in the max-plus semiring dequantise to a usable resolvent bound." (L216-217).
3. "a bound proved in any one of them transfers by dequantisation" (L199) - no instance given.
4. "it is SDP-representable and every upper bound on it has a dual certificate. This is the one classical invariant that converts the maximal gap from a combinatorial extremum into an optimisation with a proof direction." (L75-78) - no certificate built here.
5. "only its ARITY can fail, which is the subject of `potential-arity-ladder.md`" (L106-107) - pointer.
6. Prior-art check "NOT YET CHECKED" (L9); "Not yet checked (agent without web access)" (L221).

### g. CONSTRUCTION ARGUMENTS

1. "`N e_k = b(k+1) e_{k+1}`, so the directed graph of `N` is the disjoint union of the chains of consecutive blocked slots; between openings at `m` and `m+g` the chain is `m → m+1 → … → m+g-1 → 0`, a single Jordan block of size `g`." (L31-34). Complete.
2. "Every UNITARY INVARIANT of `N` is a function of the gap histogram `W_1` alone ... so no operator invariant can bound `F` except circularly." (L39-45). Exact stopping line: "A certificate is not a unitary invariant." (L94).
3. "`N^n = diag(v_n) S^n` is a PARTIAL ISOMETRY: its singular values are `0/1` ... A step function: there is NO decay rate to estimate" (L56-62). Ends at "THE WHOLE OF `F` SITS IN THE CONSTANT" (L64-65).
4. "`h` increases by at least `L` along any run of `L` blocked slots, so `F ≤ 1 + osc(h)`, and it is TIGHT" (L99-100). Exact stopping line: "The certificate frame loses NOTHING - only its ARITY can fail, which is the subject of `potential-arity-ladder.md`." (L106-107).
5. "`ker N^n` is a COORDINATE subspace ... Its DIMENSIONS are histogram tail sums - unitary data, circular - while its POSITION relative to the CRT gear tensor basis is not a unitary invariant at all." (L109-113). Exact stopping line: "the growth is the ALIGNMENT OF THE KERNEL FLAG WITH THE GEAR TENSOR BASIS." (L116-117).
6. "a closed walk's support is an interval, so it demands exactly an `L`-run of blocked slots" (L121-122). Ends at "No new information." (L125-126).
7. "The merge step's content is WHICH edges are added, never how many." (L132). Ends there.

---

## 5. docs/novel/nontensor-sector.md (lines 1-211, whole file)

### a. OBJECTS

1. Blocking B - "The one object that is NOT a product is BLOCKING, B = I - (x)_q E_q - the complement of a product" (L13-14).
2. Schmidt rank across a cut - "For a bipartition of the gears G1 | G2 (d1 = prod G1, d2 = prod G2, d1 d2 = P), CRT makes any function on Z_P a d1 x d2 matrix. Its rank is the SCHMIDT RANK across that cut" (L24-26).
3. Tensor-rank lower bound - "max over cuts of the Schmidt rank is a certified LOWER BOUND on the tensor rank over the full m-fold gear partition" (L28-30); table "TR_low" (L103-104).
4. Blocking vector - "b = 1 - (x)_q e_q", reshaped as "J - x y^T with J = 1 1^T, x = (x)_{G1} e_q, y = (x)_{G2} e_q" (L33-35).
5. Merge cut - "Cut off the TOP gear q'. Then V[r, k] = prod over i with (k+i) OPEN in the old machine of [ r+i in T_q' ]" (L46-48).
6. Singleton classes and literal pairs - "the vectors 1_{T - i} (one per realised singleton class), and single basis vectors e_r (one per realised literal pair, i.e. per offset difference +-2u' mod q')" (L53-55).
7. Window indicator - "v_n(k) = prod_{i<n} b(k+i),   F(M) = min{ n : v_n == 0 }" (L67).
8. rank_n profile - "The profile in between is the size of the sector at depth n" (L71-72).
9. Corridor cut - "the FIXED corridor cut {5,7} (d1 = 35 for every machine)" (L75).

### b. EXACT LAWS

1. RESULT 1 - "SCHMIDT RANK OF B = 2 EXACTLY, at every cut, at every machine, while the exposure E_M has rank 1 at every cut. Likewise BS = (x)S_q - (x)(E_q S_q) has operator Schmidt rank exactly 2." (L38-41). Status: PROVED "(two lines, above)" (L147); "asserted at machines 11/13/17 over ALL bipartitions (3, 7, 15 cuts)" (L150-151).
2. RESULT 2 - "rank_n(merge cut) = [n < F_old] + #singleton classes + #literal pairs <= 2n + 1" (L57-58). Status: structure PROVED "(|T| = 2 forces |O| <= 2 for n <= q')" (L147-148); "VERIFIED EXACTLY (measured rank == predicted rank at every row) at machines 11/13/17/19/23 for all n <= min(14, q')" (L60-61).
3. "rank_n <= min(2^n, d1, d2), with rank_1 = 2 and rank_F = 0" (L71). Status: PROVED (L148).
4. "(BS)^n = diag(v_n) S^n" (L69), "NILPOTENT, spectrum {0} at every depth" (L114).
5. RESULT 3, corridor cut - "the peak rank is 15, 26, 33, 35 at machines 13, 17, 19, 23 (at depths 6, 8, 10, 11) - it SATURATES the cut" (L75-77). Status: measured, "exact mod-p ranks at two primes, agreeing" (L72-73).
6. RESULT 3, all cuts - "AT EVERY FIXED CUT the peak rank rises from machine 19 to machine 23, and five cuts become FULL" with the 13-row table (L78-95). Status: measured, 13 cuts, 0 exceptions to "rises".
7. RESULT 3, single-gear cuts - "every SINGLE-GEAR cut is already FULL from machine 17 on (peak rank 5/5, 7/7, 11/11, 13/13, 17/17 at m17; and 19/19 as well at m19), while at machine 11 only the gear-5 cut is full" (L97-100). Status: measured.
8. "machine 11 13 17 19 23 / TR_low 6 17 54 161 326" (L103-104). Status: measured, certified lower bounds.
9. VERDICT - "the tensor rank of the deep window indicator grows at least like the largest available cut, ~ sqrt(P) = exp(Theta(y))" (L106-109). Status: "MEASURED (not proved): that the peak rank keeps saturating the cut, hence the sqrt(P) growth statement. Five machines" (L159-161).
10. "F(M) recovered as the depth where v_n vanishes: 7, 11, 18, 25, 34 at machines 11/13/17/19/23, asserted against the known ladder" (L157-158).
11. Cited: "the tropical 2-point boundary (r20 R37), the operator counting boundary (Constructor R41: no function of the marginal data bounds the index of the sum), and the bounded-moment LP that never bites (Lateral r21, margins 1e1..1e10 and growing)" (L118-121); "Constructor's independently measured truncation arity (3-point at 19/23, 4-point at 29)" (L171-172). Status: cited only.

### c. UNEXPLAINED REGULARITIES

1. "AT EVERY FIXED CUT the peak rank rises from machine 19 to machine 23" (L78) - 13 of 13 cuts; no mechanism given.
2. "saturation arrives cut by cut as the machine grows" (L99-100) - single-gear cuts full from m17, only gear 5 full at m11; no mechanism given.
3. Corridor-cut peak depths "6, 8, 10, 11" at machines 13, 17, 19, 23 (L76-77) - listed, not explained.
4. "Measured peaks reach 35/35 at {5,7} but only 326/391 at {17,23}; the deficit's law is unknown." (L196-197).

### d. OWNER'S WORDS

none attributed to the human. (A question is given without attribution: "The round-22 spine question was: HOW BIG is that non-factoring part, and DOES IT GROW WITH THE MACHINE?" L17-18. Followed through: Results 1-3, verdict L106-111.)

### e. CLOSINGS

1. Fixed-arity rules for (D). "NO FIXED-ARITY RULE can exist for the window/realizability content of (D): the joint information that must cross a gear cut at window depth grows with the machine." (L169-171); "An ARITY-FREE generator is therefore the only surviving vehicle" (L174). Basis as stated by the document: "MEASURED (not proved)" at five machines (L159-161); section 5 says the growth statement "is what makes fixed-arity relaxations provably insufficient - it does not by itself bound anything" (L192-194). Class: not (ii); the support is the repo's own measured rank table (L82-95, L103-104) - nearest (i).
2. Bounded-order spectral, moment and transfer-matrix methods. "That is a precise statement of why bounded-order spectral, moment, and transfer-matrix methods cannot see the Jacobsthal-type maximal gap." (L141-143); "That is the same wall three independent frames already hit" (L117-121). Class: same measured basis as e1, plus reference to earlier internal stops (r20 R37, Constructor R41, Lateral r21).
3. Depth 1 as the seat of the difficulty. "It does not grow. The difficulty of F is therefore not dimensional at depth 1." (L42-43). Class: (ii) - Result 1 proved.

### f. LOOSE ENDS

1. "Open here: is rank_n = min(2^n, d1, d2) exactly in a range of n, i.e. is the sector GENERICALLY full? Measured peaks reach 35/35 at {5,7} but only 326/391 at {17,23}; the deficit's law is unknown." (L194-197).
2. "MEASURED (not proved): that the peak rank keeps saturating the cut, hence the sqrt(P) growth statement. Five machines; the cut cap d1 <= 400 is a compute limit, not a mathematical one." (L159-161).
3. "Practical: the rank profile is a new cheap diagnostic. rank_n = 0 is exactly F <= n, and the profile's peak location and height are computable from position laws alone, with no period scan beyond the sieve." (L181-183) - no use reported.
4. Machine-23 run: "depths 1-6 are marked "." there because the support exceeded the 6e6 build cap" (L162-164).
5. Prior-art check "NOT YET CHECKED" (L6-7, L201); "the Schmidt rank across a cut is exactly the nondeterministic communication rank of the window predicate, which may be the literature's name for this object" (L207-209).
6. Cuts not yet full at m23 (e.g. {7,13} 86/91, {5,7,11} 201/385; L86-95) - no later statement.

### g. CONSTRUCTION ARGUMENTS

1. "Everything the machine can compute gear by gear is a tensor (Kronecker) product over the gears ... The one object that is NOT a product is BLOCKING, B = I - (x)_q E_q - the complement of a product - and that single failure to factor is where F(M), requirement (D), and Wall V all live" (L11-16). Framing; continues in Results 1-3.
2. Result 1: "Both x and y are non-constant 0/1 vectors (every gear has teeth and exposure), so SCHMIDT RANK OF B = 2 EXACTLY" (L35-38). Ends at "It does not grow. The difficulty of F is therefore not dimensional at depth 1." (L42-43).
3. Result 2: "the column depends ONLY on the old machine's opening pattern O inside the window, which is the merge law's own content. Since |T_q'| = 2, for n <= q' the column VANISHES unless |O| <= 2" (L50-52). Ends at "The MERGE DIRECTION IS FIXED-ARITY, and this is a structural reason why the merge law is a theorem at all." (L61-62). Scope: n <= q'.
4. Result 3: "Inclusion-exclusion gives v_n = sum_{I subset [n]} (-1)^{|I|} (x)_q (prod_{i in I} e_q(.+i)), so rank_n <= min(2^n, d1, d2)" (L69-71). Exact stopping line: "The profile in between is the size of the sector at depth n. Measured" (L71-72); status line "MEASURED (not proved)" (L159).
5. "a bounded answer means a fixed-arity rule exists, and an unbounded one means only an arity-free generator (nilpotency) can work" (L18-20), concluded at L169-177. Stops on the measured growth (L159-161).
6. "The growth is carried by (BS)^n = diag(v_n) S^n - which is NILPOTENT, spectrum {0} at every depth ... So the direction in which the sector grows is exactly the direction that has no spectrum, no eigenvalues, and no bounded-order correlation signature." (L113-117). Exact stopping line: "That is the same wall three independent frames already hit" (L117-118).
7. "adding a gear is cheap, reading a machine's own joint structure is not" (L179-180). Ends there.

---

## 6. docs/novel/old-machine-spectrum.md (lines 1-491, whole file)

### a. OBJECTS

1. Laps - "the new period consists of q' "laps" of the old one, each lap being the old opening set with two residue classes mod q' deleted; which two shifts from lap to lap and every phase occurs in exactly one lap" (L10-13).
2. Phase tuple - "a window of the old machine plus a TUPLE of r phases, one per new gear, all r free and independent" (L14-15).
3. F_j(M) - "largest sum of j consecutive gaps" (L23).
4. Qualifying spectrum - "Q_J(M; a) = max sum of J consecutive gaps whose J-2 MIDDLE gaps are all >= a (the qualifying spectrum; the interior floor a = 2u'' = 2*round(q''/6) is the residue necessity threshold of the gear after next)" (L25-28).
5. M' and P' - "M' = M + q_1 + ... + q_r, with period P' = P * q_1 * ... * q_r" (L28-29).
6. Q^[J](M) - "Formalist's round-22 construct Q^[J](M) drops the survival requirement on the marked openings and on the endpoints, keeping only "every unmarked interior is killed"" (L57-59).
7. Survival regimes - "R0 (no survival = the round-22 relaxation), R1 (endpoints survive), R2 (endpoints and marks survive = Corollary A)" (L95-97).
8. S(m) - "the true minimum survivor count S(m)" (L126).
9. Span cap - "windows longer than the cap are not examined, so a certification is conditional on "no admissible window of span above the cap"" (L130-132).
10. Budget - "budget F(new)+q''" (L64); "max_J Q_J(M; 2u') <= F(M) + q'" (L241).
11. Dictionary transfer and order-m closure - "walking its ORDER-m CLOSURE (every contiguous m-window of the walk realised) against the free phase yields a certified SUPERSET of machine (M+q')'s m-tuple dictionary" (L213-216).
12. Word-legal criterion Q*_J - "max span of a J-gap window of machine M whose J-2 middle gaps g_1..g_{J-2} satisfy (i) g_i mod q' in V = {0, +s, -s}, s = 2u' mod q', and (ii) the induced letter word (0 / +1 / -1) has prefix-sum range <= 1 ... i.e. the middle gaps form a KILL WORD" (L260-265).
13. k_win, k_max, A_kill - "a chain of k kills merges k+1 gaps" (L298-299); "the merge law consumes depths j <= k_max + 1" (L340-341); "A_kill(47->53) = 5 EXACT - the first 5-chain anywhere in the project" (L336).
14. Kleene star form - "Constructor's qualmax_J = LAYER J-2 OF THE KLEENE STAR K* (R46, round 22)"; "F(M + q')  =  L (x) K* (x) R" (L350-355).
15. Descending-band sweep - "a run seeded at `lo` with span cap `hi` answers exactly "the largest word-legal span in (lo, hi], or lo if none", and bands run in descending order stop at the first non-empty one" (L471-473).
16. Candidate increment law - "F(M+q') - F_2(M) <= min(2u', q'-2u')" (L466).

### b. EXACT LAWS

1. THEOREM (lap-phase transfer) - "k is an opening of M' iff k mod P is an opening of M and, for each i, k mod q_i is not a tooth of q_i" (L31-37). Status: "PROVED (elementary, above)" (L91).
2. COROLLARY A (exact qualifying spectrum from below) (L39-46). Status: proved; R2 "asserted at 11->13, 13->17, 17->19, 19->23, 23->29" against known exact Q_J (L97-100).
3. COROLLARY B - "F_{r+1}(M) <= F(M + q_1 + ... + q_r)" (L48-52). Status: proved; "asserted at all 32 (M, j) pairs where both sides are known exactly ... All pass; one attained with equality (F_2(17) = 25 = F(19)); tightest non-equality F_2(37) = 90 vs F(41) = 91" (L137-139).
4. Certified upper bound "Q_J(M') <= Q^[J](M)" and "THE RELAXATION IS EMPIRICALLY FREE": "Measured over five steps (11->13, 13->17, 17->19, 19->23, 23->29) and every depth J = 2..7 - 30 of 30 entries - the relaxation is not merely tight, it is EQUAL" (L57-74). Status: measured, 30 entries, 0 exceptions.
5. r >= 2 transfer table - max_J Q_J: 71 (budget 74) at Q_J(29;10); 91 (95) at Q_J(31;12); 114 (129) at Q_J(37;14); 132 (134) at Q_J(41;14) (L112-116). Anchors: "the r = 2 row reproduces machine 31's full-period ladder 68/85/90/91/90/88 entrywise; the r = 3 row reproduces ... F_2(37) = 90 and F_3(37) = 97" (L118-122). Status: script-verified, witnesses CRT'd and asserted at the target machine (L105-110).
6. Soundness trap - "with r >= 2 gears that bound is not monotone in the window length ... the correct stop is on the RUNNING MAXIMUM of the lower bound" (L123-129).
7. Controls - "295,763 (window, phase, J) triples at machines 19 and 23 ... asserted equal to the scan's" (L133-136).
8. Free caps - "F_2(41) <= F(43) = 103, F_3(41) <= F(47) <= F(53) = 145, F_2(47) <= 145"; "PINS F_2(41) = 103 with no descent at all" (L151-154).
9. Word-free criterion failures - "43->47: max_J Q_J(43;16) = 152 vs budget F(43)+47 = 150, witness Q_7 >= 152 at machine-43 address k = 110,350,776,715,218, gaps [35,20,20,17,20,17,23]; 47->53: max_J Q_J(47;18) = 177 vs budget F(47)+53 = 171, witness Q_7 >= 177 at machine-47 address k = 41,120,916,229,562,503, gaps [14,20,36,19,20,45,23]" (L162-165). Status: exact failures, witnesses asserted at the target machine.
10. 7(a) floor-1 transfer - "Q_J(M'; 1) = F_J(M')"; "F_2, F_3(31) = 68, 85 (exact match, 181 s)"; "F_2, F_3(37) = 90, 97 (exact match, 289 s)"; "F_3(41) = 110 EXACT"; "F_3(43) = 125 EXACT" (L196-208). Status: script.
11. 7(b) dictionary transfer - "23 -> 29: contains all 45,854 true tuples, inflation 4.15x"; "29 -> 31: contains all 115,193 true tuples, inflation 6.21x"; "31 -> 37: 2,435,140 tuples emitted" (L221-225). Status: measured.
12. 7(c) junction repair - "worst straddling 6-window is 61, far under F_6(37) = 120, so the published spectrum stands unconditionally" (L235-236).
13. "the smallest positive legal value IS a (18 at q' = 53, 16 at 47, 12 at 37, 10 at 31)" (L256-257).
14. Q* soundness - "F(M + q')  <=  max_{J <= k_max(M -> q') + 1}  Q*_J(M; legal for q') <=  max_J Q_J(M; 2u')" (L273-274). Status: "PROVED (soundness, elementary)" (L331).
15. Anchors - "max_J Q*_J(31; legal for 37) = 88 = F(37)  EXACTLY, attained at J = 4" (plain 91) (L284-286); "max_J Q*_J(29; legal for 31) = 58 = F(31) EXACTLY, at J = 3, against the plain criterion's 71" (L295-296). Status: script, two-sided.
16. Repairs - "43->47 152 150 <= 149 CERTIFIES"; "47->53 177 171 <= 170 CERTIFIES" (L312-316). Status: "SEEDED at budget-1"; conditional on "the span cap, here 200" (L324-329).
17. "A_kill(47->53) = 5 EXACT ... Every realised 5-chain word is the pure alternation (18, 35, 18, 35) = (s, q'-s, s, q'-s), span 106 = 2q'; k = 6 is refuted at both candidate words" (L336-340); "Q_6(47; 18) = 174 > 171" (L342); "(D) at 47->53 itself is unaffected and true by arithmetic: F(53) = 145 <= 171" (L345). Status: gate `research/akill_verify_r25.py`.
18. Section 9 theorem - "max_J Q*_J = F(M + q')" via "R46's identity F(M + q')  =  L (x) K* (x) R (proved BOTH ways in round 22)" (L349-357). "VERIFIED EXACTLY AT EIGHT STEPS ... max_J Q*_J = 11, 18, 25, 34, 43, 58, 88, 91 = F(M+q') at 11->13 .. 37->41, attained at J* = 2, 3, 2&3, 4, 3, 3, 4, 4 - i.e. J* = k_win + 1" (L367-372).
19. "J = 2 is the deletion ladder F_2(M) <= F(M + one gear); the theorem is its extension to every depth." (L364-365).
20. "max_J Q*_J(43; legal for 47) = F(47) = 118 and max_J Q*_J(47; legal for 53) = F(53) = 145. Both steps certify with margins 32 and 26, not +1, and no span cap is involved." (L376-378). Status: by the theorem; section 10 measures both with two-sided seeds: "43->47 117 200 118=F(47) 118"; "47->53 144 171 145=F(53) 145" (L401-403); four witnesses re-verified from the definition (L408-416); control "window counts sum to 178,542,615, digit for digit the round-25 serial total" (L425-426).
21. Section 11 - "F(59) = max_J Q*_J(53; legal for 59) <= 203 < 204 = F(53) + 59 ==> (D) HOLDS AT 53 -> 59." (L456-457); "161 <= F(59) <= 178" (L463); "`F(59) >= F_2(53) = 159`" (L441). Status: "SCRIPT-VERIFIED"; "a CERTIFICATION is conditional on the span cap - here 260 against a budget of 204" (L488-491).
22. Candidate increment law - "it predicts F(59) <= 179 and the measured bound is 178" (L466-467). Status: "the manager's candidate"; one new step consistent.
23. Second yield - "each empty band refutes EVERY kill word whose span lands in it, at every depth J <= 7, with no solver call. At 53 -> 59 that closed the whole k = 3 level of A_kill without a single UNSAT" (L483-485).
24. The word-free criterion "certifies (D) at every step up to 41->43" (L241).

### c. UNEXPLAINED REGULARITIES

1. "THE RELAXATION IS EMPIRICALLY FREE ... 30 of 30 entries - the relaxation is not merely tight, it is EQUAL" (L57-62). No mechanism given.
2. Corollary B: "one attained with equality (F_2(17) = 25 = F(19)); tightest non-equality F_2(37) = 90 vs F(41) = 91" (L138-139). Listed, not explained.
3. "The 47->53 maximiser's middle word is (35, 18) = (q'-s, s), THE PURE ALTERNATION ... The attainment theorem and the arity ceiling meet on a single window." (L420-423). Stated as a coincidence of two results; no reason given.
4. The candidate increment law holds at the unseen step: "it predicts F(59) <= 179 and the measured bound is 178" (L466-467). No mechanism given in this document.
5. Dictionary inflation "4.15x", "6.21x": "It grows with the step" (L222-227) - two measured points; the stated cause is "the price of order-m closure" (L226), no growth law.
6. Word-free failures "confined to depths 6 and 7" (L159-160, L169) - the failure is later explained (word legality, L245-256); why depths 6 and 7 specifically is not addressed.

### d. OWNER'S WORDS

none attributed to the human. (Attributed to project roles, not to the human: "the manager's candidate INCREMENT LAW F(M+q') - F_2(M) <= min(2u', q'-2u')" L465-466 - tested at 53->59, "it predicts F(59) <= 179 and the measured bound is 178" L466-467; "the hypothesis-shape Formalist requested for A_4" L218-219 - supplied by the dictionary transfer.)

### e. CLOSINGS

1. Round-22 "RUNG LOST" conclusions, reversed. "My round-22 tool reported max_J Q^[J](23) = 85 > 74 ("RUNG LOST", "the construct buys exactly one rung, not a ladder"). That was a bug in the mark-choice predicate ..., and both conclusions are withdrawn." (L147-150). An earlier closing withdrawn.
2. The word-free (plain) criterion at 43->47 and 47->53. "Both FAIL against their exact budgets" (L159), witnesses at L162-165. Class: (i) - refuting instances quoted. The document adds: "the failure is in the criterion, not in the machine" (L243).
3. The depth-capped plain criterion at 47->53. "Q_6(47; 18) = 174 > 171 - so the DEPTH-CAPPED plain criterion is not restorable at 47->53 either." (L342-343). Class: (i).
4. The arity route at 47->53. "A_kill(47->53) = 5, had just destroyed the arity route at that step" (L321-322). Class: (i) - the 5-chain instance (L336-338).
5. Dictionary transfer as a census substitute. "It grows with the step, so the transfer is a certificate-input supplier, not a census substitute." (L227-228). Class: (i) - measured inflations quoted.
6. Q* as a criterion with slack to exploit. "because Q*_max EQUALS F(M+q'), "the word-legal criterion certifies (D)" is not a weaker statement than "(D) holds" - it is the same statement in a different representation ... it is not that it has slack to exploit." (L380-384). Class: (ii) - section 9 theorem (R46).
7. k = 6 chain at 47->53. "k = 6 is refuted at both candidate words, one of them with no SAT call at all (gear 5 has no admissible phase against the six exposed slots)" (L338-340). Class: (ii) - decided inside the repo (SAT and arithmetic).
8. k = 3 level of A_kill at 53->59. "closed the whole k = 3 level of A_kill without a single UNSAT" (L484-485). Class: (ii) - by empty bands of the exact transfer (conditional on the span cap, L489-491).
9. Novelty of the lap structure and Corollary B. "The lap structure itself is CRT and is not new" (L78); Corollary B "is probably folklore for Jacobsthal's function ... recorded here for the free numbers it produces, not as a claim" (L85-87). Class: (iii).
10. "Polignac / gap population: nothing directly." (L183). Class: (v).

### f. LOOSE ENDS

1. "THE RELAXATION IS EMPIRICALLY FREE" (L57) - 30/30 equality, no proof; nothing later in the document picks it up.
2. "these two runs PRE-REGISTER k_win(43->47) = 2 and k_win(47->53) = 3 - a prediction no census has tested, since C13's k_win census stops at 37->41." (L430-431).
3. Exact F(59): the document gives "161 <= F(59) <= 178" (L463) and says "The exact value is then pinned by a DESCENDING-BAND SWEEP (`research/f59_sweep_r27.py`)" (L469-470); the pinned value is not stated in this document.
4. "the manager's candidate INCREMENT LAW" (L465-466) - remains a candidate here.
5. Span-cap conditionality: "a CERTIFICATION is conditional on the span cap - here 260 against a budget of 204" (L490-491); also L130-132, L327-329.
6. 31->37 dictionary inflation: "exact target delivered separately this round - inflation measured there" (L224-225) - number not given here.
7. Prior art: "NOT YET CHECKED (no web access in this lane)" (L187); "Prior-art: not yet checked." (L333).
8. "Any extremal question about a primorial modulus that is local to a bounded window transfers downward the same way." (L172-173) - no follow-up.
9. "every check it passes is a consistency check on the published ladder" (L182) - no follow-up.
10. "The attainment theorem and the arity ceiling meet on a single window." (L423) - nothing follows.
11. "F_2(47) <= 145" (L152) - a cap only; no exact value given here.

### g. CONSTRUCTION ARGUMENTS

1. "the new period consists of q' "laps" of the old one ... every phase occurs in exactly one lap. So a window of the NEW machine is nothing but a window of the OLD machine plus a lap number - and if you add r gears at once, a window of the old machine plus a TUPLE of r phases, one per new gear, all r free and independent." (L10-15). Complete (Theorem, L31-37). Stated limit: "the window must stay short relative to the added gears" (L173-174).
2. Corollary B: "take the window realising F_{r+1}(M); it has exactly r interior M-openings; choose the (unique) phase tuple that puts interior i on a tooth of gear q_i. All r interiors die. If the endpoints survive the new gap is exactly F_{r+1}(M); if an endpoint also dies the new gap containing the window is longer." (L49-52); "r new gears buy r rungs of the F_j ladder, one designated kill each, because the r phases are independent" (L53-55). Complete.
3. "The window can never be merged: no phase of gear 53 deletes those five interior openings, because gear 53 deletes only slots lying in its two teeth, and two deleted slots differ by 0 or +-s mod 53." (L250-253). Leads to "the merge law's real requirement is the LEGALITY of the middle-gap word, and ">= a" is only its shadow" (L255-256).
4. Soundness of Q*: "Every gap of machine M + q' is a window of J consecutive M-gaps whose J-1 interior M-openings are all deleted by gear q'; those deleted openings lie in the two teeth, so consecutive ones differ by a legal letter and the whole word obeys (i)+(ii)." (L267-271). Section-8 stopping line: "the only relaxation left is that Q* does not require the chosen phase to ALSO spare the window's two endpoints." (L304-305); continued in g5.
5. Attainment: "if the J-2 middle gaps of a window of M form a legal kill word, a tooth assignment exists, hence a residue r mod q' killing every interior; since the joint period is P(M) q' with gcd(P(M), q') = 1 some translate of the window sits at that residue, so its span is contained in a single gap of M + q' and is therefore <= F(M + q')." (L359-363). Exact stopping line: "because Q*_max EQUALS F(M+q'), "the word-legal criterion certifies (D)" is not a weaker statement than "(D) holds" - it is the same statement in a different representation." (L380-382).
6. Survivor bound: "with r >= 2 gears that bound is not monotone in the window length (it can lose r per step and gain 1) ... What is monotone is the true minimum survivor count S(m) - the optimal phase tuple for a long window leaves at most as many survivors in any prefix" (L124-127). Complete.
7. Dictionary transfer: "a realised walk has all its m-windows realised, so nothing realised is ever missed." (L216-217). Exact stopping line: "It grows with the step, so the transfer is a certificate-input supplier, not a census substitute." (L227-228).
8. "Because the merge law consumes depths j <= k_max + 1, this raises the depth 47->53 needs from 5 to 6, and Q_6(47; 18) = 174 > 171" (L340-342). Stops at "not restorable at 47->53 either" (L343).
9. "because a realised k-chain KILL WORD is a word-legal window of J = k-1 gaps (all its gaps are legal letters, so the J-2 middles are legal a fortiori), each empty band refutes EVERY kill word whose span lands in it" (L481-484). Complete as used.
10. "gear 5 has no admissible phase against the six exposed slots" (L340) - a k = 6 word refuted "with no SAT call at all". Complete for that word.

---

## 7. docs/novel/paired-hlb-cycles.md (lines 1-354, whole file)

### a. OBJECTS

1. Twin-slot machine - "The project's twin-slot machines delete two residue classes per gear; their surviving slots are twin-candidate pairs" (L75-76); "slot frame; gears q >= 5 prime, teeth T_q = {u, -u}, u = 6^{-1} mod q; machine M_y = all gears 5..y, period P = prod q, openings = surviving slots" (L89-90).
2. c_q(g) and H_g - "c_q(g) := #{r in Z_q : r, r+g not in T_q}  =  q - nu_q(H_g), where H_g = {0, 2, 6g, 6g+2} and nu_q counts its distinct residues mod q" (L94-96).
3. n_g(M) - "the population of gap value g in M's cyclic gap sequence" (L104-105).
4. N2(g) - "prod_{q<=y} c_q(g) (the CRT count of opening pairs at lag g)" (L105-106).
5. N3(0,t,g) and c_q(X) - "N3(0,t,g) = prod_q c_q({0,t,g}) (triples; c_q(X) = q - |union_x (T_q - x)|)" (L106-107).
6. S(g) - "prod_{5<=q<=6g+2} (q - nu_q(H_g))/(q-4)" (L119).
7. m_{s,j}(M) - "Aggregating word counts by (sum s, length j)" (L128-129).
8. A_q and its eigenvectors - "A_q = diag(q-2j-2) + superdiag(2j)"; "v^(k)_j = (-1)^(k-j) C(k-1, j-1) (inverse Pascal)" (L136-138).
9. Sporadic term - "the finitely many residue coincidences mod q'" (L134).
10. Word-level transfer - "For a word W occurring in M and a copy residue r in Z_q', the fate of W is deterministic: opening at offset sigma killed iff r + sigma in T; if both ends survive, W fuses to the image word (splits at surviving interiors)" (L149-151).
11. S_k - "S_k  =  sum_{0 < t_1 < ... < t_k < g}  N_{k+2}(0, t_1, ..., t_k, g),   S_0 = N2(g)" (L202).
12. y_0(g) - "the least y for which the pinch lower bound is positive" (L235-236).
13. rho, A, B - "rho(y,g) = sum_t prod_q c_q({0,t,g})/c_q({0,g})  =  A(g) * B(y)/B(6g+2) ... B(y) = prod_{5<=q<=y} (q-6)/(q-4)" (L243-244).
14. G(y) - "max{g : y_0(g) <= y}" (L263).
15. Holt's n_{s,j} and the constellation s = (2, 6g-2, 2) - "Holt's n_{s,J} counts instances of a constellation with NO ROUGH NUMBER between the boundary points" (L63-64; L26-36).
16. The window (y, y^2] - "Primality of survivors lives in the window (y, y^2] - the project's own horizon theorem" (L271-272).

### b. EXACT LAWS

1. LOCAL FACTOR IDENTITY - "c_q(g) ... =  q - nu_q(H_g)"; "c_q(g) = q-2 iff q | 6g, q-3 iff q | 6g -+ 2, q-4 otherwise" (L92-97). Status: proved (L99-101); "Asserted for all q < 2000, g in 1..59 plus boundary cases" (L101-102); "KERNEL-CHECKED since round 22 at all four gears of machine 13 for every g < 40 - `DepthSum.local_factor_5/7/11/13` (proofs/DepthSum.lean), NO AXIOMS" (L5-7); product form `DepthSum.depth_sum_hl_form` "over the whole 5005-slot period" (L8-9). Attribution: "THE LOCAL-FACTOR IDENTITY IS HOLT'S, SPECIALISED" (L33).
2. Depth-sum identity - "sum_j W_j(g) = N2(g) (Lateral, round 20, proved)" (L111). Attribution: "THE DEPTH-SUM IDENTITY IS HOLT'S COROLLARY 1" (L40).
3. PAIRED HL-B IN CYCLES (pinch) - "N2(g) - sum_{t=1}^{g-1} N3(0,t,g)   <=   n_g(M)   <=   N2(g)" (L109). Status: proved (L111-113); "the pinch exact at machines 13/17/19 by full sieve for every g <= 26" (L123-124).
4. Convergence - "n_g(M_y) / n_g'(M_y)  ->  S(g)/S(g')" with "N3/N2 ~ prod (q-6)/(q-4) -> 0 like 1/(log y)^2" (L115-119). Status: proved with rate; verified "through y = 10^6 by pure CRT products, e.g. n_5/n_4: target 3.150, interval [3.06, 3.22] at y = 10^6; correction sums falling 0.20 -> 0.02 (g=4) across y = 10^2..10^6" (L124-126).
5. Aggregated recursion - "m_{s,j}(M + q')  =  (q' - 2j - 2) m_{s,j}(M)  +  2j m_{s,j+1}(M)  +  sporadic" (L131); "measured share 6.9% at the +17 rung" (L134-135). Status: "generically" (L129); sporadic share measured at one rung.
6. Eigenvector identity - "INDEPENDENT of q and IDENTICAL to the eigenvectors of Holt's one-residue matrix"; "eigenvalues (q-2j-2)/(q-2) vs (q-j-1)/(q-2). Verified in exact rational arithmetic for q in {17, 19, 101, 997}, k <= 12, both systems." (L140-146).
7. Word-level transfer - "gives n_w(M + q') EXACTLY - verified for every one of 6714 words (sum <= 24) at 5005 -> 85085 and 10489 words at 85085 -> 1616615" (L152-154).
8. Holt correspondence checks - "(A) the twin-slot survivors of the project's machine ARE exactly the left endpoints of the gaps of 2 in the cycle of rough numbers (1,485 of them at P = 30,030; 22,275 at P = 510,510, sets equal); (B) N2(g) = prod_q c_q(g) equals, to the unit, ... Holt's right-hand side - at every g <= 6 and both machines; (C) ... at machine 17, g = 5: n_g = 4,230 while Holt's n_{s,J} = 0" (L54-60). Status: assertion-checked (`research/holt_correspondence.py`).
9. Doubled spacing - "q - (2j+2) = q - 2j - 2 is the diagonal measured here, against q - (j+1) for one-residue words of length j" (L46-48). Status: "DERIVED RATHER THAN OBSERVED" (L45).
10. 3a THEOREM (exact) - "n_g  =  sum_{k >= 0} (-1)^k S_k, and the Bonferroni truncations alternate" (L204-206). Status: proved; "verified exactly by full sieve at machines 13 and 17 for g = 4, 5, 6, 8, 10 and k <= 3, together with the alternation" (L218-219).
11. MOMENT FORM - "S_k  =  sum_j C(j-1, k) W_j(g)"; "S_1 = sum_j (j-1) W_j OVERCOUNTS sum_{j>=2} W_j by exactly sum_{j>=3} (j-2) W_j" (L213-216). Status: proved + verified (same runs).
12. Order-1 vs order-3 thresholds - table g = 6..30: "y_0 order 1  41 53 67 103 199 467 1009 2609"; "y_0 order 3  41 53 67 79 97 127 167 367" (L223-225); "never worse, and log y_0 falls by up to a factor 1.35 ... (log y_0/sqrt g moves from ~1.44 to ~1.08 but stays flat)" (L227-228). Status: computed.
13. EFFECTIVE POLIGNAC IN THE PAIRED SIEVE - "for EVERY y >= y_0(g) the gap value g occurs in M_y's cyclic gap sequence - unconditionally, with no scan" (L236-238); table y_0(g) for g = 2..100 (L248-251); "log y_0(g)/sqrt(g) confined to [1.305, 1.531] over g in [10, 100]"; "THE EFFECTIVE THRESHOLD IS y_0(g) = exp(Theta(sqrt(g))) - not polynomial in g" (L253-255). Status: the existence statement is proved from the pinch; the Theta(sqrt g) shape is measured on the table.
14. "Every gap up to g = 2, 3, 4, 5, 6, 8, 10 is already guaranteed at y = 6g+2 itself." (L259-260).
15. Max-gap consequence - "F(2,y) >= 3 G(y) ~ c (log y)^2: 60, 90, 180, 240 at y = 10^3..10^6. The truth is of order y^2 (F(2,37) = 264 already)." (L265-266).
16. Period share - "y^2 / P_y  =  exp( -(1+o(1)) y ) of the period: 2.2e-4 at y = 19, 1.1e-9 at y = 37, 2.6e-34 at y = 101" (L274-276).
17. Holt's Corollary 1 as quoted - "sum_{j >= J} n_{s,j}(p#)  =  prod_{q <= p} (q - nu_q(s))" (L26-28). Status: external result, read from arXiv:2502.20470.

### c. UNEXPLAINED REGULARITIES

1. Order-3 flatness - "log y_0/sqrt g moves from ~1.44 to ~1.08 but stays flat" (L228), over 8 values of g. A heuristic for the square root is given for order 1 (L257-258); none for why the ratio stays flat at order 3.
2. "Every gap up to g = 2, 3, 4, 5, 6, 8, 10 is already guaranteed at y = 6g+2 itself." (L259-260; table L248-249 gives y_0 = 14, 20, 26, 32, 38, 50, 62 = 6g+2). No reason given.
3. "sporadic ... measured share 6.9% at the +17 rung" (L134-135) - one number, no law.

### d. OWNER'S WORDS

none

### e. CLOSINGS

1. Novelty of the local-factor identity, the depth-sum identity and the doubled spacing. "NOT a delta any more: the local-factor identity, the depth-sum identity, and the doubled level spacing (see section 0)" (L174-175); "Holt owns the local-factor identity, the aggregate/depth-sum identity, and (as a consequence of his point count) the doubled level spacing." (L350-352). Class: (iii) - outside name, backed by the in-repo correspondence check (L53-61).
2. The pinch as a lower bound on the maximal gap. "THE MAX-GAP CONSEQUENCE, PRICED (a negative, recorded so it is not re-derived) ... 60, 90, 180, 240 at y = 10^3..10^6. The truth is of order y^2 (F(2,37) = 264 already). So the pinch contributes NOTHING to the j_2 lower ladder, which stays with the Ford-Green-Konyagin-Maynard-Tao transfer" (L262-268). Class: (i) - instances quoted.
3. Transfer from the sieve to primes. "No full-period population statement, however exact, localises into a share that thin ... it is the same short-interval wall the whole subject has, stated in the machine's own coordinates. In particular this document proves NOTHING about prime quadruplets, and no unconditional prime-side consequence has been found from it." (L276-282); "crossing to primes is the usual HL wall, untouched" (L178); "the transfer from sieve populations to prime populations is the whole HL problem" (L304-305). Class: (iii) - closed by the labels "the usual HL wall" / "the same short-interval wall"; the period shares are quoted (L276) but no refuting instance and no impossibility proof.
4. Higher Bonferroni order as a way to a polynomial threshold. "order 3 only improves the constant, not the shape (section 3a) - so whether the TRUE threshold is polynomial in g remains open, and would need a genuinely different argument, not a higher order." (L313-315). Class: (i) - the order-3 table (L223-225); only orders 1 and 3 computed.

### f. LOOSE ENDS

1. "whether the TRUE threshold is polynomial in g remains open" (L314).
2. "The project's lemma (D): the deficit measured there is the deviation of QUALIFYING-gap correlations from this document's baseline; the exact eigenbasis is the right frame to pose it in." (L306-308) - not posed here.
3. "Constructor's spectral restatement of the anti-correlation deficit can use the exact eigenbasis, not just the eigenvalues." (L291-292) - no follow-up.
4. "Holt's open asymptotics (driving-term analysis): the paired version inherits them with doubled spacing." (L309-310).
5. "Kernel-checkable pieces (finite, named for Formalist if ever wanted): the identity for fixed q; one rung of the word-level transfer; the eigenvector identity for fixed size." (L189-191). The identity is reported kernel-checked (L5-9); the other two are not.
6. "no unconditional prime-side consequence has been found from it" (L281-282).
7. Correction to `docs/novel/depth-sum-identity.md` "flagged to that lane" (L42-44) - outcome not stated.
8. The two y_0 tables differ at g = 6, 8, 10: "41 53 67" (order 1, L224) against "38 50 62" (L249); the document does not comment.
9. "relevant to how a paired extension would be positioned" (L347-348) - no follow-up.

### g. CONSTRUCTION ARGUMENTS

1. Local factor: "the forbidden r are {u, -u, u-g, -u-g}; multiplying by the unit -6 and shifting by +1 maps this set to {0, 2, 6g, 6g+2}; affine bijections preserve distinctness. QED." (L99-101). Complete.
2. Pinch: "Lower: every j>=2 window summing to g has an interior opening at some offset t in (0, g); the union bound over t majorises sum_{j>=2} W_j. QED." (L112-113). Complete; slack identified at L215-217.
3. Convergence: "since c_q(g)/c_q(g') = 1 for every q > 6 max(g,g') + 2, the population ratio of two fixed gaps converges with explicit rate to a FINITE product" (L115-117). Complete inside the sieve.
4. Eigenvectors: "2(k-j) v_j = -2j v_{j+1} in the paired case and (k-j) v_j = -j v_{j+1} in Holt's - the factor cancels, only the binomial recursion survives." (L142-143). Complete.
5. Doubled spacing: "A paired gap word of length j is a constellation with 2j+2 boundary points ... a one-line consequence of the point count" (L45-50). Complete.
6. Word fate: "opening at offset sigma killed iff r + sigma in T; if both ends survive, W fuses to the image word (splits at surviving interiors)." (L150-151). Complete (verified at two rungs).
7. Bonferroni: "inclusion-exclusion over which interior offsets are open, applied to "the pair at lag g has NO interior opening"" (L206-207); "Since a depth-j window at lag g has exactly j-1 interior openings, S_k  =  sum_j C(j-1, k) W_j(g)" (L210-213). Complete.
8. Square root: "the correction sum has g-1 terms each of size ~ C/(log y)^2, so positivity needs log y >~ sqrt(g)" (L257-258). Stops at: "whether the TRUE threshold is polynomial in g remains open" (L314).
9. Max gap: "Since every gap <= G(y) := max{g : y_0(g) <= y} occurs, the sieve's maximal gap ... satisfies F(2,y) >= 3 G(y) ~ c (log y)^2" (L263-265). Exact stopping line: "So the pinch contributes NOTHING to the j_2 lower ladder" (L266-267).
10. Boundary: "The pinch is a FULL-PERIOD statement. Primality of survivors lives in the window (y, y^2] ... and that window is a share y^2 / P_y  =  exp( -(1+o(1)) y ) of the period" (L270-276). Exact stopping line: "No full-period population statement, however exact, localises into a share that thin." (L276-277).
11. Object separation: "his constellation forbids ANY rough number in the 6g-2 span, ours forbids only twin candidates" (L60-61). Complete.

---

## 8. docs/novel/paired-holt-recursion.md (lines 1-187, whole file)

### a. OBJECTS

1. n_w(M) - "the number of occurrences of the word w = (g_1, ..., g_j) as consecutive gaps in M's cyclic gap sequence, and sigma_i = g_1 + ... + g_i for its interior partial sums" (L27-29).
2. New gear and tooth set - "q' a new gear with tooth set T (|T| <= 2, gcd(P, q') = 1)" (L26-27).
3. coef(w) - "#{ r in Z_q' : r not in T,  r + sum(w) not in T, r + sigma_i in T for every i = 1..j-1 }" (L34-35).
4. Transfer-matrix diagonal - "The autocorrelation is the transfer-matrix diagonal." (L44).
5. Word-survival diagonal and eigenvalue scale - "generically q' - 2(j+1), so after normalising by the openings growth A(M+q') = (q'-2) A(M), the eigenvalue scale is (q' - 2j - 2)/(q' - 2)" (L45-47).
6. General-difference frame and collapse - "|T| = 1 (the gcd collapse q' | e in the general-difference frame)" (L49); "general-difference frame e = 344 ..., T = {0, -e}" (L95-96).
7. Copy parameter - "Parameterise copies by r = (o + kP) mod q'" (L82-83).

### b. EXACT LAWS

1. The recursion - "n_g(M + q') = sum over words w with sum(w) = g of  coef(w) * n_w(M)" (L32). Status: "SCRIPT-VERIFIED (exact identity, every gap value, four rungs including the degenerate one-residue case); the proof is a short counting argument (below), not yet kernel-checked" (L3-5). Rungs: [5,7,11,13] -> +17, 17 gap values; [5,7,11,13,17] -> +19, 23 gap values; e = 344, [3,5,7,11,13] -> +17, 22 gap values; e = 102 collapse, 26 gap values (L93-98). Round 21: "6714 words exact at 5005 -> 85085 and 10489 at 85085 -> 1616615" (L6-7).
2. Position-freeness - "The coefficient depends only on the word mod q' - it is position-free" (L37).
3. Diagonal - "coef(g) = ... q'-2 if q' | g, q'-3 if g = +-(t_2 - t_1) mod q', q'-4 otherwise ... THIS IS EXACTLY the round-19 exposed-set autocorrelation law c_q'(g)" (L41-44); "the j = 1 diagonal equals the c-law in all cases" (L100). Status: verified in all four runs.
4. Word survival - "generically q' - 2(j+1)" (L45); "the word-survival diagonals match q' - 2(j+1) generically (observed value sets printed per length)" (L100-101). Status: observed.
5. Contraction - "(q' - 2j - 2)/(q' - 2). Holt's one-residue system has (q' - j - 1)/(q' - 2): the paired system contracts TWICE as fast per unit of word length" (L47-48).
6. Degenerate case - "|T| = 1 ... degenerates the same formula to Holt's own one-residue recursion" (L49-51); verified at "e = 102 with 17 | e, T = {0}" (L97-98).
7. "an old opening at position o is killed in exactly |T| copies" (L81-82). Status: part of the paper proof.
8. Holt's Theorem 3.2 as read - "n_{s,j}(p'#) = (p'-j-1) n_{s,j}(p#) + n_{s,j+1}(p#)" (L147-148). Status: external.
9. Cited: "the round-19 anti-correlation deficit (x26, x6.7, x1400)" (L107-108); "The round-19 histogram residue law (richest classes at +-2u of gears 5 and 7, the log(c_5 c_7) variance reduction)" (L115-116). Status: cited measurements.

### c. UNEXPLAINED REGULARITIES

1. "the round-19 anti-correlation deficit (x26, x6.7, x1400)" (L107-108) - said to be "a spectral property of a matrix whose entries are KNOWN" (L109-110); not derived in this document ("open, now well-posed", L132).
2. Word-survival diagonal holds "generically" (L45, L101) - the non-generic cases are not characterised here.

### d. OWNER'S WORDS

1. Referred to, not quoted: "The HUMAN DIRECTIVE's transfer-matrix frame now has its exact object: the round-19 anti-correlation deficit (x26, x6.7, x1400) and Constructor's p_j target can be restated on this recursion - the deficit is a spectral property of a matrix whose entries are KNOWN (the coef formula), not fitted." (L107-110). Follow-through as written: the matrix is supplied (the coef formula) and its eigen-analysis is reported complete in the status header (L8-9, pointing to paired-hlb-cycles.md); the restatement of the deficit is described as possible ("can be restated") and section 5 leaves it "open, now well-posed" (L131-132).

### e. CLOSINGS

1. The doubled spacing as a separate phenomenon. "the coefficient structure reported here - diagonal q' - 2j - 2, i.e. "Holt's system with doubled level spacing" - is a consequence of the point count in his general dynamics, not a separate phenomenon. What remains specific to this document is the explicit position-free coefficient formula ... which is a computational statement about the two-residue readout rather than a new dynamical law." (L180-186). Class: (iii) - outside name (Holt arXiv:2502.20470).

### f. LOOSE ENDS

1. "not yet kernel-checked" (L4-5); "Formalist: coef position-freeness and any fixed rung of the identity are finite and kernel-checkable" (L118-119).
2. "The project's lemma (D) / suppression law: the anti-correlation deficit as a spectral gap of the truncated paired transfer matrix - open, now well-posed." (L131-132).
3. "Constructor's p_j target can be restated on this recursion" (L108-109) - not done here.
4. "Lateral's round-20 target c_q(g1,g2) is the length-2 block of the same matrix (coef of two-letter words)." (L112-113) - no follow-up here.
5. "Import path from Holt not yet used: his eigenvector analysis ... and driving-term asymptotics" (L120-123). The eigenvector part is reported done in the header (L8-9); driving-term asymptotics are not.
6. "the paired version - do normalised paired-gap populations converge to the HL pair-correlation ratios? The recursion is the tool; not yet run." (L134-135) - the header (L8-9) points to paired-hlb-cycles.md for "the HL-B payoff".
7. "Eigenvector p-independence for the paired matrix: conjectured by analogy with Holt, untested." (L138-139) - the header (L8-9) reports "q-independent Pascal eigenvectors shared with Holt's matrix"; section 5 was not updated.

### g. CONSTRUCTION ARGUMENTS

1. "M + q' is q' concatenated copies of M's cycle with the new gear's kills applied. Because gcd(P, q') = 1, an old opening at position o is killed in exactly |T| copies - one for each tooth t: the unique lap k with o + kP = t mod q'. ... a maximal run g_1..g_j fuses into a single new gap in a given copy iff every interior opening is killed there (r + sigma_i in T) while both flanking openings survive (r not in T, r + sum not in T). Counting admissible r in Z_q' gives coef(w) ... no position dependence enters because r ranges over all of Z_q' for every occurrence." (L79-87). Complete on paper; "not yet kernel-checked" (L4-5).
2. "The coefficient depends only on the word mod q' - it is position-free - so the map from the old census vector to the new one is linear with universal coefficients." (L37-38). Complete.
3. "Word survival (a length-j word persisting unfused): generically q' - 2(j+1) ... the paired system contracts TWICE as fast per unit of word length." (L45-48). Exact stopping line: "is a consequence of the point count in his general dynamics, not a separate phenomenon" (L181-182).
4. "|T| = 1 ... degenerates the same formula to Holt's own one-residue recursion - his theorem is the collapsed case of this one." (L49-51). Complete.

---

## 9. docs/novel/paired-jacobsthal-values.md (lines 1-539, whole file)

### a. OBJECTS

1. j_2 and h_2 - "j_2(n) is the smallest m such that every paired progression <a,b>_m = {(a+i, b+i) : i = 1..m} with 2 | (b-a) contains a pair (x,y) with gcd(x,n) = gcd(y,n) = 1; and h_2(n) = j_2(p_n#), the primorial case" (L21-23).
2. F_e(y) - "for each e, F_e(y) is the maximal window length avoiding a slot whose both members are coprime to the primorial of primes <= y, and h_2 = 2 * max_e F_e" (L25-27); "h_2(n) = 6*omega_2(n) + 6" (L28).
3. Conjecture 6 bound and margin - ""Let n in N >= 3. Then h_2(n) < p_n^2 - p_n"" (L53); table columns "p^2-p", "margin" (L34).
4. Maximisers - the differences e attaining max_e F_e (L62-72).
5. Delta-profile - "delta_q(e) = min(e mod q, q - e mod q)" (L73).
6. Fixed twin difference ladder - "Fixed twin difference (d = 2) ladder, halved coordinates" F(2,y) (L78).
7. Slack and quantum - "the conjecture's slack B - h_2 is quantised with minimum admissible value 6 resp. 2" (L171-172).
8. Per-step jump r - "r = per-step jump in halved units per q'" (L182); "r = Delta(maxF)/q'" (L187).
9. Clean extension / maximiser persistence - "winners at 13 restrict mod 1155 to winners at 11" (L192); "maximiser persistence holds up to 11->13 and DIES at 13->17" (L196-197).
10. Shallow-extension cap - "best extension of a record  =  F_old + max(g_L + g_R, g_R1 + g_R2, g_L2 + g_L1) - the record plus the best adjacent TWO-GAP sum" (L235-237); "deep-fusion winners" (L237-239).
11. Deficit and its accounting identity - "deficit  =  increment  -  (best adjacent 2-gap sum of a record window)" (L376).
12. Delta frame - "delta = e * 3^{-1} mod Q, Q = prod_{5<=q<=y} q, and equals 3 * G(delta), where G(delta) is the maximal cyclic gap of S_delta = {k in Z_Q : k != 0, -delta mod q for every gear q}" (L274-277).
13. Held-out-gear prefilter - "Hold out the top gear qt: every survivor of the smaller gears inside such a window must be killed by qt" (L287-288).
14. Covering pattern (ZM sequence) - "for each winning delta take every record window and record which gear (smallest) kills each position; that covering pattern is ZM's sequence" (L339-341).
15. Lift residue - "lift r = 3 mod 29" (L409); "the same four lift residues r in {3, 12, 17, 26} mod 29" (L415-416).

### b. EXACT LAWS

1. The h_2 table: y = 3, 5, 7, 11, 13, 17 -> h_2 = 6, 18, 30, 66, 150, 192; margins 0.0%, 10.0%, 28.6%, 40.0%, 3.8%, 29.4% (L34-40). Status: "COMPUTED / SCRIPT-VERIFIED (finite computations, exhaustive at each y)" (L3); "all five h_2 values agree exactly with Ziller-Morack's independently computed table" (L133-137); "No kernel-checked theorem claims the table itself" (L114-115).
2. Round-23 referee correction: "h_2 = p_n^2 - p_n EXACTLY at n = 2 (and also at n = 1: h_2(2) = 2 = 2^2 - 2), so Conjecture 6 fails by EQUALITY at both excluded indices" (L47-49); "OEIS A288815 confirms h_2 = 6 at p_n = 3" (L46).
3. Conjecture 6 "holds at all five admissible points, but the margin is non-monotone with a one-off dip to 3.8% at y = 13" (L53-55). Status: computed; verified by ZM to p_n = 73 (L457-458).
4. Maximiser lists, "COMPLETE": y = 11, F = 33, 8 maximisers; y = 13, F = 75, 16 maximisers; y = 17, F = 96, 64 maximisers (L62-71). Status: exhaustive.
5. Delta-profile law: "maximisers are exactly the carriers of specific profiles - (1,1,1,3) at gears <= 11, (1,1,1,3,6) at <= 13 (16 of 7507, recall and precision 100%), (1,1,2,4,6,8) and (1,1,2,3,4,3) at <= 17 (precision 100%, recall 50/50). Every winning profile begins delta_3 = delta_5 = 1." (L73-77). Status: measured.
6. Fixed-twin ladder: "F(2,37) = 264, F(2,41) = 273, F(2,43) = 309, F(2,53) >= 426" (L78-79); pruned search "verified identical to the unpruned original on F(2,y) for y = 11..37" (L126-128).
7. Kernel (proofs/Polignac.lean): "endpoint_run_mod_three (F(2,y) = 0 mod 3 ...; all known exact values comply) and the mod-3 dichotomy for the family (3 | F_d(y) for every gear set iff d != 0 mod 6)" (L129-132). Status: kernel-checked, "standard axioms or fewer".
8. "density does not determine the extreme (F_max/lambda ranges 2.88-7.52 over the 31 gcd classes at y = 13)" (L109-110). Status: measured.
9. Margins from ZM's table, p_n = 19..73: "24.6, 27.7, 44.6, 38.7, 46.8, 45.5, 42.2, 40.6, 48.4, 51.6, 48.0, 50.5, 50.5, 50.1 percent"; "the 3.8% dip at 13 remains the unique extreme through p_n = 73" (L152-154).
10. 4a SLACK QUANTISATION: "h_2 = 0 mod 6 always ... EVENT: the minimum is attained exactly TWICE through p = 73 - at p = 5 (slack 2) and p = 13 (slack 6) - and never again" (L170-174). Status: "Every item below is an exact event, no fits" (L168).
11. 4a THE STEP LAW (18 steps): "Relative margin FALLS at all 6 twin steps landing at p >= 13 ..., RISES at all 5 gap-6 steps, and is genuinely mixed at gap-4 steps (3 up, 2 down). Absolute slack falls ONLY at twin steps: ->13 (-38), ->31 (-2), ->61 (-8)." (L177-180). Status: measured on ZM's table.
12. 4a THE UNIQUE JUMP: "r = Delta(maxF)/q' at 11->13 is 42/13 = 3.231, the unique value above 2.6 in all 18 steps (runner-up 2.553 at ->47, then 2.348 at ->23)" (L187-188).
13. 4a clean extension: "winners at 13 restrict mod 1155 to winners at 11, every one (16/16 have F_11 = 33, F_13 = 75 ...); winners at 11 likewise extend winners at 7; but winners at 17 restrict to F_13 in 42..51 (family max 75) - NOT winners - and the best 17-extension of any 13-winner reaches only F = 87 vs the true max 96"; "the 19-argmax restricts to the twin's own value 54 at 17, with 35,848 classes strictly above it" (L191-199). Status: exhaustive scans y = 5..17.
14. 4a BUDGET EVENTS: "e = 344 gains 3.231 q' at 11->13; the 19-argmax e = 1,532,627 gains 75 = 3.947 q' at 17->19 (54 -> 129, verified by direct construction); the 23-argmax e = 107,207,699 gains 102 = 4.435 q' at 19->23 (81 -> 183, verified). The round-14 budget audit's structured-d worst was 1.846 q' and twins' own worst 2.432 q' (31->37)." (L203-208).
15. 4b SHALLOW-EXTENSION CAP: "At most two interiors ever fuse" (L231-232). Status: "proved for the observed configurations, exact" (L225).
16. 4b exact numbers: "All 16 13-winners have identical local context (..6, 3, 6, [75], 6, 3, 6..)"; "the exhaustive extension value set over all 16 x 17 lifts is exactly {81, 84, 87}"; "THE 9 = 96 - (6+75+6)" (L241-247).
17. Deficit ladder: 13->17: 16 winners, best extension 87, true max 96, deficit 9; 17->19: 64, 111, 129, 18; 19->23: 64, 147, 183, 36 (L322-325; first reported L249-255). Status: recomputed with independent code over complete winner sets (L320, L327-328).
18. 4c THE DELTA REDUCTION: "the halved-coordinate max-gap depends on e ONLY through delta = e * 3^{-1} mod Q ... and equals 3 * G(delta)" (L271-276). Status: "proved; verified against the round-19 definition at y = 11, 13, 17 and by full reproduction of the y=13 winner set" (L270-271).
19. 4c prefilter: "Nothing that could carry a run of length L is discarded, so the output is COMPLETE. Validated against brute force in delta space at y = 13 (16 winners) and y = 17 (64 winners)" (L295-297). Status: "exact, not heuristic" (L286).
20. 4c.1: "h_2(19) = 258 INDEPENDENTLY REPLICATED ... The prefilter keeps 64 of 1,616,615 deltas (0.0040%); all 64 reach G = 43 and none exceeds it" (L301-303).
21. Winner-count ladder: "8 (y=11), 16 (y=13), 64 (y=17), 64 (y=19)" (L307-308); extended "y 11 13 17 19 23 / winning delta 8 16 64 64 128" (L397-398).
22. 4c.3: "the best 3|e difference at y = 19 reaches F = 44 against 129. The family maximiser is never divisible by 3, at y = 19, by exhaustion" (L316-318).
23. 4c.5 reconciliation with ZM nseq: distinct patterns 1, 1, 4, 2 at y = 11, 13, 17, 19 = ZM nseq, "EXACT MATCH at all four" (L343-349); at y = 23 "exactly 2 distinct covering patterns, = ZM's nseq(23) = 2. Five machines now agree in both representations." (L401-402).
24. 4c.6: "A deficit can never exceed the increment F(new) - F(old), because the best extension is at least F(old)"; F = h_2/2 "75, 96, 129, 183, 225, 285, 354" with increments "21, 33, 54, 42, 60, 69" (L367-371); accounting identity (L376).
25. 4d: "The prefilter keeps 128 of 37,182,145 deltas (0.00034%); all 128 reach G = 61 and none exceeds it, so max_e F_e(23) = 183 and h_2(23) = 366" (L391-393).
26. 4d: "THE MEASURED DEFICIT IS ZERO: 23-winners lift to the FULL y = 29 family maximum G = 75, F = 225, h_2 = 450" with explicit witnesses (L406-412); "EVERY one of the 128 reaches G = 75, and each does so at exactly the same four lift residues r in {3, 12, 17, 26} mod 29 = {+-3, +-12} - 512 (winner, lift) pairs, and no other r works for any winner" (L414-417).
27. 4d: "The 23-machine's gap word around a record window is [2, 12, 61, 2, 2] in slot units"; "61 + 12 + 2 = 75"; 2-gap sums "run 12, 15, 18, 42" (L426-436); "The ladder is 9, 18, 36, 0" (L440).
28. External data as recorded: OEIS A288815 "2, 6, 18, 30, 66, 150, 192, 258, 366, 450, 570, 708, 894, 1044, 1284, 1422, 1656, 1902, 2190, 2460, 2622 for p_n = 2..73" (L463-465); "max_e F_e(53) = 711 from h_2(16) = 1422" (L147).

### c. UNEXPLAINED REGULARITIES

1. "Every winning profile begins delta_3 = delta_5 = 1." (L76-77). No mechanism given.
2. The delta-profile law itself - maximisers are "exactly the carriers of specific profiles", precision 100%, recall 100% at 13 and "50/50" at 17 (L73-76). No mechanism given.
3. Margin drift - "the margin drifts toward ~50% - i.e. h_2 ~ (p_n^2 - p_n)/2 empirically" (L154-155); "Recorded here as an OBSERVATION with a candidate conjecture attached, not a claim." (L217-218).
4. Step law - margin falls at 6 of 6 twin steps, rises at 5 of 5 gap-6 steps (L177-179). A heuristic for the sign is given (L180-185); gap-4 is "genuinely mixed".
5. Minimum slack "attained exactly TWICE through p = 73 ... Both exact points are twin-step landings." (L172-175).
6. Winner-count ladder "8, 16, 64, 64, 128" (L397-398): "it does NOT keep quadrupling" (L308). No law given.
7. "many differences, very few patterns (8, 16, 64, 64 differences carry 1, 1, 4, 2 patterns)" (L352-353).
8. "the known family-argmax jumps 3.23, 3.95, 4.43 are non-decreasing" (L210-211) - three points.
9. "All 16 13-winners have identical local context (..6, 3, 6, [75], 6, 3, 6..)" (L241-242). Stated, not explained.
10. 2-gap sums "12, 15, 18, 42" (L436) - called "an arithmetic accident of that record's neighbourhood" (L450-451).
11. "Maximiser persistence is not monotone in y; it fails at 17, 19, 23 and returns at 29." (L444-445).
12. Maximisers: "All coprime to P, none small, none structured." (L72).
13. Fixed-twin ladder: "quadratic-law prediction ~441" for F(2,53) (L80) - the law is named, not derived here.

### d. OWNER'S WORDS

none attributed to the human. (Predictions attributed to "the project" or to a lane: "from the first four points the project predicted extrapolation (~330) would BREACH the bound at y = 17; refuted the same round by exact computation (192, holds)" L84-86; "The harvester claim "first exact values in the literature (ZM compute none)" is FALSE" L507-508.)

### e. CLOSINGS

1. Prediction of a breach at y = 17. "refuted the same round by exact computation (192, holds)" (L85-86). Class: (i).
2. "ZM compute none". "That belief was WRONG" (L94); the claim "is FALSE - the project had read arXiv:1706.00317 ... and missed the companion computation note" (L507-510). Class: (iii) - outside source (Ziller-Morack arXiv:1706.03668, OEIS A288815), values agree exactly.
3. "density determines the extreme". "the project measured that density does not determine the extreme (F_max/lambda ranges 2.88-7.52 over the 31 gcd classes at y = 13)" (L108-110). Class: (i).
4. Uniform increment budget over the whole even-difference family. "CONSEQUENCE: no uniform increment budget alpha <= 3 (in q' units) holds over the full even-difference family - the tolerance-route constant is structured-d-specific" (L208-210). Class: (i) - jumps 3.231, 3.947, 4.435 quoted.
5. Maximiser persistence past 13. "maximiser persistence holds up to 11->13 and DIES at 13->17" (L196-197). Class: (i) - "winners at 17 restrict to F_13 in 42..51 (family max 75) - NOT winners". Later reversed in part (e8).
6. The deficit doubling. "THE DOUBLING IS REFUTED - by arithmetic, before any computation ... the 23->29 increment COLLAPSES to 42, and 42 < 72 ... the doubling was a coincidence of three consecutive increments, not a law." (L367-373); ""The deficit doubles (9, 18, 36)" - REFUTED. The ladder is 9, 18, 36, 0." (L440). Class: (i), with the bound "A deficit can never exceed the increment" (L367-368) as the argument.
7. Pre-registered prediction of deficit 21 at 23->29. "PRE-REGISTERED PREDICTION 2 REFUTED ... THE MEASURED DEFICIT IS ZERO" (L404-406). Class: (i).
8. Round-21 narrative "the argmax trajectory is forced to abandon its ancestors". "REFUTED at 23->29: a 23-winner IS a 29-winner's ancestor, by explicit certificate." (L441-444). Class: (i).
9. Novelty of the maximiser data, the delta reduction and the prefilter. "what is new here is NOT the maximiser data. Nor, on a closer read, is the reduction: ZM's Proposition 1.5(2) already states the equivalent covering form ... so the held-out-gear prefilter is not a competitive method either." (L355-363). Class: (iii).
10. Exhaustive y = 19 scan. "exhaustive scan out of reach in-project (2,424,922 differences)" (L81) - a compute stop, later reversed by the delta reduction: "Round 17 had this scan as out of reach." (L305).
11. The deficit at 29->31. "predicting the deficit at 29->31 needs the 29-winner set, which is a 1.08e9-delta scan - out of reach for the prefilter as implemented" (L451-453). Class: none of (i)-(iv); stopped for a stated compute limit.
12. 3 | e as a possible maximiser. "The family maximiser is never divisible by 3, at y = 19, by exhaustion rather than by observation." (L316-318). Class: (ii) at y = 19 only (exhaustive).

### f. LOOSE ENDS

1. "F(2,53) >= 426 (pruned search still running; needs <= 486 for the tolerance constant; quadratic-law prediction ~441)" (L79-80); "The tolerance-constant computation still needs F(2,53) <= 486" (L145); again L462. No final value in this document.
2. "A per-difference Conjecture 6 would be a strictly sharper, previously unformulated statement." (L162-163) - not formulated.
3. "the refined statement "h_2(n) = (1/2 + o(1)) p_n^2, with the p = 13 point the unique quantum-exact approach to the bound" has no counterpart in print. Recorded here as an OBSERVATION with a candidate conjecture attached, not a claim." (L216-218).
4. "HONEST LIMIT: this is one more rung, not a law ... predicting the deficit at 29->31 needs the 29-winner set" (L450-452).
5. Shallow-extension cap "proved for the observed configurations" (L225): "the endpoint triples have 3 distinct residues mod q' in every observed case; asserted" (L230-231) - no general statement.
6. Delta-profile law: no mechanism; recall "50/50" at 17 (L75-76); nothing later picks it up.
7. "The per-difference family, the fixed-twin ladder F(2,y), and the FAMILY WINNER COUNTS (8, 16, 64, 64 at y = 11, 13, 17, 19) are candidate new sequences." (L465-467) - no submission reported.
8. "the tolerance-route constant is structured-d-specific" (L209-210) - no follow-up here.
9. "No kernel-checked theorem claims the table itself" (L114-115).
10. Ziller-Morack Conjecture 6 "(open; now known verified to p_n = 73 by their computation)" (L457-458).
11. Winner-count ladder and pattern counts have no stated law (L307-308, L352-353, L397-399).

### g. CONSTRUCTION ARGUMENTS

1. y = 3: "at gears = {3}, e = 1 the survivor set mod 3 is the single class {1}, whose CYCLIC gap is 3, so h_2 = 6." (L45-46). Complete.
2. Slack: "h_2 = 0 mod 6 always, and the bound B = p^2 - p has fixed residue mod 6 (0 for p = 1 mod 6, 2 for p = 5 mod 6), so the conjecture's slack B - h_2 is quantised with minimum admissible value 6 resp. 2." (L170-172). Complete.
3. Step law sign: "margin is stable when h_2 grows like the bound; d(B)/B ~ 2g/p while d(h_2)/h_2 ~ 2r/p ..., so the crossover sits at gap g ~ mean r ~ 1.9-2.5 - twin steps always lose margin, gap-6 always gains, gap-4 is the knife edge. A DIP therefore needs r >> g: a huge jump landing on a twin step." (L180-185). Rests on "h_2 ~ p^2/2", which the document records as an observation (L217-218).
4. Shallow-extension cap: "A family maximiser's record window is a maximal GAP of its machine - it has no interior openings. Lifting e to the next gear q', the window can only grow by fusing ADJACENT gaps, whose shared endpoints become interiors; interiors must lie in the two tooth classes {0, -e} mod q', and THREE interiors would need three distinct residues inside a 2-element set - impossible" (L225-230). Exact stopping line: "(the endpoint triples have 3 distinct residues mod q' in every observed case; asserted)" (L230-231).
5. "any 2-interior configuration needs ONE separation congruence mod q', which the lift choice (e mod q' is free) can always grant." (L232-233). Complete as stated.
6. Round-21 consequence: "from 17 on, the argmax trajectory is forced to abandon its ancestors - a record window is self-limiting (no interior structure to exploit, small flanks by the anti-correlation of record windows), while each new gear's winner is a fresh deep resonance." (L257-260). Exact stopping line: "REFUTED at 23->29: a 23-winner IS a 29-winner's ancestor, by explicit certificate." (L443-444).
7. Delta reduction: "with 3 not dividing e, gear 3 kills n = 0 and n = -e mod 3, so every survivor lies in the one remaining class c mod 3; writing n = 3k + c turns the gear-q condition into k != -c/3, (-e-c)/3 mod q, which is the tooth pair {0, -delta} translated by the single integer -c*3^{-1} mod Q. Translation does not move the gap multiset, and gaps in n are 3x gaps in k." (L277-282). Complete.
8. Prefilter: "every survivor of the smaller gears inside such a window must be killed by qt, i.e. must lie in {0, -delta} mod qt. The window's absolute position mod qt is free by CRT, so the condition on the window is exactly |{ j mod qt : ... }|  <=  2, and two distinct residues r1 != r2 force delta = +-(r1-r2) mod qt." (L287-294). Complete.
9. 3 | e: "For 3 | e the survivors occupy two classes mod 3, so a gap of 3G needs killed runs of length >= G-1 in BOTH sub-lattices, and both sub-lattices are translates of the same S_delta - hence such a delta must already be in the G >= 43 list." (L312-315). Complete at y = 19.
10. "A deficit can never exceed the increment F(new) - F(old), because the best extension is at least F(old)." (L367-369). Complete.
11. Lift residues at 23->29: "the openings around a record sit at 0, 2, 14, 75, 77, 79, so the 75-gap is either 0 -> 75 (killing the openings at 2 and 14, separation 12, forcing delta = -+12 mod 29) or its mirror 2 -> 77 (killing 4 and 65, separation 61 = 3 mod 29, forcing delta = -+3). The cap law therefore does not merely BOUND the extension at this rung - it PREDICTS the admissible lifts exactly." (L418-422). Exact stopping line: "HONEST LIMIT: this is one more rung, not a law. The 2-gap sum next to a record window is an arithmetic accident of that record's neighbourhood" (L450-451).
12. The dip: "it belongs to the STEP 11->13, not to any difference class - it needs both a twin prime step (bound grows only x1.42) and a clean extension of the extremal delta-profile (h_2 gains fully, x2.27); at 17 the profile must compromise (x1.28) while the bound grows x1.74." (L55-58); "Both coincidences - and the mod-6 quantum - meet only at 13." (L200-201). Ends there.

---

## 10. docs/novel/per-j-window-analogues.md (lines 1-282, whole file)

### a. OBJECTS

1. Obligation (D) - "at a step `M -> M + q'` says the new machine's record gap does not exceed `F(M) + q'`" (L10-11).
2. The triple inequality - "ONE inequality about the old machine alone (the *triple inequality*)", the J = 3 member of the family (L11-14).
3. Step parameters - "`M = {5..y}`, `q' = nextprime(y)`, `u' = round(q'/6)`, `a = 2u'`, `b = q' - 2u'` (so `a + b = q'`, `a < b`, `s_min = a`)" (L26-27).
4. Word-legal J-window - "a run of J consecutive gaps `(g_L, w_1, ..., w_{J-2}, g_R)` such that every middle `w_i` is `0` or `±2c` mod `q'` (T2) and the nonzero classes strictly alternate, padded middles (`≡ 0`) being transparent (T3)" (L29-32).
5. Q*_J, Delta_J, Phi_J - "Q*_J(M; q') = max span of a word-legal J-window (Q*_2 = F_2(M) identically); Delta_J(M) = Q*_J - F_2(M); Phi_J(M) = max flank sum g_L + g_R over word-legal J-windows" (L34-36).
6. The per-J analogue - "`Delta_J <= s_min(q')`, one statement per J" (L38-39).
7. Literal window / padded middles - "In a **literal** word-legal J-window the `J-2` middles alternate between class `a` and class `b`" (L44-45); "Delta columns are LITERAL middles; the padded column is separated" (L103).
8. J_max(M) and A_kill(M) - table columns "J_max", "A_kill+1" (L92).
9. L(M) - "the length of the longest *realised* word of legal letters with alternating nonzero classes" (L146-147).
10. The finite lemma list - "`L3: Delta_3 <= s_min`, `L4: Delta_4 <= s_min`, `L5: Delta_5 <= s_min`" (L216).

### b. EXACT LAWS

1. "by the merge law `max_J Delta_J = F(M+q') - F_2(M)`, so the whole increment law is exactly this finite list" (L39-40). Status: stated from the merge law.
2. THEOREM A (middle-sum lemma) - "middle sum >= k*q' (J even); middle sum >= k*q' + a (J odd) with equality iff every middle takes its smallest positive representative" (L46-51). Status: "PROVED from T1-T3" (L42; L192).
3. Flank envelope under the per-J analogue - "Phi_J  <=  F_2(M) + s_min(q') - m_min(J)" (L57). Status: what "The per-J analogue therefore forces" (L54) - conditional on the per-J analogue.
4. THEOREM B (J-parity of palindromes) - "For **J even** a literal word-legal J-window is **never a palindrome** ... For **J odd** the middle class word is forced palindromic" (L65-69). Status: "PROVED from T3" (L63; L193).
5. PROPOSITION C (reversal-uniqueness) - "the set of maximising WORDS is reversal-closed; if it is a single word, that word is a palindrome" (L75-76). Status: "PROVED, given Lateral's mirror theorem" (L71; L194).
6. THEOREM D (peel bound) - "Q*_J  <=  Q*_{J-1} + min(g_L, g_R) at the argmax" (L82). Status: "PROVED, hypothesis-free" (L78; L195).
7. The Delta_J table, machines 11..41 (L92-101). Status: "SCRIPT-VERIFIED, exact, gated"; "`EMPTY` means *certified empty*, not *no data*" (L86-90). Padded values: "`Delta_3`/`Delta_4` including padded middles are +17/+20 at m31 and +1 at m37 J=4; everywhere else the padded value is below the literal one" (L104-105).
8. "`J_max(M) = A_kill(M) + 1` at all eight censused machines" (L109). Status: script-verified by two independent vehicles (L197); section 1.7: "It is a **theorem**: `Q*_J(M; q') > -inf` iff `L(M) >= J - 2` ... Hence `J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`", proof in `docs/novel/even-j-mechanism.md` section 1.1 (L143-151).
9. "`Delta_J` is bounded by a small constant uniformly in BOTH M and J: every literal cell lies in `[-3, +4]` ... (`Delta_5 = 0` exactly, at both machines where J = 5 is non-empty)" (L112-115). Status: "MEASURED (13 cells) - NOT proved" (L200).
10. m41 - "`Q*_3(41) <= 116` ... (58 candidates, 0 realised, 0 undecided) and `Q*_4(41) <= 100` ... 678 candidates, 0 undecided ... the per-J analogue is CERTIFIED at every J at 41 -> 43" (L116-121).
11. "`A_kill(41) = 3` exactly (new)" (L122-124). Status: "SCRIPT-VERIFIED, scan-free" (L198).
12. Palindrome dichotomy - "J = 3 (11 cells) maximiser is a reversal PAIR - never a palindrome; J = 4 ( 4 cells) maximiser is a reversal PAIR ...; J = 5 ( 2 cells) maximiser is UNIQUE and SELF-REVERSE - a PALINDROME, both times" (L131-134); "At every cell the maximising word is unique up to reversal" (L128). Status: "MEASURED (13 cells, exhaustive per cell)" (L199).
13. "`L(M)` at m11..m37 is `1, 1, 1, 2, 1, 3, 3, 2`, every value CERTIFIED ..., reproducing the recorded `J_max` and `A_kill` rows 16/16" (L158-159); "`J = 6` is empty at every machine m11..m43 because `L <= 3` everywhere" (L155); at m43 "31 candidates of which phase saturation refutes 23 for free" (L157).
14. Third vehicle - "21 of the 22 recorded `Q*_J` cells reproduced, 0 mismatches"; "the m31 **literal** `J = 4` maximiser ...: `(6, 25, 12, 28)`, span 71, `Phi = 34`, middle sum `37 = q'` exactly" (L161-165).
15. Gates - `perj_window.py` reproduces R68's table "(11, 8 / 16, 18 / 25, 25 / 31, 33, 34 / 39, 43 / 55, 58, 55, 55 / 68, 85, 88, 68 / 90, 90, 91)"; `perj_scanfree.py` reproduces "`Q*_4(19) = 34`, `Q*_4(29) = 55`, `Q*_4(31) = 88`, `Q*_4(37) = 91`, `Q*_5(29) = 55`, `Q*_5(31) = 68` and the EMPTINESS of `Q*_4(23)`, `Q*_5(19)`, `Q*_5(37)`" (L202-208).
16. "the peeled flanks at the measured argmaxes are 2..15" (L223-224); "`Delta_4 <= 3` at every measured step" (L226). Status: measured.
17. "`F(M) mod q'` is a legal letter at exactly one of the twelve corpus steps" (L245). Status: stated, pointer to companion note.

### c. UNEXPLAINED REGULARITIES

1. "every literal cell lies in `[-3, +4]`, against `s_min` growing linearly in `q'`" (L113) - "MEASURED (13 cells) - NOT proved" (L200).
2. "`Delta_5 = 0` exactly, at both machines where J = 5 is non-empty" (L114-115).
3. J = 5 maximiser "UNIQUE and SELF-REVERSE - a PALINDROME, both times" (L134) - 2 of 2 cells.
4. J = 3 maximiser "never a palindrome" in 11 cells (L131) - "Theorem B explains half of it (even J cannot be palindromic at all) and measurement the other half" (L138-139); no mechanism for J = 3.
5. "At every cell the maximising word is unique up to reversal (exactly one canonical class attains the maximum)." (L128-129).
6. m31 literal J = 4 maximiser has "middle sum `37 = q'` exactly" (L165) - the equality case of Theorem A, noted without comment.
7. "everywhere else the padded value is below the literal one" (L105).
8. "`F(M) mod q'` is a legal letter at exactly one of the twelve corpus steps" (L245).

### d. OWNER'S WORDS

none attributed to the human. (Attributed to "the manager", a project role: "The manager's round-27 reduction turned the depth-3 part of that into ONE inequality about the old machine alone" L11-12 - extended here to the whole family; "the manager's round-28 "extremal implies palindromic" step is **true exactly at the deep odd layer** ... and **false at J = 3 and J = 4**" L136-138; "the form the manager pre-registered (`Delta_J <= s_min`, a linearly growing budget)" L183-184 - the measured table is stated to be stronger; "For the manager's palindrome route: it applies at odd J only (Theorem B), and at odd J >= 5 it is exactly right (measured 2/2)" L227-228; "The counterfactual obstruction (manager, round 28)" L242.)

### e. CLOSINGS

1. "extremal implies palindromic" at J = 3 and J = 4. "**false at J = 3 and J = 4**, where Theorem B explains half of it (even J cannot be palindromic at all) and measurement the other half" (L138-139). Class: (ii) for even J (Theorem B, L65-67); (i) for J = 3 (11 measured cells, L131).
2. The palindrome/mirror route at even J. "the half the palindrome route of section 1.6 provably cannot reach" (L167-168); "the mirror route ... can only ever bite at ODD depth" (L180-181). Class: (ii) - Theorem B.
3. The free reduction (peel) at J >= 4. "**The free reduction cannot do J >= 4.** Theorem D peels one flank, and the peeled flanks at the measured argmaxes are 2..15 - so `Delta_J <= Delta_{J-1} + minflank` never lands inside `s_min`." (L223-225). Class: (i) - measured flanks quoted.
4. Lemmas L_J for J > A_kill(M)+1. "VACUOUS by an emptiness certificate that costs no census" (L217). Class: (ii) - emptiness certificates and the depth theorem (L146-148).
5. Open item O7. "Open item O7 of the project (exact `A_kill(41)`) - CLOSED here at 3." (L241). A resolution by computation (L122-124).
6. Novelty of the merge mechanism. "PARTIAL OVERLAP for the underlying "window merges when its interiors die" mechanism, which in the one-class sieve is Holt-Rudd's recursion" (L253-254). Class: (iii).

### f. LOOSE ENDS

1. "`Delta_J` bounded by a constant uniformly in J | **MEASURED** (13 cells) - NOT proved" (L200).
2. L3, L4, L5: "this is the depth->=3 half of its sole open input, reduced to three inequalities per step" (L236-237); "Below m47 only L3, L4, L5 are non-vacuous, and L5 is `0 <= s_min`" (L218). No proof of L3 or L4 here.
3. "The J >= 4 obligation is therefore genuinely new content, and it is where the residual work sits (it is small: `Delta_4 <= 3` at every measured step)." (L225-226).
4. ""kill the self-mirror windows" would close the deepest layer of the finite list outright" (L229-230) - stated as conditional; not carried out here.
5. The padded column: "it is the whole of the project's one failing step. `Delta_3`/`Delta_4` including padded middles are +17/+20 at m31" (L103-105) against s_min = 12 at that row (L99). No follow-up in this document.
6. "At m41 the two live cells are bounds, not exact values" (L116).
7. "The even-`J` half of the family ... is worked out in the companion note." (L167-168) - pointer.
8. "The counterfactual obstruction (manager, round 28): see the companion note in `docs/novel/uniform-order-bound.md` and section 6 of this file's round-28 append" (L242-243) - pointer; section 6 of this file is the prior-art check.
9. "below m47 it terminates at J = 5" (L110-111) - m47 and above not treated here.
10. Cell counts differ: section 1.6 lists 11 + 4 + 2 cells (L131-134); the status table says "13 cells" (L199, L200). Not reconciled in the document.
11. "21 of the 22 recorded `Q*_J` cells reproduced" (L163) - the one cell not reproduced is not identified.

### g. CONSTRUCTION ARGUMENTS

1. "The deleted openings sit at spacings the new gear's two teeth allow, and those spacings must alternate between the two teeth ... the alternation makes the middle of the window almost completely determined - only the two end gaps are free. So the J-th question has only two free coordinates, however deep J is" (L18-23). Continued in Theorem A.
2. Theorem A: "the `J-2` middles alternate between class `a` and class `b`, so the two class-counts differ by at most one; every class-`a` middle is `>= a` and every class-`b` middle is `>= b`, with `a + b = q'`. Hence ..." (L44-49). Consequence: "A literal J-window's span exceeds its flank sum by an amount that grows by `q'` every two levels of J. The per-J analogue therefore forces the flank envelope to collapse at that rate" (L53-55). Exact stopping line: "`Delta_J` bounded by a constant uniformly in J | **MEASURED** (13 cells) - NOT proved" (L200).
3. Theorem B: "the middle class word has even length and strictly alternates, so reversing it exchanges the two classes, and `a != b` at every gear" (L65-67). Complete.
4. Proposition C: "occurrence counts are reversal-invariant by the mirror involution `k -> -k`; T2 is value-wise and T3's alternation is reversal-invariant ... if it is a single word, that word is a palindrome" (L73-76). Complete given the mirror theorem.
5. Theorem D: "Deleting either flank of a word-legal J-window leaves a word-legal (J-1)-window" (L80). Exact stopping line: "so `Delta_J <= Delta_{J-1} + minflank` never lands inside `s_min`" (L224-225).
6. Depth: "`Q*_J(M; q') > -inf` iff `L(M) >= J - 2`" (L146); "`J = 6` is empty at every machine m11..m43 because `L <= 3` everywhere" (L155). Complete (proof in the companion note).
7. One-class comparison: "all removed points are `= 0 mod p_{k+1}`, so the middles of a killed run are all `= 0`, the "padded" case only" (L268-269). Complete.
8. "a 6- or 7-point pattern has small gear domains, so a J = 5 or J = 6 sweep at m41 costs seconds to minutes" (L219-221). Ends there.

---

## 11. docs/novel/phase-saturation-arity.md (lines 1-194, whole file)

### a. OBJECTS

1. Kill chain and A_kill - "A *kill chain* is a run of k consecutive old openings that ONE phase of the new gear deletes in a single stroke; the longest such run, A_kill(M -> q'), is what sets the depth the merge law has to reach" (L9-11).
2. Candidate chain and exposed offsets - "A candidate k-chain is given by its gap word w = (w_1, ..., w_{k-1}), with exposed offsets X(w) = {0, w_1, w_1 + w_2, ..., w_1 + ... + w_{k-1}} (|X| = k)" (L23-26).
3. Gear phase (K1 encoding) - "gear q blocks the residue pair {a, a + s_q} mod q for a free phase a, where s_q = -2 * 6^{-1} (mod q)" (L28-29).
4. FREE_q(X) - "Z_q \ ( (X mod q) u ((X - s_q) mod q) )" (L31).
5. Pure alternation A_k - "Let s = 2 * 6^{-1} mod q' and let A_k be the pure alternation (s, q'-s, s, q'-s, ...) of k-1 letters - the shape that carries every long chain observed in this project" (L40-42).
6. The alternation ceiling - "ceil(M -> q') := min{ k : FREE_q(X(A_k)) = {} for some q <= M } - 1" (L44).
7. Padded alternation - "(20, 98, 20) = (s,  q' + (q'-s),  s) - the alternation with ONE LAP OF PADDING inserted" (L115-117); "THE PADDED ALTERNATION FAMILY (s, q'+(q'-s), s, ...)" (L129-130).
8. Dead gear - table column: the gear q whose FREE set empties (L95).

### b. EXACT LAWS

1. THEOREM (phase saturation) - "If FREE_q(X(w)) is empty for some gear q <= M, then the word w has NO occurrence anywhere in the period of machine M" (L33-35). Status: proved ("a two-line argument", L68-77); script: "SOUNDNESS against the project's whole realised-word record: 37 words known realised at five steps (37->41, 41->43, 43->47, 47->53, 53->59) ...; the obstruction calls NONE of them zero" (L82-85); "IT REPRODUCES the structural zeros already on record: (18,35,18,35,18) at 47->53 ..., and (16,31), (31,16) at 43->47" (L86-88); agrees with `cov_count.build_pattern` (L89-91).
2. "|FREE_q(X)| >= q - 2k, so a gear q < 2k can never be discarded a priori and a gear q >= 2k+1 never fires; the whole content is at the SMALL gears 5, 7, 11." (L37-38). Status: "The cardinality remark is immediate" (L79).
3. COROLLARY (the alternation ceiling) - "an upper bound on the length of any alternating chain at that step, and it is a CLOSED FORM: X(A_k) mod q is generated by 0, s and q' mod q, so the ceiling depends only on (q' mod q, s mod q) for the two or three smallest gears" (L46-48).
4. Ceiling table (step: s, q'-s, ceiling, dead gear, measured A_kill): 31->37: 25, 12, 6, 5, 4; 37->41: 14, 27, 2, 5, 3; 41->43: 29, 14, 2, 5, 3; 43->47: 16, 31, 2, 5, 3; 47->53: 18, 35, 5, 5, 5 "<- ATTAINED"; 53->59: 20, 39, 3, 7, 4 "<- r27, CEILING + 1"; 59->61: 41, 20, 3, 5, -; 61->67: 45, 22, 4, 7, - (L95-103). Status: computed by the gate.
5. "A_kill(53 -> 59) = 4 EXACTLY, every level complete (N_3 = 8 of 36, N_4 = 1 of 18, N_5 = 0 by the overlap lemma before any decision) ... the campaign cost ONE UNSAT, 63 of its words having been refuted by SCAN BANDS and 7 by this obstruction" (L107-110). Status: gate `research/akill_verify_r27.py`.
6. "the PURE alternation (20, 39, 20) IS zero, as the ceiling 3 requires. What carries arity 4 is (20, 98, 20)" (L112-115).
7. A - ceil across the table: "-2 +1 +1 +1 0 +1" (L119-122); "at every step whose pure-alternation ceiling is 2 or 3 the answer is CEILING + 1, and the lifting word is padded every time ((14,41) at 37->41, (43,43) at 41->43, (47,47) at 43->47, (20,98,20) at 53->59)" (L124-126). Status: "four steps, not a proof" (L126-127).
8. Round-25 predictor tested at 53->59: "the pair (20,39) IS realised (witness 5,408,553,654,414,421,963, verified from the definition), and the 4-letter and 5-letter alternations are ZERO BY THEOREM"; "pair realisability is necessary (overlap lemma) and not sufficient" (L142-146).
9. "A_kill(47->53) = 5 sat at its phase-saturation ceiling exactly." (L148-149).
10. Full-level screen - "zeroes 3/11, 6/15, 6/15, 4/19 of the k=3 words and up to 27/41 of a k=4 level by arithmetic alone" (L163-164).
11. Merge-law depth - "The merge law consumes depths j <= A_kill + 1" (L154); "F(M+q') <= max_{j <= A_kill+1} Q_j(M)" (L169). Status: cited.
12. Lateral round-26 correction - ""gear 5 is the only parity-obstructed gear" is true of the round-25 GF(2) cell-orbit test and FALSE of the machine - every gear is parity-obstructed" (L176-178). Status: cited to gear-cell-decomposition.md.

### c. UNEXPLAINED REGULARITIES

1. "at every step whose pure-alternation ceiling is 2 or 3 the answer is CEILING + 1, and the lifting word is padded every time" - "That is four steps, not a proof" (L124-127).
2. 31->37: ceiling 6, A_kill 4 - "What blocks the alternation at 31->37 between k = 5 and the ceiling 6 is not decided here." (L182-183).
3. The pure alternation is "the shape that carries every long chain observed in this project" (L41-42).
4. The dead gear is 5 at six of the eight tabulated steps and 7 at 53->59 and 61->67 (L95-103); "Three different phenomena in this project now localise on gear 5's two-teeth structure." (L175); after the correction, "gear 5 remains special for the MEASURED reasons" (L179-180).

### d. OWNER'S WORDS

none attributed to the human. (A rule is referred to without attribution: "it is exactly the extrapolation this lane's standing rule 1 warns about" L127-128.)

### e. CLOSINGS

1. The round-25 predictor "A_kill(M->q') >= 5 iff the alternating pair (s, q'-s) is realised at machine M". "The predictor is REFUTED in the direction "pair realised, chain absent"" (L145). Class: (i) - witness quoted (L143), with the absent chains zero by the theorem.
2. The 5-chain as a trend. "THE FIRST 5-CHAIN WAS NOT THE START OF A TREND ... At 53->59 the ceiling drops back to 3, so the 5-chain SHAPE does not recur; 53 was special, and now there is a reason rather than an observation." (L148-151). Class: (ii) for the shape (theorem) and (i) for the value (A_kill(53->59) = 4 measured).
3. The ceiling as a formula for A_kill. "So this is an upper bound on one family and a screen on the rest, not yet a formula for A_kill." (L161-163). Class: (i) - "at 37->41, 41->43 and 43->47 the alternation ceiling is 2 while A_kill is 3, carried by padded words such as (14,41) and (47,47)" (L160-161).
4. "gear 5 is the only parity-obstructed gear". "FALSE of the machine - every gear is parity-obstructed" (L177-178). Class: cited correction from another document of the repo (no instance quoted here).

### f. LOOSE ENDS

1. "THE PHASE-SATURATION CEILING OF THE PADDED ALTERNATION FAMILY (s, q'+(q'-s), s, ...), which is the same pigeonhole applied to a different exposed set and is therefore another closed form in the small gears, with no solver" - "recorded as a pattern with the named construct that would settle it" (L128-131). Not computed in this document.
2. "OPEN: is the ceiling attained whenever the alternation is not otherwise blocked? It is attained at 47->53 and loose by 2 at 31->37. What blocks the alternation at 31->37 between k = 5 and the ceiling 6 is not decided here." (L181-183).
3. Table rows 59->61 (ceiling 3) and 61->67 (ceiling 4) have measured A_kill "-" (L102-103).
4. "not yet a formula for A_kill" (L162-163).
5. "it is finite, integer and per-machine, i.e. kernel-checkable" (L156-157) - no kernel check reported.
6. "Not yet checked (no web access in this lane)" (L187).

### g. CONSTRUCTION ARGUMENTS

1. "Every gear has only q possible phases and each phase kills a pair of residue classes; a long chain exposes many residues; once the exposed residues (together with their translates) cover all of Z_q, the gear has nowhere to stand." (L18-21); proof: "the requirement is a_q != x and a_q + s_q != x for all x in X ... If that union is all of Z_q there is no admissible a_q, so no k0 exists." (L75-77). Complete.
2. "The two-teeth structure (each phase blocks {a, a+s} rather than a single class) is what makes it fire so early: the exposed set X is effectively doubled to X u (X - s) before the pigeonhole is applied." (L62-64). Complete.
3. "X(A_k) mod q is generated by 0, s and q' mod q, so the ceiling depends only on (q' mod q, s mod q) for the two or three smallest gears." (L47-48). Exact stopping line: "HONEST LIMIT. The ceiling bounds the ALTERNATION only. A_kill is a maximum over all legal words, and the padded letters (multiples of q') give words the obstruction does not kill" (L158-160).
4. "At 53->59 the ceiling drops back to 3, so the 5-chain SHAPE does not recur" (L149-150). Stops at: "what reaches 4 is a PADDED alternation" (L153).
5. Padded family: "the same pigeonhole applied to a different exposed set and is therefore another closed form in the small gears" (L130-131). Exact stopping line: "That is four steps, not a proof" (L126-127); the construct is named, not computed.

---

## 12. docs/novel/pole-phase-law.md (lines 1-173, whole file)

### a. OBJECTS

1. H_5(1), H_p(k) - "the DFT of the full-period gap-value histogram at gear 5, H_5(1) = sum_v W1(v) e(2 pi i v/5)" (L12-13); "H_p(k) = sum_{g>=1} W1(g) omega^g" (L22).
2. The bracket B_p(k) - "B_p(k) = W1(1) + sum_{g>=2} (W1(g) - W1(g-1)) omega^{g-1}" (L25), "the difference transform" (L31).
3. Pole phase - "arg( omega/(1-omega) ) = 90 + 180 k/p degrees, EXACTLY" (L27).
4. N_r - "the residue-class counts N_r = #{gaps == r mod 5}" (L51).
5. Reflection - "v -> 1 - v (mod 5), the reflection that swaps classes 0 <-> 1 and 2 <-> 4 and fixes 3" (L54-55).
6. What_j(omega) - "sum over j-windows of omega^{window sum}" (L59).
7. Closed-form predictor - "W1_pred(g) = N2(g) prod_t (1 - N3(0,t,g)/N2(g))" (L74).
8. Models M0/M1 and M2 - "Model M2 (corridor-hardness beta-model as the sole mechanism)" (L115-117).
9. The plateau - "the pole phase plus a PLATEAU where the bracket's phase crosses zero" (L81-82).
10. Amplitude ratio - "|H_5(1)|/H_0 * mean_gap" (L88).

### b. EXACT LAWS

1. Pole identity - "H_p(k) = [omega/(1-omega)] * B_p(k)" and "arg( omega/(1-omega) ) = 90 + 180 k/p degrees, EXACTLY" (L24-27). Status: "PROVED (Abel summation ...)" (L109-110).
2. "arg H_5(1) = 126 deg  <=>  the difference transform B_5(1) is REAL > 0" (L31).
3. Measured arg B_5(1): "+3.63, +3.65, +1.82, +0.33, +0.35, +0.06, -0.23 at machines 11..31 full period; -0.34 at the machine-37 12.9% prefix. From machine 19 on, 100.00% of the frequency-1 energy of the residue-class deviation vector lies in the 126-degree direction." (L36-39). Status: MEASURED (exact integer class counts, float angles).
4. Second frequency - "Measured arg B_5(2): -31.7, -22.6, -17.4, -13.9, -11.2, -9.0, -7.0, -5.7 - monotone toward 0 at every step" (L42-43). Status: measured.
5. Gear 7 - "arg B_7(1) = -3.1, +5.1, +9.6, +12.7, +14.3, +15.4, +16.2, +17.0 - the bracket is NOT real and drifts" (L44-45). Status: measured.
6. GOLDEN CONSTRAINT - "phi^2 (N_0 + N_1) = (N_2 + N_4) + 2 phi N_3" as an "Equivalent exact reformulation" of arg H_5(1) = 126 (L49-52).
7. REFLECTION ANTISYMMETRY - "the frequency-1 component of the deviation vector is antisymmetric under v -> 1 - v (mod 5)" (L53-56). Status: equivalent reformulation.
8. Anchor sum rule - "sum_{j>=1} What_j(omega) = |sum_a omega^a|^2 - N = (2 - phi) prod_{q != 5} (q-2)^2  -  prod_q (q-2), a REAL number" (L61-64). Status: "PROVED, verified exactly" (L58); "class-count integer assertions green at machines 13-23" (L112).
9. Openings "EXACTLY uniform over A_5 = {0,2,3} mod 5 (CRT; asserted as integers at machines 13-23: class counts prod_{q!=5}(q-2), 0, prod, prod, 0)" (L65-67).
10. "W_2's arm climbs toward the pole phase as machines grow: 66.5 -> 87.7 -> 113.2 deg at 17/19/23" (L70-71). Status: measured.
11. Predictor - "reproduces the measured phase within 1.5 deg at every machine 11-31 (gear 7: within 2.5 deg, including the drift)" (L74-76). Status: MODEL (floats).
12. Model sweep - "it crosses 126 between machines 31 and 47 and drifts slowly on (-0.1 deg/machine there; 124.6 at y = 97, 117.6 at y = 499)" (L78-80); "the model predicts arg H_5(1) = 125.5-125.9 at machines 41/43" (L84-85). Status: model.
13. Amplitude - "|H_5(1)|/H_0 * mean_gap = 1.037, 1.015, 1.014, 1.019, 1.016, 1.010, 1.014 at machines 13..37" (L88-89). Status: "recorded, unexplained".
14. M2 - "REFUTED: its phases sit at -163..-169 deg for gear 5 at every beta" (L117-118).
15. Round-21 addendum - "machine 41: arg H_5(1) = +125.70 deg (335,220,558 gaps); machine 43: arg H_5(1) = +125.76 deg (319,628,891 gaps)" (L159-160); amplitude "0.16998 vs 1.015/mean_gap = 0.17012 (m41); 0.16199 vs 0.16221 (m43)" (L166-167); prefix validation at machine 31 "+125.77 deg and 0.18813 both ways" (L168-171). Status: measured on 2e9-slot prefixes.

### c. UNEXPLAINED REGULARITIES

1. "Amplitude observation (recorded, unexplained): ... the mod-5 ripple amplitude is 1/mean_gap to +-1% with no trend." (L88-90); "The 1/mean_gap amplitude near-law (constant 1.015 +- 1%): unexplained." (L138); "holds at both new machines to 0.1%" (L165).
2. "WHY the gear-5 bracket is real to +-0.4 deg across machines 19-37 while gear 7's drifts - reproduced by the closed-form model, not conceptually derived." (L134-136).
3. arg B_5(2) "monotone toward 0 at every step" (L43) - 8 values; no reason given beyond "predicted by the frame" (L40-41).
4. "W_2's arm climbs toward the pole phase as machines grow: 66.5 -> 87.7 -> 113.2 deg" (L70-71); the depth spiral "is irregular" (L70).
5. "The model's own error has a trend at gear 7" (L82-83).

### d. OWNER'S WORDS

none

### e. CLOSINGS

1. The +126 constant as an arithmetic invariant. "Mechanic's C14 unexplained phase is closed - the constant is not an arithmetic invariant to chase" (L122-123); "THE PIN IS FALSIFIED - DRIFT CONFIRMED ... machine 41: arg H_5(1) = +125.70 deg ... machine 43: arg H_5(1) = +125.76 deg ... outside the pin's 126.0 +- 0.1" (L153-163). Class: (i) - measurements quoted.
2. Model M2. "REFUTED: its phases sit at -163..-169 deg for gear 5 at every beta - recorded as a dead end" (L117-118). Class: (i).
3. Reading the phase as concentration at the +-s classes. "126 is not the 0/180 that concentration at the +-s residue classes would give" (L15-16). Class: (i) - the measured 126 against 0/180.

### f. LOOSE ENDS

1. "WHY the gear-5 bracket is real ... Open micro-question with an exact finite form per machine." (L134-136).
2. "The 1/mean_gap amplitude near-law (constant 1.015 +- 1%): unexplained." (L138).
3. "Whether the classical prime-gap mod-6/30 wave obeys the same pole-phase law (test outside the machine)." (L139-140); "the prime-gap histogram mod small p is an immediate test target" (L130).
4. "Any future residue-law modeling should difference the histogram first." (L126-127) - no follow-up here.
5. The bracket's "zero-crossing near machine 29-31 is a measured event" (L125-126) - nothing further.
6. The freq-2 line "converging to -18 deg" (L100-101) - not revisited in the addendum.
7. The model's values beyond the data ("124.6 at y = 97, 117.6 at y = 499", L80) - untested past machine 43.
8. Prior-art check "NOT YET CHECKED" (L7-8); "Not yet checked (agent without web access)" (L144).

### g. CONSTRUCTION ARGUMENTS

1. "126 degrees is the phase of the POLE of the one-sided integer lattice at frequency 1/5, and the measured constancy is the statement that the DIFFERENCED histogram carries no mod-5 phase at all." (L16-19). Exact stopping line: "not (on present evidence) an arithmetic invariant" (L82); then "the phase is a PLATEAU crossing 126, not an arithmetic invariant" (L163-164).
2. "every ordered pair of openings is the endpoint pair of exactly one window (the round-20 depth-sum identity) and the openings are EXACTLY uniform over A_5 = {0,2,3} mod 5 ... So the depth family's phases must close a polygon in C; W_1's arm at 126 deg is the first edge" (L64-69). Exact stopping line: "(the spiral is measured for j <= 25 in part 3; it is irregular ...)" (L69-70).
3. "the phase is CRT arithmetic, not noise" (L76), from the predictor's fit. Stops at: "reproduced by the closed-form model, not conceptually derived" (L135-136).

---

## 13. docs/novel/polignac-cap.md (lines 1-164, whole file)

### a. OBJECTS

1. The twin literal cap - "for TWIN pairs, a run of consecutive same-gear kills built from exact tooth spacings never exceeds 6 members" (L5-6).
2. Halved-coordinate frame - "For gap d = 2e, position n denotes the pair (2n+1, 2n+1+2e). Gear q blocks n = 0 and n = -e (mod q)." (L12-13).
3. Literal chain - "a maximal run of consecutive frame-admissible q'-kills - kills that survive gear 3 - all of which are exposed to gears 5 and 7" (L13-15).
4. Gear 3 as a filter - "Gear 3 FILTERS the candidate list rather than breaking a run: a 3-inadmissible kill is skipped and the run continues across it." (L15-16).
5. Exposed set E_e - "The exposed set E_e for gears {3,5,7} satisfies |E_e| = prod over q in {3,5,7} of (q - r_q), r_q = 1 if q | e else 2" (L17-19).
6. capOK - "`capOK e L B` the Boolean scan asserting that no literal chain exceeds L over every invertible gear class t mod 105, every exposed start, and both parities" (L22-24).
7. capOf - the function gcd class -> cap, "| 1 => 6 | 3 => 6 | 5 => 6 | 7 => 6 | 15 => 10 | 21 => 6 | 35 => 6 | 105 => 12 | _ => 0" (L32-34).

### b. EXACT LAWS

1. The eight class caps - "gcd(e,105) 1 5 7 3 21 35 15 105 / cap 6 6 6 6 6 6 10 12", theorems `cap_gcd_1 : capOK 1 6 26 = true` ... `cap_gcd_105 : capOK 105 12 26 = true` (L26-28). Status: KERNEL-CHECKED, "by decide +kernel" (L81-82), "depend on NO AXIOMS AT ALL" (L60-62, L86-87).
2. `capOf_le_twelve` - "∀ g ∈ [1, 3, 5, 7, 15, 21, 35, 105], capOf g ≤ 12" (L36). Status: kernel, "by `decide`" (L85), no axioms.
3. "the analogous literal-chain cap depends only on gcd(e, 105) where d = 2e - eight possible values" (L8-9). Status: stated; the kernel theorems are per class.
4. Sharpness - "Each cap is sharp - the scan fails at cap - 1 (checked numerically)" (L39). Status: SCRIPT-VERIFIED (L71-72).
5. "|E_e| = prod (q - r_q) IS the standard Hardy-Littlewood local count and is claimed as known, not novel" (L65-66).
6. `exists_mul_mod_eq` - "surjectivity of coprime multiples mod n; standard three axioms; the prerequisite of the single-cycle reduction, proved for reuse though the cap did not need it" (L77-79). Status: kernel.
7. "The twin row (e = 1) reproduces the mod-35 literal-cap table, cross-validating the frame change." (L42-43).
8. "Modelling gear 3 like gears 5/7 gives wrong caps 2/4 - a recorded modelling trap the kernel caught." (L16-17).
9. "gcd = 3 - the d = 0 (mod 6) case, the densest Polignac gaps - still caps at 6." (L41-42).
10. Cited measurements - "twins at the 13.3rd percentile of difficulty in their own family; F ranging 30..75 across the 2,880 coprime differences at gears <= 13" (L100-102).

### c. UNEXPLAINED REGULARITIES

1. The cap spectrum 6 / 10 / 12 by gcd class is established by kernel scan (L26-28, L81-82); the only reason written is "The two rows exceeding 6 are exactly where e absorbs the small gears (5 and 7 both divide e), enlarging the exposed set." (L39-41). The table itself gives 6 for gcd = 35 and 10 for gcd = 15 (L26-27).
2. "gcd = 3 ... the densest Polignac gaps - still caps at 6" (L41-42). No reason given.

### d. OWNER'S WORDS

none

### e. CLOSINGS

1. Modelling gear 3 like gears 5/7. "gives wrong caps 2/4 - a recorded modelling trap the kernel caught" (L16-17). Class: (i) - the wrong values are quoted.
2. Any reading of the cap as a statement about primes or infinitude. "it is not a statement about primes" (L94); "emphatically does NOT prove or approach infinitude for any d" (L117); "those results concern infinitude of prime pairs, this one a finite structural cap" (L163-164). Class: (iii) - separated from Zhang / Maynard / Polymath8 by "statement type"; no instance involved.
3. Novelty of |E_e|. "is the standard Hardy-Littlewood local factor and is used here as a cross-check, not claimed" (L161-162). Class: (iii).

### f. LOOSE ENDS

1. "the cap covers LITERAL chains only - padded structure is bounded separately (count/onset arithmetic, docs/novel/corridor-law.md)" (L92-93) - pointer; not treated here.
2. "The route is a theorem schema over all even gaps: part (B) of the factorisation is now universal, not twin-specific." (L99-100) - no follow-through in this document.
3. `exists_mul_mod_eq`: "the prerequisite of the single-cycle reduction, proved for reuse though the cap did not need it" (L78-79) - the single-cycle reduction is not carried out here.
4. Sharpness is "checked numerically" (L39, L89), not kernel-checked.
5. The third argument of `capOK e L B` (26 in every theorem, L26-28) is not explained in this document.
6. "the cap is a new kind of local datum (max run length rather than density) the HL framework does not compute" (L120-122) - no follow-up.

### g. CONSTRUCTION ARGUMENTS

1. "Gear 3 FILTERS the candidate list rather than breaking a run: a 3-inadmissible kill is skipped and the run continues across it." (L15-16). Supported by the kernel catching the alternative model (L16-17).
2. "|E_e| = prod over q in {3,5,7} of (q - r_q) ... which is why e's interaction with {3,5,7} is summarised by gcd(e, 105)." (L18-20). Leads to "Every even gap d falls into one of the eight classes, so the cap statement covers all of Polignac's family." (L38-39).
3. "The two rows exceeding 6 are exactly where e absorbs the small gears (5 and 7 both divide e), enlarging the exposed set." (L39-41). Exact stopping line: the values themselves come from `decide +kernel` scans (L81-82), with no derivation of 6, 10 or 12.
4. Scope stop: "the cap covers LITERAL chains only" (L92).

---

## 14. docs/novel/potential-arity-ladder.md (lines 1-252, whole file)

### a. OBJECTS

1. Potential and condition (*) - "For `h : Z_P → R` write (*) h(k) - h(k-1) ≥ 1 for every BLOCKED slot k" (L24-26); "osc(h) := max h - min h" (L31).
2. The LP over potentials - "`F` is exactly the optimum of a linear program over potentials" (L35-36).
3. Level-r class - "h(k) = Σ_{|U| = r} x_U( k mod ∏U ),  U ⊆ gears" (L44); "Level 1 is a per-gear potential; level `m` (all gears) is the full class" (L47-48).
4. σ(y) - "σ(y) := Σ_{5 ≤ q ≤ y} 1/q" (L62).
5. D, f_q, S_q, Σ, π_o - "`D(k) = h(k)-h(k-1) = Σ_q f_q(k mod q)` ... `S_q = Σ_{t ∈ teeth(q)} f_q(t)` and `Σ = Σ_q S_q/(q-2)`"; "`π_o = ∏(1-2/q)`" (L64-70).
6. ANOVA components - "`a_U` the mean of the ANOVA component `D_U` over the all-exposed set and `A = Σ_U a_U = E[D | open]`" (L107-109).
7. r*(y) - "the minimal feasible arity" (L134).
8. The Mertens room - "`R = r - 2σ(y)`" (L146).
9. Multiplicative form - "`w = exp(h/t)` is a Schur test on `A = BS + (BS)^T`; the tropical limit `t → 0` is Constructor's max-plus potential inequality" (L36-38).

### b. EXACT LAWS

1. The certificate - "F(M) ≤ 1 + osc(h) ... for EVERY `h` satisfying (*). It is TIGHT: `h(k) =` (distance back to the previous opening) satisfies (*) with `osc = F - 1` exactly (asserted at machines 11/13/17/19)" (L31-35). Status: PROVED (L191).
2. Nesting - "Level `r` contains level `r-1`"; "level `m` (all gears) is the full class and returns `F` exactly" (L46-48).
3. T1 (BOUNDED-STATE NO-GO) - "If `h` depends only on `k mod m` for a PROPER divisor `m` of `P`, (*) is infeasible outright" (L50-55). Status: PROVED (L191); hypothesis "every residue class mod `m` contains a blocked slot" "asserted for `m = 35, 385` at machines 11-19" (L52-53, L194-195).
4. T2 (MERTENS NO-GO AT ARITY 1) - "A level-1 potential exists only if σ(y) < 1/2" (L60-62). Status: PROVED, "exact rational arithmetic" (L191-192); "`σ(11) = 167/385 = 0.43377` but `σ(13) = 2556/5005 = 0.51069`" (L78).
5. The measured ladder (bound = 1 + osc*, bound/F): y = 11, F = 7: arity 1 23.902 (3.41x), arity 2 7.753 (1.11x), arity 3 7.000 (1.00x); y = 13, F = 11: INFEASIBLE, 17.980 (1.63x), 11.000 (1.00x); y = 17, F = 18: INFEASIBLE, 37.102 (2.06x), -; y = 19, F = 25: INFEASIBLE, "FEASIBLE, <=195.5", - (L86-90). Status: SCRIPT-VERIFIED LP; "every FEASIBLE verdict re-checked by rebuilding `h` and testing (*) at every blocked slot" (L81-84).
6. m19 arity 2 - "a certificate found on a 4,836-row subsample and then verified against all 1,237,940 blocked slots of the full period, `min step = 1.0000`" (L93-95). Status: "a PROVED feasibility"; "195.5 is a valid certificate, not the optimum" (L98).
7. Level-r averaging - "Σ_{U ∋ q} a_U ≤ (2A - 2)/q for every gear q, hence Σ_U |U| a_U ≤ (2A - 2) σ" (L111-112). Status: derived ("The same averaging carried out for a level-r class gives").
8. Threshold - "LEVEL r IS INFEASIBLE ONCE σ(y) ≥ r/2, which fits every measured cell above" (L120-122); "level 1 dies at y = 13 (σ = 0.5107); level 2 dies at y = 109 (σ = 1.0076); level 3 dies at y = 2741 (σ = 1.5002); level 4 dies at y = 483281 (σ = 2.0000)" (L124-127); "`r*(y) ≈ 2σ(y) ≈ 2 log log y`" (L129). Status: "CONJECTURED: the `σ ≥ r/2` threshold for `r ≥ 2` (derivation above, sign condition named)" (L202-203).
9. "r*(19) = 2 and P2 IS FALSE" (L138). Status: by the verified m19 arity-2 certificate.
10. Mertens room vs quality: "m11, r=1 0.132 3.41; m11, r=2 1.132 1.11; m13, r=2 0.979 1.63; m17, r=2 0.861 2.06" (L150-154). Status: "measured, 4 points, suggestive not established" (L145-146).
11. Cross-frame agreement - "the required degree grows like `2·S1(y)` ... Two unrelated certificate frames therefore produce the SAME arity law, `r* ∝ Σ_{q ≤ y} 1/q`" (L163-167). Status: comparison of two measured laws.

### c. UNEXPLAINED REGULARITIES

1. The threshold "σ(y) ≥ r/2 ... fits every measured cell above" (L120-122) while its derivation has a stated gap (L117).
2. "the certificate degrades as the room closes and (on this evidence) blows up as `R → 0`" (L156-157) - "measured, 4 points, suggestive not established" (L145-146).
3. "the arity-2 bound is 1.11x, 1.63x, 2.06x the truth at machines 11, 13, 17" (L101-102) - "MEASURED: the quality decay" (L203).
4. "Two unrelated certificate frames therefore produce the SAME arity law" (L166-167) - the common source is named ("THE DIVERGENCE OF THE RECIPROCAL PRIME SUM", L169); the agreement itself is not derived.

### d. OWNER'S WORDS

none attributed to the human. (Unattributed: "the round's spine question ("does the arity stabilise?")" L19-20. The lane's own prediction: "A PRE-REGISTERED PREDICTION OF MINE, REFUTED BY MY OWN MEASUREMENT ... "P2 - the minimal feasible arity r*(y) GROWS: r*(11) = 1, r*(13) = 2, and r*(19) >= 3."" L132-135.)

### e. CLOSINGS

1. Arity-1 certificates. "**ARITY-1 CERTIFICATES DIE AT MACHINE 13 AND NEVER RETURN**" (L79). Class: (ii) - T2 (L60-76).
2. Bounded-state certificates. "This is the structural reason bounded-state certificates mod 35/385/5005 cannot bound `F` - the same wall Constructor's bounded-state certificates hit at 23→29." (L56-58). Class: (ii) - T1; its hypothesis is asserted for m = 35, 385 (L53).
3. Prediction P2. "r*(19) = 2 and P2 IS FALSE" (L138). Class: (i) - the verified certificate (L135-137).
4. Fixed-arity rules in general. "no fixed-arity rule exists, and now with a proof for arity 1 and a threshold law for the rest" (L215-216). Class: (ii) for arity 1; for r >= 2 the threshold is "CONJECTURED" (L202). The mechanism is given a name: "the parity/Mertens barrier (`Σ 1/p` divergence as the mechanism)" (L234-235); "the arity law is Wall V with an arithmetic source" (L233-234).
5. Richer invariants. "not on richer INVARIANTS (they are all the histogram)" (L222-223). Class: (ii) - by reference to `nilpotent-invariants.md` (L13-15).

### f. LOOSE ENDS

1. "Open: prove or refute the `σ ≥ r/2` threshold for `r ≥ 2`" (L235-236); "THE GAP IS EXACTLY THAT SIGN CONDITION" (L117).
2. "find the smallest class (not necessarily an arity class) that certifies `F` at a given machine" (L236-237).
3. "transport the certificate across a merge step - `h_new` from `h_old` plus a gear-`q'` part would be the merge law in certificate form, which is not attempted here." (L237-239).
4. m19 arity 2: "the OPTIMAL bound there was not computed" (L95-98).
5. Arity-3 cells at y = 17 and y = 19 are "-" (L89-90).
6. Predicted death machines y = 109, 2741, 483281 (L125-127) - not tested.
7. "The "MERTENS ROOM" AND THE BOUND QUALITY (measured, 4 points, suggestive not established)" (L145-146).
8. "kernel-checkable at a fixed machine (a finite integer inequality)" (L220-221) - no kernel check reported.
9. T1's hypothesis is asserted for "m = 35, 385" (L53, L194-195); the text applies T1 to "mod 35/385/5005" (L57, L217).
10. Prior-art check "NOT YET CHECKED" (L9); "Not yet checked (agent without web access)" (L243).

### g. CONSTRUCTION ARGUMENTS

1. "Along a run of `L` consecutive blocked slots `h` increases by at least `L`, and a gap of `g` slots is a run of `g-1` blocked slots, so F(M) ≤ 1 + osc(h)" (L28-31). Complete and tight; "The frame loses nothing." (L38).
2. "The optimal `h` above is "distance to the previous opening" - a function of ALL gears jointly, and precisely the window indicator whose Schmidt rank round 22 measured growing." (L40-42). Leads to the level-r restriction.
3. T1: "every residue class mod `m` contains a blocked slot (the large gears block inside every class ...), so (*) forces `h(r) - h(r-1) ≥ 1` for all `r mod m`, and summing round the `m`-cycle gives `0 ≥ m`. A state that has forgotten any gear cannot see that a slot is blocked." (L51-56). Complete given the asserted hypothesis.
4. T2: "by CRT the residues are independent and uniform, and openings are the all-exposed slots, so the mean of `D` over OPEN slots is exactly `-Σ`" (L66-68); "the slots with `k ≡ t (mod q)` and every other gear exposed are blocked and nonempty (CRT); averaging (*) over them gives `f_q(t) - Σ + S_q/(q-2) ≥ 1`" (L71-73); "`Σ(1 - 2σ) ≥ 2σ`. If `σ ≥ 1/2` the left side is `≤ 0 < 2σ`. Contradiction." (L75-76). Complete.
5. Level r: "For `r = 1` the left side is exactly `A` and the contradiction closes (that is T2). For `r ≥ 2` closing it needs a lower bound on `Σ_U |U| a_U` in terms of `A`; `Σ_U |U| a_U ≥ r A` holds whenever the `a_U` are all `≤ 0`, and then `σ ≥ r/2` is contradictory." (L114-117). Exact stopping line: "THE GAP IS EXACTLY THAT SIGN CONDITION - stated here rather than papered over." (L117-118).
6. "a fixed arity stays FEASIBLE for a very long time while its BOUND becomes worthless, which is why feasibility alone is the wrong statistic to watch" (L142-143). Rests on the measured ladder (4 points, L145-146).

---

## Item counts (numbered items per letter, per document)

| doc | a | b | c | d | e | f | g |
|-----|---|---|---|---|---|---|---|
| 1 merge-law | 14 | 16 | 3 | 0 | 2 | 9 | 5 |
| 2 mirror-parity-laws | 27 | 36 | 6 | 0 | 9 | 12 | 18 |
| 3 moment-degree-ceiling | 13 | 17 | 4 | 0 | 7 | 9 | 9 |
| 4 nilpotent-invariants | 12 | 11 | 1 | 0 | 5 | 6 | 7 |
| 5 nontensor-sector | 9 | 11 | 4 | 0 | 3 | 6 | 7 |
| 6 old-machine-spectrum | 16 | 24 | 6 | 0 | 10 | 11 | 10 |
| 7 paired-hlb-cycles | 16 | 17 | 3 | 0 | 4 | 9 | 11 |
| 8 paired-holt-recursion | 7 | 9 | 2 | 1 | 1 | 7 | 4 |
| 9 paired-jacobsthal-values | 15 | 28 | 13 | 0 | 12 | 11 | 12 |
| 10 per-j-window-analogues | 10 | 17 | 8 | 0 | 6 | 11 | 8 |
| 11 phase-saturation-arity | 8 | 12 | 4 | 0 | 4 | 6 | 5 |
| 12 pole-phase-law | 10 | 15 | 5 | 0 | 3 | 8 | 3 |
| 13 polignac-cap | 7 | 10 | 2 | 0 | 3 | 6 | 4 |
| 14 potential-arity-ladder | 9 | 11 | 4 | 0 | 5 | 10 | 6 |
| TOTAL | 173 | 234 | 65 | 1 | 74 | 121 | 109 |

LANE 28 COMPLETE
