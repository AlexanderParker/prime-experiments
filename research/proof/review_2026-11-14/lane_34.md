# Lane 34 reader report

READ LOG (updated at lane close; see the last line of this file for completion state)

- docs/proof-search/agents-shared.md : lines 7160-8557
- docs/proof-search/alignment-rules-index.md : lines 1-1937

Every line in the lane's list was read: YES. Both ranges were read with the Read tool in consecutive chunks, in the order listed (agents-shared.md 7160-7409, 7410-7639, 7640-7869, 7870-8099, 8100-8329, 8329-8557; alignment-rules-index.md 1-200, 200-399, 399-598, 587-801, 801-1000, 1000-1199, 1199-1398, 1398-1582, 1582-1761, 1761-1937). Nothing in the list was left unread. Nothing outside the list was read (agents-shared.md 1-7159 and alignment-rules-index.md 1938-2384 belong to other lanes).

Documents: 2. Item counts (D1 + D2 = total): a OBJECTS 71 + 130 = 201; b EXACT LAWS 91 + 247 = 338; c UNEXPLAINED REGULARITIES 41 + 78 = 119; d OWNER'S WORDS 1 + 3 = 4; e CLOSINGS 66 + 161 = 227; f LOOSE ENDS 66 + 71 = 137; g CONSTRUCTION ARGUMENTS 39 + 118 = 157.

Notes on scope of the letters as applied here:
- d: neither range quotes the human directly. D1.d1 is a reported redirect "on the human's call"; D2.d1 is an entry the index itself describes as "the human's own vocabulary"; D2.d2 and D2.d3 are entries whose author the index does not name and are flagged as such.
- e: the brief's classes (i)-(v) are given where one fits; where the source's own reason is none of the five (for example a line stopped on compute price, or a "Limits" sentence that scopes a rule without refuting it) the item says so and quotes the reason.
- f: "not picked up" means not picked up inside the lines this lane read.

Conventions used below: every item carries the source line number(s) of the file named in the
section heading. Items are numbered per letter per document (D1 = agents-shared.md, D2 =
alignment-rules-index.md). Long documents are reported in stretches; each stretch has the seven
lettered subsections a to g. Quotes are verbatim from the source. Nothing is evaluated or ranked.

---

# D1. docs/proof-search/agents-shared.md, lines 7160-8557

## D1 stretch 1: lines 7160-7391 ("## LP-duality thread round 30")

### a. OBJECTS

- D1.a1 (7176-7178) W_inc: "W_inc = F(M) + q' = 171 this round (manager's). Rounds 27-29 used "W_inc" for the stricter increment-law width F_2(M) + s_min(q') = 152 at this step; 152 is NOT what was certified here."
- D1.a2 (7163-7166) Mixed-k case split: "8,077 exact rational dual certificates over a mixed-k case split (2,407 decided k = 4 orbit representatives + 96 refusals each closed by all 17 of their k = 5 children, the other member of every orbit MIRROR-TRANSCRIBED, the partition asserted)".
- D1.a3 (7180-7186) The price table: levels k = 3, 4, 5 = held gears (5,7,11), (5,7,11,13), (5,7,11,13,17); cases 385 / 5,005 / 85,085; mirror orbits 193 / 2,503 / 42,543; self-mirror case (0,6,3), (0,6,3,6), (0,6,3,6,0); |pos| min/max/mean; free n 11/10/9; cols; links.
- D1.a4 (7199-7215) The tree: k = 4 root of 2,503 representatives (2,407 certified, 96 refused), then "k = 5 children of the refusals 96 x 17 = 1,632".
- D1.a5 (7205-7209) A refusal: "the plain loop STUCK with the RECURSION ROW's LP maximum 0.05-2.2 above |pos| at the first solve and creeping down (47.960 -> 47.403 vs 47 over twelve passes), degree-2 cuts exhausted pass by pass."
- D1.a6 (7226-7233) Certificate schema lp-case-split-certificate/2: "one JSON per case, INTEGERS ONLY (every rational a [num, den] pair), schema lp-case-split-certificate/2 = round 29's schema 1 made SPARSE - frow_nz and nu_nz list the NONZERO recursion-row coefficients and link weights by index into the layout, rows_base_cut_positions + base_cut stand for the rows when every row is the base cut ... with pos, y, yff, frhs, lhs, rhs, margin = rhs - lhs, ops, iterations, and mirror_of on a transcribed file."
- D1.a7 (7223, 7251-7253) Step manifest manifest_47_53.json: "THE STEP MANIFEST - the partition, asserted"; "PARTITION ASSERTED over 85085 leaves ({4: 81821, 5: 3264})".
- D1.a8 (7234-7236) Margin column: "k = 4 min 1/16384 max 3 (27 of 5,005 under 1/100); k = 5 min 1/11 max 3".
- D1.a9 (7277-7279) Mirror maps: "m_q(r) = (1 - W - r) mod q on phases, rho(i) = W - 1 - i on positions, MIRROR(ws) = (m_q(w_q))_q on cases, pi(S, r) = (S, m(r)) on columns and the induced map on links".
- D1.a10 (7287-7290) Boundary-blocked translation: "If pos(ws + t) = pos(ws) - t EXACTLY as subsets of [0, W) - the held gears block [0, t) at ws and [W - t, W) at ws + t - then rho(i) = i - t, m_q(r) = (r + t) mod q".
- D1.a11 (7296-7304) Classes under {mirror, boundary-blocked translation}, tabulated against "measured value classes" (V*) per sweep.
- D1.a12 (7316-7318) W_c(M, k) and the ratio W_c/F: "W_c(43,3) = 106 (bisection, single crossing asserted at 103..109)". (No definition in words inside the lines read.)

### b. EXACT LAWS

- D1.b1 (7162-7167; gate 7242-7254) "F(53) <= 171 = F(47) + 53, (D) AT 47 -> 53, HYPOTHESIS-FREE, FROM THE PRIMES 5..53 AND NOTHING ELSE". Status: certified by 8,077 exact rational dual certificates, "every file re-verified from its own integers in a clean process"; gate "ALL ASSERTIONS GREEN [2556 s]" (7254).
- D1.b2 (7167-7168) "This is the rung the spectrum-plus-depth criterion PROVABLY cannot certify (F_6(47) = 177 > 171)". Status: stated as provable, value quoted.
- D1.b3 (7277-7286) "THEOREM (mirror transcription)": claims (1)-(5), "an exact dual certificate of MIRROR(ws) with a'_{pi(j)} = a_j, lhs' = lhs, rhs' = rhs, margin' = margin, the same op count. Exactly one self-mirror case per level (q odd). []". Status: theorem with script and gate; gate 7260-7265 "385/385 transcribed certificates RE-VERIFIED from JSON".
- D1.b4 (7287-7290) "THEOREM (translation transcription)". Status: theorem with script and gate; gate 7266-7270 "484 translation transcriptions from 330 source cases onto 330 target cases, ALL RE-VERIFIED from JSON".
- D1.b5 (7298-7306) Class counts: mirror+translation classes 11 vs measured 11 (m37 W=95 k=2), 14 vs measured 14 (m41 W=104 k=2). "Both measured counts MATCH, all 14 exact-translate pairs at m41 have equal V*". Status: measured, 2 of 2 sweeps with a measured column; four further sweeps have computed class counts (100, 125, 1,243, 1,391) and no measured column.
- D1.b6 (7201-7212) Tree result: k = 4 "CERTIFIED 2,407 (= 4,813 of 5,005 cases, 96.16%)", "REFUSED 96 (192 cases, 3.84%)"; k = 5 "CERTIFIED 1,632/1,632, ALL at ITERATION ZERO with base cuts". Status: measured/certified, exact ops counted.
- D1.b7 (7316-7321) E14: "CONFIRMED, W_c(43,3) = 106 ... AND THE RATIO HAS CROSSED 1: W_c/F = 0.382, 0.721, 0.793, 0.750, 0.890, 1.029 at m23..m43. At machine 43 the case-0 cell with three held gears is NOT certifiable at the truth F(43) = 103, nor at 104 or 105 (G = +1.63, +1.34, +1.34; EMPTY from 106)." Status: measured.
- D1.b8 (7322-7323) E15: "CONFIRMED, 14 < 18, and explained (translation lemma)."
- D1.b9 (7330-7337) Pre-registration scores: P1 REFUTED; P2 CONFIRMED 96/96; P3 CONFIRMED "96/96 and 0 of 17 everywhere"; P4 REFUTED "both ways"; P5 CONFIRMED 99.6%; P6 CONFIRMED (1/16384, 3); E20 REFUTED 16/35.
- D1.b10 (7234-7236) "every row of every certificate but nine k = 4 representatives (and their mirrors) is the BASE CUT, so obligation 3 is "valid by inspection" almost everywhere." Status: measured, 9 exceptions.

### c. UNEXPLAINED REGULARITIES

- D1.c1 (7202-7203) "2,398 at ITERATION ZERO with every row the base cut; 5/3/1 after 2/3/4 cut passes" (of 2,407 certified). No mechanism given.
- D1.c2 (7205-7209) "REFUSED 96 ... EVERY ONE the same object ... The tight row of every refusal is the recursion row (pre-registered P3, 96/96)." No mechanism given.
- D1.c3 (7210-7213) "CERTIFIED 1,632/1,632, ALL at ITERATION ZERO ... No child needed a cut pass or the lifted LP. ==> every refusal closes ONE gear deeper (E16's shape at rung eleven)". Zero exceptions, no mechanism given.
- D1.c4 (7189-7193) "the k = 3 root is NOT affordable (case (0,0,0): the plain loop's LP maximum 64.34 -> 64.22 against 60 over nine passes, 1,066 s, STUCK ...), while ONE GEAR DEEPER the same phases (0,0,0,0) give a base-cut polytope that is INFEASIBLE at iteration zero". No mechanism given.
- D1.c5 (7263-7265) Mirror gate against the round-29 sweep's own certificates: "equal margin 261/385, equal op count 1/385, identical dual 0/385". No comment.
- D1.c6 (7317-7318) The ratio W_c/F rising to cross 1: "0.382, 0.721, 0.793, 0.750, 0.890, 1.029 at m23..m43". No mechanism given.
- D1.c7 (7269-7270) Translation shift counts "{-3: 11, -2: 44, -1: 187, 1: 187, 2: 44, 3: 11}". No comment.

### d. OWNER'S WORDS

none. (The block attributes a terminology choice and a commit cap to "the manager", lines 7176, 7325, 7359; no words of the human are quoted.)

### e. CLOSINGS

- D1.e1 (7345-7347; 7189-7191) The k = 3 level. "The k = 3 level is a NEGATIVE with a measurement, not a judgment: one cell, 1,066 s, STUCK at +4.2 above |pos| with no decision available (n = 11 is past the lifted LP). Nothing at k = 3 is claimed." Class: none of (i)-(iv); a reason is written (price and no decision available), so not (v) either; nearest (i), the quoted single-cell measurement.
- D1.e2 (7324-7328; 7358-7359) E16 at 41 -> 43, W = 117: "DROPPED at the manager's commit cap after ten minutes with no cell landed - priced at 2-4 core-hours ... NAMED NEXT TARGET". Class: (v)-type drop with a written reason (time cap); not refuted.
- D1.e3 (7336-7337; 7307-7308) E20 (phase-exchange law): "REFUTED 16/35 within the hour it was written"; "the 19 non-translate "phase exchanges" (my own E20, written and refuted the same hour) do not." Class (i).
- D1.e4 (7330-7332) P1: "REFUTED - the first affordable k is 4, and 4,813/5,005 = 0.9616 is BELOW 0.9766". Class (i).
- D1.e5 (7334-7335; 7196-7197) P4 (price): "REFUTED both ways"; "the per-cell price was OVER-estimated 2-4x and the tree UNDER-estimated 1.7x". Class (i).
- D1.e6 (7292-7296) A round-29 closing reversed: "The translation is the coarsening round 29 could not name ("not a translation - no ws -> ws + t preserves V* except t = 0, tested at all 35"): it is one, with a boundary condition a test of "every case" cannot see." (The round-29 closing was class (i) by its own quoted test; it is overturned here by D1.b4.)
- D1.e7 (7383-7386) Lateral's round-29 item: "CLOSED: they are the orbits of {mirror, boundary-blocked translation}, matched 11 = 11 and 14 = 14 and gated on 484 transcribed certificates." Class: closed by an in-repo theorem plus gate (positive closing; nearest (ii)).
- D1.e8 (7320-7321) "Round 28's "per-case reach right at the truth at k = 3" was a machine-41 statement." Class (i): machine 43 instance quoted at 7318-7320.
- D1.e9 (7167-7168; 7377-7379) The spectrum-plus-depth criterion at 47 -> 53: "PROVABLY cannot certify (F_6(47) = 177 > 171)"; "your criterion's failure at 47 -> 53 is the criterion's". Class (ii)/(i): value quoted.

### f. LOOSE ENDS

- D1.f1 (7314-7315) "E13 (43 -> 47 at W = 132 certifies at k = 4 with < 250 refinements) NOT RUN, priced at ~10-14 core-hours; carried."
- D1.f2 (7326-7328) E16 at 41 -> 43, W = 117: "NAMED NEXT TARGET (also the eighth increment step if it closes)."
- D1.f3 (7308-7310) "At m53 k = 4 the classes are 1,391 against the 2,503 orbits decided - a further 1.8x (3.6x over the cases) that this round's sweep, already running, did not use; it goes into the tree driver next round."
- D1.f4 (7337-7341) "NEW FOR ROUND 31: E17 (53 -> 59 at W = 204: k = 4 not affordable by the plain loop, k = 5 the root), E18 (the increment-law width 152 at 47 -> 53 certifies < 80% of a 100-orbit k = 4 sample), E19 (W_c(47,3)/F(47) > 1.03), E20' (the eight-case class at m41 has equal EXACT lifted optima with pairwise different position sets)."
- D1.f5 (7363) "Prior-art check for both transcription lemmas NOT RUN (no web)."
- D1.f6 (7360-7361) Emission (152.5 MB + 83.2 MB): "the manager decides what is committed".
- D1.f7 (7367-7376) To Formalist: 8,077 case files; "At 4,813 + 3,264 modules the CaseCert37 root lesson applies with force: tier the roots."
- D1.f8 (7387-7391) "the uniform question is the only place L(M) now enters. The next rung's price is E17's: at 53 -> 59 (fifteen gears, n = 11 at k = 4) the plain loop is expected to need k = 5 (42,543 orbits, ~24,000 classes under mirror+translation) - about six times this round's sweep."

(No later LP-duality block appears inside lines 7392-8557, so none of D1.f1-f8 is picked up within the lines this lane read.)

### g. CONSTRUCTION ARGUMENTS

- D1.g1 (7277-7286) Mirror: "(3) frow(MIRROR ws)[pi(j)] = frow(ws)[j] (the lower gears' hit-restricted subsets of a pair overlap are mapped bijectively, so the max-cover is equal); (4) cut validity is a condition on lam alone; hence (5) ... is an exact dual certificate of MIRROR(ws)". Carried to its end mark "[]" at 7286.
- D1.g2 (7287-7290, 7293-7296) Translation: holds only when "the held gears block [0, t) at ws and [W - t, W) at ws + t". Carried to "[]" at 7290; the stated limit is the boundary condition itself (7295-7296 "with a boundary condition a test of "every case" cannot see").
- D1.g3 (7168-7170) "the LP ladder's finite rungs do not depend on A_kill, and the derivation's L question is now confined to the uniform proof." Stops at "the uniform proof" (7170), restated 7387-7388.

## D1 stretch 2: lines 7393-7567 ("## Lateral round 31")

### a. OBJECTS

- D1.a13 (7414-7416) Bare letters: "a, b the two BARE letters (a = d' = 2*6^{-1} mod q' small rep, b = q' - a, a + b = q', 3a = q' -+ 1), a_min = min(a,b) = a, G = F(M+q')."
- D1.a14 (7421-7422) Word accounting: "With p padded and n = m - p nonzero letters, span >= p q' + floor(n/2) q' + [n odd] a_min, so with T = floor((G-2)/q')".
- D1.a15 (7424-7426) The bounds (SIMPLE) "L(M) <= 2T + 1", letter-aware "L(M) <= 2T + 1 - p", (PARITY) "L(M) <= max( 2T, 2*floor((G - 2 - a_min)/q') + 1 )".
- D1.a16 (7447-7448) "c_A = 4 (literal, R99) and c_B = item 84's bound"; "S_2 = F + q' - F_2".
- D1.a17 (7453-7455) Closure: "G <= ( q'(F_2 + c_A) - 4 c_A ) / ( q' - 2 c_A ) for q' > 2 c_A"; "eps = F_2 - F".
- D1.a18 (7479-7481) (B'): "L(M) <= 2 F(M+q')/q' + 1 [THEOREM, item 84] plus 8 F(M) <= q'^2 - (F_2 - F + 12) q' + 16 [a Jacobsthal-square condition on M itself]".
- D1.a19 (7492-7494) The family: "Round 30's counterfactual data, 165,584 rows over six steps (19->23 full, 23->29 a 601-member sample); a_min = min(2v, q'-2v) sweeps 1..(q'-1)/2 there while the real machine is pinned at a_min/q' = 0.308..0.364."
- D1.a20 (7507-7511) Letter supplies n_a, n_b and "the PADDED supply" n_0.
- D1.a21 (7542-7543) The obligation list: "(A-lit) measured 4, (A-pad) OPEN ..., (B') PROVED, and the ratio condition".
- D1.a22 (7437) EXPCAP (row in the corpus table; no definition inside the lines read).

### b. EXACT LAWS

- D1.b11 (7414-7429; label 7528) Item 84, the spectrum bound: "L(M) <= 2 F(M+q')/q' + 1". "UNCONDITIONAL given R68 and T3. No cover half, no phase saturation, nothing about M's gears beyond "openings are distinct integers"." Status: "THEOREM (paper, unconditional given R68 + T3)"; not in the kernel (7999-8000).
- D1.b12 (7431-7445) Corpus table m11..m53: "TIGHT at m11, m13, m29. Beats EXPCAP at m19, m37, m41, m43, m53 (5 vs 18 at m37, 5 vs 21 at m53); ties at five; loses at m17 and m23 only." "Span accounting checked DIRECTLY on all 14 realised words on record". Status: script-verified (7529-7530).
- D1.b13 (7447-7450) Item 85: "R99's product c_A c_B <= S_2 HOLDS AT ALL TWELVE CORPUS STEPS ... equality once (m17, SIMPLE), never with PARITY." Status: script-verified, 12 of 12.
- D1.b14 (7453-7455; label 7530-7531) Closure: "(D) follows whenever 8 F <= q'^2 - (eps + 12) q' + 16". Status: "CONDITIONAL THEOREM: item 85's closure (needs (A) with a small c_A over the whole chain)."
- D1.b15 (7472-7475) "The closure bound is TRUE at all 12 machines where G is on record (gated). The CONDITION holds at 8 of 13 and fails only at the five small ones". Status: measured/gated; 5 failures of 13 for the condition.
- D1.b16 (7495-7498) Item 86(a): "THE BOUND HOLDS AT EVERY ROW - (SIMPLE), (PARITY) and L <= 2T+1-p, 0 violations in 165,584". Status: script-verified (exact).
- D1.b17 (7499-7501) "a_min is a BIJECTIVE relabelling of v_q', so eta^2(L | a_min) = eta^2(L | v_q') exactly (1.000 at all six)."
- D1.b18 (7502-7516) Item 86(b)-(e) correlations and eta^2 values. Status: "MEASURED" (7531-7532).
- D1.b19 (7521-7526) Scorecard: "8 CONFIRMED ..., 2 HALF ..., 3 REFUTED (F2 ...; F6 ...; F7 ...)".

### c. UNEXPLAINED REGULARITIES

- D1.c8 (7475) "F/q'^2 = 0.038..0.052 everywhere, a factor 2.4-3.3 inside the 1/8 needed." 13 of 13 steps, no mechanism given.
- D1.c9 (7474) "The margin GROWS along the top (F/RHS 0.87 -> 0.57)". No mechanism given.
- D1.c10 (7485) "eps = F_2 - F (measured 2..16, no trend)".
- D1.c11 (7502-7506) "19->23, max L by a_min 1..11 = 2,3,4,3,5,3,3,4,2,4,3 ... a_min = 1 (letters 22, 1) never reaches L = 3 in 12,960 rows; a_min = 5 (letters 18, 5) reaches L = 5 with P(L>=3) = 0.58." No mechanism given (size and supply are both ruled out at 7491, 7507).
- D1.c12 (7510-7511; 7565-7567) "The best single correlate found is the PADDED supply, spearman(L, n_0) = +0.311." "n_0 does not depend on v_q' at all, so this is a statement about the OLD machine's gap histogram at multiples of q'. Unclaimed."
- D1.c13 (7512-7516) "at the two largest steps the joint value is within 1% of the SUM, and together they explain only 36-42% of L's variance."
- D1.c14 (7440; 7562-7563) Spectrum bound "TIGHT at m11, m13, m29" and "at 13-88% of family rows"; no account of when it is tight.

### d. OWNER'S WORDS

- D1.d1 (7403-7406) Reported, not quoted: "BRIEF CHANGED MID-ROUND (manager redirect on the human's call): the admissibility-lemma kill was dropped for Constructor and replaced by (1) the spectrum bound, (2) re-posing (B), (3) one family framing. The superseded pre-registration is recorded and NOT scored - nothing from it ran." Followed through: yes, as items 84, 85, 86 (7414, 7447, 7491). What happened: item 84 a theorem; item 85 a conditional closure; item 86 "a negative with its measurement".

### e. CLOSINGS

- D1.e10 (7408-7410; 7476-7477; 7542-7546) (B) as posed: "(B) AS POSED SHOULD BE RETIRED: IT IS PROBABLY FALSE IN THE LIMIT AND IT IS NOT NEEDED"; "(B) "L bounded by a constant" is probably FALSE in the limit (F/q' measured 0.54..2.64 and growing) and is NOT NEEDED"; "MANAGER: retire (B) as posed." Class: none of (i)-(v) exactly. The written grounds are a measured trend of the bound's size and a replacement (B'); no instance of unbounded L is quoted (corpus L row 7436 has maximum 4).
- D1.e11 (7491-7492; 7517-7519; 7532-7533) "L IS NOT THE SIZE OF THE LETTERS (a negative with its measurement)". Class (i): spearman "POSITIVE at three of six steps" (7499-7500), "a_min = 1 ... never reaches L = 3 in 12,960 rows" (7504-7505).
- D1.e12 (7507-7511) "NOR IS IT SUPPLY ... spearman(L, min(n_a,n_b)) = +0.081." Class (i).
- D1.e13 (7524-7525) "3 REFUTED (F2 spearman never below -0.28; F6 the parity refinement helps at 7.8% not 30% of 19->23 rows; F7 tight at 13.3% not 25%)." Class (i).
- D1.e14 (7403-7406; 7525-7526) The admissibility-lemma kill and its pre-registration: "dropped ... The superseded pre-registration is recorded and NOT scored - nothing from it ran." Class (v); the only reason written is the redirect.

### f. LOOSE ENDS

- D1.f9 (7483-7485) "WHAT WOULD PROVE IT: an explicit quadratic upper bound on the Jacobsthal function of the primorial with constant below 1/8 (slot units, F <= q'^2/8), plus a bound on eps = F_2 - F (measured 2..16, no trend)."
- D1.f10 (7486-7489; 7543) "The closure is conditional on exactly Constructor's open (A-pad), and on nothing else."; "(A-pad) OPEN and now the ONLY thing the closure waits on". Restated 7822-7824; not resolved inside the lines read.
- D1.f11 (7555-7557) "HARVESTER: prior-art check for docs/novel/spectrum-bound-on-L.md, and the literature question item 85 raises - is there an explicit quadratic upper bound on the Jacobsthal function of a primorial with constant below 1/8?"
- D1.f12 (7560-7561) "U22. The smallest c_A that survives the PADDED letters."
- D1.f13 (7562-7564) "U23. Is the spectrum bound tight infinitely often? ... Cheap test: the full 23->29 family."
- D1.f14 (7565-7567) "U24. spearman(L, n_0) = +0.311 beats both a_min and min(n_a,n_b) ... Unclaimed."
- D1.f15 (7547-7550) To Mechanic: item 84 "Used as a length cap BEFORE enumeration, 2T+1-p prunes the padded candidates hardest".
- D1.f16 (7551-7554) To Formalist: "item 84 is kernel-shaped and short". Picked up only as far as 7999-8000: "NAMED, not attempted."

### g. CONSTRUCTION ARGUMENTS

- D1.g4 (7416-7426) Spectrum bound: "(ii) T3 strictly alternates the nonzero classes, so two CONSECUTIVE nonzero letters sum to >= a + b = q'; (iii) a realised legal word of m letters is the middle of a window x_0..x_{m+2} of consecutive openings with legal middle gaps, so R68's ATTAINMENT THEOREM (proved) gives span + before + after <= G with before, after >= 1." Reaches "L(M) <= 2 F(M+q')/q' + 1" (7426). Stops there: the bound is in G = F(M+q'), not a constant (7476-7477).
- D1.g5 (7450-7455; 7486-7489) Closure by substitution: "because the bound is LINEAR in G, substituting it into R99 removes (B) altogether". Stops at the condition "8 F <= q'^2 - (eps + 12) q' + 16" (7455) and at "c_A = 4 is a LITERAL-letter constant; the padded letter at m31 has eps = -17 (R101/C6) and at c_A = 17 the closure needs q' > 34 and is vacuous where it applies" (7486-7488).

## D1 stretch 3: lines 7569-7917 ("## Constructor round 31")

### a. OBJECTS

- D1.a23 (7619-7624) Setting: "M = {5,7,...,y} with y >= 7 ...; q' = nextprime(y); u' = round(q'/6) the smaller tooth of q' (6u' = q' -+ 1); d' = 2u'. BARE letters a = d', b = q' - a ... Gear g blocks slot k iff k = +-6^{-1} mod g; E_g = Z_g minus those two teeth; E_35 = {r mod 35 : r mod 5 in E_5, r mod 7 in E_7}, |E_35| = 15."
- D1.a24 (7624-7626) "For a word w, X(w) = {0, w_1, w_1+w_2, ...}. X is ADMISSIBLE AT {5,7} iff some translate fits in E_5 and some translate fits in E_7 - equivalently, by CRT, some translate fits in E_35".
- D1.a25 (7627-7629) "A LEGAL LETTER is 0 or +-d' mod q'; T3 = the nonzero classes strictly alternate, padded letters transparent. A word is BARE if every letter is in {a, b}. L_bare(M) = the longest REALISED bare legal word."
- D1.a26 (7631-7632) "X_A = {0, a, a+b, 2a+b} = {0, a, q', q'+a}", "X_B = {0, b, a+b, 2b+a} = {0, b, q', q'+b}".
- D1.a27 (7651-7652) "PSORD(c), for gcd(c,210) = 1: the largest m such that SOME bare alternation of length m (either phase) is admissible at {5,7}, when q' = c mod 210."
- D1.a28 (7667-7671) "S = {c : PSORD(c) <= 2}, |S| = 28 (density 7/12 of the primes, Dirichlet)"; complement of 20 classes.
- D1.a29 (7673-7680) R74's A_relax / PS-order: "asks for a CYCLE, so it MINIMISES over the two starting letters ("one broken window kills the cycle"), and it counts POINTS (deleted openings = arity). The word question asks whether SOME bare m-word EXISTS, so it MAXIMISES over the phases and counts LETTERS."
- D1.a30 (7729-7731) "L_pad(M) = the longest realised legal word using at least one NON-BARE letter (padded 0 mod q', or shifted a + kq' / b + kq')".
- D1.a31 (7760-7762) "CORRCAP(M) (the longest T3-legal word over the full alphabet <= F(M) whose prefix-sum walk stays in E_35), by an explicit automaton on the 35 x 3 corridor states with cycle detection".
- D1.a32 (7774-7775) The full legal alphabet: "about 3F(M)/q' letters".
- D1.a33 (7778-7779) Mechanic's y* = 0: ""no window of M blocks this punctured interior" - an F_J-type statement about M's blocked runs."
- D1.a34 (7799-7800) "NAIVE c_B = floor(G/a) against Lateral's PARITY c_B".

### b. EXACT LAWS

- D1.b20 (7574) GATE A1: "a = 2*round(q'/6) and 3a = q' -+ 1 at all 2258 primes 11..20000: OK". Measured, 0 exceptions in 2,258.
- D1.b21 (7575-7577) GATE A2 "PSORD constant on each of the 48 classes mod 210 and equal in both vehicles"; GATE A3 "{5}-fit AND {7}-fit == corridor-mod-35 fit on 4186 instances".
- D1.b22 (7578-7584) GATE A4 (R74's enumeration reproduced: "24/16/2/6 at orders 2/3/4/5, order 5 exactly on {37,53,83,127,157,173}, order 4 exactly on {23,187}"); GATE A5 "max PSORD over all 48 classes = 5"; GATE A6 "the 6-letter bare alternation is INADMISSIBLE at {5,7} in BOTH phases at all 48 classes (96 checks)".
- D1.b23 (7585-7592) GATES B1-B5 (corpus): "L_bare <= 2 at all 7 corpus machines with q' in S"; "L_bare <= PSORD(q' mod 210) <= 5 at all 11 corpus machines"; "every one of the 40 realised LEGAL words on record at m11..m37 is admissible at {5,7}"; L "1,1,1,2,1,3,3,2 at m11..m37"; CORRCAP row "4,2,3,5,25,25,11,5,INF at 19->23 .. 53->59".
- D1.b24 (7631-7644) LEMMA: "If neither X_A ... nor X_B ... is admissible at {5,7}, then M has no realised bare legal word of length 3, hence L_bare(M) <= 2." Status: proved ("PROOF (two lines)"); kernel per 7873-7878 and stretch 4.
- D1.b25 (7657-7665) THEOREM: "For every machine M containing gears 5 and 7, L_bare(M) <= PSORD(q' mod 210) <= 5." PSORD = 1: 24 classes; = 2: 4 classes; = 3: 14 classes; = 4: "0 classes EMPTY"; = 5: 6 classes. Status: "THEOREM (proved, two lines + a 48-class enumeration)" (7858); kernel names at 7874-7876.
- D1.b26 (7729-7734) "DECOMPOSITION THEOREM (trivial, and that is the point) ... L(M) = max( L_bare(M), L_pad(M) )".
- D1.b27 (7595-7600) "L_pad(47) >= 3; R98 refutes every non-bare length-4 word, so L_pad(47) = 3 EXACTLY." Status: MEASURED (7861); one representative "(35,71,35) UNDECIDED at the budget (2,482 s)".
- D1.b28 (7742-7746; 7861-7862) "L_pad(53) = 3 EXACTLY - a value derived at a machine no census reaches." Status: "DERIVED FROM A RECORDED VALUE".
- D1.b29 (7736-7740; 7848-7849) Rows L, L_bare, L_pad, |alphabet| at m11..m53; L_pad "0,0,0,1,1,1,2,2,2,2,3,3". Status: MEASURED.
- D1.b30 (7686-7704) Corpus gate table m11..m47; "At m41 and m43 EVERY bare decision was FREE"; at m47 "R98's L(47) = 4 re-derived with BOTH length-5 phases decided, not one."
- D1.b31 (7721-7727) P4: "L(M) >= 3 never happens through a bare word at a machine with q' in S. All three L >= 3 machines (m29, m31, m47) are attained by PURE BARE ALTERNATIONS and all three have q' OUTSIDE S." "L - L_bare = 1 at m37, m41, m43 and 0 elsewhere". Status: confirmed on the corpus.
- D1.b32 (7754-7758) "Exact counts of the T3-legal NON-BARE 2-words over each machine's alphabet that {5,7} refute": 0, 3, 7, 2, 5, 7, 7, 13 of 5, 5, 9, 9, 26, 26, 26, 26 at m19..m47.
- D1.b33 (7764-7769) CORRCAP "1 1 1 4 2 3 5 25 25 11 5 INFINITE", equal to the R75 row. Status: script-verified (GATE B5).
- D1.b34 (7784-7791) Complement: "Never violated, tight once" at the four corpus machines with q' outside S.
- D1.b35 (7802-7819) c_B table: "With the alternation accounted for the R99 product c_A c_B <= S_2 SURVIVES at all twelve corpus steps; with the naive per-letter bound it FAILS at three (m17, m29, m31)."
- D1.b36 (7830-7856) Scores P1 REFUTED, P1b REFUTED, P1c HALF, P2 CONFIRMED, P3 CONFIRMED, P4 CONFIRMED, P5 CONFIRMED, P6 identity right / row REFUTED twice, P7 HALF.

### c. UNEXPLAINED REGULARITIES

- D1.c15 (7664; 7957) "PSORD = 4 : 0 classes EMPTY" (kernel `psord_ne_four`, by decide). No mechanism given.
- D1.c16 (7724; 7840-7841) "No S-machine in the corpus even reaches L_bare = 2." "(and <= 1 at six of the seven)". The corpus table (7691) has m23 with PSORD 2 and L_bare 1.
- D1.c17 (7725; 7897) "L - L_bare = 1 at m37, m41, m43 and 0 elsewhere"; "The real machine's excess is exactly 1 at three machines and 0 at eight."
- D1.c18 (7848-7850) "L_pad has taken every value from 0 to 3 and it grows. Nothing in this round bounds it."
- D1.c19 (7767) CORRCAP "25 25 11 5 INFINITE" at m37..m53 (not monotone). No comment on the order.
- D1.c20 (7788-7789) m31 "PSORD(37) = 5, L_bare = 3" and m47 "PSORD(53) = 5, L_bare = 4": the cap of 5 is not attained in the corpus (U24, 7915-7917).
- D1.c21 (7797-7799) "the alphabet size and the spectrum bound on L are one number" ("up to the pairing factor"). Stated as an identification; no derivation beyond the sentence.

### d. OWNER'S WORDS

none. (The mid-round correction at 7751-7753 and 7851-7853 is attributed to "the manager".)

### e. CLOSINGS

- D1.e15 (7831-7833) "P1 |S| = 24 - REFUTED: 28. I mapped R74's convention onto the wrong quantifier (min vs max over the two phases) and the wrong unit (points vs letters)." Class (i).
- D1.e16 (7834-7836) P1b "REFUTED in the same way (the true distribution in the max/letters convention is 24/4/14/0/6 at PSORD 1/2/3/4/5)". Class (i).
- D1.e17 (7845-7850) P6's row "REFUTED twice: non-bare words are realised from m19 on (the padded letter 23, 86 occurrences), not from m37 on; and "never reaches length 3 in the corpus" is FALSE - L_pad(47) = 3." Class (i).
- D1.e18 (7851-7856) P7's mechanism: "the MECHANISM I gave was wrong and the manager corrected it mid-round: padded letters are fully visible to gears 5 and 7 (they refute 13 of 26 non-bare 2-words at m47)." Class (i).
- D1.e19 (7747-7749; 7911-7913) "Any hope that L_pad stays at 2 because "one padded letter is all you ever get" is dead INSIDE the census"; "U23. CLOSED THIS ROUND, NEGATIVELY: L_pad <= 2 does NOT persist - L_pad(47) = 3 MEASURED". Class (i).
- D1.e20 (7760; 7776-7780) The corridor as a length bound: "WHAT THE CORRIDOR CANNOT DO IS BOUND THE LENGTH"; "once it is rich enough the 35 x 3 corridor graph acquires a cycle and CORRCAP is INFINITE, first at 53 -> 59. From there gears 5 and 7 refute individual non-bare words but cap no length at all". Class (i): the automaton's INFINITE at 53 -> 59 (7767).
- D1.e21 (7778-7780) "the only instrument left is Mechanic's y* = 0 ... an F_J-type statement about M's blocked runs. So L_pad IS the cover half in disguise, and the term that makes it so is 3F(M)/q'." Class: closed by an in-repo name ("the cover half"); no refuting instance for other instruments is quoted. Nearest (iii), with the label internal rather than outside.
- D1.e22 (7862-7864) "NEGATIVE WITH ITS MEASUREMENT: the NAIVE per-letter c_B = F(M+q')/a does not close R99's chain (fails at m17, m29, m31)". Class (i).
- D1.e23 (7679-7680) R74 as the bound for this question: "R74 caps a proxy that need not be realised anywhere; S caps a quantity in the derivation." Class: set aside by argument about the quantifier (7673-7679).

### f. LOOSE ENDS

- D1.f17 (7598-7599) "(35,71,35) UNDECIDED at the budget (2,482 s)."
- D1.f18 (7718) m43 attaining words: "(not enumerated; L = 2 by R97)".
- D1.f19 (7880-7887) Kernel side still open: "(F1) the corpus row of L_bare itself ... not kernel-shaped; (F2) psord_eq_three_iff for the 14 classes ...; (F3) L_pad(53) = 3 ... a one-line corollary once L(53) is available as a recorded constant."
- D1.f20 (7888-7901) Predictions handed to Lateral for the counterfactual family: (T1) "L_bare <= PSORD at EVERY family member, 0 exceptions"; (T2) "L > L_bare exactly when the member's alphabet contains a realised padded value, and the excess is at most... (unpredicted; measure it)"; (T3) the family's L "<= PSORD computed from the member's teeth at EVERY step". Not picked up inside the lines read.
- D1.f21 (7902-7904) "MECHANIC: the object is now the NON-BARE word census - occ and the realised non-bare words of length 2 and 3 at m41..m47."
- D1.f22 (7905-7907) "LP THREAD: L_bare <= 5 uniformly means the word-legal per-J family's BARE part terminates at J <= 7 at every machine, forever".
- D1.f23 (7910) "U22. Is L_pad(M) bounded? This is (B), and it is now the whole of (B)."
- D1.f24 (7913-7914) "The live form is: does L_pad grow, and at what rate? It is 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53."
- D1.f25 (7915-7917) "U24. Is there a class c with PSORD(c) = 5 at which L_bare actually reaches 5? The corpus maximum is 4 (m47, PSORD(53) = 5). The next PSORD = 5 steps are q' = 83, 127, 157, 173, 247(=37+210), 263(=53+210), ..."
- D1.f26 (7559, 7909) The labels U22, U23, U24 are used by both Lateral (7560-7567) and Constructor (7910-7917) for different questions in the same round.

### g. CONSTRUCTION ARGUMENTS

- D1.g6 (7635-7644) The lemma: "(i) Neither a nor b is 0 mod q', so no bare letter is transparent; by T3 two consecutive letters of the same nonzero class are illegal, and a, b are the only bare values - so a bare word of length 3 is (a,b,a) or (b,a,b) ... (ii) If (a,b,a) occurs at the opening k of M, then k, k+a, k+q', k+q'+a are all openings of M, so none of them is at a tooth of any gear g of M: k + X_A lies inside E_g mod g for every g. Taking g = 5 and g = 7 (both are gears of M) exhibits the translate ... Contrapositive. []". Stops at 7727: "The lemma bounds L_bare and says nothing about L there."
- D1.g7 (7652-7655) "Well defined because 3a = q' -+ 1 makes a mod 5 and a mod 7 functions of q' mod 3, 5, 7".
- D1.g8 (7751-7753) "A padded letter is NOT free mod 35: its value q' has a definite residue mod 5 and mod 7, so gears 5 and 7 see a padded word exactly as they see a bare one."
- D1.g9 (7772-7780) "The bare alphabet has exactly TWO letters at every machine, forever - that is why PSORD <= 5 is uniform. The full legal alphabet has about 3F(M)/q' letters and F/q' grows without bound ...; once it is rich enough the 35 x 3 corridor graph acquires a cycle and CORRCAP is INFINITE, first at 53 -> 59." Stops at 7777-7780: "gears 5 and 7 refute individual non-bare words but cap no length at all, and the only instrument left is Mechanic's y* = 0 ... So L_pad IS the cover half in disguise".
- D1.g10 (7699-7701) "At m41 and m43 EVERY bare decision was FREE - PSORD = 1 there, so gear 5 alone refutes (14,29), (29,14), (14,29,14), (29,14,29), (16,31), (31,16), (16,31,16), (31,16,31) with no search."
- D1.g11 (7817-7824) R99 chain with T3: "The whole difference is T3 - the factor is 2F/q', not 3F/q'. But c_B is not a constant either way: R99's conclusion becomes F(M+q') <= F_2 + 8F(M+q')/q', a self-referential inequality that closes only under a Jacobsthal-square condition on F". Stops at 7822-7824: "the closure is conditional on exactly this lane's open (A-pad), the m31 padded eps = -17 of R101/C6."

## D1 stretch 4: lines 7919-8043 ("## Formalist round 31")

### a. OBJECTS

- D1.a35 (7943-7951) The kernel-checked S: "c in S <-> NEITHER (a,b,a) NOR (b,a,b) has a translate of its 4-point offset set inside the exposed sets of gears 5 and 7 <-> AlternationOrder.psMax c <= 3 <-> LiteralCapTable.capC c <= 3 <-> Constructor's PSORD c <= 2."
- D1.a36 (7965-7969) BareAlt abstract objects: "Blocks, fitsB, offsets, GapWordAt".
- D1.a37 (8007-8010) The opening-predicate form: "the necessary condition is stated on the OPENING PREDICATE, not on consecutive gaps, so it also forbids the offsets being open at all - strictly stronger than "no realised word"".
- D1.a38 (7924-7925; 8027) R81's table rows (L, J_max, A_kill per machine).

### b. EXACT LAWS

- D1.b37 (7943-7947) `BareAlt.bareAlt_inadmissible_iff`, "by decide over the 48 classes c mod 210 coprime to 210"; S has 28 of 48 classes. Kernel.
- D1.b38 (7963-7974) Kernel-checked, axiom-clean: `fitsB_of_open`, `not_open_of_not_fits`, `open_of_gapWord`, `no_gapWord`, `no_bare_run`, `no_bare_run_ge`, `gapWordAt_take`, `altWord_take`; `S_card`, `S_mirror`, `S_half_mirror`, `bareFits_eq_fits`, `bareAdm_eq_survMax`, `inadmissible_iff_psMax`, `inadmissible_iff_capC`, `bareAdm_downward`, `psord_le_five`, `psord_ne_four`, `psord_eq_one_iff/_two_iff/_five_iff`, `S_iff_psord`, `psord_succ_eq_psMax`.
- D1.b39 (7975-7978) Class-to-machine bridge: `aOfClass_mod_five/_seven`, `bOfClass_mod_five/_seven`, `fitsB_map_mod`, `fitsB_congr`, `fitsB_bare3_congr`, `bareAdmAB_congr`, `no_bare3_of_class_mem`. Kernel.
- D1.b40 (7979-7984) BareAltInst: `blocks19_five/_seven`, `blocks_mono`; `m23_no_bare3`, `m23_no_bare_ge` "(L_bare(23) <= 2)"; `m37_no_bare2`, `m37_no_bare_ge` "(L_bare(37) <= 1 - NO BARE PAIR AT ALL)"; `m41_no_bare_offsets`/`_B`, `m43_no_bare_offsets`/`_B`. Kernel.
- D1.b41 (7924-7925; 7985-7987) "L(13) = 1, J_max(13) = 3, A_kill(13 -> 17) = 2 AND L(17) = 1, A_kill(17 -> 19) = 2, DECIDED BY GEARS 5 AND 7 ALONE." Kernel: WordLegal13 `letter13`, `L13`, `jmax13`, `akill13`; WordLegal17 `opSeq_zero`, `ow17`, `opSeq_eq_ow17`, `letter17`, `L17`, `akill17`.
- D1.b42 (7988-7993) Hypothesis-explicit: `no_gapWord` / `no_bare_run` / `no_bare3_of_class_mem` with hE, h5, h7 ("gears 5 and 7 block E at teeth {1,4} and {6,1}"), ha, hab.
- D1.b43 (7935-7938; 8026) Build: "lake build (default, 674 targets) -> Build completed successfully (2624 jobs)"; "AxiomCheck.lean -> 508 declarations; sorryAx 0; native_decide / ofReduceBool 0" (line 8026 says "AxiomCheck is 506 declarations, clean").
- D1.b44 (8022-8025) Direct period scan: "m13's 1,485 gaps over 5,005 slots carry 60 sixes and 12 elevens with no adjacency; m17's 22,283 gaps over 85,085 slots carry 1,022 sixes and 66 thirteens with no adjacency". Measured, full period, 0 exceptions.
- D1.b45 (8005-8007) "S = {c : LiteralCapTable.capC c <= 3}, so round 29's literal cap and round 31's bare cap are ONE object at every class - inadmissible_iff_capC, through R74's ps_max_eq_capC". Kernel.
- D1.b46 (7997-7998; 8028-8029) "F(M) < q' holds at m11, m13, m17 and fails at m19" (25 > 23).

### c. UNEXPLAINED REGULARITIES

none new. (PSORD = 4 empty is restated at 7957; `S_mirror` and `S_half_mirror` are named at 7970-7971 with no description.)

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D1.e24 (7997-7998; 8027-8029) R81's rows from m19 on: "F(M) < q' fails from m19 (25 > 23), so the padded letter is in range and "every legal letter is bare" is false"; "the exact reason row 4 cannot follow". Class (i): 25 > 23.
- D1.e25 (7995-7996) "jmax17 (needs hper and machine 17 has no period module; its ow base case is a 19,305-step decide +kernel)" under "not attempted / not done". Class: not done, reason written (missing module, cost).
- D1.e26 (7999-8000) "Lateral's item 84 ... in the kernel - it landed after this round's plan was set; NAMED, not attempted."
- D1.e27 (8010-8012) A guard on a reading: "L_bare(M) <= PSORD is NOT a bound on L(M); at m37, m41, m43 PSORD = 1 while L = 2, and at m53 PSORD = 2 while L = 3." Class (i).
- D1.e28 (8039-8041) Correction of another lane's document: "its "KERNEL CONFIRMATION" paragraph corrected: the instantiations are m23/m37/m41/m43, not m19". (Line 7878 of the Constructor block still reads "instantiated at m19/m23/m37/m41/m43".)

### f. LOOSE ENDS

- D1.f27 (7995-7996) `jmax17` not done.
- D1.f28 (8013-8014) Item 84 in the kernel: "I have not formalised it - it is kernel-shaped and I have named it as the next construct."
- D1.f29 (8019-8021) To Mechanic: "two counted predictions from the kernel, cheap to check against your census - occ(14,27; 37) = occ(27,14; 37) = 0, occ(14,29; 41) = occ(29,14; 41) = 0 and occ(16,31; 43) = occ(31,16; 43) = 0".
- D1.f30 (8029-8030) "Process negative: I did not write a pre-registration FILE this round (four predictions are scored in the append, but on my word rather than a timestamp)."
- D1.f31 (7959-7960) "Lateral did not compute S this round (brief redirected mid-round), so there is no fourth entry to compare."
- D1.f32 (8041) "Not committed, per the brief."

### g. CONSTRUCTION ARGUMENTS

- D1.g12 (7966-7969) "fitsB_of_open (open offsets force a fit - the necessary condition), not_open_of_not_fits, open_of_gapWord (a realised word's prefix sums are openings), no_gapWord (no fit -> the value word occurs at NO index)". Kernel-proved over an abstract machine.
- D1.g13 (7979-7980) "gears 5 and 7 block every corpus machine, by a projection of its own Exposed conjunction plus omega".
- D1.g14 (7997-7998) "F(M) < q' fails from m19 (25 > 23), so the padded letter is in range and "every legal letter is bare" is false". This is the line where the kernel route for R81's rows stopped.
- D1.g15 (8015-8016) "a legal letter whose gap is below q' IS its class minimum" (`WordLegal13.letter13`, `WordLegal17.letter17`).

## D1 stretch 5: lines 8043-8160 ("## Literature: increment statement", LITERATURE lane, round 33)

### a. OBJECTS

- D1.a39 (8051-8053) The increment statement: "Neither j(P_{k+1}) <= j(P_k) + p_{k+1} nor any h_2 analogue appears in ..."
- D1.a40 (8065-8067; 8077) h_2 and A072753: "In column units h_2 ~ 6F"; "OEIS A072753 (= the two-class record in column units, A288815 = 6 A072753 + 6 = h_2 ...)"; "stated for the MAXIMUM over class assignments".
- D1.a41 (8086-8088) F against h_2: "h_2 maximises over class assignments while our F is the realised twin machine, and F_bc <= A072753 pointwise".
- D1.a42 (8106-8111) One-hole / k-hole object: "(Manager's addendum: one-hole stretch for P_k = j(P_{k+1}), two-hole = j(P_{k+2}), by parity, valid while j(P_k) < 2 p_{k+1}, i.e. through k = 18.)"; Hagedorn's "(S,k)-killing sieve -- r-k of the r primes covering all of [1,z] except k holes -- which IS the k-hole object".
- D1.a43 (8155-8158) Volfson's windowed record (outside source): "the WINDOWED one-class record d(p_r^2-1) on [p_{r+1}, p_r^2-1] -- the one-class analogue of our "record below the window"".

### b. EXACT LAWS

- D1.b47 (8051-8057) "the increment statement is nowhere in print, in either class count -- not as a theorem, and not as a named conjecture." Status: literature search result (sources listed 8053-8056).
- D1.b48 (8080-8085) Two-class published maximum: "24 - 10 = 14 > 13. {5,7,11} -> {5,7,11,13} violates F(M+q') <= F(M) + q' by exactly 1; all 17 other computable steps to p = 73 satisfy it." Status: arithmetic on OEIS A072753; 1 exception in 18 steps.
- D1.b49 (8086-8088) "F_bc <= A072753 pointwise (6,10,17,24,33,42,57,87 against 10,24,31,42,60,74,94,117 at y = 11..37)". Status: arithmetic, 8 of 8.
- D1.b50 (8142-8147) One-class: "h(k+1) - h(k) <= p_{k+1} holds at all 63 computable steps with no exception. The ratio (h(k+1)-h(k))/p_{k+1} is 0.667 at k=1, 0.615 at k=5, then falls to 0.13 and 0.039 at k = 62, 63; the largest increment anywhere is 40 against p_63 = 307." Status: arithmetic on the published OEIS A048670 b-file; 0 exceptions in 63.
- D1.b51 (8059-8074; 8093-8104; 8108-8118) Published statements quoted with verification level: Ziller-Morack 2017 Conjecture 6 and Theorem 4.1 ("READ FULL TEXT"); Mercer 2018 Theorem 1, Corollaries 1-2, Lemma 2 ("READ"); Kanold credit ("SECONDARY, unverified"); Hajdu-Saradha 2012 Lemma 2.3 ("THEOREM") and Lemma 2.2 "j(2m) = 2 j(m) for odd m"; Ziller 2019 Conjecture 3.2; Hagedorn 2009 Prop. 2.5 and 2.8; Ziller 2020 "2 p_{k-1} < h(k-1) for k > 18".

### c. UNEXPLAINED REGULARITIES

- D1.c22 (8144-8147) One-class increment at most the prime at 63 of 63 steps, "true with a factor 8-25 of room at the top of the table and has simply never been written down." No mechanism given.
- D1.c23 (8084-8085) The two-class maximum violates by exactly 1 at one step and satisfies at "all 17 other computable steps". No mechanism given for the 17.

### d. OWNER'S WORDS

none. (8106-8108 is the "Manager's addendum".)

### e. CLOSINGS

- D1.e29 (8088-8091) Proofs through class counts: "an independent published witness that no proof of the budget inequality can go through "two classes per prime" -- it must use the actual teeth, which is exactly what alignment-rules 3.10 and section 5 already say from the counterfactual family (13-22% violate)." Class (i): the A072753 step 10 -> 24 (outside table), with the repo's family cited.
- D1.e30 (8118-8122) The one-hole identity's status: "do not claim the identity as new, and do not claim it as published either."
- D1.e31 (8149-8150) "j(mn) <= j(m) j(n): NOT FOUND in any source -- treat as folklore unless someone produces the citation."
- D1.e32 (8133-8136) Why no two-class bound follows from Iwaniec: "his engine is the LINEAR (dimension-one) sieve while two classes per prime is dimension two -- that inference is MINE and I found no author who states it; it is flagged unverified in the file." Class (iii), flagged unverified by its author.
- D1.e33 (8155-8160) "One lead not chased: Volfson 2022 ... I did not verify his values." Class (v) with the written reason "unrefereed, single author, treat as low weight".

### f. LOOSE ENDS

- D1.f33 (8059) "THE ROUTE IS ALREADY PUBLISHED, AND IT IS ONE LINE STRONGER THAN OURS. CITE IT."
- D1.f34 (8091) "Anyone writing the conjecture down should carry this witness with it."
- D1.f35 (8102-8104) "any additive increment conjecture must be stated for the primorial ladder from below, never for an arbitrary added prime. Nobody states that caveat; we should, when we write ours down."
- D1.f36 (8131-8133) "an explicit constant below 1/6 in the two-class setting is NOT known to be out of reach, and nobody says it is; it is unattempted." (Taken up by Prover D, stretch 10.)
- D1.f37 (8155-8160) Volfson 2022 windowed-record data, not verified: "If anyone wants windowed-record data from outside the project, that is the only place I found it."
- D1.f38 (8048) "Not committed."

### g. CONSTRUCTION ARGUMENTS

- D1.g16 (8086-8090) "h_2 maximises over class assignments while our F is the realised twin machine ... no proof of the budget inequality can go through "two classes per prime" -- it must use the actual teeth". Stops at "it must use the actual teeth" (8089).
- D1.g17 (8101-8104) "adding the prime 2 increases j by j(m), i.e. unboundedly more than the prime. So any additive increment conjecture must be stated for the primorial ladder from below".
- D1.g18 (8106-8108) One-hole stretch "= j(P_{k+1}) ... by parity, valid while j(P_k) < 2 p_{k+1}, i.e. through k = 18." Stops at k = 18.

## D1 stretch 6: lines 8162-8217 ("## Prover B (chain statement)", round 32)

### a. OBJECTS

- D1.a44 (8164) The chain statement: "Q*_J(M) <= F(M) + q' for every M, every J >= 3".
- D1.a45 (8171-8173) Word form: "Phi(w) <= F + q' - span(w) for every realised legal word w (word reduction + attainment), equivalently "every gap of M+q' made by >= 2 deletions is <= F + q'"".
- D1.a46 (8173-8175) The ingredient set I: "the family-invariant ingredients I (gaps <= F, adjacent pairs <= F_2, T1-T3, class minima, peel, middle-sum, same-tooth, mirror, attainment, CSP)".
- D1.a47 (8176) "the 2F wall": "Q*_J <= (J/2) F_2 (J even), ((J-1)/2) F_2 + F (J odd)".
- D1.a48 (8179-8182) The tooth-counterfactual family, with "the incoming tooth free" or "PINNED to round(q'/6)".
- D1.a49 (8193-8194) Degenerate gear: "Call an old gear degenerate if v_q = (q-1)/2 (adjacent teeth - excluded for real teeth by neighbour_of_hit)."
- D1.a50 (8207) Per-word slack "F + q' - span - Phi".

### b. EXACT LAWS

- D1.b52 (8171-8173) Lemma 1 (PROVED / RESTATED): the chain statement at (M, q') is exactly the word form above.
- D1.b53 (8173-8177) Lemma 3: I gives "only Q*_3 <= F_2 + min flank, Q*_J <= (J/2) F_2 ... and cannot give more".
- D1.b54 (8179-8185) Lemma 4 ("EXACT ... exhaustive on the tooth-counterfactual family, every ingredient of I holding at every member; attainment gated by direct sieve of M+q' at 1,620 rows, 0 mismatches"): "chain violators 1/180, 1/1440, 36/12960, 193/142560 at m11..m19 with the incoming tooth free; 0/30, 0/180, 3/1440, 46/12960 with it PINNED"; "max excess 1, 1, 6, 11 free / 0, 0, 3, 9 pinned, growing."
- D1.b55 (8182-8184) "The pair statement HOLDS at every violator but one (m19 free, the wrap-pair member)".
- D1.b56 (8194-8199) Sharp boundary ("new, measured"): "EVERY pinned violator (3/3 at m17, 46/46 at m19) has a degenerate gear; free non-degenerate violators exist (1, 3, 50 at m13/m17/m19 ...). The sub-family with NO adjacent teeth AND 3a = q' -+ 1 has ZERO chain violators in 2,568 rows to m19 (8 / 40 / 280 / 2240) and in a 600-member fixed-seed sample at m23 (min margin 2, so not comfortable). The pair statement fails at one such member."
- D1.b57 (8202-8204) "Rider (P6 refuted): the REAL old gears satisfy the chain statement for EVERY incoming tooth at m11..m23 (worst margin 4)". Measured.
- D1.b58 (8206-8210) Real machine: "recorded Q*_J table reproduced 5/5, attainment 4/4 by direct sieve"; per-word slack "minimum 7 at the padded (12,37) of m31, literal cells never below 10; the binding word is always of length 1 or 2". Measured on the r30 counted census, m11..m37.
- D1.b59 (8166-8167) Pre-registration: "eight predictions ...: 6 confirmed, 1 refuted, 1 half".

### c. UNEXPLAINED REGULARITIES

- D1.c24 (8197-8202) Zero chain violators on the sub-family with no adjacent teeth and 3a = q' -+ 1 (2,568 rows to m19 plus a 600-member sample at m23); "a proof must use them TOGETHER, and nothing on record combines them."
- D1.c25 (8194-8195) "EVERY pinned violator (3/3 at m17, 46/46 at m19) has a degenerate gear".
- D1.c26 (8202-8204) "the REAL old gears satisfy the chain statement for EVERY incoming tooth at m11..m23 (worst margin 4) - at these levels the old teeth carry it, the opposite of the increment law's finding."
- D1.c27 (8207-8210) "the binding word is always of length 1 or 2 - the letter a at m11..m29 ..., the padded (q') and (a, q') at m31/m37."

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D1.e34 (8169) "STATUS: NO PROOF. The obstruction is exact and now has a sharp boundary."
- D1.e35 (8173-8182) A proof of the chain statement from I: "cannot give more, because" the family has violators with every ingredient of I holding. Class (i): violator counts quoted (8181-8182).
- D1.e36 (8182-8184) "so "pair => chain" has no proof from I." Class (i).
- D1.e37 (8185-8187) Route (i) par trading: "eps ranges [-21, +15] at m19 on the family against s_min = 8, so it is the statement itself per letter, not a consequence of I". Class (i).
- D1.e38 (8187-8189) Route (ii) literal case + pair black box: "the pair statement adds nothing beyond "gaps <= F" once F > q', what must be added is the flank envelope of the literal words". Class: closed by argument, no instance quoted.
- D1.e39 (8189-8190) Route (iii) padded case by descent: "no base (q' > F(M^-) fails from m29) and it bounds the wrong side". Class (i).
- D1.e40 (8190-8191) Route (iv) survivor-algebra contraction: "the layers are not monotone (real: 33,34 / 58,55,55 / 85,88,68; family steps [-21,+15])". Class (i).
- D1.e41 (8202) "P6 refuted" (the rider at D1.b57). Class (i).

### f. LOOSE ENDS

- D1.f39 (8199-8202) "the smallest ingredient set with no known counterexample is I + {2u_q != +-1 (every gear)} + {3a = q' -+ 1}, both consequences of 6u = +-1 and both in the kernel; a proof must use them TOGETHER, and nothing on record combines them." (Taken up by Prover C, stretch 9.)
- D1.f40 (8210-8212) "SMALLEST UNPROVED STATEMENT: for every M, the flanks of an occurrence of a sum to <= F + b; of q' to <= F; of (a,b) to <= F. Each is a flank order statistic of one gap value; each fails on a counterfactual satisfying I."
- D1.f41 (8198-8199) The m23 check is "a 600-member fixed-seed sample ... (min margin 2, so not comfortable)". (Prover C's full m23 sweep line is still pending at 8482.)
- D1.f42 (8217) "Not committed."

### g. CONSTRUCTION ARGUMENTS

- D1.g19 (8173-8182) What I can force: "give only Q*_3 <= F_2 + min flank, Q*_J <= (J/2) F_2 (J even), ((J-1)/2) F_2 + F (J odd) - the 2F wall - and cannot give more, because" of the family violators. Stops at "the 2F wall" (8176).
- D1.g20 (8193-8202) Degenerate gears: "adjacent teeth - excluded for real teeth by neighbour_of_hit"; the two facts {2u_q != +-1} and {3a = q' -+ 1} are "both consequences of 6u = +-1 and both in the kernel". Stops at 8201-8202: "a proof must use them TOGETHER, and nothing on record combines them."

## D1 stretch 7: lines 8219-8285 ("## Prover A (pair statement) -- round 32")

### a. OBJECTS

- D1.a51 (8221-8223) PS: "F_2(M) <= F(M) + q'. By the attainment identity F(M+q') = max(F_2(M), max_{J>=3} Q*_J) the budget inequality is exactly PS (the J = 2 layer) plus the chain statement".
- D1.a52 (8228-8230) The column-0 instance: "By the mirror the pair at column 0 is (d_0, d_0), so PS at 0 is F(M) >= 2 d_0 - q', and on the real machine d_0 is the column of the FIRST TWIN PRIME PAIR ABOVE p (6d_0 -+ 1 are p-rough, hence prime while < q'^2)."
- D1.a53 (8247-8253) Re-phasing / sole striker / cert(x): "moving a set of gears to translates of their tooth sets is a translate of the machine ... re-phasing one gear onto x yields an exact certificate gap cert(x)".
- D1.a54 (8261-8262) Offset sets: "right/left offset sets at an opening are R_g and -R_g".
- D1.a55 (8268-8270) The wrap pair of the failing family member.
- D1.a56 (8272) The lag-1 effect "(manager branch 5b)".
- D1.a57 (8258; 8279) The shield: "the shield forces (d_0, d_0)"; "the shield makes it unmergeable in place".

### b. EXACT LAWS

- D1.b60 (8243-8245) L2 ("trivial discharge", proved): "g_L + g_R <= F + min(g_L, g_R); PS holds wherever the smaller flank is <= q', hence at every machine with F_2 <= 2q'+1 -- FREE THROUGH m31 (recorded spectra), content from m37 (90 > 83); at m47 the maximiser [54,80] has both flanks > 53."
- D1.b61 (8246; 8228-8229) L3 (proved): the column-0 equivalence, PS at 0 is "F(M) >= 2 d_0 - q'".
- D1.b62 (8247-8253) L4 (proved, "teeth-free, both worlds"): re-phasing; "if g_L + g_R > F every gear is the sole striker of some column of the stretch (holds at every F_2 maximiser checked, m11..m23 and P_5..P_9)"; "For real teeth the +u sole class is re-covered iff x = 3u = 2^{-1} (mod q0), the -u class iff x = -3u, else none."
- D1.b63 (8254-8257) L5 (proved): "the one-class world has no counterfactual family (one residue per prime is a CRT translate)"; "one-hole = 22,26,34,40,46 = j(P_6..P_10) at P_5..P_9".
- D1.b64 (8261-8262) L6 (proved, "residue fact"): offset sets "equal iff g | x, disjoint otherwise; at x = 0 all gears reflect identically (W^- = W^+)."
- D1.b65 (8239-8240) "d_0 <= q' at all 78,496 primes p <= 10^6 (max d_0/q' = 0.29)." Measured, 0 exceptions.
- D1.b66 (8232-8233) Family member "V(19) (1,1,4,3,5,2), F = 26, d_0 = 25, q' = 23, exhibit gate".
- D1.b67 (8264-8271) Measured (exact, full periods): "Single-gear certificate certifies every pair above the record at m11..m23 (20/88/124/400/130) and every pair above j at P_5..P_9 (22/22/94/70/286)"; "Family m11..m19 (14,610 members): single-gear misses 0 / 2 / 10 / 760 pairs, ALL L2-free ... except the wrap pair of the failing member; two gears certify all but 4"; "Non-wrap slack min 6/6/5/4 ..., no non-wrap pair within 3 of the budget anywhere, F_2 = 2d_0 at 4/5/7/11 members."
- D1.b68 (8272-8274) Lag-1 effect: "reproduced exactly at m11..m23; present at 27/30, 165/180, 1301/1440, 12501/12960 family members".
- D1.b69 (8281-8282) "corpus slack >= 9".

### c. UNEXPLAINED REGULARITIES

- D1.c28 (8239-8240) d_0 <= q' at all 78,496 primes with "max d_0/q' = 0.29"; "Numerically the instance is trivial". No mechanism; named "a twin-Bertrand postulate, open" (8231).
- D1.c29 (8264-8267) A single re-phased gear certifies every pair above the record at m11..m23; "the best prime's loss is <= 8,10,12,16,18".
- D1.c30 (8269-8271) "L2 + one-gear re-phasing covers the whole family except the single pair that is actually false. ... no non-wrap pair within 3 of the budget anywhere".
- D1.c31 (8272-8274) Lag-1 effect "structural in ~95%, absent in the rest".

### d. OWNER'S WORDS

none. (8247, 8256, 8272 attribute an argument, a fact and a branch to the manager.)

### e. CLOSINGS

- D1.e42 (8227-8231) Route "d_0 <= q'": "(a twin pair in (p, 12p+1] -- a twin-Bertrand postulate, open)". Class (iii).
- D1.e43 (8232-8234) Route "a lower bound F >= 2d_0 - q' from the blocked run 1..d_0-1": "FALSE teeth-free: family member V(19) (1,1,4,3,5,2), F = 26, d_0 = 25, q' = 23, exhibit gate; and the only teeth-specific information about (0, d_0) is "no p-rough twin below 6d_0 - 1", the same statement". Class (i) for the teeth-free form; the teeth-specific form is closed as "the same statement".
- D1.e44 (8235-8236) Route "a Rankin-type lower bound on F (~ p log p loglog p, literature) against a twin-Cramer bound on d_0". Class (iii).
- D1.e45 (8236-8239) "So the real teeth enter PS at column 0 as twin EXISTENCE -- the conclusion of the programme, not a tool. ... with an Iwaniec-type B that is below the dimension-2 sieving limit (beta_2 ~ 4.27; literature, unverified here)." Class (iii).
- D1.e46 (8266) "the top prime alone is NOT enough (its loss 22, 24, 30 exceeds q' = 19, 23, 29)". Class (i).
- D1.e47 (8272-8275) Lag-1 effect: "NOT a route: PS is extremal and the failing member's extremal pair is at x = 0 where the correlation is +1." Class (i).
- D1.e48 (8277-8283) Classification: "PS is not a constant-factor Iwaniec question ... Nothing says PS is false (corpus slack >= 9, heuristic margin polylog-vs-linear); it says PS cannot be settled ahead of the twin conclusion." Class (iii).

### f. LOOSE ENDS

- D1.f43 (8227-8228) "The smallest statement I could not prove is the column-0 instance."
- D1.f44 (8254-8256) "a teeth-free proof of the two-class generic instances would prove the Jacobsthal increment j(P_{k+1}) - j(P_k) <= p_{k+1} through k = 18".
- D1.f45 (8257-8260) "What two-class has and one-class lacks: the mirror fixed point is OPEN ... and the letters a, b ~ q'/3 (two kills need a gap >= 2p one-class, >= a two-class -- why PS decouples from the increment at m19)." Not developed further inside the lines read.
- D1.f46 (8283) "Kernel-cheap: L2, L3, the L4 translation lemma, the L6 residue fact."
- D1.f47 (8264-8270) The re-phasing certificate ("the only working structure", 8280-8281) is measured to m23 and on the family to m19; nothing later in the lines read extends it.

### g. CONSTRUCTION ARGUMENTS

- D1.g21 (8228-8237) "By the mirror the pair at column 0 is (d_0, d_0) ... d_0 is the column of the FIRST TWIN PRIME PAIR ABOVE p (6d_0 -+ 1 are p-rough, hence prime while < q'^2)." Stops at 8236-8237: "So the real teeth enter PS at column 0 as twin EXISTENCE -- the conclusion of the programme, not a tool."
- D1.g22 (8247-8253) "moving a set of gears to translates of their tooth sets is a translate of the machine, so any gap it exhibits is a gap of M. Corollaries: if g_L + g_R > F every gear is the sole striker of some column of the stretch ... For real teeth the +u sole class is re-covered iff x = 3u = 2^{-1} (mod q0), the -u class iff x = -3u, else none." Stops at the measured certificate (8264-8270).
- D1.g23 (8254) "the one-class world has no counterfactual family (one residue per prime is a CRT translate)".
- D1.g24 (8261-8262) "right/left offset sets at an opening are R_g and -R_g, equal iff g | x, disjoint otherwise; at x = 0 all gears reflect identically (W^- = W^+)."
- D1.g25 (8279-8281) "The mirror creates the hard instance, the shield makes it unmergeable in place, the survivor generator restates PS as "a far gear costs <= q'" with no slack, and the only working structure (re-phasing) is one-class too." Stops at 8282-8283: "PS cannot be settled ahead of the twin conclusion."
- D1.g26 (8243-8245) L2: "g_L + g_R <= F + min(g_L, g_R); PS holds wherever the smaller flank is <= q'". Stops where both flanks exceed q': "content from m37 (90 > 83); at m47 the maximiser [54,80] has both flanks > 53."

## D1 stretch 8: lines 8287-8444 ("## Coverability spectrum (SAT)", INSTRUMENT BUILDER lane)

### a. OBJECTS

- D1.a58 (8315-8320) COV(M): "A phase vector IS a column (CRT), so the whole spectrum is a covering CSP with no period: y_{q,s} one-hot per gear, flank offsets delete up to four phases per gear as unit clauses, and each interior column is one clause OR_q (y_{q,t-u_q} v y_{q,t+u_q})."
- D1.a59 (8324-8326) Q*_J against Q_j: "Q*_J, the WORD-LEGAL spectrum, is genuinely NEW: round 20 built Q_j, the word-FREE one with the size shadow middles >= a; Q*_J uses the sharp predicate."
- D1.a60 (8349-8352) The left-flank predicate: "C_J(L) = "some run of L columns with at most J-1 of them open has an open column immediately to its left", with max{L : C_J(L)} = F_J(M) - 1".
- D1.a61 (8361-8364) Word-legal encoding: "a point set has legal middles and T3-alternates iff all its points lie on ONE PHASE of q', so q' is one more phase variable required to strike every spared interior."
- D1.a62 (8302-8305) Round 20's record: "exact gap spectra with COMPLETE HOLE LISTS at m11..m37 ..., machine 41 complete, F_j at m23/m29/m31 -- and the same wall I hit: "BOUNDARY-REFUTATION CLIFF at m43 tails, m47 v >= 119"".

### b. EXACT LAWS

- D1.b70 (8329-8336) GATE (a): "fifteen (M, J) values decided exactly by SAT, all fifteen equal to the corpus -- F at m11..m37 and F_2 at m11..m31. F(m37) = 88 is decided against a period of 1.2e12 columns without touching it. Ten further one-sided lower bounds, each a re-verified witness ...: F_2(37) >= 90, F(41) >= 91, F_2(41) >= 103, F(43) >= 103, F_2(43) >= 116, F(47) >= 118, F_2(47) >= 134." (Seven bounds are listed after "Ten further".) Status: SAT-solver-decided; 8417-8419 "No DRAT proof was checked. Every UNSAT here is solver-certified, not proved".
- D1.b71 (8338-8342) "F(m61) >= 171, F(m67) >= 175, F(m71) >= 185, each a both-flanks SAT witness re-verified by residue arithmetic". Lower bounds only.
- D1.b72 (8341-8342) "F non-decreasing in the machine, because adding a gear only strikes more columns".
- D1.b73 (8345-8348) ""both flanks spared" is not downward closed in L -- round 20's own hole lists prove it, m37 missing v = 73..87 and then realising 88".
- D1.b74 (8365-8367) "Gate max_J Q*_J(M;q') = F(M+q') holds at m23 (43 = F(29)) and m29 (58 = F(31)). Two free confirmations: Q*_2 = F_2 at both machines".
- D1.b75 (8367-8373) "the Q*_5(m29) witness has spared interiors [7,17,38,48] in L = 54, i.e. the gap word (7,10,21,10,7)"; "Q*_3(m23) = 43's phase vector is a PREFIX of the F(m29) = 43 witness".
- D1.b76 (8392-8395) "the pigeonhole bound is vacuous from m37 up, since a window of L columns admits up to 2 ceil(L/q) strikes from gear q and sum_{q=5}^{37} 2/q = 1.518 > 1."
- D1.b77 (8399-8402) "Where SAT decided both members -- the seven machines m11..m31 -- F_2 - F <= b holds at all seven (excesses 4,5,7,6,5,12,10 against b = 9,11,13,15,19,21,25; margins 5,6,6,9,14,9,15)."
- D1.b78 (8383-8384; 8353) Costs: "UNSAT cost grows 6-11x per rung (m29 57,705 -> m31 664,600 -> m37 3,990,129 conflicts)"; the left-flank correction "costs 6-20x in conflicts".

### c. UNEXPLAINED REGULARITIES

- D1.c32 (8347) m37's hole list "missing v = 73..87 and then realising 88" (13 holes, 8303). No mechanism given.
- D1.c33 (8412-8416) "the dear instance is the TIGHT one, not the large one. m41 (dF = 3 against q' = 41) is the tightest corpus step and by far the dearest rung".
- D1.c34 (8407-8411) "m71 at L = 176 cost 164,825 conflicts (2.9 s), at L = 180 cost 13,334,483 (1167 s) -- 81x for four columns. Whether that means the pre-registered F estimates are too high, or merely that CDCL struggles in the last stretch, is not decided by anything measured here."
- D1.c35 (8400-8402) F_2 - F <= b at all seven machines m11..m31 with margins 5,6,6,9,14,9,15 ("the corpus's own margin re-derived without a period").

### d. OWNER'S WORDS

none. (8298-8299 quotes the lane's brief: "the one size instrument the record names and never built".)

### e. CLOSINGS

- D1.e49 (8297-8300) The brief's premise: "COV(M) WAS ALREADY BUILT, IN ROUND 20 ... That sentence is stale." Corrected by citing `research/cov_sat.py` at commit `fe4c390`.
- D1.e50 (8344-8348) Climbing L in the both-flanks form: "WRONG ... round 20's own hole lists prove it, m37 missing v = 73..87 and then realising 88, so the climb would return 72." Class (i).
- D1.e51 (8383-8387) Upper bounds at m41, m43: "Killed after 25-85 minutes each, none finished: F(41), F_2(37), F_2(41), F(43), F_2(43). The two-sided ladder stops at m37 for F and m31 for F_2." Class: stopped on cost, price written.
- D1.e52 (8389-8392) "The budget inequality past the wall was the plan and it did not buy. ... At m61, L = 222, it did not finish in ~50 min and was abandoned." Class: abandoned on cost.
- D1.e53 (8392-8395) "there is no counting fallback: the pigeonhole bound is vacuous from m37 up ... Every upper bound on F past m37 has to be bought from a solver." Class (ii): the sum 1.518 > 1 is given; the line closed is itself a counting bound.
- D1.e54 (8396-8399) "The pair-excess column past the wall is EMPTY ... The pair statement has NOT been tested past the wall."
- D1.e55 (8404-8406) "F_3 at m47..m61 and Q*_J at m59/m61: not attempted; the J = 2 rungs did not finish, so J = 3 was never reached."
- D1.e56 (8430-8437) 6.5's claim: "Half confirmed ... m37 and m41 yes ...; m43 and m53 no, from either build. ... a plain CDCL encoding of it is not enough for the direction 6.5 wanted it for."
- D1.e57 (8442-8444) Reflection symmetry breaking: "worth ~2x, which is one rung of nothing". Class (iv)-type (set aside on its size).

### f. LOOSE ENDS

- D1.f48 (8310-8313) "ACTION FOR THE MANAGER: alignment-rules.md 6.5 should be corrected -- COV(M) is BUILT ... Check the other [NOT BUILT] tags in 6.5 and 9 for the same staleness before briefing anyone else to build one."
- D1.f49 (8375-8381) "A DEFECT IN alignment-rules.md 3.7, please fix. ... Recommend 3.7 write 41 (prefix, lower bounds, j = 3..8)."
- D1.f50 (8383-8387) Upper bounds F(41), F_2(37), F_2(41), F(43), F_2(43) not finished.
- D1.f51 (8399) "The pair statement has NOT been tested past the wall."
- D1.f52 (8404-8406) "F_2(59) <= 173 is still conditional on record; nothing here made it unconditional."
- D1.f53 (8409-8411) Whether the pre-registered F estimates are too high: "not decided by anything measured here".
- D1.f54 (8417-8419) "No DRAT proof was checked."
- D1.f55 (8421-8423) "P1 (the F bands at m61..m97) is undecided ... it stays on the record as an open bet for the next run at this."
- D1.f56 (8438-8444) "Untried next moves, in order of promise: cube-and-conquer on the small gears' phases ...; a DRAT-checked UNSAT ...; and reflection symmetry breaking".
- D1.f57 (8361) "Q*_J GATED (item d, partially)": gated at m23 and m29 only.
- D1.f58 (8295) "NOT COMMITTED."

### g. CONSTRUCTION ARGUMENTS

- D1.g27 (8315-8318) "A phase vector IS a column (CRT), so the whole spectrum is a covering CSP with no period".
- D1.g28 (8341-8342) "F non-decreasing in the machine, because adding a gear only strikes more columns".
- D1.g29 (8362-8364) "a point set has legal middles and T3-alternates iff all its points lie on ONE PHASE of q'".
- D1.g30 (8370-8373) "the m29 record stretch is the m23 word-legal depth-3 run with gear 29 slotted in to kill both of its interior openings -- the merge law happening in front of the solver."
- D1.g31 (8393-8395) "a window of L columns admits up to 2 ceil(L/q) strikes from gear q and sum_{q=5}^{37} 2/q = 1.518 > 1." Stops at 8395: "Every upper bound on F past m37 has to be bought from a solver."
- D1.g32 (8443) "s_q -> L+1-s_q is a global involution".

## D1 stretch 9: lines 8446-8503 ("## Prover C (chain from the teeth)", round 33)

### a. OBJECTS

- D1.a63 (8448-8449) The added facts: "(T) "no gear has adjacent teeth" and (L) "3a = q' -+ 1"".
- D1.a64 (8458-8460) CRT recombination lemma: "a split of the gears A | B (| C) covering the two flanks separately gives g_L + g_R <= F_2 (<= F)".
- D1.a65 (8473-8478; 8494-8496) The flank statements: "padded Phi(q') <= F", "Phi(a) <= F + b", "Phi(b) <= F + a", "Phi(a,b) <= F"; cells "S1 / S1b / S2 / S3"; named P, L1, L1b, L2 at 8495-8496.
- D1.a66 (8479-8481) The m19 equality member: "teeth (1,1,4,5,1,2), q' = 23: F = 25, Q*_4 = (18) + [8, 15] + (7) = 48 = F + q', Phi(a,b) = F; no degenerate gear, every ingredient holds."
- D1.a67 (8468) The letter table at m19 "((T) rows, 2,240 per letter)".

### b. EXACT LAWS

- D1.b79 (8456-8458) "PROVED (bookkeeping). In the mirror family (L) is exactly "incoming tooth pinned" (parity); (T) at a gear is "its own letter is not 1"; at gear 5 (T) FORCES the real tooth v_5 = 1, at gear 7 it allows v_7 in {1, 2}. The padded depth-3 cells mention only M and q', so (L) cannot enter them."
- D1.b80 (8458-8461) CRT recombination lemma (proved); "MEASURED: no such split exists at any binding occurrence (real m13..m23, the pinned violators, the equality member)".
- D1.b81 (8464-8467) "Every pinned violator at m17 (3) and m19 (46) has v_5 = 2 or v_7 = 3 (gear 7 in 45 of 46). "(T) at 5, 7 only" + (L): 0 violators in 10 / 60 / 480 / 4,320 rows at m11..m19; "(T) at every gear >= 11 only" + (L): 0 / 0 / 3 / 25." Exhaustive.
- D1.b82 (8468-8471) Letter table at m19: "violators 2, 3, 12, 2, 7, 1, 6, 0, 2, 12, 5 at a = 1..11; the pinned a = 8 is the unique zero and the unique non-negative minimum margin (0)".
- D1.b83 (8473-8478) Flank statements at m19 (142,560 rows): "padded Phi(q') <= F and every padded depth-3 cell hold on the WHOLE family (0 fails / 125,928 evaluated, min margin 0) ... Literal: Phi(a) <= F + b fails 3 ..., Phi(b) <= F + a fails 11, Phi(a,b) <= F fails 71 (21 with (T), 12 pinned, 0 with both)."
- D1.b84 (8479) "ZERO SLACK: sub-family min chain margin 6, 4, 4, 0 at m11..m19."
- D1.b85 (8491-8492) "(T) at gears 5 and 7, nothing above; tested with / without (0 / 4,320 vs 25 / 6,720 at m19)."
- D1.b86 (8482) "m23 (T)+(L) sub-family, full 22,400-member sweep: [SWEEP PENDING - line to be replaced]". No result written.

### c. UNEXPLAINED REGULARITIES

- D1.c36 (8473-8475) "padded Phi(q') <= F and every padded depth-3 cell hold on the WHOLE family (0 fails / 125,928 evaluated, min margin 0) - they need neither fact and follow from nothing on record."
- D1.c37 (8495-8496) "P: flanks of a gap j q' sum to <= F - (j-1) q' (true on the entire family, margin 0)".
- D1.c38 (8460-8461) "no such split exists at any binding occurrence ... both flanks carry sole coverers of the same gears."
- D1.c39 (8469-8471) "the pinned a = 8 is the unique zero ...; its neighbours 7 and 9 carry 6 and 2 - (L) is needed as the exact identity."
- D1.c40 (8464-8466; 8479) Zero violators under "(T) at 5, 7 only" + (L) in 4,870 rows, with minimum margin 0 at m19.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D1.e58 (8454) "STATUS: NO PROOF. The claim survives every row computed and has ZERO slack."
- D1.e59 (8484-8485) Route (i) "no adjacent strikes caps the flank": "DEAD - a tautology on the data (46/46) and no capacity lever ((T) machines reach F = 32 at m17 vs real 18)." Class (i).
- D1.e60 (8490-8491) Route (iii) padded flank by CRT: "DEAD (no gear split at any binding occurrence; and the padded cells hold family-wide, so a proof would use no tooth fact)." Class (i).
- D1.e61 (8466-8467) "Separation at the higher gears is not the carrier (violators at min_{q>=11} sep = 1, 2, 3, 4, all with a degenerate 5 or 7)." Class (i).
- D1.e62 (8471-8472) "The letter dependence is NOT the round-31 depth table (a = 4, 9 have literal depth 1 at gears 5,7 and still violate)." Class (i).
- D1.e63 (8496-8498) "All are the isolation of large gaps (branch 5b) at one gap value; every derivable bound from the routes on record is B's Lemma 3 bound (short by F_2 - q' + min flank) or a depth cap." Class: closed by an in-repo branch name.

### f. LOOSE ENDS

- D1.f59 (8482) The m23 sweep line "[SWEEP PENDING - line to be replaced]" is not replaced inside the lines read.
- D1.f60 (8494-8496) "SMALLEST STATEMENTS THAT DO NOT FOLLOW from I + (T) + (L) (each a flank order statistic, each measured only): P ...; L1 ...; L1b ...; L2 ... (equality at m19)."
- D1.f61 (8481) "Any proof from I + (T) + (L) must be exact there."
- D1.f62 (8474-8475) The padded cells "follow from nothing on record".
- D1.f63 (8503) "Not committed."

### g. CONSTRUCTION ARGUMENTS

- D1.g33 (8456-8458) "(T) at a gear is "its own letter is not 1"; at gear 5 (T) FORCES the real tooth v_5 = 1, at gear 7 it allows v_7 in {1, 2}. The padded depth-3 cells mention only M and q', so (L) cannot enter them."
- D1.g34 (8458-8461) "a split of the gears A | B (| C) covering the two flanks separately gives g_L + g_R <= F_2 (<= F)". Stops at 8460-8461: "no such split exists at any binding occurrence ... both flanks carry sole coverers of the same gears."
- D1.g35 (8486-8490) "what 3a = q' -+ 1 forces: with (T) fixing gears 5 and 7, it is the round-31 bare-alternation class table ..., which explains the DEEP violators (57 of 59 pinned cells are depth 4-6: degenerate gear 7 opens a run of 5 consecutive open residues through which a = b = 1 mod 7 walks) and NOT the depth-3 flank cells nor the letter table." Stops at 8489-8490.
- D1.g36 (8479-8481) The equality member: "no degenerate gear, every ingredient holds. Any proof from I + (T) + (L) must be exact there."

## D1 stretch 10: lines 8505-8557 ("## Prover D (explicit Iwaniec, two classes)")

### a. OBJECTS

- D1.a68 (8507-8508) Target: "an explicit-constant Jacobsthal-type bound for the two-class sieve aimed at F(y) < y^2/6."
- D1.a69 (8513-8517) The shifted sieve (Iwaniec 1978 Lemma 1): "lower-bound sieve weights built for the first r primes P are transported to any r primes Q ... it discards WHICH class is removed at its first line. Lossless."
- D1.a70 (8525-8527; 8535-8538) The finite certificates X0_1 and X0_2: "A fully explicit finite version (Rosser weights checked to satisfy the sieve condition on all 32,767 divisors of P(50), |rho_d| < 1)"; "the rigorous finite two-class certificate (Rosser truncation parameter beta and level z^s optimised, |rho_d| < 2^{omega(d)})".
- D1.a71 (8529-8533) The two-class transfer: "f(d) = d/2^{omega(d)} (columns are a sieve on Z removing 2 classes per gear >= 5 ...)"; "the main term is a DIMENSION-2 sieve, whose lower-bound function f_2(s) is identically 0 for s <= beta_2 = 4.2664 ... The window sits at s = log(y^2)/log y = 2."

### b. EXACT LAWS

- D1.b87 (8525-8527) One-class finite certificate "certifies j(P(z)) <= 0.67 .. 0.19 p^2 at p = 11 .. 941, 6-19x above the true h(k)."
- D1.b88 (8533-8534) "The transfer yields F <= C y^{4.27+eps} (constant not explicit) -- apparently unwritten anywhere, and useless here."
- D1.b89 (8534-8539) Two-class finite certificate at z = 8, 12, 20, 30, 42, 54, 72: "X0_2 = 16, 45, 354, 957, 3201, 9900, 29519 columns against budgets (z^2-z)/6 = 9, 22, 63, 145, 287, 477, 852 -- ratio 1.7x rising to 35x, X0_2 ~ z^{3.68} (fit on [24, 72]), while the one-class control's X0_1/z^2 FALLS 0.67 -> 0.19". "PRE-REGISTERED before the run (P1-P4, all CONFIRMED)".
- D1.b90 (8539-8541) "Real machine: F/((y^2-y)/6) = 0.28-0.44 at y = 11..59; ZM's maximum A072753 sits at 0.48-0.60 of the budget from p = 29 (near-miss 0.923 at p = 13), all 21 values under it." Measured / arithmetic on the published table.
- D1.b91 (8547-8551) "Structural reason (mine, theorem-level): every such tool is class-count-only, hence bounds h_2; a bound h_2 <= 6 C_2 y^2 with C_2 < 1/6 applied to the real teeth gives F(y) < (y^2-y)/6 and, by the kernel route (= ZM 2017 Thm 4.1), infinitely many twin primes."

### c. UNEXPLAINED REGULARITIES

- D1.c41 (8539-8541) "F/((y^2-y)/6) = 0.28-0.44 at y = 11..59"; the published two-class maximum at "0.48-0.60 of the budget from p = 29 ..., all 21 values under it." No mechanism given.

### d. OWNER'S WORDS

none. (8551 cites "The manager's caveat".)

### e. CLOSINGS

- D1.e64 (8511; 8554) "Status: DEAD as a sieve route. C_2 does not exist; the loss is an exponent, not a constant."; "3a DEAD (sieve-only, with the mechanism recorded)." Class (iii) for the general statement (the dimension-2 sieving limit, "Diamond-Halberstam-Richert; value via Kao 2016"), with an in-repo measurement for the specific certificate (D1.b89).
- D1.e65 (8545-8547) "Known improvements cannot help: the large sieve bounds survivors from ABOVE (wrong direction); Selberg's Lambda^2 Lambda^- in dimension 2 has no better limit than DHR (Franze 2010 ...); second-moment tools attack a remainder that is already exact." Class (iii).
- D1.e66 (8550-8551) "So "a constant below 1/6" is not a sieve improvement away; it IS the twin prime conjecture." Class (iii).

### f. LOOSE ENDS

- D1.f64 (8554-8556) "Branch 3 remains open only as "use the teeth"; any route must certify an opening in (y, y^2] at every y and cannot pass through a statement about two classes per prime."
- D1.f65 (8523-8524) c_1, "Iwaniec 1971 Cor. (1.4)'s absolute constant -- NEVER numerical anywhere, confirmed at the source".
- D1.f66 (8557) "No commits."

### g. CONSTRUCTION ARGUMENTS

- D1.g37 (8529-8530) "columns are a sieve on Z removing 2 classes per gear >= 5; no factor-6 conversion needed".
- D1.g38 (8547-8551) "every such tool is class-count-only, hence bounds h_2 ...". Stops at 8550-8551: "it IS the twin prime conjecture."
- D1.g39 (8555-8556) "any route must certify an opening in (y, y^2] at every y and cannot pass through a statement about two classes per prime."

END OF D1 (lines 7160-8557 read in full).

---

# D2. docs/proof-search/alignment-rules-index.md, lines 1-1937

The document is a ledger. Lines 3-11: "The companion index to `docs/proof-search/alignment-rules.md`. That document is the picture; this one is the ledger." Every entry has the schema "Statement / Calculates / Status / Where / Limits"; sources are "[S] harvest_shared.md, [La] harvest_lanes.md, [Ar] harvest_archive.md". In this report the entry's own id (A1, B7, ...) is kept; under b every entry is listed with its status tag as written; "Limits" text that closes a line is reported under e.

## D2 stretch 1: lines 1-216 (header; "### A. One gear, the columns, and the frames")

### a. OBJECTS

- D2.a1 A1 (15-17) Tooth: "gear q strikes k iff k = +-u_q (mod q), u_q = 6^{-1} mod q = round(q/6), 6u_q = q -+ 1; the other q-2 residues are openings; tooth-to-tooth distances are 2u_q and q - 2u_q, summing to q."
- D2.a2 A2 (24-26) Shield and umbrellas: "k = 0 mod q is a shield (q divides the midpoint), at the exact centre of the short umbrella (length 2u'-1); the long umbrella has length q-2u'-1; the two arcs are locked at ratio 1:2".
- D2.a3 A7 (58-59) Wrap gap: "by mirror closure the largest opening is P - x_1, so wrap = d_0".
- D2.a4 A8 (64-65) Antipodal columns "(P +- 1)/2".
- D2.a5 A10 (79-81) Points and dominoes: "the opening set is a disjoint union of isolated points and dominoes; n_1 = prod(q-4) dominoes, prod(q-2) - 2prod(q-4) singletons".
- D2.a6 A11 (87-88) Anchor-open columns: "the anchor 2,3,5 leaves open exactly k mod 5 in {0,2,3} (numbers 1,11,13,17,19,29 mod 30); every machine's openings are a subset."
- D2.a7 A16 (125-126) The two frames: "the adjacent frame is the column machine scaled by 3: F(2,y) = 3 F_k(y)".
- D2.a8 A17 (132-134) The separation family: "gear q blocking two residues at arbitrary separation s_q; the adjacent frame is s_q = 1, the column frame s_q = 3^{-1}; F depends on the separation VECTOR."
- D2.a9 A18 (138-140) Corridor E_35 and carrier: "gears 5 and 7 leave open exactly 15 residues mod 35; every opening of every machine lies in E_35, and a stretch's partial sums must all stay in E_35 (the carrier)."
- D2.a10 A20 (154-156) Both-composite classes: "the (5,7) both-composite classes {1,34} mod 35 have max cyclic gap 33".
- D2.a11 A21 (163-164) The landmark: "the L* = 13 landmark sits at column 2452 = 2 mod 35, at the corridor mouth".
- D2.a12 A23 (175-176) Endpoint set: "a mod 35 in A(G) = {r in E : (r+G) mod 35 in E}, |A| in 3..15".

### b. EXACT LAWS (entry, lines, status as written)

- D2.b1 A1 (15-22) Tooth rule. "[kernel]" (`TwoTeeth.kill_spacing`, `kill_spacing_min`, `kill_period`, `teeth_letters`, `gear_side`; `LiteralCapTable.tripled_teeth_antipode`), "asserted for every gear 5..199 and to q = 100000".
- D2.b2 A2 (24-29) Shield and umbrellas. "[exact: gears 5..47; tabulated at 5,11,17,23,29,41,101,1009]".
- D2.b3 A3 (31-36) Self-blocking, low tooth = the gear's own column. "[exact: gear table 5..47]".
- D2.b4 A4 (38-42) "low teeth run 1,1,2,2,3,3,4,5,5,6,7,7,8 and a value appears twice exactly when column u' is a twin pair." "[exact: gear list to 47]".
- D2.b5 A5 (44-50) Teeth never adjacent; "P(x+1 open | x a g-hit) = P(open) g/(g-2) exactly". "[kernel]" (`AnchorChain.neighbour_of_hit`); "[exact: full period {5..23}]".
- D2.b6 A6 (52-56) Column 0 always open; "survivors per period are prod(q-2) regardless of phases." "[exact: elementary, asserted at every machine]".
- D2.b7 A7 (58-62) "wrap = d_0 = 2,3,3,5,5,5,7,7,7,10 at m7..m41." "[exact: nine machines, cyclic_close_r25.py]".
- D2.b8 A8 (64-69) Antipodal columns open; "W_1(g) is even for every g >= 2 and the record gap never occurs once." "[kernel]" (`Mirror.antipode_open`).
- D2.b9 A9 (71-77) Alignment law: "the longest run of consecutive openings of a gear set is the long arc of its smallest gear, q_min - 2u_min - 1 (5->2, 7->4, 11->6, 13->8, 17->10)". "[exact: 103 gear sets, research/alignment.py]".
- D2.b10 A10 (79-85) Points and dominoes; "the prod(q-2k) family collapses at k = 3 and needs q >= 6(k-1)." "[exact: corollary; checked at {3,5,7}]".
- D2.b11 A11 (87-92) Anchor-open columns. "[exact: definitional; kernel-adjacent through Machine19.expT / Corridor.Exposed]".
- D2.b12 A12 (94-100) "a gear q >= 7 hits exactly six anchor-open numbers per run of 30q, one per anchor-open class ..., and leaves q-6 cycles wholly untouched". "[exact: every prime 11 <= q <= 5000]"; limits: "clean ends hold from q = 37 on with listed exceptions at 11,13,17,19,29,31."
- D2.b13 A13 (102-107) The +-1 walk. "[exact: measured for every sub-machine of up to four gears from 5 to 59]".
- D2.b14 A14 (109-114) Gear-3 and gear-5 blocking laws; "F_h = 0 mod 3". "[exact: proved; the mod-3 law checked against all thirteen known F_h]".
- D2.b15 A15 (116-123) Mod-3 dichotomy: "3 | F_d(y) for every gear set iff 3 does not divide e iff d != 0 mod 6". "[kernel]" (`three_survivors_congr`, `three_dvd_gap`, `no_mod_law_above_three`, `F_zero_mod_three`, ...); "[exact: full periods y = 11..23, 15 gap classes]".
- D2.b16 A16 (125-130) "F(2,y) = 3 F_k(y), F2_adjacent = 3 F2_k". "[exact: seven gear sets for F, six for F_2]".
- D2.b17 A17 (132-136) Separation family. "[exact: frame definition, used to refute the gear-3 lemma]".
- D2.b18 A18 (138-145) Corridor E_35. "[kernel]" (`Corridor.exposed_iff_mem`, `endpoint_law`, `adjacency_law`, `forbidden_pairs_count = 294`, `no_chain_of_forbidden`; `TierA.carrier`, `mem_carrier_of_chain`, `no_chain_of_carrier_empty`).
- D2.b19 A19 (147-152) Completeness lemma: "a shape with n prescribed openings can be blocked by gear q only if q <= 2n." "[exact: proved]"; "harvests disagree on the reach".
- D2.b20 A20 (154-161) 32-cap / horizon theorem: "a prime-carrying run is at most 32 long, at every scale, forever." "[kernel]" (`Corridor.exists_class_in_run`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le`, `n2_packing`); "escalation-checked through gear 23".
- D2.b21 A21 (163-167) Corridor mouth pins the landmark. "[exact: through gears <= 23]".
- D2.b22 A22 (169-173) Load ceiling "P_run <= L - minB(L)", asymptote "1 - 730/5005 = 0.854". "[exact: proved from the B-class census]".
- D2.b23 A23 (175-181) Endpoint law; "G = 34 mod 35 forces a mod 35 in {3,18,33}". "[kernel]" (`Corridor.endpoint_law`, `endpoint_law_34`); "[exact: every gap in five full periods]".
- D2.b24 A24 (183-188) Adjacency law: "the allowed set is empty for 294 of the 1,225 pairs mod 35." "[kernel]" ("decide +kernel, no native_decide, 22 s").
- D2.b25 A25 (190-196) Adjacent-gap exclusion law (mod 5): 6 of 25 classes impossible. "[exact: proved; full-period censuses m11..m31, 1,589 populated lag-1 cells, zero forbidden]".
- D2.b26 A26 (198-203) AP lemma: "no four openings in arithmetic progression with common difference q', for every prime q' > 5". "[exact: proved, verified over all (r,g) mod 5 with g invertible]".
- D2.b27 A27 (205-209) Openings AP theorem: "an AP of L openings has common difference divisible by every gear q < L+2". "[exact: proved; full periods m13..m29, zero violations]".
- D2.b28 A28 (211-216) Strict-alternation cap = 6 (gear 5 alone). "[exact: proved; max strict alternation 6, at column 19125 at both scales, letters LRLRLR]".

### c. UNEXPLAINED REGULARITIES

- D2.c1 A7 (59-62) "wrap = d_0 = 2,3,3,5,5,5,7,7,7,10 at m7..m41"; "nothing predicts d_0 beyond the sieve."
- D2.c2 A21 (163-167) The longest saturated stretch sits at the corridor mouth: "at gears <= 17 and <= 19 the extremal corridor's absolute start IS column 2452". Through gear 23 only.
- D2.c3 A23 (180-181) "measured concentration EXCEEDS the forcing (at m19 all twenty records sit at the single residue 5 of nine allowed)."
- D2.c4 A27 (207) "the longest equal-gap run (measured 3-4 everywhere, g = 5 every time)".
- D2.c5 A12 (99-100) "clean ends hold from q = 37 on with listed exceptions at 11,13,17,19,29,31."
- D2.c6 A22 (172-173) "reality sits far below (0.52 at L = 100)" the proved ceiling 0.910.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D2.e1 A3 (35-36) "the two other observed tooth patterns (alternation; differences 3,5,7,9,...) BREAK at prime gaps of 6." Class (i); no instance quoted beyond "prime gaps of 6".
- D2.e2 A4 (41-42) "a coincidence of TEETH, not of openings; it removes no opening."
- D2.e3 A5 (49-50) "a hit's neighbour is open LESS often than a random blocked column's (0.2481) -- not a way to find openings." Class (i).
- D2.e4 A6 (55-56) "a count, not a position; column 0 is a primorial multiple, the alignment that is useless for the window." Class (iv).
- D2.e5 A9 (76-77) "it says SOMEWHERE IN THE PERIOD; the period is the primorial, the window is y^2/6. This limitation IS Reduction A." Class (iii), the label being the repo's own "Reduction A".
- D2.e6 A10 (84-85) "local only; it says nothing about spacing BETWEEN the objects, which is the whole problem."
- D2.e7 A13 (106-107) "a rate statement about presentation, not about where coincidences fall."
- D2.e8 A15 (118-119, 123) "No gear above 3 can pin openings to one residue."; "gear 3 only; no analogue higher." Class (ii): kernel `no_mod_law_above_three`.
- D2.e9 A16 (129-130) "the adjacent-frame L = 1 has NO column-frame counterpart, so h(1) = d/(1-d) is a grid artefact."
- D2.e10 A17 (135) "used to refute the gear-3 lemma".
- D2.e11 A18 (144-145) "corridors constrain WHERE, never HOW BIG (escape distance 1)."
- D2.e12 A22 (172-173) "it closes the L > 32 frontier without a contradiction."
- D2.e13 A25 (195-196) "adjacent gaps only; at lag >= 2 the same classes carry up to 35.8M counts." Class (i).
- D2.e14 A28 (215-216) "strict alternation only; repeats like the landmark's LLLL are the norm -- the constraint is CRT, not alternation." Class (iii) (the label "CRT").
- D2.e15 A2 (28-29) "one gear; a big gear alone never makes a long blocked stretch."
- D2.e16 A8 (68-69) "two columns; it is where the gaps are shortest."

### f. LOOSE ENDS

- D2.f1 A19 (149-152) "harvests disagree on the reach -- [La] and [Ar] say the mod-35 test IS the entire corridor for n <= 5 (gear 11 enters at n = 6, gear 13 at n = 7); [S] states n <= 3 and flags n <= 5 as claimed in one place."
- D2.f2 A20 (160-161) "whether lim L0 = 32 is a finite check nobody has run."
- D2.f3 A21 (167) Limits: "through gear 23."
- D2.f4 A7 (61-62) "nothing predicts d_0 beyond the sieve."
- D2.f5 A23 (180-181) The concentration at residue 5 at m19 is recorded with no follow-up in the entry.

### g. CONSTRUCTION ARGUMENTS

- D2.g1 A9 (71-77) "the longest run of consecutive openings of a gear set is the long arc of its smallest gear ... because CRT realises every relative phase somewhere." Stops at 76-77: "it says SOMEWHERE IN THE PERIOD; the period is the primorial, the window is y^2/6. This limitation IS Reduction A."
- D2.g2 A10 (79-80) "gear 5 forbids three consecutive open columns, so the opening set is a disjoint union of isolated points and dominoes". Stops at 84-85: "it says nothing about spacing BETWEEN the objects".
- D2.g3 A5 (44-45) "d_q = 2u_q = 3^{-1} mod q is never +-1, so a hit's neighbour is g-free". Stops at 49-50.
- D2.g4 A6 (52-53) "gear q strikes +-6^{-1}, never 0; survivors per period are prod(q-2) regardless of phases." Stops at 55: "a count, not a position".
- D2.g5 A7/A8 (58-59, 64-65) "by mirror closure the largest opening is P - x_1"; "(P +- 1)/2 are openings at every machine and the antipodal gap is 1; hence W_1(g) is even for every g >= 2 and the record gap never occurs once."
- D2.g6 A14 (109-111) "gear 3 blocks one of any two adjacent positions (so every admissible gap is a multiple of 3 and F_h = 0 mod 3); gear 5 blocks one of any three positions spaced 3 apart."
- D2.g7 A15 (117-119) "a gear blocks n = 0 and n = -e, two residues collapsing to one exactly when q | e, and at q = 3 that leaves a SINGLE class. No gear above 3 can pin openings to one residue."
- D2.g8 A18 (138-141) "every opening of every machine lies in E_35 ... an empty carrier forbids the configuration at every machine forever." Stops at 144-145: "corridors constrain WHERE, never HOW BIG (escape distance 1)."
- D2.g9 A19 (147-148) "a shape with n prescribed openings can be blocked by gear q only if q <= 2n."
- D2.g10 A20 (154-156) "any 33 consecutive columns contain a both-composite column and a prime-carrying run is at most 32 long, at every scale, forever." Stops at 159-160: "about prime-carrying columns, not machine openings".
- D2.g11 A25 (190-193) "by completeness only gear 5 can block a 3-point shape, so the list is complete." Stops at 195: "adjacent gaps only".
- D2.g12 A26/A27 (198-200, 205-207) "no four openings in arithmetic progression with common difference q'"; "an AP of L openings has common difference divisible by every gear q < L+2". Stops at 203 and 209: "silent on shapes that are not pure q'-multiples"; "equal gaps only."
- D2.g13 A28 (211-213) "the offset residues cover Z/5 at length 7 (L-first) and 6 (R-first), so gear 5 caps strict alternation at 6 columns." Stops at 215-216.

## D2 stretch 2: lines 217-365 ("### B. Two and more gears: the coincidence lattice")

### a. OBJECTS

- D2.a13 B1 (219-222) Double-kill columns: "the joint machine has period qr, (q-2)(r-2) openings and exactly 4 double-kill columns -- the CRT lifts of the four sign choices; two same-sign (product blocks at qr and its mirror), two mixed-sign (crossed kills)."
- D2.a14 B2 (227-230) Composite gear and crossed pair: "the genuinely new object is the crossed pair, at X_crossed = 1 + q((-2 q^{-1}) mod r)."
- D2.a15 B3 (235-237) Accumulation model: "a machine of n gears is one composite gear plus 2^n - 2 mixed lifts, mirror-paired with sign complement".
- D2.a16 B4 (243-245) Coincidence hubs: "column 141 = (845,847) = (5x13^2, 7x11^2) carries teeth of 5, 7, 11, 13 at once ...; likewise columns 24 and 596."
- D2.a17 B9 (271-273) Gap-graded split: "m0 = (-2 q^{-1}) mod g, b0 = (2 + m0 q)/g, i = (q'-b0) q^{-1} mod 6, x = (q'(b0+iq)-1)/6, mirror at P - x".
- D2.a18 B14 (311-313) End zones: "gear q's clean end zone is +-h_q around every multiple of 30q (h_q = q, or 7q for the class +-7)".
- D2.a19 B16 (326-327) One gcd: "m is open to every gear in S iff gcd(36m^2 - 1, prod S) = 1".
- D2.a20 B18 (338-340) Generating polynomial: "p(x) = prod_q (q - 2 + 2x); the coefficient of x^j counts columns struck by exactly j gears".
- D2.a21 B19 (346-349) Class tree and turn law: "adding gear q splits each class into q children and kills exactly two, at t = (+-u_q - k_0) P^{-1} mod q".
- D2.a22 B20 (354-356) The sideways step: "when a branch dies and the search steps to a sibling, the sibling's smallest representative can jump by primorial-scale amounts".
- D2.a23 B21 (362-364) "the CYCLE SLIP |P_S - P_T| and the MACHINE SLIP P_S mod q must be kept apart".

### b. EXACT LAWS

- D2.b29 B1 (219-225) Pairwise coincidence is always exactly 4. "[exact: worked in full for all six pairs from {5,7,11,13}]".
- D2.b30 B2 (227-233) Composite-gear lift. "[exact: pair table 5x7 .. 11x13]".
- D2.b31 B3 (235-241) Accumulation model; "all four triples from {5,7,11,13} have exactly 8 coincidence columns." "[exact: verified to n = 3, with worked lists]".
- D2.b32 B4 (243-248) Coincidence hubs. "[exact: the four triples from {5,7,11,13}]".
- D2.b33 B5 (250-253) "pair records 5, 4, 4, 4, 4, 3; triples 7, 7, 6, 6." "[exact: all pairs and triples from {5,7,11,13}]".
- D2.b34 B6 (255-258) "the {5,7} window is columns <= 8; its openings 2, 3, 5, 7 are (11,13), (17,19), (29,31), (41,43) -- every twin in the window." "[exact: machine {5,7}]".
- D2.b35 B7 (260-262) 5x7 map: "period 35, 15 openings, cyclic gap word 2,1,2,2,3,2,5,1,5,2,3,2,2,1,2, record 5". "[exact]".
- D2.b36 B8 (264-269) Roots-of-unity law: "column k is hit by the pair {q,q'} iff 36k^2 = 1 mod qq'". "[exact: verified both directions on the full y=47 window]".
- D2.b37 B9 (271-276) Gap-graded split law. "[exact: all 2850 pairs q < q' <= 400; 753,378 pairs at y = 10007, zero failures]".
- D2.b38 B10 (278-286) "g = 2 is the unique gap that pins at the bottom of every window." "[kernel]" (`twin_pin`, `twin_pin_le`, `twin_split_class_iff`, `twin_mirror_slot`, `twin_product_slot`, `own_slot_pin_gap_two`); "[exact: 81 twin pairs to 3000; uniqueness scan over all pairs q < q' <= 400 found 20 own-column pins, ALL g = 2]".
- D2.b39 B11 (288-294) Tooth-sharing classes of a twin pair; "the mixed class IS the twin-product column (6u'(p+1) - 1 = p(p+2))". "[exact: 60/60 twin pairs to 2000]"; "[kernel] for the product slot".
- D2.b40 B12 (296-300) Redistribution law: "over full periods sharing changes nothing." "[exact/tested: 400 draws per configuration]".
- D2.b41 B13 (302-309) Slot-level sharing: "two gears share a column in exactly 4 residue classes mod qq'". "[exact: slot_interact.py; nine gears 37..71 below 300000 give untouched 50,141 against prod(1-1/q) x anchor-open = 50,165]".
- D2.b42 B14 (311-318) End-zone alignment (a negative): "EXACT SEARCH over n in [1369, 10^7] for all gears 37 <= q <= sqrt(n): zero solutions". "[exact: search; expected fraction 3.1e-2 with 2 gears, 3.8e-14 with 15]".
- D2.b43 B15 (320-324) "the columns struck by every gear at once are exactly the square roots of unity mod the period, scaled by 6^{-1}; 2^n of them." "[exact: sets of one to four gears; crossed formula for all 28 pairs to 29]".
- D2.b44 B16 (326-331) Whole machine as one gcd. "[exact: 11,996 checks across five gear sets, zero disagreements]"; "[kernel]" (`centreSurvivor_iff_twin`).
- D2.b45 B17 (333-336) Refinement law: "open(A u B) = CRT(open A, open B)". "[exact]".
- D2.b46 B18 (338-344) Generating polynomial. "[exact: 30 gear sets of sizes 1-5, zero mismatches]".
- D2.b47 B19 (346-352) Class tree, turn law, non-extinction ("prod(q-2) >= 1 always"), sound prune. "[exact: verified against brute force over all sub-machines of up to three gears from 5..29]"; "[exact: proved]" for non-extinction and the prune.
- D2.b48 B20 (354-360) Sideways-step obstruction. "[exact: statement of the open problem, equivalence-strength]".
- D2.b49 B21 (362-365) Machine slip versus cycle slip. "[standing naming rule]".

### c. UNEXPLAINED REGULARITIES

- D2.c7 B5 (250-253) "pair records 5, 4, 4, 4, 4, 3; triples 7, 7, 6, 6" - "the record is a property of the SET, not of the largest gear"; n = 2 and 3 only, no mechanism given.
- D2.c8 B13 (305-308) "0.512 of the teeth land on already-blocked columns, entirely by this rigid sharing"; "untouched 50,141 against prod(1-1/q) x anchor-open = 50,165".
- D2.c9 B14 (314-315) "closest calls -- missing one gear's zone never past n = 1680, two never past 2478, three never past 3550."

### d. OWNER'S WORDS

none attributed to the human. (B20, 359-360, carries an unattributed quoted sentence: ""Every route in the programme is an attempt to bound the sideways step."")

### e. CLOSINGS

- D2.e17 B1 (224-225) "counts are pair-independent theorems; PLACEMENT is slip arithmetic -- the open question at pair level."
- D2.e18 B2 (232-233) "only the same-side half is a lift; the crossed cloud is not reducible to a single gear."
- D2.e19 B3 (240-241) "it gives the cloud's cardinality and addresses, not its distribution inside the window."
- D2.e20 B4 (247-248) "descriptive; hub-rate at the binding loci was later measured as generic (REFUTED, section 8.5)." Class (i) by reference to another section.
- D2.e21 B6 (257-258) "the base of the ladder, not evidence about larger machines."
- D2.e22 B7 (262) "the mirror halves the search, never more."
- D2.e23 B8 (268-269) "it addresses double kills, the complement of openings, pairwise."
- D2.e24 B10 (285-286) "it pins a DOUBLE KILL, not an opening; and it is the machine's blind spot -- the pin column has zero composite members yet is never a survivor of any machine with bound >= p."
- D2.e25 B11 (292-294) "both guaranteed wasted kills land on already-decided columns -- zero new openings; net gain O(T(y)) per window against the needed ~K/log^2." Class (iv).
- D2.e26 B12 (300) "it is the reason no counting argument based on phase can work." Class (ii)-type (the full-period effect "proved zero", 298).
- D2.e27 B13 (308-309) "sharing moves WHERE, never HOW MANY." Class (iv).
- D2.e28 B14 (311-318) All gears' end zones coinciding: "zero solutions". Class (i).
- D2.e29 B15 (323-324) "this is the TOTAL-coincidence set -- the opposite extreme from an opening."
- D2.e30 B16 (330-331) "evaluating the gcd needs the primorial -- a VALIDATOR, not a constructor."
- D2.e31 B17 (335-336) "combining does not reduce cost -- the CRT is the primorial." Class (iii) (label "CRT").
- D2.e32 B18 (342-344) "p(x) is invariant under any relabelling of residues -- it depends only on the multiset of gears, NOT on where the teeth sit, while the distance to the next opening depends on phase." Class (iv).
- D2.e33 B19 (352) "it controls OPENNESS, not POSITION."
- D2.e34 B20 (355-360) "bounding the sideways distance to the nearest open branch inside the window IS Reduction A"; "the target, not a tool." Class (iii) (the repo's own label).

### f. LOOSE ENDS

- D2.f6 B1 (225) "PLACEMENT is slip arithmetic -- the open question at pair level."
- D2.f7 B3 (238-239) "verified to n = 3" only.
- D2.f8 B5 (253) "n = 2 and n = 3 only."
- D2.f9 B9 (275-276) "pairwise only; the multi-gear terms need the master formula."

### g. CONSTRUCTION ARGUMENTS

- D2.g14 B1 (219-222) Two gears give exactly 4 double-kill columns, "the CRT lifts of the four sign choices". Stops at 225: "PLACEMENT is slip arithmetic -- the open question at pair level."
- D2.g15 B3 (235-237) n gears = "one composite gear plus 2^n - 2 mixed lifts". Stops at 240-241: "not its distribution inside the window."
- D2.g16 B10 (278-281) "m0 = 0 iff g = 2, so b0 = 1 identically and the split pins at x = u' <= K at every scale; every other gap has floor depth ~P/(6g), reached only when the mod-6 alignment i = 0 lands." Stops at 285: "it pins a DOUBLE KILL, not an opening".
- D2.g17 B12 (296-298) "sharing a pair's tooth phase changes expected in-window wasted kills by 1 - 2R/P with R = K mod P; over full periods sharing changes nothing."
- D2.g18 B13 (302-304) "two gears share a column in exactly 4 residue classes mod qq' ...; three gears share only mod qq'q''; hit points coincide only at multiples of qq'". Stops at 308-309.
- D2.g19 B14 (311-313) "zones drift by 30(q'-q) per period and realign at 30qq'; a set stacks at 30 prod q." Stops at the search result (314).
- D2.g20 B17 (333-336) "open(A u B) = CRT(open A, open B)". Stops at 335-336: "the CRT is the primorial."
- D2.g21 B18 (338-344) The polynomial counts columns by number of striking gears. Stops at 342-344 (it does not depend on where the teeth sit).
- D2.g22 B19 (346-348) "adding gear q splits each class into q children and kills exactly two ...; prod(q-2) >= 1 always". Stops at 352: "it controls OPENNESS, not POSITION."
- D2.g23 B20 (354-356) "the sibling's smallest representative can jump by primorial-scale amounts; bounding the sideways distance ... IS Reduction A." Stops there.

## D2 stretch 3: lines 367-586 ("### C. Adding a gear: copies, merge, grammar")

### a. OBJECTS

- D2.a24 C1 (369-372) Laps/copies: "the new period is q' copies of the old; copy j deletes the openings whose residue sits on a tooth as seen from that lap; the pair shifts by -P mod q' per lap".
- D2.a25 C2 (379-382) Merge: "every gap of M+q' is either a gap of M or the merge of a maximal run of consecutive M-openings all struck by one phase of q'"; "F(M+q') = max(F_2(M), max over compatible w of [span(w) + FS_max(w;M)])".
- D2.a26 C3 (391-394) Letters and alphabet: "{2c, -2c} mod q' = {a, b}, a + b = q', a = 2u', 3a = q' -+ 1"; "Lambda(M) = {v <= F(M) : v = 0 or +-2c mod q'}, about 3F/q' letters."
- D2.a27 C5 (404-406) T3 grammar: "nonzero-class spacings strictly alternate, |#a - #b| <= 1; padded spacings keep the tooth".
- D2.a28 C8 (427-430) Chain condition: "adding gear q merges k+1 old stretches exactly when the k interior openings all lie in {phi, phi+s} mod q, s = 3^{-1} mod q".
- D2.a29 C12 (456-458) Fuel: the "inventory of 3-gap words permitting k=4".
- D2.a30 C17 (491-492) Realisability CSP: "a gap tuple occurs as consecutive gaps of M iff the (open) and (cover) system on phase vectors is feasible; the period never appears."
- D2.a31 C18 (499-500) "FREE_q(X) = Z_q \ ((X mod q) u ((X - s_q) mod q)), s_q = -2 x 6^{-1} mod q".
- D2.a32 C19 (509-510) The walk: "every point of the transfer's WALK -- struck interiors included -- is an M-opening".
- D2.a33 C20 (517) Dictionary D_m(M).
- D2.a34 C21 (524-528) The two-class copy picture.
- D2.a35 C22 (536-538) Firing residue: "the spacing word's first entry fixes the orientation and hence a single firing residue, density 1/q' per lap".
- D2.a36 C24 (548-550) A layer's workload: "y^2 (owed iff y^2-2 prime) plus y c for primes c in (y, y'^2/y)".
- D2.a37 C27 (572-575) The graded window: "gears <= z are exact on columns whose members stay below nextprime(z)^2; gear q is NEEDED iff it owns a pseudo-twin in the window".
- D2.a38 C28 (582-583) Square gate: "descending exclusion of gears halts at the first q with q^2 - 2 prime".

### b. EXACT LAWS

- D2.b50 C1 (369-377) Lap/copy structure and the phase bijection. "[kernel]" (`AnchorChain.copy_phase`, `phase_bijective`, machine-free); the 2-copy count "[exact: m11..m23]".
- D2.b51 C2 (379-389) Merge law. "[exact: proved + the whole gap histogram reproduced at four extensions; F = 18,25,34,43,58,88 at six steps]"; "[kernel] for the bound form" (`MergeLaw.newgap_le`, `newgap_le_step`, `newgap_le_max`, `Spectrum.merged_eq`) "plus a four-rung hypothesis-free ladder (`Ladder.D_ladder`, 11->13 .. 19->23)".
- D2.b52 C3 (391-395) T1. "[kernel]" (`TwoTeeth.teeth_letters`); "asserted at all 2,258 primes 11..20000".
- D2.b53 C4 (397-402) T2 residue necessity. "[kernel]" (`MergeLaw.interior_gap_mod`, `floor_of_mod`, `Machine23/29/31/37.merge_alphabet`).
- D2.b54 C5 (404-410) T3. "[kernel]" (`TwoTeeth.spacing_from_lo/_hi`, `next_kill_of_lo/_hi`, `WordLegal.legal_iff_noRepeat`, `alt_iff_prefixSum`, `AnchorChain.no_two_up`, `no_two_down`); "asserted on every run of every full joint period at 11->13 .. 29->31".
- D2.b55 C6 (412-420) T4 deletion spacing. "[exact: proved (three-line mod-q case analysis); tightness measured 12/12, 18/16, 18/18, 24/22]"; "[kernel]" (`TwoTeeth.kills_gap_ge`, `kill_spacing_min`).
- D2.b56 C7 (422-425) T5 fuel-span cap "k <= 1 + span/(2u') <= 1 + 3 span/(q'-1)". "[kernel]" (`TwoTeeth.fuel_span_cap`, `fuel_le`).
- D2.b57 C8 (427-436) Chain condition / chain law. "[kernel] both directions, every gear" (`AnchorChain.chain_law`, `teeth_eq_phase`); "[exact: full periods {5..23}; independent k-frame implementation at machines 13,17,19,23]".
- D2.b58 C9 (438-443) Hit law: "the fraction of landings with no hit is exactly 1 - 2/g". "[kernel]" (`AnchorChain.teeth_eq_phase`, `hop_zero`); "[exact: full period of every machine {5..23}]".
- D2.b59 C10 (445-448) The frame trap. "[recorded error, corrected]".
- D2.b60 C11 (450-454) "all 62 k=3 runs at (gears <= 19, q = 23) have interior word (8,15) or (15,8), span exactly q, 31 of each orientation". "[exact: complete anatomy at (gears <= 19, q = 23)]".
- D2.b61 C12 (456-462) Fuel census: "at gears <= 23 the complete inventory of 3-gap words permitting k=4 is EMPTY; at gears <= 29 and q = 31 there are exactly FOUR qualifying triples, all the word (10,21,10)". "[exact: machines <= 23, <= 29, <= 31, the last streamed over period 3.34e10]".
- D2.b62 C13 (464-469) Fuel non-monotone: "k=3 fuel pairs are 70,964 / 2 / 0 / 0 / 224 and the k=4 triples 216 / 0 / 0 / 0 / 0 at q = 37/41/43/47/53". "[measured/exact: machine <= 31]".
- D2.b63 C14 (471-476) Saturation theorem: "if q - 1 > F(M) then F(M+q) = F_2(M) exactly". "[exact: proved + 48 (M,q) pairs, zero violations]".
- D2.b64 C15 (478-482) "(k-1)(q-1) <= (k-1) F(M) is vacuous whenever F(M) >= q-1". "[exact: proved-negative]".
- D2.b65 C16 (484-489) Anatomy of the maximising chain; "Excess F(M+q) - F_2(M) reads 15, 6, 6, 0, 3, 9, 18." "[measured/exact: seven steps]".
- D2.b66 C17 (491-497) Realisability CSP. "[exact: proved (CRT); gated on 2,013 tuples at m11/13/17 against a pruned inclusion-exclusion counter, set-equal to full-period censuses (D_4(23), 15,696 tuples)]".
- D2.b67 C18 (499-507) Phase saturation. "[exact: proved, two lines; gated sound against the entire realised-word record -- 37 words at five steps, 0 false kills on 291,675 realised m37 4-tuples]".
- D2.b68 C19 (509-515) Walk screen. "[exact: proved sound; asserted at every step that no realised tuple is removed; walk-screened == walk+emission at all six steps]".
- D2.b69 C20 (517-522) "D_m(M) subset D_m(M+q') for every prime q' > 2(m+1)." "[exact: proved, three lines; seven pairs and arities 2,3,4,5; hypothesis SHARP -- first failure at m = 6,7,8,9 for q' = 11,13,17,19]".
- D2.b70 C21 (524-534) Two-class copy picture. "[exact: proposition, three-line CRT; exhaustive at m11/m13/m17 and sampled at m19/m23; every maximal run of >= 2 hits at m11..m23 -- 8/72/1,088/11,722/243,816 runs]".
- D2.b71 C22 (536-541) Firing law. "[exact: zero violations over 13,062 sites]".
- D2.b72 C23 (543-546) Firing is binary. "[exact]".
- D2.b73 C24 (548-556) Layer law and horizon theorem. "[kernel]" (`Horizon.exists_prime_factor_lt`, `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt`; `Layer.layer_novelty`, `minFac_lt_or_eq`, `eq_mul_prime_of_minFac_eq`); "[exact: verified y = 13..79; nine layers 13->17 .. 43->47, seven owing nothing in-band]".
- D2.b74 C25 (558-563) Shadow law: "a gear supplies nothing below q^2". "[kernel]" (`Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq`).
- D2.b75 C26 (565-570) Composite root law. "[kernel]" (`same_census_once`, `same_left_own_value`); "[exact: 13-window worked in full]".
- D2.b76 C27 (572-580) Graded depth and the necessity law. "[exact: verified y = 13..59]".
- D2.b77 C28 (582-586) Square gate: "prime at 5, 7, 13, 19, 29, 37, 43, 47; composite at 11, 17, 23, 31, 41, 53, 59". "[exact: computation, correcting the earlier coprime-stopper hypothesis]".

### c. UNEXPLAINED REGULARITIES

- D2.c10 C11 (450-452) All 62 k=3 runs are the minimal alternation "(8,15) or (15,8), span exactly q". At that size only.
- D2.c11 C13 (464-469) Fuel counts "70,964 / 2 / 0 / 0 / 224"; "gap 16 next to 31 never occurs; 18 next to 35 occurs 224 times"; "a hypothesis about the increment anomaly, supported by data, not proved."
- D2.c12 C16 (484-489) "below the threshold every interior gap is what the condition demands" (each within 1 of a multiple of q); "k never exceeds 3 in any maximum observed there."
- D2.c13 C27 (577-578) "measured depth needed 7, 11, 15, 20 at y = 41, 109, 197, 389, averaging 0.42 sqrt(6y)."
- D2.c14 C24 (554-555) "nine layers 13->17 .. 43->47, seven owing nothing in-band".
- D2.c15 C7 (424-425) The fuel-span cap is "saturated only at 11->13 and 19->23".

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D2.e35 C1 (376-377) "says where alignments CAN occur, not which the old machine realises."
- D2.e36 C2 (388-389) "one-step -- it consumes an F_2 and a qualifying spectrum and produces neither, so rungs do not chain without a fresh input."
- D2.e37 C4 (401-402) "necessary only; the cover half is separate."
- D2.e38 C5 (410) "grammar only -- the residue arithmetic alone bounds no length."
- D2.e39 C6 (419-420) "it bounds k only when F_k(M) < q/2, and the regime that matters has F_k(M) >> q."
- D2.e40 C7 (424-425) "span/q' grows along the ladder, so the cap grows."
- D2.e41 C8 (435-436) "the DEPTH is not an algebraic consequence -- a run alternates freely, so D_g is a fact about lower gap SIZES."
- D2.e42 C9 (442-443) "one layer at a time; the residual the search cannot express is the lower walk."
- D2.e43 C10 (445-448) The adjacent-frame chain condition: "[recorded error, corrected]".
- D2.e44 C12 (461-462) ""there is no universal bound k <= 3"; chain length grows with the machine." Class (i): the four (10,21,10) triples at q = 31 (457-458).
- D2.e45 C14 (475-476) "the compliant regime is PROVABLY DISJOINT from the consecutive chain the route needs (q' < F(M) throughout)." Class (ii).
- D2.e46 C15 (478-482) "Calculates: nothing -- it closes an approach. Status: [exact: proved-negative]." Class (ii).
- D2.e47 C17 (496-497) "the cover half costs 2^{|Y|}; SHALLOW queries are the dear end and DEEP queries the cheap end."
- D2.e48 C18 (505-507) "it IS the corridor condition mod 35 by CRT, so it adds NOTHING to a corridor-built abstraction -- it answered ZERO of the 27,197 superset-YES queries at 41->43." Class (i), with the label "CRT".
- D2.e49 C19 (514-515) "2.4-11.7% of the superset; a screen, not a decision."
- D2.e50 C20 (521-522) "PRIOR ART -- Ziller 2020 Prop. 2.7 is the one-class arity-1 case; says nothing about which NEW tuples appear." Class (iii).
- D2.e51 C21 (532-534) "the threshold is SHARP (4,6,6,8,10 at m11..m23) but every stretch that matters is above it; and the multiplicity does not decrease with k, so the count can never bound L(M)." Class (iv).
- D2.e52 C22 (540-541) "alignment is a DENSITY factor, never a COUNT factor -- there is no suppression multiplier to find."
- D2.e53 C24 (555-556) "an existence/attribution statement, not a positional one; beyond y^2 openness is not twinhood."
- D2.e54 C25 (562-563) "full-set sieving is provably equivalent to graded sieving inside a window."
- D2.e55 C27 (579-580) ""the first twin sits close above y" is an empirical input; proving that closeness would be STRONGER than Reduction A." Class (iii) (the repo's own label).
- D2.e56 C28 (585) "correcting the earlier coprime-stopper hypothesis".

### f. LOOSE ENDS

- D2.f10 C13 (468-469) "a hypothesis about the increment anomaly, supported by data, not proved."
- D2.f11 C15 (481-482) ""bounding k needs the ARITHMETIC of which gaps fall within 1 of a multiple of q"".
- D2.f12 C16 (488-489) "seven steps; k never exceeds 3 in any maximum observed there."
- D2.f13 C11 (454) "at that size."
- D2.f14 C27 (579-580) The closeness of the first twin above y is "an empirical input".

### g. CONSTRUCTION ARGUMENTS

- D2.g24 C1 (369-372) "gcd(P,q') = 1 makes j -> -u' - jP a bijection, so every deletion phase occurs exactly once and each opening dies in exactly 2 copies." Stops at 376-377.
- D2.g25 C2 (379-382) "deleting k merges k+1 gaps, so every new gap is a sum of consecutive old gaps ... an identity, not a ceiling." Stops at 388-389: "rungs do not chain without a fresh input."
- D2.g26 C4 (397-398) "consecutive struck openings sit on {+-c} mod q', so every interior gap of a struck run is 0, +2c, -2c mod q', and a positive such gap is >= 2u'." Stops at 401-402.
- D2.g27 C5 (404-406) "nonzero-class spacings strictly alternate ...; two consecutive nonzero letters sum to >= q'." Stops at 410: "the residue arithmetic alone bounds no length."
- D2.g28 C6 (412-416) "a stretch of length G carries at most 1 + G/(q-1) deletions; a chain of k needs span >= (k-1)(q-1)." Stops at 419-420.
- D2.g29 C7 (422-425) "k <= 1 + span/(2u')". Stops at 425: "the cap grows."
- D2.g30 C8 (427-430) "two consecutive openings are both struck iff their gap is 0 or +-d_g mod g". Stops at 435-436.
- D2.g31 C14 (471-472) "if q - 1 > F(M) then F(M+q) = F_2(M) exactly; above the threshold the increment does not depend on q at all." Stops at 475-476.
- D2.g32 C15 (478-479) "(k-1)(q-1) <= (k-1) F(M) is vacuous whenever F(M) >= q-1, precisely the regime the consecutive chain lives in." This entry is itself the stop line.
- D2.g33 C17 (491-492) The CSP: "the period never appears." Stops at 496-497 (cost of the cover half).
- D2.g34 C18 (499-501) "if FREE_q(X) is empty for some gear q <= y the word has NO occurrence anywhere; |FREE_q(X)| >= q - 2|X|, so only gears q < 2|X| can fire." Stops at 505-507.
- D2.g35 C19 (509-511) "every point of the transfer's WALK ... is an M-opening, so the whole walk must have an admissible phase at every gear". Stops at 514-515.
- D2.g36 C21 (524-528) "each lower opening is hit in exactly two copies ... a run of k >= 2 is hit entirely in 0 copies if illegal, 1 if legal with a literal letter, 2 if legal and all padded." Stops at 532-534.
- D2.g37 C22 (536-538) "across the new period every fuel site fires exactly once, at j = (fire - p) P_old^{-1} mod q'." Stops at 540-541.
- D2.g38 C24 (548-550) "gears strictly below y decide the open interior (y, y^2) exactly". Stops at 555-556.
- D2.g39 C25/C26 (558-559, 565-567) "a gear supplies nothing below q^2"; "every squarefree product of set gears acts unshadowed exactly once per window, at its own value, if it fits".
- D2.g40 C27 (572-575) "no subset covers the whole window (every gear's square is an in-window root kill), but the window is GRADED". Stops at 579-580.

## D2 stretch 4: lines 587-679 ("### D. Padding: the second alignment mode")

### a. OBJECTS

- D2.a39 D1 (589-590) Padded link: "a link is padded iff its two openings share a residue mod q' -- the same tooth, one lap apart -- so its interior gap is 0 mod q', hence >= q'."
- D2.a40 D2 (598-599) Supply: "supply(M,q') = hist_M[q'] is one lookup."
- D2.a41 D3 (605-607) Padded cost: "a padded link costs q' in column units, 3q' halved, 6q' in members"; "the per-gap padding cost c_d".
- D2.a42 D5 (622-624) Padded-run shapes: "two padded links separated by j literal links".
- D2.a43 D9 (650-651) Obstruction table: "a shape is unobstructed iff corridor-feasible AND spectrum-affordable".
- D2.a44 D10 (659-660) "TIER = how many gaps merge; PADDING = whether the links connect."
- D2.a45 D11 (663-667) Padded-link count z of a run; winner anatomy "[kill]--37--[kill]--12--[kill] at k = 9,463,664,103, span 49 = q' + B, flanks 28+11, excess 20 = +0.541 q'".
- D2.a46 D12 (673-674, 678) Enhancement at a padded lag ("gear q is enhanced at lag g iff q | 3g - 1 or q | 3g + 1") and "sigma(q')".

### b. EXACT LAWS

- D2.b78 D1 (589-595) The padded link. "[exact: two verified witnesses at machine 31, q' = 37, with addresses]".
- D2.b79 D2 (597-603) Onset gate: "q' <= F(M) is necessary for any padded link." "[kernel]" (`TierA.onset_gate`, `padding_at_most_one_below_onset`, "[propext] only").
- D2.b80 D3 (605-610) Padded cost per frame. "[exact: proved one line each way; measured for d = 6, 12, 30]".
- D2.b81 D4 (612-620) Padding lemma: "F_2(M) < 2q' says two padded links can never be adjacent. Companion: if 2q' > F(M) every padded link has size exactly q'." "[exact: every computed step, confirmed over full periods -- padded gaps 0, 0, 86, 6, 2090, 26367 at 13->17 .. 31->37, all of size exactly q', 0 adjacent pairs, max 1 per run]".
- D2.b82 D5 (622-627) Shape law: "j=0 feasible 50%, j=1 32%, j=2 ALWAYS IMPOSSIBLE, j=3 4% of abstract pairs but 0 of 546 actual primes, j=4 ALWAYS IMPOSSIBLE; feasibility is a function of q' mod 210." "[exact: every prime to 4000; j = 2 and j = 4 proved by the AP lemma]".
- D2.b83 D6 (629-635) 50/50 residue law: impossible "for exactly the 12 classes {1,4,6,9,11,16,19,24,26,29,31,34}". "[kernel]" (`TierA.no_adjacent_padded_41`, `equal_padding_forbidden_classes`, `_card = 12`, `padding_shape_dichotomy` "as an iff").
- D2.b84 D7 (637-642) Gear 3 forbids adjacent padded links for d = 0 mod 6. "[exact: proved one line; computed over all probes q' < 400 -- d=2: 34/74; d=4: 40/74; d=6 and 12: 74/74; d=30: 72/72]".
- D2.b85 D8 (644-648) The 37->41 knife-edge: "the census turns on F_3(37) >= 96 against a measured prefix of 95." "[exact]".
- D2.b86 D9 (650-656) The obstruction table (per-step costs and shortfalls). "[exact/measured]".
- D2.b87 D10 (658-661) Padding is tier-blind. "[exact/structural]".
- D2.b88 D11 (663-671) At 31->37: "z=0 114,750,740 runs, max flanked span 71; z=1 26,366 runs, max 88 -- the true record ...; z >= 2: 0. Literal-only would give 71, not 88." "[exact: full period, found independently by two lanes]".
- D2.b89 D12 (673-679) Padded-lag law. "[exact: zero mismatches]".

### c. UNEXPLAINED REGULARITIES

- D2.c16 D5 (623) "j=3 4% of abstract pairs but 0 of 546 actual primes".
- D2.c17 D9 (652-656) "31->37 j=1 86 vs 85 (short ONE) ... 37->41 j=1 96 vs >= 95 (short ONE)"; "the two one-unit near-misses in a row are flagged as an observation, not a law -- "I have no mechanism for that"."
- D2.c18 D12 (678-679) "sigma(q') spans 3.3x while the measured supply share spans 330x -- endpoint arithmetic accounts for about a tenth of the erraticity; the rest is the interior."
- D2.c19 D2 (601) "supply(29,41) = 0 despite F(29) = 43".

### d. OWNER'S WORDS

none attributed to the human. (656 quotes a lane: ""I have no mechanism for that"".)

### e. CLOSINGS

- D2.e57 D1 (593-595) "the shared residue is NOT +-u' (15 vs u' = 31 in the example) -- "the phase decides where they fire, not whether"; and SUPPLY is not LINKS (26,366 supply gaps at 31->37 give about 1,400 links)."
- D2.e58 D2 (601-603) "sufficiency is FALSE (supply(29,41) = 0 despite F(29) = 43) ...; the padding COUNT bound p <= F/q + 5/6 GROWS." Class (i).
- D2.e59 D4 (619-620) "it EXPIRES at 37->41 (F/2q' and F_2/2q' cross 1 there); it bounds the SPAN, not the increment." Class (i).
- D2.e60 D5 (626-627) "the SHAPE law is permanent, the COUNT p is not."
- D2.e61 D8 (648) "the corridor cannot settle the knife-edge itself."
- D2.e62 D9 (655-656) The two near-misses: "flagged as an observation, not a law". Class (v)-type (no reason beyond "no mechanism").
- D2.e63 D11 (669-671) The gear-37 spike: "exactly the first step whose winning word carries a padded link -- a structurally different tier switching on, not a fluctuation."
- D2.e64 D12 (677-679) Endpoint arithmetic as the account of supply: "accounts for about a tenth of the erraticity". Class (i) (3.3x against 330x).

### f. LOOSE ENDS

- D2.f15 D8 (646-648) "F_3(37) >= 96 against a measured prefix of 95."
- D2.f16 D9 (655-656) The two one-unit near-misses, no mechanism.
- D2.f17 D12 (678-679) "the rest is the interior."
- D2.f18 D6 (635) "it marks 41->43 as the first step with no obstruction of any kind."

### g. CONSTRUCTION ARGUMENTS

- D2.g41 D1 (589-590) Same tooth one lap apart, "so its interior gap is 0 mod q', hence >= q'."
- D2.g42 D2 (597-598) "(0 < g) -> (q | g) -> (g <= F) -> q <= F". Stops at 601: "sufficiency is FALSE".
- D2.g43 D4 (612-617) "two padded links with j literal links between them occupy j+2 consecutive gaps summing to at least 2q' + jL, so they require F_{j+2}(M) >= 2q' + jL". Stops at 619-620: "it EXPIRES at 37->41".
- D2.g44 D5 (622-626) j = 2 and j = 4 always impossible "by the AP lemma". Stops at 626-627.
- D2.g45 D6 (629-631) "two adjacent equal padded links need a 3-term AP r, r+g, r+2g inside E_35 with g = q' mod 35". Stops at 634-635.
- D2.g46 D7 (637-638) "for 3 | e the three openings occupy all three classes mod 3 and gear 3 blocks one, unconditionally."
- D2.g47 D10 (658-660) "a run of k killed openings merges k+1 gaps whatever its letters, so F_{k+1} >= F(M+q') is padding-blind".
- D2.g48 D12 (673-674) "the enhancement condition g = +-2u_q is 3g = +-1". Stops at 677-679.

## D2 stretch 5: lines 681-987 ("### E. The record: identities, algorithms, genealogy")

### a. OBJECTS

- D2.a47 E1 (683-684) Record law: "max(F_2, max_J Q*_J) = F(M+q') exactly."
- D2.a48 E2 (692-693) k-sites: "F(M+q') = max over k >= 1, over k-sites, of o[i+k] - o[i-1]".
- D2.a49 E3 (698-699) Word-indexed identity with "W(q') determined by q' mod 210" and FS_max.
- D2.a50 E7 (721-723) "D_g = longest run of consecutive lower openings with residues in one two-class set".
- D2.a51 E8 (733-734) "nextG x = nextM^[k+1] x when the first k lower openings after x are hits; term cap D_g."
- D2.a52 E9/E10 (741-743, 749-750) A_kill, L(M), J_max: "Q*_J > -inf iff L(M) >= J-2; J_max = L+2, A_kill = L+1."
- D2.a53 E14 (779-780) "eps(v) = Phi(u) - Phi(v) - x; Delta_J = Delta_{J-1} - eps, Delta_2 = 0".
- D2.a54 E15 (788-790) The F_3 wall: "Phi(q') + q' <= F_3(M) trivially, with EQUALITY at m31".
- D2.a55 E16 (796-797) Spectrum-plus-depth certificate: "F(M+q') <= max_{2 <= J <= J_max} F_J(M), J_max = A_kill + 1".
- D2.a56 E17 (806) Deletion ladder: "F_j(M) <= F(M + the next j-1 primes)."
- D2.a57 E18 (812-813) Lap-phase transfer: "a maximal run of M'-openings is exactly a pair (run of consecutive M-openings, phase tuple) meeting the endpoint/survivor/cover conditions."
- D2.a58 E19 (821-823) Survivor generator: "with the SKIP letter SIGMA, F_2(M+q') = L K* SIGMA K* R and F_j(M+q') = L K* (SIGMA K*)^{j-1} R".
- D2.a59 E20 (831-832) Kleene identity: "F(M+q') = L (x) K* (x) R in max-plus; K nilpotent of index k_max".
- D2.a60 E21 (838-839) The potential h with (C1)-(C3).
- D2.a61 E22 (846-847) Q_j / qualmax_j: "with middles >= 2u' and T3-legal."
- D2.a62 E26 (874-877) k_win and par trading.
- D2.a63 E28 (892-893) The bridge: "an occurrence of a length-ell word plus its two flanks IS ell+2 consecutive gaps".
- D2.a64 E29 (901-902) Span-resolved envelope H_ell(s).
- D2.a65 E30 (907-911) The record's ancestor ("a RUNNER-UP at 7 of 8 steps").

### b. EXACT LAWS

- D2.b90 E1 (683-690) Attainment theorem (R68) and record law. "[exact: proved both ways; eight steps m11..m37; two out-of-scan confirmations 118 = F(47) and 145 = F(53); F(59) = 161 computed on machine 23's period, ratio 5.3e11; 27,570 counterfactual machines, zero exceptions]".
- D2.b91 E2 (692-696) Exact record algorithm. "[exact: six steps -- 18, 25, 34, 43, 58, 88]".
- D2.b92 E3 (698-703) Word-indexed identity. "[exact: 6/6 steps; binding words (4), (6), (13), (8,15), (10), (10); transfers verbatim to every even d, 13/13, with tier_1 = F_2(M) exactly in every row]".
- D2.b93 E4 (705-710) General-gap merge law. "[exact: 14 of 14 configurations, identity exact, 0 soundness violations, 0 firing misses]".
- D2.b94 E5 (712-714) Degenerate gear (q' | e): "F(M+q') = F_2(M) exactly." "[exact: both degenerate cases]".
- D2.b95 E6 (716-719) "gcd(35,q') = 1, so the tooth condition is CRT-independent of the mod-35 carrier." "[exact: holds because q' > 7]".
- D2.b96 E7 (721-731) Phase-reduction record law. "[exact: {5..7} .. {5..29}, and 31/37 full lower periods, 41 at 36.9% partial with both headline answers still exact]"; "[kernel] at machine 17 at both ends" (`AnchorRecord17.record_max`, `surv_shift`, `phase_is_machine`, `F17_eq_18`).
- D2.b97 E8 (733-739) Nested next-opening formula. "[kernel]" (`AnchorChain.hop_zero/hop_iter/hop_one`); "[exact: equal to the walk at every column on full periods {5,7} .. {5..19}]".
- D2.b98 E9 (741-747) D_g = A_kill. "[exact: identity by argument; 7 for 7 by two vehicles built four rounds apart in different languages]".
- D2.b99 E10 (749-755) Word reduction R89. "[kernel] over an abstract opening enumeration" (`WordLegal.chain_iff_word`, `qstar_iff_word`, `jmax`, `akill`, "one named periodicity hypothesis"), "instantiated at m11/m13/m17"; "[exact: 16/16 against the recorded rows]".
- D2.b100 E11 (757-762) Same-tooth lemma R90. "[kernel]" (`WordLegal.same_tooth`, `same_tooth_window`, `literal_even_span`); "[exact: 38 realised legal words, 0 violations]".
- D2.b101 E12 (764-769) Middle-sum lemma (Theorem A). "[exact: proved from T1-T3]; measured Phi_J <= F_2 - b at every non-empty literal even-J cell, margins +5, +10, +9."
- D2.b102 E13 (771-777) Peel bound (Theorem D): "Q*_J <= Q*_{J-1} + min(g_L, g_R)". "[exact: proved, hypothesis-free; the flank consequence asserted at all 27,570 counterfactual machines]".
- D2.b103 E14 (779-786) The residual eps. "[exact: identity proved; decomposition asserted 30/30]; |eps| <= s_min [measured: 14/14 literal cells] and REFUTED at 10/16 padded cells; max |eps| = 4 along maximising chains over 12 cells against s_min running 4..14."
- D2.b104 E15 (788-794) The F_3 wall; "excess F_3 - (F_2 + s_min) is +1,+1,-3,-4,+1,0,+5,-7 at m11..m37." "[exact: script-verified and gated, f3_middles_r30.py]".
- D2.b105 E16 (796-804) Spectrum-plus-depth certificate. "[exact: proved; table verified at ten steps; certifies 8 of 9 steps whose spectrum is complete]".
- D2.b106 E17 (806-810) Deletion ladder. "[exact: proved (three lines, CRT); asserted at all 32 (M,j) pairs where both sides are known, one equality F_2(17) = 25 = F(19)]".
- D2.b107 E18 (812-819) Lap-phase transfer. "[exact: proved (CRT) + two-sided anchors, m31 ladder 68/85/90/91/90/88 reproduced entrywise; every witness CRT'd to the target machine and re-verified slot by slot]".
- D2.b108 E19 (821-829) Survivor identity / generator. "[exact: proved for every j; verified exactly at j = 2 at six steps ...]"; "[kernel] at 11->13" (`Gen11Sound.generator_sound`, "F_1..F_4(13) <= 11,16,23,26", `DepAudit.lean`).
- D2.b109 E20 (831-836) Kleene identity. "[exact: verified at m11..m29]; the certificate direction [kernel]; the identity itself is not kernel-checked."
- D2.b110 E21 (838-844) The potential. "[kernel] for the certificate direction" (`Potential.IsPotential`, `chain_le_potential`, `D_of_potential`, `merged_le_of_potential`, `Potential19`, `PotentialLadder`).
- D2.b111 E22 (846-854) Word-free criterion Q_j. "[exact: full period m11..m31; equality at 7 of 8 steps]"; "[kernel]" (`MergeLaw.newgap_le_max`, `D_of_qualmax`, `Spectrum.merged_le_of_qual_flat_all`), "instantiated at five hypothesis-free rungs plus two dictionary rungs."
- D2.b112 E23 (856-860) The crux at 29->31: "F_5 = 85 = F + 42 fails; Q_5 = 71 = F + 28 passes." "[exact: full period]".
- D2.b113 E24 (862-866) "Q_7(31) = 88 = F(37) exactly". "[exact: machine 31 full period, 3.343e10, 725 s; m41 from a 0.08% prefix]".
- D2.b114 E25 (868-872) The tier table. "[exact: full period]".
- D2.b115 E26 (874-882) k_win and par trading: "k_win <= 3 at all seven measured steps". "[measured/derived 7/7, independently confirmed]".
- D2.b116 E27 (884-890) "correlation(excess share, N3 per opening) = -0.03 over seven steps". "[measured: seven steps]".
- D2.b117 E28 (892-899) Bridge / flank identity. "[kernel]" (`Spectrum.merged_eq`, `merged_le_spectrum`, `merged_le_of_shallow`); "[exact: identity]".
- D2.b118 E29 (901-905) Span-resolved envelope. "[exact: 44 pairs]".
- D2.b119 E30 (907-916) Record shape and genealogy. "[exact: full-period censuses; every record column re-verified at its own machine]".
- D2.b120 E31 (918-924) Record gaps are isolated; "F_2 - F = 2,2,4,5,7,6,5 against q' - s_min = 5,7,9,11,13,15,19". "[exact: full period at seven machines; measured y = 17..29]".
- D2.b121 E32 (926-933) Ordinary at the bottom, made at the top. "[exact: full period {5..11} .. {5..23}]".
- D2.b122 E33 (935-937) Where the record first shows. "[exact: three machines]".
- D2.b123 E34 (939-942) "F(M+q') >= F_2(M) with no computation; the best one-kill run equals F_2 at every rung." "[exact: every rung {5}+7 .. {5..23}+29]".
- D2.b124 E35 (944-947) Chain skeleton at the maxima. "[exact: y = 17..29]".
- D2.b125 E36 (949-953) Interior gaps of the record chain are minimal-stride; "F' - F_2 = 1,0,0,2,0,3,4 against s_min = 2,4,4,6,6,8,10". "[exact: full period, eight rungs, with chain counts]".
- D2.b126 E37 (955-962) Increment law "F(M+q') - F_2(M) <= s_min(q')". "[kernel] at all six LITERAL steps, both halves, hypothesis-free" (`Increment.increment_law_literal_steps`, 1,749 jobs; sharpness `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`); "[measured: 11 of 12 corpus steps, failing at the padded 31->37 by +8; confirmed out of sample at 53->59]".
- D2.b127 E38 (964-967) Triple inequality; "Delta_3 = -3, 2, 0, 2, 4, 3, 2, 0". "[exact: the reduction proved; the table verified]".
- D2.b128 E39 (969-974) Delta_J bounded: "every literal cell lies in [-3,+4] at m11..m41". "[measured: 13 cells, exact per cell, three independent vehicles; NOT proved]".
- D2.b129 E40 (976-980) Palindrome dichotomy. "[measured: exhaustive per cell]".
- D2.b130 E41 (982-987) Composition migration. "[measured: four machines]".

### c. UNEXPLAINED REGULARITIES

- D2.c20 E31 (918-924) "neighbours of every record gap are small"; "NO explanation is on record for why a record-size gap of a CRT word has only small neighbours".
- D2.c21 E30 (907-911) "of 132 stretches attaining F_j at m19/m23/m29, ZERO are literal and ZERO are qualifying -- the shape is always two near-maximal flanks with the machine's smallest gaps interior; and the ancestor of a record is a RUNNER-UP at 7 of 8 steps (deficit 2-14), whose largest gap was itself merged one machine down at 7 of 8 (12 of 12 for F_J records)".
- D2.c22 E26 (874-882) "the merged maximum is nearly independent of depth"; "k_win <= 3 at all seven measured steps"; "winners get SHALLOWER as machines grow."
- D2.c23 E36 (950) "F' - F_2 = 1,0,0,2,0,3,4 against s_min = 2,4,4,6,6,8,10".
- D2.c24 E38 (965) "Delta_3 = -3, 2, 0, 2, 4, 3, 2, 0, bounded while s_min grows linearly."
- D2.c25 E39 (969-973) "every literal cell lies in [-3,+4] at m11..m41 and the excess shrinks with depth ... NOT proved".
- D2.c26 E40 (976-978) Maximisers: "a reversal PAIR and never a palindrome at J = 3, 4; unique and SELF-REVERSE at J = 5".
- D2.c27 E14 (783-786) "max |eps| = 4 along maximising chains over 12 cells against s_min running 4..14"; "eps = O(1) is a CANCELLATION, not a smallness (d = 27, g_out = 28 at m31)."
- D2.c28 E21 (840-841) Potential tail depths "4, 3, 5, 4 -- not growing."
- D2.c29 E16 (801-802) "every A_kill <= 3 step certifies (+10 to +24) and both failures ... plus the single +3 squeaker are A_kill >= 4 steps".
- D2.c30 E34 (940) "the best one-kill run equals F_2 at every rung."
- D2.c31 E33 (935-937) "right after 19^2 the periodic word already shows its record" (three machines).
- D2.c32 E32 (926-929) "the record is made at the top three or four layers ...; the top layer carries 1-3 survivors, ALL on that gear's teeth".
- D2.c33 E12 (768-769) "measured Phi_J <= F_2 - b at every non-empty literal even-J cell, margins +5, +10, +9."
- D2.c34 E27 (884-889) "zero long-chain fuel still yields substantial excess (23->29: N3 = 0, share 0.44) and huge fuel yields small excess (29->31: N3 = 13000, N4 = 4, share 0.20)."

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D2.e65 E1 (689-690) "Q*_max EQUALS F(M+q'), so the criterion is not a relaxation -- there is no slack in it to exploit".
- D2.e66 E7 (729-731) "the reduction is CONCEPTUAL, not economic, in a slot-walk kernel encoding (1.01x); the two ends are verified, not derived one from the other."
- D2.e67 E8 (738-739) "prod(1 + D_g) terms ... exponential in layers, no cross-layer cancellation found".
- D2.e68 E10 (754-755) "it moves the open question, it does not close it."
- D2.e69 E13 (777) "does NOT reach J >= 4 -- short by exactly F_2 - a (R55's 2F wall)."
- D2.e70 E14 (783-786) "|eps| <= s_min ... REFUTED at 10/16 padded cells"; "the six failures all carry the padded letter q'; unproved in every direction". Class (i).
- D2.e71 E15 (793-794) "a residue event with base rate 3/q', so it WILL recur -- arithmetic luck per step, not a law". Class: closed as a rate (nearest (iv)).
- D2.e72 E16 (801-804) "both failures (29->31 by -11, 47->53 by -6) ...; and it is circular below m59". Class (i).
- D2.e73 E17 (810) "LOGICALLY CIRCULAR as an induction step, and its slack thins to 0 at 41->43."
- D2.e74 E20 (835-836) "it names NO truncation depth".
- D2.e75 E22 (852-854) "the ALL-DEPTHS form FAILS from 43->47 on (152 > 150; 177 > 171) with exhibited witnesses". Class (i).
- D2.e76 E25 (872) "a threshold, not a density."
- D2.e77 E26 (881-882) "at 29->31 the k=3 and k=4 chains TIE at 55 while k=2 wins at 58 -- fuel exists and LOSES by 3".
- D2.e78 E27 (884-889) Fuel population as the driver of excess: correlation "-0.03 over seven steps". Class (i).
- D2.e79 E28 (896-899) "The length-only ceiling is ATTAINED (machine 19, word (10,), k = 137,328, flanks (21,4): 21+10+4 = 35 = F_3(19)), so no better length-only bound exists." Class (i).
- D2.e80 E30 (911-916) ""records do not recruit records" is FALSE in the spectrum sense (1 of 8) and TRUE in the depth sense (7 of 8)"; "ancestor RANK by span is 8-219, so F(M+q') cannot be computed from M's top-k runs". Class (i).
- D2.e81 E31 (923-924) "isolation does NOT explain F_2."
- D2.e82 E32 (932-933) "a description of the alignment, not a criterion for it; the top-layer pattern does not repeat from rung to rung, only the shape does."
- D2.e83 E34 (941-942) "a floor; F' - F_2 is the whole content."
- D2.e84 E36 (953) "the delta-uniform form fails at small delta."
- D2.e85 E37 (958-962) Increment law: "failing at the padded 31->37 by +8"; "the INDUCTION STEP is not [a kernel fact], and the LP vehicle cannot supply it; violated by 13-22% of the counterfactual family". Class (i).
- D2.e86 E40 (980) "at even J the mirror lever has nothing to bite on."
- D2.e87 E41 (985-986) "why the isolation law does not control deep runs -- the deep extremal runs never contain the record gap at all."

### f. LOOSE ENDS

- D2.f19 E3 (703) "FS_max is the sole open input."
- D2.f20 E9 (747) "D_g bounded is OPEN."
- D2.f21 E14 (785-786) "unproved in every direction".
- D2.f22 E15 (794) "Phi(12,37) = 39 and Phi(37) = 48 each rest on ONE occurrence."
- D2.f23 E20 (834-836) "the identity itself is not kernel-checked"; "the open part is a closed form for h valid at every machine."
- D2.f24 E21 (844) "the CONVERSE is not formalised; a potential valid at every machine at once is not known."
- D2.f25 E22/E28/E29 (853-854, 896-897, 904-905) Each "needs an UPPER bound" (on Q_j, on F_j, on the envelope) "which prefixes cannot give".
- D2.f26 E31 (923-924) "NO explanation is on record for why a record-size gap of a CRT word has only small neighbours".
- D2.f27 E39 (972-974) "NOT proved"; "at m41 two cells are bounds, not values."
- D2.f28 E33/E41/E27 (937, 987, 890) Sample limits: "three machines"; "four machines"; "seven steps".
- D2.f29 E37 (960-961) "the base cases are kernel facts, the INDUCTION STEP is not".
- D2.f30 E8 (738-739) "no cross-layer cancellation found".

### g. CONSTRUCTION ARGUMENTS

- D2.g49 E1 (683-684) "a legal middle-gap word implies x_J - x_0 <= F(M+q'); with the converse, max(F_2, max_J Q*_J) = F(M+q') exactly." Stops at 689-690: "there is no slack in it to exploit".
- D2.g50 E2 (692-694) "residues drop out entirely because every site fires once per new period". Stops at 696: "costs a scan of the old machine's full period."
- D2.g51 E5 (712-713) "it has ONE tooth, the frame letter set collapses to 3q', chains become plain APs, and F(M+q') = F_2(M) exactly."
- D2.g52 E6 (716-717) "gcd(35,q') = 1, so the tooth condition is CRT-independent of the mod-35 carrier."
- D2.g53 E8 (733-734) The nested formula. Stops at 738-739.
- D2.g54 E10 (749-750) "Q*_J > -inf iff L(M) >= J-2". Stops at 754-755.
- D2.g55 E11 (757-759) "the middle span is 0 mod q' exactly when the number of non-padded middles is even". Stops at 761-762: "a padded middle breaks the parity bookkeeping."
- D2.g56 E12 (764-766) "middle sum >= k q' (J even) or >= k q' + a (J odd), hence Phi_J <= F_2 + s_min - m_min(J)". Stops at 769: "literal middles only."
- D2.g57 E13 (771-773) "Q*_J <= Q*_{J-1} + min(g_L, g_R)". Stops at 777: "short by exactly F_2 - a (R55's 2F wall)."
- D2.g58 E14 (779-782) ""Delta_J = O(1)" is exactly "eps is O(1) per letter AND L is bounded"". Stops at 785-786.
- D2.g59 E16 (796-797) Spectrum-plus-depth. Stops at 801-804.
- D2.g60 E17 (806) Deletion ladder. Stops at 810.
- D2.g61 E18 (812-813) Lap-phase transfer. Stops at 818-819.
- D2.g62 E19 (821-823) "between two aligned runs there is exactly ONE surviving opening." Stops at 828-829.
- D2.g63 E20 (831-832) "K nilpotent of index k_max". Stops at 835-836.
- D2.g64 E21 (838-839) "the budget inequality holds IFF a potential h exists". Stops at 844.
- D2.g65 E28 (892-893) The bridge identity. Stops at 896-899.
- D2.g66 E34 (939) "F(M+q') >= F_2(M) with no computation".

## D2 stretch 6: lines 988-1196 ("### F. How deep an alignment can go: the caps")

### a. OBJECTS

- D2.a66 F1 (990-992) Spectrum bound: "L(M) <= 2T+1 (SIMPLE), <= 2T+1-p (letter-aware), <= max(2T, 2 floor((G-2-a_min)/q') + 1) (PARITY), T = floor((G-2)/q'), G = F(M+q')".
- D2.a67 F2 (1000-1002) PSORD and S: "PSORD = 1 on 24 classes, 2 on 4, 3 on 14, never 4, 5 on {37,53,83,127,157,173}; S = {PSORD <= 2} has 28 of 48 classes."
- D2.a68 F4 (1018-1020) Literal cap: "a literal chain has at most 6 members at every gear forever; the cap is a function of q' mod 210 -- 2 on 24 classes, 3 on 4, 4 on 14, 6 on {37,53,83,127,157,173}, never 5."
- D2.a69 F5 (1028-1030) Polignac cap: "the literal cap depends only on gcd(e,105)".
- D2.a70 F6/F7 (1036-1037, 1042-1043) "A literal chain is an interleaved two-phase walk of period 70 mod 35"; "the walk's state space (position mod 105, parity) is a SINGLE cycle of length 210".
- D2.a71 F8 (1049-1050, 1056-1057) A_relax: "A_relax tests ONE candidate cycle, while A_m is nilpotent only when every legal cycle is broken".
- D2.a72 F10 (1065-1067) Alternation ceiling: "ceil(M -> q') = min{k : FREE_q(X(A_k)) = {} for some q <= y} - 1".
- D2.a73 F11 (1074-1075) CORRCAP: "the longest T3-legal word with values <= F whose prefix-sum walk stays in E mod 35".
- D2.a74 F12 (1083-1084) EXPCAP and the sub-machine lemma: "a word of length m survives phase saturation at M iff it survives at {g in M : g <= 2m+2}".
- D2.a75 F13 (1090-1091) Cover-half order: "N(M) ... the smallest m at which A_m is acyclic; max(2, A_relax) <= N <= A_res".
- D2.a76 F14 (1098-1099) Tail run: "T the longest run of consecutive gaps >= 2u'".
- D2.a77 F17 (1116-1118) Fixed-depth counters S^(2)_m, S^(4)_m, S_m and "min E_0/N".
- D2.a78 F18 (1125-1126) Killer profile: "cover-only (y* = 0) or a corridor kill (y* = 7 for the pure alternations, y* = 5 from m37 on)".
- D2.a79 F19/F20 (1135-1136, 1144-1145) The independent-letter model and "the exact null for L".
- D2.a80 F22 (1159-1160) Boundary grammar: "a machine-independent superset of 3,798 half-shapes".
- D2.a81 F24 (1174-1176) Side-word admissibility: "admissible iff some phase makes every prime side avoid every small-gear tooth".
- D2.a82 F26 (1190-1191) "REVERSE-COMPLEMENT is the machine symmetry" on side-words.

### b. EXACT LAWS

- D2.b131 F1 (990-998) Spectrum bound on L. "[exact: PROVED, unconditional given R68 and T3; 12 corpus machines (173 gates) and 165,584 counterfactual machines, zero violations]".
- D2.b132 F2 (1000-1009) Bare-word uniform cap. "[kernel]" (`BareAlt.bareAlt_inadmissible_iff`, `no_gapWord`, `no_bare_run`, `S_card = 28`, `psord_le_five`, `psord_ne_four`, `inadmissible_iff_capC`), "instantiated at m23/m37/m41/m43, three independent vehicles agreeing element for element".
- D2.b133 F3 (1011-1016) "L = max(L_bare, L_pad)". "[exact: theorem]; [measured: L_pad = 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53]; L_pad(53) = 3 is DERIVED."
- D2.b134 F4 (1018-1026) Literal cap theorem. "[kernel] both ways" (`LiteralCap.no_run_seven`, `s_eq`, `literal_chain_le_six`, `cap_six_classes_sharp`; `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `no_cap_five`, `cap_spectrum_counts`); "verified against every prime <= 5000, 0 mismatches."
- D2.b135 F5 (1028-1033) Polignac cap: "12 is the absolute ceiling over all Polignac configurations, for every gear, forever." "[kernel] (all eight cap_gcd_* and capOf_le_twelve depend on NO axioms at all; each cap checked sharp)."
- D2.b136 F6 (1035-1040) mod-105 = mod-210. "[exact: exhaustive over every prime q' <= 1200 coprime to 105; class invariance per d over ~300 primes each]".
- D2.b137 F7 (1042-1047) Single-cycle reduction. "[exact: single-walk max run = all-starts max run, zero mismatches over all 8 gap classes x 48 classes]"; "the enabling lemma exists_mul_mod_eq is [kernel]."
- D2.b138 F8 (1049-1057) "A_relax(M) <= 5 for every machine with y >= 7, and <= 4 unless q' = 37,53,83,127,157,173 (mod 210)". "[kernel]" (`AlternationOrder.ps_min_le_five`, `ps_min_five_iff`, `ps_min_four_iff`, `ps_min_counts 24/16/2/6`, `ps_max_eq_capC`); "[exact: all 48 classes, cross-checked by a direct sweep of every prime q' < 20000 with all gears to 100; adding gears 11 and 13 refutes nothing further, 60/60 and 720/720]".
- D2.b139 F9 (1059-1063) psMax = capC, distribution "{2:24, 3:4, 4:14, 6:6}". "[kernel]" (`AlternationOrder.ps_max_eq_capC`).
- D2.b140 F10 (1065-1072) Alternation ceiling: "ceilings 6, 2, 2, 2, 5, 3, 3, 4 at 31->37 .. 61->67 against measured A_kill = 4, 3, 3, 3, 5, 4." "[exact: script-verified, gated; A_kill(47->53) = 5 sat EXACTLY at its ceiling]".
- D2.b141 F11 (1074-1081) CORRCAP "4, 2, 3, 5, 25, 25, 11, 5 at 19->23 .. 47->53, and INFINITE from 53->59 on". "[exact: an explicit automaton on the 35 x 3 corridor states with cycle detection; R75's row reproduced 9/9 by two lanes]".
- D2.b142 F12 (1083-1088) EXPCAP row "1,1,1,4,2,3,5,18,13,10,5,21 at m11..m53". "[exact: proved; asserted at every (M,m) cell m11..m53]".
- D2.b143 F13 (1090-1096) "measured N = 2,2,2,3,2,3,4,3,3 at m11..m41". "[exact: decided by CRT at m11..m41, research/cover_order.py, reproducing R75's hand-computed row by a different vehicle]".
- D2.b144 F14 (1098-1102) Tail-run cap; "T = 3, 2, 4, 3, 4, 5 across 11->13 .. 29->31." "[exact: theorem, one line]".
- D2.b145 F15 (1104-1108) Span law "span >= floor((k-1)/2) q". "[exact: proved]".
- D2.b146 F16 (1110-1114) Literal span law. "[exact: verified, route_transfer_audit.py]".
- D2.b147 F17 (1116-1123) Fixed-depth counters: "S^(2)_m = S^(4)_m = S_m at all 21 measured cells (m19..m37)". "[exact: proved for fixed-depth truncations given the measured EXPCAP growth]; "no counter of any kind" is labelled JUDGMENT, NOT RESULT."
- D2.b148 F18 (1125-1133) Killer profile. "[measured: exact CRT decisions at m19..m41, 0 realised and 0 undecided at the full machine; cover-only verdicts at m19/m23 re-derived by a direct period scan]".
- D2.b149 F19 (1135-1142) "L is a density statistic; its last unit is not." "[measured: exact censuses, exact CRT decisions, one model used as an instrument]".
- D2.b150 F20 (1144-1150) The exact null for L. "[exact: two independent routes agreeing to three decimals; m41..m47 rows labelled PROXY]".
- D2.b151 F21 (1152-1157) "exactly 2 candidates per k". "[exact]".
- D2.b152 F22 (1159-1164) Boundary grammar: "cross-machine full-shape recurrence is ZERO (0/24, 0/20, 0/102, 0/30, 0/22)". "[exact: superset; negative on stabilisation]".
- D2.b153 F23 (1166-1172) k = 4 fuel-site census: "exactly 4 sites with word (10,21,10) ... and ZERO sites for the grammar's other permitted word (21,10,21)"; "At 31->37 there are 216 k=4 sites in BOTH orientations." "[exact: machine 29 and machine 31 full periods]".
- D2.b154 F24 (1174-1181) Finite word language (gears <= 13): "all 2^L words admissible through L = 4, first exclusions at L = 5 ..., plateau by L = 18, EMPTY FROM L = 33 ON". "[exact: gears <= 13]".
- D2.b155 F25 (1183-1188) Word recurrence. "[measured: y = 3163, 10007; all 757 observed words admissible, zero failures]".
- D2.b156 F26 (1190-1195) Mirror and parity laws on words. "[exact: parity proved; the distribution measured]".

### c. UNEXPLAINED REGULARITIES

- D2.c35 F4 / F2 (1019-1020, 1001) The literal cap is "never 5"; PSORD is "never 4" (kernel `no_cap_five`, `psord_ne_four`). No mechanism given.
- D2.c36 F10 (1070-1072) "at every step whose ceiling is 2 or 3 the answer is ceiling + 1 and the lifting word is PADDED -- four steps, recorded as a pattern, not a law."
- D2.c37 F18 (1127-1128) "no extension at any machine was attributed to the open constraint of a gear above 7; the profile is bimodal and empty in the middle."
- D2.c38 F19 (1135-1141) The independent-letter model "predicts the longest legal run to within one unit at every scanned machine", "while the COUNT of legal runs collapses at the top (4 vs 279 at m29; ...)"; "the free screens are exactly ONE LENGTH too generous at 7 of 8 next-prime cells."
- D2.c39 F22 (1161-1162) "cross-machine full-shape recurrence is ZERO ...; observed halves are 3.2% of admissible and essentially disjoint per machine."
- D2.c40 F23 (1168-1169) "ZERO sites for the grammar's other permitted word (21,10,21). The grammar allowed two words; arithmetic selection realises one."
- D2.c41 F24 (1177-1179) "plateau by L = 18, EMPTY FROM L = 33 ON, matching the B-gap horizon computed independently."
- D2.c42 F20 (1149-1150) "at m19 it moves only 3% of the way, so the dependence there is beyond lag 1."
- D2.c43 F17 (1116-1117) "S^(2)_m = S^(4)_m = S_m at all 21 measured cells".
- D2.c44 F8 (1050-1051) "the six exceptional classes are exactly the litcap-6 classes."

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D2.e88 F1 (996-998) "L is O(F/q'), not O(1); it closes the chain only under 8F <= q'^2 - (eps+12)q' + 16, true at 8 of 13 corpus steps, and that closure is conditional on the open padded case".
- D2.e89 F2 (1007-1009) "bounds L_bare, NOT L -- at m37/m41/m43 PSORD = 1 while L = 2, at m53 PSORD = 2 while L = 3". Class (i).
- D2.e90 F4 (1024-1026) "LITERAL chains only (padded runs escape it; "killed runs are bounded by 6" is FALSE); NOT a density fact (over all 1,225 (t,s) pairs mod 35 the spectrum reaches 140); and it never predicts realised arity."
- D2.e91 F7 (1047) "not used in the end (restricting starts to the exposed set was cheaper); kept as a reusable piece."
- D2.e92 F8 (1056-1057) "it caps a PROXY ...; N(37) = 3 > A_relax(37) = 2 and N(41) = 3 > 2." Class (i).
- D2.e93 F11 (1076-1078) "since F/q' grows without bound, no fixed set of small gears can ever cap the order again." Class (i) for 53->59 (INFINITE by the automaton); the "ever" rests on "F/q' grows without bound".
- D2.e94 F12 (1087-1088) "EXPCAP - L is NOT bounded (16, 11, 8, 18 at m37/m41/m43/m53)." Class (i).
- D2.e95 F15 (1107-1108) "it bounds k only when F_k(M) < q/2 -- "gap structure alone cannot bound k"."
- D2.e96 F17 (1116-1121) "Fixed-depth counters cannot bound L ... [exact: proved for fixed-depth truncations given the measured EXPCAP growth]; "no counter of any kind" is labelled JUDGMENT, NOT RESULT." Class (iv) for the general statement, (ii)/(i) for fixed-depth truncations.
- D2.e97 F21 (1156-1157) "the interior grammar is finite iff k_max is bounded, and k_max grows."
- D2.e98 F22 (1162-1164) "a finite a-priori SUPERSET yes, an a-priori list of OCCURRING shapes no." Class (i): recurrence 0/24, 0/20, 0/102, 0/30, 0/22.
- D2.e99 F14 (1101-1102) "loose (realised k_max 2,2,3,2,4) because chains also need residue alignment."

### f. LOOSE ENDS

- D2.f31 F3 (1015-1016) "nothing on record bounds L_pad".
- D2.f32 F10 (1071-1072) The "ceiling + 1 ... PADDED" pattern: "four steps, recorded as a pattern, not a law."
- D2.f33 F13 (1096) "the vehicle stops at m43; whether N is bounded is open."
- D2.f34 F18 (1132-1133) "m43/m47 not delivered; 2 at m37 and 10 at m41 refuted but unattributed."
- D2.f35 F19 (1142) "the next prime is usually but not always the maximising gear."
- D2.f36 F20 (1148-1150) "m41..m47 rows labelled PROXY"; dependence "beyond lag 1" at m19.
- D2.f37 F23 (1172) "N5 = 0 everywhere scanned."
- D2.f38 F24/F25 (1181, 1188) "gears <= 13."
- D2.f39 F17 (1121) ""no counter of any kind" is labelled JUDGMENT, NOT RESULT."

### g. CONSTRUCTION ARGUMENTS

- D2.g67 F4 (1018-1020) "a literal chain has at most 6 members at every gear forever". Stops at 1024-1025: "padded runs escape it".
- D2.g68 F5 (1028-1030) "12 is the absolute ceiling over all Polignac configurations, for every gear, forever." Stops at 1032-1033: "gears 3, 5, 7 only; gear 3 FILTERS the candidate list rather than breaking runs."
- D2.g69 F7 (1042-1043) "the walk's state space ... is a SINGLE cycle of length 210, so one walk of 260 steps from one start sees every state."
- D2.g70 F11 (1076-1081) "since F/q' grows without bound, no fixed set of small gears can ever cap the order again"; "the bare alphabet stays two letters forever, which is why PSORD <= 5 is uniform."
- D2.g71 F12 (1083-1084) The sub-machine lemma. Stops at 1087-1088.
- D2.g72 F13 (1092-1093) "the cycles that push N above A_relax are PADDED 2-cycles that die at order 3 because T3-transparency is not T3-legality once the run sees two literal letters." Stops at 1096.
- D2.g73 F14 (1098-1099) "a k-chain's k-1 interior gaps are consecutive gaps of M all >= 2u', so k_max <= T(M, 2u') + 1". Stops at 1101-1102.
- D2.g74 F15 (1104-1105) "same-residue openings are >= q apart and alternating distance pairs sum to >= q, so a run of k openings has span >= floor((k-1)/2) q." Stops at 1107-1108.
- D2.g75 F16 (1110-1112) "the two primitive literal letters sum to the frame period, so k letters span ceil(k/2) periods".
- D2.g76 F21 (1152-1154) "a merge word with k interior kills is side-alternating with spacing alternating sigma, q - sigma, so there are exactly 2 candidates per k". Stops at 1156-1157.
- D2.g77 F24 (1174-1176) "each position forbids exactly one residue per gear and the per-gear allowed sets combine freely by CRT."
- D2.g78 F26 (1192-1193) "an odd-length word cannot equal its own reverse-complement, so odd-length saturated runs are NEVER self-mirror".

## D2 stretch 7: lines 1197-1261 ("### G. The mirror: the one exact symmetry")

### a. OBJECTS

- D2.a83 G1 (1199-1200) The involution: "the opening set is exactly closed under k -> -k; k = 0 is its only fixed column; on indices o_t -> o_{N-t}."
- D2.a84 G2 (1205-1207) Sign multiplications: "the affine maps preserving the opening set are the 2^m sign multiplications ...; #fix(sigma_S) = N / prod_{q in S}(q-2)."
- D2.a85 G4 (1221-1223) The self-mirror run: "exactly one self-mirror run per depth, at t_j = -j/2 (mod N), span 2 o_i (j even) or P - 2 o_{M-i} (j odd)"; g_j*.
- D2.a86 G6 (1236-1237) Mirror in transfer coordinates: "k' = (P - k - s) mod P with reversed interior offsets and flanks, residues r -> (P - r) mod q''".
- D2.a87 G7 (1243-1245) Palindrome fixed point: "#occ(w) is odd iff w occurs at k_w = -s/2 (mod P)."

### b. EXACT LAWS

- D2.b157 G1 (1199-1203) "[kernel]" (`Mirror.mirror_gear`), "instantiated at m11 and m29."
- D2.b158 G2 (1205-1211) The full symmetry group is Z/2. "[exact: proved + brute-forced over all 92,400 affine maps at m11 and all 2P rotations and reflections at m11/m13]".
- D2.b159 G3 (1213-1219) "W_1(g) is even for every g >= 2; only the count of gaps of size 1 is odd; record gaps come in mirror pairs summing to P - F." "[exact: proved + measured; record multiplicities 12,20,20,4,2,4,[2],[4] at m13..m41, all even]"; kernel halves `Mirror.even_card_involution`, `window_count_even`, `none_of_at_most_one`, "instantiated at m11."
- D2.b160 G4 (1221-1226) Self-mirror stretch located; "g_j* = j (mod 2)"; "at depth 2 it is 2 d_0." "[exact: proved; verified against the exact full-period W_j censuses at m11..m29 for every j <= 12]".
- D2.b161 G5 (1228-1234) "The self-mirror stretch is never word-legal at depth >= 3." "[exact: proved; gated at m11..m23, J = 2..7, 185 assertions]".
- D2.b162 G6 (1236-1241) "k + k' + s = P". "[exact: proved + all 24 exact record stretches on file (150 gates); the two F_2(59) maximisers an exact mirror pair including flanks, kernel-checked as CrtSlots.mirror_59]".
- D2.b163 G7 (1243-1248) "#occ(w) = #occ(reverse w) exactly". "[exact: proved; gated on the exact 4-tuple dictionaries at m23/29/31/37 and on two CRT transfer supersets]".
- D2.b164 G8 (1250-1254) "F_2 >= 2 d_0." "[exact: theorem + closed form; gated at 15,217 counterfactual machines]".
- D2.b165 G9 (1256-1261) Mirror closure of record stretches. "[exact: full periods to y=23; streamed 1.078e9 for y=29]".

### c. UNEXPLAINED REGULARITIES

- D2.c45 G8 (1253-1254) "on the counterfactual family the ONLY depth-2 failure in 14,616 exhaustively enumerated machines is exactly this stretch (d_0 = 25 against F = 26)."
- D2.c46 G7 (1245-1246) "the audit found 46% of 27,946 s had been spent deciding the SECOND member of a reverse pair" (a process observation recorded in the entry).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D2.e100 G1 (1202-1203) "Z/2 and nothing more."
- D2.e101 G2 (1208-1211) "the ceiling on any parity lever -- exactly one unit, a factor of two, never four"; "a finer parity must come from something that is NOT a symmetry of the opening set." Class (ii): "proved + brute-forced".
- D2.e102 G3 / G5 (1219, 1234) "worth exactly one unit"; "buys ONE UNIT, never four."
- D2.e103 G6 (1241) "no inequality on Q*_J or F_J."
- D2.e104 G7 (1248) "word reversal is the SAME involution, not a second one."
- D2.e105 G9 (1260-1261) "mirror pairing of SITES does not imply mirror pairing of realised chains -- the machine-29 mirror does not commute with gear 31's teeth."

### f. LOOSE ENDS

- D2.f40 G4 (1225-1226) "the LEVER is kernel-checked over an abstract index involution; the INSTANTIATION exists only at m11."
- D2.f41 G2 (1210-1211) "a finer parity must come from something that is NOT a symmetry of the opening set." Nothing in the section names such a thing.

### g. CONSTRUCTION ARGUMENTS

- D2.g79 G2 (1205-1207) "only c = +-1 mod P preserving adjacency; dropping affineness, only the identity and the mirror survive". Stops at 1210-1211.
- D2.g80 G3 (1213-1216) "a counting argument that caps a configuration at ONE proves there are NONE." Stops at 1219: "worth exactly one unit."
- D2.g81 G5 (1228-1232) "odd J -- the central middle is the antipodal gap, length 1, and 1 is legal only if 3 = +-1 mod q'; even J >= 4 -- the two central middles are both d_0, forbidden by T3 and by 0 < d_0 < q'". Stops at 1234.
- D2.g82 G6 (1238-1239) "a search that has found one maximiser is provably incomplete."
- D2.g83 G8 (1250) "the two gaps around column 0 are (d_0,d_0)."
- D2.g84 G9 (1260-1261) "the machine-29 mirror does not commute with gear 31's teeth."

## D2 stretch 8: lines 1262-1609 ("### H. Counting identities, histograms and addresses")

### a. OBJECTS

- D2.a88 H1 (1264-1265) Depth-sum: "sum_{j >= 1} W_j(g) = prod_q c_q(g) = N2(g) -- every ordered pair of openings at lag g is the endpoint pair of exactly one run."
- D2.a89 H2 (1274-1278) The local factor: "c_q(g) = q-2 if q | g; q-3 if g = +-2u_q mod q (the literal-link lag); q-4 otherwise"; "c_q(g) = q - nu_q({0,2,6g,6g+2})".
- D2.a90 H4 (1297-1299) Paired Holt recursion: "n_g(M+q') = sum over words w with sum(w) = g of coef(w) n_w(M), coef(w) position-free".
- D2.a91 H5 (1307-1309) Interior disjunction: "density(gap exactly g) = sum_{T subset interior} (-1)^{|T|} D({0,g} u T), D(S) = prod_q c_q(S)/q".
- D2.a92 H6 (1317-1320) Renewal ladder: "for ANY subset Y of the interior offsets, #{k mod P : X open, Y blocked} = sum_{T subset Y} (-1)^{|T|} prod_q c_q(X u T)".
- D2.a93 H7 (1326-1332) Multi-lag exposure bound and "THE RENEWAL FACTOR" (the dropped "no opening strictly between" condition).
- D2.a94 H9 (1345-1347) Suppression: "suppression(j) = F_j - qualmax_j ~ lambda (j-2) ln(1/p_1)".
- D2.a95 H11 (1363-1365) The three lemmas: "Wall V clustering (F_2 - F = O(q')) implies SPECTRUM FLATNESS implies the budget inequality".
- D2.a96 H13 (1376-1377) Flank order statistic: "maxflank(w) ~ 2.05 ln(occ(w)) ... FS_max(w) ~ 2.77 ln(occ(w))".
- D2.a97 H16 (1403-1405) Counted word census occ(w).
- D2.a98 H17 (1412-1413) Holes: "gap values absent below the record".
- D2.a99 H19 (1431-1435) Corridor resonance: "large gaps recur at fixed column distances -- multiples of 35".
- D2.a100 H20 (1441-1442) Pinning law (LAW A): "the neighbourhood word of a near-top gap pins its address mod 385 to <= 4 offsets".
- D2.a101 H25 (1480-1484) Odometer order: "sorting openings by CRT phase vector (lex), the adjacent differences take EXACTLY 2n distinct values at n gears"; "an explicit bijection Phi: [0,N) -> O (a generalised van der Corput point set)".
- D2.a102 H26 (1489-1491) COV-SAT / COV-COUNT: "the per-period occurrence count of an alignment is the number of models of the CNF projected to phase variables; count 0 is one UNSAT."
- D2.a103 H27 (1501-1503) Inflation onset: "onset(M -> q') = min span of [(D_4(q'') \ D_4(q')) INTERSECT the transfer's own emissions]".
- D2.a104 H28 (1511) Delta-profile: "delta_q(e) = min(e mod q, q - e mod q)".
- D2.a105 H36 (1572-1576) `three_gear_master`: "distinct + 12 pair side classes = 6 single side classes + 8 triple side classes".
- D2.a106 H39 (1594-1595) "the stride from any open column is the MEX of the union of the gears' tooth schedules".
- D2.a107 H40 (1602-1604) Blocked-stretch anatomy: "maximal stretches are bracketed by coincidence hubs (entry and exit are TRIPLE kills, the mid-run column a deep hub ...)".

### b. EXACT LAWS

- D2.b166 H1 (1264-1272) Depth-sum identity. "[exact: proved, one line; integer-exact m11..m29 for g = 1..64]"; "[kernel] in both halves at m13" (`DepthSum.window_depth_unique`, `depth_partition`, `local_factor_{5,7,11,13}`, `depth_sum_at_13`, `depth_sum_hl_form`).
- D2.b167 H2 (1274-1285) Local factor. "[exact: proved; gears 5..31 at all lags, zero mismatches; 16,500 brute-force checks for the n-point form, gears 5..43, n = 1..5]"; "[kernel] at four gears."
- D2.b168 H3 (1287-1295) c_5 c_7 and missing stretch lengths. "[measured: full periods m19, m23, m29]".
- D2.b169 H4 (1297-1305) Paired Holt recursion. "[exact: four rungs including the full WORD-census level (6,714 words at 5005->85085; 10,489 at 85085->1616615); paper proof elementary]".
- D2.b170 H5 (1307-1315) Interior disjunction. "[exact: object; measured convergence against exact full-period counts at m19]".
- D2.b171 H6 (1317-1324) Renewal ladder. "[exact: proved (inclusion-exclusion + CRT) + every bound asserted >= the exact full-period census where one exists]".
- D2.b172 H7 (1326-1334) Multi-lag exposure bound. "[exact: rigorous inequality; measured SHORT by a factor 2-29]".
- D2.b173 H8 (1336-1343) Anti-correlation law: "a strong deficit at lag 1 (EXACT ZERO at m11..m17), a rebound above independence at lag 2, independence restored by lag 4-5". "[measured: joint gap-pair census, m11..m29]".
- D2.b174 H9 (1345-1354) Suppression law: "ALL 15 machine-depth pairs hold ... where RAW flatness fails at 5 of 15." "[measured/derived: r19; ...]".
- D2.b175 H10 (1356-1361) Shallow flatness. "[measured 6/6 and 7/7; neither half proven; m37/m41 are prefix lower bounds]".
- D2.b176 H11 (1363-1368) Ordering of the three lemmas. "[exact: implications; the middle one measured false]".
- D2.b177 H12 (1370-1374) Compatibility restriction is load-bearing. "[exact: from the measured spectra plus the fuel census]".
- D2.b178 H13 (1376-1383) Flank order-statistic law. "[measured: 12 word-steps]".
- D2.b179 H14 (1385-1394) Structural suppression: "every well-sampled compatible word sits BELOW the null at p = 0.0000 ... THE EXCEPTION: (10,21,10) at 29->31". "[measured: full period, 14-row table]"; "ONLY (i) IS A THEOREM."
- D2.b180 H15 (1396-1401) Target in occurrence form. "[measured/derived: r20; four tests]".
- D2.b181 H16 (1403-1410) Counted word census. "[exact: full period, gated five ways -- count = prod(q-2), weighted sum = P, max = F, max pair = F_2, every table mirror-symmetric]".
- D2.b182 H17 (1412-1420) Hole list; "five of six holes are filled by the very next gear, no hole is ever CREATED below the previous machine's F". "[exact: full period m11..m29, four transitions]".
- D2.b183 H18 (1422-1429) Residue law of the gap histogram. "[measured: full period, machines 11, 17, 23, 29, every entry moving monotonically and settling]".
- D2.b184 H19 (1431-1439) Corridor resonance. "[measured: full-period exact counts, five machines]"; closed form in `corridor-eigenvalue-closed-form.md`.
- D2.b185 H20 (1441-1448) Pinning law. "[exact: containment 0 fails in 206 words, machines 13-29, full periods; tightness 71-85%]".
- D2.b186 H21 (1450-1455) Address pinning of the record stretch. "[exact: per machine, y = 13..29, streamed 1,078,282,205 for y=29]".
- D2.b187 H22 (1457-1462) Minimum separation of record stretches. "[measured: full periods, gears <= 11..23]".
- D2.b188 H23 (1464-1470) Two maximal stretches are never adjacent. "[exact: machines 13, 17, 19, 23; the tier-A piece kernel-checked as Machine13.no_11_11_chain with no period scan]".
- D2.b189 H24 (1472-1478) Near-top gap grammar. "[measured: y = 13..29]".
- D2.b190 H25 (1480-1487) Two-n gap reordering. "[exact: PROVED; prior art recorded as KNOWN IN MECHANISM (Langevin's lex-successor theorem; Fried-Sos)]".
- D2.b191 H26 (1489-1499) Exact-count route; "RECORD MULTIPLICITY LADDER: the record gap occurs exactly 4, 2, 4, 2, 4 times per period at m23, m29, m31, m37, m41". "[exact: every model CRT'd to its column and machine-verified; ...]".
- D2.b192 H27 (1501-1509) Inflation-onset law. "[measured: refined form 31 of 31 across six output arities and two screens; simple form 16 of 25; causal version 8/8]".
- D2.b193 H28 (1511-1518) Delta-profile. "[exact: exhaustive; precision and recall 100% up to gears <= 13]".
- D2.b194 H29 (1520-1526) Extension versus compromise. "[exact: for the computed machines; persistence measured ...]".
- D2.b195 H30 (1528-1536) Paired-Jacobsthal values; "Twins are the easy end". "[exact: exhaustive to y = 17; y = 19 only a lower bound]".
- D2.b196 H31 (1538-1541) Density does not determine the record. "[exact: all 31 classes at gears <= 13]".
- D2.b197 H32 (1543-1548) Openings per period = the Hardy-Littlewood factor. "[exact: every prime q' <= 1200 coprime to 105, all 8 classes; independently reproduced in the kernel]".
- D2.b198 H33 (1550-1555) Slot-cap at gap 2d. "[kernel]" (`proofs/Polignac.lean`).
- D2.b199 H34 (1557-1561) Per-gap reduction `gapPairs_infinite_iff_survivor_in_window (d)`. "[kernel]".
- D2.b200 H35 (1563-1570) Placement, injectivity, counting primitives. "[kernel]" (`proofs/Placement.lean`, `proofs/Polignac.lean`).
- D2.b201 H36 (1572-1579) Side classes and the three-gear master identity. "[kernel]; verified first over 105 pairs, 210 ordered pairs, 60 two-sided triples, and 5 gear triples x 5 window lengths to t = 5005."
- D2.b202 H37 (1581-1584) Semiprime refinement. "[kernel]".
- D2.b203 H38 (1586-1592) One-kill lemma. "[exact]; [kernel] in R-form" (`Gear.R_prefix_le`).
- D2.b204 H39 (1594-1600) Mex of the tooth schedules. "[exact: verified to agree with the walk]".
- D2.b205 H40 (1602-1609) Anatomy of a blocked stretch. "[exact: machine {5..19}, full walk recorded]".

### c. UNEXPLAINED REGULARITIES

- D2.c47 H18 (1422-1429) "the richest classes are the letter values of the small gears"; "it is NOT the naive endpoint-survival count (v = 2 mod 5 at 1.70 beats v = 0 at 1.16) -- UNEXPLAINED; and it does NOT predict the holes."
- D2.c48 H17 (1413-1417) Holes "at the TOP of the spectrum (0.82F..0.98F) with one exception"; "five of six holes are filled by the very next gear, no hole is ever CREATED below the previous machine's F".
- D2.c49 H19 (1432-1435) "separation 70 exceeds separation 35 at every machine"; "the SAME classes rich at every machine (m17/m19: 10,12,17,18 in an exact four-way tie)".
- D2.c50 H20 (1442-1445) "gear 5 pinned to exactly one offset by every near-top word (206/206 across five machines) ...; the full mod-385 address is unique for 87% and <= 4 ALWAYS."
- D2.c51 H21 (1450-1453) "maximal gaps concentrate into 1-2 endpoint classes mod 35 ...; at y = 23 and 29 the maximal gap is UNIQUE up to mirror."
- D2.c52 H22 (1457-1459) "minimum separation 0.45-2.29% of the entire primorial period".
- D2.c53 H23 (1464-1465) "the class-level adjacency test returns EMPTY" at y = 13, 17, 19, 23.
- D2.c54 H26 (1493-1495) "the record gap occurs exactly 4, 2, 4, 2, 4 times per period at m23, m29, m31, m37, m41 -- O(1) per period while the period grows six orders of magnitude."
- D2.c55 H27 (1505-1509) Onset law "31 of 31"; "a near-constant factor (onset/Y_5 in a band of width 0.042), and the third factor is unexplained."
- D2.c56 H3 (1288-1290) "three of the four gap values absent below F across three machines carry the minimum" c_5 c_7 = 3.
- D2.c57 H8 (1337-1338) Lag-1 "EXACT ZERO at m11..m17", "a rebound above independence at lag 2".
- D2.c58 H9 (1347-1348) "ALL 15 machine-depth pairs hold (corrected values 4.7-15.1, bounded and non-growing)" with a fitted lambda.
- D2.c59 H10 (1357-1359) "F_4 - F ... ratios 0.57-0.88, flat at 0.79-0.88 for six of seven machines with no downward trend."
- D2.c60 H13 (1376-1378) "2.77 matching lambda = 2.73 fitted independently from the stretch-sum tail at m29."
- D2.c61 H14 (1385-1387) "every well-sampled compatible word sits BELOW the null at p = 0.0000, by a deficit that GROWS with the machine".
- D2.c62 H28 (1514-1516) "the rule is exactly "e is extremal iff (delta_3..delta_13) = (1,1,1,3,6)", satisfied by 16 of 7,507 differences, all 16 attaining F = 75."
- D2.c63 H30 (1529-1531) Conjecture-6 margin "non-monotone with a one-off dip at 13 (3.8% against 10.0, 28.6, 40.0, 29.4)."
- D2.c64 H40 (1605-1606) "18 of the 24 blocked columns die to EXACTLY ONE gear".

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- D2.e106 H1 (1270-1272) "PRIOR ART -- Holt, arXiv:2502.20470, Corollary 1 ...; the identity and derivation stand, the novelty label was wrong." Class (iii).
- D2.e107 H2 (1283-1285) "ENDPOINT arithmetic only -- endpoint exposure is a CONJUNCTION and factorises by CRT; the INTERIOR condition is a DISJUNCTION and does NOT. "That is why it stopped there.""
- D2.e108 H3 (1293-1295) "gap 24's absence is selection plus rarity, NOT a covering obstruction."
- D2.e109 H4 (1304-1305) "population dynamics, not extremes; the q' - 2j - 2 diagonal is a consequence of Holt's point count in his 2025 general dynamics." Class (iii).
- D2.e110 H5 (1314-1315) "depth needed grows like g/4 -- "Brun's problem in the machine's own language, quantified"." Class (iii).
- D2.e111 H7 (1330-1334) "measured SHORT by a factor 2-29"; "THE RENEWAL FACTOR, named as the entire remaining gap and not built."
- D2.e112 H10 (1360-1361) "subsumed by the suppression law at r19."
- D2.e113 H11 (1365-1367) "since the middle one is measured FALSE, the target "cannot be weakened further by dropping position information"." Class (i).
- D2.e114 H12 (1370-1374) "deep flatness gives F + 42 where only q' = 31 is allowed; the true increment is 15 ... it refutes deep spectrum flatness." Class (i).
- D2.e115 H13 (1381-1383) "fitted, not derived; it is a LITERAL-letter law ... inverting it at m31 gives occ(37;m31) in [2.5e3, 4.0e11], eight orders wide."
- D2.e116 H14 (1392-1394) "ONLY (i) IS A THEOREM"; "a derivation for the long words cannot come from the envelope or the ceiling -- "it has to come from RARITY"."
- D2.e117 H15 (1400-1401) "the prediction under-shoots the actual at two of four tests." Class (i).
- D2.e118 H20 (1447-1448) "the honest law is LOCAL, address = pin(word), NOT inherited".
- D2.e119 H22 (1461-1462) "measured only -- this IS the "Wall V" statement the route cannot prove." Class (iii) (the repo's own label).
- D2.e120 H24 (1477-1478) "the {1..5} flank alphabet was later SCOPED DOWN to a first-flank fact; the max flank part grows 7 -> 13 with y." Class (i).
- D2.e121 H25 (1485-1487) "prior art recorded as KNOWN IN MECHANISM (Langevin's lex-successor theorem; Fried-Sos)"; "CLOSED LINE -- over 60 admissible re-choices of the teeth the count stays 2n = 8 while F ranges over [10,18]." Class (i), with a class (iii) prior-art label.
- D2.e122 H31 (1538-1540) Density as determinant of the record: "two difference classes with the same mean gap can differ by more than 2x in their record." Class (i).
- D2.e123 H32 (1548) "openings counted, not located." Class (iv).
- D2.e124 H34 (1561) "an equivalence, not progress."
- D2.e125 H36 (1579) "three gears; n > 3 assessed and deliberately deferred." Class (v) with "deliberately" as the only reason.
- D2.e126 H38 (1590-1592) "summed over gears the capacity is abundant from y = 13 on (sum 2/q >= 1), so the cap alone never bounds the record." Class (iv).
- D2.e127 H39 (1599-1600) "per-position; gives the next opening but no bound on it."
- D2.e128 H40 (1608-1609) "one machine; hub-rate at the binding loci was later measured as generic."
- D2.e129 H30 (1535-1536) ""prove it for twins" is strictly the easy end of "prove it for every even difference"."

### f. LOOSE ENDS

- D2.f42 H1 (1272) "The kernel GLUE (index range vs residue range) is not built."
- D2.f43 H7 (1331-1332) "THE RENEWAL FACTOR, named as the entire remaining gap and not built."
- D2.f44 H6/H9 (1323-1324, 1351-1352) "the requirement it is checked against still carries a fitted constant lambda"; "lambda is fitted, p_1 measured, and the order-statistics step heuristic."
- D2.f45 H8 (1341) "no closed form".
- D2.f46 H16 (1410) "m41 is ~40x m37 and is not a one-round job."
- D2.f47 H17 (1420) "machine 37's prefix at 4.85% coverage is INCONCLUSIVE, not a hole."
- D2.f48 H18 (1428-1429) "UNEXPLAINED; and it does NOT predict the holes."
- D2.f49 H20 (1448) "the open piece is uniformity of the near-top word grammar."
- D2.f50 H23 (1469-1470) "the tier-C residual GROWS (4 at y=13 to 96 at y=23), so scale needs mod-5005; uniformity in y still open."
- D2.f51 H27 (1507-1509) "not proved; ... the third factor is unexplained."
- D2.f52 H29/H31 (1525-1526, 1541) "three or four machines"; "one machine."
- D2.f53 H30 (1535) "y = 19 only a lower bound".
- D2.f54 H36 (1579) "n > 3 assessed and deliberately deferred."
- D2.f55 H19 (1439) "the closed form has one modelling step (columns independent given their phases)."
- D2.f56 H10 (1359) "neither half proven".

### g. CONSTRUCTION ARGUMENTS

- D2.g85 H1 (1264-1265) "every ordered pair of openings at lag g is the endpoint pair of exactly one run."
- D2.g86 H2 (1274-1285) "the three cases of the autocorrelation are the three tooth-relationships." Stops at 1283-1285: "endpoint exposure is a CONJUNCTION and factorises by CRT; the INTERIOR condition is a DISJUNCTION and does NOT. "That is why it stopped there.""
- D2.g87 H4 (1299-1301) "Generic word survival is q' - 2(j+1) against Holt's one-class q' - j - 1: the paired system contracts twice as fast per unit of word length." Stops at 1304: "population dynamics, not extremes".
- D2.g88 H5 (1310-1312) "It prunes its own expansion: c_5(S) = 0 whenever the point set occupies 4 or more residues mod 5". Stops at 1314-1315.
- D2.g89 H6 (1317-1320) "every choice gives a VALID upper bound, and nesting gives a monotone ladder from the exposure bound to the exact count at cost 2^{|Y|}." Stops at 1323-1324.
- D2.g90 H7 (1326-1328) The exposure bound "dropping only the "no opening strictly between" condition". Stops at 1331-1332.
- D2.g91 H25 (1482-1484) "CRT-lex order IS the mixed-radix odometer and d_i = 2 at every gear because the teeth are never adjacent." Stops at 1486-1487: "CLOSED LINE".
- D2.g92 H26 (1489-1491) "a phase vector corresponds by CRT to exactly one column per period". Stops at 1498-1499: "abundant patterns ... stay out of enumeration reach".
- D2.g93 H28 (1511-1513) "the twin difference has delta_q = 1 for EVERY gear -- twins are the maximally clustered member of the family at every scale at once."
- D2.g94 H33 (1550-1553) "an odd prime blocking BOTH members of a gap-2d column forces q | d".
- D2.g95 H38 (1586) "gear q contributes at most 2(floor(L/q)+1) teeth to a stretch of L". Stops at 1590-1592.
- D2.g96 H39 (1594-1595) The MEX of the tooth schedules. Stops at 1599-1600: "no bound on it."

## D2 stretch 9: lines 1610-1937 ("### I. The window, the section and the walk"; the lane's range ends at 1937, at the last line of entry I42)

### a. OBJECTS

- D2.a108 I1 (1612-1613) The window identity: "the admissible pattern and the twins coincide exactly on (y, y^2]: survivors(y,K) = T(6K+1) - T(y)."
- D2.a109 I2 (1620-1622) Window and section: "the kernel's window (q/6, W], W = (q'^2-1)/6, is the opening stretch of the pattern of gears 7..q and includes every lower section."
- D2.a110 I5 (1646-1649) Tolerance: "alpha*(y) = [(y^2-y)/2 - 354]/[S(y) - 328]".
- D2.a111 I6 (1655-1658) The two missing lemmas: "TOP-GAP ANTI-CLUSTERING (F_2 - F = O(q)) and FUEL-MERGE CONTROL (excess = O(q))"; the wall "EXTREME-VALUE CONTROL OF SIEVE PATTERNS".
- D2.a112 I10 (1687-1693) Death rung: "the previous gear p enters only through p m with m prime in (p, q'^2/p)".
- D2.a113 I11 (1695-1697) Divisibility lattice: "blocked(p -> q') = union over s of s * open_{<s}((p^2/s, q'^2/s))".
- D2.a114 I13 (1711-1715) Provenance of a new opening.
- D2.a115 I14 (1718-1722) The Mertens tree of a blocked run.
- D2.a116 I16/I17 (1732-1733, 1739-1742) The walk from q^2 and the layered walk: "stepping by residue tests only from the column holding q^2".
- D2.a117 I19 (1751-1753) Whole anchor cycles: "a cycle is untouched by gear q iff j mod q avoids six residues".
- D2.a118 I20 (1759-1760) Onset lag L0(y): "the lag from the window's start to the first column with both members composite".
- D2.a119 I22 (1771-1773) Rule capacity: "a T <= y^2 where the candidate columns outnumber the maximum possible strikes".
- D2.a120 I23 (1778-1783) Joint umbrella and stack certificate: "inside a window a twin IS a column whose joint umbrella exists over the certifying set; each gear's distance to its next tooth is min((u_q - m) mod q, (-u_q - m) mod q)."
- D2.a121 I25 (1797-1799) Closed-form target: "minimise CRT(v) above a given bound subject to v_q not in {0, -2} for every gear q <= y."
- D2.a122 I26 (1805-1811) Forcing channels and the forcing budget.
- D2.a123 I31 (1844-1849) Phase floor and the hyperbolic block "where c = floor(6m/q) is constant".
- D2.a124 I32 (1854-1855) "Ehat(k) = prod_q ehat_q(k t_q mod q) with t_q = (P/q)^{-1} mod q".
- D2.a125 I33/I34 (1864-1866, 1871-1874) Absolute landmarks: "L* = 13 sits at columns 2452-2464 at every scale"; "the first L=14 at k = 46,133,660,494".
- D2.a126 I36/I37 (1884, 1890-1892) maxload(L); "load-extremal runs ... and length-extremal stretches ... are DIFFERENT families".
- D2.a127 I38 (1897-1899) persistence(L).
- D2.a128 I39 (1905-1908) Fresh blocks: "gear q's fresh blocks sit at qr with r running over the PRIMES in band/q".
- D2.a129 I40 (1914-1916) The gear-at-infinity frame.
- D2.a130 I41 (1923-1925) Reduction A in umbrella language.

### b. EXACT LAWS

- D2.b206 I1 (1612-1618) Window identity. "[exact: y = 11..1009]"; "[kernel]" (`BlockedSlots.survivor_iff_twin`, `twins_infinite_iff_survivor_in_window`, `Horizon.twin_of_no_prime_factor_lt`).
- D2.b207 I2 (1620-1627) Full-period figures at q = 7..23 (period, worst run, W, open in window, run entering the window). "[exact: full-period computation]".
- D2.b208 I3 (1629-1635) Worst stretches sit "deep in the period, in mirror pairs ..., never at the window; the run at q^2/6 is at most 0.663 of the section (worst at q = 137) to q = 5000." "[measured: to q = 5000; mirror pairing exact]".
- D2.b209 I4 (1637-1644) "F(q) < W(q) - q/6 forces an opening in the window"; "measured F/W = 0.25 flat from q = 5 to 53". "[measured: the ratio]; [exact: the implication]; the budget inequality holds at every computable rung through 59 (203 against 204 at 53->59)."
- D2.b210 I5 (1646-1653) Tolerance theorem. "[exact: conditional theorem; checked at every prime y in [53, 1e6], zero failures, worst ratio 0.6557 at y = 113; beyond 1e6 by Rosser-Schoenfeld]".
- D2.b211 I6 (1655-1662) The two lemmas "measured <= 1.24q and <= 1.62q at their separate maxima". "[exact: the tolerance arithmetic; the two lemmas measured, not proved]".
- D2.b212 I7 (1664-1667) "F_k(y) <= (y^2-y)/6 holds with a factor of 2.3 to 3". "[measured: every gear set to the corpus limit]".
- D2.b213 I8 (1669-1674) "the maximal blocked stretch tracks ~0.45-0.49 log^3(member)/6 columns". "[measured: y = 101..100003; 27.4M twins generated and verified]".
- D2.b214 I9 (1676-1685) "every one of 667 sections to q' = 5003 holds a twin; G_S/|S| is below 1 everywhere, max 0.684 at 29->31". "[measured: section_probe_r29.py, 8 of 9 gates; the failure S4 is a bookkeeping error]".
- D2.b215 I10 (1687-1693) "gears 5..p are exact in the section and q' does nothing in its own section". "[exact: forced]; [measured: 667 sections -- gear p is the death rung of at most 3 columns, and of NONE at 77% of sections with q' >= 500]".
- D2.b216 I11 (1695-1701) Divisibility lattice. "[measured: gated over 666 sections, per-gear bands contiguous]".
- D2.b217 I12 (1703-1709) Residue vectors uniform: "TV 0.0026 (mod 5), 0.0033 (mod 35), 0.0097 (mod 385)". "[measured: 667 sections, 8/10 gates]".
- D2.b218 I13 (1711-1716) Provenance. "[measured: 130,664 new twins over 667 sections]".
- D2.b219 I14 (1718-1724) Mertens tree. "[measured: 667 sections, exploratory, not pre-registered]".
- D2.b220 I15 (1726-1730) "every section to q = 5000 holds a twin". "[exact: to q = 5000, section_trend.py]".
- D2.b221 I16 (1732-1737) Walk from q^2. "[exact: slot_walk.py, all landings verified twins]".
- D2.b222 I17 (1739-1744) Layered walk: "667 walks, EVERY landing a twin pair; walk length median 19, maximum 265 at q = 4637"; "total hops equal the walk length in every walk (an identity ...)". "[exact: 667 primes, layered_walk.py]".
- D2.b223 I18 (1746-1750) First opening past q^2. "[measured: to q = 5000]".
- D2.b224 I19 (1751-1757) Whole anchor cycles: "1,226 sections, 1,088 with no open cycle, 121 with one, 16 with two, 1 with three". "[exact: below 10^8, 156 such cycles]".
- D2.b225 I20 (1759-1765) "L0(y) <= 27129"; measured "max L0 = 17". "[exact: unconditional theorem; measurements exact]".
- D2.b226 I21 (1767-1769) "The first double column is k = 20." "[exact]".
- D2.b227 I22 (1771-1776) Rule capacity forces an opening "for 75 values of y between 6 and 88". "[exact: corrected figure]".
- D2.b228 I23 (1778-1786) Umbrella jumping. "[exact: scaled to y = 100003, 1.67e9 columns, 27,412,929 twins, 180,504 quadruplets]".
- D2.b229 I24 (1788-1795) "The gap has no closed form." "[exact: three implementations cross-checked on 28,000 consecutive odd n, zero disagreements]".
- D2.b230 I25 (1797-1803) Closed-form target; "the unit-pair count equals the twin count below y^2 exactly at y = 5..29". "[exact: restatement]".
- D2.b231 I26 (1805-1814) Forcing channels: the self-certifying family is 10 columns "with nothing further to k = 300000". "[exact/measured to k = 300000; the deficit becomes permanent at k = 50]".
- D2.b232 I27 (1816-1822) "for any depth z, twin columns and non-twin columns share every residue up to z". "[exact: explicit construction at five depths]".
- D2.b233 I28 (1824-1830) Constraint concentration. "[measured at k0 = 1e9, 1e12, 1e14, 1e16]".
- D2.b234 I29 (1832-1836) "4,327 events, 4,327 root, 0 redundant." "[exact: measured 4327/4327]".
- D2.b235 I30 (1838-1842) Fragile columns. "[measured: one window at one scale]".
- D2.b236 I31 (1844-1852) "MAXIMUM GEARS SHARING A BLOCK = 1." "[exact/measured]".
- D2.b237 I32 (1854-1862) Spectrum factorises. "[exact: agrees with a direct FFT to 1.1e-16 across all 5005 frequencies for (5,7,11,13)]".
- D2.b238 I33 (1864-1869) Absolute landmarks. "[exact: one absolute segmented scan of k = 1..1.2e10]".
- D2.b239 I34 (1871-1877) Record-run addresses. "[exact: exhaustive scan, independently verified]".
- D2.b240 I35 (1879-1882) "P-rate plus n2-rate = 1." "[exact: within the examined records]".
- D2.b241 I36 (1884-1888) Load-length frontier. "[exact/measured at three scales]".
- D2.b242 I37 (1890-1895) Two extremal families. "[measured: y = 1009, 3163, 10007]".
- D2.b243 I38 (1897-1903) Persistence. "[exact at L=1; conjectural for L >= 2]".
- D2.b244 I39 (1905-1912) Fresh-block recursion. "[exact: by law L3, computed over all 1e6 candidate pairs to midpoint 6e6, 168 bands]".
- D2.b245 I40 (1914-1921) Gear-at-infinity frame. "[exact: steps 1-5 proved; step 6 open and equal to Reduction A]".
- D2.b246 I41 (1923-1929) Reduction A in umbrella language. "[exact: the alignment law proved; the localisation open, kernel-checked equivalent to the conjecture]".
- D2.b247 I42 (1931-1937) README observation. "[informal observation, predating everything else]".

### c. UNEXPLAINED REGULARITIES

- D2.c65 I3 (1629-1632) The worst stretches are "never at the window" to q = 5000; "it is not that the record is small, it is that the record is somewhere else".
- D2.c66 I4 (1638) "measured F/W = 0.25 flat from q = 5 to 53".
- D2.c67 I8 (1669-1671) The maximal blocked stretch "tracks ~0.45-0.49 log^3(member)/6 columns across the whole measured range".
- D2.c68 I9 (1676-1678) "every one of 667 sections to q' = 5003 holds a twin; G_S/|S| is below 1 everywhere, max 0.684 at 29->31".
- D2.c69 I10 (1691-1692) "gear p is the death rung of at most 3 columns, and of NONE at 77% of sections with q' >= 500".
- D2.c70 I14 (1719-1722) "single-kill levels 58-63% of the depth ... in every band; the top five levels single-kill in 100% of trees pooled over q' >= 1000; 60% extensions and 40% joins in every band; median join ratio exactly 1/2 through the middle".
- D2.c71 I17/I18 (1739-1740, 1746-1748) Every one of 667 walks lands on a twin; "walk length median 19, maximum 265 at q = 4637"; "the position of an open whole cycle inside a section is uniform".
- D2.c72 I20 (1762) "max L0 = 17" over 442 windows against the proved bound 27129.
- D2.c73 I26 (1807-1808) The self-certifying family stops at ten columns "(k = 1,2,3,5,7,10,12,17,18,33) ... with nothing further to k = 300000."
- D2.c74 I31 (1849-1852) "MAXIMUM GEARS SHARING A BLOCK = 1"; "the phase relation and the certification window fail at the SAME place, recorded as "not a coincidence"."
- D2.c75 I13 (1711-1715) "the two sides are INDEPENDENT (TV 0.024 ...)"; "the number of gears touching a new twin's word grows like the RECORDS of an iid Mertens sequence ... model within 6%".
- D2.c76 I34 (1876-1877) "L* = 13 stood from member 1.5e4 to 2.8e11".
- D2.c77 I19 (1753-1755) Open-cycle share "rising 0% to 13%; longest dry stretch 50 sections (q = 7079..7549)."
- D2.c78 I5 (1652-1653) "the observed maximum is 2.432q at gear 37" against the needed "2.5q".

### d. OWNER'S WORDS

- D2.d1 I41 (1923-1929) The entry says of itself: "it is the exact statement of the alignment question in the human's own vocabulary." The statement in that vocabulary: "a twin column is a column standing under every relevant gear's umbrella at once; the umbrellas provably overlap somewhere in every period (the alignment law); the single open question is WHERE." Followed through: yes for the overlap ("the alignment law proved", 1926-1927; entry A9, 71-77). What happened: "the localisation open, kernel-checked equivalent to the conjecture" (1927); "existence in a period of size ~e^y against a window of size ~y^2 -- "localisation, not existence"" (1928-1929).
- D2.d2 I42 (1931-1937) "The README's original alignment observation (the oldest record)", quoted: "each new odd prime p has its first multiple after p at 2p, which is even and therefore already blocked by prime 2 -- new primes predominantly ALIGN their blocking patterns with existing blocked positions rather than creating entirely novel constraints." The entry does not name its author. Status as written: "[informal observation, predating everything else]". What happened, as written in the entry: only "the same README records "no clear mechanism emerges from the modular arithmetic for simultaneous blocking of adjacent odd positions" as its own open question." No later entry is cited as following it through.
- D2.d3 I40 (1914-1921) The gear-at-infinity frame; the entry does not name its author. "the machine is fully constructed to infinity, the gears return after the primorial, at 0 the machine is completely aligned, and no gear can outpace the 6-cycle -- so the structure near 0 recurs." Followed through: "it is the frame that produced the +-1 walk law, the two blocking laws, the mod-3 law and the closed-form next-twin method." What happened: "steps 1-5 proved; step 6 open and equal to Reduction A"; "It does not give: it recurs within y^2 of where the gear set was assembled."

(The umbrella and shield vocabulary of entries A2-A4, lines 24-42, comes from `umbrellas-and-shields.md`, the same source as I41.)

### e. CLOSINGS

- D2.e130 I1 (1616-1618) "it is the definition of the target, not a step toward it; ... the SECTION-only statement is strictly stronger than the conjecture." Class (iii).
- D2.e131 I2 (1625-1627) "the worst run already exceeds the current SECTION at q = 17 (17 against 12) -- existence in the section is POSITIONAL." Class (i).
- D2.e132 I3 (1634-1635) "positional -- a statement about the section, not about F."
- D2.e133 I4 (1643-1644) "this is the whole open part."
- D2.e134 I6 (1657-1662) "the obstruction is a wall distinct from abundance, localisation and parity -- EXTREME-VALUE CONTROL OF SIEVE PATTERNS"; "it names an obstruction; it does not remove it. The route is not the parity wall by the dimension-1 test." Class (iii) (a named wall).
- D2.e135 I7/I8 (1667, 1673-1674) "a measured margin, not a bound"; "a trend, explicitly NOT a wall and not a proof."
- D2.e136 I9 (1681-1682) "nothing here is provable by the machine: twin gaps are unbounded in principle and the ln^2 scale is heuristic."
- D2.e137 I11 (1699-1701) "no section-specific feature of gear interactions was found -- both which vectors survive and where the strikes come from reduce to CRT and to the smaller machines' open words." Class (iii) (label "CRT").
- D2.e138 I12 (1708-1709) "a distributional statement, not an existence proof."
- D2.e139 I14 (1723-1724) "nothing repeats at the tuple level (no top 3-tuple pattern reaches 3% of sections); only the statistics are universal."
- D2.e140 I15 (1729-1730) "STRONGER than the twin conjecture -- recorded as an overstatement corrected." Class (iii).
- D2.e141 I16 (1736-1737) "existence for a FIXED gear set is CRT; for the GROWING gear set it is the conjecture." Class (iii).
- D2.e142 I17 (1743-1744) "closed by a recursion of depth pi(q); no formula collapsing the recursion has been found."
- D2.e143 I18 (1749-1750) "a measurement, not a law; the maximum is a record on a curve."
- D2.e144 I19 (1756-1757) "existence for the growing gear set is the Hardy-Littlewood sextuplet conjecture." Class (iii).
- D2.e145 I20 (1764-1765) "310 of 442 real windows have NO twin in the onset prefix, so the onset scale is not itself a contradiction." Class (i).
- D2.e146 I21 (1768-1769) "the prefix-pigeonhole refutation reaches only t <= 4." Class (iv).
- D2.e147 I22 (1775-1776) "the mechanism dies exactly when the sixth odd gear becomes root-active, near y = 90, and never succeeds again." Class (iv) (a counting argument reaching its end, with the place stated).
- D2.e148 I23 (1785-1786) "it computes the next opening; it does not BOUND the distance to it."
- D2.e149 I24 (1788-1792) "The gap has no closed form ... Anything producing the gap in time polynomial in log n would bound it and settle the question." Class: closed by argument, nearest (iii).
- D2.e150 I25 (1802-1803) ""the closed form will not come from refining the slip arithmetic, because the slip arithmetic is now fully solved and expressed"".
- D2.e151 I26 (1809-1814) The forcing budget: "14 at k = 10^9 against 7,606 demanded"; "the deficit becomes permanent at k = 50"; "the three tried give a dichotomy." Class (iv).
- D2.e152 I27 (1816-1822) "refutes in advance any navigation rule using gears only up to a fixed depth." Class (ii): "explicit construction at five depths".
- D2.e153 I28 (1829-1830) "knowing WHICH gears bite requires factoring the window numbers."
- D2.e154 I31 (1846-1852) "The one structure that would relate phases across gears dies at the square root ... MAXIMUM GEARS SHARING A BLOCK = 1." Class (i).
- D2.e155 I32 (1857-1862) "around 10^56000 against a required resolution of 1/2"; ""the frequency domain is a faithful and exact description that is exponentially less compact than the machine it describes"". Class (iv).
- D2.e156 I37 (1894-1895) "the chain machinery is the wrong tool for the load frontier, and vice versa."
- D2.e157 I38 (1899-1903) "persistence(1) is a THEOREM (Brun), persistence(2) is disjunctive Polignac (OPEN), persistence(L >= 3) disjunctive Hardy-Littlewood." Class (iii).
- D2.e158 I39 (1910-1912) ""the matrix quantifies the cascade; it does not bound anything"".
- D2.e159 I40 (1918-1921) "step 6 open and equal to Reduction A". Class (iii) (the repo's own label).
- D2.e160 I41 (1926-1929) "the localisation open, kernel-checked equivalent to the conjecture"; ""localisation, not existence"". Class (iii).
- D2.e161 I42 (1934-1937) The README observation is left as "[informal observation ...]" with the README's own open question. Class (v).

### f. LOOSE ENDS

- D2.f57 I4 (1643-1644) "the budget inequality holds at every computable rung through 59 (203 against 204 at 53->59) ... this is the whole open part."
- D2.f58 I5 (1652-1653) "the open link is "no consecutive step ever exceeds 2.5q"".
- D2.f59 I6 (1660-1661) "the two lemmas measured, not proved".
- D2.f60 I9 (1680, 1682-1685) "8 of 9 gates; the failure S4 is a bookkeeping error"; "Harvest disagreement on the minimum counts: [S] gives 2, 6, 10, 21, 51 ...; [La] gives 2, 3, 6, 7, 19, 21, 42, 51, 68".
- D2.f61 I12/I14 (1707, 1722-1723) "8/10 gates"; "exploratory, not pre-registered".
- D2.f62 I17 (1743-1744) "no formula collapsing the recursion has been found."
- D2.f63 I26 (1813-1814) "any route to a closed form needs a forcing mechanism that is not divisibility by a product".
- D2.f64 I27 (1820-1821) "it does not rule out a rule consuming gears to sqrt(6k)."
- D2.f65 I31 (1851-1852) "the phase relation and the certification window fail at the SAME place, recorded as "not a coincidence"."
- D2.f66 I39 (1911-1912) "any by-construction argument must control the PLACEMENT of the products qr, a bilinear statement about pairs of machine outputs."
- D2.f67 I40 (1916, 1918) "Four of six steps are theorems" (1916) beside "steps 1-5 proved; step 6 open" (1918).
- D2.f68 I42 (1935-1937) The README's own open question: ""no clear mechanism emerges from the modular arithmetic for simultaneous blocking of adjacent odd positions"".
- D2.f69 I30 (1841-1842) "one window at one scale".
- D2.f70 I36 (1887-1888) "renewability at depth is measured, not forced."
- D2.f71 I3 (1630-1631) The bound "at most 0.663 of the section" is measured "to q = 5000" only.

### g. CONSTRUCTION ARGUMENTS

- D2.g97 I2 (1620-1627) The window "is the opening stretch of the pattern of gears 7..q and includes every lower section." Stops at 1625-1627: "the worst run already exceeds the current SECTION at q = 17 ... existence in the section is POSITIONAL."
- D2.g98 I4 (1637-1640) "F(q) < W(q) - q/6 forces an opening in the window whatever the pattern does at q^2 ...; if the budget inequality holds at every rung then F/W <= 3/ln y < 1 for y > 20." Stops at 1643-1644: "this is the whole open part."
- D2.g99 I5 (1646-1648) "if F(M+q) - F(M) <= alpha q at every consecutive step with q > 47 ... then F(2,y) <= 354 + alpha(S(y) - 328) < (y^2-y)/2". Stops at 1652-1653: "the open link is "no consecutive step ever exceeds 2.5q"".
- D2.g100 I10 (1687-1690) "every composite below q'^2 has a prime factor <= p, so gears 5..p are exact in the section and q' does nothing in its own section".
- D2.g101 I11 (1695-1697) "a new twin is a column no scaled open word reaches on either side." Stops at 1699-1701.
- D2.g102 I12 (1705-1707) ""killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section, and the vectors that land are the generic ones -- the kill would have to remove every class at once, not a pattern."" Stops at 1708-1709: "a distributional statement, not an existence proof."
- D2.g103 I16 (1732-1733) "the walk lands on an opening of {5..q}, and that opening IS a twin pair". Stops at 1736-1737: "existence for a FIXED gear set is CRT; for the GROWING gear set it is the conjecture."
- D2.g104 I17 (1741-1742) "total hops equal the walk length in every walk (an identity -- each traversed column is counted once, at the layer of its smallest blocking gear)." Stops at 1743-1744.
- D2.g105 I22 (1771-1774) "the candidate columns outnumber the maximum possible strikes, so a twin MUST exist in (y, T] -- proved by counting rules, with no sieve theory". Stops at 1775-1776: "the mechanism dies exactly when the sixth odd gear becomes root-active, near y = 90, and never succeeds again."
- D2.g106 I23 (1778-1780) "inside a window a twin IS a column whose joint umbrella exists over the certifying set". Stops at 1785-1786.
- D2.g107 I24 (1788-1792) "the distance to the next opening is the least t >= 1 with n+t coprime to the primorial -- by CRT a union of residue classes modulo the primorial, exponential in R." Stops there.
- D2.g108 I26 (1805-1811) "gear q cannot strike column k whenever q | 6k + c for c not +-1 mod q"; "certifying k requires pi(sqrt(6k)) gears forced open while each fixed channel supplies omega(6k+c) ~ log log(6k)". Stops at 1812-1814.
- D2.g109 I27 (1816-1818) "for any depth z, twin columns and non-twin columns share every residue up to z". Stops at 1820-1821.
- D2.g110 I28 (1824-1826) "a gear can only matter over the next W columns if d_q <= W ... precisely the gears dividing one of the 2W window numbers." Stops at 1829-1830.
- D2.g111 I29 (1832-1833) "for a column in the window every opening-ending has cofactor at least the gear".
- D2.g112 I31 (1847-1849) "on the hyperbolic block where c = floor(6m/q) is constant the phase is linear in the gear, but q <= sqrt(6m) forces block length < 1". Stops there.
- D2.g113 I32 (1854-1857) The spectrum is a product over gears. Stops at 1857 and 1860-1862.
- D2.g114 I33 (1864-1866) "saturated runs are ABSOLUTE (primality-only), so every window sees the same integers".
- D2.g115 I39 (1905-1908) "the machine's blockers in each band are its own output from lower bands, re-entered as structure; deaths in band h draw root gears only from bands up to the tower-half -- a hard lower-triangular cutoff." Stops at 1910-1912.
- D2.g116 I40 (1914-1916) "the machine is fully constructed to infinity, the gears return after the primorial, at 0 the machine is completely aligned, and no gear can outpace the 6-cycle -- so the structure near 0 recurs." Stops at 1919-1921: "It does not give: it recurs within y^2 of where the gear set was assembled."
- D2.g117 I41 (1923-1925) "the umbrellas provably overlap somewhere in every period (the alignment law); the single open question is WHERE." Stops at 1928-1929.
- D2.g118 I42 (1931-1934) "each new odd prime p has its first multiple after p at 2p, which is even and therefore already blocked by prime 2". Stops at 1935-1937.

END OF D2 (lines 1-1937 read in full; lines 1938-2384 belong to another lane and were not read).

---

LANE 34 COMPLETE
