# Lane 27 - reader report (review 2026-11-14)

## Files and line ranges read

| # | file | range read |
|---|---|---|
| 1 | docs/novel/j2-upper-bound.md | 1-1504 (whole file) |
| 2 | docs/novel/jk-family.md | 1-404 (whole file) |
| 3 | docs/novel/jk-growth-discriminator.md | 1-493 (whole file) |
| 4 | docs/novel/kleene-generator.md | 1-386 (whole file) |
| 5 | docs/novel/layered-erdos-rankin.md | 1-453 (whole file) |
| 6 | docs/novel/legal-word-length-mechanism.md | 1-93 (whole file) |
| 7 | docs/novel/literal-cap.md | 1-166 (whole file) |
| 8 | docs/novel/matrix-formulation.md | 1-375 (whole file) |
| 9 | docs/novel/merge-law-h2-test.md | 1-205 (whole file) |

READ STATUS: every line of every range in the lane-27 list was read - 4,079 lines in nine documents, in the order listed, with the Read tool in consecutive chunks covering each range end to end (no skimming, sampling or searching in place of reading). Nothing in the list was left unread. Nothing outside the list was read (other than the list file itself); the documents these nine point to (j2-lower-ladder.md, harvester.md, gear-recursion.md, the scripts and data files) were not opened, so every statement below about them is only what the nine documents say.

Convention: "L123" = line 123 of the document named in the section heading. Quotes are verbatim from the document. Classification letters under (e) are the brief's: (i) refuting instance in the repo's own data; (ii) proved impossible inside the repo; (iii) closed by a label (outside name / "this is the conjecture"), no refuting instance; (iv) closed as "a count"; (v) dropped without a reason.

---

# 1. docs/novel/j2-upper-bound.md - lines 1-1504

Document structure as written: a top note (L3), a "READ SECTION 11 FIRST" banner (L5-13), then sections 0-10 as "the working record, written round by round" and section 11 as the current statement; "where they disagree with section 11, **section 11 wins**" (L7-9).

## a. OBJECTS

1. **h_2** - L3: "`h_2` here is Ziller-Morack's free-class paired Jacobsthal function (`A288815 = 6 A072753 + 6`), the adversary of the wall's face 5a. It is NOT the machine's real-teeth record `F(M)`". L70: "h_2(n) = j_2(p_n#)".
2. **F(M), the machine's real-teeth record** - L3: "the real twin-candidate gap at `p_n#` is `6 F(M)` (12, 30, 42, 66, 108, 150, 204 for n = 3..9), strictly below `h_2` from n = 5."
3. **j_2(n), the paired Jacobsthal function** - L50-52: "how long can a run of consecutive positions be, in a pair of integer sequences offset by a fixed even difference, before some position must carry a pair with BOTH entries coprime to n?" Precise form L68-70: "j_2(n) is the smallest m such that every paired progression <a,b>_m = {(a+i, b+i) : i=1..m} with 2 | b-a contains a pair (x,y) with gcd(x,n) = gcd(y,n) = 1".
4. **Paired progression <a,b>_m** - L69: "{(a+i, b+i) : i=1..m} with 2 | b-a".
5. **V_n** - L74 / L89: "V_n = (1/2) * prod_{3<=p<=p_n} (1 - 2/p)"; "V_n = prod_p (1 - omega(p)/p)".
6. **Weights omega(p), E_K, R_K** - L84-88: "omega(2) = 1, omega(p) = 2 for odd p <= p_n"; "E_K = sum_{j<=K} e_j( omega(p_1), ..., omega(p_n) )", "R_K = sum_{j>K} e_j( omega(p_1)/p_1, ..., omega(p_n)/p_n )".
7. **K(n) (explicit truncation depth) and K\*** - L110: "K = K(n) := the least ODD integer with R_K <= V_n/2"; L96-97: "The optimal K is far smaller (K* = 3, 5, 7, 9, 11, 13 over p_n = 5 .. 27449; K* ~ lambda*T_n with T_n = sum omega(p)/p ~ 2 log log p_n)".
8. **lambda_\*, C_infinity** - L115-119: "C_infinity = 2 lambda_* = 7.182242..., lambda_* the root of lambda (log lambda - 1) = 1 (lambda_* = 3.591121...)".
9. **Omega_p and "bad" positions** - L390-392: "Omega_p = {-a mod p, -b mod p} and omega(p) = |Omega_p|"; "Position i is \"bad\" (some member shares a factor with P) iff i mod p in Omega_p for some p."
10. **Density g and sieve-hypothesis constant K** - L167-169 (Dudek & Dunn Lemma 2.1): "the multiplicative g with g(2) = 1/2 and g(p) = 2/p for p >= 3"; hypothesis L160: "prod_{w<=p<z}(1-g(p))^{-1} <= K (log z/log w)^kappa".
11. **Sifting limit beta_kappa** - L231-233: "the SIFTING LIMIT beta_kappa is by definition the infimum, over all lower-bound sieves of level exponent s, of the s below which no positive lower bound is produced."
12. **Per-difference dimension kappa_d and the family F_d(y)** - L292-296: "The sieve removes omega_p(d) = 2 classes for p not dividing d and 1 class for p | d, so the sifting dimension is d-DEPENDENT"; "kappa_d = 2 - (1/log y) sum_{p | d, p <= y} log p / p (Mertens)".
13. **The covering form of j_2** - L352-355: "the CRT freedom (killed residues {-a, -a-2e} mod p with a, e independently free) makes j_2(p_n#) - 1 the longest interval coverable by classes {0, -E} per odd prime".
14. **The ladder of rungs** - L484-518 (round-24 form) and L1293-1302 (current form): rung -1 / TRUTH / rung 0 trivial `p_n#` / rung 1 / 1.5 / 1.5E / 2 / 2E / 2E' / 2E'' / 2G / 2G-inf / CEILING / TARGET.
15. **The lower ladder / the sandwich** - L321-339 and L1323-1330: "PROVED LOWER ... HEURISTIC ... PROVED UPPER".
16. **Pre-sieve and N_pre** - L1037-1040: "with the primes below p_0 sieved out first, A' is a union of N_pre = prod_{p<p_0} (p - omega(p)) residue classes mod prod_{p<p_0} p, so |r_d| <= 2^{nu(d)} N_pre uniformly, while X V'(z) = m V(z) exactly".
17. **Brun-Hooley dyadic-range design** - L895-899: "primes split at z^{alpha_j}, Bonferroni depth K_j in range j, with T_j = 2 log(alpha_{j-1}/alpha_j) and V_j = (alpha_j/alpha_{j-1})^2 per range ... level exponent s = sum_j alpha_{j-1} K_j".
18. **Per-band product truncation vs nested truncation** - L903-905: "The naive PRODUCT truncation {d : nu(d_j) <= K_j for all j}, counting prime factors inside EACH BAND separately"; L909-913: "THE CORRECT TRUNCATION COUNTS THE WHOLE UPPER TAIL: ... require nu( d restricted to primes above z^{alpha_j} ) <= H_j for every j - nested constraints, not independent ones - and take H_j = 2 h_j + 1 for the lower sieve, 2 h_j + 2 for the upper."
19. **ODC Chapter 6 objects** - L1131-1136: Proposition 6.7 "V^-(D,z) >= {1 - psi^-(a, s-beta) K^(1+1/alpha)} V(z), s >= beta, with a = alpha e^(1+alpha) (6.67) and beta = 1 + 2(e^(2 alpha/kappa) - 1)^-1 (6.94)"; Corollary 6.13 "alpha = 1/4: V^-(D,z) >= {1 - (7/8) K^5} V(z) if s >= beta_kappa; beta_1 = 4.082, beta_2 = 8.041".
20. **The explicitness boundary** - L1310-1321: "4.266 is the numerically-solved output of the DHR differential-delay system; the sieve inequality at that dimension carries an uncomputed `O((loglog y)^2 (log y)^{-1/6})`".
21. **Standing gates** - L12-13: "`research/j2_referee.py`, `research/j2_citesweep.py`, `research/j2_odc6.py`, `research/j2_layer_proof.py`" ("all re-run green at round-26 close").

## b. EXACT LAWS (with stated status)

1. **Theorem 1** (L72-81; proof L389-425): "j_2(p_n#) <= 2*3^(n-1) / V_n + 1" and "j_2(p_n#) < 3^(n+1) * (log p_n)^2 for all n >= 3 (n = 2: bound = 37)". Status L17-19: "PROVED WITH ALL CONSTANTS EXPLICIT (paper proofs below, elementary; script-verified in exact rationals - research/j2_bound.py, j2_brun.py, j2_explicit.py, all assertions green)". Explicit form checked L422-425: "holds for all 3 <= n <= 4203 with worst ratio 0.863 at n = 3".
2. **Counting inequality** (L396-401): "S >= m * prod_p (1 - omega(p)/p) - prod_p (1 + omega(p)) = m*V - E". Proved (Legendre inclusion-exclusion); "Script section A verifies this inequality against direct counts on 8000 real windows, exhaustive gear sets n = 3, 4."
3. **V_n lower bound** (L416-420): "V_n >= 0.3905/(log p_n)^2 for p_n >= 285"; "the exact V_n log^2 p_n is >= 0.4048 over 285 <= p_n <= 2731". Proved by the stated chain (round-23 corrected from 0.3908).
4. **Theorem 3** (L83-107; proof L427-444): "for EVERY ODD K with R_K < V_n, j_2(p_n#) <= E_K / (V_n - R_K) + 1." Proved, elementary; "CONTAINS Theorem 1" (K >= n, L95-96); "strictly better than Theorem 1 from p_n = 13 onwards, and by more than a factor 300 already at p_n = 73 (1.082e9 vs 3.316e11)" (L103-105). Verification L460-465: research/j2_brun.py, exact rationals, n = 3..400, ratio table to p_n = 27449.
5. **Theorem 3E** (L109-133): "j_2(p_n#) < p_n^{9.30 log log p_n} for every n >= 3"; asymptotic constant "exactly C_infinity = 2 lambda_* = 7.182242...". Status: proved; L127-129: "research/j2_explicit.py sections A-C (exact rationals for 5 <= p_n <= 139 and a spot ladder to p_n = 27449; the analytic tail argument covers p_n >= 142 uniformly)".
6. **Theorem 2** (L135-145; sketch L446-458): "j_2(p_n#) <<_eps p_n^(beta_2 + eps)", beta_2 = 4.266. Status L23-25: "PROVED-BY-STANDARD-CITATION, CONSTANT NOT EXPLICIT AND NOT MAKEABLE SO".
7. **Theorem 2E** (L147-154; derivation L180-192): "For every p_n >= 285, j_2(p_n#) <= 1.0963 * 10^10 * p_n^19 * (log p_n)^10 + 1" and "<< p_n^s for every real s > 18.308". Status L19-22: "PROVED WITH ALL CONSTANTS EXPLICIT BY CITATION TO A CONSTANT-FREE SIEVE (Friedlander-Iwaniec Opera de Cribro Theorem 7.7, plus the sieve-hypothesis constant K = 3 re-derived here; research/j2_fi77.py)". Supporting numbers: bracket "vanishes at s* = 18.30802" (L183); "C_8 = ... = 0.0316" (L187).
8. **K = 3 is best possible** (L175-178): "the supremum is attained in the limit w = 3, z -> 3+ ... grid search over all (w,z) with w, z < 2*10^5 returns exactly 3.000000". Re-derived in script; later given a one-line reason at L1464-1469 (item 27 below).
9. **ODC threshold table** (L214-224): Thm 6.9 s > 28.986 / 18.926; Cor 6.10 s > 37.360 / 26.294; Thm 7.7 s > 18.308 / 14.532 (K = 3 / K = 1.097). "re-derived from the stated inequalities in research/j2_fi77.py section F5".
10. **Per-difference corollary** (L291-313): "F_d(y) <<_eps y^(beta(kappa_d) + eps)", kappa_d ranging over [1, 2]. Status: by "the same fundamental-lemma argument"; "Verified numerically at theta = 0.25, 0.5, 0.75 and y = 10^4, 10^5, 10^6 (research/j2_perdiff.py)".
11. **Complement (collapse)** (L315-319): "j_2(p_n#) >= j(p_n#)". "Script-verified exactly at n = 3, 4, 5 (the survivor sets coincide)."
12. **(P1) lower bound** (L324-330; L1325): "h_2(P(z)) >= (1.349+o(1)) z log z"; "[ROUND 24, Theorem (P1) of j2-lower-ladder.md - the first bound using the paired structure". Status: PROVED LOWER (L1325).
13. **(P2') lower bound** (L1326-1327): "h_2 >= (0.01275 + o(1)) z (log z)^3 (lll z)^2/(ll z)^4". Status: PROVED LOWER (asymptotic).
14. **Heuristic model is not a ceiling** (L1328-1329): "~2.56 z (log z)^2 -- a RANDOM-CHOICE model, and PROVED NOT to be a ceiling (it is exceeded by a full log)".
15. **Structural separation, paired vs ordinary** (L352-359): "What survives, and is proved: ... the class 0 covers every z-smooth number for free, so the paired covering only has to reach the z-ROUGH numbers - a set thinner by one factor log z than what the ordinary covering must reach."
16. **Sharpness of ZM Conjecture 6's hypothesis** (L612-614): "h_2 = p_n^2 - p_n by EQUALITY at n = 1 and n = 2, so \"n >= 3\" is exactly sharp (round-23 referee finding; the project's own table previously had the n = 2 row wrong)".
17. **Reference values** (L659-661): OEIS A288815 "2, 6, 18, 30, 66, 150, 192, 258, 366, 450, 570, 708, 894, 1044, 1284, 1422, 1656, 1902, 2190, 2460, 2622 for p_n = 2..73". Bound-vs-truth price L469-470: "x6 at p = 3 growing to x1.3e8 at p = 73".
18. **Per-band product truncation is not a valid lower-bound sieve** (L903-908): "36 explicit small-integer counterexamples are enumerated in research/j2_explicit.py section D, the smallest being K_1 = K_2 = 1, r_1 = r_2 = 2, Lambda = +1 against an indicator of 0."
19. **Nested truncation validity** (L916-920): measured - "research/j2_nested.py tests 168,400 (depth pattern, bad-count) configurations over 1, 2 and 3 partition points and finds ZERO violations of Lambda^- <= [survives] <= Lambda^+, while the per-band form fails on 36 of them."
20. **Monotone depths not needed** (L920-923): measured - "0 violations over all 271 non-monotone patterns tested".
21. **Geometric Brun-Hooley optimisation** (L899-901): "reaches s = 9.07 at cost 0.36 (theta = 1/2, depths ceil(4 * 1.05^{j-1}))". Computed. Per-range factor check L935-939: "an AMPLIFICATION by (1/theta)^kappa = 4 ... confirmed against an empirical Mertens product over (10^3, 10^6]".
22. **Pre-sieved K values** (L195-198; L890-892): "K = 5/3 for p >= 5 (s* = 16.136), 1.4 for p >= 7 (15.474), 1.2624 for p >= 11 (15.077), 1.0479 for p >= 101 (14.353)". Computed.
23. **Theorems 2E' and 2E''** (L1044-1049): "j_2(p_n#) <= 3.5301e9 * p_n^17 * (log p_n)^10 + 1 (p_n >= 285)"; "j_2(p_n#) <= 7.2671e11 * p_n^15 * (log p_n)^10 + 1 (p_n >= 285)". Status: explicit; "research/j2_presieve.py, all assertions green" (L1034).
24. **Floor of the FI 7.7 method** (L1050-1056): "threshold tends to s*(k=2) = 14.169 > 14. So EXPONENT 15 IS THE SMALLEST INTEGER FI 7.7 CAN EVER DELIVER at kappa = 2".
25. **19/36** (L1003-1019): "beta_kappa <= 2 kappa + 19/36 + o(1)"; "re-derived here IN EXACT RATIONALS: optimal a = 1/4, threshold d = -7/72, constant exactly 19/36"; "at 2 kappa + 0.4454 the Selberg functional's main term is strictly NEGATIVE (coefficient -0.0369)". Status: settled, research/j2_selberg.py.
26. **HR Memoire level exponent** (L991-994): "lambda* = 0.2533219, u = 7.971954833 (asserted)" - "CONFIRMED AS DERIVED, NOT PRINTED" (L983).
27. **HR Memoire and ODC (6.86) are the same inequality** (L1174-1188): "now **proved, not suspected** (j2_odc6.py section B)"; "lambda^2 e^(2 lambda) = a^2/e^2. Verified identically at six values of lambda, max error < 1e-12"; "ODC's K -> 1 root is alpha_infinity = **0.253321897**"; ODC's "beta_2 = 1 + 2/(e^alpha - 1) = **7.937268**".
28. **Theorem 2G / 2G-inf** (L1206-1216): with p_0 = 151, "K <= 1.0260176 < psi^-(1/4)^(-1/5) = 1.0297232", "delta = 1 - psi^- K^5 = 0.017864", "j_2(p_n#) <= C p_n^8.04162 (8.04162 log p_n + 1)(log p_n)^2 + 1, with C = N_pre/(0.3905 delta), log_10 C = 57.5, N_pre = prod_{p<151}(p-2)"; 2G-inf: "<<_eps p_n^(s+eps) for every real s > 7.93727, every implied constant computable". Status: "Every constant is stated; nothing is asymptotic" (L1213); research/j2_odc6.py.
29. **Divisor-sum remainder** (L1198-1202): "sum_{n<=x} tau(n) = sum_{d<=x} floor(x/d) <= x(log x + 1) (checked against the exact sum to x = 20000)".
30. **Crossover 2E'' / 2G** (L1229; L1304-1306): "exponent 8.04162, crossover at p_n ~ 380,000"; "2G ... wins above that, by `p_n^6.96`".
31. **ODC sec. 6.6 numbers reproduced** (L1152-1157): "psi^- = 0.8637687819 ... beta_1 = 4.082988 and beta_2 = 8.041623 at alpha = 1/4".
32. **ODC alpha\*** (L1410-1418): "`f(1/4) = -0.0741009117`, `f'(1/4) = +4.9715909084`, so ONE first-order Taylor/Newton step from `a = 1/4` gives ... `0.2649048691` - **the printed `0.264904`, to seven digits.**"; "the exact root of the same equation is `0.2652636746`, giving `beta_2 = 7.583827` against the printed `7.594004`".
33. **(5.38) converse and the K-ladder** (L1464-1469): "the book prints `g(p) <= 1 - 1/K`, whose converse `K >= (1-g(p))^{-1}` (take `w = p`, `z -> p+`) **explains the whole pre-sieved `K`-ladder in one line** - `K = 3` at `p_0 = 3` because `g(3) = 2/3`, `5/3` at `p_0 = 5`, `7/5` at `p_0 = 7`."
34. **(6.69) floor** (L1470-1483): "exactly `alpha < 1/c = 0.2784645`"; "(6.69) puts an absolute floor of `7.22859` under Chapter 6 at `kappa = 2`, below our positivity floor `7.93727`."
35. **Dimension-raising route priced** (L1489-1494): "`eps = 1` costs 3.93 of exponent (`11.87` against `7.937`) and even `eps = 1/2` costs 1.98."
36. **Real-teeth gap values** (L3): "`6 F(M)` (12, 30, 42, 66, 108, 150, 204 for n = 3..9), strictly below `h_2` from n = 5."

## c. UNEXPLAINED REGULARITIES

1. L131-133: "the explicit choice of K (least odd K with R_K <= V_n/2) coincides with round 22's NUMERICALLY OPTIMAL K at every n tested, so making the constant explicit costs a factor 1.000." No mechanism given.
2. L564-565: "the empirical share h_2/(p^2-p) sits near 1/2 through p_n = 73." Later reread (L331-338): "on ZM's own 21 exact values, c z^2 and c z (log z)^2 fit equally well (spread 1.87x each) with residuals drifting in opposite directions". Neither reading is given a mechanism; the document leaves the growth law of h_2 undetermined by the 21 values (L488-490: "one of two readings the data cannot separate").
3. L335-336 and L1336-1338: "the local-exponent gap against the ordinary function is 0.33-0.75"; read as "the signature of a LOGARITHMIC separation" (measured on ZM's values; the proved mechanism offered is the one-logarithm separation of L352-359, full analysis deferred to j2-lower-ladder.md 1c).
4. L3: `6 F(M)` "strictly below `h_2` from n = 5" (n = 3..9 listed). No mechanism in this document (pointer: research/harvest/r1/jacobsthal_check.md).
5. L303-305: "kappa_d = 2 exactly for d coprime to the primorial (the generic class, and by the project's percentile measurements the hardest one)". "Hardest" is a measurement; no mechanism given here.
6. L1115-1120 and L1470-1472: the Theorem 3E constant and the beta-sieve constant are the same root: "**c = 3.591... the root of (c/e)^c = e**. That equation is c(log c - 1) = 1 - exactly the equation defining our Theorem 3E constant lambda_* = 3.591121 ... Our quasi-polynomial constant C_infinity = 2 lambda_* = 7.182242 is therefore twice the beta sieve's asymptotic sifting-limit slope." Called "BY-PRODUCT, and it is not a coincidence" (L1115); the only reason written is that the two defining equations are the same equation.
7. L916-923: nested truncation, "ZERO violations" in 168,400 configurations, and "0 violations over all 271 non-monotone patterns tested". Validity is "VERIFIED, not assumed"; no proof is written in this document (L914-916: Tenenbaum "sets it as Exercise 86 and proves nothing about it there").
8. L1053-1054: "p_0 = 13 is also the optimum of the full ladder at every p_n tested" (reason attached: "deeper pre-sieving buys s* only in the third decimal while N_pre grows double-exponentially").

## d. OWNER'S WORDS

None quoted. The human appears once, as the holder of a decision, not as a quoted instruction: L1443-1445 "(iii) the AI-assistance disclosure decision, which is the human's (`docs/novel/unit1-submission-memo.md`). **Unit 1 is handable to the human as a submission candidate.**" Nothing in the document records what was decided.

## e. CLOSINGS

1. **"The truth is (p^2-p)/2"** - retracted round 24 (L43-48, L331-338, L1334-1338). Class (i). Quote L332-337: "on ZM's own 21 exact values, c z^2 and c z (log z)^2 fit equally well (spread 1.87x each) with residuals drifting in opposite directions, and the local-exponent gap against the ordinary function is 0.33-0.75, nowhere near the +1.0 a quadratic law needs."
2. **Round-23 named open problem "prove h_2(p_n#) >> p_n^{1+delta}"** - L341-342: "SUPERSEDED: on the corrected reading that target is asking for something false." L541-542 words it "(it asks for something probably false)". Class (i) by reference to closing 1's reading of the 21 values; no separate refuting instance quoted.
3. **Round-23 capacity argument ("the ordinary covering is counting-constrained, the paired one is not, so exponent 2 is plausible")** - L348-352: "RETRACTED (round 24): capacity is not scale-free, and the ordinary problem reaches the same capacities at larger z with its answer still z^{1+o(1)}." Closed by a stated counter-argument (nearest class (ii)); the full statement is deferred to j2-lower-ladder.md 1a, 1d.
4. **Lowering the upper exponent towards 2** - L545-546: "The one move that is NOT available is lowering the upper exponent towards 2 - see THE CEILING above."; L518: "TARGET p_n^2 - p_n (ZM Conjecture 6) parity-blocked (ZM Thm 4.1)"; L266-267: "the barrier at exponent 2 is the PARITY barrier, not an arithmetic fact about beta_2". Class (iii): closed by the label "parity" / "Selberg's parity example"; no refuting instance.
5. **Round 22's "2 kappa impossibility" paragraph** - retracted (L254-265, L815-821, L1359-1360: "round 22's \"2 kappa impossibility\" paragraph is RETRACTED"). Closed on outside sources read first-hand (Brady's thesis quote L256-258). Class (iii).
6. **Explicit constant at exponent 4.266** - L853-862: "\"j_2(p_n#) <= C p_n^{4.266+eps} for n >= n_0, C and n_0 stated\" is not available and would not be usable if it were"; L1310: "stated once so nobody re-attempts it". Class (iii): closed on the published state of the DHR system.
7. **ODC Chapter 11 beta-sieve as a route** - L282-286: "the lower-bound constant satisfies B = 0 WHENEVER kappa >= 1/2 ... the constant is ZERO"; L1257-1258, L1319-1321: "ODC Chapter 11 is NOT the route to it". Class (iii) (a formula of the outside source).
8. **Other candidate explicit tools** - L207-209 and L808-809 "DO NOT use Yamada arXiv:1511.03409 Theorem 3.1"; L773-795 IK Theorem 6.1 / Lemma 6.3, HR Theorem 2.5, FI 11.12/11.13, Tenenbaum Theorem 4.4 ("the SHAPE of a theorem, not one"), "NATHANSON Chapter 6 is a dead end for this purpose". Class (iii).
9. **Per-band product truncation** - closed, class (i). L905-908: "36 explicit small-integer counterexamples ... the smallest being K_1 = K_2 = 1, r_1 = r_2 = 2, Lambda = +1 against an indicator of 0."
10. **Pre-registered guess "monotone depths are needed for validity"** - L920-923: "A PRE-REGISTERED GUESS WAS REFUTED IN THE SAME SCRIPT: monotone depths h_j are NOT needed for validity (0 violations over all 271 non-monotone patterns tested)". Class (i).
11. **(7.122) and Corollary 7.8 of ODC** - L964-969: "(7.122) is only a loose sufficient condition ... = 21.6 at our k = 3.0986, WEAKER than the exact threshold s* = 18.308 ... both examined so nobody re-opens them." Closed by the repo's own computed comparison (class (i)).
12. **19/36 vs 0.4454** - "SETTLED FOR 19/36" (L1000-1026). Class (i) in the repo's own computation: "at 2 kappa + 0.4454 the Selberg functional's main term is strictly NEGATIVE (coefficient -0.0369) - no lower bound exists there" (L1016-1017). Residual stated: "0.4454 is recorded as UNVERIFIED rather than WRONG" (L1025).
13. **Opening 1, Blight's thesis** - L1094: "**VERDICT: NO USE TO US, ON BOTH COUNTS.**"; L1111: "opening 1 is closed NEGATIVELY". Reasons quoted from the thesis (L1096-1109): 4.45 against 4.266450 at kappa = 2; Proposition 2.4.2 "there is some z_0". Class (iii) (content of an outside source, read first-hand).
14. **Round-21 slot "The Iwaniec-analogue is open and parity-critical"** - L836-842: "was the WRONG SLOT ... Theorem 2 is its exact dimension-2 counterpart and was already proved in round 21." Closed by the repo's own theorem (class (ii) in the sense "already proved").
15. **Bilinear / well-factorable refinement** - L449-450: "NOTHING is lost on the level, so the exponent is exactly the sifting limit and no bilinear / well-factorable refinement can help." Closed by argument inside the sketch.
16. **"A discrepancy in the book" (ODC alpha\*)** - L1402-1403: "**That framing is withdrawn.**" Replaced by the Newton-step computation (L1410-1413). Class (i) (repo's own computation reproduces the printed digits).
17. **"The extreme-value model is the truth"** - L1338-1340: "retracted r25/r26 - it is a competitor to a lower bound, not a ceiling"; L1328-1329 "PROVED NOT to be a ceiling (it is exceeded by a full log)". Class (ii).
18. **Tuning ODC Chapter 6 below 7.937** - L1480-1483: "**So (6.69) is not what stops Chapter 6 - positivity is** - and even discarding both, the chapter cannot print an exponent under `7.229`, still 3.0 above DHR's 4.266. The 7.937 → 4.266 gap is not reachable by any tuning of this chapter." Class (ii) (computed inside the repo from the book's formulas).
19. **Dimension-raising route to K -> 1** - L1488-1494: "now priced and rejected on the book's own arithmetic". Class (i)/(ii): the repo's computed cost (3.93 / 1.98 of exponent).
20. **ODC p. 74 preliminary sieving as the pre-sieve source** - L1484-1487: "**it is not explicit**, so it could not have supplied our pre-sieving factor." Class (iii).
21. **Twin-prime-gap corollary** - L1387-1393: "any twin-prime-gap corollary would be weaker than an argument those authors call trivial. **We claim none.**" Class (iii) (FKMPT Remark 7).
22. **Relevance to the twin route** - L477-478: "Inside the project: none directly on the twin route - this is Harvester lane (N4 executed)." No further reason given (scoping statement).
23. **Superseded values** - L843 "\"beta_2 <= 4.85 / < 4.45\": superseded by the DHR value 4.266"; L822-825 the measured band [3.47, 4.16] replaced by Theorem 3E ("the measured band turns out not to contain the limit").

## f. LOOSE ENDS

1. L1342-1344: "**FALSIFICATION TARGET, and the paper should print it**: one exact `h_2(p_n#)` beyond `p_n = 73`. The competing readings are now `z(log z)^2` and `z(log z)^3`". No such value is computed in this document.
2. L343-346 and L543-544: "(P2) h_2 >> z (log z)^2 / (loglog z)^{O(1)} ... and (P3) the paired-Iwaniec upper question h_2 = O(z (log z)^A)" - "the open companions". (P2') at L1326 is a lower bound of the (P2) kind; (P3) is not picked up again in this document.
3. L277-278 and L515-517: "the sieve-side question \"is beta_2 < 4?\" is genuinely open".
4. L1254-1259 and L1318-1319: "NAMED OPENING, NEW: the gap between 7.937 (explicit, Ch. 6 beta sieve) and 4.266 (DHR, not explicit) is now the whole remaining question of the upper ladder ... The route, if any, is an explicit form of the DHR system." Not picked up.
5. L931-934: "geometric alpha_j is suboptimal: the reported optimum spends the budget on MANY SHALLOW ranges (a polynomially decaying alpha_j) ... reaching about 7.78. Also unverified here." The 7.78 figure is not revisited (the later explicit floor is 7.93727).
6. L1023-1025: "the printed (14.40) itself remains unread (Lectures on Sieves is in copyright and no scan was found); 0.4454 is recorded as UNVERIFIED rather than WRONG."
7. L529: "(i) any improvement of beta_2 transfers verbatim - still free".
8. L1439-1445: "**REMAINING, and it is writing rather than research:** (i) the paper must decide whether the per-difference family `F_d` travels with Unit 1 or splits off, and whether the `j_k` family note ... travels as a closing section or separately; (ii) LaTeX; (iii) the AI-assistance disclosure decision".
9. L1496-1498: "**THE ONLY PAGE CAVEAT LEFT** ... these are publisher-preview page *images* read on screen, not a copy held in hand."
10. L676-677: OEIS A288815 "comment states only the CONJECTURE. No proved bound has been deposited." (L606 calls the document's bound "the first proved bounding sequence"; no deposit is recorded.)
11. L1221-1227: rungs at p_0 = 211, 307, 601, 10007 via Proposition 6.7 (s = 8.02742 .. 7.94387) are tabulated; only the p_0 = 151 Corollary-6.13 row is made a theorem ("THE OPERATIVE ROW IS p_0 = 151", L1229).

(Picked up later inside the document, so not loose: pre-sieving "NOT done here; named" L200 -> done L1033-1056; "Before publication the book must be checked directly" L206 -> L952-962; HR Memoire lead "UNVERIFIED" L928-930 -> L982-998; the two round-24 openings L970-980 -> L1058-1191; ODC (5.38), (6.69), p. 74 unread L1267-1274 -> L1447-1494; "19/36 versus 0.4454 ... unresolved here" L615-617 -> L1000-1026.)

## g. CONSTRUCTION ARGUMENTS

1. **Two classes per prime gives dimension 2** - L241-243: "The paired problem has dimension 2 because each prime removes two classes, so the same argument delivers p_n^{beta_2}." Stops at L233-236: "4.266 is what the best CONSTRUCTED dimension-2 sieve achieves, not a proved floor."
2. **Exponent 2 is the level where a survivor is a prime pair** - L268-273: "In the project's own horizon frame exponent 2 is exactly the level at which a sieve survivor in the window (y, y^2] IS a prime pair (Reduction A) ... A dimension-2 lower-bound sieve working at level exponent 2 would therefore produce two simultaneous primes from a sieve lower bound, which is exactly what Selberg's parity example forbids for sieves of this type." Stops at L274-275: "The gap from 4.266 to 2 is thus a PARITY gap that happens to be measured in sifting-limit units".
3. **The density is the machine's own** - L171-175: "THAT DENSITY IS LITERALLY OURS: omega(2) = 1 gives g(2) = 1/2 and omega(p) = 2 for odd p gives g(p) = 2/p ... the same two-classes-per-prime structure as the paired Jacobsthal problem. So kappa = 2 and K = 3 with no further work". Reused L884-886: "sifting n and N - n is the same two-classes-per-prime problem".
4. **Collapse onto the ordinary function** - L315-317: "Choosing b - a = p_n# collapses the paired problem onto the ordinary one (gcd(x + p_n#, p_n#) = gcd(x, p_n#)), so j_2(p_n#) >= j(p_n#)". Stops there (a lower bound of order p_n^{1+o(1)}).
5. **Class 0 covers the smooth numbers for free** - L352-359: "the class 0 covers every z-smooth number for free, so the paired covering only has to reach the z-ROUGH numbers - a set thinner by one factor log z ... THAT is the structural separation between the two problems, it is worth one logarithm, and it is the mechanism behind Theorem (P1)." Stops at "worth one logarithm".
6. **Worst case over differences** - L402-404: "since 3p/(p-2) > 2p/(p-1) for every p, the worst case over differences is omega = 2 at every odd prime".
7. **A fully bad run forces zero survivors** - L404-405: "A fully-bad run of length m forces S = 0, hence m <= E/V"; same step L437-438.
8. **Odd-depth Bonferroni is a lower bound** - L427-430: "a position lying in exactly r of the bad classes contributes sum_{j<=K} (-1)^j C(r,j) = (-1)^K C(r-1,K), which is -C(r-1,K) <= 0 for r >= 1 and equals 1 for r = 0."
9. **Nothing is lost on the level** - L447-450: "remainders |r_d| <= omega(d) <= 2^(nu(d)), so sum_{d < D} |r_d| << D log D and the level of distribution is D = m^(1-o(1)) - NOTHING is lost on the level, so the exponent is exactly the sifting limit". Stops at the sifting limit.
10. **Sifting dimension depends on the difference** - L292-293 (quoted under a.12). Stops at L310-312: "HONEST CAVEAT: for a FIXED d and y -> infinity, kappa_d -> 2, so the refinement is a statement about differences that grow with the machine".
11. **Pre-sieving 2 and 3 is free** - L1041-1042: "N_pre(5) = 1 because gear 3 keeps a single class - PRE-SIEVING 2 AND 3 IS FREE."
12. **Why the per-band product fails** - L905-906: "each band's odd-depth Bonferroni factor is <= 0, so a product of two of them is >= 0".
13. **The K-ladder from one prime** - L1466-1469: "`K >= (1-g(p))^{-1}` (take `w = p`, `z -> p+`) ... `K = 3` at `p_0 = 3` because `g(3) = 2/3`".
14. **Beta-sieve weights bounded by 1** - L1195-1204: "The beta-sieve's weights satisfy |lambda_d^-| <= 1 ... Here the log power is 1, not 8."
15. **Retracted: capacity** - L348-352: "the ordinary covering is counting-constrained, the paired one is not, so exponent 2 is plausible". Stopped at "capacity is not scale-free".

---

# 2. docs/novel/jk-family.md - lines 1-404

Status line of the document (L3-8): "**Status: NOTE DRAFT (round 27, 2026-08-29).** ... Every numerical and finite claim below is asserted in `research/jk_family.py` (**ALL ASSERTIONS GREEN**, 2026-08-29)". Section 1a and the amendment at L225-238 are marked ROUND 28.

## a. OBJECTS

1. **Admissible k-tuple E** - L28-30: "`E = (0 = E_0 <= E_1 <= ... <= E_{k-1})` be an **admissible** `k`-tuple: for every prime `p`, `E` does not meet every residue class mod `p`."
2. **j_E(m)** - L32-35: "the largest gap between consecutive integers n with gcd( (n+E_0)(n+E_1)...(n+E_{k-1}), m ) = 1, the gap taken cyclically over one period `m`".
3. **j_k(m), the k-class Jacobsthal family** - L37: "j_k(m) = max over admissible k-tuples E of j_E(m)." k = 1 is "the **ordinary Jacobsthal function** `j(m)`" (L21-23), k = 2 is "**Ziller-Morack's paired Jacobsthal function** `j_2 = h_2`" (L24-26).
4. **Covering form (S_p)** - L46-50: "the length of the longest interval coverable by choosing, at each prime p <= z, a set S_p of residue classes mod p with |S_p| <= min(k, p-1)."
5. **omega_p and V_k(z)** - L151-152: "`omega_p = min(k, p-1)` and `V_k(z) = prod_{p<=z}(1 - omega_p/p)`".
6. **beta_k** - L163 / L170: "beta_k = 1 + 2(e^{1/(2k)} - 1)^{-1}".
7. **K_k and A, B, C** - L209-212: "`A = log x`, `B = log A`, `C = log B`"; "K_k = k / ( (k(2k-1))^k c_1^{(k)} )"; `c_1^{(k)}` from "`pi_E(t) <= c_1^{(k)} t/(log t)^k`" (L208).
8. **M_k** - L269: "`p <= M_k := max_{i<j}(E_j - E_i)`, **a constant depending on `k` alone**".
9. **The layered construction** - L252-253: "the layered construction puts class `-E_i mod p` in layer `i`"; L270-276: greedy layer "over `[P, z1]` with `P = A^{2k-1} → ∞`", Eratosthenes layers below `P`, "`Sigma = prod_{P<=p<=z1}(1 - k/p)`".
10. **Example admissible tuple for every k** - L263-266: "`E = {q_1,...,q_k} - q_1` for the `k` least primes `q_i > k`".
11. **The covering search algorithm** - L91-93: "`rust2/src/bin/jkcov6.rs`; the reduction, the canonical form and the prefix-window bound are described in `docs/novel/jk-growth-discriminator.md` §3".
12. **The sandwich at every k** - L220-221: "x A^{2k-1} C^k / B^{2k} << j_k(P(x)) << x^{beta_k + eps}, beta_k ~ 4k".

## b. EXACT LAWS (with stated status)

1. **Proposition 1 (covering restatement)** - L44-57: "j_k(P(z)) - 1 = the length of the longest interval coverable by choosing, at each prime p <= z, a set S_p ... |S_p| <= min(k, p-1)." Status: proved ("Both directions are the Chinese Remainder Theorem"); "Both forms were brute-forced independently and agree at every case computable by exhaustion (`jk_family.py` section A)" (L67-68).
2. **Exact values, round 27** - L70-80: k = 1: 4, 6, 10; k = 2: 6, 18, 30; k = 3: 6, 24, 78 at z = 3, 5, 7, with witnesses (0,0,2), (0,2,6), (0,2,18). Shift form = covering form at all nine.
3. **Exact values, round 28** - L98-106: j_3 = 180, 306, 612, 972 at z = 11, 13, 17, 19; j_4 = 30, 150, 420, 1230 at z = 5, 7, 11, 13; j_5 = 180, 930, 2070, 5490 at z = 7, 11, 13, 17. Status L108-110: "Every bold entry is exact in both directions: an explicit witness ... independently re-verified, plus an exhaustive proof that one more position cannot be covered."
4. **Algorithm validation** - L93-96: "it validates by reproducing **fourteen** published `A048670` values and **nine** published `A288815`/`A072753` values exactly, by a different algorithm from the published ones."
5. **Legendre rung at every k** - L151-156: "`j_k(P(z)) <= prod_{p<=z} (1 + omega_p) / V_k(z) + 1`"; "the bound holds at every computed case, with ratios `0.24 - 0.007`"; equals Unit 1's Theorem 1 at k = 2 "(asserted at `z = 3, 5, 7`)".
6. **The family's polynomial rung** - L167-173: "For every k >= 1, j_k(P(z)) <<_{k,eps} z^{beta_k + eps}, beta_k = 1 + 2(e^{1/(2k)} - 1)^{-1}, 4k - 1 < beta_k < 4k + 1". Status: theorem by ODC Corollary 6.13; values L175-177 (beta_1 = 4.082988, beta_2 = 8.041623, beta_3 = 12.027765, ...).
7. **Hypotheses (5.38), (6.69) hold at every k** - L182-199: "`alpha = 1/4` **identically in `kappa`**. So (6.69) holds for every `kappa > 0`"; asserted in `research/j2_odcpages.py`.
8. **Remainder at general k** - L201-203: "`|r_d| <= k^{nu(d)}`, so `sum_{d<D} k^{nu(d)} << D (log D)^{k-1}`".
9. **Theorem (P2') at every k** - L207-216: "j_k(P(x)) >= ( K_k + o(1) ) x A^{2k-1} C^k / B^{2k}"; "At `k = 1` ... a factor `e^gamma = 1.781` below Rankin's proved constant - the correct side. At `k = 2` it is `1/(18 c_1) = 0.0127524` with Lichtman's record twin constant." Status: theorem, round 26, proof in layered-erdos-rankin.md §4.
10. **Consistency check supplied by (P2')** - L242-243: "**Any claimed upper bound `j_k << x A^{f(k)}` with `f(k) < 2k-1` is contradicted outright by (P2') at that `k`**".
11. **Shift-set collisions cost nothing** - L267-281: collisions "only at `p <= M_k`"; "`Sigma = prod_{P<=p<=z1}(1 - k/p)` needs no correction and `K_k` stands as printed"; threshold "`x > exp(M_k^{1/(2k-1)})`, which is under `e^4` for every `k <= 12` (tabulated in the gate)". Status: argued; tabulated to k = 12 in `jk_family.py` section E (L392-394).
12. **General-k greedy lemma** - L288-292: "*some `k` distinct classes mod `p` contain together at least `kN/p` elements of any `N`-element set*". Status: one-line proof given; "40,000 random distributions" (L394). "The `k = 2` statement `2N/p` was and is exact." (L294-295)
13. **Fitted exponents along k** (measured, round 28) - L227-229: "`a_k = 0.921, 2.614, 3.556, 4.757, 6.724` for `k = 1..5`, i.e. an excess `a_k - k` of `-0.08, 0.61, 0.56, 0.76, 1.72`."
14. **k = 1 comparison** - L328-331: Iwaniec's `j(P(z)) << z^2` "**is better than the family rung at `k = 1`** (`beta_1 = 4.083 > 2`)".

## c. UNEXPLAINED REGULARITIES

1. L225-232: the fitted excess `a_k - k` = "-0.08, 0.61, 0.56, 0.76, 1.72" - "**It is real (the `k = 1` calibration ... gives `-0.08`) but it does not grow with `k`.**" The conjecture needs `k-1 = 0, 1, 2, 3, 4`. No mechanism given for the measured excess; the document only bounds what it can mean ("evidence about the *computed range only*", L232-233).
2. L39-40 with L78: "Repeats among the `E_i` are permitted and are sometimes optimal at small `m`" (witness (0,0,2) at k = 3, z = 3; j_3(P(3)) = j_2(P(3)) = 6, L100). Stated without further account.

## d. OWNER'S WORDS

None.

## e. CLOSINGS

1. **The k >= 4 shift-set question** - L249: "ANSWERED"; L258: "**It costs nothing, and here is why.**" Closed by the argument at L260-281 (class (ii): argued inside the repo, tabulated to k = 12).
2. **The tuple 0, 2, ..., 2(k-1)** - L260-261: "is the wrong tuple: from `k = 3` it is not even admissible (`0,2,4` covers all of `Z/3`, so no `n` survives)." Class (i).
3. **(P3) and its family form** - L332-335: "Priced NOT REACHABLE in round 26 - `j_2 >= j` by the collapse transfer, so a polylog bound at `k = 2` gives one at `k = 1`, which is Erdős #687." Class (iii): closed by reduction to an outside named open problem.
4. **ZM Conjecture 6 placed in the family** - L311-315: "the conjecture asks for exponent `k` at dimension `k` ... **The parity obstruction of Unit 1's \"ceiling\" section is therefore uniform in `k`**". Class (iii) (the parity label, carried over).
5. **The conjecture `j_k(P(x)) = x (log x)^{2k-1 + o(1)}`** - not closed; amended in round 28 (L225-238): "the conjecture should be read as an asymptotic claim with **no supporting finite data**, and the finite data that now exists points the other way." The instance quoted is the fitted excess of b.13.
6. **Round 27's own statement "`j_3` beyond `z = 7` was NOT computed"** - L89-91; superseded by the round-28 computation (L98-106).

## f. LOOSE ENDS

1. L283-286: "which admissible `k`-tuple minimises `c_1^{(k)}` (equivalently the singular series `S(E)`)? That moves the constant `K_k` and nothing else." Not picked up.
2. L337-339: "`h_2` beyond `p_n = 73` remains the single most decisive purchasable number for the `k = 2` growth law (it now separates `z(log z)^2` from `z(log z)^3`)." Not picked up in this document.
3. L336-337: "`j_3(P(z))` for `z >= 11` is a finite computation nobody has run." This sentence is contradicted inside the same document by §1a (L98-106, j_3 computed to z = 19); the sentence was left standing.
4. L340-342: "**The `loglog` exponent `2k`** in (P2'). It comes from `sigma ~ B^2` and is not optimised".
5. L105-106: table cells left as "–": j_4 at z = 17 and 19, j_5 at z = 19. No statement in this document of why (pointer to jk-growth-discriminator.md).
6. L223: "**CONJECTURE.** `j_k(P(x)) = x (log x)^{2k-1 + o(1)}` for every `k >= 1`." Open, with the round-28 caveat.
7. L326-331: "Erdős problems #687 (with a $1000 prize) and #970 - both open, both the `k = 1` case of the family's upper question".
8. L3-4: the note itself is a draft - "Standalone, publishable as a short note or as the closing section of Unit 1"; which of the two is not decided here.

## g. CONSTRUCTION ARGUMENTS

1. L52-54: "The classes killed by `E` at `p` are `-t + {E_i mod p}` for the interval's translation `t`; that set has size at most `k`, and at most `p-1` by admissibility." (Proposition 1; complete.)
2. L59-65: "**The single expression `min(k, p-1)` is the whole content of the family.** ... it is what makes **the sifting dimension of the `k`-th member equal to `k`**, which is where every bound below comes from."
3. L40-42: "The `k = 2` maximum is over even `E` precisely because an odd `E` gives an inadmissible tuple at `p = 2`."
4. L263-266: the tuple of the k least primes above k is "admissible because no `q_i` is divisible by any `p <= k` (so the tuple misses class `-q_1` there) and because it has only `k <= p-1` elements for `p > k`."
5. L267-277: "a collision `E_i ≡ E_j (mod p)` can occur only at a prime dividing a pairwise difference ... **every colliding prime lies below `P`**, i.e. inside the Eratosthenes layers, never inside the greedy layer. And a collision inside the Eratosthenes layers costs nothing: layers `i` and `j` coincide at that `p`, which uses *fewer* than the `k` available classes". Stops at L283-286: "What remains of the question is a genuinely finite optimisation".
6. L290-292: "the `p` class counts average `N/p`, so the `k` largest of them average at least `N/p` and sum to at least `kN/p`."
7. L311-315: "the conjecture asks for exponent `k` at dimension `k` - the level at which a survivor in `(y, y^2]` is a prime `k`-tuple." Stops at "The parity obstruction ... is therefore uniform in `k`".
8. L316-320: "Each class spent as a split-range Eratosthenes layer converts an `O(1)` Mertens entitlement into a full log of thinning; the `k`-th layer's survivors are prime `k`-tuples, `k` logs thinner. The family says the one-log separation between `j` and `j_2` is the first step of an arithmetic progression in `k`."
9. L333-335: "`j_2 >= j` by the collapse transfer, so a polylog bound at `k = 2` gives one at `k = 1`". Stops at "which is Erdős #687".
10. L201-203: "The one arithmetic change with `k` is the remainder ... The level is still `D = m^{1-o(1)}` and the exponent is still exactly `beta_k`."
11. L110-111: "`j_4(P(5)) = 30` is the degenerate case where every prime `<= 5` is peeled by the reduction."

---

# 3. docs/novel/jk-growth-discriminator.md - lines 1-493

Status line (L3-5): "**Status: SCRIPT-VERIFIED (exact values, each with a machine-verified witness and an exhaustive infeasibility proof) + MEASURED (the growth statistics).** Harvester lane, round 28, 2026-08-29." Section 9 is a round-29 addendum dated 2026-09-03.

## a. OBJECTS

1. **j_k(P(z))** - L17-20: "the largest gap between consecutive `n` for which every `n + E_i` is coprime to the primorial `P(z)`, maximised over admissible `k`-tuples `E`."
2. **Model (A)** - L50: "the parameter-free random-choice heuristic `j_k ~ z (log z)^k`".
3. **Model (B)** - L51-52: "the layered Erdős–Rankin construction `(P2')`, a **theorem**, `j_k >> z (log z)^{2k-1}` up to `loglog` powers".
4. **The k-axis method** - L46 / L59-61: "TRADE THE z-AXIS FOR THE k-AXIS"; "**The separation is `(log z)^{k-1}` and `k` is free.**"
5. **The D-reduction and m** - L91-95: "With `D = prod_{p <= k+1} p`, j_k(P(z)) = D * (m + 1), m = the longest run [1, m] coverable by k NON-ZERO classes mod p for each prime k+1 < p <= z."
6. **The search** - L105: "Branch on *which prime covers the leftmost uncovered position*."
7. **Canonical form** - L112-116: "Committing prime `p` at position `j` is rejected when an earlier commit `(j', p')` has `j' ≡ j (mod p)` and `p' > p` ... exactly the \"always take the smallest available prime\" ordering survives."
8. **Bound v3 (prefix-window capacity criterion)** - L121-125: "For *every* prefix `[j, x]` of the residual window, the number of still-uncovered positions must not exceed the capacity of the free classes *restricted to that prefix*: for each free prime `p` with `f_p` classes left, the `f_p` largest values of `#{uncovered ≡ r (mod p)}, r ≠ 0`."
9. **delta_k(z), N, model_k(z)** - L149-154: "`delta_k(z) = prod_{p<=z}(1 - min(k,p-1)/p)` (exact, no asymptotics), `P(z)` the primorial, `N = delta_k P`"; "model_k(z) = (P/N) log N = log(N) / delta_k" ("the expected largest gap among `N` points thrown on a cycle of length `P`").
10. **R_k(z)** - L156: "`R_k(z) = j_k(P(z)) / model_k(z)`".
11. **Q_k and the calibrated fraction f_k** - L170-173: "`Q_k = R_k/R_1` (which removes the transient)"; "f_k = log(Q_k(z_1)/Q_k(z_0)) / ((k-1) · log(log z_1 / log z_0))".
12. **a_k, e_k** - L192-193: "Fit `j_k ~ z (log z)^{a_k}` by least squares of `log(j_k/z)` on `log log z` and put `e_k = a_k - k`."
13. **The engines** - L288-295: `jk_cover.py` "reference engine (Python DFS + SAT)"; `jkcov6.rs` "the fast engine (reduced lattice, canonical form, `v3` bound)"; `jkcover.rs` "the unreduced engine, kept as an independent cross-check"; `jk_run.py` "two-phase parallel driver (witness, then seeded split infeasibility proof)".
14. **The phase-2 split and the shared incumbent** - L314-319: "a node is pruned when `feasible_to(cov, j, best + 1)` fails ... The parts `leafctr % nparts == part`".
15. **The ZM ILP and its k-class form** - L430-438: "binary `x_{i,j}` for each prime `p_i` and class `j ∈ {1..p_i−1}`, with `Σ_j x_{i,j} = 1` per prime, a covering constraint per position, and an objective `Σ 2^{m_2−k} y_k`"; "`Σ_j x_{i,j} = 1` becomes `≤ k`". SAT form: `research/jk_sat29.py` (L439-441).
16. **The fitted shape with c** - L392-393: "`z (log z)^{k + c(k-1)}` with `c ≈ 0.45`".

## b. EXACT LAWS (with stated status)

1. **Exact values** - L25-34 and L341-345. j_3 = 6, 24, 78, 180, 306, 612, 972, 1398 at z = 3..23; j_4 = 30, 150, 420, 1230, 2340, 3810 at z = 5..19; j_5 = 180, 930, 2070, 5490 at z = 7..17. Status L41-44: "exact in both directions: a *witness* ... and an *exhaustive proof* that one more position cannot be covered." Round-29 details L347-350: "`j_3(P(23)) = 1398` — `m = 232`; 7.38e9 nodes"; "`j_4(P(17)) = 2340` — `m = 77`; 351,958 nodes, 0.345 s"; "`j_4(P(19)) = 3810` — `m = 126`; 99,408,318 nodes, 448.8 s".
2. **The D-reduction** - L87-99: "REDUCTION (proved ...)"; "`D = 2` at `k = 1` ..., `D = 6` at `k = 2, 3` ..., `D = 30` at `k = 4, 5`".
3. **Search depth** - L108-109: "the depth is bounded by `sum_p min(k, p-1)`, since each branch commits one class."
4. **Canonical-form effect** - L118-119 (measured): "at `k = 1, z = 29`: 476,683 nodes → 3,801."
5. **Validation** - L132-139: twelve brute-force cases "all equal"; "Fourteen published `A048670` values reproduced exactly (`z = 3..47`)"; "Nine published `A288815`/`A072753` values reproduced exactly (`z = 2..31`)"; SAT engine "agrees with the DFS wherever both reach". L142-143: "Twenty-three published values reproduced exactly".
6. **R_1 calibration** (measured) - L159-162: "`0.590, 0.471, 0.487, 0.411, 0.406, 0.376` over `z = 7..23` and then `0.350, 0.367, 0.354, 0.342, ..., 0.361` all the way to `z = 113` — a small-`z` transient and then **flat to within 4% over eighteen further values**."
7. **R_2 drift** (measured) - L166-168: "`0.791` at `z = 7` to `0.889` at `z = 73` (`0.821 → 0.889` on the clean window `z = 23..73` ...) — a real **+8% drift** where model (A) needs 0% and model (B) needs **+37%**."
8. **f_k table** (measured) - L179-185: 7..13: 1.599 / −0.282 / −0.104 / −0.310; 7..17: 1.116 / 0.229 / – / 0.014; 7..19: 0.882 / 0.251; 23..73: f_2 = 0.257; 7..73: f_2 = 0.720.
9. **a_k, e_k (round 28)** (measured) - L196-202: a_k = 0.921, 2.614, 3.556, 4.757, 6.724; e_k = −0.079, 0.614, 0.556, 0.757, 1.724.
10. **e_k (round 29, corrected)** (measured) - L384: "e_k = -0.08, 0.61, 0.73, 1.45, 1.72 at k = 1, 2, 3, 4, 5"; L390: "e_k / (k-1) = 0.61, 0.37, 0.48, 0.43 at k = 2, 3, 4, 5".
11. **Pre-registered post-transient steps** (measured) - L368-371: "`k=3`, 19 → 23 | 1.2100 | 1.2084 | **−0.13 %** | 0 % | +13.4 %"; "`k=4`, 17 → 19 | 1.4426 | 1.3768 | **−4.56 %** | 0 % | +12.2 %". L374-375: "the pre-registered model-(A) prediction was **1398** and the answer is **1398, exactly, to the unit**, against model (B)'s 1590."
12. **Split-proof rule** - L335-337: "*a branch-and-bound split is a proof only when the incumbent is a fixed point of the run.* If any worker improves it, the parts stop partitioning and the answer is a lower bound."
13. **k = 2 DFS node counts** (exact) - L223-226: 150; 2,577; 53,560; 1,491,366; 55,917,112 at z = 13..29, ratios 17.2, 20.8, 27.8, 37.5; "The ratio itself grows about 1.30× per step" (L228).
14. **k = 3 DFS node counts** - L405-406: "11,740 → 556,927 → 50,867,900 → 7.38e9 at `z = 13, 17, 19, 23`) give per-prime ratios 47.4×, 91.3×, 145.1×, themselves growing ≈1.75× per step".
15. **SAT conflict counts** - L445-452 (k = 2: 131; 1,570; 14,503; 178,618; z = 29: 2,952,407; ratios 12.0×, 9.2×, 12.3×, 16.5×) and L462-467 (k = 3: 8,889; 201,771; 8,710,802; ratios 22.7×, 43.2×). L469-472: "**CaDiCaL proved `j_3(P(23)) = 1398` outright — both directions, one process, no split ... in 831 s on one core**".
16. **Sequence state** - L55-57: "**A072753 and A288815 have both carried exactly 21 terms since June 2017**"; L246-256 record reads (A072753 19 terms at n = 3..21, a(19) "first published as 355 and **corrected to 364**"; A048670 b-file to n = 64).
17. **Model separation at k = 2** - L54-55: the two readings "only separate by 2.6–3.6× at `z = 151..251`".
18. **(P2') finite-range factor** - L208-210: "`(P2')` carries a `C^k/B^{2k}` factor which is about `0.03` at `z = 73, k = 2`; the construction \"does not exist below `log z ~ 300`\"".

## c. UNEXPLAINED REGULARITIES

1. L387-395: "the excess is a **consistent fraction** of what (B) demands — e_k / (k-1) = 0.61, 0.37, 0.48, 0.43 ... the truth looks like `z (log z)^{k + c(k-1)}` with `c ≈ 0.45`: **strictly between (A) (`c = 0`) and (B) (`c = 1`), and at the same place at every `k`**. ... it is the shape a future model has to reproduce." No mechanism.
2. L373-375: at k = 3, z = 19 → 23 the model-(A) prediction "was **1398** and the answer is **1398, exactly, to the unit**". No mechanism given for the exact hit.
3. L370-371 and L375-376: R_3 moves −0.13 % and R_4 moves −4.56 % ("The `k = 4` step moves the *other way* from (B)."). No mechanism.
4. L159-164: R_1 "flat to within 4% over eighteen further values" (z up to 113). Read as the method's own bias "≈ 0"; the reason given is that at k = 1 "the two models coincide and the truth is known".
5. L166-168: R_2 "+8% drift" on z = 23..73, between the two models' requirements (0 % and +37 %). No mechanism.
6. L187-190: "on every matched window `f` falls steeply as `k` rises."
7. L453-454: "The solver's growth ratio is **flatter** than the DFS's at every step." No mechanism. (For the DFS's own steepening at k = 3 a reason is given, L407-408.)
8. L228: at k = 2 "The ratio itself grows about 1.30× per step." No mechanism.

## d. OWNER'S WORDS

None. (The first-person sentence quoted at L424-425, "I did not build an ILP, and I do not know how much it would buy.", is the round-28 lane's own statement, not the human's.)

## e. CLOSINGS

1. **Round 28's "e_k does not grow with k"** - L386: "The round-28 sentence is withdrawn." Class (i): "e_k = -0.08, 0.61, 0.73, 1.45, 1.72 ... and it **does** grow monotonically" (L384-386).
2. **Round 28's j_3(P(23)) split run as an upper bound** - L330: "**INVALID as an upper bound**: rerun required at seed 232." Class (i): "All fourteen finished EXACT with verified witnesses — **and two of them beat the seed**, reaching `m = 227` and `m = 232`" (L322-324). Then reproved (L332-333, L469-477).
3. **Model (B)'s shape on the computed range** - L360 "THE MODEL SEPARATION, DECIDED AT TWO POST-TRANSIENT STEPS"; class (i), instances at L370-371 (quoted under b.11). Stated limit L397-400: "**None of this refutes the theorem.** It measures the shape of the truth where exact values exist."
4. **The z-axis purchase (h_2 beyond p_n = 73) on this vehicle** - L228-240: "`z = 41` ≈ 51 days, and everything beyond is an extrapolation of an extrapolation ... That is why this round substituted the `k`-axis." Closed on a cost extrapolation (not one of the five classes; no refuting instance, no impossibility proof).
5. **The ILP route for h_2** - L421: "THE ILP HOLE OF §5, CLOSED — AND THE ANSWER IS NEGATIVE"; L454-458: "at `z = 31`, the DFS's 4.9 core-hours, the solver did not decide even the *satisfiable* direction in 570 s, and 12–16× per prime still needs `12^14` more work to reach `p_n = 73` from `p_n = 31`. **So the ILP route does not move `h_2`**". Class (i) (repo's own measurement), with the limit stated at L491-493 (ZM's actual vehicle "was not tested").
6. **§5's prices** - L402: "§5's PRICES WERE WRONG"; class (i): table L410-414 ("9× low", "~350× low", "~15,000× low").
7. **§9e's "not buyable" for j_3(29)** - L416-419 then L478-481: "`j_3(P(29))` projects at ~7e8 conflicts ≈ **20 core-hours**, against ~3,500 on the DFS." Class (i) (repo's own SAT measurement); L485-486: "a price is a property of a VEHICLE, not of a target."
8. **Novelty of three ingredients** - L262-265: "**NOT NOVEL** — and stated as such — are: the covering restatement (... ZM Prop. 1.5(2) at `k = 2`), the `D`-reduction (Hagedorn at `k = 1`, Ziller–Morack at `k = 2`), and the canonical-form symmetry break (Ziller–Morack RPA2)." Class (iii).
9. **The canonical-form soundness risk (pre-registration PR6)** - L141-143: "if unsound it would make values come out *too small*. Twenty-three published values reproduced exactly is the check that would have caught it." Closed by a check with zero failures.
10. **ZM Conjecture 6** - L271: "untouched".
11. **j_3(31), j_4(P(23))** - L416-418 and L480-481: "out of reach" on both engines' projections. Closed on projected cost.

## f. LOOSE ENDS

1. L229-230: "`z = 37` ≈ 15 h (**the next purchasable rung for this vehicle**)" (k = 2). Not picked up.
2. L482-483: "`j_3(29)` was **not launched** — a ~17-hour single-threaded job cannot finish inside a round."
3. L491-493: "What none of this settles: a tuned portioned ILP with branch-and-cut, symmetry breaking and warm starts — ZM's actual vehicle — is a different program from this one and was not tested."
4. L394-395: the c ≈ 0.45 shape "is the shape a future model has to reproduce." No model follows.
5. L47, L55: "*one exact `h_2` beyond `p_n = 73`* ... That number has not been bought".
6. L281-282: "The conjecture should be restated with that distinction visible." (The restatement is in jk-family.md L225-238, not in this document.)
7. L275-278: "**(P3)**, \"is the polylog exponent exactly 3?\"" - evidence "about the range, not about the asymptotic".
8. L33-34 and L345: cells left "–": j_5 at z = 19 and 23, j_4 at z = 23, j_3 beyond 23.
9. L259-260: "the new values `180, 306, 612, 972` give a fresh search key." No search with that key is recorded.

## g. CONSTRUCTION ARGUMENTS

1. L89-91: "every prime `p <= k+1` has `cap = p-1`: it kills all but one class, the survivors lie in a single class mod `p`, and the problem rescales."
2. L99-101: "**Class 0 is excluded** because a *maximal* covered run has an uncovered position on each side; translating one of them to 0 forbids class 0 at every prime."
3. L106-109: "Every uncovered position has the same option set (a prime whose committed class contained it would already have covered it), so the leftmost position is as good a branching variable as any and gives the tree a prefix structure".
4. L112-115: "`p` was free at that time and the same class covers `j'`, so the identical class set is reachable by committing `p` first."
5. L121-126: the prefix-window capacity bound; "Short prefixes are where large primes are weakest (one position per class)".
6. L314-319: "a worker whose `best` has risen prunes *more* above the split depth, visits *fewer* split-depth nodes, and its global `leafctr` counter diverges from the other workers'. The parts `leafctr % nparts == part` then need not cover the tree."
7. L156-157 and L175-177: "**Model (A) says `R_k` is constant in `z`; model (B) forces it to grow like `(log z)^{k-1}`.**"; "under model (B) `f_k` is the same at every `k`. That equality is the `(k-1)` scaling". Stops at the caveat L208-212: "the construction \"does not exist below `log z ~ 300`\" ... So **none of this refutes the theorem**".
8. L406-408: k = 3 node ratios are "steeper than `k = 2`'s, because each prime carries three classes and the branching factor at every node is larger."
9. L437-438: "**Generalising it to `k` classes is one character**: `Σ_j x_{i,j} = 1` becomes `≤ k`."
10. L475-477: "§9a's defect is a property of *splitting* a branch-and-bound; a single-process UNSAT proof cannot have it."

---

# 4. docs/novel/kleene-generator.md - lines 1-386

Status block (L3-25): "SCRIPT-VERIFIED (exact, full period) - the identity is asserted against the known F(M+q') at all six scannable consecutive steps 11->13 .. 29->31"; "THE CERTIFICATE DIRECTION IS KERNEL-CHECKED since round 22 (formalist, proofs/Potential.lean)"; "NOT kernel-checked: the Kleene identity itself ... and the CONVERSE direction"; "Prior-art check: not yet checked (agent without web access)."

## a. OBJECTS

1. **Machine M, openings, gaps** - L41-42: "M be a machine with cyclically ordered openings o_1 < ... < o_n and gaps d_i = o_{i+1} - o_i."
2. **Next gear q', c, u', letters a, b** - L42-44: "q' be the next gear, c = 6^{-1} mod q', u' = round(q'/6), letters a = 2u' and b = q' - 2u' (the two nonzero tooth-difference classes, T1 of two-teeth-kill-spacing.md)."
3. **STATES** - L46: "STATES = { (i, s) : i an opening index, s in {+, -} the current tooth }".
4. **Max-plus matrix K** - L50-55: "K[(i,s), (i+1,s')] = d_i if d_i mod q' in {0, a, b} and (s -> s') is the T3 transition of d_i's class: class 0 (padded): s' = s (transparent); class a: legal only from s = -, lands s' = +; class b: legal only from s = +, lands s' = -; = -inf otherwise".
5. **Flank vectors L, R** - L56: "L(i) = d_{i-1} (left flank) R(i,s) = d_i (right flank)".
6. **Kleene star K\*** - L58: "K* = (+)_{m >= 0} K^m the max-plus Kleene star".
7. **Layers / qualmax** - L63-64: "Its m-th layer L (x) K^m (x) R is exactly the depth-(m+2) qualifying window maximum qualmax_{m+2}".
8. **(D) at alpha = 3** - L67-68: "F(M+q') <= F(M) + q'".
9. **Potential h and clauses (C1)-(C3)** - L69-73: "(C1) h(i,s) >= d_i; (C2) h(i,s) >= d_i + h(i+1,s') for every legal qualifying transition; (C3) d_{i-1} + h(i,s) <= F(M) + q'".
10. **Kernel objects** - L10-16: "`Potential.IsPotential` is the three one-step clauses, `Potential.D_of_potential` ... `Potential.merged_le_of_potential`"; "`h19` = the qualifying tail unfolded three deep".
11. **index(K) / fuel arity k_max** - L62: "K is nilpotent (K^A = 0, A = the fuel arity k_max)".
12. **Value-only and corridor-phase abstractions** - L166-171: "Replace h by a function of a BOUNDED local state"; columns "value only", "(phase 35, value)", "(phase 385, value)".
13. **m-point history abstraction A_m** - L193-197: "the state of opening i is the tuple of the last m-1 gap values (d_{i-m+2}, ..., d_i), optionally together with the corridor phase of o_i mod 35 / 385, and the tooth. An EDGE exists exactly when the m-tuple of consecutive gaps it encodes is REALISED somewhere in the period and the T3 transition of the middle gap's class is legal."
14. **Dictionary of realised gap 4-tuples** - L224-225: "the object that was missing was the machine's DICTIONARY OF REALISED GAP 4-TUPLES, not a finer congruence."
15. **A_relax(M)** - L227: "R45's relaxation arity".
16. **Machine-free edge set MF_m** - L233-235: "Replace \"realised m-tuple\" by \"CORRIDOR-ADMISSIBLE m-tuple with values in 1..F\" - a machine-free edge set depending only on (F, q')".
17. **Layer 0 / lemma 1** - L259-260: "Layer 0 - which is lemma 1, F_2 <= F + q', with no chain in it at all".
18. **Counterexample-guided refinement** - L248-249: "close, read off a maximising walk, ask about its tuples, delete the unrealised ones (sound at every stage)".
19. **Q\*_J (mechanic's word-legal criterion)** - L275-277: "max span of a J-gap window of M whose J-2 MIDDLE gaps (i) are each = 0 or +-s (mod q'), s = 2u' mod q', and (ii) induce a letter word (0/+1/-1) of prefix-sum range <= 1".
20. **J\*, k_win** - L331: "The attaining depth J* reproduces k_win + 1 at every step".

## b. EXACT LAWS (with stated status)

1. **Kleene identity** - L58-60: "F(M + q') = L^T (x) K* (x) R - an IDENTITY, not a bound." Status: proved on paper (section 3, L125-139); script-verified "at all six scannable consecutive steps" (L4), later eight steps (b.13); "The identity itself is NOT yet kernel-checked" (L154).
2. **Tropical dual certificate** - L67-78: "(D) at alpha = 3 ... holds at a step IF AND ONLY IF there is a potential h". Status: certificate direction KERNEL-CHECKED, `Potential.D_of_potential`, `Potential.merged_le_of_potential` ("NO hypothesis of it quantifies over `l`", L15); converse not kernel-checked (L22-25).
3. **Concrete potential at 19->23** - L15-19: kernel, proofs/Potential19.lean: "`h19_C1/C2/C3` discharged by machine 19's kernel ladder alone - (C2) holds with equality in every branch, its deepest branch IS `Machine19.no_big_run` (Q_6 = 0), and (C3)'s four cases are exactly F_2..F_5 <= 31, 35, 38, 47 against the budget 48."
4. **Ingredient kernel results** - L152-154: "T1-T5 in `proofs/TwoTeeth.lean`, the merge law and residue necessity in `proofs/MergeLaw.lean` (`interior_gap_mod`)".
5. **Nilpotency additivity** - L80-85: "the second summand is nilpotent of index 2 and the first of index F(M). The index of the sum is ... given exactly by L^T (x) K* (x) R."
6. **Measured table, six steps** (exact, full period) - L89-95: 11->13: index 2, 11 = F(13), budget 20, margin +9 (0.69q'), layers [11, 8]; 13->17: 2, 18, 28, +10 (0.59q'), [16, 18]; 17->19: 2, 25, 37, +12 (0.63q'), [25, 25]; 19->23: 3, 34, 48, +14 (0.61q'), [31, 33, 34]; 23->29: 2, 43, 63, +20 (0.69q'), [39, 43]; 29->31: 4, 58, 74, +16 (0.52q'), [55, 58, 55, 55].
7. **Saturation** (measured, six steps) - L97-98: "index(K) equals the fuel chain length k_max at every step, and h is always the LEAST super-solution (every state tight)".
8. **Arity ladder** (measured) - L164: "k_max = 2,2,2,3,2,4,4,3 at machines 11..37".
9. **Round-22 bounded-state table** - L171-177: value only certifies at 11->13, 13->17, 17->19, 23->29, is "CYCLIC (vacuous)" at 19->23 and 29->31; phase 35 / 385 certify through 23->29 and at 29->31 give "99 FAILS by +25". L185-187: "mod 35, 385 and 5005 gave 99, 99, 91 against a budget of 74 (exact 58)."
10. **History ladder** (measured exactly, full period) - L206-213. A_3: 11, 18, 25, 35, 43, 85, CYCL; A_3+385: 11, 18, 25, 34, 43, 72, 115; A_4: 11, 18, 25, 34, 43, 58, 88. L220-222: "A_3 + phase 385 CERTIFIES (72 <= 74), and A_4 - three gap values, phase-free, 14,368 states and 3,513 edges at machine 29 - is EXACT at all SEVEN scannable steps, machine 31 included." 31->37 run: "full period 33,426,748,355 slots, 6.23e9 gaps, 4,924 s" (L216).
11. **Soundness and monotonicity of A_m** - L202-203: "the class-level closure is a SOUND upper bound on F(M+q') at every m, and it is non-increasing in m." (argued)
12. **Nilpotency of A_m** (measured, seven steps) - L227-229: "A_m is nilpotent exactly when m > A_relax(M) ... A_relax = 1, 2, 2, 3, 2, 3, 4 and the smallest acyclic order is 2, 2, 2, 3, 2, 3, 4." (As printed, the two sequences agree at six of the seven steps and differ at the first, 1 against 2.)
13. **Machine-free table** (measured) - L237-244: MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 = 15, 31, 47, 111, 105, 125, 211 against budgets 20, 28, 37, 48, 63, 74, 95 (OK only at 11->13); layer 0 = 14, 21, 36, 50, 67, 86, 116. L258-261: "The three MF columns are IDENTICAL at every step"; layer 0 "already fails machine-free from 19 -> 23 on, and its value is 2F or 2F - 2 at every step". (The printed layer-0 column, against F = 7, 11, 18, 25, 34, 43, 58, is 14, 21, 36, 50, 67, 86, 116.)
14. **Refinement count** - L250-253: "From the pure machine-free start the bound falls 125 -> 86 and then STOPS ... Given ONE extra integer, F_2(29) = 55 ..., the bound falls 125 -> 74 and (D) IS CERTIFIED after 6,395 queries ... against a 1,078,282,205-slot period scan."
15. **Q\*_J is layer J-2 of K\*** - L280-287: "Q*_J = max over K-paths of J-2 edges of L (x) K^{J-2} (x) R = layer J-2 of K*, and the conjecture \"max_J Q*_J = F(M+q')\" is, verbatim, the identity of section 1. It is therefore a THEOREM".
16. **Attainment theorem** - L294-303: "Let x_0 < ... < x_J be consecutive openings of M whose J-2 middle gaps satisfy (i) and (ii). Then x_J - x_0 <= F(M + q')." Status: proved (paper proof in the text). "J = 2 is mechanic's own DELETION LADDER F_2(M) <= F(M + one gear)." (L305)
17. **Eight exact steps** (round 26, `research/qstar.py`) - L319-327: (M, q', F(M), F(M+q'), max_J Q*_J, J*) = (11,13,7,11,11,2), (13,17,11,18,18,3), (17,19,18,25,25,"2,3"), (19,23,25,34,34,4), (23,29,34,43,43,3), (29,31,43,58,58,3), (31,37,58,88,88,4), (37,41,88,91,91,4); "EIGHT steps, all exact".
18. **Attaining windows** - L333-336: "(4,8,15,7) at 19->23 ..., (7,10,21,10,7) at 29->31 ..., (11,12,37,28) at 31->37 ..., and (2,88) at 37->41 ... NEW: F(41) = 91 is attained at the window (21,14,41,15)."
19. **Two further values** - L350-351: "max_J Q*_J(43; legal for 47) = F(47) = 118 and max_J Q*_J(47; legal for 53) = F(53) = 145. Both certifications hold with margins 32 and 26".
20. **Record correction** - L353-356: "max_J Q*_J(23; legal for 29) = 43 = F(29), attained at J = 3 by the window (10,10,23) ... equality holds at 7 of 7".
21. **Two implementations agree** - L149-150: "The two implementations agree digit for digit at machines 19 and 23."

## c. UNEXPLAINED REGULARITIES

1. **The margins of (D)** - L90-95: +9, +10, +12, +14, +20, +16, i.e. 0.69, 0.59, 0.63, 0.61, 0.69, 0.52 of q'; L345-346: "The margins the criterion reports (0.52-0.69 q' at the literal steps) are the TRUE margins of (D) itself". Later margins 32 and 26 at 43->47 and 47->53 (L351). Zero failures of (D) at every step listed; no mechanism for the margin is given (it is the document's open input, L360-361).
2. **A_4 is exact** - L221-222: three gap values, phase-free, "is EXACT at all SEVEN scannable steps". No reason given why history of order 4 is enough to be exact (the stated rule L227-231 concerns nilpotency, not exactness).
3. **Arity is not monotone** - L163-165: "k_max = 2,2,2,3,2,4,4,3 at machines 11..37 - it goes down as well as up, tracking the added gear's arithmetic, not the machine's size". No rule for k_max is given.
4. **J\* = k_win + 1** - L331: "reproduces k_win + 1 at every step". Stated as observed.
5. **A_m nilpotent exactly when m > A_relax(M)** - L227-229: "measured at all seven steps". Measured rule, no proof written.
6. **Machine-free layer 0** - L260-261: "its value is 2F or 2F - 2 at every step". Reason attached: "the corridor constrains where a gap sits, never how big it is".
7. **History versus phase** - L222-223: "The two axes are different information, not nested: at 19 -> 23 the round-22 mod-5005 state gives the exact 34 where A_3 alone gives 35."
8. **Value-only abstraction cyclic exactly at 19 and 29** - L179-181: "CYCLIC exactly where the infinite alternating word survives the 2-point relaxation (machines 19 and 29)".
9. **Layer profiles** - L90-95: the maximum sits in a different layer at different steps ([11, 8]; [16, 18]; [25, 25]; [31, 33, 34]; [39, 43]; [55, 58, 55, 55]). No account given.

## d. OWNER'S WORDS

None.

## e. CLOSINGS

1. **"an infinite ladder of per-arity rules"** - L33-34: "That looked like an infinite ladder of per-arity rules. It is not. The whole family collapses into ONE equation". Class (ii) (the identity, proved in section 3).
2. **Round 22's "no bounded state certifies at 29 -> 31"** - L8-9 and L185-189: "ROUND-22 NEGATIVE, NOW OVERTURNED". Class (i): "A_3 + phase 385 CERTIFIES (72 <= 74), and A_4 ... is EXACT" (L220-222).
3. **Corridor phase as the state that certifies** - L218-220: "TWO GAPS OF HISTORY BEAT ANY AMOUNT OF CORRIDOR PHASE: at 29 -> 31 the round-22 ladder went 99, 99, 91 as the phase modulus went 35, 385, 5005". Class (i).
4. **Value-only abstraction at 19->23 and 29->31** - L175-182: "CYCLIC (vacuous)"; "a non-nilpotent tropical operator bounds nothing at all". Class (i).
5. **A machine-free certificate from corridor-admissible tuples** - L233: "STILL NOT MACHINE-FREE, and now measured rather than guessed"; class (i), e.g. L241 "19 -> 23 48 34 111 +63"; L365: "Corridor congruences provably do not".
6. **Pure machine-free refinement** - L250-251: "the bound falls 125 -> 86 and then STOPS, because 86 = 43 + 43 is layer 0 and layer 0 uses no edge at all." Class (i).
7. **Marginal data as a bound on the index of the sum** - L31 and L82-83: "no function of \"marginal\" data bounds that index"; "not bounded by any function of the two indices (round 21's counting boundary)". Closed by reference to round 21 (R41); no instance quoted in this document.
8. **Mechanic's Q\* conjecture** - L287-288: "It is therefore a THEOREM, proved in section 3 in round 22". Class (ii) (closed as proved).
9. **Using looseness in the criterion** - L343-347: "BECAUSE Q*_max = F(M+q') EXACTLY, \"the criterion certifies (D)\" is not weaker than \"(D) holds\" - it is the same statement ... no proof can be obtained by exploiting looseness in the criterion, because there is none." Class (ii).
10. **R39's "slack 2 at 23->29"** - L352-356: "The recorded slack is an artifact". Class (i): "attained at J = 3 by the window (10,10,23)".
11. **Mechanic's seeded bounds <= 149, <= 170** - L348-351: replaced by exact 118 and 145.
12. **Round 20's search for a spectral gap** - L373-375: "K nilpotent means the tropical spectral radius is -inf ... which is why round 20's search for a spectral gap found none (R35/R36)." Class (ii) (explained by nilpotency).

## f. LOOSE ENDS

1. L25 and L379-382: "Prior-art check: not yet checked (agent without web access)"; six suggested searches listed. Not done in this document.
2. L154-155: "The identity itself is NOT yet kernel-checked; at a fixed machine it is a finite integer statement and is a natural Formalist target." Also L22-25, the converse direction.
3. L360-361: "the remaining task is a CLOSED FORM for h (or for a bounded-state super-solution) valid at every machine."
4. L364-365: "the open part is producing (or soundly over-approximating) the dictionary without a period scan."
5. L366-368: "the pruned-IE exact pattern counter (R43, `research/qualrun_zerocert.py`) decides one tuple by CRT arithmetic with no scan, and only the tuples whose window sum could exceed F + q' need deciding, which is a small set." Offered as the route; not carried to a general statement here.
6. L254-256: "(Honest: the oracle is the dumped realised set, so this SIZES the obligation rather than discharging it without a scan; and the refinement is greedy, so 6,395 is an upper bound for that strategy.)"
7. L20-22: "the recipe is generic: at any machine with a Q_J = 0 the tail function unfolded to depth J-2 is a potential and (C3)'s cases are that machine's own spectrum ladder." Exhibited only at 19->23.
8. L369-370: "Ziller-Morack Conjecture 6 / h_2 growth: the per-prime increment is a longest path in an automaton of size O(n); the growth question becomes a bound on that path."
9. L371-372: "Jacobsthal g(n): the one-residue analogue is the same construction with a single tooth (no alternation), where K is a partial map with the SAME nilpotency question."
10. L264-267: "for any sieve whose per-prime strike pattern has a finite-state grammar, the one-prime increment of the maximal gap is a max-plus closure and the increment law has a dual-certificate form."

## g. CONSTRUCTION ARGUMENTS

1. **Every new gap is a merge of a killed run** - L125-127: "By the merge law, every gap of M + q' is either a gap of M or the merge of a MAXIMAL run of k >= 1 consecutive M-openings o_i, ..., o_{i+k-1} all killed by q'. Its length is d_{i-1} + (d_i + ... + d_{i+k-2}) + d_{i+k-1}."
2. **Killed neighbours sit on the two teeth** - L127-131: "Two consecutive killed openings sit on teeth {+-c} mod q', so their spacing is 0 or +-2c mod q' (T2), i.e. the interiors qualify; and the class transitions are forced (T3): +2c only from -c, -2c only from +c, 0 keeps the tooth. Hence the run is exactly a K-path of length k-1".
3. **Every legal path is realised** - L133-136: "q' is coprime to the old period, so among the q' CRT copies of the old period inside the new period there is one in which o_i ≡ s·c (mod q'); by T3 the whole path is then killed, so the k openings are all deleted and the new gap containing them is AT LEAST L(i) + (K^{k-1} (x) R)(i,s)."
4. **Old gaps never win** - L138-139: "The k = 1 layer already gives F_2(M) >= F(M), so surviving old gaps never attain the maximum."
5. **The star carries no arity** - L36-39: "A Kleene star is by construction a statement about all orders at once, so the arity never appears in the statement; it appears only as the number of terms that happen to be nonzero".
6. **The automaton exists because of the alternation** - L119-120: "the merge law makes the automaton exist at all (the T3 alternation is what makes K a partial map rather than a general graph)".
7. **Certificate** - L75-76: "any super-solution of (C1)-(C2) dominates K* (x) R entrywise, by induction on the star." L141-144 repeats it.
8. **History abstraction is sound** - L202-203: "Every real chain maps to an abstract walk of the same weight, so the class-level closure is a SOUND upper bound on F(M+q') at every m". L197-200: "Because the gap value now lives in the state, three things become exact".
9. **Corridor cannot size a gap** - L261-262: "the corridor constrains where a gap sits, never how big it is (X11, X13, in their sharpest form yet)." This is where the machine-free line stopped.
10. **Attainment** - L296-303: "The joint period of M + q' is P(M) q' with gcd(P(M), q') = 1, so some translate x + jP(M), jP(M) = r (mod q'), is a window of M with the same gaps in which gear q' blocks EVERY interior. No opening of M + q' then lies strictly between x_0 and x_J, so the gap of M + q' containing that interval is at least x_J - x_0".
11. **Depth cap without a depth bound** - L311-314: "every real legal window maps to an A_4 walk of the same weight, so the A_4 CLOSURE is an upper bound on max_J Q*_J over ALL J at once, and A_4's layer vector TERMINATES, which rigorously caps the depth".
12. **Where the (D) argument stops** - L343-347 and L360-365: the criterion equals F(M+q') exactly, so "no proof can be obtained by exploiting looseness in the criterion"; "the remaining task is a CLOSED FORM for h ... valid at every machine"; "the open part is producing (or soundly over-approximating) the dictionary without a period scan."
13. **Nilpotency of the two summands** - L80-83: "the second summand is nilpotent of index 2 and the first of index F(M). The index of the sum is therefore not bounded by any function of the two indices".

---

# 5. docs/novel/layered-erdos-rankin.md - lines 1-453

Status as written (L3-13): "Round 25 (harvester): the construction and its bookkeeping. **Round 26: WRITTEN OUT WITH CONSTANTS - it is a proof.**"; "**the asymptotic statement is proved and the leading constant is explicit.** What is NOT delivered is a numerically written-down threshold `x_0`".

## a. OBJECTS

1. **j_k(m), the k-class Jacobsthal function** - L17-19: "the longest run of consecutive integers that can be covered by choosing at most `k` residue classes modulo each prime `p | m` (one class only at p = 2)."
2. **Coordinates** - L23: "`x = p_n`, `A = log x`, `B = log A`, `C = log B`."
3. **c_1 and Pi(t)** - L27-33: "c_1 be any constant for which the twin count satisfies pi_2(t) <= c_1 t/(log t)^2 for all t >= t_1"; "Pi(t) = 2 C_2 t/(log t)^2 = 1.3203236 t/(log t)^2".
4. **The restated covering quantity** - L193-194: "j_2(P(x)) - 1 = the longest interval coverable by <= 2 arbitrary classes mod each odd p <= x, and one class mod 2."
5. **Parameters** - L198-203: "L := B (the split point is x/L); P := A^3 (small-prime cut; log P = 3B); u := theta B / C, theta = 2 + 4(log C + 1)/C -> 2; z1 := x^(1/u) (medium-prime cut ...); y := K x A^3 C^2 / B^4 (the interval length ...); sigma := log P/log z1 = 3 theta B^2/(A C)".
6. **The four layers** - L210-213: "LAYER 1 class 0 mod p for p = 2 and for p in [3,P) u (z1, x/L]; LAYER 2 class -2 mod p for p in [3,P) u (z1, x/L]; LAYER 3 two classes, chosen greedily, at each p in [P, z1]; LAYER 4 two classes, used for matching, at each p in (x/L, x]".
7. **Survivor sets T, S_0, S_2** - L228-230: "T = {n <= y : n and n+2 both prime}, S_0 = {n <= y : n z1-smooth}, S_2 = {n <= y : n+2 z1-smooth}."
8. **Sigma** - L262: "Sigma := prod_{P<=p<=z1} (1 - 2/p)".
9. **The capacity condition (\*)** - L277: "Sigma ( |T| + |S_0| + |S_2| ) <= 2(pi(x) - pi(x/L))."
10. **R** - L282: "`R := A^2 rho(u_y)`", with `rho` Dickman's function and `u_y = log y/log z1` (L238-240).
11. **The extreme-value model** - L304-305: "The `~2.56 z (log z)^2` extreme-value model is the largest gap in a RANDOM set of density `prod(1-k/p) ~ 1/A^k`".
12. **(P3)** - L370: "is `h_2(P(z)) = O(z (log z)^a)` for some `a`?"
13. **FKMPT's system** - L78-79 (quoted from their Remark 7): "a two-dimensional system in which I_p = {0 (mod p), 2 (mod p)} for all primes p."

## b. EXACT LAWS (with stated status)

1. **Theorem (P2')** - L27-30: "j_2(P(x)) >= ( 1/(18 c_1) + o(1) ) * x A^3 C^2 / B^4". Status L152-154: "**PROVED (round 26).** ... every ingredient is standard, unconditional and cited; the assembly is asserted numerically in `research/j2_layer_proof.py` sections A-E." Constants L35-44: 0.0127524 (Lichtman 2024), 0.0123774 (Wu 2004), 0.0052597 (Selberg; Riesel-Vaughan, "effective for t >= e^42"); "**the headline constant is 0.0127524**".
2. **Consequences** - L46-48: "any bound h_2 = O(z (log z)^a) forces a >= 3; and the round-24 extreme-value model ~2.56 z (log z)^2 is NOT a ceiling (it is exceeded by a full log)."
3. **General k** - L50-53: "j_k(P(x)) >= ( k/((k(2k-1))^k c_1^(k)) + o(1) ) * x A^(2k-1) C^k/B^(2k)"; "same proof".
4. **Restatement** - L186-194; "round 23, brute-forced at z = 3,5,7" (L184), "against the known values 6, 18, 30" (L22).
5. **Parameter inequalities** - L205-206: "`P < z1 < x/L`, `u > 1`, `y > x`, and `L y/x = K A^3 C^2/B^3 < P` - all four asserted in the gate."
6. **Layer bookkeeping** - L215-218: "Every prime `<= x` is used in exactly one layer, and no prime is given more than two classes. Layers 1 and 2 collide only where `p | 2` ... so **the shift c = 2 costs nothing**".
7. **Survivors are twins-or-smooth** - L228: "survivors subset T u S_0 u S_2"; argued L222-226; "Checked exactly ... at five parameter sets in `j2_layer_proof.py` section B: **0 violations**" (L232-233).
8. **The two counts** - L237-238: "|T| <= pi_2(y) <= c_1 y/(log y)^2 <= c_1 y/A^2 (Brun/Selberg); |S_0|+|S_2| <= 2 Psi(y+2, z1) <= 3 y rho(u_y)". By citation (Hildebrand; elementary `rho(v) <= 1/Gamma(v+1)`).
9. **Greedy lemma** - L250-256: "some two DISTINCT classes mod `p` contain together at least `2N/p` elements." Proved; "It does not merely survive - it is **exact**, with no `O(N/p^2)` loss" (L258-259); gate section A "exact, 40,000 random distributions" (L446).
10. **Sigma bound** - L262-267: "<= ( prod (1-1/p) )^2 = sigma^2 (1 + O(1/log^2 P)) by Mertens with Rosser-Schoenfeld's explicit error".
11. **Layer 4 capacity** - L271: "2(pi(x) - pi(x/L)) >= (2x/A)(1 - 1.1/B) (Dusart)".
12. **Solving (\*)** - L284-296: "K <= 2 (1 - 1.1/B) / ( 9 theta^2 M ( c_1 + 3 R ) ), M -> 1"; "`R -> 0` **iff `theta > 2`**, and `theta = 2` exactly fails"; "K -> 2/(9 * 4 * c_1) = 1/(18 c_1)." Gate: "tabulates `K` against `C` up to `C = 10^6` and asserts monotone convergence to within 0.006% of `1/(18 c_1)`" (L298-299).
13. **Calibration at k = 1** - L168-173: "it returns `j(P(x)) >= (1+o(1)) x A C/B^2`. Rankin's proved theorem in these coordinates is `(e^gamma + o(1)) x A C/B^2` ... **a factor 1.781 BELOW the classical constant for the classical case**".
14. **The small-prime cut is forced** - L318-324: "`P` must exceed `L y/x`, which is of order `A^(2k-1)`. So `P = A^5` is admissible only for `k <= 3` ..., and is **INADMISSIBLE for k >= 4**"; L66-68: denominator improved "to `(k(2k-1))^k` - a factor 2.778 at k = 2".
15. **Comparison with FKMPT Remark 7** - L92-110: their trivial bound "is `>> z log z`"; "`x A^3 C^2/B^4` over `x A` is `A^{2-o(1)}` - asserted numerically"; pigeonhole on the sifted set "gives only `>> A^2 = (log x)^2`". "all three asserted arithmetically in the gate, section F0" (L90).
16. **(P3) lower constraint** - L375-377: "**`a >= 3` is forced** ... and `a >= 2k-1` for the general `j_k`."
17. **Finite-z boundary** (measured, round 25) - L164-165: "the parameterisation admits no choice at all below `log x ~ 300`."
18. **Pre-registration** - L450: "G (pre-registration scored: PR1-PR5 all confirmed)".
19. **Twin-constant normalisation** - L55-61: Selberg's 8 "multiplies the FULL singular series `2 C_2`"; Lichtman Theorem 1.2 "`pi_2(x) <~ 3.29956 Pi(x)`"; history "Selberg 8, Bombieri-Davenport 4, BFI 3.5, Wu 2004 3.39951".

## c. UNEXPLAINED REGULARITIES

1. L62-63: "by coincidence, its wrong value 5.2813 is exactly Bombieri-Davenport's 1966 constant, which is why nothing looked odd." Called a coincidence in the text.
2. L175-177: "Round 25 could only check the SHAPE (residual spread 0.072 over eight decades)". Stated as a measurement, no further account.

## d. OWNER'S WORDS

None. (First-person statements at L72-73 "I then read first-hand" and L437-441 "re-read first-hand by me" are the harvester lane's.)

## e. CLOSINGS

1. **"nobody appears to have asked what happens with two classes per prime"** - L87-89: "is NOT safe and is withdrawn." Class (iii): closed on an outside source, quoted in full at L76-85 (FKMPT Remark 7).
2. **Twin-prime-gap corollary** - L110-113: "**no twin-prime-gap corollary may be claimed** - one would be weaker than an argument FKMPT call trivial"; L157-159. Class (iii).
3. **Novelty of the order z log z for (P1)** - L94-98: "the ORDER `z log z` for this exact system is in print (2018-2022) as trivially available." Class (iii).
4. **The round-24 extreme-value model as a ceiling / "a truth"** - L303-308: "**THE ROUND-24 GROWTH MODEL IS NOT AN UPPER BOUND**"; "The sandwich must read \"a lower bound the data cannot separate from the models\", never \"a truth\"." Class (ii) (the theorem of section 1).
5. **Round 25's status line** - L12-13: "(\"asymptotic bookkeeping, NOT a written-out proof\") is superseded by section 3 below." Closed as proved.
6. **Round 25's general-k constant (5k)^k** - L318-324: "its printed CONSTANT `(5k)^k` does not [stand], for `k >= 4`." Class (ii): "`P` must exceed `L y/x`, which is of order `A^(2k-1)`."
7. **First-draft c_1 = 8 C_2** - L55-62: "**The first draft was a factor of two too good**". Closed against Lichtman's paper read first-hand.
8. **theta = 2** - L291-292: "`theta = 2` exactly fails: the bracket is then `+2(log C + 1 - log 2)/C > 0` and the smooth term swamps the twin term." Class (ii).
9. **A written-down x_0** - L10-12 and L337-339: "the `o(1)` decays like `(log C + 1)/C` ..., so an honest `x_0` is not writeable." Closed with that reason.
10. **Finite-z content of this parameterisation** - L164-166: "Round 25 measured that the parameterisation admits no choice at all below `log x ~ 300`." Class (i) by reference to the round-25 measurement (no instance quoted here).
11. **Any kernel check** - L163: "The statement is asymptotic; there is nothing finite in it."
12. **FGKT/Maynard-strength version** - L326-333: "Its `k = 2` analogue would need many TWINS in a single residue class, i.e. a LOWER bound for twin primes: precisely the parity barrier. So the layered construction can be unconditional or it can be FGKT-strength, not both". Class (iii) (the parity label; no refuting instance).
13. **(P3)** - L382: "**Price.** NOT REACHABLE, and the reason is structural, not effort"; L396-397: "**(P3) is strictly harder than an open problem of Erdos's that has been unmoved since 1978, and this lane will not attempt it.**" Class (iii).
14. **The general-k shift set** - L345-349: struck through, "**ANSWERED IN ROUND 27** ... **The answer is that it costs nothing.**" Class (ii) (argument at L350-361).
15. **FKMPT Theorem 1 as applicable to this system** - L137-139: "Our system is TWO-dimensional, so their theorem does not apply to it - which is what their own Remark 7 says."

## f. LOOSE ENDS

1. L339-341: "Whether a DIFFERENT parameterisation gives a finite-`z` statement is open and would be genuinely useful".
2. L342-344: "**The exponent 4 of `loglog`.** `4 = 2k`; it comes from `sigma ~ B^2` and is not optimised." Also L161-162: "Optimality of `(loglog)^4` or of `1/(18 c_1)`" not delivered.
3. L174-175: "(The shortfall is the crude greedy and the elementary `rho <= 1/Gamma` bound, both known to be improvable.)"
4. L361-364: "which admissible tuple minimises `c_1^{(k)}` (equivalently the singular series `S(E)`)?"
5. L365-366: "**The upper side of the family.** Is `j_k << x A^{2k-1+eps}`? At `k = 1` this is Iwaniec's territory and open".
6. L378-380: "**The matching conjecture is now sharp and falsifiable**: `h_2(P(z)) = z (log z)^{3 + o(1)}` ... That is a statement someone can attack from either side." (jk-growth-discriminator.md measures against it; not picked up inside this document.)
7. L425-427: Maier-Pomerance's idea "worth naming in the paper so a referee does not confuse them." No record here that it was done.
8. L412-414: FKMPT Remark 7 "must appear in the paper's related-work section, quoted." (j2-upper-bound.md L1435 records "FKMPT Remark 7 quoted and addressed | DONE"; no paper text is in this document.)
9. L439-441: "Items I did not re-read myself are labelled as such in `docs/proof-search/harvester.md` section 10."

## g. CONSTRUCTION ARGUMENTS

1. **The restatement** - L186-191: "Killing `n` requires `p | n` or `p | n+E` for some `p | m`, so the killed classes mod `p` are `{-t, -t-E}` ... By CRT `t` and `E` may be prescribed independently at every prime, so `{-t, -t-E} mod p` realises **any ordered pair of classes mod each odd p**, and at `p = 2` (where `E` is even) a single class."
2. **What a split-range class buys** - L117-121: "class 0 on a SPLIT range `[2,P) u (z1, x/L]` delivers survivor density ~1/log y where its Mertens entitlement is only O(1) - a full log of \"non-independence\" gain - while leaving the middle range `[P, z1]` free for a greedy sparsification."
3. **The second layer** - L123-127: "the second layer is a SHIFTED Eratosthenes (class -2 instead of class 0), the joint survivor set is the set of TWIN primes rather than the primes, and the gain is another full log - because Brun's upper bound for twins is a log stronger than Chebyshev's for primes."
4. **The shift costs nothing** - L216-218: "Layers 1 and 2 collide only where `p | 2`, i.e. only at `p = 2`, where the paired problem has one class anyway".
5. **Twins-or-smooth** - L222-226: "If some `q | n` with `q > x/L` then `n/q <= yL/x < P`, and `n/q` is `P`-rough, so `n/q = 1` and `n` is prime. Otherwise `n` is `z1`-smooth."
6. **Unconditional because only an upper bound is used** - L245-246: "**Only an UPPER bound for twins is used.** That is the whole reason the construction is unconditional and parity-free."
7. **Greedy lemma** - L253-256 (two largest class counts).
8. **Matching** - L273-275: "Each of the `2(pi(x)-pi(x/L))` classes is set to `n mod q` for a distinct remaining survivor `n`".
9. **theta must exceed 2** - L291-294 (quoted under e.8).
10. **P is forced** - L319-320: "`P` must exceed `L y/x`, which is of order `A^(2k-1)`."
11. **Model vs maximum** - L304-306: the model "is the largest gap in a RANDOM set ...; `j_k` is a MAXIMUM over choices, and at `k = 2` this construction exceeds the model by a log."
12. **One log per layer** - L310-314: "Each class spent as a split-range Eratosthenes layer converts an `O(1)` Mertens entitlement into a full log of thinning. At `k = 1` the survivors to be matched are PRIMES ...; at `k = 2` they are TWINS ... - one log fewer, and that log is exactly Brun's."
13. **Where the construction stops** - L326-333: it "IS PARITY-FREE *BECAUSE* IT STOPS AT RANKIN LEVEL"; the stopping line is L329-331: "Its `k = 2` analogue would need many TWINS in a single residue class, i.e. a LOWER bound for twin primes: precisely the parity barrier."
14. **(P3) cannot be easier at k = 2** - L389-390: "`j_2 >= j` (the collapse transfer, `b - a = p#`), so a polylog bound for `j_2` implies one for `j`."
15. **Pigeonhole on the sifted set** - L106-110: "the SIFTED SET of the covering problem has density `~1/A^2` inside its period, so the same pigeonhole gives only `>> A^2 = (log x)^2`, which this theorem beats by a full power of `x`."
16. **Collisions lie below P** - L353-359: "A collision `E_i ≡ E_j (mod p)` then needs `p | E_j - E_i` ... every colliding prime lies **below** `P`, inside the Eratosthenes layers, where a collision merely means two layers coincide and uses *fewer* than the `k` available classes".

---

# 6. docs/novel/legal-word-length-mechanism.md - lines 1-93

Status line (L3-4): "Round 30 (mechanic), 2026-09-03. Status: MEASURED (exact censuses, exact CRT decisions, one independent-letter model used as an instrument, no proof)."

## a. OBJECTS

1. **The machine and the slot line** - L8-9: "a sieve machine M = {gears 5..M} acting on the slot line (slot k = the pair 6k-1, 6k+1; gear q blocks k iff k = +-6^{-1} mod q)".
2. **Legal letter** - L9-10: "a gap value v is a LEGAL LETTER for g if v mod g is 0, +d or -d with d = 2*6^{-1} mod g".
3. **Legal word** - L10-12: "a word of consecutive gaps of M is LEGAL if every letter is legal and the nonzero classes strictly alternate (padded letters, class 0, are transparent)."
4. **L_g(M)** - L12-15: "the length of the longest legal word that occurs as consecutive gaps of M; it equals A_kill(M -> g) - 1 (the largest number of consecutive M-openings one phase of g deletes, minus one) and J_max(M) - 2 (the depth beyond which the word-legal spectrum Q*_J is empty)."
5. **The naive counting model** - L18-19: "N = prod(q-2) gaps, each in the three classes with probability 3/g, independent".
6. **The refined independent-letter model** - L20-23: "Replacing 3/g by the REAL class densities of the legal alphabet in M's exact gap histogram ... and adding the alternation transfer matrix (growth rate p0 + sqrt(p+ p-))".
7. **The realisability CSP and its two halves** - L38-39: "open constraints: the teeth of the open points; cover constraints: every interior slot blocked".
8. **The cover-only relaxation** - L39-40: "Relaxing ALL open constraints - asking only whether any slot of M blocks the punctured interior".
9. **occ(q'; M)** - L84: "the counted padded-gap census occ(q'; M) that Constructor named".

## b. EXACT LAWS (with stated status)

All measured; L68: "No proof of either half."

1. **Identity of the three quantities** - L12-15: L_g(M) "equals A_kill(M -> g) - 1 ... and J_max(M) - 2". Checked L63-65: "V2 = D_g - 1 asserted against anchor235/chain_depth.py at g = 7..29 and against the recorded A_kill values at every next-prime cell by research/gate_mechanic_r30.py section C".
2. **Naive model against truth** - L19-20: predicts "8 at m29, 9 at m31, 10 at m37, 13-18 at m47 - where the truth is 3, 3, 2, 4."
3. **Refined model against truth** - L23-25: "brings the independent model to 3.7, 4.0, 4.0 at m29, m31, m37 - within one unit of the truth at every scanned machine."
4. **Window counts, real / model** - L27-32: "for gear 31 on m29 the counts are 8.02e6 / 8.02e6, 13,000 / 15,100, 4 / 279 at lengths 1, 2, 3; for gear 37 on m31 (full lower period, 6.2e9 gaps) 1.148e8 / 1.15e8, 70,964 / 175,000, 216 / 1,610, 0 / 2.5; for gear 41 on m37 the model predicts 3,900 legal 3-windows and there are none, and already the 2-windows are 27 against 10,500 on a 1% sweep".
5. **Gear 41 on m37, 2-words** - L31-32: "every realised 2-word carries the padded letter 41; the pure alternation (14,27) is unrealised".
6. **Extensions are refuted** - L36-37: "Every one-letter extension of a longest legal word is refuted".
7. **Cover-only verdicts** - L39-43: "the extensions are still refuted at every machine 19..37 examined, except the pure alternations, which survive the cover half and are killed by gears 5 and 7 jointly through their open constraints (the corridor mod 35)." Cross-check L65-66: "cover-only verdicts re-derived by a direct period scan at m19 and m23".
8. **Screens** - L75-77: "The word vehicle's free screens (alphabet, spectrum caps, phase saturation at every gear) are exactly one length too generous at 7 of 8 machines."
9. **Measurement coverage** - L61-63: "exact cyclic scans at m11..m29, the machine-31 full lower period streamed from the machine-29 memory map, a 12-of-1147-chunk deliberate partial at m37".

## c. UNEXPLAINED REGULARITIES

1. L24-25: the refined independent model is "within one unit of the truth at every scanned machine." No proof.
2. L32-34: "The last unit or two of L are decided by an arithmetic collapse of occurrence counts (a factor 8-400 to infinity) that no density sees." The attribution (to the cover half) is measured, not proved.
3. L39-43: cover-only refutation holds "at every machine 19..37 examined, except the pure alternations". No proof.
4. L41-43: the pure alternations "are killed by gears 5 and 7 jointly through their open constraints (the corridor mod 35)". Measured.
5. L75-77: the screens "are exactly one length too generous at 7 of 8 machines." The eighth machine is not named and no account is given.
6. L20: the truth sequence "3, 3, 2, 4" (m29, m31, m37, m47) is not monotone; no account given.
7. L31-32: at gear 41 on m37 "every realised 2-word carries the padded letter 41".

## d. OWNER'S WORDS

None.

## e. CLOSINGS

1. **The naive counting model for the length** - L18-20. Class (i): it "predicts longest runs of order ln N / ln(g/3) - 8 at m29, 9 at m31, 10 at m37, 13-18 at m47 - where the truth is 3, 3, 2, 4."
2. **Any density model for the top count** - L26-34. Class (i): "4 / 279", "0 / 2.5", "the model predicts 3,900 legal 3-windows and there are none"; conclusion "an arithmetic collapse of occurrence counts ... that no density sees."

## f. LOOSE ENDS

1. L68: "No proof of either half."
2. L83: "Whether L(M) = A_kill(M -> q') - 1 is bounded (the project's crux)".
3. L83-85: "the size of the counted padded-gap census occ(q'; M) that Constructor named; the deletion-ladder / increment-law slack."
4. L72-75: "the target \"(B) L(M) bounded\" splits into a histogram statement (the class densities of the legal alphabet - three to six gap sizes - fall with the machine like the letter frequencies do) and a one-unit arithmetic collapse; a bound on L needs the first and then the cover half for the last unit." Neither part is taken further here.
5. L43-45: the cover-half reading - "their blocked pattern does not occur in M at all (an F_J-type statement about M's blocked runs)" - is named and not pursued.
6. L90-93: "Not yet checked (no web access in the lane)"; search terms listed.
7. L62-63 and L31: m37 rests on "a 12-of-1147-chunk deliberate partial" / "a 1% sweep"; m47 has a naive prediction and a truth (L20) but no refined-model value (L24 lists m29, m31, m37 only).

## g. CONSTRUCTION ARGUMENTS

1. L8-12: the gear's two teeth fix the legal alphabet - "gear q blocks k iff k = +-6^{-1} mod q" gives letters "0, +d or -d with d = 2*6^{-1} mod g" and "the nonzero classes strictly alternate".
2. L21-22: "the legal values are 3-6 specific gap sizes whose frequencies are far below 3/g".
3. L36-39: "Every one-letter extension of a longest legal word is refuted, and the refutation can be attributed to the two halves of the realisability CSP".
4. L43-45: "So the words that would lengthen L die because their blocked pattern does not occur in M at all (an F_J-type statement about M's blocked runs), or, for the alternation only, because of the corridor." The argument stops at L68: "No proof of either half."

---

# 7. docs/novel/literal-cap.md - lines 1-166

Status (L63-70): "KERNEL-CHECKED (the cap <= 6, the class reduction, the sharpness set, and - since round 20 - the FULL per-class cap table both ways ...); SCRIPT-VERIFIED (the confirmation against every prime q' <= 5000, 0 mismatches)."

## a. OBJECTS

1. **Slot** - L13: "Slot k = the pair (6k-1, 6k+1)."
2. **Gear and teeth** - L13-15: "Gear (prime) q >= 5 blocks slot k iff k = +-u' (mod q) with u' = round(q/6) (equivalently k = +-(6^{-1}) mod q) - the gear's two \"teeth\"."
3. **Machine M_y** - L15: "The machine M_y runs gears 5..y".
4. **Corridor mod 35 / exposed set E** - L15-17: "the 15-element exposed set E = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33} of residues mod 35 left twin-eligible by gears 5 and 7 (15 = (5-2)(7-2))."
5. **Literal link** - L17-18: "a literal link connects two kills of gear q' at spacing s = 2u or q'-s (mod q') - opposite teeth - with the letters alternating".
6. **Literal chain** - L18-20: "a maximal run of such links all of whose members lie in E mod 35 (they must: every opening is exposed)." Plain form L6-8: "a run of consecutive kills built purely from the gear's own two teeth - each step of the run moves by the exact tooth spacing, with no padding."
7. **Tooth walk** - L24-26: "wpos t s r ph i = (r + ((i + ph) / 2) * t + (if (i + ph) % 2 = 1 then s else 0)) % 35 with t = q' mod 35, s = sOf(q' mod 210) = (2u) mod 35, base residue r, phase ph in {0,1}."
8. **capC(c), the per-class cap** - L65-67.
9. **Padded link / padded run** - L54 and L91: "a padded link (a gap >= q' in M)"; "Padded runs (spacing 0 mod q', cost >= q' in M)".

## b. EXACT LAWS (with stated status)

1. **`no_run_seven`** - L27-28, L73-75: "for every c < 210 with gcd(c, 210) = 1, every r < 35 and both phases, the walk has NO run of 7 consecutive members inside E". Kernel ("Kernel `decide`; no `native_decide` anywhere in the ledger"), proofs/LiteralCap.lean.
2. **`literal_chain_le_six`** - L28-30, L78: "any literal chain of walk members that are all Exposed has length L <= 6 ..., with NO upper bound on q'." Kernel.
3. **`cap_six_classes_sharp`** - L30-31, L79: "the classes admitting a 6-run are exactly {37, 53, 83, 127, 157, 173} mod 210". Kernel.
4. **`s_eq` (class reduction)** - L76-77: "`(2 * u) % 35 = sOf (q % 210)` under `6*u + 1 = q or 6*u = q + 1`, so the walk data depends on q' mod 210 only." Kernel.
5. **Full cap spectrum** - L35-36: "cap 2 3 4 6 / #cls 24 4 14 6". Kernel since round 20 (L63-69): "`LiteralCapTable.cap_table_maximal` / `cap_table_realized` ... `literal_chain_le_capC` ... `cap_two/three/four/six_classes`, `no_cap_five`, `cap_spectrum_counts` pin the census {2:24, 3:4, 4:14, 6:6} as kernel theorems - standard three axioms".
6. **Script confirmation** - L70: "against every prime q' <= 5000, 0 mismatches".
7. **Generic walks are not capped at 6** - L45-47: "over all 1225 (t, s) pairs mod 35 the run spectrum is {2, 3, 4, 5, 6, 8, 10, 140} (formalist verdict 5 - \"cap <= 6 for ALL (t,s) pairs mod 35\" is FALSE)."
8. **Fuel census against caps** - L52-54: "measured k_max 2, 2, 3, 2, 4 against caps 2, 2, 4, 3, 4 - saturated at gears 17, 19, 31"; "forbids literal k = 5 at q' = 31".
9. **Part (B)** - L98-99: "literal span <= 5 letters, span < (10/3) q' - is fully kernel-checked and universal".
10. **Fuel bound** - L101: "k_max <= cap(q' mod 210)".
11. **Polignac generalisation** - L103-104: "the same statement over every even gap d is the Polignac cap (docs/novel/polignac-cap.md), ceiling 12."
12. **Build facts** - L72: "`proofs/LiteralCap.lean` (round 13, 998 jobs, zero sorries)"; axiom footprint L80-82.

## c. UNEXPLAINED REGULARITIES

1. L8-11 and L35-36: the cap takes only the values 2, 3, 4, 6 over the 48 classes (24 / 4 / 14 / 6), and never 5 (`no_cap_five`, L67). Established by finite kernel computation; no structural reason is written.
2. L30-31: the ceiling is attained at "exactly {37, 53, 83, 127, 157, 173} mod 210". No reason given for these six classes.
3. L45-49: generic (t, s) walks reach runs of 8, 10 and 140, the coupled ones stop at 6 - "The restriction to invertible classes mod 210 - i.e. the arithmetic linking t and s through u' = round(q'/6) - does real work." What that work is, is not derived; the document rests on the 48 x 35 x 2 x 7 check (L40-41).
4. L52-54: measured k_max equals the cap at gears 17, 19, 31 and is below it at the other two listed gears (3 against 4, 2 against 3). No account of which gears saturate.

## d. OWNER'S WORDS

None. (L86 quotes the statement's provenance, "constructor R20 (\"Literal chains have at most 6 members, for every gear, forever\")" - a lane, not the human.)

## e. CLOSINGS

1. **"cap <= 6 for ALL (t,s) pairs mod 35"** - L46-47: "is FALSE". Class (i): "over all 1225 (t, s) pairs mod 35 the run spectrum is {2, 3, 4, 5, 6, 8, 10, 140}".
2. **"killed runs are bounded by 6"** - L90-93: "the cap covers LITERAL chains only. Padded runs (spacing 0 mod q', cost >= q' in M) escape it; their count is bounded only by budget arithmetic + the onset gate. Any statement \"killed runs are bounded by 6\" would be FALSE." Closed by the scope caveat (cited to "X14 and lateral withdrawal 9"); the padded side is left to "budget arithmetic" (the brief's class (iv) wording).
3. **Literal k = 5 at q' = 31** - L53-54: "forbids literal k = 5 at q' = 31". Class (ii) (kernel cap table).
4. **Reading the cap as a pigeonhole/density fact** - L44-45: "The bound is NOT the trivial pigeonhole/density fact it superficially resembles." Supported by closing 1's instance.
5. **Reach of the result** - L114-116: "the cap is proven infrastructure for the tolerance/route factorisation ((A)/(B) closed, (D) open). It does not itself touch infinitude."

## f. LOOSE ENDS

1. L120-121: "The word-list enumeration as a function of q' mod 210 (part (A)) is computed but not yet kernel-checked - the named open formalisation target 1 in the formalist ledger." (L115 in the same section writes "(A)/(B) closed".)
2. L99-100 and L115: "the sole open part (D) inherits a finite, pinned word list per step (<= 6 words, from q' mod 210 alone)".
3. L91-92: padded runs - "their count is bounded only by budget arithmetic + the onset gate."
4. L117-119: "Hardy-Littlewood k-tuple admissibility: the cap refines the local admissibility count ... into a dynamic run-length statement the HL framework does not ask for." Not taken further.
5. L108-110: "Relevant to anyone modelling Eratosthenes-sieve merge dynamics (Holt-Rudd style cycle-of-gaps recursions) since it caps a natural class of long-range events in the recursion."

## g. CONSTRUCTION ARGUMENTS

1. L19-20: chain members "must" lie in E: "every opening is exposed."
2. L76-77 with L40-41: the walk data "depends on q' mod 210 only", so "one finite computation (48 classes x 35 bases x 2 phases x 7 steps) settles the behaviour of every prime gear forever."
3. L47-49: "The restriction to invertible classes mod 210 - i.e. the arithmetic linking t and s through u' = round(q'/6) - does real work. So the cap is a property of the coupled arithmetic of q', not of the exposed set alone."
4. L53-54: the cap "forces any longer killed run to buy a padded link (a gap >= q' in M)."
5. L98-100: with (B) universal, "(D) inherits a finite, pinned word list per step (<= 6 words, from q' mod 210 alone)."
6. Where it stops - L90-92: "the cap covers LITERAL chains only. Padded runs (spacing 0 mod q', cost >= q' in M) escape it; their count is bounded only by budget arithmetic + the onset gate."

---

# 8. docs/novel/matrix-formulation.md - lines 1-375

Status (L3-7): "SCRIPT-VERIFIED (every claim below is asserted in `research/matrix_machine.py`, exact integer/rational arithmetic except where a line is explicitly labeled FLOAT). Established round 20 (implementation task, human matrix directive). Prior-art check: done 2026-08-24, per-piece verdicts in section 6."

## a. OBJECTS

1. **V_q** - L21: "For each gear (prime q >= 5), on V_q = Z^q".
2. **D_q** - L23: "D_q = diag(teeth {u, -u}), u = 6^{-1} mod q (blocking projector)".
3. **E_q** - L24: "E_q = I - D_q (exposure projector)".
4. **S_q** - L25: "S_q = cyclic shift, S_q e_r = e_{r+1}".
5. **C_q** - L26-27: "C_q = sum_r a_q(r) S_q^r (circulant of the exposure indicator a_q)".
6. **Perm and the machine-level operators** - L29-36: "CRT identifies Z_P (P = prod q) with the tensor product of the V_q: there is an explicit permutation matrix Perm with S_P = Perm^T ( (x)_q S_q ) Perm ...; E_(M) = Perm^T ( (x)_q E_q ) Perm (machine exposure projector); C_(M) = Perm^T ( (x)_q C_q ) Perm (machine circulant)".
7. **c_q(g)** - L44: "c_q(g) = trace(E_q S_q^g E_q S_q^-g) = (C_q C_q^T)[g, 0]".
8. **B and the blocked-walk operator B S** - L55: "B = I - E_M".
9. **Lift-tensor-delete** - L65-67: "adding gear q' is the operator move E_new = E_P (x) E_q', S_new = S_P (x) S_q' on the P x q' tensor grid - the CRT-recombined period of length P q' is never materialised."
10. **Transfer matrix T** - L71-73: "T[g, w] = coef(w) [sum(w) = g] maps the old machine's word-population vector to the new machine's gap histogram by one exact integer mat-vec."
11. **Word-level matrix H** - L77-79: "the square word-level matrix H (fusion coefficients between words) exactly predicts the new machine's WORD populations, pairs included".
12. **Eigen-scale** - L89-90: "The floor q'-2j-2, normalised (q'-2j-2)/(q'-2), is Harvester's eigen-scale".
13. **Per-gear spectrum** - L94-95: "hat_q(j) = -2 cos(2 pi j u / q)".
14. **Renewal operator R** - L192-193: "the renewal operator R = sum_v G_v".

## b. EXACT LAWS (with stated status)

All script-verified in `research/matrix_machine.py` unless marked; "integer arithmetic throughout ...; floats appear only in the two lines labeled FLOAT" (L140-143).

1. **CRT tensor identities** - L32-39: "all verified as exact integer matrix identities at machine 11 (dim 385) and mod 35."
2. **Open count = trace** - L41-42: "|E(M)| = trace((x)_q E_q) = prod_q trace(E_q) = prod (q-2). Verified == census at machines 11, 13, 17."
3. **Autocorrelation / corridor** - L44-49: "the Wiener-Khinchin identity C_q C_q^T = sum_g c_q(g) S_q^g holds as an exact integer matrix identity - Lateral's three-case law {q-2, q-3, q-4} is the autocorrelation row of the squared circulant. The mod-35 corridor: trace(E_35 S^g E_35 S^-g) = c_5(g) c_7(g) for all g (70/70 exact)".
4. **Depth-sum identity** - L50-54: "sum_j W_j(g) = trace(E_M S_P^g E_M S_P^-g) = prod_q c_q(g) ... Verified exactly against direct window censuses at machines 11 and 13, g = 1..40."
5. **F(M) = nilpotency index of B S** - L55-64: "B S = (x)_q S_q - (x)_q (E_q S_q)"; "Verified by exact matrix powering: dense 385x385 at machine 11 (index 7 = F), sparse exact at machines 13 (index 11) and 17 (index 18); sparse cost 185,782 nnz-ops at machine 17".
6. **Merge law as operator** - L67-70: "F(M+q') = nilpotency index of (I - E_P (x) E_q')(S_P (x) S_q'). Verified at three merge steps: {5,7,11}+13 -> 11, {5,7,11,13}+17 -> 18, {5,...,19}+23 -> 34".
7. **Paired-Holt transfer matrix** - L73-76: "Verified EXACT for every gap value at all four validated rungs ([5,7,11,13]+17, [..17]+19, e=344 +17, and the e=102 one-residue Holt collapse); the diagonal coef((g,)) equals the c-law of item 2 at every value."
8. **Word-level H** - L79-83: "verified for all 150 words of length <= 2 at rung 1, with a closure certificate (zero contributions at source length 9). H is block-triangular by word length (same-length entries are only the diagonal), so its eigenvalues are its diagonal EXACTLY".
9. **Eigenvalue floor law** - L85-88: "coef_diag(w) = q' - #distinct{(t - p) mod q'} >= q' - 2(j+1) (j = word length), with equality iff the j+1 window points are in general position mod q'."
10. **Modal values** (measured) - L89-93: "CONFIRMED attained and modal at lengths 1-3; at length 4 the floor is attained (115 words) but the MODAL value is 8 = floor+1 (118 words)".
11. **DFT diagonalisation** - L94-97: the spectrum "is precisely the eigenvalue list of the circulant C_q of item 2 (FLOAT check < 1e-9 for q = 5, 7, 11, 13 ...)".
12. **Golden characteristic polynomial** - L98-107: "charpoly(C_5) = (x - 3)(x^2 - x - 1)^2" (sympy, exact); "the largest non-Perron |eigenvalue| is phi EXACTLY; phi/3 is an exact eigenvalue ratio, and full character enumeration at machines 35, 385, 5005 finds max non-DC |eig|/DC = phi/3 with multiplicity exactly 2 (gear 5's +-2 mode only; FLOAT, labeled)."
13. **Operation counts** - L170-180: open count "53 diagonal-read ops vs ~170,170 census sieve+scan ops at machine 17 (x3200)"; histogram "x6 ... x11 ... x17 ... x12"; "F by sparse nilpotent powering: 185,782 nnz-ops at machine 17 vs ~1e16 dense-equivalent"; "spectrum: closed form per gear, O(sum q) vs O(P log P) FFT."
14. **Boundary facts (Constructor's round-20 refutations)** - L192-208: R "is a permutation (a single |E|-cycle), eigenvalues roots of unity"; the one-step transfer matrix on gap values "over-predicts deep qualifying runs by GROWING factors (x49 at machine 29 depth 3; size floors x4.4/x12.6/x40 with depth)"; "B = I - (x)E_q is not a Kronecker product"; "The interior condition of window events is a disjunction and does not CRT-factorise (Lateral round 19)".
15. **Cross-check values** - L143-145: "the F ladder 7/11/18/25/34 (k-frame), open counts prod(q-2), the four paired-Holt rungs, the c-law closed form".

## c. UNEXPLAINED REGULARITIES

1. L196-201: the gap-value Markov chain "over-predicts deep qualifying runs by GROWING factors (x49 at machine 29 depth 3; size floors x4.4/x12.6/x40 with depth) ... the machine is MORE anti-correlated than any pair-based spectral bound." No mechanism for the extra anti-correlation is given.
2. L90-93: at length 4 the modal value is floor+1 (118 words against 115). Reason attached: "residue collisions mod q' are generic once window sums pass q'. That correction to \"generic = modal\" is a measured event, not a fit."
3. L104-107: "max non-DC |eig|/DC = phi/3 with multiplicity exactly 2" at machines 35, 385, 5005 (attributed to "gear 5's +-2 mode only").
4. L80-81: the closure certificate "zero contributions at source length 9" - stated without account.

## d. OWNER'S WORDS

1. L5-6: the entry was "Established round 20 (implementation task, human matrix directive)." The directive itself is not quoted anywhere in the document; only this label. Follow-through as written: the whole entry is the implementation - "they are all statements about ONE small set of matrices, and that the matrix forms genuinely OPERATE" (L16-17). What happened: script-verified unification (b.1-b.12); stated limit "Twin prime route: nothing here closes (D)" (L219) and the boundary list L189-208.

## e. CLOSINGS

1. **A spectral gap in the exact operator frame** - L192-195: "NO SPECTRAL GAP in the exact operator frame: the renewal operator R = sum_v G_v is a permutation (a single |E|-cycle), eigenvalues roots of unity - decorrelation is an aggregation phenomenon, and no Perron-Frobenius contraction argument runs on the exact frame." Class (ii) ("Constructor's round-20 refutations, recorded as the boundary, unsoftened", L189-190).
2. **A fixed-order Markov chain on gap values** - L196-200: "THE AGGREGATED CHAIN IS NOT MARKOV ... No fixed-order transfer matrix on gap values carries the anti-correlation law". Class (i): "x49 at machine 29 depth 3; size floors x4.4/x12.6/x40 with depth".
3. **A per-gear factor shortcut for F** - L203-205: "B = I - (x)E_q is not a Kronecker product (blocking is a complement of a product), so the nilpotency index F has no per-gear factor shortcut - the joint space is irreducible there, which is Wall V in operator form." Closed by the structural statement plus the repo's own label "Wall V"; no refuting instance quoted.
4. **CRT factorisation of the interior condition** - L206-208: "is a disjunction and does not CRT-factorise (Lateral round 19); the renewal ladder's 2^|Y| inclusion-exclusion cost stands." Closed by reference to Lateral round 19.
5. **H as a certificate of within-machine suppression** - L201-202: "The H matrix here evolves populations ACROSS machines exactly; it does not certify within-machine joint suppression."
6. **The operator route as a fast route to F(M+q')** - L182-186: "costs 3 P q' element ops per iteration x F(M+q') iterations - the SAME order as sieving the new period; its value is unification and exactness, not speed". Closed on operation count.
7. **"generic = modal"** - L90-93. Class (i): "at length 4 the floor is attained (115 words) but the MODAL value is 8 = floor+1 (118 words)".
8. **Novelty, piece by piece** - L233-234 "PIECE 1 ... VERDICT: KNOWN (standard/folklore)"; L253-254 piece 2 "KNOWN technique / NOVEL* application"; L272-274 piece 3 "KNOWN in substance"; L303-306 piece 4 "KNOWN objects / NOVEL* formulation, elementary"; L322-325 piece 5 "PARTIAL OVERLAP"; L346-349 piece 6 "PARTIAL OVERLAP (Holt, one-residue); the paired delta NOVEL*". Class (iii) (outside names: Good-Thomas, Davis, Wiener-Khinchin, Schemmel, Holt). Overall L371-375.
9. **(D)** - L219: "Twin prime route: nothing here closes (D)".

## f. LOOSE ENDS

1. L214-215: "Holt's p-independent eigenvector import (flagged unused by Harvester) is the named next step." Not picked up in this document.
2. L212-214 and L219-221: "the well-posed spectral question now lives on the word-level H"; "(D)'s remaining content is an eigen/structure statement about H's non-triangular sector at fixed machine - open."
3. L147-150: "Kernel-checkable candidates (finite integer statements): the Kronecker splitting of B S at a fixed machine; charpoly(C_5) = (x-3)(x^2-x-1)^2; C_q C_q^T = sum_g c_q(g) S_q^g per gear; a fixed rung of the word-level H identity." None is recorded as kernel-checked here.
4. L79-80: the word-level H is verified only "for all 150 words of length <= 2 at rung 1".
5. L216-218: "nilpotency-of-BS is an exact operator characterisation of the paired Jacobsthal value; the golden charpoly is a quotable exact constant of the twin sieve." Not developed.
6. L292-294: arXiv:2512.03288 "unrefereed, claim class far beyond its method - flagged, not endorsed".

## g. CONSTRUCTION ARGUMENTS

1. **CRT is a tensor product** - L29-33: "CRT identifies Z_P (P = prod q) with the tensor product of the V_q ... (slot shift = tensor of per-gear cyclic shifts)".
2. **Counts are traces** - L41-42 and L51-52: "prod_q trace(E_q) = prod (q-2)"; "because the trace of a Kronecker product is the product of the per-gear traces."
3. **Blocking is a complement of a product** - L58-61: "B S = (x)_q S_q - (x)_q (E_q S_q) (a DIFFERENCE of two Kronecker products; B itself is NOT a tensor product - blocking is the complement of a product)". L121-124: "why F is a joint-space quantity (the subtrahend factorises, the difference does not)." Stops at L203-205: "so the nilpotency index F has no per-gear factor shortcut - the joint space is irreducible there, which is Wall V in operator form."
4. **Merge without building the period** - L65-67 (quoted under a.9).
5. **Triangularity gives the eigenvalues** - L81-83: "H is block-triangular by word length (same-length entries are only the diagonal), so its eigenvalues are its diagonal EXACTLY".
6. **Floor law** - L85-88 and L91-92: equality "iff the j+1 window points are in general position mod q'"; "residue collisions mod q' are generic once window sums pass q'."
7. **Sparse powering** - L177-179: "the operator has <= one nonzero per column, so exact powering costs O(P) per step".
8. **No contraction on the exact frame** - L192-195 (quoted under e.1). The argument stops there: "decorrelation is an aggregation phenomenon".
9. **The interior is a disjunction** - L206-208 (quoted under e.4). Stops at "the renewal ladder's 2^|Y| inclusion-exclusion cost stands."
10. **H works across machines only** - L201-202 (quoted under e.5).

---

# 9. docs/novel/merge-law-h2-test.md - lines 1-205

Header (L3-8): "Standalone computational test, 2026-08-23. Code: `rust3/src/bin/h2ladder.rs` ... and `research/merge_h2_ladder.py`". One-line answer (L10-15): "**the merge law is exact everywhere it was run - it replicates Ziller-Morack's h_2 at 19 and 23 ... and the twin ladder through F(2,41) = 273 without ever constructing a new period, at 18x to 960x fewer elementary operations than construction - but the h_2 ladder cannot be ridden to p_n = 73, because h_2's maximiser wanders through the middle of the difference family, so exactness needs every class, and the family count grows by a factor q' per rung.**"

## a. OBJECTS

1. **ZM frame** - L23-24: "integers, modulus p_n# (gears 2 and 3 included), paired progressions at EVERY even difference 2e'; h_2(n) = j_2(p_n#)."
2. **Halved frame and F_e(y)** - L25-29: "m = 2n+1 absorbs gear 2, factor 2 on all lengths. For reduced difference e, gear q in {3, 5, ..., y} blocks position n = 0 and n = -e (mod q). F_e(y) = max cyclic gap of the survivors, and h_2 = 2 * max over ALL e of F_e(y)."
3. **Twin slot frame, F_slot, F_adjacent, F(2,y)** - L31-34: "the e = 1 class only. Gear 3 confines the e = 1 survivors to one class mod 3, so F_1 = F_adjacent = 3 * F_slot, where slot k = (6k-1, 6k+1), gears 5..y, gear q blocks k = +-u (mod q), 6u = 1 (mod q). The corpus's F(2,y) is F_adjacent."
4. **The scanner and the chain condition** - L43-47: "Adding a coprime gear q' deletes, per lap, the openings whose positions lie in a two-element residue set {c, c+s} mod q' ... a run of consecutive openings is deleted together in some lap iff its positions all lie in one such set (the chain condition, exact)."
5. **Tooth separation s** - L47-49: "**e mod q'** in the halved frame (teeth {0, -e}; s = 0 when q' | e, the collapsed one-tooth case), **2u mod q'** in the slot frame (teeth {u, -u})."
6. **Merge path / construction path (operation counts)** - L76-80: "**merge path** = generation visits ... + scanner pushes ... + base-word sieve strikes and cells ...; **construction path** = sieve strikes (teeth per gear x P/q, summed over gears) + P cells scanned to read off the gaps."
7. **The difference family and its class count** - L116: "the class count is P(y)/2"; the rungs carry "127,628 classes", "2,424,932 classes", "55,773,217 classes" (L92-94).
8. **Elite lift** - L99 and L108-109: "the round-17/20 elite lift reached only h_2(19) >= 222"; "the r20 lift's best, e = 1,335,364 from a 17-champion with F = 96, reached only 111".
9. **Maximiser persistence** - L114-115: "observed at 13 -> 17 (champions stay at the 99.3-99.8th percentile)".
10. **The prune** - L154-156: "skipped words whose max(F2, best window of gaps >= 22 plus flanks) could not beat the running best".
11. **Saturation-theorem shortcut** - L167-168: "It needs q' - 1 > F(M) in matching units".
12. **A(y)** - L66-67: "the exact products A(31) = 6,226,553,025 and A(37) = 217,929,355,875" (stream opening counts).

## b. EXACT LAWS (with stated status)

1. **Frame identity** - L29: "h_2 = 2 * max over ALL e of F_e(y)." "Verified by exhaustive scans at y = 5, 7, 11, 13 (h_2 = 18, 30, 66, 150, all ZM MATCH)" (L38-39).
2. **F_adjacent = 3 F_slot** - L32; "verified for every rung here and in `gear-recursion.md` section 1" (L149-150).
3. **Twin class is not the maximiser in general** - L36-37: "at y = 13, 2*F_1 = 66 while h_2 = 150 (the twin class sits at the 13th-21st percentile of its family - harvester r17)."
4. **Chain condition** - L45-47 (quoted under a.4); status L163-164: "The condition is proven exact (`gear-recursion.md` 3-4a)"; L49-51: "Scanners s and q'-s accept exactly the same two-element sets ... F(M+q') = max over surviving old gaps and merged-run spans, read off the old word alone."
5. **Battery** - L55-59: "668 (machine, gear, class) cases, both frames ... merge == direct construction of the new period, **exact in all 668**"; slot-frame table "11+13 -> 11, 11+17 -> 16, 13+17 -> 18, 17+19 -> 25, 17+29 -> 26, 19+23 -> 34, 19+31 -> 37".
6. **Sampled level-19 classes** - L60-61: "**200/200 exact**".
7. **Argmax classes rebuilt** - L62-63: "full direct construction (periods 4,849,845 and 111,546,435): F = 129 and 183 exactly as the merge predicted."
8. **In-stream re-derivations** - L64-67: "58 and 88 reconfirmed in-stream, and the stream opening counts matched the exact products".
9. **Instrumented counts** - L82-84: "slot-sieve survivor count 22,275 == A(17); real 17->19 scan pushes 22,531 == A(17) + 256 wrap margin; summed h_2 word lengths 4,246,778,880 == the closed form."
10. **h_2 ladder** - L92-94: base 17: 192 (ZM 192, MATCH), 8.52e10 ops; 17 -> 19: **258** (MATCH), merge 1.277e11 ops vs construction 3.198e13, "**250x**"; 19 -> 23: **366** (MATCH), 1.813e13 vs 1.745e16, "**962x**", "all 2,424,932 words, 0 pruned". L98: "the **first in-project exact values at those levels**".
11. **Argmax trajectories** - L106-112: "19-argmax: e = 1,532,627 (= 1097 mod 255255, +-8 mod 19), F jumps 54 -> 129 at gear 19 (+3.95 q'). Its 17-level value 54 is the **twin's own value** - 35,848 classes rank strictly above it at 17"; "23-argmax: e = 107,207,699 (= 599 mod 255255, +-9 mod 19, +-7 mod 23), trajectory F(17) = 45 -> F(19) = 81 -> F(23) = 183 (+4.43 q' at the last step), starting **below** the twin class."
12. **Fixed-twin ladder** - L130-135: F_slot (adjacent) = 25 (75), 34 (102), 43 (129), 58 (174), 88 (264), 91 (273) at 17->19 .. 37->41, all "MATCH", chain condition "exact", op ratios 17.8x, 108x, 155x, 185x, 242x, 281x. L139-141: "including F(2,37) = 264 and F(2,41) = 273, computed from streamed words whose periods (1.2e12, 5.1e13 slots) were never materialised."
13. **Growth of the h_2 workload** - L96: "work multiplies by ~q'(q'-2) ~ 500-4000 per rung (class count x q', word length x (q'-2))".
14. **Zero fallbacks** - L163-166: "**Chain-condition fallbacks needed: zero.** ... No value was patched."
15. **Saturation regime never entered** - L168-169: "on the twin ladder 3*F_slot(M) >= 54 always exceeds q' - 1 (<= 42)."

## c. UNEXPLAINED REGULARITIES

1. L102-112: "h_2's argmax refuses to stay near the top of the family between rungs" - the 19-argmax comes from a class whose 17-level value equals "the twin's own value", the 23-argmax from a class "starting **below** the twin class", with jumps "+3.95 q'" and "+4.43 q'". No mechanism is given for which class becomes the maximiser or for the size of the jump; the residues (+-8 mod 19; +-9 mod 19, +-7 mod 23) are listed without account.
2. L39-40: "The one coincidence: at y = 7 the twin class is a maximiser (2*F_1 = 30 = h_2)."
3. L37: "the twin class sits at the 13th-21st percentile of its family" (y = 13; cited to harvester r17). No mechanism here.
4. L114-115: maximiser persistence holds at 13 -> 17 ("99.3-99.8th percentile") and fails at 19 and 23. No account of the change.

## d. OWNER'S WORDS

1. L171-175: "**Benchmark protocol corrected mid-test** (human feedback): early comparison runs were executed concurrently and their wall times were contaminated; all such timings were discarded, every reported wall time is from a solo sequential re-run, and the primary metric was switched to deterministic operation counts (section 2a)". The human's own words are not quoted; the feedback is reported. Followed through: section 2a (L69-86) and the op-count columns of both tables.
2. The task as set (the document does not say who wrote it): title L1 "can the merge law compute h_2 incrementally, matching Ziller-Morack?"; L19 "The task premise \"h_2's object is pairs (m, m+2)\" is **wrong**"; L182-183 "The task's framing \"h_2 = the twin pattern\" was corrected by the mapping (section 1) rather than silently worked around"; L180-181 "the \"compute 79 and 83\" branch of the task does not activate because the method does not hold to 73 in the first place." What happened: the premise was replaced by the three-frame mapping; h_2 was replicated at 19 and 23; the ladder stopped there; nothing past 73 was computed.

## e. CLOSINGS

1. **The premise "h_2's object is pairs (m, m+2)"** - L19-21, L36-37. Class (i): "at y = 13, 2*F_1 = 66 while h_2 = 150".
2. **Riding the h_2 ladder to p_n = 73 by merge** - L13-15, L102-104, L197-201. Class (i) for the shortcut ("the 19-maximiser ranks 35,849th at level 17 and the 23-maximiser starts below the twin class - maximiser persistence is false at these rungs, so no elite shortcut is exact") plus a cost statement ("the family's total word volume grows by ~q'(q'-2) per rung").
3. **Maximiser persistence as a ladder principle** - L114-116: "does **not** persist as a ladder principle". Class (i): "35,848 classes rank strictly above it at 17".
4. **The elite lift** - L98-100 and L108-109: "reached only h_2(19) >= 222" against 258; "no elite lift could see it". Class (i).
5. **The prune** - L154-162: "**A prune was claimed exact-safe, found unsound in review, and retracted.**" Reason: the deletion-spacing lemma's "premises (old gaps >= 3, adjacent teeth) do NOT transfer to the halved frame: classes with 3 | e have gaps of 1, and an interior gap can equal the tooth separation s." Class (i) (instance: classes with 3 | e). "both runs give h_2(23) = 366".
6. **Saturation-theorem shortcut** - L167-170: "**never applicable** on these rungs." Class (i): "3*F_slot(M) >= 54 always exceeds q' - 1 (<= 42)".
7. **h_2 at 29 and beyond by this route** - L95-96, L176-177: "NOT RUN" (~1.7e16 ops, "a dedicated multi-day run; not executed"); "NOT RUN - infeasible ... the 31 rung alone is ~10^18 ops". Closed on an operation-count estimate.
8. **"compute 79 and 83"** - L178-181: "**no first h_2 computation past 73 is claimed, and none is in reach by this route**". Closed by closing 2.
9. **The 41 -> 43 twin rung** - L136, L141-146: "not obtained - run terminated for the round-21 machine handover". Dropped for an operational reason, stated; "remains open".
10. **The 43 -> 47 twin rung** - L137: "NOT RUN ... out of scope here; the pruned covering search (rust2) is the better tool past 43".
11. **Concurrent-run wall times** - L85-86: "earlier concurrent-run timings were discarded as contaminated."

## f. LOOSE ENDS

1. L144-146: "F(2,43) = 309 stands on the covering search alone and the merge cross-check at 43 remains open (the run is one `h2ladder twin43` invocation, ~2-4 h on an idle machine)."
2. L137 and L177: F(2,47) - "(unknown - would be a first computation)"; "est. ~3 h at measured rate". Not run.
3. L95 and L176-177: exact h_2 at 29 by merge - "estimated, not run".
4. L202-203: "the merge law's honest niche is per-difference ladders (where it owns values the literature lacks)". No per-difference ladder beyond the twin class is reported here.
5. L106-112: the two argmax trajectories are recorded; nothing follows up why those classes jump.
6. L135: the construction wall time at 37 -> 41 is "not run (formula value; ~4 h at measured sieve rate)".
7. L160-161: "the pruned mode is kept in the code, flagged as a heuristic, not used for any reported value".

## g. CONSTRUCTION ARGUMENTS

1. L25: "m = 2n+1 absorbs gear 2, factor 2 on all lengths."
2. L31-32: "Gear 3 confines the e = 1 survivors to one class mod 3, so F_1 = F_adjacent = 3 * F_slot".
3. L43-47: "the deleted pair shifts by -P per lap and gcd(P, q') = 1 makes every c occur, so a run of consecutive openings is deleted together in some lap iff its positions all lie in one such set (the chain condition, exact)."
4. L49-51: "Scanners s and q'-s accept exactly the same two-element sets, so s = 0..floor(q'/2) covers every residue class of e mod q'. F(M+q') = max over surviving old gaps and merged-run spans, read off the old word alone."
5. L40-41: "Computing h_2 by merge therefore means merging **every** difference class of the old level, then maximising".
6. Where the ladder stops - L102-104 and L115-116: "Not because the chain condition fails - it never failed anywhere it could be checked - but because h_2's argmax refuses to stay near the top of the family between rungs"; "exact h_2 needs every class carried, and the class count is P(y)/2."
7. L96: the per-rung factor "~q'(q'-2)" is "class count x q', word length x (q'-2)".
8. L156-159: the prune's argument "that 23-chains need interior gaps >= 22" and where it broke (quoted under e.5).
9. L167-169: the saturation shortcut "needs q' - 1 > F(M) in matching units", which the twin ladder never satisfies.
10. L116-118: "ZM's own route to 73 is a direct extremal-sequence search in the condensed (two-free-residues) formulation, whose cost scales with h_2, not with the period - a different algorithm class, not an incremental one."

LANE 27 COMPLETE
