# docs/novel/j2-upper-bound.md

## Objects

1. It is NOT the machine's real-teeth record `F(M)`". L70: "h_2(n) = j_2(p_n#)".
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
13. **The covering form of j_2** - L352-355: "the CRT freedom (killed residues {-a, -a-2e} mod p with a, e independently free) makes j_2(p_n#) - 1 the longest interval coverable by classes {0, -E} per odd prime".
14. **The ladder of rungs** - L484-518 (round-24 form) and L1293-1302 (current form): rung -1 / TRUTH / rung 0 trivial `p_n#` / rung 1 / 1.5 / 1.5E / 2 / 2E / 2E' / 2E'' / 2G / 2G-inf / CEILING / TARGET.
15. **The lower ladder / the sandwich** - L321-339 and L1323-1330: "PROVED LOWER ... PROVED UPPER".
16. **Pre-sieve and N_pre** - L1037-1040: "with the primes below p_0 sieved out first, A' is a union of N_pre = prod_{p<p_0} (p - omega(p)) residue classes mod prod_{p<p_0} p, so |r_d| <= 2^{nu(d)} N_pre uniformly, while X V'(z) = m V(z) exactly".
18. **Per-band product truncation vs nested truncation** - L903-905: "The naive PRODUCT truncation {d : nu(d_j) <= K_j for all j}, counting prime factors inside EACH BAND separately";
19. **ODC Chapter 6 objects** - L1131-1136: Proposition 6.7 "V^-(D,z) >= {1 - psi^-(a, s-beta) K^(1+1/alpha)} V(z), s >= beta, with a = alpha e^(1+alpha) (6.67) and beta = 1 + 2(e^(2 alpha/kappa) - 1)^-1 (6.94)"; Corollary 6.13 "alpha = 1/4: V^-(D,z) >= {1 - (7/8) K^5} V(z) if s >= beta_kappa; beta_1 = 4.082, beta_2 = 8.041".
21. **Standing gates** - L12-13: "`research/j2_referee.py`, `research/j2_citesweep.py`, `research/j2_odc6.py`, `research/j2_layer_proof.py`" ("all re-run green at round-26 close").

## Laws, each with its status

1. **Theorem 1** (L72-81; proof L389-425): "j_2(p_n#) <= 2*3^(n-1) / V_n + 1" and "j_2(p_n#) < 3^(n+1) * (log p_n)^2 for all n >= 3 (n = 2: bound = 37)". Status L17-19: "PROVED WITH ALL CONSTANTS EXPLICIT (paper proofs below, elementary; script-verified in exact rationals - research/j2_bound.py, j2_brun.py, j2_explicit.py, all assertions green)". Explicit form checked L422-425: "holds for all 3 <= n <= 4203 with worst ratio 0.863 at n = 3".
2. **Counting inequality** (L396-401): "S >= m * prod_p (1 - omega(p)/p) - prod_p (1 + omega(p)) = m*V - E". "Script section A verifies this inequality against direct counts on 8000 real windows, exhaustive gear sets n = 3, 4."
3. **V_n lower bound** (L416-420): "V_n >= 0.3905/(log p_n)^2 for p_n >= 285"; "the exact V_n log^2 p_n is >= 0.4048 over 285 <= p_n <= 2731". Proved by the stated chain (round-23 corrected from 0.3908).
4. **Theorem 3** (L83-107; proof L427-444): "for EVERY ODD K with R_K < V_n, j_2(p_n#) <= E_K / (V_n - R_K) + 1." Proved, elementary; "CONTAINS Theorem 1" (K >= n, L95-96); "strictly better than Theorem 1 from p_n = 13 onwards, and by more than a factor 300 already at p_n = 73 (1.082e9 vs 3.316e11)" (L103-105). Verification L460-465: research/j2_brun.py, exact rationals, n = 3..400, ratio table to p_n = 27449.
5. **Theorem 3E** (L109-133): "j_2(p_n#) < p_n^{9.30 log log p_n} for every n >= 3"; asymptotic constant "exactly C_infinity = 2 lambda_* = 7.182242...". Status: proved; L127-129: "research/j2_explicit.py sections A-C (exact rationals for 5 <= p_n <= 139 and a spot ladder to p_n = 27449; the analytic tail argument covers p_n >= 142 uniformly)".
6. **Theorem 2** (L135-145; sketch L446-458): "j_2(p_n#) <<_eps p_n^(beta_2 + eps)", beta_2 = 4.266. Status L23-25: "PROVED-BY-STANDARD-CITATION, CONSTANT NOT EXPLICIT AND NOT MAKEABLE SO".
7. **Theorem 2E** (L147-154; derivation L180-192): "For every p_n >= 285, j_2(p_n#) <= 1.0963 * 10^10 * p_n^19 * (log p_n)^10 + 1" and "<< p_n^s for every real s > 18.308". Supporting numbers: bracket "vanishes at s* = 18.30802" (L183); "C_8 = ... = 0.0316" (L187).
8. **K = 3 is best possible** (L175-178): "the supremum is attained in the limit w = 3, z -> 3+ ... grid search over all (w,z) with w, z < 2*10^5 returns exactly 3.000000". Re-derived in script; later given a one-line reason at L1464-1469 (item 27 below).
9. **ODC threshold table** (L214-224): Thm 6.9 s > 28.986 / 18.926; Cor 6.10 s > 37.360 / 26.294; Thm 7.7 s > 18.308 / 14.532 (K = 3 / K = 1.097). "re-derived from the stated inequalities in research/j2_fi77.py section F5".
10. **Per-difference corollary** (L291-313): "F_d(y) <<_eps y^(beta(kappa_d) + eps)", kappa_d ranging over [1, 2]. Status: by "the same fundamental-lemma argument"; "Verified numerically at theta = 0.25, 0.5, 0.75 and y = 10^4, 10^5, 10^6 (research/j2_perdiff.py)".
11. **Complement (collapse)** (L315-319): "j_2(p_n#) >= j(p_n#)". "Script-verified exactly at n = 3, 4, 5 (the survivor sets coincide)."
12. **(P1) lower bound** (L324-330; L1325): "h_2(P(z)) >= (1.349+o(1)) z log z"; "[ROUND 24, Theorem (P1) of j2-lower-ladder.md - the first bound using the paired structure". Status: PROVED LOWER (L1325).
13. **(P2') lower bound** (L1326-1327): "h_2 >= (0.01275 + o(1)) z (log z)^3 (lll z)^2/(ll z)^4". Status: PROVED LOWER (asymptotic).
15. **Structural separation, paired vs ordinary** (L352-359): "What survives, and is proved: ... the class 0 covers every z-smooth number for free, so the paired covering only has to reach the z-ROUGH numbers - a set thinner by one factor log z than what the ordinary covering must reach."
16. **Sharpness of ZM Conjecture 6's hypothesis** (L612-614): "h_2 = p_n^2 - p_n by EQUALITY at n = 1 and n = 2, so \"n >= 3\" is exactly sharp (round-23 referee finding; the project's own table previously had the n = 2 row wrong)".
17. **Reference values** (L659-661): OEIS A288815 "2, 6, 18, 30, 66, 150, 192, 258, 366, 450, 570, 708, 894, 1044, 1284, 1422, 1656, 1902, 2190, 2460, 2622 for p_n = 2..73". Bound-vs-truth price L469-470: "x6 at p = 3 growing to x1.3e8 at p = 73".
20. **Monotone depths not needed** (L920-923): measured - "0 violations over all 271 non-monotone patterns tested".
22. **Pre-sieved K values** (L195-198; L890-892): "K = 5/3 for p >= 5 (s* = 16.136), 1.4 for p >= 7 (15.474), 1.2624 for p >= 11 (15.077), 1.0479 for p >= 101 (14.353)". Computed.
23. **Theorems 2E' and 2E''** (L1044-1049): "j_2(p_n#) <= 3.5301e9 * p_n^17 * (log p_n)^10 + 1 (p_n >= 285)"; "j_2(p_n#) <= 7.2671e11 * p_n^15 * (log p_n)^10 + 1 (p_n >= 285)". Status: explicit; "research/j2_presieve.py, all assertions green" (L1034).
24. **Floor of the FI 7.7 method** (L1050-1056): "threshold tends to s*(k=2) = 14.169 > 14. So EXPONENT 15 IS THE SMALLEST INTEGER FI 7.7 CAN EVER DELIVER at kappa = 2".
25. **19/36** (L1003-1019): "beta_kappa <= 2 kappa + 19/36 + o(1)"; "re-derived here IN EXACT RATIONALS: optimal a = 1/4, threshold d = -7/72, constant exactly 19/36";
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

## Regularities whose mechanism is open

1. L131-133: "the explicit choice of K (least odd K with R_K <= V_n/2) coincides with round 22's NUMERICALLY OPTIMAL K at every n tested, so making the constant explicit costs a factor 1.000." mechanism: open.
2. L564-565: "the empirical share h_2/(p^2-p) sits near 1/2 through p_n = 73." Later reread (L331-338): "on ZM's own 21 exact values, c z^2 and c z (log z)^2 fit equally well (spread 1.87x each) with residuals drifting in opposite directions". Neither reading is given a mechanism; the document leaves the growth law of h_2 undetermined by the 21 values (L488-490: "one of two readings the data cannot separate").
3. L335-336 and L1336-1338: "the local-exponent gap against the ordinary function is 0.33-0.75"; read as "the signature of a LOGARITHMIC separation" (measured on ZM's values; the proved mechanism offered is the one-logarithm separation of L352-359, full analysis deferred to j2-lower-ladder.md 1c).
4. L3: `6 F(M)` "strictly below `h_2` from n = 5" (n = 3..9 listed). mechanism: open (pointer: research/harvest/r1/jacobsthal_check.md).
5. L303-305: "kappa_d = 2 exactly for d coprime to the primorial (the generic class, and by the project's percentile measurements the hardest one)". "Hardest" is a measurement; mechanism: open here.
6. L1115-1120 and L1470-1472: the Theorem 3E constant and the beta-sieve constant are the same root: "**c = 3.591... the root of (c/e)^c = e**. That equation is c(log c - 1) = 1 - exactly the equation defining our Theorem 3E constant lambda_* = 3.591121 ... Our quasi-polynomial constant C_infinity = 2 lambda_* = 7.182242 is therefore twice the beta sieve's asymptotic sifting-limit slope." Called "BY-PRODUCT, and it is not a coincidence" (L1115); the only reason written is that the two defining equations are the same equation.
7. L916-923: nested truncation, "ZERO violations" in 168,400 configurations, and "0 violations over all 271 non-monotone patterns tested". Validity is "VERIFIED, not assumed"; no proof is written in this document (L914-916: Tenenbaum "sets it as Exercise 86 and proves nothing about it there").
8. L1053-1054: "p_0 = 13 is also the optimum of the full ladder at every p_n tested" (reason attached: "deeper pre-sieving buys s* only in the third decimal while N_pre grows double-exponentially").

## Construction arguments

1. **Two classes per prime gives dimension 2** - L241-243: "The paired problem has dimension 2 because each prime removes two classes, so the same argument delivers p_n^{beta_2}."
3. **The density is the machine's own** - L171-175: "THAT DENSITY IS LITERALLY OURS: omega(2) = 1 gives g(2) = 1/2 and omega(p) = 2 for odd p gives g(p) = 2/p ... the same two-classes-per-prime structure as the paired Jacobsthal problem. So kappa = 2 and K = 3 with no further work". Reused L884-886: "sifting n and N - n is the same two-classes-per-prime problem".
4. **Collapse onto the ordinary function** - L315-317: "Choosing b - a = p_n# collapses the paired problem onto the ordinary one (gcd(x + p_n#, p_n#) = gcd(x, p_n#)), so j_2(p_n#) >= j(p_n#)". Stops there (a lower bound of order p_n^{1+o(1)}).
5. **Class 0 covers the smooth numbers for free** - L352-359: "the class 0 covers every z-smooth number for free, so the paired covering only has to reach the z-ROUGH numbers - a set thinner by one factor log z ... THAT is the structural separation between the two problems, it is worth one logarithm, and it is the mechanism behind Theorem (P1)."
6. **Worst case over differences** - L402-404: "since 3p/(p-2) > 2p/(p-1) for every p, the worst case over differences is omega = 2 at every odd prime".
7. **A fully bad run forces zero survivors** - L404-405: "A fully-bad run of length m forces S = 0, hence m <= E/V"; same step L437-438.
10. **Sifting dimension depends on the difference** - L292-293 (quoted under a.12).
11. **Pre-sieving 2 and 3 is free** - L1041-1042: "N_pre(5) = 1 because gear 3 keeps a single class - PRE-SIEVING 2 AND 3 IS FREE."
13. **The K-ladder from one prime** - L1466-1469: "`K >= (1-g(p))^{-1}` (take `w = p`, `z -> p+`) ... `K = 3` at `p_0 = 3` because `g(3) = 2/3`".
14. Here the log power is 1, not 8."
15. **Retracted: capacity** - L348-352: "the ordinary covering is counting-constrained, the paired one is not, so exponent 2 is plausible".

## The owner's words

None quoted. The human appears once, as the holder of a decision, not as a quoted instruction: L1443-1445 "(iii) the AI-assistance disclosure decision, which is the human's (`docs/novel/unit1-submission-memo.md`). **Unit 1 is handable to the human as a submission candidate.**" Nothing in the document records what was decided.

## Open leads

1. L1342-1344: "**FALSIFICATION TARGET, and the paper should print it**: one exact `h_2(p_n#)` beyond `p_n = 73`. The competing readings are now `z(log z)^2` and `z(log z)^3`". No such value is computed in this document.
2. (P2') at L1326 is a lower bound of the (P2) kind; (P3) is not picked up again in this document.
4. L1254-1259 and L1318-1319: "NAMED OPENING, NEW: the gap between 7.937 (explicit, Ch. 6 beta sieve) and 4.266 (DHR, not explicit) is now the whole remaining question of the upper ladder ... The route, if any, is an explicit form of the DHR system." Not picked up.
5. L931-934: "geometric alpha_j is suboptimal: the reported optimum spends the budget on MANY SHALLOW ranges (a polynomially decaying alpha_j) ... reaching about 7.78.
6. L1023-1025: "the printed (14.40) itself remains unread (Lectures on Sieves is in copyright and no scan was found);
7. L529: "(i) any improvement of beta_2 transfers verbatim - still free".
8. L1439-1445: "**REMAINING, and it is writing rather than research:** (i) the paper must decide whether the per-difference family `F_d` travels with Unit 1 or splits off, and whether the `j_k` family note ... travels as a closing section or separately; (ii) LaTeX; (iii) the AI-assistance disclosure decision".
10. L676-677: OEIS A288815 "comment states only the CONJECTURE. No proved bound has been deposited." (L606 calls the document's bound "the first proved bounding sequence"; no deposit is recorded.)
11. L1221-1227: rungs at p_0 = 211, 307, 601, 10007 via Proposition 6.7 (s = 8.02742 .. 7.94387) are tabulated; only the p_0 = 151 Corollary-6.13 row is made a theorem ("THE OPERATIVE ROW IS p_0 = 151", L1229). (Picked up later inside the document, so not loose: pre-sieving "NOT done here; named" L200 -> done L1033-1056; "Before publication the book must be checked directly" L206 -> L952-962; ODC (5.38), (6.69), p. 74 unread L1267-1274 -> L1447-1494; "19/36 versus 0.4454 ... unresolved here" L615-617 -> L1000-1026.)
