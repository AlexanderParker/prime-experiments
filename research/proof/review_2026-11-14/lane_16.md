# Lane 16 reader report (document review 2026-11-14)

## Files and line ranges read

1. research/proof/range_generality_ledger.md : lines 982-1440
2. research/proof/range_kernel2_2026-09-25.md : lines 1-448
3. research/proof/range_kernel_2026-09-25.md : lines 1-412
4. research/proof/range_line_map.md : lines 1-801
5. research/proof/range_proof.md : lines 1-297

COVERAGE STATEMENT: every line in the lane list was read, in the order listed. Nothing was left unread. No file outside the list was opened, other than the lane list itself (research/proof/review_2026-11-14/lists/lane_16.txt) and this output file. The chunk-by-chunk record is at the end of this file, with the totals by letter.

Conventions used below. "L1031" means source line 1031 of the document named in the section heading. Quotes are the document's words. Items are numbered per letter per document (a1, b1, ...). The reader reports what is written and does not evaluate.

---

## Document 1: research/proof/range_generality_ledger.md, lines 982-1440

The range starts inside section 2 (at heading 2C, L982) and runs to the end of the file. It holds: 2C (general, counting or locating type), 3 (claimed general, not proved), 4 (refuted as general, rows 1-50), 5 (instance data).

### a. OBJECTS

Defined inside the range:

- a1. ρ_RS(X). L999: "ρ_RS(X) = 0.7/(u + v) with u = ln(2X)/X and v = ln(2X)/√(2X − 30). It is strictly increasing on (15, ∞)."
- a2. X_max(q). L1002: "X_max(q) = isqrt((q# − 32)/4)".
- a3. Certified value Λ'. L1010-1011: "Take any set Y of primes in 7..q, R = ∏Y, and L' ≥ 1 with Σ 2⌈L'/p⌉ < L' over the primes p in 7..q outside Y" ... "Λ' = 15R(2L' − 1)".
- a4. Capacity value Λ(q). L1012: "Λ(q) = 15·R_L·(2L − 1), where L is the least L ≥ 7 with 2·#{primes p in 7..q, p ≥ L} < L and R_L = ∏_{7≤p<L} p."
- a5. Refined value Λ\*(q). L1013: "the least certified value over initial segments Y = 7..y".
- a6. Good odd k. L1011: "some k = R(2i − 1) with 1 ≤ i ≤ L' is a good odd k ≤ E_g/15"; L1039: "some odd k ≤ E_g/15 must have both cofactors m_g ∓ 15k free of the primes 7..q".
- a7. Existence clause. L1039: "For every U⁻ prime g of q# ∓ 2, some odd k ≤ E_g/15 must have both cofactors m_g ∓ 15k free of the primes 7..q. Equivalently, the odd k in [1, E_g/15] must not all be covered by the two classes 15k ≡ ±m_g (mod p), p in 7..q."
- a8. Top gear. L1037: "each side has at most one U⁻ prime of q# − 2s with E_g ≤ g, the largest one"; L1017: "a top gear with E_g < Λ(q), of which there is at most one per side".
- a9. Exception of the capacity form. L1020: "any other U⁻ prime gives an odd E = E_g < Λ' with 2q# − 4s + E² = P², where P = m + g, and g = (P − E)/2".
- a10. K. L1031: "K, every twin node s ≥ 29 has its next twin node t with t + 2 ≤ s#".
- a11. Acting-both set AB_q. L1033 (heading of 3.2), L1017: "AB_q = the U⁻ primes of (q# − 2)(q# + 2) at every q ≥ 11, except possibly at a top gear".
- a12. Survivor bijection. L1037: "the survivor bijection x ↦ (M − 2x)/g onto the good k".
- a13. L(g). L1079: "L(g) for every gear g (a prime in (g² + A_g, g² + 4g + 14]; in field terms, the rows 2, 3, 5, 7..g never strike every integer of that window)".
- a14. Strict increase of X (X10). L1075: "X(g') > X(g) for every gear g. Equivalently, the least prime above g² + A_g is ≤ g'² + A_{g'}."
- a15. Derived period and range. L1061: "the derived period is q#, the derived range is x ∈ (√(q − A), √(q# − B)]".
- a16. T and A sets. L1154: "(T: upper strikers; A: acting upper strikers)".
- a17. P of a cut. L1155: "P, the product of the gears of a cut".
- a18. Aligned-copy condition. L1049: "Such a copy exists exactly when the landing positions (at most 2n per free gear) plus at most two edge positions do not fill the line [0, T)."
- a19. Pseudosquare-type quantity. L1087: "min{E : E² − 4s is a square mod every odd p ≤ q}, a quantity of pseudosquare type".
- a20. Status tags. L982-1023: "[counting]", "[locating]", "[imports ...]", "[certificate: ...]"; heading L982: "General, but counting or locating type (not results under the working rules)".

Used in the range but defined before L982 (not in this lane's range): U⁻, E_g, m_g, N_s, M, Cap(P), λ(g), h\*, h2(q), R8(q, r), c_g, A_g, B_1(q), Γ_q, E_7, T_G, N_max, Anc, m_r, tail(r), v(m_r), shelf, Esc, κ, K(b, c), Desc_C(P'), R̄, T(d), ε, c, d\*, Loss, G_q, Gain_full, Q\*, C_q^free, W, Z_h, S(D), k\*, RANGE₆.

### b. EXACT LAWS

Section 2C, general but tagged counting or locating (L982):

- b1. B8 alignment count (L983-987). Status: general, [counting]. "at least ⌊R/G⌋ − 2n(k + 1) − 2 values of t give aligned copies" (L985); "For W ≥ m, the 2 is replaced by [u = 0] + ⌈(1 + W + u)/m⌉ − 1" (L986); L987: "Nothing shows the hypothesis (a covering with spare free gears and R ≥ (2n(k + 1) + 3)G) is met at any general q."
- b2. h2(q)/q → ∞ (L988-990). Status: "[imports Ford–Green–Konyagin–Maynard–Tao, arXiv:1412.5029, eqs. (1.2), (1.3)] [counting]"; "It follows from R7."
- b3. Layered lower bound on the covered stretch (L991-994). Status: [counting]. "For all large q, one stretch of y = K·q·A³C²/B⁴ struck copies exists (A = log q, B = log A, C = log B)"; "The adjudication wrote out the o(1) assembly that the worker had left open." (L993).
- b4. "Cap(P) ⊂ (P, max(37, 3P/2)] for every level P ≥ 7, attained at P = 23 (C4 item 5). [locating]" (L995).
- b5. "λ(g) > 0.99g for every g ≥ 8.09·10⁹, and λ(g)/g → 1 (C4 item 8). [imports BMOR 2018] [locating]" (L996).
- b6. RS block law (L997-1000). Status: "repaired", "[imports Rosser–Schoenfeld (3.5), (3.6)] [counting]". "Take X ≥ X\* = 255,271,782.94, any q with X² ≥ q and q# ≥ 4X² + 32, and any integer 0 ≤ r ≤ ρ_RS(X). Then R8(q, r) holds, witnessed by a gear in (X, 2X]." Values: ρ_RS(10¹⁵) = 888,539.34, ρ_RS(10¹⁶) = 2,637,438.23 (L1000).
- b7. Bounded-r form of R8 for every q (L1001-1004). Status: "[imports RS (3.5), (3.6), (3.16)] [counting] [locating]". Combines the RS block law at X = X_max(q) for each q ≥ 179 with "the located witnesses c_13 and c_198437"; recorded bound 3,585,137,033,388,283 (L1003).
- b8. "Fixed-H density ∏w_h. [imports CRT and Dirichlet] [counting]" (L1005).
- b9. "Density law 2^(−r_L). [imports Dirichlet] [counting] range_line_map section 6 lists it as checked only for h ≤ 200000 and L ≤ 13." (L1006).
- b10. "Budget bounds: B2(b), B2(c), B10(c), capacity, holes ≤ 2⌈L/g⌉, and R ≤ G_{2⌈R/g1⌉}. [counting]" (L1007).
- b11. "'Range as a power' (kernel 2.3 item 18) and the orbit-chain LOCATED item (kernel2 2B). [locating]" (L1008).
- b12. Capacity criterion for the existence clause (L1009-1014). Status: "[counting] No import", for every q ≥ 7, s = ±1 and U⁻ prime g of q# − 2s. "If E_g ≥ Λ' = 15R(2L' − 1), then some k = R(2i − 1) with 1 ≤ i ≤ L' is a good odd k ≤ E_g/15." (L1011); "L ≤ q + 1, so R_L uses only primes ≤ q." (L1012).
- b13. Existence clause at every non-top gear (L1015-1017). Status: "[counting] [certificate: q = 11..19 by full factorisation]". "For every prime q ≥ 11 and s = ±1, every U⁻ prime g of q# − 2s with E_g > g has a good odd k ≤ E_g/15." Consequence (L1017): "AB_q = the U⁻ primes of (q# − 2)(q# + 2) at every q ≥ 11, except possibly at a top gear with E_g < Λ(q), of which there is at most one per side."
- b14. Capacity form of the clause (L1018-1023). Status: "GENERAL-REPAIRED, second round", [counting]. Four clauses L1019-1022: holds at every U⁻ prime g with E_g ≥ Λ'; any other gives odd E < Λ' with 2q# − 4s + E² = P²; "such an exception is a top gear, and so the unique top gear of its side, whenever Λ' ≤ √(N_s/2). This includes every Λ' ≤ Λ(q) at every q ≥ 23"; "if every odd E < Λ' has an odd p ≤ q with (E² − 4s | p) = −1, there is no exception, since P² ≡ E² − 4s (mod p)."

Section 3, the parts stated as proved:

- b15. Chain from K (L1031). "K ... (kernel-equivalent to RangeAll; strictly stronger than 'twins unbounded'; weaker, as far as proved, than RANGE on copies)"; "The full chain from K to 'infinitely many twin primes' is proved (`range_proof.md` section 5)."
- b16. 3.2, proved for all q (L1034-1037): "the inclusion AB_q ⊆ {those primes}"; "equality ⇔ the existence clause below (2B.8 with RangeGen3)"; "the identities, the survivor bijection x ↦ (M − 2x)/g onto the good k, and the uniqueness of the top gear ... (2B.19)".
- b17. Lower bounds on E_g (L1044): "The only general lower bounds on E_g are E_g ≥ 51 for q ≥ 11 and E_g > 10⁸ for q ≥ 43, constants that do not grow with q."
- b18. 3.4 (L1056): "M(G) ≥ G'⁴ for every gear G ≥ 19 (C7) moved to 2B.14 in the second round: proved, with Bertrand as the only import."
- b19. 3.5 (L1058): "Below-square strike count (C8) moved to 2B.15 in the second round: proved for every integer g ≥ 7 coprime to 30, with no import."
- b20. 3.8 (L1070): "Least split copy of a gear pair (C11) moved to 2B.16 ... The constancy of c mod 15d is proved"; "the proved general forms are 2B.16 (5) and (6)".
- b21. 3.9 (L1072): "Twin strikers (C12) moved to 2B.17 in the second round: proved for every twin gear pair, with no import."
- b22. 3.10, proved parts (2B.18) (L1076): "monotonicity; the exact step law (strict ⇔ a prime lies in (g² + A_g, g'² + A_{g'}]); the field form; strict increase whenever the upper leg of c_g or the lower leg of c_{g'} is prime, so along revealed gears; strict increase over every span from g to √2·g + 5 [Bertrand, Nagura]; for g ≥ 307 over every step d ≥ g/(16 ln³ g) + 1, and in the import's own form at every consecutive pair with 307 ≤ g < 37361 [Dusart]; beyond a non-explicit threshold for long enough spans [BHP]; and at every pair if Legendre's conjecture holds."
- b23. C11 partial laws (L1099-1101): "the least modulus T(d) is proved for classes"; "the local law and the exclusions d = 4, 8, 10, 14 are proved"; "'both act on the least split copy ⇔ c > d' holds whenever d² + 2 ≤ 2p".
- b24. C5 equivalence (L1096): "For every r at once, R8 is equivalent to the missed-copy hand-off target (R14, open)."
- b25. C5 conditional (L1097): "Finiteness of the kill list at fixed r follows if the class condition (p_n − p_{n−r})² + b_c < K_c·p_{n−r} holds for all large n. That condition is open."

Section 4, repaired or surviving general forms stated inside the refutation rows:

- b26. Row 11 (L1141): exact domain of (2X)² < X# "is X = 0, X = 7 or X ≥ 11 (kernel 1.19, four_sq_lt_primorial_iff)".
- b27. Row 15 (L1145): "The true forms are g ∤ (q# − 2)q#(q# + 2) for every prime g ≥ 7, and the literal form for g > q." Source RangeGen2, RangeGen3.
- b28. Row 20 (L1155): "General form: 'both legs prime' has no period N ≥ 1 (RangeGen5)."
- b29. Row 46 (L1121): "Only 'both act ⇒ c > d' holds unconditionally; the general forms are 2B.16 (5) and (6)."
- b30. Row 45 (L1120): "This is the only self-mirror class (d = 2, p ≡ 29 mod 30). The repaired form is 2B.16 (4)."
- b31. Row 44 (L1119): "The inequality is true; the location is exact in neither reading. The remark carries no weight in C7. The repaired form is 2B.14 (6)."
- b32. Row 1 (L1131): "The inclusion holds for every q."
- b33. Row 50 (L1125): "The implication is valid; its hypothesis is false".
- b34. Row 48 (L1123): "The repaired form (the exception is the unique top gear whenever Λ' ≤ √(N_s/2)) is in 2C."
- b35. Row 31 (L1166): "The repaired form is 2B.2." Row 14 (L1144): "With the record's Desc_C(P') the clause stands." Row 28 (L1163): "The exact count, and the zero set {7, 11}, are in 2B.15." Row 43 (L1178): "The identity holds only as a limit."
- b36. Row 47 (L1122): the primality fact "is true, and every check that relies on it stays valid once re-cited" (Jiang and Deng 2014 in place of Jaeschke 1993).

Section 5, statements flagged general inside the instance data:

- b37. L1189: "Lean `small_cases`: RangeStatement q at every q in [7, 23], with witness p = 29." Status: kernel (Lean), instance.
- b38. L1251: "T_G(5) = 2G for primes 11..2000, which is general since K(3) = 3."
- b39. L1336: forced pairs at q = 7..23 "with 0 counterexamples. The preservation itself is general."
- b40. L1314: "|Esc| values are listed for levels 7..23; the counts themselves are exact formulas."
- b41. L1425: "Each entry defines an admissible class mod 30p for twin gears (general); whether and where it is realised is data."

Section 5.12 and 5.13, checks of general statements (status: measured check, "they do not prove them", L1373, L1403):

- b42. P1 split: "q = 7..19, 0 mismatches" (L1375).
- b43. C8 count: "gears < 3000, 0 mismatches" (L1376); second round (L1411): "all 799 integers g in [7, 3000] coprime to 30, composites included ... 0 copies with both legs struck, 0 cofactors off h ≡ ±u (mod 30), 0 acting mismatches, 0 order violations, 0 failures of the bijection ... the zero set is {7, 11}".
- b44. C6 wall (L1377-1381): "X < 4000: 0 failures"; "natural X ≤ 4000: 'nextprime(X)² < X# ⇔ X ≥ 7'"; "q'² ≤ q# + 1 for every q < 400"; "silent classes at X = 7, 11, 13 (15, 135 and 1485 of them): 0 violations".
- b45. C1 (L1382-1385): gcd identities at q = 7..19; cofactor, survivor and acting laws at q = 11..23 (692, 7,058 and 7,108 cases); "root test: 52 of 52".
- b46. C2 (L1386-1389): "8,828 boxes at every prime q from 7 to 131, with 0 mismatches"; landing rule over all 80 moduli coprime to 30 in [7, 301]; 4,551 B8-configuration boxes.
- b47. C3 (L1390-1393): 489,692 maximal runs and 503,988 sub-runs at q = 7, 11, 13, 17 (G < 250); E_7 against T in 9,400 cases; N_max closed form in 593,804 cases.
- b48. C4 (L1394-1396): top-band law on 765,392 pairs with g ≤ 20000; Cap and window criterion at prime levels 7..59999.
- b49. C5 (L1397-1400): "all laws on gears ≤ 3·10⁵; the 16 κ certificates; the 8 sharp witnesses".
- b50. C7 second round (L1405-1410): gears G in [7, 60000]: "M(G) < G'⁴ exactly at 7, 11, 13, 17, and M(G) < G⁵ exactly at 7, 11, 13, 17, 19"; X in [0, 6000]: "M(X) ≥ nextprime(X)⁴ ⇔ X ≥ 19, with 0 mismatches"; "over p < 500: c = 6 gives no violation of c·M(X) < p⁴, c = 7 fails only at (17, 18), and c = 8 over primes fails only at (17, 19) and (18, 19)".
- b51. C11 second round (L1412-1420): 1,984 split copies of the 496 gear pairs 7 ≤ p < q ≤ 150 "with 0 failures"; every admissible class for even d ≤ 120 (15d-periodicity, minimality of T(d), mirror law); even d ≤ 200: "the d with no class having c ≤ d are exactly {4, 8, 10, 14}"; five pairs with d ≤ 6 and d² + 2 > 2p: 0 failures; consecutive gears below 10⁷: "(7, 11) is the only pair with d² + 2 > 2p ... the largest d/√(2p) is 1.0690"; d ≤ 60 and p < 200,000: every admissible class holds a prime pair; self-mirror class list; (11, 17) example.
- b52. C12 second round (L1421-1425): identity on grid and residue law for every odd prime p ≤ 3000: 0 mismatches; "all four leg pairs of all 440,310 twin gear pairs 7 ≤ g < 10⁸: 0 violations; the shared primes per class were exactly {11, 29, 31}, {13, 23, 37} and {13, 23, 37}; no prime above 37 and no 7 was shared"; first realisations of the twelve table entries.
- b53. X10 second round (L1426-1432): "strict increase holds at every consecutive gear pair with g ≤ 10⁸"; independent raw check to g ≤ 3·10⁶ "found 0 failures"; R1 and R2 at all 106 consecutive pairs with g' ≤ 601: 0 violations; R3: 0 violations; R4 at every consecutive pair with g ≤ 10⁶: 0 violations; R5, R6 numbers; "The open case at (17, 19): the window is (299, 389] and its least prime is 307."
- b54. C1E second round (L1433-1440): identities (a)-(h) of 2B.19 at every U⁻ prime for q = 11..89: 0 violations; AB_q at q = 11, 13, 17, 19; "the only top gears for q ≤ 89: q = 59, s = +1 ... q = 71, s = −1"; Λ(q) values; "2Λ(q)² ≤ q#/2 − s, exact at every prime q = 7..1301: fails exactly at q = 7..19, both s"; P-iteration below Λ(q) at every prime q = 7..257; clause holds at every U⁻ prime for q in 11..257; counts of odd E < Λ(q) passing every odd p ≤ q.

Section 5.1-5.11, measured data (status: instance data, "Nothing in this section is a proof", L1186):

- b55. Revealed range copies, q = 7..29: 4, 19, 152, 1517, 19017, 298408, 6,155,197 (L1201-1205); "Machine 29 settles NS and Good at all 6,155,198 nodes ≤ 29# − 2" (L1207).
- b56. Least revealed copy above q: copy 1 for q ≤ 23; c_7 (copy 2) for 29..53; c_11 (copy 5) for 59..139; c_13 for 149..173; copy 8 at 179 (L1190-1198).
- b57. B_1(q): 2 at q = 11..31; 3 at 37, 41, 43; 4 at 47, 53 (L1231-1235); long maximal acting runs 5 at q = 89, 97, 101; 6 at 137; 7 at 293 (L1238).
- b58. h2(q) = 4, 5, 7, 12, 18, 25, 31, 38, 49, 59, 69, 86 at q = 11..53 (L1239-1243); Y_7 and Y values (L1247).
- b59. No-5-run comparison (L1248-1252): needed H 70, 64, 53, 32 against h2 = 69, 59, 49, 31.
- b60. "792 aligned (0, 4, 59, 63) starts of gear 59 at q = 53. f(K) is checked for K ≤ 60 (this round K ≤ 150), and K(n) for n ≤ 40 (this round n < 400)." (L1253).
- b61. Multi-gear records: Γ_q(5) = 10, 13, 19, 28, 36, 41, 47 at q = 11..31, and the other tables (L1254-1258).
- b62. C2 at q = 43, gear 53: "(0, 7, 53, 60) and (0, 46, 53, 99) have 0 coverings; so a relaxed maximum of 3 needs only h(43 + {53}) ≤ 106" (L1260-1263).
- b63. Mirror and gain series at q = 7..23: |Loss| = 0, 1, 2, 7, 19, 75; |G_q| = 0, 2, 14, 73, 882, 11133 (L1266-1269).
- b64. Acting-both sets: raw AB_q = {}, {17}, {}, {23, 31, 179}, {29, 109} at q = 7..19; {587, 4801} at q = 23; "each equals the primes of q# ∓ 2 in U⁻" (L1270-1273).
- b65. Band-width certificate: the 12 factorisations with g an odd prime and E ≤ 10⁸ (L1277-1289); "The largest least non-residue primes are p_E = 113 (at E = 923663, q# − 2) and 103 (at E = 38850999, q# + 2)." (L1291).
- b66. Free covers: "C_7^free = ∅, by exhausting 143 phases; the best cover takes 3 of 4"; "C_11^free = ∅, by branch-and-bound and HiGHS; the best cover takes 42 of 44, leaving {2, 27} uncovered, realised at k = 22370436767022" (L1299-1300).
- b67. Cap(P) at P = 7..31: {11, 13}, {13}, {17, 23}, {19, 23}, {23}, {29, 31, 37}, {31, 37}, {37, 41, 43} (L1309); chain certificate "tightest step is 10729 → 15913" (L1311); level-13 first-struck statistics 1821 / 121 / 10 (L1305).
- b68. Kill data (L1317-1332): revealed c_g 233 (case 1) and 95 (case 19) below 200,000; kill lists complete for r ≤ 12 and g ≤ 10⁸, largest killed gear 4517; r-step gap maxima 220..564; "92,774 kills among the 25,994 gears ≤ 3·10⁵"; block-law numbers; witness c_198437 legs 39377242979 and 39377242981; tables K(d), K\*(d), F10, F30, H(w), D_all/D_sq.
- b69. Path B (L1335-1340): "V1 orbit statement: exact at q ∈ [7, 61], BPSW-probable at q = 67..113"; forced pairs 3, 16, 65, 166, 539, 1709; X_fit, cost and B2.8 tables.
- b70. Tower and limit values (L1349): "X(1) = 80434, X(7) = 43,849,291,330, and the P² reach endpoints are 1549 and 1,146,941."
- b71. Lap maxima (L1361-1370): all r in [0, M): 8, 6, 12, 16, 17, 23 at q = 7..23; survivor classes: 6, 6, 12, 16, 16, 23; exact all-r maxima at q = 29..43: 26, 20, 27, 33, 39.
- b72. Miscellaneous (L1352-1358): 20 {59, 61}-smooth numbers in (1, 29#]; per-gear strike minima at q = 11..23: 1, 5, 21, 76, 350.
- b73. Hand-off and chain data (L1210-1216): chain(T) holds with |T| = 388,397 (j ≤ 10⁷); 327 missed-copy hand-offs (328 revealed gears: 233 case 1, 95 case 19); 6,548 revealed gears below 10⁷, largest gap 14,160; "the 14 gears ≤ 1200 meet (r, r# − 2] for every prime r in [7, 2·10⁵]".

Lean status lines (L1104-1106): "The scratch files for C2 (2A.4) and C7 (2B.14) are not in the kernel. `c7_0926/C7Fourth.lean` builds with two deprecation warnings"; "RangeTopBand has no formal λ(g) and no theorem λ(g) = h\*"; list of parts "Not formalised".

### c. UNEXPLAINED REGULARITIES

Each item is recorded in the range as holding over a stated span with zero or few exceptions, with no mechanism given in the range.

- c1. L1045-1046: existence clause at the top gear: "No counterexample is known."; "the clause holds at every U⁻ prime for every prime q in 11..257"; and "At every prime q ≤ 257 no top gear has E_g < Λ(q), so those checks do not test the open case."
- c2. L1081: X10 strict increase: "No counterexample is known for g ≤ 10⁸ (instance, 5.13)."
- c3. L1200: "For every prime q in [7, 3000], the first twin copy above q lies below q², inside the window."
- c4. L1212-1214: "all 327 missed-copy hand-offs hold"; "the hand-off target holds at every prime q in [7, 39,377,242,978]"; "gear 198437 alone serves [31, 39,377,242,978]".
- c5. L1215: below 10⁷, "every hand-off is strong; the largest gap is 14,160".
- c6. L1218-1219: "the largest revealed gear ≤ X(7) is X(7) − 3069; no revealed gear lies in (X(13) − 107,292, X(13)]".
- c7. L1220: "No c_g is revealed for g in 17..73."
- c8. L1222-1224: "tail(7) is empty; for r = 11..61, tail(r) is non-empty and m_r > r (exhaustive for r ≤ 23 only); Anc(m_r) = {r} at r = 13..61."
- c9. L1225: "crossing pairs (t_r, t_r⁺) exist for r = 7..43, and t_r is not a missed copy for r = 11..43."
- c10. L1226: "v(m_r) + 2 > r# and shelf(v(m_r)) > isqrt(r#) for r = 7..61. This was demoted from PROVED to MEASURED."
- c11. L1227: "Direction-lemma brackets: failures at 17#, 19# and 23#; none at 11# or 13#."
- c12. L1252: "h2(G) ≤ 2G at G = 11..29."
- c13. L1259: "The T∩T = A∩A equality holds at q = 7..31." (Row 19, L1154, records its failure at q = 107..139.)
- c14. L1274: "Sole-striker equality is measured at q = 13..23 and fails at q = 11."
- c15. L1275-1276: band existence clause holds at q = 11..79, at q ≤ 197 except five q in the first round, then at every prime q in 11..257; example "761 divides 79# + 2, E ≈ 2.114·10²⁷, and the first survivor is at k = 41".
- c16. L1292: "An empty-band square occurs, for q ≤ 3000, only at q = 7 (g = 8, which is not prime)."
- c17. L1294-1295: "d\* = 3, 5, 5, 5, 11, 11 at q = 7..23, and d\* lies in the core at q = 11..23; copy M − 1 is deleted by an acting upper gear at q = 11..23".
- c18. L1304: "Every escape class at levels 7, 11, 13, 17 and 19 holds a revealed gear. The largest least witness is 42,561,936,551."
- c19. L1307-1308: "for g ≤ 10⁷, min λ/g = 0.9398"; "on every gear ≤ 2·10⁶, λ = h\* at all 148,925 gears with h\* > 2g/3, and no gear ≥ 41 has 3λ ≤ 2g".
- c20. L1310: "Among prime levels up to 59999, the Cap bound is attained only at P = 23."
- c21. L1312: "The shape model strikes every gear in 13..2·10⁶ before its cap."
- c22. L1313: "The κ = 4 entering kills up to 10⁷ are only 23→31, 67→83 and 199→227."
- c23. L1321: kill lists "complete for r ≤ 12 and g ≤ 10⁸; the largest killed gear is 4517".
- c24. L1325-1326: "The least κ equals K(b, c) in 15 of the 16 (leg, class) pairs. There are 14 boundary kills, all with κ = 2, all in classes 19 and 17."
- c25. L1327: R8 truth tables at q = 7..23 for r ≤ 50: "0 cases where the window holds but c_g is killed".
- c26. L1331: "the fully covered stretches are exactly those of 17, 29, 37, 41 and 149 (g ≤ 10⁸); the empty regions are 17, 29 and 41".
- c27. L1332: "The inert-run maxima are 8 (case 1) and 13 (case 19) for h ≤ 2·10⁵."
- c28. L1337-1339: "'No source leg strikes r' is measured for 187,237 exposures."; "Exact downward transfers reach at most copy 27."; "k\* has maximum 9."
- c29. L1343: "W = L ∩ ℕ \ {1, 29} is empty below 2·15¹⁰."
- c30. L1344: "No column other than 1 has more than 2 consecutive revealed levels; 14 columns have exactly 2."
- c31. L1345-1347: "Delta census: maximum 11 below 10⁷, and 22 below 2·15¹⁰."; "37 persistent strikers below 3000."; "Z_h = ∅ for 107 primes."
- c32. L1352-1353: "All 495 classes of machine 13 hold a revealed copy below 10⁶; the latest such copy is 35583."; "M\*_29 spares exactly copy 2."
- c33. L1358: "The shelves of 7, 11 and 17 are the only ones of size ≤ 2 among gears whose next gear is ≤ 2·10⁶."
- c34. L1370: lap maxima "Every value is below q' − 1." (Row 13, L1143, records that a uniform bound h(r) ≤ r + (q' − 2)M fails at q = 269 and q = 277.)
- c35. L1099 with L1418: realisation of admissible classes by prime pairs: "checked only for d ≤ 60 and p < 200,000"; "for d ≤ 60 and p < 200,000, every admissible class holds a prime pair".
- c36. L1100 with L1415: "the converse (every other even d has such a class) is checked only at residue level for d ≤ 200, with no general construction".
- c37. L1101 with L1417: d² + 2 ≤ 2p for all consecutive gears p ≥ 11 "is checked for p < 10⁷"; "(7, 11) is the only pair with d² + 2 > 2p".
- c38. L1438: P-iteration below Λ(q) at q = 7..257: "the only squares were E = 51 (q = 11, g = 17), E = 1247 (q = 17, g = 179), E = 355 (q = 17, g = 358, not prime) and E = 2015 (q = 23, s = +1, g = 9602, not prime). So no top gear has E_g < Λ(q) at any prime q ≤ 257".
- c39. L1435: "the only top gears for q ≤ 89: q = 59, s = +1 ... q = 71, s = −1 ...; first good k 5 and 7."
- c40. L1439: first good k is small at the quoted gears (1, 5, 1, 15); "The largest first k at q ≤ 89 is 41, at q = 79, s = −1, g = 761."
- c41. L1006: density law 2^(−r_L) "checked only for h ≤ 200000 and L ≤ 13".
- c42. L1423: twin gear pairs below 10⁸: "no prime above 37 and no 7 was shared" (the general statement is listed as proved at 2B.17, L1072; realisation "is instance data below 10⁸", L1102).
- c43. L1216: "the 14 gears ≤ 1200 meet (r, r# − 2] for every prime r in [7, 2·10⁵]".
- c44. L1190-1198: the least revealed copy above q is one of copy 1, c_7, c_11, c_13, copy 8 for all q ≤ 179.

### d. OWNER'S WORDS

No direct quotation of the owner appears in lines 982-1440. Two references to the owner's rules or decision:

- d1. L982 (heading): "General, but counting or locating type (not results under the working rules)". Follow-through in the range: every 2C item carries a [counting] or [locating] tag (L983-1023) and is held apart from sections 2A and 2B.
- d2. L1038: "Proved only by a counting argument (2C; not a result under the working rules, and whether it counts is the owner's decision): the existence clause at every non-top U⁻ prime, for every prime q ≥ 11." Follow-through in the range: no decision by the owner is recorded; the item stays in 3.2 as "Proved only by a counting argument" and L1043 adds "Also missing: a residue-level (non-counting) argument for any gear."

### e. CLOSINGS

Class (i), refuting instance in the repo's own data. Section 4 (L1111-1180), heading L1113: "Each row is a statement that was stated or used for all q, or for all gears, together with the instance that makes it false."

- e1. Row 44 (L1119): C7 small-case remark placing the tightest case at X = 18. Instance: "the largest ratio over X ≥ 1 is 17017/104976 = 0.16210, at X = 17 only".
- e2. Row 45 (L1120): C11 mirror flips ε. Instance: "(29, 31): p\* = 29 itself ... Both least split copies have c = 0 and ε = −1".
- e3. Row 46 (L1121): both gears act on the least split copy ⇔ c > d. Instance: "(17, 31), d = 14 < 17: the least split copy is j = 30, with legs 899 = 29·31 and 901 = 17·53 ... 31² = 961 > 901, so gear 31 does not act, while 17 acts."
- e4. Row 48 (L1123): capacity-form exception has E ≤ g. Instance: "q = 11, s = −1: g = 17, E = 51 < Λ\*(11) = 135 < Λ(11) = 195, and E > g. q = 17, s = +1: g = 179, E = 1247 < Λ(17) = 1575, and E > g."
- e5. Row 49 (L1124): capacity form read as unconditional. Instance: "q = 11 and q = 17 have U⁻ primes with E_g < Λ(q): g = 17 (E = 51) and g = 179 (E = 1247)."
- e6. Row 50 (L1125): C1E residue route. Instance: "q = 23, s = +1, E = 113 < Λ\*(23) = 1875 < Λ(23) = 2205: E² − 4 = 12765 = 3·5·23·37, with symbol 0 or +1 at every odd p ≤ 23"; conclusion "residues mod the primes ≤ q alone cannot exclude E < Λ(q)" (repeated at L1042).
- e7. Row 1 (L1131): sole strikers = primes of (q# − 2)(q# + 2) in U⁻. Instance: "q = 11: q# + 2 = 2312 = 8·17², and AB_11 = {17} ... The sole-striker set is empty."
- e8. Row 2 (L1132): B8 count for a window not containing offset 0. Instance: "Every q ≥ 7: take window [L, L] with L = M − m, one free gear r_0 = q and k = 0. There is at most one aligned copy (none at q = 7), against the bound q − 4 ≥ 3."
- e9. Row 3 (L1133): B8 count with an upper gear above q#. Instance: "a prime g > q# strikes no range copy".
- e10. Row 4 (L1134): ladder threshold. Instance: "q = 43, gear 53: the relaxed pattern exists, but no class mod M lands in the range. Every covering is rigid: 23 covering tuples per pattern, 0 in range."
- e11. Row 5 (L1135): unsigned landing rule. Instance: "At r = 7 (a_7 = 4): (0, +1) lands at 4 and (1, −1) at 2, yet 15(0 − 1) ≡ −1."
- e12. Row 6 (L1136): "Equivalently" across the ladder chain. Instance: "G = 11, H = 34: N_max = 7, but E_7(11, 7) = 36 > 33."
- e13. Row 7 (L1137): E_7 = T_G condition with t_G mod 7. Instance: "G = 223 ... E_7(223, 10) = 1011 > T = 996."
- e14. Row 8 (L1138): kill-free window as an iff. Instance: "g = 127 (case 19): 113 divides 127² + 30 but misses c_127 = (16139, 16141). g = 29 (case 1): 23 divides 29² + 10 but c_29 = (869, 871) = (11·79, 13·67)."
- e15. Row 9 (L1139): R8 "settled in full by the window". Instance: "q = 7, r = 2: c_13 = (179, 181) is revealed, yet no gear of {7, 11, 13} meets the r = 2 window. At q = 7, R8 holds with no window witness at 49 of the 50 values r ≤ 50."
- e16. Row 10 (L1140): RS block law without X² ≥ q. Instance: "When q > 4X² + 30, every block witness lies below q. At the fixed X_max(179), the witnesses' lower legs fall below q for q above about 7.45·10⁶⁹."
- e17. Row 11 (L1141): (2X)² < X# for every natural X ≥ 7. Instance: "X = 8, 9, 10: X# = 210 < 256, 324, 400."
- e18. Row 12 (L1142): window's lower end as every j ≥ 1 with 30j + 1 < q'². Instance: "For q = 31, q' = 37, j = 1: the legs 29 and 31 are ≤ q."
- e19. Row 13 (L1143): uniform lap bound. Instance: "q = 269, r = 262: h(r) = r + 270M. q = 277, r = 178: h(r) = r + 280M."
- e20. Row 14 (L1144): window form W clause 3 with "descendant" read as any class. Instance: "121 mod 210 at P' = 113 passes the criterion vacuously, but 121 = 11² is not a gear."
- e21. Row 15 (L1145): four distinct leg classes ⇔ g ∤ (q# − 2)(q# + 2). Instance: "Every machine gear g ≤ q: a ≡ 0 (mod g), so the classes collapse to ±t_g".
- e22. Row 16 (L1146): acting-free revealed criterion without the range bound. Instance: "q = 7, X = 14: copy 13 has legs 389 (prime) and 391 = 17·23, and none of 7, 11, 13 divides a leg."
- e23. Row 17 (L1152): the 2k bound. Instance: "k = 1 at q = 47: gear 53 strikes 4 consecutive survivors, 247507649335490 + {0, 7, 53, 60}. k = 2 at q = 37: 2749631283 + {0, 9, 29, 30, 41} ... k = 3 at q = 37".
- e24. Row 18 (L1153): B_1(q) ≤ c with c ≤ 6. Instance: "q = 293: a one-gear acting run of 7 elements."
- e25. Row 19 (L1154): unrestricted (16′) equality. Instance: "q = 107..139: gear 241 strikes consecutive survivors 1197 and 1213 but acts on neither."
- e26. Row 20 (L1155): revealed status periodic with period P. Instance: "P = 6685349671 ...: 29 and 31 act on copy 1 + P but not on copy 1."
- e27. Row 21 (L1156): every upper gear strikes some survivor. Instance: "q = 7: gears 11 and 13 strike none of the survivors 1, 2, 5, 6."
- e28. Row 22 (L1157): spacing t_g or g − t_g. Instance: "q = 11, g = 13: 23 → 36."
- e29. Row 23 (L1158): three consecutive g-struck survivors span exactly g. Instance: "q = 11, g = 13: survivors 16, 23, 36 span 20."
- e30. Row 24 (L1159): high member's deletion from a gear ≤ √ρ. Instance: "q = 13, d = 143: A(high) = {131}, and √ρ = 122.54."
- e31. Row 25 (L1160): no survivor pair has A(low) = A(high) = {g}. Instance: "q = 17, d = 3059: gear 23 on 209369 and 301139."
- e32. Row 26 (L1161): palindrome pair doubly deleted. Instance: "Not doubly deleted at q = 7, 11, 17, 19. At q = 7 the legs are 59, 61 and 149, 151."
- e33. Row 27 (L1162): acting pair law, literal ⇐. Instance: "g = 41, j = 2749631283, D = 11: copy j + 11 is not struck."
- e34. Row 28 (L1163): gear g strikes no copy j with 30j + 1 < g². Instance: "Gear 13 strikes copy 3 (91 = 7·13 < 169). There are 1043 counterexamples among gears < 500 with j < 3000."
- e35. Row 29 (L1164): every shelf contains a revealed copy. Instance: "Shelf 17 = {10, 11} and shelf 29 = {28, 29, 30, 31} contain none."
- e36. Row 30 (L1165): every head stretch holds a revealed copy. Instance: "g = 37: every copy in 46..52 has a composite leg. Also g = 17, 29, 41 and 149."
- e37. Row 31 (L1166): each survivor class has exactly one copy in the range. Instance: "Class 0 has none (q = 7..19)."
- e38. Row 32 (L1167): R12 ceiling system a total cover. Instance: "Fails at every q = 7..31, with 3, 3, 6, 10, 19, 62, 168, 585 gears uncovered."
- e39. Row 33 (L1168): every revealed missed copy in range has λ(g) > q. Instance: "q = 13: c_7 = (59, 61) has λ = 0, c_11 = (149, 151) has λ = 0, and c_13 = (179, 181) has λ = 7."
- e40. Row 34 (L1169): reduction to the capped strip. Instance: "Cap(13) = {17, 23}, and neither is revealed. The reduction fails at 50,139 of the 148,930 prime levels in [7, 2·10⁶]."
- e41. Row 35 (L1170): heredity of chain. Instance: "{c_7} ∪ {c_g : g ≥ 43,849,311,221} leaves machine 59 unserved."
- e42. Row 37 (L1172): V2. Instance: "q = 19, n = 33: the machine orbit of 33/5 mod 323,323 has 16 copies in the range, none revealed."
- e43. Row 38 (L1173): S4 exact transfer. Instance: "False for every q ≥ 29. For (2, 2), n = 12: 144 − 100 = 44 ≡ 2 (mod 7)."
- e44. Row 39 (L1174): reveal status at position ≥ 2 determines status of c_g or c_{g'}. Instance: "All four combinations occur: copies 14, 184, 8 and 267."
- e45. Row 40 (L1175): service-preserving map. Instance: "Copy 8 = (239, 241) serves [11, 239), and no revealed missed copy lies in [239, 2308]."
- e46. Row 41 (L1176): anchor sentence of kernel2 (4). Instance: "r = 11: m_11 = 179 and Anc(179) = {7, 11}."
- e47. Row 42 (L1177): written tower form. Instance: "y = 11, k = 1: J(11) = 5 is not a column."
- e48. Row 43 (L1178): log(top column)/log(period) = 2^(−k) at finite q. Instance: "q = 101: the ratios are 0.5000, 0.2612 and 0.1450 for k = 1, 2, 3."
- e49. 3.3 (L1052): relaxed-pattern alignment: "at q = 43, gear 53, every covering is rigid".
- e50. 5.5 (L1299-1300): free covers of the upper set closed at q = 7 and q = 11 by exhaustion: "C_7^free = ∅, by exhausting 143 phases"; "C_11^free = ∅, by branch-and-bound and HiGHS".

Class (ii), proved impossible inside the repo, cited:

- e51. Row 20 general form (L1155): "'both legs prime' has no period N ≥ 1 (RangeGen5)."
- e52. Row 15 (L1145): the four-class criterion is false at every machine gear g ≤ q by the collapse argument; true forms cited to RangeGen2, RangeGen3.

Class (iii), closed by a label or outside name with no refuting instance:

- e53. Row 36 (L1171): "Every K consecutive gears include one with a revealed cell among the first N." Closed as "False for every N and K [imports CRT and Shiu]." No instance is quoted in the row.
- e54. Row 47 (L1122): X10 import (4), the Jaeschke citation. Closed by outside literature: "Jaeschke 1993 determines ψ5..ψ8 exactly and gives only upper bounds for ψ9..ψ11 ... proved by Jiang and Deng, Math. Comp. 83 (2014)". This is a citation correction; the row says "The fact itself is true".
- e55. 3.10 (L1080): "No imported theorem closes it: Dusart, Baker–Harman–Pintz and RH–Cramér each fail for large g at d = 2, and no published unconditional short-interval theorem reaches length 4√x." And L1076: "at every pair if Legendre's conjecture holds".
- e56. 3.2 (L1041): what would close the top-gear clause is named as "a pseudosquare-type statement growing with q"; L1087: "a quantity of pseudosquare type". The item itself is left "Missing".
- e57. C11 (L1101): "That inequality for all consecutive gears p ≥ 11 would be a gap bound of size √(2p), which is not a theorem".
- e58. 3.1 (L1031): RANGE: "Six strategies each stop at RANGE-on-copies at twin-node sizes or at K itself; the exact stops are in `range_proof.md` section 4." (The stop is the statement itself; no refuting instance is given in this range.)
- e59. Layered lower bound (L994): "It has no content at finite q: no parameter choice exists below log q ≈ 300."

Class (iv), closed as "a count":

- e60. Heading L982 for all of 2C: "General, but counting or locating type (not results under the working rules)". The [counting] tag is applied to: B8 alignment count (L983), h2(q)/q → ∞ (L988), layered lower bound (L991), RS block law (L997), bounded-r form of R8 (L1001), fixed-H density (L1005), density law 2^(−r_L) (L1006), budget bounds (L1007), capacity criterion (L1009), existence clause at every non-top gear (L1015), capacity form of the clause (L1018).
- e61. The [locating] tag (same heading, L982) is applied to: Cap(P) bound (L995), λ(g) > 0.99g (L996), bounded-r form of R8 (L1001), "Range as a power" and the orbit-chain LOCATED item (L1008).
- e62. L990: h2(q)/q → ∞ "counts only as the remark that the ladder's ceiling is not uniform in q. No run is produced."
- e63. L1038: existence clause at non-top gears "Proved only by a counting argument (2C; not a result under the working rules, and whether it counts is the owner's decision)".
- e64. L1050: alignment of a relaxed covering pattern: "The only argument given compares their numbers, which is a count (2C)."

Class (v), dropped or left without a reason beyond what is quoted:

- e65. 3.6 (L1062): derived period and range: "Missing: the intended statement and its proof. The numbered text is not on disk, and the 'occurs once' clause can only mean 'at most once' or refer to the image of J."
- e66. 3.7 (L1068): derived-machine window thresholds: "Missing: a full argument. Only a sketch is recorded."
- e67. 3.11 (L1083): "Type-C twins below about q² (audit). The bound is stated imprecisely." Nothing further.
- e68. L1226: "This was demoted from PROVED to MEASURED." No reason is given in the range.
- e69. L1301: "C_13^free is undecided, and q ≥ 17 was not attempted."

### f. LOOSE ENDS

- f1. L1031: RANGE "is not established for all q"; K is the isolated unproved form.
- f2. L1039-1041: existence clause at the top gear when E_g < Λ(q) (or < Λ\*(q)); "What would close it: a general proof that 2q# − 4s + E² is never a square for odd E below the capacity bound ..., or a way to place a survivor in a band shorter than the capacity bound."
- f3. L1043: "Also missing: a residue-level (non-counting) argument for any gear."
- f4. L1049-1054: 3.3 alignment: "Missing: an argument that an aligned copy exists when a box has spare free gears"; "Also missing: when a pattern's coverings leave spare free gears ...; landings of different free gears at the same position."; "runs_gain records that no general lemma aligns a relaxed pattern into [1, M − 1]."
- f5. L1062: 3.6 intended statement and proof missing.
- f6. L1068: 3.7 full argument missing.
- f7. L1077-1079: X10: "Missing: consecutive pairs with a small gap where neither leg is prime."; "Closing it needs either a proof of L(g) for every gear g ..., or a counterexample."
- f8. L1083: 3.11 bound stated imprecisely.
- f9. L1087: "The growth in q of min{E : E² − 4s is a square mod every odd p ≤ q} ... It is certified only as E_g > 10⁸ for q ≥ 43."
- f10. L1088: "No check above q = 257. At q = 181 (q# + 2) and q = 191 (q# − 2) the composite cofactors (70 and 72 digits) remain unfactored".
- f11. L1089 and L1263: "h(43 + {53}) = 66 was not recomputed."
- f12. L1091: "There is no general explicit upper bound on h2(q); the trivial bound is h2(q) < ∏_{7≤p≤q} p."
- f13. L1092: "Exact floors for gear sets larger than {7} were not tabulated."
- f14. L1093: "Whether actual runs reach E_7 where E_7 > T_G was not tested."
- f15. L1095: "R8(q, r) for every q at a fixed r ≥ 1 by an argument without counting: not found, even for r = 1."
- f16. L1096: R8 for every r at once "is equivalent to the missed-copy hand-off target (R14, open)".
- f17. L1097: the class condition (p_n − p_{n−r})² + b_c < K_c·p_{n−r} for all large n: "That condition is open."
- f18. L1099: "it is not proved that every admissible class mod 15d holds a prime pair (p, p + d)".
- f19. L1100: the converse (every other even d has a class with c ≤ d) has "no general construction".
- f20. L1101: d² + 2 ≤ 2p for all consecutive gears p ≥ 11 "is not a theorem; it is checked for p < 10⁷".
- f21. L1102: "whether each member of the per-class striker sets recurs infinitely often is open, alongside the derived record's open question on the members of S(D)."
- f22. L1104-1106: Lean: scratch files for C2 and C7 not in the kernel; "RangeTopBand has no formal λ(g) and no theorem λ(g) = h\*"; the list "Not formalised: the C1 and C1E parts; the chain-covering lemma and the bound d0 < √(2g) + 1 for C4; the killer ordering, first lap, reduction, anchor, all-r equivalence and the cofactor detail for C5; C8, C11 and C12 ...; X10."
- f23. L1107: "The open questions of the earlier nodes are listed in `range_line_map.md` section 6."
- f24. L987: B8: "Nothing shows the hypothesis ... is met at any general q."
- f25. L1223: tail(r) "exhaustive for r ≤ 23 only".
- f26. L1237 and L1245: B_1 upper bounds at q = 37..53 "rest on the lane's exhaustive residue search"; h2 "Values at q = 43, 47 and 53 are lane-checked only."; L1246: "Lower bounds are known at q = 59, 97, 127, 199 and 293."
- f27. L1247: "At these q, ⌊Y/30⌋ ≤ 1, so R7's second inequality is only weakly tested."
- f28. L1301: "C_13^free is undecided, and q ≥ 17 was not attempted."
- f29. L1304: "Level 23 was not run."
- f30. L1323: "the conditional extension to 4·10¹⁸ holds for r ≤ 9."
- f31. L1335: V1 orbit statement "BPSW-probable at q = 67..113".
- f32. L1348: "The seed-period lists stop at 2000, and the level-2 zero-class 'exactly at' list covers h ≤ 3000."
- f33. L1355: "The shelf–survivor identity was enumerated only to machine 23."
- f34. L1428: "The scan script's comment that bases 2..37 are deterministic below 3.3·10²⁴ is wrong" (recorded; no note that the script was changed).
- f35. L1432: "The open case at (17, 19): the window is (299, 389] and its least prime is 307."
- f36. L1440: least passing E against Λ\*: "none lies below Λ\* at q = 139 and 173" (data recorded with no continuation).

### g. CONSTRUCTION ARGUMENTS

- g1. Capacity criterion (L1010-1011). Argument: with k = R(2i − 1), "For p in Y, p | k and p ∤ m; for p outside Y, p excludes exactly two classes of i, each meeting at most ⌈L'/p⌉ of the L' values", so if Σ 2⌈L'/p⌉ < L' some i survives. Where it stopped: needs E_g ≥ Λ'; L1040: "For the top gear of a side the clause is not proved for every q when E_g < Λ(q), or when E_g < Λ\*(q) with the refined value."
- g2. Non-top gear chain (L1016): "q ≥ 23: 2B.19 (3) gives E_g > √(N_s/2), 2B.19 (4) gives √(N_s/2) ≥ Λ(q), and the capacity criterion applies." Where it stopped: L1017: "except possibly at a top gear with E_g < Λ(q), of which there is at most one per side."
- g3. Square form of an exception (L1020-1022): any U⁻ prime outside the criterion "gives an odd E = E_g < Λ' with 2q# − 4s + E² = P²"; "if every odd E < Λ' has an odd p ≤ q with (E² − 4s | p) = −1, there is no exception, since P² ≡ E² − 4s (mod p)." Where it stopped: row 50 (L1125): "q = 23, s = +1, E = 113 ... with symbol 0 or +1 at every odd p ≤ 23 ... The implication is valid; its hypothesis is false, so residues mod the primes ≤ q alone cannot exclude E < Λ(q)."
- g4. Alignment of a relaxed pattern (L1049): "Such a copy exists exactly when the landing positions (at most 2n per free gear) plus at most two edge positions do not fill the line [0, T)." Where it stopped: L1050: "The only argument given compares their numbers, which is a count (2C)."; L1052: "at q = 43, gear 53, every covering is rigid".
- g5. X10 step law (L1076, L1079): "strict ⇔ a prime lies in (g² + A_g, g'² + A_{g'}]"; "in field terms, the rows 2, 3, 5, 7..g never strike every integer of that window". Where it stopped: L1077-1078: "Missing: consecutive pairs with a small gap where neither leg is prime. The tightest shape is twin gears with g ≡ 11 (mod 30), which need a prime in (g² + 28, g² + 4g + 14], of length 4g − 14."
- g6. K chain (L1031): "The full chain from K to 'infinitely many twin primes' is proved". Where it stopped: "Six strategies each stop at RANGE-on-copies at twin-node sizes or at K itself".
- g7. Row 3 (L1133): "a prime g > q# strikes no range copy, so K = {0}, W = 0 assigned to g has relaxed classes but no representative in the range." Used as the stop of the B8 count with an upper gear above q#.
- g8. Row 2 (L1132): window [L, L] with L = M − m, one free gear, k = 0: "There is at most one aligned copy (none at q = 7), against the bound q − 4 ≥ 3." Stop of the B8 count for windows without offset 0.
- g9. Row 15 (L1145): "Every machine gear g ≤ q: a ≡ 0 (mod g), so the classes collapse to ±t_g, and h⁻¹q# ≡ 0 meets class 0." Stop of the four-class criterion at machine gears.
- g10. Row 10 (L1140): "When q > 4X² + 30, every block witness lies below q." Stop of the RS block law without X² ≥ q.
- g11. L1004: "The ceiling on r comes from the method: at q = 179, R8 holds for every r."
- g12. Row 48 (L1123): "At every q, Y = all gears with L' = 1 certifies Λ' = 15M, which exceeds every E_g." Stop of the reading "exception always top for any certified Λ'".
- g13. C11 acting clause (L1101): "'both act on the least split copy ⇔ c > d' holds whenever d² + 2 ≤ 2p." Where it stopped: the inequality for all consecutive gears "would be a gap bound of size √(2p), which is not a theorem".
- g14. Kill-list finiteness (L1097): follows "if the class condition (p_n − p_{n−r})² + b_c < K_c·p_{n−r} holds for all large n. That condition is open."
- g15. L1251: "T_G(5) = 2G for primes 11..2000, which is general since K(3) = 3."

---

## Document 2: research/proof/range_kernel2_2026-09-25.md, lines 1-448 (whole file)

Title (L1): "Round record, 2026-09-25: ONE MACHINE, ONE PERIOD". Scope (L3): "kernel additions, the converse at the live anchors, the derivation tower in the limit, and the range-line map." Parts: 1 Kernel (L17-125), 2 Maths (2A L131-263, 2B L265-357, 2C L359-375), 3 Map (L379-448).

### a. OBJECTS

Terms block (L5-13):

- a1. Columns. L6: "Column n holds (6n − 1, 6n + 1)."
- a2. Strikes. L7: "Gear g (a prime ≥ 5) strikes column n iff g divides 6n − 1 or 6n + 1."
- a3. Machine q. L8: "The gears 5..q. Its period is q# and its RANGE is that whole period."
- a4. Copies. L9: "Copy j is (30j − 1, 30j + 1). Gear g strikes copy j iff j ≡ ±30⁻¹ (mod g)."
- a5. Acting. L10: "g acts on copy j iff g² ≤ 30j + 1."
- a6. Revealed. L11: "A copy j ≥ 1 is revealed when both legs are prime."
- a7. Range statement at q, RANGE. L12: "Some copy with 30j − 1 > q and 30j + 1 ≤ q# is revealed. RANGE is the range statement at every q."
- a8. Cases. L13: "(A, B) = (28, 30) in case 1 (g² ≡ 1 mod 30) and (10, 12) in case 19 (g² ≡ 19 mod 30)."

Kernel definitions:

- a9. MissedOffsets, missedA, missedB. L29-31: "`MissedOffsets g A B := (g^2 % 30 = 1 ∧ A = 28 ∧ B = 30) ∨ (g^2 % 30 = 19 ∧ A = 10 ∧ B = 12)`"; "`missedA g := if g^2 % 30 = 1 then 28 else 10`"; "`missedB g := if g^2 % 30 = 1 then 30 else 12`".
- a10. J1, J19. L65-66: "`J1 y := (y^2 + 29)/30`"; "`J19 y := (y^2 + 11)/30`".
- a11. Chain hypotheses (C). L92-96: "p : ℕ → ℕ with StrictMono p; ∀ k, (p k).Prime and ∀ k, (p k + 2).Prime; p 0 = 29; ∀ k, p (k+1) + 2 ≤ primorial (p k)".

2A terms (L133-143):

- a12. Rev. L134: "the lower legs of revealed copies."
- a13. S_1. L135: "the lower legs of revealed missed copies."
- a14. m_r, g_r. L137: "m_r = max{m ∈ S_1 : m + 2 ≤ r#}, and g_r is its gear."
- a15. tail(r), live. L138: "tail(r) = Rev ∩ (m_r, r# − 2]. r is live when tail(r) ≠ ∅."
- a16. v(m). L139: "v(m) = max{p ∈ Rev : p < m⁺}."
- a17. σ(y). L140: "the least prime with σ(y)# ≥ y."
- a18. Anc(m). L141: "the primes in [σ(m+2), σ(m⁺+2))."
- a19. t_r(S). L142: "t_r(S) = max{s ∈ S : s + 2 ≤ r#}."
- a20. x⁺ and (h−). L136: "the next member of the set in question"; L143: "the prime before h."
- a21. Top anchor. L170: "r = max Anc(m_r), the top anchor."
- a22. Service interval. L179: "service [σ(p+2), p)".
- a23. shelf(v). L204: "shelf(v) is the largest prime g with g² ≤ v + 2."
- a24. Base-6 missed column and S_1⁽⁶⁾. L156: "The missed column is (g² + 4, g² + 6), and 5 divides (g² + 4)(g² + 6) for every g ≥ 7. S_1⁽⁶⁾ = {29}."
- a25. Fixed row. L157: "Row f kills every unit class of (x² + a)(x² + a + 2)".
- a26. Synthetic set. L223: "S = {59, 149, 179, c_h0}, with h0 = 88317167310118487253308991274873222475549".

2B terms (L267-290):

- a27. J. L268: "J(y) = (y² + 29)/30 on the case-1 columns, y mod 30 ∈ {1, 11, 19, 29}."
- a28. L_0, L_k. L269: "L_0 is the odd integers, and L_k = {y : y, …, J^(k−1)(y) are all case-1 columns}."
- a29. delta(y). L270: "the least k with J^k(y) not a case-1 column."
- a30. pdepth(y). L271: "the largest m with y ∈ P^m."
- a31. Z_h. L272: "Z_h = {x mod h : x² ≡ −28 or −30 (mod h)}."
- a32. Tower, repaired form. L275: "P^(k+1) = {y ∈ L_k : gcd(J^k(y), 15) = 1}."
- a33. Limit L. L276: "L = ∩_k cl(P^k) = Z_2^× × ι⁻¹({1, 4, 11, 14}^ℕ) ⊂ Z_2 × Z_3 × Z_5."
- a34. ι. L277: "ι(y) = (J^k(y) mod 15)_{k≥0}, and ι∘J = shift∘ι."
- a35. s_a. L280: "s_a(z) = √(30z − 29) taking the root ≡ a (mod 15)."
- a36. E^(k)_h. L286: "E^(k)_h = J_29^(−(k−1))(Z_h)."
- a37. K_h. L312: "K_h = 1 + the longest backward chain when Z_h ≠ ∅."
- a38. W. L342: "Whether W is empty, that is, whether L ∩ ℕ is exactly {1, 29} or is infinite."
- a39. Orbit chain. L288-290: "p_(k+1) + 2 = x_k² + 30 or x_k² + 12".
- a40. The map file. L381-384: "`C:/dev/primes/research/proof/range_line_map.md`, 785 lines on disk ... Every item is tagged with its source and a status word: PROVED, Stands, LEAN, MEASURED, REFUTED or OPEN."

Used without a definition in this file: chain(S) (L147, L161), N_h (L287, L316), i_h (L287), P^m raw (L293), ω_19, ω_11 (L284), Φ_2, Φ_4 (L309).

### b. EXACT LAWS

Kernel (Lean, namespace RangeLine; L19: "none is in defaultTargets. All three files are untracked"; L22: "grep for sorry, admit, axiom and native_decide over all seven Range*.lean files: no matches"):

- b1. `legs_coprime_30` (L34). Kernel. "Both g² + A and g² + B are odd, have mod 3 ≠ 0, have mod 5 ≠ 0, and are Coprime to 30. It needs only the offsets, not g prime or g ≥ 7."
- b2. `composite_leg_small_factor` (L35). Kernel. "Concludes ∃ h, h.Prime ∧ 7 ≤ h ∧ h < g ∧ h ∣ L."
- b3. `missed_copy_revealed_iff` (L36), with `_case1` and `_case19` (L37-38). Kernel. "((g^2+A).Prime ∧ (g^2+B).Prime) ↔ ¬ ∃ h, h.Prime ∧ 7 ≤ h ∧ h < g ∧ (h ∣ g^2+A ∨ h ∣ g^2+B)."
- b4. Helpers (L41-46): missedOffsets_missed, legs_mod30 ("the legs are ≡ 29 and ≡ 1 mod 30"), mod30_unit_facts, prime_dvd_ge7, leg_le ("each leg ≤ g² + 30"), gear_not_dvd_leg. Kernel. Build L48: "Built RangeMissedReveal (141s) ... 0 errors and 0 warnings"; axioms L52.
- b5. `J1_exact`, `J19_exact` (L69). Kernel. "30·J1 y = y² + 29"; "30·J19 y = y² + 11".
- b6. `copy_map_on_gear` (L70). Kernel.
- b7. `J1_fixed_identity`, `J1_fixed_iff` (L71). Kernel. "30·((J1 y : ℤ) − y) = (y − 1)(y − 29)"; "J1 y = y ↔ y = 1 ∨ y = 29."
- b8. `sq_add_eleven_ne`, `J19_no_fixed` (L72). Kernel. "y² + 11 ≠ 30y for every natural y"; "J19 y ≠ y."
- b9. `J1_strictMono`, `J19_strictMono`, `J1_strictMonoOn`, `J19_strictMonoOn` (L73). Kernel.
- b10. `J19_lt_self_iff`, `J19_lt_self_list`, `J1_lt_self_iff`, `J1_lt_self_list` (L75-78). Kernel. "(y² % 30 = 19 ∧ J19 y < y) ↔ y ∈ {7, 13, 17, 23}"; "(y² % 30 = 1 ∧ J1 y < y) ↔ y ∈ {11, 19}."
- b11. `primorial_le_of_le` (L99). Kernel. "This restates Mathlib's primorial_mono."
- b12. `chain_implies_range_all` (L100-102). Kernel. "(C) : ∀ q, 7 ≤ q → RangeStatement q".
- b13. `chain_implies_range` (L103). Kernel.
- b14. `chain_implies_unbounded` (L104). Kernel. "(C) : ∀ N, ∃ r, N < r ∧ r.Prime ∧ (r+2).Prime. It composes chain_implies_range with range_implies_unbounded."
- b15. Kernel summary (L117-125). "Kernel-proved: strike and leg rules on copies; the locator closure; the missed-copy legs; range_implies_unbounded, twin_serves, serves_interval; the missed-copy reveal rule (both legs prime ⇔ no prime 7 ≤ h < g divides a leg); the J1/J19 fixed-point, monotonicity and below-self lists; chain ⇒ RANGE ⇒ twin primes unbounded". "Remains a hypothesis in Lean: RANGE itself, in its RangeStatement form (any twin pair in (q, q#])."

2A formulas and PROVED items:

- b16. F1 (L147-149). "Given RANGE, chain(S_1) ⇔ m_r > r at every prime r ≥ 7 with tail(r) ≠ ∅", with the two equivalent readings. Status: proved (items 2 and 8, L164-167, L187).
- b17. F2 (L150-153). Pair form: "(g⁺)² + B⁺ ≤ (g² + A)#" ⇔ "g² + A ≥ σ((g⁺)² + B⁺)" ⇔ "g² + A > max{r : g² + B ≤ r# < (g⁺)² + B⁺}". Status: proved (item 1); measured: "The three pair forms agree on all 327 consecutive pairs" (L221).
- b18. F3 (L154). "Failure at r ⇔ g_r² + A ≤ r, and then (g_r⁺)² + B > r#. So m_r ≤ r and m_r⁺ + 2 > r#: the anchor pair straddles the whole of (r, r# − 2]." Status: proved (item 3, L172-173).
- b19. F4 transport (L155). "c_h ∈ S_1 ⇔ some (p, p+2) ∈ Rev has p > h and p ≡ h² + A_h (mod (h−)#). For h > r (h ≥ 11), this class meets (r, r# − 2] only in c_h." Status: proved (item 5, L182-185); measured: 525 (r, h) cases, 0 other class members (L228).
- b20. F5 base 6 (L156). "5 divides (g² + 4)(g² + 6) for every g ≥ 7. S_1⁽⁶⁾ = {29}. The anchor form fails at every r ≥ 29 while every tail is non-empty." Status: proved clause at L239 ("proved: g² ≡ ±1 mod 5 puts a leg of c_g in row 5"); measured rows L233.
- b21. F6 fixed row (L157). "Row f kills every unit class of (x² + a)(x² + a + 2) ⇔ (f = 5, a ≡ 4) or (f = 3, a ≡ 0 or 2). f = 2, a odd, is excluded because 2 divides the base. This never applies in base 30." Status: PROVED item 7 (L186) "by an exact residue argument"; measured for primes f ≤ 397 (L235).
- b22. PROVED 1, crossing and pair forms (L161-163). "chain(S) ⇔ S meets (r, r# − 2] at every prime r ≥ 7 ⇔ t_r(S) > r at every prime r ≥ 7"; "m⁺ + 2 ≤ m# ⇔ m ≥ σ(m⁺ + 2) ⇔ Anc(m) = ∅ or m > max Anc(m)."
- b23. PROVED 2, live anchors (L164-167). "RANGE(r) with tail(r) empty implies m_r > r."; "Given RANGE, chain(S_1) ⇔ m_r > r at every live r."
- b24. PROVED 3, when m_r⁺ exists (L168-174). "The only chain inequality of RANGE with m_r⁺ as successor is v(m_r) ≥ σ(m_r⁺ + 2)."; "σ(m_r⁺ + 2) = nextprime(max Anc(m_r)). This equals r⁺ iff r = max Anc(m_r)"; "A failure at r is also a failure at every r' ∈ Anc(m_r) with r' ≥ r."; "(g_r⁺)² + B = m_r⁺ + 2 > r# at every r, failing or not."; "m_r = c_{g_r}, and failure ⇔ g_r² + A ≤ r."
- b25. PROVED 4, copies between the anchors (L175-181), clauses (a)-(d).
- b26. PROVED 5, transport (L182-185).
- b27. PROVED 8 (L187). "Given RANGE, chain(S_1) ⇔ no live r has m_r ≤ r." (The PROVED list runs 1, 2, 3, 4, 5, 7, 8; there is no item 6 in the text, L161-187.)

2A MEASURED (L189-235), each with its exact range:

- b28. Tails (L190): "tail(7) = ∅: the only copy in (179, 208] is 209 = 11·19. tail(r) ≠ ∅ at every r = 11..61. m_r > r at r = 7..61."
- b29. Least tail copies at r = 47, 53, 59, 61 (L191).
- b30. Anchors at r = 47..61 (L192-199), table of g_r → g_r⁺, m_r → m_r⁺ and struck primes strictly between (39, 799, 923, 848); intermediate-gear totals for r = 7..61 (L201) "These are check sizes, not results."
- b31. v(m_r) at r = 47..61 (L202): "At every r = 7..61, v(m_r) + 2 > r# and shelf(v(m_r)) > isqrt(r#)." L203: "This clause was labelled PROVED in (4) and is now MEASURED."
- b32. Anchor pattern (L205-209).
- b33. Log ratios (L210): "0.970129 at r = 7, 0.945885 to 0.999904 at r = 13..37, and ≥ 0.99996 at r ≥ 41."
- b34. Exhaustive tails at r = 7..23 (L211-219), table; "0 tail shelves outside [g_r, isqrt r#], 0 position-1 or head copies, and 0 exceptions to service containment at the top anchors 11..23."
- b35. S_1 and C7 (L220-222): "Gears ≤ 2·10⁵ give 328 revealed gears (233 case 1, 95 case 19)."; C7 with the 14 gears listed.
- b36. Synthetic set (L223-227): "The form fails at r = 179, 181, 191, 193, 197, 199. σ(m_r⁺ + 2) = r⁺ only at r = 199."
- b37. Transport (L228): "525 (r, h) cases (r ≤ 61, h ∈ (r, 199]) gave 0 class members in (r, r# − 2] other than c_h. Among h = 7..43, revealed members exist exactly for h = 7, 11, 13."
- b38. Bases 2, 6, 30 (L229-234): offsets; revealed missed gears "1 (3 → 11), 1 (5 → 29), 328"; "0 gears escape row 3 (base 2) or row 5 (base 6)"; base 6 rows; least RANGE₆ witnesses.
- b39. Fixed-row kills (L235): "For primes f ≤ 397, the full kills are exactly (2,1), (3,0), (3,2), (5,4)."

2B formulas and established items:

- b40. Tower membership, repaired gcd form (L275, L293). "Raw P^(k+1) has 8, 32, 128, 512, 2048 classes for k = 0..4, and the gcd form equals raw at every k." Status: Established.
- b41. Limit formula (L276-278) and interleaving "P¹ ⊇ L_1 ⊇ P² ⊇ L_2 ⊇ …". Status: listed under Formulas.
- b42. Periodicity and fibre (L294-297). PROVED. "J: P^(m+1) → P^m is onto, with every fibre of size 4. The class count 2^(2k+1) follows"; "For m ≥ 2 every class is case 1. Case rule over all columns below 10⁶: 133,333 case-1 and 133,333 case-19 columns, 0 failures."
- b43. Next-digit law (L279, L298-300). PROVED. "J(y + 15^k s) ≡ J(y) + 15^(k−1)·y·s (mod 15^k), then induction."; "exactly 4^k odd depth-k reps below 2·15^k, and each word of {1, 11, 19, 29}^k occurs once."
- b44. Inverse formula (L280).
- b45. Distance to the fixed point (L281-283): "p = 3, 5 repel: |J(y) − 1|_p = p·min(|y − 1|_p, |y + 1|_p)."; "p = 2 is neutral on 1 + 4Z_2".
- b46. Fixed points in L_15 and 2-cycles (L284-285): "1, 29, ω_19 and ω_11"; "−15 ± 8√−11, the roots of y² + 30y + 929 = 0."
- b47. Mixed fixed points (L302-306). Established. Includes "The only real periodic points are 1 and 29".
- b48. 2-adic (L307-310). Established. "exact periods in Z_2 are powers of 2"; "Φ_2 and Φ_4 have no 2-adic roots."
- b49. Strike rule on levels (L286): "h strikes level k iff J^k(y) ≡ ±30⁻¹ (mod h) iff J^(k−1)(y) mod h ∈ Z_h."
- b50. Strikers (L311-315). "stands as stated". "Z_h = ∅ for 107 primes below 3000 ...; for these K_h = 0, and h never strikes a limit column."; MEASURED below 3000: 37 persistent strikers with the listed cycle lengths; "K_7 = 1, K_17 = 2, K_43 = 4, K_109 = 13, K_179 = 15. The maximum, 138, occurs only at 2269."
- b51. N_h ≠ ∅ for every prime h ≥ 7 (L316). PROVED.
- b52. Revealed criterion (L317). "PROVED; it restates ACTING". "For a column x ≥ 15, the next copy is revealed iff no prime 7 ≤ h ≤ x divides a leg."
- b53. Revealed at every level (L287): "for every h ≥ 7, J^(i_h)(y) mod h ∈ N_h, with i_h = min{i : J^i(y) ≥ h}."
- b54. Orbit chain (L288-290, L329). LOCATED. "p_(k+1) + 2 ... ≤ ((p_k + 1)/30)² + 30 < p_k²/4 < p_k#. The last step uses Bertrand."; "It holds for every orbit, revealed or not (0 violations over 17,877 level pairs)."
- b55. Depth measurements (L318-325). MEASURED. Below 10⁷: "delta counts 1: 977777, 2: 260741, 3: 69527, …, 10: 9, 11: 2"; below 2·15^10: maximum finite delta 22 at 360,329,223,301 only.
- b56. Revealed runs (L326-328). MEASURED over columns 1..10⁶: "runs of revealed levels {0: 262714, 1: 3937, 2: 14}, plus column 1, which is revealed at every level."
- b57. 2C re-check table (L363-370): six scripts; a_anchors.py "0 mismatches against the record"; c1_tower.py next-digit law "1800 tests, 0 failures"; c3_runs.py criterion on x ∈ [15, 40000] "10,662 columns, 0 mismatches".
- b58. Note (L374): "Why P^k is all case 1 for k ≥ 2 ...: for odd y, y² + 11 ≡ 4 (mod 8), so J19(y) is even and never a column."
- b59. Split fact (L347): "Established only: 3 and 5 split completely in every ℚ(J^(−k)(a))."

### c. UNEXPLAINED REGULARITIES

- c1. L190: "m_r > r at r = 7..61"; "tail(r) ≠ ∅ at every r = 11..61".
- c2. L202-203: "At every r = 7..61, v(m_r) + 2 > r# and shelf(v(m_r)) > isqrt(r#)." "This clause was labelled PROVED in (4) and is now MEASURED."
- c3. L205-209: "Anc(179) = {7, 11}, the only two-anchor pair in r = 7..61. r = max Anc(m_r) at r = 11..61; r = 7 is the only non-top anchor. Anc(m_r) = {r} at r = 13..61."
- c4. L210: log ratios ln m_r / ln r# "≥ 0.99996 at r ≥ 41. These are height measurements that no proof uses."
- c5. L219: "Deleting all 31918 such copies leaves a witness for every q = 7..23."
- c6. L222: "S_1 from the 14 gears ≤ 1200 ... meets (r, r# − 2] at every prime r ∈ [7, 2·10⁵]."
- c7. L228: "Among h = 7..43, revealed members exist exactly for h = 7, 11, 13."
- c8. L234: least RANGE₆ witnesses at r = 7..61 all exist: "11, 17, 17, 29, 29, 29, 41, 41, 41, 59, 59, 59, 59, 71, 71."
- c9. L325, L343: "Only 1 and 29 have infinite delta."; "W is empty below 2·15^10 (about 1.15·10¹²)."
- c10. L326, L345: column 1 "is revealed at every level"; "no column ≤ 10⁶ other than 1 has more than 2 consecutive revealed levels"; exactly 14 columns have 2 (L327).
- c11. L328: "In 57269, 225181, 306991 and 758441 the second revealed step is a case-19 step."
- c12. L320-324: delta maxima: 11 below 10⁷ reached by exactly two columns; 22 below 2·15^10 "at 360,329,223,301 only"; "No column has delta 21, and 7 columns reach 19."
- c13. L305: mixed fixed points: "Exact deltas 4, 8, 4, 8, each followed by an exit. They do not approximate the 2-cycle."
- c14. L314-315: 37 persistent strikers below 3000 with the listed struck-cycle lengths; K_h maximum "138, occurs only at 2269".
- c15. L313: Z_h = ∅ for exactly 107 primes below 3000 (the list starts 19, 41, 61, 73, 83, 89, 97, 103, 139, 173).
- c16. L194-201: struck primes strictly between the anchors at r = 47..61 are 39, 799, 923, 848; intermediate-gear totals for r = 7..61 "15, 15, 15, 30, 35, 173, 49, 118, 329, 672, 92, 39, 799, 923, 848" ("check sizes, not results").
- c17. L330-332: service intervals of the 2-run columns 7229, 9371, 12421 "overlap" ([23, …), [37 or 41, …)).

### d. OWNER'S WORDS

No sentence in this file is attributed to the owner. The file refers to "the brief" and "the spec" (the round's instructions) in these places; the wording of the brief is not quoted:

- d1. L5: "Terms (as in the brief)".
- d2. L54: "the bounds 7 ≤ h < g are exactly as requested." Followed: yes (reviewer).
- d3. L57-59: "Two are stronger than asked"; "The brief's proof sketch for (b) had a wrong step. 'g² + 30 < (g+1)²' needs g ≥ 15, so it is false at g = 7, 11 and 13." What happened: "The Lean proof uses a different step"; "The reviewer confirmed this correction." (L60).
- d4. L86, L88: "The one difference from the spec is a name"; "Three results were added that were not asked for: copy_map_on_gear, J1_strictMonoOn and J19_strictMonoOn."
- d5. L112, L114: "the hypotheses match the spec and the step runs in the requested direction"; "chain_implies_range_all was added".
- d6. L375: "Not re-run here: the Lean builds (per the brief)". L3: "It did not rebuild Lean, and nothing under C:/dev/primes was modified."
- d7. L393: checker finding "No sentence judges prospects."

### e. CLOSINGS

Class (i), refuting instance in the repo's own data:

- e1. L238: "The anchor sentence of (4) as written. Refuted at r = 11: m_11 = 179 and Anc(179) = {7, 11}. What stands of it is the measured pattern above."
- e2. L239: "'A non-empty tail(r) forces m_r > r.' This does not follow from any rules that also hold in base 6. Instance: in base 6, S_1⁽⁶⁾ = {29} ..., (41, 43) ∈ tail₆(r) at every r ≥ 7, and m_r = 29 ≤ r at every r ≥ 29." (Rule-level refutation by the base-6 instance; the base-30 statement is listed at L246 as "neither proved nor refuted".)
- e3. L240: "Finite-horizon form '(RANGE(r') for r' ≤ R) ⇒ anchor form at r ≤ R'. Refuted in base 6 for R = 29..61: RANGE₆(r) holds at r = 7..61 while m_29 = 29."
- e4. L241-243: "Given RANGE₆, 'RANGE ⇒ chain(S_1)' and 'RANGE excludes a finite S_1' are refuted as consequences of rules that also hold in base 6." "Established without that condition: in base 6 both conclusions are false. So a derivation of either from base-6-valid rules would prove ¬RANGE₆, and with it ¬RANGE." "The rider 'any derivation must use the offset arithmetic' carries the same condition."
- e5. L335-338: "The written tower form P^(k+1) = {y ∈ L_k : 15 ∤ J^k(y)}. Instances: y = 11, k = 1 (J(11) = 5, not a column), and y = 3, k = 0. The written form gives 14, 56, 224, 896, 3584 classes against the raw 8, 32, 128, 512, 2048."
- e6. L339: "'674,971 is the unique deepest column (below 10⁷).' 8,645,779 also has delta 11, and six columns have pdepth 11."
- e7. L58: the brief's proof step "g² + 30 < (g+1)²": "false at g = 7, 11 and 13. At g = 11 the leg 151 is at least 12² = 144."

Class (ii), proved impossible inside the repo, cited:

- e8. L157 with L186: a fixed row in base 30: "This never applies in base 30."; item 7: "the (f−1)/2 nonzero squares must lie in {−a, −a−2}, which forces f ≤ 5."
- e9. L72: a fixed point of J19: `J19_no_fixed` (kernel). L71: fixed points of J1 other than 1 and 29: `J1_fixed_iff` (kernel).
- e10. L344: deciding W by a congruence: "No finite congruence decides it, since every cylinder of every length holds integers." (Reason given in the text; no kernel name.)
- e11. L313: "Z_h = ∅ for 107 primes below 3000 ...; for these K_h = 0, and h never strikes a limit column."

Class (iii), closed by a label or outside name:

- e12. L125: "Remains a hypothesis in Lean: RANGE itself, in its RangeStatement form".
- e13. L288 and L352: orbit chain labelled "LOCATED (belongs with RANGE and chain(S_1) consequences, not with the tower limit)"; "It stands as arithmetic and moves to the RANGE and chain(S_1) consequences."
- e14. L429: "The tier framing is moved to a Withdrawn note (571)." L407: "Two rows sat in the refuted table without instances: the tier framing and the 'exactly at' list."

Class (iv), closed as "a count":

- e15. L301: "The size statements (Haar measure 0, dimension log 4/log 15, log 2/log 3, log 2/log 5) are counting and are not part of what stands."
- e16. L353: "Counting: the Haar and dimension bracket is excluded from what stands. The histograms, the depth tree, the 37 strikers and the run distribution are measurements with exact ranges, not results."
- e17. L201: intermediate-gear totals: "These are check sizes, not results."
- e18. L210, L256: "These are height measurements that no proof uses."; "The height facts (log ratios, m_r > r to 61, the anchor pattern to 61, C7) are labelled measurements, and no proof uses them."
- e19. L259: "Counts appear only as check tallies. The (7) pigeonhole is an exact residue argument, not a density."
- e20. L439: map fix: "the budget percentages are dropped."

Class (v), dropped or stopped with only a practical reason or none:

- e21. L203, L255: v(m_r) clause: "labelled PROVED in (4) and is now MEASURED"; "The one locating clause that carried a PROVED label (v(m_r) on shelves above √(r#)) is now MEASURED." No reason for the demotion is written here.
- e22. L346: "The l = 5 factorisation passed 5 minutes and was stopped, and the mod-2^n cycle data stop at n = 20."
- e23. L248: "The anchors stop at r = 61, because deterministic Miller–Rabin is exact only below 3.3·10²⁴."
- e24. L174: "The failure mode 'S_1 finite' has no m_r⁺. It lies outside this anatomy and has to be treated on its own."
- e25. L348: "Rational non-integer points of L (denominators coprime to 30) were not examined."

### f. LOOSE ENDS

- f1. L246: "The base-30 converse (whether RANGE forces S_1 to meet (r, r# − 2] at every live anchor) is neither proved nor refuted. No base-30 model obeying the rules, with no fixed row, in which RANGE holds and the form fails, was built."
- f2. L247: "Whether RANGE excludes a finite S_1 in base 30. It is refuted only at the level of the rules, by bases 6 and 2."
- f3. L248: anchors stop at r = 61.
- f4. L249: "'Every r ≥ 13 is the only anchor' is not established past r = 61."
- f5. L250: "Tails were enumerated exhaustively only at r ≤ 23. At r = 29..61 only the least tail copy, the greatest tail copy and v(m_r) were located."
- f6. L251: "the intermediate-gear list was not independently re-derived."
- f7. L174: the "S_1 finite" failure mode "has to be treated on its own."
- f8. L171: "Nothing makes the failing r the top anchor."
- f9. L254: "No proof step bounds the height of a revealed copy."
- f10. L241: "RANGE₆ is open".
- f11. L342-344: "Whether W is empty, that is, whether L ∩ ℕ is exactly {1, 29} or is infinite."
- f12. L345: "Whether any column of W is revealed at every level. Such a column would give RANGE at every q ≥ σ(30J(y) + 1), and no finite striker set forbids it."
- f13. L346: "2-adic periodic points of period ≥ 8. Only periods ≤ 4 are certified."
- f14. L347: "Class counts at levels ≥ 4, the Galois group of the J-tower, and the Frobenius at h, which governs |E^(k)_h|."
- f15. L348: rational non-integer points of L "were not examined."
- f16. L349: "Numerical coverage: the striker checks cover primes up to 3000, and the raw leg checks cover h < 400 and levels ≤ 4."
- f17. L375: "Not re-run here: the Lean builds (per the brief); the dynatomic factorisations; K_h and the persistence lists; the 525-case transport grid (a lighter scan was run instead); the cycle data at 2²⁰."
- f18. L19: the three modules "are untracked (git status `??`)" and "none is in defaultTargets".
- f19. L435: "the fix report was cut off after item 20, so this assembly checked them on disk."
- f20. L444-448: "Not yet in the map": "The three new modules' theorems"; "The anchors at r = 47..61. Line 694 still reads 'Only r = 11..43 were measured'"; "The base-6 rule-level refutation and the fixed-row criterion"; "The tower-limit results and the repaired P^(k+1) form."
- f21. L381: the map is "untracked (not committed)".

### g. CONSTRUCTION ARGUMENTS

- g1. Composite leg has a small factor (L59): "a prime h > g has h ≥ g + 2, so h² > g² + 30 ≥ L (by larger_gear_sq). Nat.minFac_sq_le_self gives h² ≤ L, a contradiction." Completed in the kernel (L35). The earlier step "g² + 30 < (g+1)²" stopped at g = 7, 11, 13 (L58).
- g2. Missed-copy reveal rule (L167): "The legs are ≤ h² + 30 < (h+2)², h divides neither leg, and 2, 3 and 5 are excluded by the offsets." Completed (kernel b3).
- g3. Pair form reason (L163): "The reason: max Anc(m) = prevprime(σ(m⁺ + 2)), and m is prime."
- g4. Anchor straddle (L154, L172): "the anchor pair straddles the whole of (r, r# − 2]"; "(g_r⁺)² + B = m_r⁺ + 2 > r# at every r, failing or not." Where it stopped: L171 "Nothing makes the failing r the top anchor."; L174 the "S_1 finite" mode "lies outside this anatomy".
- g5. Copies between the anchors (L176): "Every revealed copy strictly between m_r and m_r⁺ sits at position ≥ 2 on a shelf h with g_r ≤ h < g_r⁺. The case-1 head of g_r⁺ lies between them and is never revealed."
- g6. Service containment (L179): "each of them has service [σ(p+2), p) ⊆ [r⁺, m_r⁺) = service(m_r⁺), so RANGE (coverage) neither needs them nor excludes them." This is where the attempt to draw m_r > r from the copies above r# − 2 ends.
- g7. Transport (L183-185): "A revealed class member p > h has no prime f < h dividing p or p + 2. So no such f divides a leg of c_h, and those legs (< (h+2)², not divisible by h) are prime."; "A class whose c_h is not revealed carries the striker on the same leg in every member, so it holds no revealed copy."
- g8. Fixed row (L186): "the (f−1)/2 nonzero squares must lie in {−a, −a−2}, which forces f ≤ 5." With L157: "This never applies in base 30."
- g9. Base-6 row 5 (L156, L239): "5 divides (g² + 4)(g² + 6) for every g ≥ 7"; "g² ≡ ±1 mod 5 puts a leg of c_g in row 5". Consequence S_1⁽⁶⁾ = {29}.
- g10. Base-6 model against the converse (L239-243): the rules also hold in base 6, where the conclusions are false. Exact stop: L246 "The base-30 converse ... is neither proved nor refuted."
- g11. RANGE ⇒ RANGE₆ (L241): "since every base-30 copy is a base-6 twin pair in the same interval."
- g12. Chain ⇒ range (L100-102): "The proof takes k = Nat.find (∃ k, q < p k) ... If k = 0: 31 ≤ 210 = primorial 7 ≤ primorial q. If k = j+1: p j ≤ q, so p(j+1) + 2 ≤ primorial(p j) ≤ primorial q." Completed (kernel); the chain itself is a hypothesis (C).
- g13. Orbit chain (L289): "p_(k+1) + 2 = x_k² + 30 or x_k² + 12, which is ≤ ((p_k + 1)/30)² + 30 < p_k²/4 < p_k#. The last step uses Bertrand." Exact stop: L352 "Under the hypothesis that the orbit is revealed"; L345 whether any column of W is revealed at every level is not established.
- g14. Periodicity (L295): "(y + 2·15^m t)² ≡ y² (mod 4·15^m), so y mod 2·15^m determines J(y) mod 2·15^(m−1)."
- g15. Case-1 only from level 2 (L374): "for odd y, y² + 11 ≡ 4 (mod 8), so J19(y) is even and never a column."
- g16. Real periodic points (L306): "J(y) − y = (y − 1)(y − 29)/30, J(ℝ) ⊆ [29/30, ∞), and J is increasing there."
- g17. 2-adic cycles (L308): "an isometric permutation lifts each cycle mod 2^n to a cycle of equal or double length. So exact periods in Z_2 are powers of 2." Stop: L346 "Only periods ≤ 4 are certified."
- g18. N_h ≠ ∅ (L316): "1 is struck iff h ∈ {29, 31} (copy 1 = (29, 31)). 29 is struck iff h ∈ {11, 13, 67, 79} ... The two sets are disjoint."
- g19. Revealed criterion (L317): "This is exact because √(x² + 30) < x + 1 iff x ≥ 15."
- g20. Empty Z_h (L313): "for these K_h = 0, and h never strikes a limit column."
- g21. No congruence decides W (L344): "since every cylinder of every length holds integers."; L345: "no finite striker set forbids it."
- g22. Tail-shelf bound (L257): "holds by definition from each copy's own height; it is not an existence bound."

---

## Document 3: research/proof/range_kernel_2026-09-25.md, lines 1-412 (whole file)

Title (L1): "Record: ONE MACHINE, ONE PERIOD (maths angles), assembled 2026-09-25". Parts: 1 Kernel (L3-141: RangeCopies, RangeLocator, RangeMissed, RangeHandoff), 2 Maths (2.1 L145-232, 2.2 L234-298, 2.3 L300-374, 2.4 L376-412).

### a. OBJECTS

- a1. Struck copy. L68: "A copy j is struck by g when g ∣ (30j−1)(30j+1)."
- a2. RangeStatement. L119: "`def RangeStatement (q : ℕ) : Prop := ∃ p, q < p ∧ p + 2 ≤ primorial q ∧ p.Prime ∧ (p + 2).Prime`"; L120: "`primorial` is Mathlib's root-level primorial, the product of the primes ≤ q."
- a3. Rev, S_1. L148: "Rev is the set of revealed lower legs. S_1 is the set of revealed missed copies."
- a4. σ(y). L149: "the least prime whose primorial is ≥ y."
- a5. m_r. L150: "m_r = max{m ∈ S_1 : m + 2 ≤ r#}."
- a6. t_r(S), x⁺. L151: "t_r(S) = max{s ∈ S : s + 2 ≤ r#}, and x⁺ is the successor of x in the set."
- a7. v(m). L152: "v(m) = max{p ∈ Rev : p < m⁺}."
- a8. tail(r). L153: "tail(r) = Rev ∩ (m_r, r# − 2]."
- a9. Domination and service. L156: "service(M) ⊇ service(R) ⟺ p_R ≤ p_M ≤ σ(p_R+2)# − 2."; L163: "service(R) is the primes in [σ(p_R+2), p_R)".
- a10. Non-dominated set N. L157: "N = ⋃_r tail(r). RANGE ⟺ chain(S_1 ∪ N)."
- a11. Region g and head. L164: "A copy j in region g = [J_g, sh(g′))"; "Case-1 heads are never revealed, because a head's upper leg is g²."
- a12. φ. L172: "The map φ(R) = least S_1 element ≥ p_R".
- a13. Crossing pairs. L176: "Crossing pairs (t_r, t_r⁺)".
- a14. Comb offset. L215: "Take D = J_{g′} − j."
- a15. Moduli and children. L237: "M_P = 30·∏_{7≤h≤P} h. The children of class C (least residue r_C) at row h = P⁺ are r_C + k·M_P for k = 0..h−1."
- a16. Child types. L238-241: "one zero child, k = −r_C·M_P⁻¹ mod h. It can hold only the gear h, which lies in Cap(P); e_h struck children, k = (ε − r_C)·M_P⁻¹ mod h for ε ∈ E_h^k; h−1−e_h escaping children."
- a17. Strike-class counts e_h. L242: "e_h^(1) = 2 + (−7/h) + (−30/h), with e_7^(1) = 0, and e_h^(19) = 2 + (−10/h) + (−3/h)."
- a18. Descendants. L243: "Desc_C(P′) = {n < M_{P′} : n ≡ r_C (mod M_P), and n mod h ∉ {0} ∪ E_h for every P < h ≤ P′}."
- a19. Window. L244-249: "let x = P′ + d_{P′}(D). Then D meets Cap(P′) iff all three hold: x ≡ D (mod M_{P′}); x ≤ max(37, 3P′/2); every prime h in (P′, x) has e_h = 0 or (x−h)² < 2h − B′".
- a20. Doom. L250: "C is doomed ⟺ C ∩ G = ∅ ⟺ every prime g ≡ r_C (mod M_P) has g²+A or g²+B composite."
- a21. Der_int. L303: "Der_int(M)(h) = min{copy c of M : 30c − 1 > h²}, and Der_int ∘ Der_int = Der_int. Since m_O = J and m_D = id, Der_int(O) = Der_int(D) = D."
- a22. Tower P^k. L304: "P^k = (J^k)*O, with J(y) = (y²+c)/30 (c = 29 in case 1, c = 11 in case 19). Column y carries copy J^k(y)."
- a23. P². L308: "P² = {y ≡ ±1, ±11 (mod 30); y ≢ ±4 (mod 9); y ≢ ±11 (mod 25)}, with κ′ = 1 iff y ≡ ±1, ±4 (mod 25)."
- a24. Strike set E^(k)_h. L310: "E^(k)_h = J_29^{−(k−1)}(J_c⁻¹{±30⁻¹}), with |J_c⁻¹(S)| = Σ_{s∈S}(1 + χ_h(30s − c))."
- a25. Pair count N(D). L311: "N(D) = Σ_{x∈E, x′∈E′} [h | D⁴ − 2(u+u′)D² + (u−u′)²], with u = 30x − c and u′ = 30x′ − c′; y = 0 and y = −D are dropped."
- a26. Acting across machines. L312: "g² ≤ 30j+1 (O) → h ≤ x (D) → h ≤ J^(k−1)(y) (P^k)."
- a27. Reach X(g). L313: "X(g) = isqrt((g²+A_g)# − 41)."
- a28. Serving. L314: "[σ(p+2), p) on legs, at every level."
- a29. f_C. L319: "f_C(h) = min{c ∈ C : 30c−1 > h²}".
- a30. C_S. L322: "C_S = O minus {J(h) : h ∈ S}".
- a31. Levels U^(k). L333: "U^(1) = {±1 − c}, U^(k+1) = {30y − 29 : y² ∈ U^(k)}."
- a32. ν(D) and mixed norms. L336-337: "ν(D) = [χ(−A′) = χ(−B′) = 1][h | M_{A′B′}(D)], except at coincidence primes. All six mixed norms M_{A′B′} have degree 16 and are irreducible over Q."
- a33. τ. L342: "τ = ε − c_κ′ (ε = +1 when the lower leg is struck, −1 when the upper leg is struck)."
- a34. Seeds. L343: "The seeds are ±30⁻¹ in branch 1 and the y with y² ≡ −10 or −12 in branch 19."
- a35. Chain reading. L351: "chain read as an unbounded sequence in which every member has a successor".
- a36. Shape-only model. L274: "A shape-only model up to 2·10⁶ (44,520 pairs)"; V_X named, not defined.

Used without a definition in this file: Cap(P), λ(g), Esc(P), G, G_{>P}, J_g, sh(g′), O, D (the machines), S_k, Δ_i, u_i, B2, B5(d), B9, A4, D8.

### b. EXACT LAWS

Kernel, RangeCopies (L18-64). Status: Lean, "Build completed successfully (3010 jobs)", "Sorry: none" (L50-51):

- b1. `copy_product`, `copy_strike_iff`, `copy_strike_iff_legs` (L23-25).
- b2. `minus_leg_iff_mod`, `plus_leg_iff_mod`, `copy_strike_class` (L28-30).
- b3. Four leg rules `leg_minus_minus`, `leg_plus_plus`, `leg_minus_plus`, `leg_plus_minus` (L33-36): "g ∣ 30 * (j + D) - 1 ↔ g ∣ D"; "↔ g ∣ 15 * D + 1"; "↔ g ∣ 15 * D - 1".
- b4. `copy_leg_rule` (L39): two struck copies at distance D give "g ∣ D ∨ g ∣ 15 * D - 1 ∨ g ∣ 15 * D + 1".
- b5. `exists_leg_minus`, `exists_leg_plus`, `copy_leg_rule_converse`, `copy_pair_iff` (L42-45); L62: "(d) is proved in full, with the extra bound 1 ≤ j < g."

Kernel, RangeLocator (L66-90). Status: Lean, build clean, "all 9 declarations use [propext, Classical.choice, Quot.sound]" (L84):

- b6. `class_meets_every_residue`, `class_residues_distinct` (L71-72).
- b7. `locator_closure_minus`, `locator_closure`, `locator_closure_contra` (L74-76): a class r mod N with g ∤ N holds a struck copy within k < g; contrapositive gives g ∣ N.
- b8. `locator_modulus`, `locator_modulus_prod`, `locator_modulus_le` (L77-79): "(∏ p ∈ (Finset.Icc 7 X).filter Nat.Prime, p) ∣ N"; "≤ N".

Kernel, RangeMissed (L92-114). Status: Lean, 0 errors, 0 warnings (L107):

- b9. `prime_ge7_mod`, `sq_mod30_cases`, `sq_mod30_exactly_one` (L95-97): "g ^ 2 % 30 = 1 ∨ g ^ 2 % 30 = 19".
- b10. `missed_copy_legs_case1`, `missed_copy_legs_case19`, `missed_copy_legs` (L98-100).
- b11. `dvd_of_dvd_sq_add`, `gear_misses_own_copy` (L101-102).
- b12. `larger_gear_sq`, `no_larger_gear_acts` (L103-104): "g ^ 2 + 30 < h ^ 2".

Kernel, RangeHandoff (L116-141). Status: Lean, "(3018 jobs) with 0 errors and 0 warnings" (L132):

- b13. `range_implies_unbounded` (L123). L137: "(a) is an implication whose hypothesis is the open range statement; this is intended".
- b14. `twin_serves`, `serves_interval_of_le`, `serves_interval` (L124-126).
- b15. `primorial_seven`, `small_cases` (witness p = 29), `small_case_7..17` (L127-129). L139: "The same witness p = 29 would work up to q = 28."

2.1 (L145-232):

- b16. Formulas (L156-160): domination; "RANGE ⟺ chain(S_1 ∪ N)"; crossing form "chain(S) ⟺ s_0 + 2 ≤ 210 and t_r(S)⁺ + 2 ≤ t_r(S)# for every prime r ≥ 7"; two-copy cover; "Given RANGE: chain(S_1) ⟺ m_r⁺ + 2 ≤ m_r# at every r with tail(r) ≠ ∅."
- b17. Standing 1, domination criterion (L163). PROVED. "Check: all revealed R < 5000 against revealed M < 150000, 21,918 pairs, 0 mismatches."
- b18. Standing 2, region and c_{g′} (L164-166). PROVED. "is revealed ⟺ no prime in 7..g divides either leg"; checks "gears 7..3001: 302,422 copies, 0 mismatches"; "the only uncovered j are the 484 case-1 heads."
- b19. Standing 3, direction lemma (L167-171). PROVED. Measured failures "region 709 (17#), region 3109 (19#), region 14929 (23#). There are none at 11# or 13#."
- b20. Standing 4, non-dominated set (L172-174). PROVED. "The map φ(R) = least S_1 element ≥ p_R preserves service exactly off N."; least tail copy by r listed for r = 7..43.
- b21. Standing 5, two-copy cover law (L175). PROVED. "The hand-off m_r⁺ + 2 ≤ m_r# already forces m_r > r."
- b22. Standing 6, crossing form (L176-189). "PROVED for sets of primes ≥ 29; {5, 43, 83} is outside the scope." Crossing pairs listed r = 7..43.
- b23. Standing 7 (L190-202). "RANGE forces the S_1 hand-off at every non-live anchor. PROVED." Anchors m_r → m_r⁺ listed for r = 7..43.
- b24. Standing 8, repaired converse-failure form (L203-204). PROVED. "RANGE ∧ ¬chain(S_1) ⟺ RANGE ∧ (S_1 finite ∨ ∃ consecutive (m, m⁺) in S_1 with m < σ(m⁺+2) ≤ v(m))."
- b25. Standing 9, witnesses at a live anchor (L205-207). PARTIAL. "At a live anchor, t_r witnesses every q in [m_r, t_r)."
- b26. Comb sign, fixed (L215). PROVED. "If h divides the lower leg of c_{g′}, copy j is struck by h exactly when D ≡ 0 or +15⁻¹ (mod h). If h divides the upper leg, the rule is D ≡ 0 or −15⁻¹."

2.2 (L234-298):

- b27. T1 (L255-257). PROVED. "The children take each residue mod h once, split 1 zero / e_h struck / h−1−e_h escaping ... The e_h formula holds with the single exception e_7^(1) = 0."; class sizes |Esc| for levels 7..23.
- b28. T2 (L258). PROVED. "the set is non-empty, and only non-emptiness is used downstream."
- b29. W (L259-262). "PROVED from B2 and B5(d). W2 is redundant given W1 and W3." Measurements: Cap(7..29); "λ(g) > 2g/3 for 41 ≤ g ≤ 10⁷"; exceptions g = 7, 11, 13, 23, 37 with λ = 0, 0, 7, 13, 23.
- b30. D1 (L263-269). PROVED. Four equivalent forms of doom; "A member chain ends at a zero child or at a struck child, with no third ending."
- b31. D2 (L270). PROVED. "Non-doom is inherited upward and doom downward."
- b32. D3 (L271). PROVED. "x(x²+A)(x²+B) has no fixed prime divisor on any escape class, and both leg polynomials are irreducible. Esc_k(P) is exactly the set of admissible case-k classes."
- b33. D4 (L272). "PROVED (imports Dirichlet)."
- b34. D5 (L273). PROVED.
- b35. D6 (L274). PARTIAL.
- b36. R (L275). PROVED (an equivalence). "No class is doomed ⟺ every Esc_k(P) class contains a prime g with g²+A_k and g²+B_k both prime ⟺ every class contains infinitely many such g."
- b37. Doom formulas (L250-252): "Some class is doomed ⟺ some class holds only finitely many revealed gears."; "No class is doomed ⟺ G_{>P} → Esc(P) is onto for every P."

2.3 (L300-374):

- b38. Standing 1-3 (L317-324). PROVED. "Der_int(O) = D"; "Der_int(D) = D"; "Der_int(M) = f_C ... and Der_int ∘ Der_int = Der_int for every machine"; (i), (ii); "D is the pointwise least fixed point, not the only one"; "D is the unique fixed point whose lower leg at every column h lies in (h², h²+30)."
- b39. Standing 4, P^k columns (L325). PROVED. "P² is 32 classes mod 450 and P³ is 128 classes mod 6750, with every fibre of J of size 4."
- b40. Standing 5, fixed columns (L326). PROVED. "J(y) < y exactly at y = 7, 11, 13, 17, 19, 23."
- b41. Standing 6, level-2 per-leg rule (L327-329). "PROVED as stated."
- b42. Standing 7, class-count sequence (L330-332). "PROVED as stated." "{2} → {0,2,4} → {0,2,4,6,8} → {0,2,…,16}, always even and at most 2^(k+1)."
- b43. Standing 8, pair rule, level form (L333). PROVED. "Check: 17,872 cases at levels 1 and 2, 0 failures."
- b44. Standing 9, level-2 pair rule over Q (L334-337).
- b45. Standing 12, acting (L340-341). PROVED. "h acts on column y of P^k iff h ≤ J^(k−1)(y), and a prime h = J^(k−1)(y) never strikes that column. The only exception, counting gear 5, is gear 5 at column 1 of every level".
- b46. Standing 13, separation identities (L342). PROVED.
- b47. Standing 14, persistence (L343-349). PROVED. Seed-period lists.
- b48. Standing 15, reach (L350). PROVED. "J(y′) ≤ X(g) with X(1) = 80434 and X(7) = 43849291330."
- b49. Standing 16 (L351). PROVED. "Chain is upward-closed ..., and S_k ⊆ S_(k−1)."
- b50. Standing 17, slack step (L352). PROVED.
- b51. Standing 18, range as a power, repaired (L353-354). PROVED. "The period of P^k is 15^(k−1)·q#. Every range column y of P^k satisfies y^(2^k) < 30^(2^k − 2)·q#."
- b52. Standing 19 (L355). "The orbit is O → D → D, D is the least fixed point, and acting stays diagonal along that orbit."

2.4 spot checks (L376-407), status: measured, rerun "from raw divisibility and trial division":

- b53. spot_a (L381-389): "Revealed-by-definition equals both-legs-prime for j ≤ 20000, 0 mismatches"; "Domination criterion: 4,966 pairs, 0 mismatches"; "No revealed j ≥ 2 lies outside the region of its top acting gear (j ≤ 20000)."
- b54. spot_b (L392-403): "The e_h formula matches raw unit roots for all 427 rows 7..2999 in both cases, 0 mismatches"; "Escape at level λ(g) equals 'c_g revealed' for gears 7..2999, 0 mismatches"; "Der_int(O) = J for the first 20000 lattice h."
- b55. spot_c (L406-407): "All 208 level-11 escape classes (144 in case 1, 64 in case 19) hold a revealed gear below 3·10⁶. The largest least revealed gear is 1,553,537".

### c. UNEXPLAINED REGULARITIES

- c1. L171: direction-lemma bracket failures "region 709 (17#), region 3109 (19#), region 14929 (23#). There are none at 11# or 13#."
- c2. L174, L189: "'t_r is not a missed copy' is a MEASUREMENT for r = 11..43 only."; "t_r is a missed copy only at r = 7, and t_r⁺ ≠ m_r⁺ for every r = 7..43 (measured)."
- c3. L202, L223: "tail(7) is empty and tail(r) is non-empty for r = 11..43"; "none has an empty tail."
- c4. L202: "Within J ≤ 10⁷, the live pairs are exactly the 5 straddling pairs."
- c5. L261-262: "λ(g) > 2g/3 for 41 ≤ g ≤ 10⁷. The formula exceptions are g = 7, 11, 13, 23 and 37, with λ = 0, 0, 7, 13 and 23."
- c6. L270: "Every class holds a revealed gear at levels 13 (1,952 classes) and 17 (28,352 classes). The largest least witnesses are 21,974,021 and 1,018,572,719; these are measurements."
- c7. L406-407: all 208 level-11 escape classes hold a revealed gear below 3·10⁶.
- c8. L274: the shape-only model "strikes every gear in 13..2·10⁶ before its cap."
- c9. L284: "no doomed class was found."
- c10. L361: "S_3 has no gear member with y ≤ 2·10⁵ (BPSW)."
- c11. L382: "No c_g is revealed for g in 17..73."
- c12. L331-332: first primes for each level-3 class count, both branches; every even value 0..16 occurs (L358: that every even value occurs at every level "is not proved").
- c13. L359: "The coincidence primes of the level-2 mixed norms (53, 631, 883 below 1000, all cross-κ′) are not characterised."
- c14. L344-347: seed-period-1 and period-2 lists (branch 1: {11, 13, 29, 31, 67, 79}, {37, 22573, 76091}; branch 19: {11, 13, 23, 37, 853}, {103, 8287, 851689}); closed forms only for periods 1 and 2 (L360).

### d. OWNER'S WORDS

No sentence in this file is attributed to the owner. References to requests, the spec and the working rules (wording of the requests is not quoted):

- d1. L15: reviewer "found no false statement, no vacuous hypothesis and no off-by-one, so no requested statement needed correcting."
- d2. L53, L57-61: "faithful, and stronger than requested in every part"; "'Strike' is plain divisibility, as the spec defines it"; "none of the requested statements is false. Some hypotheses were dropped".
- d3. L113: "no single theorem assembles the missed-copy law, and none was requested."
- d4. L138: "`serves_interval` carries three unused hypotheses ... to match the requested wording".
- d5. L369-370: "Item (16) runs down the P^k tower, which the working rules list under locating."; "Item (18) is a size statement, so it falls in the excluded counting class." Followed: both items carry the flag in the "Locating and counting" block.
- d6. L290: "`d2_window.py` at N = 10⁷ took 319.8 s, over the 5-minute limit, and the harness moved it to the background. It was replaced by `d2b_window.py`, which ran in the foreground in 69.0 s with identical results."

### e. CLOSINGS

Class (i), refuting instance in the repo's own data:

- e1. L210-214: "The reveal status of a copy at position ≥ 2 does not determine c_g or c_{g′}." Four instances: "(no, no): copy 14, legs (419, 421), g = 19"; "(no, yes): copy 184, legs (5519, 5521), g = 73"; "(yes, no): copy 8, legs (239, 241), g = 13"; "(yes, yes): copy 267, legs (8009, 8011), g = 89".
- e2. L216: "No service-preserving map Rev → S_1 exists. Copy 8 = (239, 241) has service [11, 239). There is no S_1 element in [239, 2308], since S_1 begins 59, 149, 179, 6269."
- e3. L217: "'The witnesses are tail copies' is false. At q = m_11 = 179, the missed copy c_79 = (6269, 6271) is a witness."
- e4. L278-281: W, last clause "Only fixed-least-residue chains ever meet a window; non-integer infinite paths never do." Instance: "13 mod 2310 → 4633 → 64693 → 1085713 → 10785403 → 233878273 → …. 13 is in Cap(11), since λ(13) = 7."
- e5. L338: ungated form of the level-2 pair rule: "h = 7, κ′ = (1, 1), D = 2. The raw count is 0 but the form without the [χ(−T) = 1] gate gives 2."
- e6. L339: indicator form: "h = 53, κ′ 1 then 19, D = 3 and D = 50, (T, T′) = (28, 10). Here ν = 2 and the raw count is 2 at both D, while an indicator term is at most 1."
- e7. L341: diagonality for a general f_C: "in Der_int(P²), gear 113 strikes on columns 31..109 and on its own column 113 (copy 953, legs 28589 = 11·23·113 and 28591), and 6301 divides the lower leg 45171869 of copy 1505729 at column 6301."
- e8. L322-324: D as the only fixed point: "D is the pointwise least fixed point, not the only one"; "Der_int(P²) is a fixed point different from D: column 7 carries copy 6 there, against D's copy 2."
- e9. L349: single persistence list: "The single list {11, 13, 29, 31, 67, 79} is the branch-1 set only. Instance: h = 23, branch 19, seed 6, with J_29(6) ≡ 6 (mod 23)."
- e10. L354: log(top column)/log(period) = 2^(−k): "at q = 101 it is 0.5000, 0.2612 and 0.1450 for k = 1, 2, 3."
- e11. L256: worker's check sentence corrected: "17 is in no case-19 escape class from level 7 on. 19 is in no level-17 class, but 19 mod 30030 is in Esc_1(13)."
- e12. L329: worker's "exactly at" list: "covers h ≤ 3000 only; under the iff, (26041, κ′ = 1) also has a struck zero class."
- e13. L274: shape data: "A shape-only model up to 2·10⁶ (44,520 pairs) strikes every gear in 13..2·10⁶ before its cap. So shape data cannot place a revealed gear in (11, 2·10⁶]."

Class (ii), proved impossible inside the repo, cited:

- e14. L206-207 (2.1 standing 9): "The only RANGE chain inequality with m_r⁺ as successor is σ(m_r⁺+2) ≤ v(m_r), and v(m_r) > m_r. So the S_1 hand-off σ(m_r⁺+2) ≤ m_r is not one of RANGE's chain inequalities."
- e15. L272 (D4, "imports Dirichlet"): "So doom has no finite-row certificate, and the rows striking a doomed class are unbounded."
- e16. L273 (D5): "If the acting bound is removed, every class is doomed and the tree is unchanged, so the tree (as sets) does not determine doom. 'Doom depends only on the acting bound' is withdrawn."
- e17. L164: "Case-1 heads are never revealed, because a head's upper leg is g²."

Class (iii), closed by a label or outside name:

- e18. L274, L286: "By König, an infinite model exists iff V_X ≠ ∅ for every X; this is the Hall-type supply statement, and it is not proved."; "It needs the Hall-type supply statement, which would be a counting argument."
- e19. L284: "'No class is doomed' is not proved ... It reduces exactly to R. The simplest part, infinitely many primes g²+A with g prime, is not proved here."
- e20. L358: "it needs the Galois group of the J-tower."
- e21. L363: "The O-shaped range on D's own period ... was only named. Relating it to RANGE is a window question and was not pursued."
- e22. L222: "The fixed-K version (via D8 and Shiu) was not attempted."

Class (iv), closed as "a count" (or as locating under the working rules):

- e23. L370: "Item (18) is a size statement, so it falls in the excluded counting class."
- e24. L369: "Item (16) runs down the P^k tower, which the working rules list under locating. Its members and tallies are flagged measurement."
- e25. L286: the infinite shape model "would be a counting argument."
- e26. L243, L294: descendants' size "an exact class count, flagged"; "the T1/T2 exact class counts are flagged and used only for non-emptiness."
- e27. L228: "Counting: none as a result. The figures 31,097 / 267,311, 21,918, 302,422, 388,323 and 72 (67 inside a bracket / 5 straddling) are sizes of checks."
- e28. L293: "Locating: the window form of W and the check heights (first-meet levels, least witnesses) are measurements only."

Class (v), dropped or left with only a practical reason or none:

- e29. L221: "No structural bridge found. No statement produces a revealed missed copy in (r# − 2, m_r# − 2] from revealed tail or head copies."
- e30. L288: "Level 19 (477,568 classes) was not re-run and level 23 (8,825,600 classes) was not run."
- e31. L289: "The leaf question beyond level 17 was not examined".
- e32. L361: "The converse arrows chain(S_(k−1)) ⇒ chain(S_k) were not addressed."

### f. LOOSE ENDS

- f1. L220: "The converse RANGE ⇒ chain(S_1) is open. It is reduced to the S_1 hand-offs at live anchors. Whether RANGE excludes a finite S_1 is also open".
- f2. L221: no statement produces a revealed missed copy in (r# − 2, m_r# − 2] from tail or head copies.
- f3. L222: "Independence rests on instances only ... not on a residue-level theorem. The fixed-K version (via D8 and Shiu) was not attempted."
- f4. L223: "Empty tails beyond r = 43 are undecided."
- f5. L224: "The same-machine lemma was raw-checked for gears ≤ 883 only."
- f6. L284: "'No class is doomed' is not proved, and no doomed class was found."
- f7. L285: "'Non-integer paths meet windows only finitely often' is unresolved. It would imply that some class is doomed."
- f8. L286: "The infinite shape model is not proved."
- f9. L287: "Whether tree shape plus window are consistent with doom at all heights, and whether doom depends on E_h at a fixed acting bound, are both open."
- f10. L288: B9 level 19 not re-run, level 23 not run.
- f11. L289: "is there a class whose only revealed gear is P⁺?"
- f12. L358: "Class counts at levels k ≥ 4 were not computed. That every even value up to 2^(k+1) occurs at every level is not proved".
- f13. L359: "Pair rule at level ≥ 3 is given only in level form"; coincidence primes "are not characterised."
- f14. L360: "Persistence closed forms exist only for seed periods 1 and 2, and the lists stop at 2000."
- f15. L361: converse arrows chain(S_(k−1)) ⇒ chain(S_k) not addressed.
- f16. L362: "Der_int(P²): its class counts and pair rule have not been derived."
- f17. L363: the O-shaped range on D's own period "was only named."
- f18. L364: "Level-3 raw checks are limited: strike sets for h ≤ 139 and the pair lemma for h ≤ 79."
- f19. L205: standing 9 is PARTIAL; L274: D6 is PARTIAL.
- f20. L8, L16: "the four .lean files are untracked and lakefile.toml is modified. Nothing was committed."; "Lean was not rebuilt."
- f21. L113: "no single theorem assembles the missed-copy law".
- f22. L325: "P⁴ (512 classes mod 101250) comes from the refuter's recomputation."

### g. CONSTRUCTION ARGUMENTS

- g1. Leg rules (L33-36, L56): "same-sign legs give g | D; minus of j with plus of j+D gives 2(15D+1); plus of j with minus of j+D, D ≥ 1, gives 2(15D−1)." Completed (kernel b3-b5).
- g2. L54: "j ≥ 1 in (b) and (c) is genuinely needed, because the minus leg is 0 in ℕ at j = 0."; L57: "a leg equal to g counts: g = 29 strikes copy 1."
- g3. Locator closure (L71-79): a class r mod N with g ∤ N meets every residue mod g within k < g, so it holds a struck copy; if no copy of the class is struck by any gear 7..X then the product of those gears divides N. Completed (kernel b6-b8). L86: "¬ g ∣ N already rules out N = 0, and 30j ≡ 1 (mod g) forces j ≥ 1."
- g4. Missed copy (L102-104): the gear misses its own copy; a larger gear's square is above it: "g ^ 2 + 30 < h ^ 2"; L111: "L/h < h already follows from L ≤ g²+30 < h²." Completed (kernel b11-b12).
- g5. L164: "Case-1 heads are never revealed, because a head's upper leg is g²."
- g6. L163: "service(R) is the primes in [σ(p_R+2), p_R), and σ is monotone."
- g7. Direction lemma (L168-170): "Neither c_g nor any missed copy with lower leg below p_R dominates R."; "The bracket fails only when a primorial lies in [p_R+2, g′²+B′). These intervals are disjoint across regions, so each primorial fails the bracket in at most one region."
- g8. L175: "The hand-off m_r⁺ + 2 ≤ m_r# already forces m_r > r."
- g9. Converse attempt (L205-207): "At a live anchor, t_r witnesses every q in [m_r, t_r). The only RANGE chain inequality with m_r⁺ as successor is σ(m_r⁺+2) ≤ v(m_r), and v(m_r) > m_r. So the S_1 hand-off σ(m_r⁺+2) ≤ m_r is not one of RANGE's chain inequalities." Exact stop: L220-221 "The converse RANGE ⇒ chain(S_1) is open"; "No statement produces a revealed missed copy in (r# − 2, m_r# − 2] from revealed tail or head copies."
- g10. L216: copy 8 "is covered by c_13 = [7, 179) and c_79 = [13, 6269) together, and by neither alone."
- g11. Children (L239, L255): "one zero child ... It can hold only the gear h, which lies in Cap(P)"; "The children take each residue mod h once ... A struck child's gears are > h, and h strikes their c_g."
- g12. D1 (L269): "A prime member lies in Cap(P′) at every prime P′ in [max(P, λ(n)), n) and has one outcome there. A member chain ends at a zero child or at a struck child, with no third ending."
- g13. D2 (L270): "Non-doom is inherited upward and doom downward."
- g14. D4 (L272): "For every finite row set H there is a subclass free of H that holds infinitely many gears. So doom has no finite-row certificate".
- g15. D5 (L273): "If the acting bound is removed, every class is doomed and the tree is unchanged, so the tree (as sets) does not determine doom."
- g16. D6 (L274): shape-only model. Exact stop: "By König, an infinite model exists iff V_X ≠ ∅ for every X; this is the Hall-type supply statement, and it is not proved."
- g17. R (L275, L284): doom reduces to R. Exact stop: "The simplest part, infinitely many primes g²+A with g prime, is not proved here."
- g18. Window (L281): "a class meets a window at most at its least residue, and the meeting certifies only that member."
- g19. Fixed columns (L309, L326): "The fixed columns are 1 and 29, because 30(J(y) − y) = (y−1)(y−29)."; "In case 19 the discriminant 856 is not a square."
- g20. Derivation (L317-323): "For every lattice h, the least j with 30j−1 > h² is J(h)."; "Der_int ∘ Der_int = Der_int for every machine; the increasing-legs hypothesis is not needed."; "D is the unique fixed point whose lower leg at every column h lies in (h², h²+30)."
- g21. Diagonal acting (L340): "h acts on column y of P^k iff h ≤ J^(k−1)(y), and a prime h = J^(k−1)(y) never strikes that column." Exact stop for general machines: L341 "For a general f_C, diagonality and 'the column's own gear never strikes' both fail".
- g22. Persistence (L343, L348): "The sequence k → E^(k)_h is eventually periodic, and h strikes at every level iff a seed lies on a J_29-cycle mod h."; "Any 2-cycle needs (−11/h) = 1." Stop: L360 closed forms only for seed periods 1 and 2.
- g23. Slack step (L352): "u_{i+2} < p_{i+1}·u_{i+1} implies Δ_{i+1} > Δ_i. A D-column g ≤ p_{i+1} with p_{i+1} > 15 gives u_{i+2} < p_{i+1}(p_{i+1}+2)."
- g24. Range as a power (L353): "The period of P^k is 15^(k−1)·q#. Every range column y of P^k satisfies y^(2^k) < 30^(2^k − 2)·q#." Exact stop: L354 the ratio "holds only as a limit in q"; L370 "falls in the excluded counting class."
- g25. Chain down the tower (L351): "Chain is upward-closed ..., and S_k ⊆ S_(k−1)." Exact stop: L361 "The converse arrows chain(S_(k−1)) ⇒ chain(S_k) were not addressed."

---

## Document 4: research/proof/range_line_map.md, lines 1-801 (whole file)

Title (L1): "Range line: map of results". Scope (L3): "theory-tree nodes R5.f.xxxv.c.xxv to R5.f.xxxv.c.xxxi (2026-09-23 to 2026-09-25), the four round records and the Lean kernel." L5: "Current status of every statement: see `range_generality_ledger.md`." Sections: 1 range statement (L24-64), 2 exact equivalent forms (L68-197), 3 proved laws (L201-505), 4 kernel table (L509-571), 5 refuted statements (L575-692), 6 not established (L696-775), 7 where the records are (L779-801).

### a. OBJECTS

Status words (L15-20): "PROVED: the statement stands as proved in an adjudicated round record or tree node"; "Stands: ... the record gives checks rather than marking it proved"; "LEAN: proved in the Lean kernel"; "MEASURED: a computation over the stated range. It is not a proof."; "REFUTED: shown false, with an instance."; "OPEN: not established."

Section 1 terms:

- a1. q#. L28: "the product of all primes up to q."
- a2. Gear. L29: "a prime. The gears laid over the copies are the primes above 5 ... The primes 2, 3 and 5 form machine 5, which lays out the copies."
- a3. Machine q. L30: "the primes up to q, taken together."
- a4. Period. L31: "the length after which a machine's pattern of divisibility repeats. Machine q has period q#."
- a5. Column. L32: "column n is the pair (6n − 1, 6n + 1)."
- a6. Lap. L33: "one period of machine 5, which is 5 columns. Lap j holds the columns n = 5j + e, where e = 0..4 is the offset. Machine 5 leaves offsets 0, 2 and 3 open."
- a7. Copy. L34: "copy j is the pair (30j − 1, 30j + 1) ... It is a copy of machine 5's known opening (−1, 1), carried to the multiple 30j."
- a8. Legs. L35: "The lower (minus) leg is 30j − 1 and the upper (plus) leg is 30j + 1."
- a9. Strike, a_g. L36: "gear g strikes copy j when g divides one of its legs ... j ≡ ±a_g (mod g), with a_g = 30⁻¹ mod g."
- a10. Acting. L37: "gear g acts on copy j when g² ≤ 30j + 1. Write a struck leg as g·h. Then acting is exactly h ≥ g: the gear is the smaller factor of the leg it divides".
- a11. Revealed. L38: "copy j is revealed when no acting gear strikes it. For j ≥ 1 this holds exactly when both legs are prime ... Copy 0 is the one exception".
- a12. Range of machine q. L39: "the copies j with 30j − 1 > q and 30j + 1 ≤ q#."
- a13. Window of machine q. L40: "the copies of the range with 30j + 1 < q'², where q' is the next prime after q."
- a14. Range statement, RANGE, Lean form. L44-46: "some copy of machine q's range is revealed"; "RANGE: the range statement at every prime q ≥ 7."; Lean form "also admits twin pairs off the copies."
- a15. Survivor class. L61: "a class of copies mod q#/30 that no gear from 7 to q strikes."

Section 2 terms:

- a16. Service, σ(y). L72-73: "a revealed copy with legs (p, p + 2) serves machine q when q < p and p + 2 ≤ q#."; "σ(y): the least prime whose primorial is ≥ y."
- a17. Chain, T. L77-81: "chain(S) holds when: S is infinite, p_0 + 2 ≤ 210, and p_{k+1} + 2 ≤ p_k# for every k."; "T is the set of all revealed copies."
- a18. Shelf. L84: "shelf(g) is the copies [j_g, j_{g'}), with j_g = ⌈(g² − 1)/30⌉ and g' the next gear."
- a19. Region, head copy. L85: "the copies [J_g, j_{g'}), with J_g = ⌈(g² + 1)/30⌉ ... In case 1 it is shelf(g) minus the head copy j_g, whose upper leg is g²."
- a20. Position. L86: "position n of gear g is copy J_g + n − 1. Position 1 is the missed copy c_g".
- a21. Gear form. L90: "the gear set contains two gears differing by 2 whose midpoint is divisible by 30, the lower above q and the upper at most q#".
- a22. Cases. L95-96: "Case 1: g ≡ ±1, ±11 (mod 30). Set (A, B) = (28, 30). Case 19: g ≡ ±7, ±13 (mod 30). Set (A, B) = (10, 12)."
- a23. Missed copy c_g. L97: "the lowest copy at or above g² that g does not strike. It is copy J_g = ⌈(g² + 1)/30⌉, with legs g² + A and g² + B."
- a24. Revealed gear, G, S_1. L98: "a gear g whose c_g is revealed. G is the set of revealed gears. S_1 is the set of revealed missed copies."
- a25. Hand-off. L99: "the hand-off g_i → g_{i+1} holds when g_{i+1}² + B ≤ (g_i² + A)#."
- a26. P and X(g). L104-106: "Put P = (g² + A_g)#."; "X(g) = isqrt(P − 41)."
- a27. Slack. L111: "p_i = g_i² + A_i ... u_i = p_i + 2 ... Δ_i = θ(p_i) − ln(u_{i+1}), with θ(x) = ln(x#)."; L112: "g_{i+2} ≤ p_{i+1} (a strong hand-off)".
- a28. S_{≤N}, S_stretch. L116: "The record uses S_{≤N} without defining it. On the map's reading it is the revealed copies at positions ≤ N of their gear. S_stretch is the revealed copies in stretches".
- a29. SQ. L118: "the square family: the copies c_m = copy ⌈(m² + 1)/30⌉ for integers m, not only primes. SQ_unit takes the units m and SQ_all takes all m."
- a30. Converse terms. L124-129: Rev; x⁺; "m_r (the anchor at r): the largest m in S_1 with m + 2 ≤ r#"; "tail(r): the members of Rev in (m_r, r# − 2]"; "An anchor value m is live when tail(r) is non-empty for some r with m_r = m"; "v(m): the largest member of Rev below m⁺"; "Copy M dominates copy R when M serves every machine that R serves."
- a31. N and t_r(S). L138, L143: "Let N be the union of all tail(r)."; "t_r(S) = the largest s in S with s + 2 ≤ r#."

Section 3 terms:

- a32. Least cofactor k0. L218: "k0 = min(u, 30 − u), with u = g⁻¹ mod 30. So k0 is 1, 7, 11 or 13."
- a33. Struck copies of one gear. L225: "j = m·g ± j0, with j0 = (g·k0 − ε)/30 and ε = +1 if r < 15, −1 otherwise."
- a34. t_g, σ_p. L226: "t_g = 15⁻¹ mod g"; "σ_p = min(t_p, p − t_p)".
- a35. Shadowed strike. L216: "every strike that does not act is shadowed. The least prime factor of that leg acts on the same copy."
- a36. Joint classes, w. L236: "four joint classes: 30j ≡ ±1 (same leg ...) and 30j ≡ ±w (split ...), with d·w ≡ p + q (mod pq)."
- a37. Least split copy and c. L238: "both gears act iff c > d, where d·h_p = c·q ± 2."
- a38. F_g. L241: "First-strike copy: F_g = min{j ≥ 1 : g | 30j ± 1} = min(a_g, g − a_g). The record writes it J_g".
- a39. Type-C twins. L244-246: "(p ≡ 29 mod 30): exactly two joint copies below about q² are not acted on by both gears. j* = (p + 1)/30 ..."
- a40. Kill, r-th lower neighbour. L252: "Gear h kills c_g when h < g and h strikes c_g. The r-th lower neighbour of g is the r-th gear below g."
- a41. K(d), K\*(d). L253-254: "The killer set K(d) lies in [7, (d² + 30)/2]."; "K*(d), the members of K(d) with h + d prime".
- a42. F30, F10. L257: "Equality holds exactly on the families F30 and F10."
- a43. S(D), H(w). L270-271: "a finite set S(D), whose members are < (D² + 58)²/4."; "A prime above H(w) divides a leg of at most one gear in any set of gears of width w."
- a44. Row, E_h. L283, L285: "A row is a gear h, considered as a possible striker of the missed copies c_g of larger gears g."; "E_h, the unit roots of x² ≡ −A or −B."
- a45. Inert row. L294: "a row is inert for a case when it can never strike c_g for any prime g > h of that case."
- a46. w_h. L301: "w_h = 1 − |E_h|/(h − 1)."
- a47. x_g and silent run p1. L307-308: "x_g = −1 in case 1 and x_g = −2·5⁻¹ in case 19"; "p1 is the length of the run of missed copies headed by c_g."
- a48. K_n. L312: "Copy J_g + n − 1 has legs g² + 2K_n and g² + 2K_n + 2, with K_n = 15n − 1 (case 1) or 15n − 10 (case 19)."
- a49. Escape class, Esc(X). L322: "a level-X escape class is a class of gears g mod 30·∏_{7≤h≤X} h, of one case, such that no row h ≤ X strikes c_g for the gears g > X in the class."
- a50. Dormancy set D_h. L333: "the unit residues of g mod h whose centred value ρ (|ρ| < h/2) has ρ² < h − B, or has ρ even and ρ² < 2h − B'."
- a51. Live row, λ(g). L334: "row h is live on g when 7 ≤ h < g, e_h > 0, and g mod h is not in D_h. λ(g) is the largest live row."
- a52. d0, h\*. L336: "let d0(g) be the least even d ≥ 2 with (d + 1)² ≥ 2g + 1 − B', and let h* be the largest non-inert prime ≤ g − d0."
- a53. Capped set. L343: "Cap(P) is the set of gears g > P with λ(g) ≤ P."
- a54. κ. L345: "For a kill of c_g by h = g − d, the cofactor is κ = (d² + A')/h".
- a55. Doomed. L351: "an escape class C at level P is doomed when no escaping descendant at any level P' ≥ P meets Cap(P')."
- a56. Shelf formulas. L365, L367: "j_g = ⌈(g² − 1)/30⌉ = (g² − 1 + 12χ(g))/30, with χ(g) = [g² ≡ 19 mod 30]."; "N(g) = (G(2g + G) + 12(χ(g') − χ(g)))/30, with G = g' − g."
- a57. Silent gear, off. L369: "gear g is silent when it strikes no copy of its own shelf. This happens iff (g, g + off/2 − 1] contains a prime, with off = 0, 6, 0, 10, 6, 0, 20, 0".
- a58. Protected length, stretch, cell. L384-386: "L = j_{g'} − J_g"; "l = min(p1, L), the silent run of g cut at L."; "cell n of gear g is copy J_g + n − 1".
- a59. Comb. L393: "A striker's teeth on a stretch form a comb with gaps alternating m_h and h − m_h, where m_h = min(t_h, h − t_h) ≥ (h − 1)/15."
- a60. Covered stretch. L398: "a stretch is covered when every cell is struck by a striker below g."
- a61. Survivor set S_q, P(j). L408, L411: "S_q = {j : gcd(900j² − 1, q#/30) = 1}"; "P(j), the least prime factor of (30j − 1)(30j + 1)."
- a62. Lower set; raw and live copies. L415: "the lower set is the primes that lay out the copies (2, 3 and 5 in the original machine) ... c.xxvi calls these the raw and the live copies."
- a63. Rung. L416: "a rung y is a lower set of the primes up to y."
- a64. M(j), c(j, e). L419: "M(j) is the product of the gears acting on copy j, and c(j, e) = j + e·5⁻¹ mod M(j)."
- a65. Exposure. L421: "An exposure (j, e) is a column n = 5j + e at offset 2 or 3 with both 6n − 1 and 6n + 1 prime."
- a66. r(j, e), k\*. L423-424: "r = r(j, e) be the least copy of the class c(j, e) mod M(j)"; "k* is the least k with 6kM mod y# a nonzero open offset of the rung y."
- a67. Forced pair, sh(j'). L426: "A pair of copies (j, j') is forced when j'² ≡ j² modulo the product of the gears 7..max(q, sh(j')). Here sh(j') is the top gear acting on j'."
- a68. F and the machine orbit. L431: "F = {x : 25x² ≡ n² mod M_X}, with n = 5j + e, X = sh(j) and M_X the product of the gears 7..X ... The machine orbit is one of these orbits".
- a69. Derived machine. L438-440: "the columns are the integers x with x² ≡ 1 or 19 (mod 30). Column x carries copy J(x) = (x² + c)/30"; "A striker is a prime h ≥ 7 read on the columns."
- a70. N(D), τ, n_T(h). L445-449: "N(D) is the ordered-pair count on units"; "τ = x² ≡ ε − c"; "n_T(h) = 1 + χ_{−T}(h)".
- a71. Der_int, O, D, f_C, P^k. L456, L461, L465: "Der_int(M)(h) is the least copy c of M with 30c − 1 > h². O is the original machine and D the derived machine."; "f_C(h) = min{c ∈ C : 30c − 1 > h²}"; "P^k = (J^k)*O".
- a72. Total blame assignment. L491: "a map sending each copy of the range to a gear that strikes it and acts on it."
- a73. U and T. L493, L499: "U be the untruncated machine: the same gears and classes, with acting dropped."; "T, 'a composite has a prime factor at or below its square root'".
- a74. Variant machines. L503: "base 210 (M210), base 2310 (M2310) and a skewed base (SKEW)."
- a75. g\*. L197: "g* = X(13) − 107,292".
- a76. G_i, ALL-KILLED. L746: "(g_i, G_i] is the interval in which E12's restatement of the hand-off equivalence places the next revealed gear after g_i"; "ALL-KILLED(W) is the record's term ... its defining text is not on disk."
- a77. D_sq. L735: "D_sq is the covered-run length in the table of derived D10."

Terms the map flags as undefined in its sources: "binding machine" (L180), "tightest ratio" (L181), "maximum ratio" (L194), S_{≤N} (L116), G_i in closed form (L746).

### b. EXACT LAWS

Section 1:

- b1. L50: "LEAN `range_implies_unbounded`: if `RangeStatement q` holds at every prime q ≥ 7, then for every N there is a prime p > N with p + 2 prime."
- b2. L52: "LEAN `small_cases`: the range statement holds at every q in [7, 23]. The witness is p = 29".
- b3. L57-59: "Fixed cut, PROVED [c.xxvi]: 'for every q, some copy of the range is struck by no gear of [7, √(q#)]' is exactly the window statement at the cut X = isqrt(q#)." Enumerated at q = 13, 17, 19 "(149, 1507 and 18991 survivors): zero non-twins, zero below the floor, zero twins above the floor missed."
- b4. L60-63: One period: "Survivor class 0 has no copy in the range. Each of the ∏(g − 2) − 1 nonzero survivor classes has exactly one copy in the range. Checked exactly at q = 7..23".
- b5. L64: MEASURED: first twin copy above q is copy 1 for q ≤ 23, copy 2 for 29..53, copy 5 for 59..89; "For every prime q in [7, 3000] it lies below q², inside the window."

Section 2:

- b6. L74-76: "Service interval, PROVED [derived C2]: a copy with legs (p, p + 2) serves exactly the primes q in [σ(p + 2), p)."; LEAN `twin_serves`, `serves_interval_of_le`.
- b7. L81: "RANGE ⇔ chain(T), PROVED [derived C2]."
- b8. L82: "Upward-closed, PROVED [derived C3]: a set containing a chain is a chain."
- b9. L83-89: "Region form, PROVED [derived C6]": regions tile every j ≥ 2 except case-1 heads; "Every revealed j ≥ 2 lies in the region of its top acting gear"; "chain(revealed copies in regions) ⇔ RANGE."
- b10. L94: Cases, LEAN `sq_mod30_cases`.
- b11. L100-103: "Hand-off equivalence, PROVED [two-paths A1.14]"; "This target implies RANGE and infinitely many revealed c_g."
- b12. L104-109: "One hand-off, four forms, PROVED [derived C1]": "g'² + B' ≤ P ⇔ g'² ≤ P − 41 ⇔ J_{g'} < P/30 ⇔ σ(g'² + B') ≤ g² + A_g."; "X(7) = 43,849,291,330"; "X is non-decreasing along the gears."; "X increases strictly from g to the next gear iff a prime lies in (g² + A, g'² + A']. This is PROVED when g is revealed, and MEASURED for g'² + A' ≤ 3·10⁸."; "chain(G) ⇔ G meets (g, X(g)] for every g in G".
- b13. L110-113: "Slack step, PROVED": "Δ_0 = ln(59#/151) = 43.9908"; "If g_{i+2} ≤ p_{i+1} (a strong hand-off), then Δ_{i+1} > Δ_i."
- b14. L114-119: "Forward arrows, PROVED ... Only these directions are proved": "chain(S_1) = chain(G) ⇒ chain(S_{≤N}) and chain(S_stretch) ⇒ chain(revealed copies in regions) ⇔ RANGE."; "chain(S_1) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE."; "The gears acting on c_m are exactly the primes 7..m, for every m ≥ 0 except m = 6 and m = 10 (PROVED)."
- b15. L132: Domination criterion, PROVED; "Checked on 21,918 pairs with 0 mismatches."
- b16. L133-137: Direction lemma, PROVED; MEASURED failures at regions 709, 3109, 14929.
- b17. L138-139: Non-dominated set, PROVED: "RANGE ⟺ chain(S_1 ∪ N)."
- b18. L140-142: Two-copy cover law, PROVED.
- b19. L143-146: Crossing form, "PROVED for sets of primes ≥ 29"; crossing pairs for r = 7..43.
- b20. L147-163: "RANGE forces the S_1 hand-off at every anchor that is not live, PROVED." Anchor table r = 7..43.
- b21. L164-166: Converse-failure form, PROVED.
- b22. L167-169: Witnesses at a live anchor, PARTIAL.
- b23. L173-197: Measured coverage: revealed copies in the range at q = 7..23 (4, 19, 152, 1517, 19017, 298408); witnesses by q; "For j ≤ 10⁷: |T| = 388,397, and chain(T) holds"; chains T − S_1, T − stretch, T − SQ, T − (S_1 ∪ stretch ∪ SQ) hold for j ≤ 10⁷ (L182-184); "All 327 hand-offs below 200,000 hold"; "Gear 198437 alone serves every prime q in [31, 39,377,242,978]"; below 10⁷ "6,548 revealed gears and 6,547 hand-offs; all hold and all are strong. Maximum gap 14,160"; near X(7) and X(13).

Section 3.1, a single gear on copies:

- b24. L205: Strike class, LEAN.
- b25. L206-208: "Squaring law, PROVED [c.xxvi]: g strikes j iff j² ≡ a_g² (mod g). 0 failures for gears 7..5000, every residue."
- b26. L209-213: Leg rule, LEAN (`copy_pair_iff`); consequences "two consecutive copies share a striker only if it is 7, and copies two apart only if it is 29 or 31. No single gear covers a stretch of length 3 or more."
- b27. L214: "Acting is cofactor order, PROVED ...: g² ≤ 30j + 1 iff the cofactor h ≥ g. 42,529 strike incidences with 0 failures."
- b28. L215: "Revealed means both legs prime, PROVED".
- b29. L216: Shadowing, PROVED.
- b30. L217-220: First-strike law, PROVED; "Every gear strikes below its own square except 7 and 11."
- b31. L221: "Below-square strike count, Stands [shelves A4]: ... 2⌊g/30⌋ + c(r) ... Checked for all gears ≤ 2000."
- b32. L222-225: Cofactors, PROVED.
- b33. L226: Separation, PROVED: "15·t_g = k·g + 1 ... (p − 1)/15 ≤ σ_p ≤ (7p + 1)/15."
- b34. L227: Fibre value is a square, PROVED.
- b35. L228: Symmetry closure, PROVED.
- b36. L229: Existence, LEAN.

Section 3.2, pairs of gears:

- b37. L234-237: Joint strikes, PROVED (F1, F2).
- b38. L238: Least split copy (F3): "both gears act iff c > d ... c is constant on each class of p mod 15d (checked for p < 6000)." No status word.
- b39. L239-243: Twins as gear pairs (F4, F5): "Twins occur only for p ≡ 11, 17, 29 (mod 30)."; separations; "0 mismatches over 2158 twin, 2135 cousin (including (7, 11)) and 4294 sexy pairs, p in 7..199999."
- b40. L244-246: Type-C twins (F7). No status word.
- b41. L247-249: Partner strikes (F8): rule, then MEASURED over d ≤ 20, d < p, p ≤ 20000.
- b42. L250: "Twin strikers, stands [derived A6, E9] ... Checked on all twin gears ≤ 10⁶."
- b43. L253-255: Kill rule, PROVED; K\*(d) table for d = 2..30.
- b44. L256-258: Distance law, PROVED: "(d + 1)² ≥ 2g − 29 in case 1, and (d + 1)² ≥ 2g − 9 in case 19."
- b45. L259-262: Dormancy, PROVED; MEASURED "among consecutive gears up to 10⁷ (664575 pairs, maximum gap 154) this happens exactly twice".
- b46. L263: "Complete kill lists, MEASURED ...: r ≤ 12, g ≤ 10⁸ ... The largest killed g is 4517."
- b47. L264-268: "Not killed by near neighbours, PROVED ...: every range (every q ≥ 7) holds a c_g that is not killed by its r nearest lower gears, for r ≤ 12."; "q ≥ 10¹⁵: imports Rosser–Schoenfeld, with a pigeonhole on prime counts."; "The copy is not claimed revealed."
- b48. L269-272: Sharing law, PROVED; H(w) values.
- b49. L273: "Killed runs, PROVED (imports Shiu)".

Section 3.3, the missed copy:

- b50. L277-281: Location, "LEAN and PROVED".
- b51. L284-287: Strike criterion, PROVED: "Row h < g strikes c_g iff g² ≡ −A or −B (mod h)."; "Checked for gears 7..30000: 10029 strike pairs with 0 mismatches."
- b52. L288: Class counts, PROVED.
- b53. L289-293: Reach by reciprocity, PROVED.
- b54. L294-298: Inert rows: "Rows inert in both cases are exactly 12 classes mod 840".
- b55. L299: Free classes, PROVED.
- b56. L300: Revealed counts, MEASURED: 233 case-1 and 95 case-19 gears in 7..199999.
- b57. L301-303: "Fixed-H density, PROVED (imports CRT and Dirichlet)"; "Summed predictions 298.94 and 125.08, against raw survivors 233 and 95."
- b58. L304: Range membership, PROVED.
- b59. L307: Strike law above the square, PROVED.
- b60. L308-310: Silent run p1, PROVED.
- b61. L311-319: The n-th missed copy: reach states; "All four states occur for every h ≥ 7. No gear is inert on every copy."; Pell families; MEASURED inert runs; counts for n = 1, 2, 3 with "The single mismatch is at g = 17".
- b62. L323-326: Escape class counts, PROVED.
- b63. L327: "Non-empty, PROVED (imports Dirichlet)".
- b64. L328: "Struck in every class, PROVED (imports Dirichlet)".
- b65. L329: Level-13 measurement: 1952 escape classes; 1821 / 121 / 10.
- b66. L330: "Escape characterisation of G, PROVED".
- b67. L333: "D_h ∩ E_h = ∅ (PROVED)."
- b68. L335-337: Cutoff criterion, PROVED (B2); closed formula for λ; exceptions.
- b69. L338-342: "λ(g) > 2g/3 for every gear g ≥ 41, PROVED (B5(d))"; "imports BMOR 2018 for g ≥ 1.2·10¹⁰."
- b70. L343: Capped set, PROVED.
- b71. L344-347: Entering law, PROVED (B7); "Up to 10⁷ there are 42 such kills by row λ(g): 39 with κ = 2, and 3 with κ = 4".
- b72. L348: "Escape classes with revealed gears, MEASURED (B9)".
- b73. L352-360: Doomed classes: T1, D1, D2, D3, D4 (imports Dirichlet), R all PROVED; MEASURED level 11, 13, 17; "Shape model, PARTIAL (D6)".

Section 3.4, shelves and silence:

- b74. L364-368: Shelves tile, PROVED.
- b75. L369-374: Own-shelf silence, PROVED; "Checked to gear 300000. Below 30000: 3242 gears, 576 silent."
- b76. L375: Deferral law, PROVED.
- b77. L376: Silent runs, PROVED: "length at most 2".
- b78. L377: Twins at the gear. No status word.
- b79. L378: Shelf and machine. No status word.
- b80. L379-380: Region law, PROVED.
- b81. L381: Position lemma, PROVED.
- b82. L387-391: Protected-stretch formulas, PROVED: "l ≥ 3 for every g ≥ 31"; "For g ≥ 31, l(g) ≥ (g − 14)/15".
- b83. L392-397: Field and comb, PROVED.
- b84. L398-400: Covered stretches: "A stretch is covered iff it is comb-covered iff it contains no twin copy."; MEASURED list.
- b85. L401-403: "No fixed-depth certificate, PROVED (imports CRT and Shiu)".

Section 3.5, survivor classes:

- b86. L407-411: Survivor set, PROVED.
- b87. L412: "Gears above q refine and never delete a class, PROVED".
- b88. L413: "Machine-gears-only theorem, PROVED ...: some copy of the range is struck by no gear ≤ q."
- b89. L415: Supply law, PROVED.
- b90. L416: Unit twist, PROVED.
- b91. L417-418: Offsets are translates, PROVED.
- b92. L419: Translation with acting built in (checked for laps < 20000). No status word.
- b93. L422: Exact downward transfer, PROVED.
- b94. L423: Source legs: "Both source legs act at r for every exposure with j ≥ 12. MEASURED: for all 187,237 exposures with 4 ≤ j < 2·10⁶, neither source leg strikes r."
- b95. L424: Transfer cost floor, PROVED.
- b96. L425-430: Forced pairs, PROVED.
- b97. L431: Orbit sizes, PROVED.
- b98. L432: "Orbit statement V1, MEASURED ... exact for q in [7, 61]. For q = 67..113 the witnesses are BPSW-probable."

Section 3.6:

- b99. L441-450: Derived machine laws, PROVED (A1, A2, A7, A4, A3, A8, A9, A10, A13).
- b100. L451-453: "Stands [derived A11, A14, N6]".
- b101. L457-475: Derivation operator: Idempotence, Fixed points, Tower, Fixed columns, Class counts, Acting stays diagonal, Persistence, Reach, Chain down the tower, Range as a power, each PROVED.

Sections 3.7, 3.8, 4:

- b102. L479-482: LEAN locator theorems.
- b103. L483-485: "Consequence, PROVED [c.xxvi]: a class silent against [7, X] has N divisible by X#/30. So N exceeds X'²/30, and the class holds at most one member in the certified band."; "0 escapes in 920 tested triples."
- b104. L486: "Inequality [c.xxvi]: X# > nextprime(X)² for every prime X ≥ 7, verified to X = 4000." No status word.
- b105. L492-496: Barrier, PROVED.
- b106. L497-499: Two-clause condition.
- b107. L500-503: What T implies, PROVED.
- b108. L504: Missed-copy form, PROVED.
- b109. L505: Doom form, PROVED.
- b110. L511-571: Kernel table, seven modules, with the status lines L512-517 and reviewer notes L568-571.

### c. UNEXPLAINED REGULARITIES

- c1. L64: "For every prime q in [7, 3000] it lies below q², inside the window."
- c2. L108: X strict increase "MEASURED for g'² + A' ≤ 3·10⁸" (open at L712).
- c3. L137: bracket failures at 17#, 19#, 23#; "none at 11# or 13#."
- c4. L146: "t_r is a missed copy only at r = 7, and t_r⁺ ≠ m_r⁺ for every r = 7..43."
- c5. L163, L707: "tail(7) is empty, and tail(r) is non-empty for r = 11..43"; "at every r = 11..61".
- c6. L180: "among the binding machines below 200 the witness is a missed copy only at q = 59 and q = 149."
- c7. L181-184: for j ≤ 10⁷ chain(T) holds, and so do chain(T − S_1), chain(T − stretch copies), chain(T − SQ), chain(T − (S_1 ∪ stretch ∪ SQ)).
- c8. L186: "No c_g is revealed for g in 17..73".
- c9. L188-190: all 327 hand-offs below 200,000 hold; "Gear 198437 alone serves every prime q in [31, 39,377,242,978]."
- c10. L192-193: below 10⁷ all 6,547 hand-offs "hold and all are strong. Maximum gap 14,160".
- c11. L196-197: "The largest revealed gear ≤ X(7) is 43,849,288,261 = X(7) − 3069"; "No revealed gear lies in (g*, X(13)]".
- c12. L219: "Over the first 2000 gears (7..17417), k0 = 1, 7, 11, 13 occur 488, 507, 497, 508 times."
- c13. L238, L747: "c is constant on each class of p mod 15d (checked for p < 6000)"; open item "Why the least-c table is constant on p mod 15d".
- c14. L247-249: partner strikes over d ≤ 20, p ≤ 20000: "p strikes c_q exactly for (13,17), (17,19), (23,31), (29,41), (67,83); q strikes c_p exactly for (17,23), (19,23), (31,43), (41,59), (83,103)."
- c15. L250: twin strikers "Checked on all twin gears ≤ 10⁶" (status "stands").
- c16. L255: "The members of K(d) outside K*(d) for d ≤ 30 all have 3 | h + d."
- c17. L258: "F30 up to 10⁶: 17→19, 353→379, 65537→65899, 76847→77239, 282767→283519, 679793→680959."
- c18. L262: next-gear strikes among consecutive gears up to 10⁷ happen "exactly twice: 13 strikes c_17 ..., and 17 strikes c_19".
- c19. L263: kill lists r ≤ 12, g ≤ 10⁸: "The largest killed g is 4517."
- c20. L302-303, L724: products 0.026292 and 0.010835; "Summed predictions 298.94 and 125.08, against raw survivors 233 and 95."; "The raw/product ratios at 200000 are 1.283 and 1.317."
- c21. L316: "Pairs (g, h) with h inert on the whole silent run of c_g are exactly (11,7), (29,7) and (29,19), all in case 1."
- c22. L317: "the longest inert runs for h ≤ 200000 are 8 in case 1 (at 14951 and 53231) and 13 in case 19 (at 38639)."
- c23. L329: level-13: "In 1821 of them the class's first gear has its c_g struck. 121 classes have one revealed gear before the first struck gear, and 10 have two."
- c24. L347, L723: κ = 4 kills up to 10⁷ are only 23→31, 67→83, 199→227; "39 with κ = 2".
- c25. L348, L359: every escape class at levels 7..19 holds a revealed gear ("largest witness is 42,561,936,551"); level 11, 13, 17 largest least witnesses.
- c26. L360: shape-only model "strikes every gear in 13..2·10⁶ before its cap."
- c27. L367: "Among gears whose next gear is ≤ 2·10⁶, the only shelves of size ≤ 2 are those of 7, 11 and 17".
- c28. L374, L376: "Below 30000: 3242 gears, 576 silent."; silent runs of length 2: "282 below 300000."
- c29. L390: "l = 3 first at g = 59 (all gears 7..10⁷)."
- c30. L399-400: "the fully covered stretches among gears 7..99,999,989 are exactly those of 17, 29, 37, 41 and 149 ... The only consecutive covered pair is {37, 41}."; "Protected regions with no revealed copy up to g = 10⁶: 17, 29, 41".
- c31. L414: "all 495 classes of machine 13 hold a revealed copy with j < 10⁶. The latest first revealed copy is copy 35583, in class 548."
- c32. L422: "For n ≤ 5·10⁶ the targets reach at most copy 27."
- c33. L423: "for all 187,237 exposures with 4 ≤ j < 2·10⁶, neither source leg strikes r."
- c34. L432: V1 "exact for q in [7, 61]".
- c35. L444: "Composite columns can be revealed: 221, 451, 781, … (case 1) and 427, 517, 1477, … (case 19)."
- c36. L450: one acting striker on three consecutive same-case missed copies: "First instances: 11 on 59, 61, 71 (case 1) and 7 on 17, 23, 37 (case 19)".
- c37. L485-486: "0 escapes in 920 tested triples."; "X# > nextprime(X)² for every prime X ≥ 7, verified to X = 4000."
- c38. L745: "21841 (D = 16) and 128521 (D = 26) are not realized below 10⁶."
- c39. L764: "A closed bound on k* (the measured maximum is 9)."
- c40. L753: "S_3 has no gear member with y ≤ 2·10⁵ (BPSW)."
- c41. L173: "Machines q = 29..53 hold copy 2 = (59, 61)".
- c42. L319: counts for n = 1, 2, 3 (congruence / both legs prime) agree except "327/326 ... g = 17, legs (359, 361), 361 = 19²."

### d. OWNER'S WORDS

No sentence of the owner is quoted verbatim in this file. Three places name the owner or the brief:

- d1. L5: "Under the owner's rule of 2026-09-26, only statements holding for every machine size count; the ledger sorts every statement of the range line into general-in-Lean (21 kernel modules), general on paper, claimed but not proved, refuted as general, and instance data." Followed through: the map points to `range_generality_ledger.md` for "Current status of every statement"; the ledger sections read in this lane (Document 1) carry that sorting.
- d2. L584: "Withdrawn [c.xxv, c.xxvi]: the tier framing of c.xxv, which split the range into tiers, each a window statement for a larger machine. The owner withdrew it on 2026-09-23. c.xxvi proves the split is an exact covering identity." What happened: the framing sits in a Withdrawn note, not in the refuted table.
- d3. L582: "'Gear g strikes no copy j with 30j + 1 < g²' (the brief listed it as proved)". What happened: refuted, "Gear 13 strikes copy 3 (91 = 7·13 < 169). 1043 counterexamples among gears < 500 with j < 3000."
- d4. L783: "c.xxv: the drift correction. Nodes c.xvii to c.xxiv are window work, not range work, and stand as window results." (Not attributed to a person in this file.)
- d5. L569-570: "No single theorem assembles the missed-copy law, and none was requested."; "`serves_interval` carries three unused hypotheses to match the requested wording".

### e. CLOSINGS

Section 5 (L575-692), "Refuted statements, with their instances". Class (i), refuting instance in the repo's own data, unless marked otherwise.

Nodes c.xxv to c.xxvii:

- e1. L582: "Gear g strikes no copy j with 30j + 1 < g²". Instance: "Gear 13 strikes copy 3 (91 = 7·13 < 169)."

Node c.xxviii (L590-609):

- e2. L590: case-1 inert rule written purely with characters. "False at h = 7: 7 divides 28, so gear 7 is inert in case 1."
- e3. L591: n = 3, 0 mismatches. "g = 17, legs (359, 361), 361 = 19²."
- e4. L592: protection bound in both cases. "Fails in case 19. g = 13: copy 9, legs (269, 271), is protected (17² = 289), but the bound excludes M = 3. Also g = 43 and g = 47."
- e5. L593: silence propagates to the next gear. "g = 17 is silent; gear 19 strikes leg 361 at copy 12, on its own shelf."
- e6. L594: "Gears above p_i never strike shelf copies". "Gear 13 strikes copy 3, which lies in shelf(7) = [2, 4). The strike does not act."
- e7. L595: every shelf contains a revealed copy. "Shelf 17 = {10, 11} and shelf 29 = {28, 29, 30, 31} have none."
- e8. L596: mirror argument using only "shelf ⊂ (0, P)". "Shelf 7 has top/P = 4/7. It needs the P/2 bound."
- e9. L598: separation with t_g itself giving the four slopes. "With t_g, k = 14, 2, 4, 8, 7, 11, 13, 1. The four slopes need min(t_g, g − t_g)."
- e10. L600: d1/d2 value set without 2 and 8. "d2 = 8 for class 11 and d2 = 2 for class 29."
- e11. L601: first-strike exception set follows from T. "M210 has 13 exceptions: 11, 13, …, 79."
- e12. L602: spoke set, k0 ≤ 13, mirror, c_g location and silence constants follow from T. "M210, M2310, SKEW (section 3.8)."
- e13. L607: isqrt(H) = g + off/2 − 1 for every silent gear. "Fails at g = 23 (off = 20). The deferral conclusion is unaffected."
- e14. L609: least-c constancy on p mod 30. "Fails. Constancy is on p mod 15d." (No numeric instance in the row.)

Node c.xxix (L615-646):

- e15. L615: each survivor class has exactly one copy in the range. "Class 0 has no copy in the range (q = 7..19)."
- e16. L616: R11(c) as originally stated. "7 is the only gear ≡ 7 mod 35 (and mod 210) up to 10⁶. For M = 5, 35, 55, every unit class incompatible with case 19 holds 0 case-19 gears".
- e17. L617: R12 total cover. "Not at any q = 7..31 (uncovered 3, 3, 6, 10, 19, 62, 168, 585). At q = 7 the uncovered gears are 7, 11, 13."
- e18. L618: dormancy with non-strict "within". "Both boundaries are attained: (31, 61) with ρ² = h − B, and (17, 19) with ρ² = 2h − B'."
- e19. L619: the general clause, with reason "2K_n < 30g". "Fails at every copy g strikes: 330 failures for g < 1000. g = 11, n = 3: 209 = 11·19. g = 7, n = 2: 91 = 7·13."
- e20. L620: "Divisor gears are always inert". "Case 1, n = 3, h = 11: 11 | K_3 = 44 closes leg A, but −90 ≡ 9 mod 11 is a square. 45 such gears for n ≤ 30, h < 200."
- e21. L621: recurrence of the inert set gains exactly the divisor gears. "n = 3249: 59 | r but 59 stays B-only. n = 10923025: 11 goes to B-only. n = 177: 7 goes to A-only."
- e22. L622: Stretch (1) "exactly". "g = 13, copy 10: legs 299 = 13·23 and 301 = 7·43. Gear 17 strikes neither, and 19² > 301."
- e23. L623: Stretch (iv). "Off by (14/h) or (2/h). First failures at h = 17 and h = 11."
- e24. L624: every head stretch holds a revealed copy. "g = 37, copies 46..52: 1379 = 7·197, 1411 = 17·83, 1441 = 11·131, 1469 = 13·113, 1501 = 19·79, 1529 = 11·139, 1561 = 7·223. Also g = 17, 29, 41, 149."
- e25. L625: R6 header sharp on all six families. "13→17 has d² = 16 while 2h − 30 = −4. 11→29 has κ = 32."
- e26. L626: R5 minimum attained only at 17→19. "Attained at all six F30 kills."
- e27. L627: the R8(c) argument at q = 10¹⁵. "Reaches only r ≤ 888,539 (913,612 with the full form)."
- e28. L628: K(d) without the mod-5 case filter. "Would wrongly add 7 to K(4), {11, 23} to K(6) and 113 to K(14)."
- e29. L629: S1, least translate of an exposure is revealed. "(6,2) → 607: 18209 = 131·139. (10,2) → 13624: 408721 has spf 113. Failure counts at q = 13..47: 3, 5, 7, 11, 13, 18, 24, 27, 36, 44."
- e30. L630: S2, the class has a revealed copy in the range. "q = 13, (6,2): the only class copy, 607, is struck. q = 41, (47,3): M = 247357937827, and all 41 class copies are struck."
- e31. L631: S3, the full orbit has a revealed copy. "q = 17, lap 14, offset 2: the only orbit copy is 7622. q = 29, lap 35, offset 2: 12 orbit copies, all struck. Both sources lie above the window."
- e32. L632: S4, exact transfer into the range. "False for q ≥ 29. (2,2), n = 12: 144 − 100 = 44 ≡ 2 mod 7. 87 sources in laps 2..399 have none."
- e33. L633: "Exposure never passes upward". "Upward pairs (2,5), (3,5), (3,10), (3,25), (32,45)."
- e34. L634: (6) literal count N/M at laps 0 and 1. "One short: q = 7, lap 1 gives 7 against 6."
- e35. L635: (3) side clause at lap 1. "The least copy, 0, lies below the source."
- e36. L636: Rungs (4) as a necessary condition. "42 → 60: A(42) = {}, A(60) = {7}. 16 instances."
- e37. L637: Rungs (5b) half-lap bound. "Fails at 22 of 54 pairs, e.g. 378 → −1939560 (64664 laps against 64664.1)."
- e38. L638: Rungs (6a) about realised shelves. "At y = 13, shelves 29 and 31 give no translate shorter than the range for q = 19 or 23."
- e39. L640: Rungs (7b) counting lower-set squares. "Lap 0 at y = 5: 1 vs 2 (gears ≥ 5) and 2 vs 4 (all primes)."
- e40. L642: Rungs (12), offset 18 shares the acting set. "Lap 1: (47, 49) faces 7. This happens in 243 laps."
- e41. L643: stabiliser "only u = 1 keeps height". "q = 11: u = 34 keeps 14 and 35; u = 43 keeps 22 and 44."
- e42. L644: stabiliser (9), ties never carry exposure upward. "3→2 (91 = 7·13), 3→5 (616 = 8·77), 32→9 (1001)."
- e43. L645: stabiliser (11), pairwise. "q = 11: 41→8 (u = 34), 27→6 (u = 43), 43→34 (u = −1), each with gear 13 eligible but untied and all four legs prime."
- e44. L646: stabiliser (12), uniform status for non-forced lower images. "44 → 33: 989 = 23·43, with 23 untied. q = 23: 4576236 → 28, target (839, 841 = 29²)."

Node c.xxx (L652-673):

- e45. L652: 30ΔJ = v² − u² across cases. "h = 37, u = 3 (case 1), v = 5 (case 19): 30ΔJ ≡ 35 but v² − u² = 16. It fails on all 3200 cross-case ordered pairs."
- e46. L653: gear-level sentence of (6). "(17, 103), D = 86: 13 | 299 and 13 | 10621."
- e47. L654: original clauses of (15). "The product clause fails on the lattice at (7,1) pairs, e.g. (7,13) has 2 joint classes. The split clause gives 2 where the count is 0."
- e48. L655: N(D) with e_h read as the lattice count. "(7,1), D = 0: N = 1, formula 2."
- e49. L657: (10) conclusion, λ(g) > q. "q = 13: c_7 = (59, 61) has λ = 0, c_11 = (149, 151) has λ = 0, c_13 = (179, 181) has λ = 7."
- e50. L658: (10) core, reduction to the capped strip. "Cap(13) = {17, 23}, neither revealed (299 = 13·23, 301 = 7·43, 539 = 7²·11). It fails at 50,139 of the 148,930 prime levels in [7, 2·10⁶]."
- e51. L659: original (5)(f) class identity. "At q = 7, case 19: Pull has 12 classes, Esc has 8."
- e52. L660: H5 literal at n = 1. "1 is a case-1 residue and c_1 = copy 1 is revealed, but 1 is not a gear."
- e53. L661: heredity of chain. "{c_7} ∪ {c_g : g ≥ 43,849,311,221} leaves machine 59 unserved."
- e54. L662: H7 with family bound m ≥ 16. "chain(SQ) fails at q = 7: the smallest upper leg is 271 > 210."
- e55. L663: H8(i) "first time at q = 179". "Fails at q = 7, where the witness is copy 1."
- e56. L664: H8(ii). "q = 7 is left unserved."
- e57. L665: "At most two teeth per stretch unless 7, 29, 31". "g = 43: striker 11 takes cells 1, 9, 12 (legs 1859, 2101, 2189)."
- e58. L667: literal (6), K(d) ∩ K(d + D) ⊆ S(D). "(d, D) = (14, 2): 7 ∈ K(14) and 7 ∈ K(16), but 7 ∉ S(2)."
- e59. L668: literal summary piece 5. "11 and 151 with D = 140, p = 7. Without p ≥ 7: g = 3, D = 6 (39 = 3·13, 93 = 3·31)."
- e60. L669: proof step "a composite leg is < (g + 1)²". "False at g = 11 (151 > 144)."
- e61. L670: row-by-row escape-class reading of the (8) residue sentence. "Fails on the revealed gears ≤ H(w), e.g. {7, 11} at w = 4."
- e62. L672: V2. "q = 19, n = 33 (exposure (6,3), legs 197, 199). The machine orbit of 33/5 mod 323,323 = M_19 has 16 copies, all in the range, none revealed. For example, 108130 has legs 3243899 = 199·16301 and 3243901 = 37·73·1201."
- e63. L673: (7)(ii) literal, k counted over gears ≥ 5. "Off by a factor of 2. (2,2): legs 71, 73, X = 7, F = {1, 6}; the literal formula gives 4."

Node c.xxxi (L681-690):

- e64. L681: reveal status at position ≥ 2 determines c_g or c_{g'}. "All four combinations occur (j ≤ 10⁷): copy 14 (no, no), copy 184 (no, yes), copy 8 (yes, no), copy 267 (yes, yes)."
- e65. L682: service-preserving map. "Copy 8 = (239, 241) serves [11, 239). No revealed missed copy lies in [239, 2308]."
- e66. L683: the witnesses are tail copies. "At q = m_11 = 179, the missed copy c_79 = (6269, 6271) is a witness."
- e67. L685: W, last clause. "Case 19: 13 mod 2310 → 4633 → 64693 → 1085713 → 10785403 → 233878273 → …; 13 is in Cap(11)."
- e68. L687: level-2 pair rule, ungated form. "h = 7, κ' = (1, 1), D = 2: the raw count is 0, the form gives 2."
- e69. L688: level-2 pair rule, indicator form. "h = 53, κ' 1 then 19, D = 3 and D = 50: ν = 2 and the raw count is 2, while an indicator term is at most 1."
- e70. L689: one seed-period-1 list for both branches. "h = 23, branch 19, seed 6, with J_29(6) ≡ 6 (mod 23)."
- e71. L690: log(top column)/log(period) = 2^(−k) at finite q. "At q = 101 the ratios are 0.5000, 0.2612, 0.1450 for k = 1, 2, 3."

Section 5 rows that are corrections of wording, counts or citations, with no refuting instance of a mathematical claim quoted:

- e72. L597: silence criterion printed as (off − 2δ)g ≤ δ². "A sign slip; it is the exact negation of the true criterion."
- e73. L599: cofactor window. "The correct form is [g²/f, g'²/f)."
- e74. L603: SKEW "no gear ≥ 11 is mirror-symmetric". "Too weak. No gear ≥ 7 is, since symmetry needs g | 2 or g | 10."
- e75. L604: M210 "seven offsets". "Six offsets, one per value of g² mod 210, plus a deviation at gear 11."
- e76. L605: "h_lo ≠ g ⇒ c_g missed". "The clause alone does not prove it."
- e77. L606: Type-C twins count. "Correct only as 'not both acting'. With 'neither acts' the count is 1."
- e78. L608: cousin pairs 2134. "The count is 2135, including (7, 11)."
- e79. L639: Rungs (6b) mean floor 0.2458. "The true minimum is 0.2286."
- e80. L641: Rungs (11), a fit at y ≥ 7. "There is none."
- e81. L656: (17). "Refuted by the incidences of A13 (text not on disk)."
- e82. L671: K(8) versus table A4.2. "K(8) = {19, 23}; the table has {23}. The table is K*."
- e83. L684: comb sign as first written. "Corrected and PROVED".
- e84. L675: "Also recorded in that record ...: B-(4) (the 360 struck pairs of B4), (5)(b) at g = 7, the (7) wording, and the (8) closing remark (struck as unproved)."
- e85. L692: scope note, the worker's "exactly at" list "covers h ≤ 3000 only. Under the level-2 per-leg rule, (26041, κ' = 1) also has a struck zero class."

Class (ii), proved impossible inside the repo, cited:

- e86. L581 (with L417-418): Path B of c.xxvi, three open offsets with different strike patterns to exploit. "The three open offsets carry one pattern in three positions: exact translates by −e·5⁻¹ mod M"; "Any map moving the known opening off offset 0 costs at least (M − 3)/5 laps." [c.xxvi]
- e87. L686 (with L505): "'Doom depends only on the acting bound' | Withdrawn (D5)."; "with the acting bound removed, every class is doomed and the tree is unchanged." [kernel 2.2 D5]
- e88. L483-484: congruence locators. "Every congruence locator certifies at most one copy, and only inside the window. The node applies this to the known-opening copies of R5.f.xxxv.b and to the centre construction." [c.xxvi; LEAN locator theorems]
- e89. L492-496: strike-relation rules. "So no combination of strike-relation rules can forbid a total blame assignment." [c.xxvii]
- e90. L504: missed-copy form of the barrier: "with all primes ≥ 7 as rows and no cutoff, every c_g is covered." [two-paths A1.12(i)]
- e91. L227: "No quadratic character gates which gears strike." [c.xxvii]
- e92. L228: affine symmetries: "None preserves acting, since 30j + 1 is injective." [c.xxvii]; L409: "There are no translations."; L447: "No stabiliser contains a translation (A8)."
- e93. L213: "No single gear covers a stretch of length 3 or more." [two-paths A3.3]
- e94. L429-430: "Forced pairs never go upward. A source with j² < M_q has no forced target." [two-paths B3.7, B3.8; derived F3-F7]
- e95. L168-169: "So the S_1 hand-off σ(m_r⁺ + 2) ≤ m_r is not one of RANGE's chain inequalities." [kernel 2.1]
- e96. L433: "V2, REFUTED (section 5)".

Class (iii), closed by a label or an outside name:

- e97. L666: "'Every K consecutive gears include one with a revealed cell among the first N' | False for every N and K (CRT + Shiu)." Also L401-403: "No fixed-depth certificate, PROVED (imports CRT and Shiu) ... No fixed finite striker set forces a revealed cell at fixed depth."
- e98. L357: "No finite-row certificate, PROVED (imports Dirichlet) (D4)".
- e99. L273: "Killed runs, PROVED (imports Shiu)".
- e100. L57: the fixed-cut form "is exactly the window statement at the cut X = isqrt(q#)."
- e101. L90: gear form: "The node records this as the range statement restated in gear terms."
- e102. L783: "Nodes c.xvii to c.xxiv are window work, not range work, and stand as window results."
- e103. L719: "The infinite shape model. It needs a Hall-type supply statement."
- e104. L717: "Is any escape class doomed? It reduces exactly to R. 'Infinitely many primes g² + A with g prime' is not proved."
- e105. L727: "Is the inert run length bounded? Only the O(√h) least-non-residue bound is proved."

Class (iv), closed as "a count": none is so labelled in this file. (The file sends status to the ledger, L5; L267 records that the near-neighbour result for q ≥ 10¹⁵ "imports Rosser–Schoenfeld, with a pigeonhole on prime counts".)

Class (v), dropped or withdrawn:

- e106. L584: tier framing of c.xxv: "The owner withdrew it on 2026-09-23. c.xxvi proves the split is an exact covering identity."
- e107. L770-775: "Runs not made" (five runs; see f).
- e108. L763: "The partner condition of B1.6 was never recomputed."
- e109. L268: near-neighbour result: "The copy is not claimed revealed."

### f. LOOSE ENDS

Section 6 (L696-775), "Not established (open questions)". Where a later document read in this lane takes an item up, the place is noted.

The range and the chain:

- f1. L699: "RANGE itself." (Ledger L1031: reduced to K; Document 5.)
- f2. L700: "(a) Is the missed-copy hand-off sequence infinite, with every hand-off ... holding (the R14 target)". (Ledger L1096: "R14, open".)
- f3. L701: "(b) Are there infinitely many gears g with c_g revealed".
- f4. L703: "The converse RANGE ⇒ chain(S_1). It is reduced to the S_1 hand-offs at live anchors".
- f5. L704: "Does RANGE exclude a finite S_1?"
- f6. L705: "No statement was found that produces a revealed missed copy in (r# − 2, m_r# − 2] from revealed tail or head copies."
- f7. L706: independence "rests on four instances, not on a residue-level theorem. The fixed-K version (via D8 and Shiu) was not attempted."
- f8. L707: "Empty tails beyond r = 61."
- f9. L708: "The base-30 converse at live anchors ... Refuted only at the level of rules that also hold in base 6".
- f10. L709: "Whether the limit of the derivation tower contains natural numbers other than 1 and 29 ..., and whether any column of the limit is revealed at every level".
- f11. L710: "The reverse arrows chain(regions) ⇒ chain(stretch) ⇒ chain(S_1), and chain(SQ) ⇒ chain(G)".
- f12. L711: "A property weaker than the hand-off that still implies it."
- f13. L712: "Strict increase of X at every consecutive gear pair." (Ledger 3.10, L1074-1081: partly proved, small-gap pairs missing.)
- f14. L713: "A primality certificate for g* and its 71-digit legs."
- f15. L714: "The lattice chain converse: do revealed composite columns shorten any hand-off?"

Missed copies, escape classes, doom:

- f16. L717: "Is any escape class doomed?"
- f17. L718: "'Non-integer paths meet windows only finitely often' is unresolved."
- f18. L719: the infinite shape model.
- f19. L720: "Whether tree shape plus window are consistent with doom at all heights, and whether doom depends on E_h at a fixed acting bound."
- f20. L721: "The leaf question beyond level 17".
- f21. L722: "Is Cap(q) ∩ Esc(q) = ∅ at infinitely many q?"
- f22. L723: "Are the κ = 4 entering kills finite? Only g = 31, 83 and 227 occur up to 10⁷."
- f23. L724: "Does the full-sieve survivor density equal ∏ w_h? Only the fixed-H statement is proved."
- f24. L725: "Closed forms, in L-values, for the two singular-series constants."
- f25. L726: "Survivor censuses of the n-th missed copy for n ≥ 4."
- f26. L727: "Is the inert run length bounded?"
- f27. L728: "The density law 2^(−r_L) was checked only for h ≤ 200000 and L ≤ 13." (Ledger L1006 repeats this.)
- f28. L729: "Gears above g acting on copies beyond the protected stretch are not analysed."
- f29. L730: "Whether every c_g in a range can be killed by some gear."

Shelves and stretches:

- f30. L733: "Are there finitely many empty head stretches, empty regions or fully covered stretches? Measured to g = 10⁶ and to 10⁸."
- f31. L734: "Full covering of three or more consecutive gears beyond 10⁸."
- f32. L735: "Is D_sq(primes < g) ≥ l(g) for all g > 31?"
- f33. L736: "A version of D8 with N growing with g, and the whole-stretch S-free variant named in the record."
- f34. L737: "The lengths of later g-silent runs inside the protected region when L > p1."
- f35. L738: "Enumerated-class checks of the shelf–survivor identity beyond machine 23." (Ledger L1355: still "only to machine 23".)

Pairs of gears and kills:

- f36. L741: "Are the equality families F10, F30, F12e, F28e, F12o, F28o infinite?"
- f37. L742: "Finiteness of the kill lists beyond 4·10¹⁸. The extension from 10⁸ rests on a published maximal-gap table that was not re-verified." (Ledger L1097, L1323.)
- f38. L743: "The near-neighbour result (3.2) for r > 12 when 149 ≤ q < 10¹⁵." (Ledger L997-1004 records the RS block law and a bounded-r form of R8, tagged [counting].)
- f39. L744: "Is K(d) empty for infinitely many d?"
- f40. L745: "Is each realizable member of S(D) realized infinitely often?" (Ledger L1102: still open.)
- f41. L746: "ALL-KILLED on the hand-off intervals (g_i, G_i]"; "its defining text is not on disk."
- f42. L747: "Why the least-c table is constant on p mod 15d; the sexy-pair split-copy count beyond p < 6000." (Ledger 3.8, L1070: "The constancy of c mod 15d is proved".)

Derived machine and operator:

- f43. L750: "Class counts at levels k ≥ 4."
- f44. L751: "The pair rule at level ≥ 3 as Q-polynomials. The coincidence primes 53, 631 and 883 are not characterised."
- f45. L752: "Persistence closed forms beyond seed periods 1 and 2."
- f46. L753: "The converse arrows chain(S_(k−1)) ⇒ chain(S_k)."
- f47. L754: "Der_int(P²): its class counts and pair rule."
- f48. L755: "The O-shaped range on D's own period, and its relation to RANGE."
- f49. L756: "Bridging strikers at distance D; the rational residues open under every striker (S-unit search not run); a derived lap-machine centre."

Offset columns:

- f50. L759: "V1 ...: measured exact to q = 61, not proved."
- f51. L760: "A structural reason for the q = 19 failure of V2 (the machine orbit mod M_q). Control of the untied gears in (X, sh(x)]. Fibre chains other than via the range statement."
- f52. L761: "S4-type existence for sources near n ≈ q#/6, and target-modulus transfer from above the range."
- f53. L762: "'No source leg strikes r' is a measurement only (j < 2·10⁶)."
- f54. L763: "The partner condition of B1.6 was never recomputed."
- f55. L764: "A closed bound on k* (the measured maximum is 9). Mean cost ≈ X#/4 is unproved."
- f56. L765: "A structural rule for when the gears in (q, sh(j')] divide t. The necessity of p⁴ < 30q# (two-paths B3.6)."

The barrier:

- f57. L768: "Which acting-based statement forbids a total blame assignment. The barrier shows any such statement must involve acting; none was produced."

Runs not made:

- f58. L771: "B9 at level 19 was not re-run, and level 23 (8,825,600 classes) was not run."
- f59. L772: "Exact G_31 (3.3·10¹⁰ columns) was not attempted."
- f60. L773: "D_sq at y = 31 was not computed."
- f61. L774: "The all-pairs forced enumeration for q ≥ 29 was not run."
- f62. L775: "The V1 witnesses for q ≥ 67 were not rerun; they are BPSW-probable."

Loose ends outside section 6:

- f63. L116: "The record uses S_{≤N} without defining it."
- f64. L180-181, L194: "It does not define 'binding machine'."; "tightest ratio" and "maximum ratio" given "without saying what quantity the ratio is."
- f65. L197: "g* itself is BPSW-probable only."
- f66. L221: below-square strike count has status "Stands", "Checked for all gears ≤ 2000." (Ledger L1058: proved, 2B.15.)
- f67. L238: least split copy rule carries no status word and a check for p < 6000 only. (Ledger rows 45-46, L1120-1121: "both act ⇔ c > d" refuted as general; 2B.16.)
- f68. L244: Type-C twins "below about q²". (Ledger 3.11, L1083: "The bound is stated imprecisely.")
- f69. L250: twin strikers "stands", checked ≤ 10⁶. (Ledger L1072: proved, 2B.17.)
- f70. L451-453: A11 and A14 "Stands"; A14 has only "an argument sketch". (Ledger 3.6-3.7, L1060-1068: still missing.)
- f71. L486: "X# > nextprime(X)² for every prime X ≥ 7, verified to X = 4000." (Ledger L1141, L1379: kernel 1.19 and the C6 wall checks.)
- f72. L656: (17) "text not on disk".

### g. CONSTRUCTION ARGUMENTS

- g1. L51: range ⇒ twins unbounded: "The proof picks a prime q ≥ N + 7. The pair it supplies lies above q, hence above N." Completed (LEAN); the hypothesis is RANGE (L571).
- g2. L56: "the window fixes the cut and the interval in advance. The range certifies copy j with the gears in [7, √(30j + 1)], a set that depends on j."
- g3. L57-58: fixed cut: "A copy surviving every gear up to X, with 30j + 1 ≤ q#, has its lower leg above X. So it is a twin above √(q#)." Stop: the form "is exactly the window statement at the cut X = isqrt(q#)."
- g4. L60-62: "the range is one period of the machine's own gears"; "Survivor class 0 has no copy in the range. Each of the ∏(g − 2) − 1 nonzero survivor classes has exactly one copy in the range."
- g5. L413: "Machine-gears-only theorem, PROVED: some copy of the range is struck by no gear ≤ q." Stop: the gears above q (L412: each "strikes exactly two of the g subclasses of every class").
- g6. L412: "Gears above q refine and never delete a class ...: each gear g > q ... removes (acts on) nothing below ⌈(g² − 1)/30⌉."
- g7. L215-216: "The least prime factor p of a composite leg has p² ≤ leg, so p acts."; "every strike that does not act is shadowed."
- g8. L207: "Survival against any gear set depends on j only through j² mod their product."
- g9. L213: "two consecutive copies share a striker only if it is 7, and copies two apart only if it is 29 or 31. No single gear covers a stretch of length 3 or more."
- g10. L227-228: "a_g² is a square mod g for every gear, so its Legendre symbol is +1. No quadratic character gates which gears strike."; symmetries: "None preserves acting, since 30j + 1 is injective."
- g11. L280: "No gear larger than g acts on c_g. The next gear has g'² > g² + 30".
- g12. L286: "The four targets are distinct mod every h ≥ 7. No h divides both legs of one copy."
- g13. L299: "The free count h − 1 − e1 − e19 is at least h − 9, and at least 2 at every gear."
- g14. L307: "So exactly g − 2 of every g consecutive copies above the square are missed."
- g15. L314: "All four states occur for every h ≥ 7. No gear is inert on every copy."
- g16. L325-327: "Passing row h refines each class (h − 1 − e_h)-to-1. No class is lost."; "Every row of the level acts on each such gear g > X, and none of them strikes it." Stop: L328 "every unit class mod M holds infinitely many gears whose c_g is struck by an acting row h < g"; L357 "doom has no finite-row certificate".
- g17. L335: "every striker of c_g is live. So c_g is revealed iff g mod 30·∏_{7≤h≤λ(g)} h lies in a level-λ(g) escape class."
- g18. L343: "Cap(P) ⊂ (P, max(37, 3P/2)] ... There is at most one capped gear per class mod 30·∏(7..P)."
- g19. L261: "For h to strike the missed copy of the next gear h' needs (h' − h)² ≥ 2h − B'."
- g20. L264-268: near neighbours: every range "holds a c_g that is not killed by its r nearest lower gears, for r ≤ 12." Exact stop: L268 "The copy is not claimed revealed."; L743 r > 12 open for 149 ≤ q < 10¹⁵.
- g21. L273: "gears ≡ 301 (mod 330) are case 1 with 11 | g² + 28. So there are arbitrarily long runs of consecutive gears whose missed copies are all killed."
- g22. L366-368: "Gear 5 acts there but strikes nothing, so copy 1 is revealed."; "The acting set on every copy of shelf(g) is exactly the primes in [7, g]."
- g23. L369: own-shelf silence "iff (g, g + off/2 − 1] contains a prime"; L376: "runs of consecutive silent gears have length at most 2."
- g24. L384: protected length: "No gear larger than g acts there."
- g25. L393-396: comb: "Three consecutive teeth span exactly h."; "Two strikers cover three consecutive cells only if 7 takes an adjacent pair or 29/31 take the end cells. Otherwise three distinct strikers are needed. No striker takes all three cells."
- g26. L398: "A stretch is covered iff it is comb-covered iff it contains no twin copy." Stop: L401-403 "No fixed finite striker set forces a revealed cell at fixed depth."
- g27. L415: supply law: dropping a prime p into the gears "multiplies the copies in one period by p and the surviving copies ... by exactly p − 2, since p rejoins as a gear and takes two classes."
- g28. L417-418: "the blocked sets, and the open sets, at the open offsets 0, 2 and 3 are exact translates of one another by −e·5⁻¹ mod M"; "Any map moving the known opening off offset 0 costs at least (M − 3)/5 laps."
- g29. L422: exact downward transfer: "Then j' is revealed and M(j') ≤ n² − 25j'²." Stop: "For n ≤ 5·10⁶ the targets reach at most copy 27."
- g30. L427-430: "On a forced pair, j revealed ⇒ j' revealed."; "Forced pairs never go upward. A source with j² < M_q has no forced target."
- g31. L444, L471: "h acts on column x iff h ≤ x, and h = x never strikes."; "Acting stays diagonal".
- g32. L483-484: locator: "a class silent against [7, X] has N divisible by X#/30. So N exceeds X'²/30, and the class holds at most one member in the certified band. Every congruence locator certifies at most one copy, and only inside the window."
- g33. L491-496: barrier: "If no copy of the range is revealed, such a map exists"; "Every rule in the round's proved list except acting is a statement about the strike relation alone. Each holds verbatim in U. U admits a total blame assignment: b(j) = the least prime factor of 30j − 1 ... So no combination of strike-relation rules can forbid a total blame assignment."
- g34. L497-499: two-clause condition: any property that forbids a total blame assignment "must: (a) fail in U, and hence mention acting essentially; and (b) not be a consequence of T". Exact stop: L768 "none was produced."
- g35. L501-503: "T implies: acting ⇔ h ≥ g; revealed ⇔ both legs prime; below-square strikes are redundant. T does not imply the spoke set {1, 7, 11, 13}, the first-strike exception set {7, 11}, the mirror, the location of c_g, or the constants of the silence criterion. Each is refuted by a variant machine in which T holds".
- g36. L504-505: "with all primes ≥ 7 as rows and no cutoff, every c_g is covered. The blame is b(g) = lpf(g² + A_g), which is never g and never below 7."; "with the acting bound removed, every class is doomed and the tree is unchanged."
- g37. L103, L112: "The first interval [7, 59) is served by g_0 = 7, since 61 ≤ 210."; "If g_{i+2} ≤ p_{i+1} (a strong hand-off), then Δ_{i+1} > Δ_i." Stop: L700 whether the hand-off sequence is infinite is open.
- g38. L142, L168-169: "The hand-off m_r⁺ + 2 ≤ m_r# already forces m_r > r."; the S_1 hand-off "is not one of RANGE's chain inequalities." Stop: L703-705.
- g39. L87-88: "The regions do not overlap. They tile every j ≥ 2 except the case-1 head copies. Every revealed j ≥ 2 lies in the region of its top acting gear."
- g40. L119: "The gears acting on c_m are exactly the primes 7..m, for every m ≥ 0 except m = 6 and m = 10".

---

## Document 5: research/proof/range_proof.md, lines 1-297 (of 822; the rest belongs to another lane)

Title (L1): "The range line: the proof chain from the machine to the twin prime conjecture". Date and node (L3): "2026-09-27. Tree node R5.f.xxxv.c.xxxix". Status line (L7): "Every lemma of Section 2 is proved. The keystone K of Section 3 is not proved (Section 4). The final theorem (Section 5) is therefore conditional: if K, then there are infinitely many twin primes." The range read holds: header and reading guide (L1-20), Section 1 definitions (L24-52), Section 2 Lemmas 1-28 (L56-118), Section 3 the keystone (L122-168), Section 4 from 4.0 to the end of 4.6 (L172-296). Sections 4.7 onward and Section 5 are outside the range.

### a. OBJECTS

- a1. Justification kinds. L13-18: "[kernel `name`]", "[Mathlib `name`]", "[argument]: an argument written out in full in this document", "[certificate]: a finite exact computation, stated with its method. A certificate is one step of a general proof, never a sample", "[paper: ledger item]", "[published: citation]".
- a2. Numbers. L28: "the primorial n# (Mathlib `primorial`) is the product of the primes at most n"; "isqrt(n) = `Nat.sqrt n`"; "minFac(n) = `Nat.minFac n`"; "nextprime(n) is the least prime above n; ... written q' when n = q".
- a3. Column. L30: "For n ≥ 1, column n is the pair (6n − 1, 6n + 1)."
- a4. Copy and legs. L32: "For j ≥ 1, copy j is the pair (30j − 1, 30j + 1); it is column 5j ... copy 0 (legs −1 and 1) is excluded. The copies are exactly the columns whose lower leg is 29 modulo 30."
- a5. Gear, machine, period. L34: "A gear is a prime g ≥ 7. The primes 2, 3, 5 lay out the copies and are not gears. Machine q (q ≥ 7) is the set of gears 7..q; q is the size of the machine and its top gear when q is prime. The period of machine q is q#."
- a6. M. L34: "Write M = M_q = q#/30 (kernel `mirrorM q`; also `gearProd q`, the product of the gears 7..q".
- a7. Range, range copy. L34: "The range of machine q is the set of copies j with q < 30j − 1 and 30j + 1 ≤ q#: the copies whose two legs both lie in the interval (q, q#]. In index form, for q ≥ 5 the range is {j : ⌊(q + 1)/30⌋ + 1 ≤ j ≤ M − 1}".
- a8. Strike. L36: "g strikes copy j when g divides (30j − 1)(30j + 1) [kernel `StrikesCopy g j`] ... j ≡ a_g or j ≡ −a_g (mod g), where a_g = 30⁻¹ mod g".
- a9. Acting. L38: "g acts on copy j when g² ≤ 30j + 1 [kernel `Acts g j`] ... an acting prime factor of a leg is the smaller factor."
- a10. Home copy. L38: "A home copy of g is a copy one of whose legs equals g ...; a home strike never acts".
- a11. Deletes. L38: "A prime g deletes copy j at machine q when g > q, g strikes j and g acts on j [kernel `Deleted q j`]."
- a12. Survivor. L40: "Copy j survives machine q, or is clear of the gears 7..q, when no prime p with 7 ≤ p ≤ q strikes j. The kernel has four names for this one predicate ... S_q is the set of survivors of machine q."
- a13. Revealed copy, twin copy. L42: "Copy j is revealed, or a twin copy, when both legs are prime".
- a14. P(j), blamed on. L42: "P(j) = minFac(900j² − 1), the least prime factor of the product of the legs"; "P(j)² ≤ 30j + 1, says that the least prime factor of a leg acts, and then j is blamed on P(j)".
- a15. Revealed range copy. L42: "a range copy that is a twin copy".
- a16. X and U_q. L44: "X = X_q = isqrt(q#) [kernel `cutSqrt q`]. U_q is the set of primes g with q < g ≤ X ...: the upper gears that can act on a range copy."
- a17. ρ and U⁻. L44: "ρ = q#/2 + 1 = 15M + 1 ... U⁻ is the set of primes g > q with g² ≤ ρ".
- a18. Cases and missed copy. L46: "Case 1 (g² ≡ 1): the offsets are (A_g, B_g) = (28, 30) and J_g = (g² + 29)/30. Case 19 (g² ≡ 19): (A_g, B_g) = (10, 12) and J_g = (g² + 11)/30 ... The missed copy c_g is copy J_g; its legs are g² + A_g and g² + B_g".
- a19. Kills, revealed gear. L46: "A prime h kills c_g when h divides a leg of c_g. g is a revealed gear when c_g is a twin copy."
- a20. Mirror pair. L48: "For q ≥ 5 and odd d < M, the mirror pair at d has low member lo = (M − d)/2 ... and high member hi = (M + d)/2 ... The mirror of copy x is M − x."
- a21. Survivor pair, doubly deleted. L48: "A survivor pair is a mirror pair both of whose members survive machine q; it is doubly deleted when both members are deleted."
- a22. Twin pair, twin node. L50: "A twin pair is (p, p + 2) with p and p + 2 prime; its lower leg is p. A twin node is the lower leg of a twin pair".
- a23. Successor node. L50: "its successor node s⁺ is the least node above s [kernel `NextNode s t ...`]; it is unique".
- a24. Rung. L50: "A rung of s is a node r with s < r and r + 2 ≤ s# [kernel `Rung s r`]."
- a25. Good. L50: "s is good when s⁺ exists and s⁺ + 2 ≤ s# [kernel `Good s := ∃ t, NextNode s t ∧ t + 2 ≤ primorial s`]."
- a26. Twin-node classes. L50: "every twin node s ≥ 7 has s mod 30 ∈ {11, 17, 29} ... The twin nodes in class 29 are exactly the lower legs of the twin copies; classes 11 and 17 are twin pairs that are not copies, for example 41, 71, 101, 107, 137".
- a27. RangeStatement, RangeAll. L52: "RangeStatement q := ∃ p, q < p ∧ p + 2 ≤ q# ∧ p prime ∧ p + 2 prime ...: some twin pair, on or off the copies, has both members in (q, q#]. RangeAll := ∀ q ≥ 7, RangeStatement q".
- a28. Copy form. L52: "RangeCopyWindow q := ∃ j, 1 ≤ j ∧ q < 30j − 1 ∧ 30j + 1 ≤ q# ∧ both legs of j prime ...: some range copy is revealed ... The ledger writes Range(q) for the copy form and RANGE for 'Range(q) at every prime q ≥ 7'; this document writes S1 for RANGE".
- a29. Serves. L52: "A twin pair (p, p + 2) serves q when q < p and p + 2 ≤ q#."
- a30. Chain. L52: "A chain is a function p : ℕ → ℕ that is strictly increasing, with every p k a twin node, p 0 = 29 and p (k + 1) + 2 ≤ (p k)# for every k."
- a31. GoodReach. L52: "the set of nodes reachable from 29 by steps s → s⁺ taken only when s⁺ + 2 ≤ s#".
- a32. NS. L52: "every good node s ≥ 29 has s⁺⁺ + 2 ≤ s# [kernel `NS`]."
- a33. K. L124: "K (node-gap form): for every twin node s ≥ 29, the successor node s⁺ exists and s⁺ + 2 ≤ s#. In words: ... after every twin node s ≥ 29 the next twin pair lies inside (s, s#]." Lean form L126: "`∀ s, TwinNode s → 29 ≤ s → Good s`".
- a34. E1-E10. L132-141: the ten forms equivalent to K (RangeAll, prime-size, twin-node-size, rung, reach, no terminal node, chain of all twins, gap, certificate-shifted, crossing).
- a35. S1-S5. L145-149: "S1 (the copy form; the ledger's RANGE)"; "S2 (missed-copy chain)"; "S3 (fixed cut)"; "S4 (NS)"; "S5 (dropped): the mirror existence clause of ledger 3.2".
- a36. K_ev, K_io. L154-155: "K_ev: ∃ q₀, ∀ prime q ≥ q₀, RangeStatement q."; "K_io: RangeStatement q for infinitely many q."
- a37. S1_s and R_s. L178-180: "R_s for the range of machine s"; "(S1_s) ∃ j, 1 ≤ j ∧ s < 30j − 1 ∧ 30j + 1 ≤ s# ∧ (30j − 1) prime ∧ (30j + 1) prime."
- a38. (TB). L183: "(TB) every range copy j of machine s has P(j)² ≤ 30j + 1: every range copy is blamed on its least prime factor, and that factor acts."
- a39. Survivor classes. L200: "on j ≥ 1 the survivors are a union of residue classes mod M, the survivor classes."
- a40. G_q. L224: "G_q := {g prime : q < g, g² + 30 ≤ q#}, the primes in (q, isqrt(q# − 30)]."
- a41. (∗)_q, (∗), MissedAll. L239-240: "(∗)_q : ∃ g prime, q < g ∧ g² + 30 ≤ q# ∧ (g² + A_g) prime ∧ (g² + B_g) prime ⟹ RangeStatement q"; "(∗) := ∀ prime q ≥ 7, (∗)_q"; "MissedAll (a revealed missed copy in every range; Lemma 26(e); S2)".
- a42. Explicit survivor pair d\*. L258: "there is u with 15u ≡ 1 (mod M). Put d₀ = 2u mod M ... exactly one of d₀ and M − d₀ is odd; call it d*, so 0 < d* < M, d* odd, and 15d* ≡ 2 or −2 (mod M)."
- a43. Band. L262: "the band {gk : k odd, 15gk ≤ ρ − g²} of a prime g ∈ U⁻ dividing (q# − 2)(q# + 2)".
- a44. Loss_q, Q, Q\*. L102: "Loss_q (a twin copy with lower leg in (q, Q], Q the largest prime ≤ isqrt(ρ))"; "Q* the largest prime ≤ X_q".
- a45. ActClear, FreeClear. L96: "ActClear X k means no acting gear of [7, X] strikes k"; L40: "`FreeClear q j` (RangeGen5, with `InGears X g := g.Prime ∧ 7 ≤ g ∧ g ≤ X`)".
- a46. Copy node. L145: "'copy node' (a twin node ≡ 29 mod 30)".
- a47. Stratum. L216: "The stratum 30j + 1 ≤ (s + 2)²".
- a48. Palindrome pair. L296: "the ledger's palindrome pair (the least odd d with gcd(225d² − 1, M) = 1, a different pair: at q = 7 it is d = 3, copies 2 and 5, while d* = 5)".
- a49. Verification record. L176: "Six strategies were run: period, missed, mirror, contradiction, twin gears, chain transfer"; "the three verifiers"; second round "eight hypotheses, four on the copy route and four on the twin route, each run through a hypothesis lane, a test lane and a prover lane".

### b. EXACT LAWS

Header (L5): "Kernel: `C:/dev/primes/proofs/Range*.lean`, 21 modules, namespace `RangeLine` ..., 0 sorries, axioms `propext`, `Classical.choice`, `Quot.sound`. Every kernel name in this document was checked against the source on 2026-09-27." L58: "Every lemma in this section is PROVED."

- b1. Lemma 1 (L60): primorial monotone. [Mathlib `primorial_mono`; kernel `primorial_le_of_le`]
- b2. Lemma 2 (L62): (a) Bertrand, [Mathlib `Nat.exists_prime_lt_and_le_two_mul`; published Chebyshev 1852]; (b) a prime ≥ n, [Mathlib `Nat.exists_infinite_primes`]; (c) composite n has minFac(n)² ≤ n, [Mathlib `Nat.minFac_sq_le_self`].
- b3. Lemma 3 (L64): "7# = 210, and x ≤ 210 gives x ≤ q# for every q ≥ 7." [kernel `primorial_seven`, `le_primorial_of_le_210`]
- b4. Lemma 4 (L66): a twin pair serves a bound. [kernel `twin_serves`]
- b5. Lemma 5 (L68): serving intervals. [kernel `serves_interval_of_le`]
- b6. Lemma 6 (L70): base cases: RangeStatement q for 7 ≤ q ≤ 23 with p = 29; 29 is a twin node; 29 is good ("41 is a rung of 29"). [kernel `small_cases`, `twinNode_29`, `good_29`]
- b7. Lemma 7 (L72): range statement at every prime gives unbounded twins. [kernel `range_implies_unbounded`]
- b8. Lemma 8 (L74): a chain gives the range statement. [kernel `chain_implies_range_all`, `chain_implies_range`, `chain_implies_unbounded`]
- b9. Lemma 9 (L76): "Good s ⟺ some rung of s exists ⟺ RangeStatement s." [kernel `good_iff_exists_rung`, `good_iff_rangeStatement`]
- b10. Lemma 10 (L78): every node good ⟺ RangeAll ⟺ range statement at every prime. [kernel `rangeAll_of_all_good`, `all_good_of_rangePrime`, `range_iff_all_good`, `rangePrime_iff_all_good`]
- b11. Lemma 11 (L80): RangeAll gives unbounded twins. [kernel `twins_unbounded_of_rangeAll`]
- b12. Lemma 12 (L82): the reach form (a)-(d). [kernel `goodReach_iff`, `GoodReach.initial`, `reach_unbounded_iff`, `range_iff_reach_unbounded`, `GoodReach.node`]
- b13. Lemma 13 (L84): NS: (a) NS ⟹ every twin node ≥ 29 good; (b) NS ⟹ RangeAll ⟹ twins unbounded; (c) "NS ⟺ every twin node s ≥ 29 has two distinct rungs ⟺ no twin node s ≥ 29 has exactly one rung". [kernel `all_good_of_ns`, `ns_step`, `range_of_ns`, `twins_unbounded_of_ns`, `ns_iff_two_rungs`, `ns_iff_no_single_rung`]
- b14. Lemma 14 (L86): anatomy of a failure (a)-(g), including "(d) Passing from a to a⁺ loses at most the rung a⁺"; "(e) If a is good and a⁺ is not good, then a⁺ is the only rung of a"; "(g) ... 149 is a rung of 29 and of 59". [kernel `exists_prevNode`, `rung_transport`, `overlap_agree`, `rungs_initial`, `rung_ge_next`, `drop_at_most_one`, `first_bad`, `bad_iff_terminal`, `not_parent_unique`]
- b15. Lemma 15 (L88): copy form gives the range statement. [kernel `copy_range_implies_rangeStatement`, `rangeCopyWindow_rangeStatement`, `rangeCopy_implies_rangeStatement`] "The converse is not proved".
- b16. Lemma 16 (L90): least-prime-factor form. [kernel `range_copy_iff`, `no_copy_blame`, `total_blame_iff`]
- b17. Lemma 17 (L92): growth and the wall (a)-(g): "2p² < q#"; "15X(X + 1) ≤ X#" for prime X ≥ 11; "(2X)² < X#" for prime X ≥ 7; "(e) The wall. For every X ≥ 7 and every p at most every prime above X ...: p² < X# ...; and nextprime(X)² < X# ⟺ X ≥ 7"; "(f) Acting from one period"; "(g) The window lies in the range." [kernel `two_mul_sq_lt_primorial`, `fifteen_mul_le_primorial`, `four_sq_lt_primorial_of_prime`, `le_two_mul_of_least`, `wall_inequality_nat`, `wall_iff`, `acts_from_period`, `acts_of_mirrorM_le`, `window_below_primorial`, `window_mem_range_iff`]; "[imports Lemma 2(a) through Mathlib]".
- b18. Lemma 18 (L94): survivors and blame (a)-(g), RangeGen4: "Surv q j ⟺ q < P(j)"; "(e) A survivor j with 30j + 1 ≤ q² is a twin copy"; "(f) ... 30j + 1 = q'², j = (q'² − 1)/30, the lower leg is prime and P(j) = q'"; "(g) The next gear q' strikes a survivor j ≥ 1 of machine q only by acting or at a home copy". [kernel names listed in L94]
- b19. Lemma 19 (L96): periodicity, acting against acting-free, the fixed cut (a)-(i), RangeGen5: "(g) 'Both legs prime' has no period N ≥ 1"; "(h) Fixed cut"; "(i) A prime striking a twin copy is one of its legs". [kernel names listed in L96]
- b20. Lemma 20 (L98): locator closure and silent classes (a)-(e): "(d) ... X# ≤ 30N ...; p² < 30N ...; the class has at most one copy j ≥ 1 with 30j ≤ X#"; "(e) Lap bound. ... some k with 1 ≤ k ≤ q' − 1 has q' striking copy r + kM and acting on it". [kernel names listed in L98]
- b21. Lemma 21 (L100): mirror pairs (a)-(k), RangeMirror and RangeGen3: leg sums; "(c) A prime g > q dividing a leg of each member divides q# − 2 or q# + 2"; "(f) Both members survive or neither; they survive ⟺ gcd(225d² − 1, M) = 1"; "(h) ... g deletes both members ⟺ g | (q# − 2)(q# + 2), g | d and 15d ≤ ρ − g²"; "(i) For a survivor j ≥ 1: Deleted q j ⟺ ¬TwinCopy j"; "(k) RangeCopyWindow q ⟺ some survivor j in [1, M − 1] is a twin copy ⟺ some survivor pair is not doubly deleted". [kernel names listed in L100]
- b22. Lemma 22 (L102): height split, RangeGen1. [kernel `revealed_iff_split`, `split_disjoint`, `range_iff_split`, `revealed_low_iff`, `revealed_high_iff`, `not_range_iff`, `not_range_iff_residue`, `clear_of_twin`]
- b23. Lemma 23 (L104): the missed copy (a)-(e); "(e) Reveal rule. c_g is a twin copy ⟺ no prime h with 7 ≤ h < g divides a leg of c_g". [kernel `gear_misses_own_copy`, `larger_gear_sq`, `no_larger_gear_acts`, `legs_coprime_30`, `composite_leg_small_factor`, `missed_copy_revealed_iff`]
- b24. Lemma 24 (L106): near-neighbour kills: "2h ≤ (g − h)² + a". [kernel `kill_floor`, `near_immune_case1`, `near_immune_case19`]
- b25. Lemma 25 (L108): single-gear laws. [kernel `copy_strike_iff`, `exists_leg_minus`, `exists_leg_plus`, `centre_law`, `distance_law`, `acting_pair_law`]
- b26. Lemma 26 (L110): paper results (a)-(f): barrier [paper: ledger 2B.13]; survivor structure of one period [paper: ledger 2B.2]; twin-gear striker sets [paper: ledger 2B.17]; region law [paper: ledger 2B.5]; missed-copy hand-off equivalence [paper: ledger 2B.6]; "(f) A twin pair above a twin node s has lower leg t ≥ s + 3 [argument".
- b27. Lemma 27 (L112-116): certificates (a)-(d): "[certificate: exact integer arithmetic and trial division to the square root, re-run 2026-09-27; script `research/proof/range_proof_certs.py`]"; (b) 198437 prime with legs 39377242979 and 39377242981 prime; (c) "Among the primes 7 ≤ g ≤ 79, the revealed gears are exactly 7 ..., 11 ..., 13 ... and 79"; (d) twin nodes in [29, 199].
- b28. Lemma 28 (L118): "RangeStatement q holds for every q with 7 ≤ q ≤ 39,377,242,978. Hence every twin node s with 29 ≤ s ≤ 39,377,242,978 is good." [Lemma 5 three times with Lemma 27(a), (b); then Lemma 9] "This is a finite statement; it is not a proof of any statement quantified over every q."
- b29. Section 1 facts with justification (L30, L50): "Every twin pair (p, p + 2) with p ≥ 5 is a column [argument"; "every twin node s ≥ 7 has s mod 30 ∈ {11, 17, 29} [argument".
- b30. 3.4 (L130-141): "Each of E1 to E10 is equivalent to K." E1-E6, E8 by kernel; E7 "[argument on the kernel]"; E9 "[argument]" with Lemma 28; E10 "[E2 re-worded ...; paper: ledger 2B.4]".
- b31. 3.5 (L143-151): implications proved: "S1 ⟹ K by Lemma 15 at each q and Lemma 10"; "S1 at prime q only ⟺ S1 at all q ≥ 7 ⟺ S1 at every twin node s ≡ 29 (mod 30) [argument"; "S2 ⟹ S1"; "S2 ⟹ K directly [argument"; "S3 ⟹ S1"; "S4 ⟹ K [Lemma 13]"; L151: "Ordering as far as proved: S2 ⟹ S1 ⟹ K; S3 ⟹ S1; S4 ⟹ K; S2, S3, S4 pairwise incomparable. Every machine theorem of the kernel (Lemmas 16 to 25) is a theorem about S1 at one q."
- b32. 3.6 (L153-157): "[argument]": "K_ev ⟹ twins unbounded"; "K_io ⟺ twins unbounded".
- b33. 3.7 (L159): "¬K ⟺ some twin node t ≥ 41 has no twin pair in (t, t# − 2] and is the only twin pair in (a, a# − 2] for its predecessor node a ... By Lemma 28 such a t exceeds 39,377,242,978."
- b34. 3.8 (L161, L168): "s# ≤ 4^s [Mathlib `primorial_le_four_pow` ...; published: P. Erdős ... (1932)]"; Nicely's enumeration "certifies K at every twin node s ≥ 41 with s⁺ ≤ 10¹⁴ ... Lemma 28 does not rely on it."
- b35. 4.1 (L178-183): the common reduction "(proved)": (R1) Good s follows from S1_s; (R2) facts about a twin node s ≥ 29 "[argument on the kernel]": "nextprime(s) = s + 2"; "15s(s + 1) ≤ s#"; "(s + 2)² < s#"; "(s + 2)² + 30 ≤ ... ≤ s#"; (R3) "¬S1_s ⟺ (TB)".
- b36. 4.2 (L189): equivalent forms of S1 at one twin-node size.
- b37. 4.3 Step 2 (L197): "R_s = {j : ⌊(s + 1)/30⌋ + 1 ≤ j ≤ M − 1}." [argument on the kernel]
- b38. 4.3 Step 3 (L199-203): survivor classes mod M: (a) periodicity; (b) "Class 0 is a survivor class with no range copy"; (c) "Copies below the range are never survivors"; (d) "the range holds exactly one copy per nonzero survivor class". [argument on the kernel]
- b39. 4.3 Step 4 (L205-209): "S1_s ⟺ some survivor j ∈ R_s is a twin copy ⟺ some nonzero survivor class has its range representative revealed"; exact negation. [kernel]
- b40. 4.3 Step 5 (L211-216): (a) silent classes; (b) "in every survivor class every gear of U_s strikes exactly two of the first g lifts"; (c) acting from one period; (d) lap bound; (e) variants. [kernel]
- b41. 4.4 Step 1 (L230): "q' ∈ G_q, G_q ≠ ∅"; the anchor c_q "is a range copy of machine q as well". [argument on the kernel]
- b42. 4.4 Steps 2-4 (L232-236): each c_g, g ∈ G_q, is a range copy of machine q; "Every acting striker of c_g lies in [7, g)"; reveal rule.
- b43. 4.4 Step 5 (L238-240): "(∗) ... implies K by Step 0. Position: (∗) ⟹ MissedAll ... ⟹ S1 ⟹ K."
- b44. 4.4 Step 6 (L242): escape-class refinement (a)-(c): "'no machine row kills c_g' is a property of the class of g modulo q#"; "an upper kill of c_g is a kill by a smaller member of the same family"; "c_q and c_{q'} are exactly the two members of the family whose status is decided by the machine rows 7..q alone."
- b45. 4.4 Step 7 (L244): (ii) "two members of G_q are distinct modulo q#"; (iii) "the S2 hand-off g_{i+1}² + B ≤ (g_i² + A)# holds automatically whenever g_{i+1} ≤ 2(g_i² + A_{g_i})".
- b46. 4.4 Step 8 (L246): "instance data, not part of the general proof": (∗)_q with g = 11 for q = 7, g = 13 for q = 11, g = 79 for every prime 13 ≤ q ≤ 73; "The lane reports (∗)_q at every prime q ≤ 3000, 444 revealed gears below 300,000".
- b47. 4.5 Step 1 (L256): "RangeCopyWindow q ⟺ some odd d < M has both members surviving and not both deleted." [Lemma 21]
- b48. 4.5 Step 2 (L258): "a survivor pair exists at every q ≥ 7; explicit witness" d\*; "At q = 7: u = 1, d₀ = 2, d* = 5, the pair is copies 1 and 6 = (29, 31) and (179, 181) [certificate]"; "every survivor copy in [1, M − 1] belongs to a survivor pair." [argument on the kernel]
- b49. 4.5 Step 3 (L260-266): (3a)-(3e), [kernel] and [argument]; "(3b) ... no band is empty for q ≥ 11 [paper: ledger 2B.8 with kernel `band_empty_minus`, `band_empty_plus`]"; "(3e)(i) ... Every survivor pair with 15d > ρ − q'² is not doubly deleted, and every survivor copy j with 30j + 1 < q'² is a twin copy"; (iii) contrapositive form of Step 1.
- b50. 4.5 (3f) (L266): "Data, not proof [lane certificate, exact at every prime q in [7, 61]]".
- b51. 4.6 Steps 0-2 (L276-280): reduction; base "every counterexample s to K satisfies s > 39,377,242,978"; hypothesis ¬Good s gives (TB).
- b52. 4.6 Step 4a (L285): blamer partition of the range. [kernel and argument]
- b53. 4.6 Step 4b (L286): "under ¬Good s there is no twin copy with lower leg in (s, (s + 2)² − 2], and the gears 7..s strike every copy of the window (s, (s + 2)²)."
- b54. 4.6 Step 4c (L287): "The pair at d = 1 ... does not survive: 225 − 1 = 224 = 2⁵·7 and 7 | M".
- b55. 4.6 Step 4d (L288): "29 strikes copy M − 1: a non-survivor at every s ≥ 29".
- b56. 4.6 Step 4e (L289): under (TB) the missed copies c_s and c_{s+2} are killed by machine gears.
- b57. 4.6 Steps 4f-4h (L290-292): mirror pairs all doubly deleted; high half struck by a prime in [7, Q\*]; shape of the first failure.

### c. UNEXPLAINED REGULARITIES

- c1. L145: "No q at which S1 and RangeStatement q differ is known: both hold for every q ≤ 39,377,242,978".
- c2. L246: "The lane reports (∗)_q at every prime q ≤ 3000, 444 revealed gears below 300,000".
- c3. L115: "Among the primes 7 ≤ g ≤ 79, the revealed gears are exactly 7 ..., 11 ..., 13 ... and 79 ...; for the fifteen primes 17 ≤ g ≤ 73 a leg of c_g is composite."
- c4. L266: the explicit survivor pair d\* "is doubly deleted at q = 17, 19, 23, 29, 37, 41, 43, 47, 53, 59, 61, and contains a twin copy at q = 7, 11, 13, 31 only, among primes q ≤ 61."
- c5. L296: the palindrome pair contains a twin copy "at q = 7, 11, 17, 19, 53 among primes q ≤ 61 (ledger section 4, row 26; re-checked 2026-09-27)".
- c6. L270: "Instance data: the first twin copy above q lies below q² for every prime q ≤ 3000 (ledger 5.1)."
- c7. L176: second round: "every test lane reported HOLDS on the exact statement, every prover reported PARTIAL" for all eight hypotheses.
- c8. L289: "c_s is not a witness even at good nodes: s = 41 has c_41 = (1709, 1711) with 1711 = 29·59".

### d. OWNER'S WORDS

One sentence names the owner; no sentence quotes the owner verbatim.

- d1. L270: "the owner flags window reductions as [locating]." Context: the mirror strategy's window sub-case (3e)(i) "would suffice if the two classes j ≡ ±a_p (mod p), p prime in [7, q], failed to cover the ... consecutive copies of the window (q, q'²); no general explicit bound of that kind is proved". Followed through: the sub-case is left at that sentence.
- d2. L20 (rule stated without attribution): "No step below uses a counting, density, sieve-bound or linear-programming argument." Followed through in the range read: the lemma justifications are kernel, Mathlib, argument, certificate, paper or published (L13-18).
- d3. L16, L118, L246 (rule stated without attribution): "A certificate is one step of a general proof, never a sample."; "This is a finite statement; it is not a proof of any statement quantified over every q."; "instance data, not part of the general proof".

### e. CLOSINGS

Class (i), refuting instance in the repo's own data:

- e1. L216 with L115: the missed copy c_s as the witness: c_s is a twin copy ⟺ no prime 7 ≤ h < s divides a leg, "which is open for general s and false for s in 17..73 [Lemma 27(c)]".
- e2. L266: the explicit survivor pair d\* as a witness: "doubly deleted at q = 17, 19, 23, 29, 37, 41, 43, 47, 53, 59, 61 ... So it is not a general witness."
- e3. L296: the palindrome pair as a witness: holds a twin copy only "at q = 7, 11, 17, 19, 53 among primes q ≤ 61 ...; neither is a witness at any general s by any theorem."
- e4. L289: c_s at a good node: "s = 41 has c_41 = (1709, 1711) with 1711 = 29·59 [certificate]".
- e5. L86 (Lemma 14(g)): uniqueness of the parent of a rung: "149 is a rung of 29 and of 59 [kernel `not_parent_unique`]."

Class (ii), proved impossible inside the repo, cited:

- e6. L149: "S5 (dropped): the mirror existence clause of ledger 3.2 ... produces a survivor pair both of whose members g deletes [kernel `deletes_both_iff`], i.e. a doubly deleted pair, while `range_iff_pair` needs a pair that is not doubly deleted. No kernel or paper theorem derives RangeStatement q from the clause. It is neither necessary nor sufficient for K."
- e7. L110 (Lemma 26(a)): "with acting dropped, the gears above q admit the total blame b(j) = lpf(30j − 1) on every copy j ≥ 1 of [1, M − 1]; so no argument from striking alone can show that a range copy is revealed [paper: ledger 2B.13]." Repeated L270: "The acting bound cannot be dropped (Lemma 26(a))."
- e8. L96 (Lemma 19(g)): "'Both legs prime' has no period N ≥ 1 [kernel `legsPrime_no_period`, `legsPrime_no_period_range`]."
- e9. L98, L212 (Lemma 20(d)): a silent class "has at most one copy j ≥ 1 with 30j ≤ X#"; "This bounds silence; it produces no silent copy."
- e10. L287 (4c): "The pair at d = 1 (copies (M ∓ 1)/2) does not survive: 225 − 1 = 224 = 2⁵·7 and 7 | M".
- e11. L288 (4d): "29 | s# − 29 and 29 strikes copy M − 1: a non-survivor at every s ≥ 29".
- e12. L201: "Class 0 is a survivor class with no range copy: copy M is clear of the gears 7..s ..., and its multiples M, 2M, … all exceed M − 1."
- e13. L248: "no finite row set certifies a twin copy [paper: ledger 2B.7 D4, imports Dirichlet]".

Class (iii), closed by a label, an outside name, or "this is the statement itself":

- e14. L185: "Five of the six strategies work on copies and stop at S1_s for every twin node s ≥ 29 (4.3 to 4.7); the sixth stops at K itself (4.8)."
- e15. L220: period strategy, first unjustified step (Step 6): "This is the statement of 4.2."
- e16. L296: contradiction strategy, first unjustified step: "or the weaker RangeStatement s, which is Good s itself. With Step 1 this is K in full."
- e17. L154: "K_ev is K with its base case left to a finite check; it is not a reduction."
- e18. L155: "K_io is the conclusion itself."
- e19. L248: missed strategy, (∗): "an instance of Schinzel's Hypothesis H (A. Schinzel, W. Sierpiński ... (1958) ...) and of the Bateman–Horn conjecture ... for x, x² + A, x² + B ...; Landau's fourth problem (x² + 1 prime infinitely often ...) is open; H. Iwaniec ... gives infinitely many values with at most two prime factors, not primes."
- e20. L270: mirror strategy, two-gear case: the congruences "are conditions modulo distinct primes and are compatible for every d by the Chinese remainder theorem; no kernel or Mathlib theorem bounds the union of the acting strike classes".
- e21. L270: mirror window sub-case: "the only published analogue, H. Iwaniec, 'On the problem of Jacobsthal' ..., j(n) ≪ (log n)², is for one class per prime with an unspecified constant, and the two-class lower-bound sieve of dimension 2, H. Diamond, H. Halberstam, H.-E. Richert ..., guarantees a survivor only in intervals of length about q^4.27); the owner flags window reductions as [locating]."
- e22. L161: "TPC ⟹ K is not known: K adds the gap bound s⁺ ≤ s# − 2 ... it is a twin analogue of Bertrand's postulate with s# in place of 2s."
- e23. L162-166: published results "bearing on K, none used as a step": Brun "An upper bound only."; Hardy–Littlewood Conjecture B "A conjecture; under it ... K_ev, hence K by E9."; Chen "Neither both legs prime nor any interval."; Zhang, Maynard, Polymath "Not distance 2, and no interval."; Selberg "the parity phenomenon of sieve theory."
- e24. L214: "The acting-free question on the range is S3 (Lemma 19(h)), strictly stronger than S1_s."
- e25. L296: breaking the window covering at every s "would need a twin copy in (s, (s + 2)²) for every twin node s, stronger than K".

Class (iv), closed as "a count": none inside the range read is closed with that word. L20 states the rule: "No step below uses a counting, density, sieve-bound or linear-programming argument."

Class (v), stopped without a refutation or a label (the text gives only "not proved" or "nothing here says"):

- e26. L7, L174: "The keystone is not proved."
- e27. L88: Lemma 15 converse: "The converse is not proved: RangeStatement q admits twin pairs off the copies (1.12), and no theorem converts such a witness into a copy in the same range."
- e28. L145: "K ⟹ S1 is not proved: a witness of RangeStatement q may lie in class 11 or 17 mod 30 (1.12), and nothing converts it into a class-29 twin in the same range."
- e29. L148: "K ⟹ S4 is not proved."
- e30. L240: "K ⟹ (∗) is not proved."
- e31. L213: "the range representative is the lift k = 0, and nothing here says whether k = 0 is one of the two."
- e32. L216: "No kernel theorem uses 's + 2 prime' to produce a copy."
- e33. L294: "Every consequence 4a to 4g is a covering statement (certain copies are struck by certain primes); none produces a copy that is not struck by an acting prime."
- e34. L176: "No strategy submitted a claimed proof of K, so no claimed proof was put to the three verifiers; the verification record of the round is empty and the number of claimed proofs that passed all three verifiers is 0."

### f. LOOSE ENDS

- f1. L7, L174: K is not proved.
- f2. L88: converse of Lemma 15 (RangeStatement q ⟹ copy form) not proved.
- f3. L145: K ⟹ S1 not proved; "No q at which S1 and RangeStatement q differ is known".
- f4. L146: "S2 implies infinitely many primes g with g² + A_g and g² + B_g prime, which is not known to follow from S1 or K."
- f5. L148: K ⟹ S4 not proved.
- f6. L161: "TPC ⟹ K is not known".
- f7. L189: "S1_s ⟹ Good s is Lemma 15 and the converse is open."
- f8. L213: whether the range representative (lift k = 0) is one of the two struck lifts.
- f9. L216: c_s a twin copy "is open for general s".
- f10. L220: first unjustified step of the period strategy (Step 6).
- f11. L240, L248: (∗) for every prime q; "K ⟹ (∗) is not proved."
- f12. L244: "the content of the route is the existence of the next revealed gear, not the size of the hand-off."
- f13. L268-270: first unjustified step of the mirror strategy (Step 4); "no kernel or Mathlib theorem bounds the union of the acting strike classes of the primes g, h ∈ (q, isqrt(q#)] against the set of odd d < M with gcd(225d² − 1, M) = 1."
- f14. L270: the window sub-case: "no general explicit bound of that kind is proved (ledger 3B, C3 ...)".
- f15. L289: twin-gear striker sets under (TB): "exact but unused."
- f16. L294-296: first unjustified step of the contradiction strategy (Step 5).
- f17. L246, L266: lane-reported data not part of the proof: "(∗)_q at every prime q ≤ 3000, 444 revealed gears below 300,000"; the d\* table "exact at every prime q in [7, 61]" only.
- f18. L185: strategies "twin gears" and "chain transfer" (4.7, 4.8) and the second round (4.10) are named at L176 and L185 but lie outside the lines read in this lane.

### g. CONSTRUCTION ARGUMENTS

Completed (the argument closes inside the document):

- g1. L30: "Every twin pair (p, p + 2) with p ≥ 5 is a column [argument: p and p + 2 are primes above 3 ... hence p ≡ 5 (mod 6) and p = 6n − 1]."
- g2. L50: twin-node classes: "the odd residues mod 30 that are 2 mod 3 are 5, 11, 17, 23, 29, and removing 5 (≡ 0 mod 5) and 23 (≡ 3 mod 5) leaves 11, 17, 29".
- g3. L74 (Lemma 8): a chain gives the range statement: "If k₀ = j + 1, then p j ≤ q by minimality, so p (j + 1) + 2 ≤ (p j)# ≤ q# by Lemma 1, and p (j + 1) > q; Lemma 4 applies."
- g4. L78 (Lemma 10): "let a be the largest twin node ≤ q ... a is good, so by Lemma 9 it has a rung r ... If r ≤ q, r would be a twin node in (a, q], against the maximality of a".
- g5. L86 (Lemma 14): "(d) Passing from a to a⁺ loses at most the rung a⁺"; "(e) If a is good and a⁺ is not good, then a⁺ is the only rung of a".
- g6. L92 (Lemma 17): the wall "p² < X#"; "(f) ... for every gear g ≤ X_q and every k ≥ M: g acts on k"; "(g) The window lies in the range."
- g7. L94 (Lemma 18): "(e) A survivor j with 30j + 1 ≤ q² is a twin copy"; "(g) The next gear q' strikes a survivor j ≥ 1 of machine q only by acting or at a home copy".
- g8. L98 (Lemma 20): silent classes and the lap bound: "some k with 1 ≤ k ≤ q' − 1 has q' striking copy r + kM and acting on it".
- g9. L100 (Lemma 21): "(c) A prime g > q dividing a leg of each member divides q# − 2 or q# + 2"; "(h) ... g never divides both legs of a cross pair"; "the acting set of lo is contained in U⁻, which is contained in the acting set of hi".
- g10. L104 (Lemma 23): "(b) Every prime h > g has h² > g² + 30 ≥ each leg of c_g ...; so no prime above g acts on c_g".
- g11. L110 (Lemma 26(f)): "A twin pair above a twin node s has lower leg t ≥ s + 3 [argument: t ≠ s + 1, which is even and > 2; t ≠ s + 2, else s, s + 2, s + 4 are three primes > 3 covering all residues mod 3]."
- g12. L138 (E7): under K the chain p 0 = 29, p (k + 1) = (p k)⁺ is well defined.
- g13. L146: S2 ⟹ K: "g_{k+1} ≥ g_k + 2 gives g_{k+1}² + A ≥ g_k² + 4g_k + 14 > g_k² + 28 ≥ p (k + 1), so p is strictly increasing".
- g14. L155: K_io ⟸ twins unbounded: "q# ≥ 30r ≥ 30(n + 1) ≥ 15(p − 1) ≥ p + 2; so RangeStatement (p − 1)".
- g15. L159: shape of a counterexample.
- g16. L182 (R2): "nextprime(s) = s + 2, since s + 1 is even and > 2"; "(s + 2)² + 30 ≤ 4s² + 30 ≤ 15s² + 15s ≤ s#".

Stopped (the argument and its exact stopping line):

- g17. Barrier (L110): "with acting dropped, the gears above q admit the total blame b(j) = lpf(30j − 1) ...; so no argument from striking alone can show that a range copy is revealed".
- g18. Period strategy, Steps 2-3 (L197-203): "the range holds exactly one copy per nonzero survivor class". Step 5(a) (L212): "At Y = s the survivor classes mod M attain the bound s# = 30M exactly: they are the silent classes of least modulus ... This bounds silence; it produces no silent copy." Step 5(b) (L213): "in every survivor class every gear of U_s strikes exactly two of the first g lifts; the range representative is the lift k = 0, and nothing here says whether k = 0 is one of the two." Step 5(c) (L214): "at every lift k ≥ 1 a strike by a U_s gear is a deletion ... Inside the range (lift k = 0) acting is not automatic". Exact stop: L220 "First unjustified step (Step 6). For every prime s ≥ 29 with s + 2 prime ...: there exists j with ⌊(s + 1)/30⌋ + 1 ≤ j ≤ M − 1 such that no prime p with 7 ≤ p ≤ s divides (30j − 1)(30j + 1) and P(j)² > 30j + 1." L218: "Everything in Steps 1 to 5 is an equivalence, a partition, a periodicity law, or the existence of a struck or deleted copy."
- g19. Period strategy, variants (L216): "The stratum 30j + 1 ≤ (s + 2)²: every survivor there is a twin copy except possibly j = ((s + 2)² − 1)/30 ..., so 'a survivor in the stratum' is 'a twin copy in the stratum': the same existence. Class 0: copy M is clear but outside R_s."
- g20. Missed strategy (L230-244): "q' ∈ G_q, G_q ≠ ∅"; "Every acting striker of c_g lies in [7, g)"; "an upper kill of c_g is a kill by a smaller member of the same family"; "c_q and c_{q'} are exactly the two members of the family whose status is decided by the machine rows 7..q alone"; "the S2 hand-off ... holds automatically whenever g_{i+1} ≤ 2(g_i² + A_{g_i}); the content of the route is the existence of the next revealed gear, not the size of the hand-off." Exact stop: L248 "First unjustified step ((∗), the hypothesis of Step 5). For every prime q ≥ 7 there is a prime g with q < g and g² + 30 ≤ q# such that g² + A_g and g² + B_g are both prime"; "the wall fixes the size and place of the family and nothing about the primality of any leg; the only production of primes available in the kernel or Mathlib is Lemma 2, which yields the gear g and never a prime value of g² + A_g."
- g21. Mirror strategy, Step 2 (L258): the explicit survivor pair: "225d*² − 1 = (15d* − 1)(15d* + 1) ≡ ... 3 (mod M), so gcd(225d*² − 1, M) = gcd(3, M) = 1 ... Every leg is ≡ ±1 or ±3 (mod M), which is why the pair survives." Stop: L266 "So it is not a general witness."
- g22. Mirror strategy, Step 3 (L262-265): "single-gear double deletion occurs only at d in the band ... of a prime g ∈ U⁻ dividing (q# − 2)(q# + 2)"; (3e)(i) "any prime g > q has g ≥ q', so g² ≥ q'² > 30lo + 1 and g does not act on lo; so lo is not deleted, so lo is a twin copy"; (ii) "a doubly deleted survivor pair has 15d ≤ ρ − q'²". Exact stop: L268-270 "First unjustified step (Step 4). For every q ≥ 7 ... there exists an odd d with 0 < d < M = q#/30 and gcd(225d² − 1, M) = 1 such that (for every prime g, q < g and g² ≤ ρ − 15d imply g ∤ (ρ − 15d − 2)(ρ − 15d)) or (for every prime h, q < h and h² ≤ ρ + 15d imply h ∤ (ρ + 15d − 2)(ρ + 15d))"; "The constraints of Step 3 confine only the single-gear case ...; the two-gear case g ≠ h is constrained only by g ∈ U⁻, h ∈ (q, isqrt(q#)], g² + h² < q# + 2, gh < ρ and the congruences (3d)".
- g23. Contradiction strategy, 4b (L286): "under ¬Good s there is no twin copy with lower leg in (s, (s + 2)² − 2], and the gears 7..s strike every copy of the window (s, (s + 2)²). This is where acting is used: the blamer of a non-twin survivor is a prime ≥ s + 2 that must act, and (s + 2)² ≤ P(j)² ≤ 30j + 1 < (s + 2)² is impossible."
- g24. Contradiction strategy, 4a and 4c-4g (L285-291): "every survivor of the range is blamed on a prime of (s, isqrt(s#)] that acts on it, and every non-survivor on a prime of [7, s]"; "The pair at d = 1 ... does not survive"; "29 strikes copy M − 1"; under (TB) "Both killers are machine gears of s"; every surviving mirror pair is doubly deleted; every high-half copy is struck by a prime ≤ Q\*.
- g25. Contradiction strategy, exact stop (L294-296): "Step 5 (what remains). To close, one must contradict (TB) at every twin node s > 39,377,242,978, i.e. exhibit one range copy j with 30j + 1 < P(j)² ... Every consequence 4a to 4g is a covering statement ...; none produces a copy that is not struck by an acting prime."; "First unjustified step ((∗), Step 5). For every s with TwinNode s and 39,377,242,978 < s: ∃ j, 1 ≤ j ∧ s < 30j − 1 ∧ 30j + 1 ≤ s# ∧ 30j + 1 < P(j)² ..., or the weaker RangeStatement s, which is Good s itself."
- g26. S5 (L149): the existence clause builds a pair "both of whose members g deletes ..., i.e. a doubly deleted pair, while `range_iff_pair` needs a pair that is not doubly deleted."
- g27. S1 against K (L145): "a witness of RangeStatement q may lie in class 11 or 17 mod 30 (1.12), and nothing converts it into a class-29 twin in the same range."

---

## Totals by letter

| Document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1. range_generality_ledger.md L982-1440 | 20 | 73 | 44 | 2 | 69 | 36 | 15 |
| 2. range_kernel2_2026-09-25.md L1-448 | 40 | 59 | 17 | 7 | 25 | 21 | 22 |
| 3. range_kernel_2026-09-25.md L1-412 | 36 | 55 | 14 | 6 | 32 | 22 | 25 |
| 4. range_line_map.md L1-801 | 77 | 110 | 42 | 5 | 109 | 72 | 40 |
| 5. range_proof.md L1-297 | 49 | 57 | 8 | 3 | 34 | 18 | 27 |
| Total | 222 | 354 | 125 | 23 | 269 | 169 | 129 |

Notes on the counts. An item is one numbered entry; many entries bundle several statements from one source block (for example one entry per kernel module group, or one entry per measured block of section 5 of the ledger). Under d, no document in this lane quotes the owner verbatim; the entries are the places that name the owner, the brief or the working rules.

## Coverage statement

Every line in the lane list was read, in the order listed, with the Read tool in consecutive chunks:

- research/proof/range_generality_ledger.md: 982-1141, 1142-1291, 1292-1440.
- research/proof/range_kernel2_2026-09-25.md: 1-150, 150-299, 300-448.
- research/proof/range_kernel_2026-09-25.md: 1-140, 141-280, 281-412.
- research/proof/range_line_map.md: 1-135, 136-270, 271-405, 405-544, 545-674, 675-801.
- research/proof/range_proof.md: 1-150, 150-297.

Nothing in the list was left unread. No file outside the list was opened (other than the lane list itself and this output file).

LANE 16 COMPLETE
