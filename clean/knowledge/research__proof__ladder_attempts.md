# research/proof/ladder_attempts.md

## Objects

1. **Twin centre and window**: "s = 6c a twin centre (s-1, s+1 prime). N = 4c-1. J = {j : |j| <= 2c-1}, J* = J \ {0}." (L8)
2. **Members of column j**: "L_j = s^2 + 6j - 1, U_j = s^2 + 6j + 1." (L9)
3. **Gears and strike sets**: "G(s) = primes in [5, s-5]. For p in G: S_p = {j in J* : p | L_j U_j} (p 'strikes' j)." (L10); "a_p = -(s^2-1)/6 mod p, b_p = -(s^2+1)/6 mod p (the two struck classes, F1)." (L11)
4. **Rungs and leaves**: "r(s) = #{j in J* : no p in G strikes j} = number of rungs. Leaf <=> r(s) = 0." (L12); a rung is "s^2 + 6j ... a twin centre inside ((s-1)^2, (s+1)^2)" (L28).
5. **Ledger quantities**: "R_B(s) = {j in J* : no p in G with p <= B strikes j} (the B-rough offsets); omega_B(j) = #{p in G, p > B : j in S_p}; T_B = sum_{j in R_B} omega_B(j); X_B = sum_{j in R_B} (omega_B(j) - 1)^+ (the excess strikes)." (L13-15)
6. **Anchor window**: "s = 10008 (10007, 10009 prime), c = 1668, N = 6671, |G| = 1227, r(s) = 160." (L16-17)
7. **`Omega_B`** `= floor(4 ln(s+1)/ln B)` (L54); **`Y_B`** "= sum_j omega(omega - 1) = sum over ordered pairs p != p' > B of |S_p ∩ S_p' ∩ R_B|" (L67).
8. **Free columns**: "The columns whose lower member is s^2 - e^2 = (s-e)(s+e), e coprime to 6, 5 <= e < sqrt(2s-1), sit at j = -(e^2-1)/6 and are composite with no prime needed ('free', k = 0 family ...)" and two upper-member families (L73-78).
9. **`R_mid`, `T_big`, `X_big`**: "R_mid = R_{floor(s/3)}, T_big = sum_{s/3 < p <= s-5} |S_p ∩ R_mid|, X_big = sum_{j in R_mid} (omega_big(j) - 1)^+" (L85-86).
10. **Parent / forest**: "Every twin centre t has at most one parent (F5) ... t is a rung of s iff that multiple is s and s is a twin centre." (L111-113)
11. **`A_n` and ChainHyp**: "A_0 = all twin centres, A_{n+1} = {s : some rung of s is in A_n}. ChainHyp <=> A_n != {} for every n" (L120-121).
12. **K-Hyp**: "among any K consecutive twin centres >= s_0 at least one has a rung" (L125). **NC_K** and **Dich_K**: "(i) NC_K: among any K consecutive twin centres >= s_0, at least one has a rung; (ii) Dich_K: no twin centre s >= s_0 has 1 <= r(s) <= K-1." (L133-134)
13. **The shift `D`**: "D = (t'^2 - t^2)/6 = 2d(t + 3d), the same integer for every gear" (L147).
14. **SixHyp**: "for every twin centre t there is a twin centre in (5(t-1), 7(t+1))" (L173-174). **`K_t`** "= Z ∩ (5(t-1)/6, 7(t+1)/6)" and **`k_p`** "= (p -+ 1)/6 is the column that contains p itself" (L176-179).
15. **Euclid columns**: "every column k = 0 (mod P) has 6k-1 = -1 and 6k+1 = +1 (mod p) for all p <= B: both members B-rough, unconditionally." (L188-189); **Six_P** (L193-194).
16. **Sequential ledger**: "R^{(i)} = columns of K_t unstruck by p_1..p_i; E_i := |S_{p_{i+1}} ∩ R^{(i)}| - (2/p_{i+1}) |R^{(i)}| (the discrepancy ...)"; `Pi_all`, `Pi_{>i}` (L201-206).
17. **LadderHyp**: not defined in a line of its own in this document; GAP A-1 is stated to be "exactly LadderHyp for s >= s_0" (L96), i.e. `r(s) >= 1` via A5.
18. **The GAP statements**: A-1, A-2, A-2a, A-2b (L96-105); B-0 (L129); B-1, B-2 (L162-163); C-1, C-2, C-3, C-4 (L225-233).

## Laws, each with its status

1. **A1. PROVED.** "Leaf <=> J* is covered by {S_p : p in G}; j in J* is a rung <=> no p in G strikes j." (L23-29)
2. **A2. PROVED.** "S_p = {j in J* : j = a_p or b_p (mod p)}, a_p - b_p = 3^{-1} (mod p), and for EVERY p in G: a_p != 0 and b_p != -3^{-1} (mod p)." (L31-34); "Measured at s = 10008: ... (0 of 1227 gears)." (L35)
3. **A3. PROVED.** "|S_p| <= 2 ceil(N/p) and >= 2 floor(N/p) (F6). For p > 2s/3: |S_p| in {1, 2} ... For p in (s/3, 2s/3]: |S_p| <= 4." (L37-40); measured "the 370 top-band gears strike 600 columns" (L40-41).
4. **A4. PROVED (exact count for small gears).** "floor(N/P_B) * prod_{5<=p<=B}(p-2) - 1 <= |R_B| <= ceil(N/P_B) * prod_{5<=p<=B}(p-2)" (L43-45); measured `|R_13| = 1979, |R_19| = 1573, |R_61| = 911` (L47-48).
5. **A5. PROVED (the ledger identity).** "For every B: r(s) = |R_B| - T_B + X_B ... Hence leaf <=> X_B = T_B - |R_B| exactly. Checked at all 199 twin centres 60 <= s <= 10^4." (L50-52)
6. **A6. PROVED.** "omega_B(j) <= floor(ln(L_j U_j)/ln B) <= floor(4 ln(s+1)/ln B)" (L54-55); measured distribution on R_61 "{0:160, 1:376, 2:228, 3:80, 4:61, 5:2, 6:4}" (L56-57).
9. **A9. PROVED** (top band and free columns): "By F3 a top-band gear p = s-e strikes exactly (s+k)^2 - (e+k)^2, and for e < sqrt(2s) these ARE the free columns" (L78-79); ledger at s = 10008 by gear band "(61,141]: 302; (141, s/3]: 819; (s/3, s/2]: 73; (s/2, 2s/3]: 72; (2s/3, s-5]: 84" (L81-82).
10. **A10. PROVED** (split the ledger at s/3): "r(s) = |R_mid| - T_big + X_big, so |R_mid| > T_big is SUFFICIENT for a rung. Measured: it holds at every twin centre 60 <= s <= 10^4 (minimum margin 3 at s = 72); at s = 10008: |R_mid| = 256, T_big = 100, X_big = 4, r = 160." (L85-89)
11. **B1. PROVED** (the forest): at most one parent (L111-113). "Measured to 10^8: 440311 twin centres; 146796 have a multiple of 6 in that interval; 15588 (3.5%) have a twin-centre parent; the longest run of consecutive twin centres with no twin parent is 14201." (L113-115)
12. **B2. PROVED** (what ChainHyp is) (L120-123). **B3. PROVED** (K-Hyp alone gives depth 2) (L125-128).
13. **B4. Measured: "r(s) >= 2 for all twin centres s <= 10^4 (r = 2 at s = 6, 12, 18, 30 only); r(s) >= 21 for 1000 <= s <= 8000 (minimum at s = 1152)." (L140-142)
14. **B5. PROVED** (two consecutive twin centres as leaves): stretches disjoint (a); one shift `D` for every gear (b); for `d = 1` the extra gears t-1, t+1 "strike exactly three columns ... All three are free columns (A9). Hence: if t and t+6 are both leaves, both stretches are covered by the SAME gear set [5, t-5]." (L144-156)
15. **C1. PROVED (kernel).** "SixHyp => twins unbounded" (L173-174).
16. **C2. PROVED** (column form; classes independent of t) (L176-186).
17. **C3. PROVED** (Euclid columns) (L188-199). Measured to `t <= 10^7`: "P = 1 (SixHyp): no failure (minimum 2 twin centres in every window); P = 5: last failure t = 18; P = 35: last failure t = 828 (16 failures); P = 385: last failure t = 11172 (70); P = 5005: last failure t = 175782 (497)." (L194-197)
18. **C4. PROVED** (sequential ledger): "#(twin centres in (5(t-1), 7(t+1))) = |K_t| Pi_all - sum_i E_i Pi_{>i} ... This is an identity" (L201-207).
20. **C-3 partial**: "C-3 is PROVED by exact CRT for the first few gears only ... p = 7 for t >= 10^3, p <= 11 for t >= 1.5*10^4, p <= 13 for t >= 2.4*10^6, p <= 17 for t >= 4*10^8." (L234-239). **C-4** value: "At x = 61 the left side is 2.33." (L233)
21. **GAP table measurements** (L247-254): A-1 "measured min margin 2 at s = 72"; A-2 "measured min 3 at s = 72, 156 at s = 10008"; A-2a "3.26 at s = 10008"; A-2b "3.6 at s = 10008"; C-1 "measured to 10^7: minimum count 2"; C-2 "last failure t = 828, none in (828, 10^7]".

## Regularities whose mechanism is open

1. **No leaf to 10^4**: "no leaf to s <= 10^4, min positive r = 2 (s <= 30), r >= 21 on [1000, 8000]" (L251; L140-142). mechanism: open.
2. **Big gears' strikes mostly miss `R_mid`**: "what is needed is that the big gears' strikes mostly miss R_mid (measured: 1706 strikes in total, 100 on R_mid)" (L91-92); `|R_mid| > T_big` at every twin centre `60 <= s <= 10^4` (L88). mechanism: open.
3. **SixHyp window never empty to 10^7**: "minimum 2 twin centres in every window" (L195).
4. **Euclid sub-family thresholds**: last failures 18 / 828 / 11172 / 175782 for `P = 5, 35, 385, 5005` (L195-197). mechanism: open for the thresholds.
5. **Measured max multiplicity below the bound**: "Omega = 8, measured max omega = 6" (L55-56).
6. **Orphan runs**: "the longest run of consecutive twin centres with no twin parent is 14201" and 3.5% have a twin-centre parent (L114-115). Measured, mechanism: open.

## Construction arguments

1. **A composite member has a gear in `G`.** "A composite member m < (s+1)^2 has a prime factor q <= sqrt(m) < s+1 ... q is not s, s-2, s-3, s-4 ... q = s-1 strikes only j = 0 (F2). So q <= s-5, q in G." (L24-26). Complete (A1).
2. **No gear strikes a lower member at an offset it divides.** "s-1 and s+1 are primes larger than p, so p does not divide s^2 - 1, so s != +-1 mod p." (L32-33). Complete (A2).
3. **A top gear strikes one or two columns.** "the window holds 4s-1 integers, so 4 or 5 consecutive multiples of p; a multiple p*m is a member iff m is coprime to 6; among 4 or 5 consecutive m there are 1 or 2 such" (L38-39). Complete (A3). Its use as a closing count
4. **Multiplicity is bounded by size.** "the gears > B striking j are distinct primes dividing L_j U_j < (s+1)^4" (L54-55). Complete (A6); its use
5. **The top band lands on free columns.** "a top-band gear p = s-e strikes exactly (s+k)^2 - (e+k)^2, and for e < sqrt(2s) these ARE the free columns" (L78-79); so "the covering work of a leaf is done by the gears in (61, s/3]" (L83). No further step.
6. **A rung is forced if the mid-rough set outnumbers the big gears' strikes.** "|R_mid| > T_big is SUFFICIENT for a rung" (L87).
7. **At most one parent.** "the open interval (sqrt(t) - 1, sqrt(t) + 1) has length 2 and contains at most one multiple of 6" (L111-113); consequence "chains cannot be built upward from an arbitrary twin centre, only downward through rungs." (L117-118)
8. **Rungs are consecutive twin centres.** "The rungs of s are consecutive twin centres, so if r(s) >= K then some rung of s has a rung: depth(s) >= 2."
9. **Two consecutive leaves share one gear set and one shift.** "gear p strikes offset j' of t' iff it strikes offset j' + D of t with D = ... 2d(t + 3d), the same integer for every gear" (L146-147); "if t and t+6 are both leaves, both stretches are covered by the SAME gear set [5, t-5]." (L155-156).
10. **In the Six window the classes do not depend on `t`.** "the two classes are +-k_p where k_p = (p -+ 1)/6 is the column that contains p itself; they are the same for every t" (L178-179); "no gear is in the 1-or-2-strikes regime of F3" (L185-186). Leads to C4/C5.
11. **Euclid columns are rough for the small gears.** "every column k = 0 (mod P) has 6k-1 = -1 and 6k+1 = +1 (mod p) for all p <= B: both members B-rough, unconditionally." (L188-189).
12. **Why the ladder window cannot be summed gear by gear.** "the error sum is >= 2 * #(gears in (sqrt(2s), s-5]) * (ln p/ln s)^2 ~ 2s/ln s, while the main term is N Pi_all ~ (2s/3) * C/ln^2 s; the gears above sqrt(2s) are too many for any per-gear discrepancy bound to be summed. This is the exact reason A
13. **C-3 holds by exact periodicity for the first gears.** "when prod_{5<=q<=p} q <= |K_t| the rough set R is periodic inside the window and the count in the two classes is 2 |R|/p up to at most 2 prod_{5<=q<p}(q-2) (one partial period)" (L235-237).

## The owner's words

none quoted. (The document says it was "Written from BRIEF.md only", L3, and cites facts F1-F7 from that brief; no words are attributed to the human.)

## Open leads

1. **GAP A-1** (L96-97, table L247): test proposed "for each twin centre s <= 3*10^4"; the document reports values only to `10^4`.
2. **GAP A-2, A-2a, A-2b** (L98-105, table L248-250): A-2a and A-2b measured at `s = 10008` only.
4. **GAP C-1** (L225-226, table L252): test "for every twin centre t <= 10^8"; "measured to 10^7".
5. **GAP C-2** (L227-228, table L253): open above the measured `10^7`.
6. **GAP C-3 + C-4** (L229-233, table L254): the proposed tests ("at t = 10^6 and 10^7 run the sequential sieve on K_t ..."; "product * ln^2 x for x <= 10^7") are not reported as run; "the range 10^7 < t < 10^15 would remain" (L217).
7. **B5(d)**: "the statement that they cannot both be leaves is a GAP." (L159)
8. **A9's reading**: "the covering work of a leaf is done by the gears in (61, s/3]" (L83). Stated once, not followed.
