# docs/novel/cover-half-counter-ladder.md

## Objects

1. The split (R91): "(A) a per-letter residual and (B) `L(M)` bounded" (L10-11).
2. `L(M)`: "the length of the longest REALISED legal word - a run of consecutive gaps of `M` whose residues mod `q'` lie in `{0, +d, -d}` (`d = 2 * 6^{-1} mod q'`) with the nonzero classes alternating" (L11-13).
3. `D_{q'} - 1`: "In the anchor-2,3,5 language (anchor-235.md section 9f) the same object is `D_{q'} - 1`, one less than the longest run of consecutive lower openings whose residues mod `q'` sit in one two-class set `{r, r+d}`" (L13-16).
4. R43's pruned inclusion-exclusion counter: `N(w) = sum_{T subset Y} (-1)^|T| prod_g c_g(X u T)` (L18-19).
5. Realised word, exposure half, cover half: "A legal word is realised when some slot of the machine has the word's `m+1` prefix-sum points open AND every slot strictly between them blocked" (L22-23); first half "the points are open", second half "everything between is blocked" (L23-25).
6. `Lambda`: "the legal alphabet (residue-legal values `<= F(M)`, with or without the realised-value filter)" (L34-35).
7. `A_m`: "abstract T3-legal words over Lambda" (L37).
8. `S_m`: "those surviving phase saturation at EVERY gear of M - equivalently, by CRT, those whose prefix-sum set X has a slot with all m+1 points open - equivalently the depth-0 term E_0(w) = prod_g c_g(X) of R43's counter is >= 1 (the EXPOSURE half)" (L38-41).
10. `D_m`: "the REALISED words, N(w) > 0 (the COVER half). D_m > 0 iff L(M) >= m" (L44).
11. `EXPCAP(M) = max{ m : S_m > 0 }` "(the exposure cap on L)"; `CORRCAP` = "the same at gears {5,7} only (R75's object)" (L48-49).
12. Residue-run patterns: "point sets whose consecutive differences are `0` or `+-d mod q'`, alternating" (L51-53).
13. `p` padded letters, `l_a`, `l_b` letters of the two nonzero classes (L68).
14. `f_legal`: "the fraction of gaps that are legal letters (from the counted census)" (L110-111).

## Laws, each with its status

1. The ladder inequality: `A_m >= S_m = S_m^(0) >= S_m^(2) >= S_m^(4) >= ... >= D_m` (L46).
2. THEOREM 1.2: "A word of length `m` survives phase saturation at `M` iff it survives at the sub-machine `{g in M : g <= 2m+2}`. Hence `S_m(M)` and `EXPCAP(M)` depend on `M` only through the gears below `2m+3` and the alphabet `Lambda(M)`." (L57-59). Status: "PROVED, asserted at every cell" (L150); "Asserted numerically at every `(M, m)` with `m <= EXPCAP(M)+1` at m11..m53" (L63-64).
3. Closed form `A_m = sum_{k=0}^{m} C(m,k) p^k T(m-k)`, `T(0) = 1`, `T(n) = l_a^{ceil(n/2)} l_b^{floor(n/2)} + l_b^{ceil(n/2)} l_a^{floor(n/2)}` (L70-71). Status: "PROVED, asserted vs enumeration `m <= 6`" at every machine m11..m53 (L73, L151).
4. The measured ladder m11..m53 (table L82-94): `L`, `CORRCAP(5,7)`, `EXPCAP`, `S_m`, some `D_m`. Status: "SCRIPT-VERIFIED, exact (DFS over T3 words with per-gear bitmasks; CORRCAP reproduces R75 at all nine cells)" (L152).
5. "`EXPCAP - L` is not bounded along the ladder (16, 11, 8, 18 at m37, m41, m43, m53 against 0..2 below)" (L100-101). Measured.
6. At every exposure survivor of every length at m19..m31 (and `m <= 3` at m37), the depth-2 and depth-4 upper bounds ... are `>= 1`: `S^(2)_m = S^(4)_m = S_m` at all 21 cells." (L104-106). Status: "SCRIPT-VERIFIED, 21 cells, exact integers" (L153).
7. "`min E_0/N` over realised words is 6..16 at `m = 1`, 845..10,742 at `m = 2`, 145,158 (m29) and 312,151 (m31) at `m = 3`, 4,344,055 (m37, `m = 2`) - growing in both `m` and `M`" (L107-109). Measured.
8. "The first-moment threshold (observation): ... the `m` at which `N f_legal^m < 1` is 4, 5, 6, 6, 6 at m19..m37 against `L = 2, 1, 3, 3, 2`." (L110-112).
9. `E_0(w) >= prod_{g > 2m+2} (g - 2m - 2)` "for every exposure survivor" (L118-119).
10. The verdict of 1.5: "No fixed-depth truncation of the counter, and no exposure-only argument, bounds `L(M)` uniformly in `M`." (L116-117). Status: "PROVED for fixed-depth truncations given the measured `EXPCAP` growth;
11. `D_m` at m11..m37: "SCRIPT-VERIFIED from the counted census (exact, cyclic, gated)" (L154).
12. Cited: "Mechanic measured `D_g = A_kill` at seven rungs and R89 proves `A_kill = L + 1`" (L16-17).

## Regularities whose mechanism is open

1. "the exposure half's own cap on `L` ... grows with the machine while `L` does not" (L29-30): `L` is 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at m11..m53 (table L83-94). mechanism: open for `L` staying small.
2. "The exposure half over-caps `L` by an amount that is arithmetic-selected: at m47 it is exact to one (`CORRCAP = 5`, `L = 4`), at m53 the corridor is infinite and only gears 11 and above cap it, at 21." (L101-103). `EXPCAP - L` = 0, 0, 0, 2, 1, 0, 2, 16, 11, 8, 1, 18 (table); "arithmetic-selected" is the only account given.
3. First-moment threshold 4, 5, 6, 6, 6 against `L = 2, 1, 3, 3, 2` (L110-112), marked "(observation)".
4. `min E_0/N` "growing in both `m` and `M`" (L107-109): measured ratios, no formula.

## Construction arguments

1. The exposure half is decided by small gears: "a gear `g` has `g` translates and the `m+1` points of `X` forbid at most `2(m+1)` of them (two teeth each), so for `g > 2(m+1)` some translate always fits" (L61-62). Completed (PROVED, L150).
2. "The first half ('the points are open') is decided by the small gears alone and is what phase saturation tests; the second half ('everything between is blocked') is what makes the word rare. A counter that truncates inclusion-exclusion at a fixed depth sees the first half exactly and the second half hardly at all" (L23-27).

## Open leads

1. "the derivation needs a statement about the cover half at full depth or a different object entirely" (L162-163).
2. "For Mechanic's residue-run form of `L`: the exposure survivors `S_m` are the candidate residue-run patterns; a run statistic on the lower period measures `D_m` directly, and the two meet in the middle exactly as `D_g` and `A_kill` did in round 29." (L164-166). Not carried further here.
4. The first-moment threshold, marked "(observation)" (L110-112); nothing later in the document uses it.
5. Section 5: "Boundedness of `A_kill = L + 1` (open); requirement (D) and the tolerance route (R14/R26); Jacobsthal-type extremal problems for the two-dimensional sieve; the cost of exact zero certificates for residue-run patterns (`2^{|Y|}`, R43)" (L174-176).
6. "Not yet checked (this lane has no web access).
