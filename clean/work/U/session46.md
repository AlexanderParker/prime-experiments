# Session 46: line U, the tools tally, with line Y's map as the filter

Parent: node U of `TREE.md` ("which tools have been run on which object"). Line Y is parked at W in certificate
form (map complete: PL0, VF, P3, CK, TW); the owner's fixed-witness run is recorded in `work/Y/session45.md`.
Foreground only. One test, on the rungs 5..13.

Objects (columns of the tally):
- W, the window (q, q^2] of machine q.
- S, the twin stretch [g^2, g'^2) of row g (S2; the cards' "section of the rung g -> g'").
- H, the home period around (6 P_s)^2 (R.9.4).
- K, the walk: the path from a start to the next opening (from q^2 on the cards; L(x) on a wheel; the walk of one Q
  on line M).
- T, the turn (mQ, (m + 1)Q].

A cell is "run" with its source and result in one line, or "not run". Sources: cards by name and entry id, sessions by
number. The lookup (`lookup.py bitwise XOR mask`, `lookup.py binary digits popcount`) returns no recorded test.

## 1. The tally (tool x object)

### The six tools of node U

| tool | W window | S twin stretch | H home period | K walk | T turn |
|---|---|---|---|---|---|
| 1a. Bitwise on the gear masks (OR = struck, AND of complements = open, XOR = striker parity) | run: card theory_tree a46: in the window the XOR bit is lambda(36k^2 - 1) on squarefree columns (Omega(N_k) = 2 + depth(k)); recorded as a statement | not run | not run | run: card top_machine_3 L42 (#even = (W + prod(g - 4))/2, PROVED, 10 wheels exact), L43 (longest XOR run = the record, MEASURED 10 of 10 wheels) | not run |
| 1b. Bitwise on the binary digits of the numbers (bit strings, XOR, shift, popcount, carries) | run in digit-polynomial form: sessions 43-45, base 2: B = lambda at 74 of 91 members (rung 13), VF PROVED, h >= 0, CF; the XOR / shift algebra itself not run | not run | not run | not run | not run |
| 2. Transfer matrices | not run (on the machine's period: card matrix-formulation 10, T maps the old word population to the new gap histogram, exact at four rungs; card suppression-law g5, no finite-order Markov chain reproduces the deep runs) | run: session 41, the automaton over the gears with capacity: CA17 PROVED (g <= 17), g = 29 real path capacity-safe at gear 17; the certificate is a survivor count of the low gears | not run | run: card top_machine_8 20/4, two-state transfer matrix for the cover sum of the run census, 27 cases 0 mismatches, to d = 60 | not run |
| 3. Gap-word languages (legal words, word tree, Kleene generator, forbidden configurations) | run: card word-tree a1-a7, the word tree of the window, death rungs, fusion tree of the largest gap | run: card word-tree a8-a10, each section as a word (T or death rung), largest twin gap G_S; session 7, C11 PROVED (frame word of a stretch = a window of the 210-word) | not run | run: card walk_transforms 8(c), the smallest-striker word of the path; card kleene-generator, F(M + q') = L (x) K* (x) R (max-plus), kernel at 11 -> 13 | not run |
| 4a. Order theory: mex (least excluded offset) | not run | not run | not run | run: card top_machine_3 L30-L32, L(x) = mex of the gears' progressions, PROVED, 24,000 in-use walks 0 mismatches | not run |
| 4b. Order theory: divisibility order (saturation: the open set closed under divisors and under multiples coprime to the gears) | run: card phase_zero a6, the zone (Q, Q^2] is the slice of the period next to the origin | not run | not run | not run | run: card phase_zero V14 PROVED (phase zero iff saturated), V17 EXACT (a saturated set, TWINSIEVE, with 0 pure pairs in every turn) |
| 5. The torus (phase vectors; the sub-torus of squares) | run: card core_leftover S10 PROVED (one phasing = one position); card phase_zero a5-a6 | run: sessions 37-41, squared vectors on [g^2, g'^2): VX, VR, exact enumeration g = 5..29 (382 of 142,560 real-shaped vectors fail at 29), VL, the CRT brick PROVED | run: sessions 23, 26, 27, phases 36 P_s^2 mod k: PX PROVED, X(s), Y1 (universal island) FALSE AS STATED at s = 7..19 | run: card walk_path 17 (quadratic-residue sub-torus, density prod (g - 1)/2g); card square_vector a1-a3 (the bar) | run: sessions 35-36, WK (phases -mQ mod p stepped by -Q), SO, JR PROVED |
| 6. Generating functions | not run | not run | not run | run: card walk-transform-pole-identity b3 (the walk's transform = a pole times the opening transform, PROVED); card top_machine_3 L36-L37 (C(j) closed form, PROVED) | not run |

On the period of the machine (none of the five objects): the counting polynomial p(x) = prod (q - 2 + 2x), MEASURED 67
gear sets, 0 failures (card rule_register A90); "the generating polynomial has no phase" (card twin-prime-program 388).

### Other tools the cards and sessions name

| tool | W window | S twin stretch | H home period | K walk | T turn |
|---|---|---|---|---|---|
| 7. Fourier transform, spectrum | not run (period: card golden-spectral-gap, per-gear transform -2 cos(2 pi j u/q), PROVED) | not run | not run | run: card top_machine_3 L40-L41 (exact DFT at five wheels; full spectral support PROVED) | not run |
| 8. Quadratic characters, character sums | not run | run: card base_and_step c4 (all 33 character sums of the survivors negative at every section and modulus, MEASURED); sessions 37-38 | run: session 26 NU PROVED (stripe count from two Legendre symbols); session 29 PBm PROVED | run: card square_vector a3 (the bar); card reachability b1 (bar size, PROVED) | not run |
| 9. LP duality, covering certificates | not run | run by exact enumeration: sessions 9-10 (covering vectors 232 / 2157 / 691,714 at h = 17, 19, 29), session 37 | not run | run: card lp-duality 1-3 (a dual certificate for "no fully blocked window of width W") | not run |
| 10. The parity (Liouville sign, column sign lambda(6k - 1) lambda(6k + 1)) | run: card theory_tree a91 (the open columns of sign -1 are empty below (q'^2 - 1)/6 and sieve-indistinguishable from the open set); session 43 PL0 PROVED | run: session 45 P3 PROVED (frame-open member: prime iff lambda = -1); card base_and_step a10 (the parity set D on the section) | not run | not run | run: card phase_zero b16 (Liouville-weighted count -6,635 at (5, 10^4) against 5,376,501 charge pairs) |
| 11. Digits and carries (digit polynomial f_N, base b) | run: sessions 43-45 (CF, VF, HC; h = 2 at 125 and 275) | not run | not run | not run | not run |
| 12. Arithmetic mod the member (certificate CK through the index 6k) | run: session 45 (k = 2..47, certified = twins, 0 differences); owner's fixed-witness run, 6k < 10^4, 15 false columns | run: the same columns k = 5..47 are the stretches of rungs 5..13 | not run | not run | not run |
| 13. The size of the root (parabola coordinates; the self-similar map) | run: session 34, SM PROVED (turn -> window slice) | run: sessions 19-20, C7-2 PROVED (row g strikes only g m, m prime, in its stretch) | run: sessions 28-33, PB, NS, DT, TR, GK, LM, TL, TO PROVED | run: sessions 35-36, WK, RE PROVED | run: session 34, SM PROVED |

On the range line (none of the five objects): the next-digit law in base 15, PROVED (card range_kernel2 b43).

Counts: 13 tools (bitwise and order theory each in two forms, 15 rows), 75 cells, 34 run, 41 not run.

## 2. What each tool reads

By the CRT brick (skeleton.md section 5) a statement decided by residues mod the rows is about a whole class; only a
non-residue input (the size of the root; digits and carries; arithmetic mod the member; the parity) separates the
real vector.

| tool | reads | kind |
|---|---|---|
| 1a. Bitwise on the gear masks | the periodic masks of the rows, one residue pair per row | residues only |
| 1b. Bitwise on the binary digits | the bit string of the number, and the carries of a product | non-residue: digits and carries |
| 2. Transfer matrices | a finite state passed along the columns (gap values, cover state) or along the gears (uncovered set, capacity) | residues only |
| 3. Gap-word languages | words of gaps of the periodic machine | residues only |
| 4a. Mex | the two progressions of each row from the start | residues only |
| 4b. Divisibility order | which slice of the period lies next to the origin | non-residue: size (the origin); run, and a saturated set with no twin exists (V17) |
| 5. The torus | the phase vector | residues only (the brick is the statement on the torus) |
| 6. Generating functions | counts per period (the counting polynomial has no phase); a series in the position n reads the size, a Dirichlet series with lambda reads the parity | residues only as run; the two other forms not run on any object |
| 7. Fourier, spectrum | the transform factorises over the rows | residues only |
| 8. Quadratic characters | the squares' classes of the phases | residues only |
| 9. LP, covering certificates | phase tuples of the rows | residues only |
| 10. The parity | lambda at the member | non-residue: the parity |
| 11. Digits and carries | f_N and the carries | non-residue: digits and carries |
| 12. Certificate CK | powers modulo the member | non-residue: arithmetic mod the member |
| 13. Size of the root | (6P + j)^2 - y^2; sqrt((m + 1)Q) | non-residue: the size of the root |

Six rows read a non-residue input: 1b, 4b, 10, 11, 12, 13. Of their 30 cells 14 are run and 16 are not run. In the
order of the tally the first not-run cell of such a tool is 1b x S: bitwise patterns on the binary digits of the
members of the twin stretch.

Correction (owner, session 47). The filter of this section holds for a named origin only (the stretch after
g^2, the home period). It does not speak about the window: FW(q) (the longest struck run of the rows 5..q is
shorter than the window) is residue-only and gives a twin in the window. The residue-only rows of the tally
can therefore reach the window statement through FW; `work/S/session47.md`.

## 3. The test: bitwise on the digits x the twin stretch

### The object

Stretch of rung g (g = 5, 7, 11, 13; g' the next prime): the members N = 6k -+ 1 with g^2 <= N < g'^2, and the
interior columns k (both members in the stretch): k = 5..47 except 8, 20, 28, 40 columns. A member is frame-open when
no row below g divides it; by C7-2 a frame-open member is a prime or a strike N = g m of row g, m prime,
g <= m < g'^2/g. On the four stretches: 63 frame-open members, 52 primes and the 11 strikes 25, 35 (g = 5); 49, 77, 91,
119 (g = 7); 121, 143 (g = 11); 169, 221, 247 (g = 13).

The bit string of N is read as the polynomial beta(N) in F_2[X] (bit j = coefficient of X^j); f_N is the same string
in Z[X] (the base-2 digit polynomial of sessions 43-45), beta(N) = f_N mod 2. XOR is addition in F_2[X], a shift is
multiplication by X, XOR of shifted copies is the product in F_2[X] (the carry-less product). So the bitwise tool
carries a second machine on the same strings: its rows are the irreducible polynomials over F_2 (as numbers: 2, 3,
7, 11, 13, 19, 25, 31, ...), and row beta(p) strikes N when beta(p) divides beta(N). pc(N) is the popcount.

### Laws written before the run (proofs)

- CI, carry identity (PROVED). For N = M K: f_M f_K = f_N + (2 - X) c(X), with c(X) = sum c_j X^j and c_j >= 0 the
  carry out of bit j. Proof: the coefficient a_j of f_M f_K and the carry satisfy a_j + c_(j-1) = d_j + 2 c_j with d_j
  the bit of N, so a_j - d_j = 2 c_j - c_(j-1), the coefficient of X^j in (2 - X) c(X). Consequences:
  pc(M) pc(K) = pc(N) + c(1) (at X = 1); beta(M) beta(K) = beta(N) + X cbar(X) over F_2, cbar = c mod 2; and c = 0
  iff cbar = 0 iff the product is carry-free (the last nonzero carry is 1, since -c_t = a_(t+1) - d_(t+1) >= -1).
  Prior art: the digit sum is submultiplicative; the carry-less product is the product in F_2[X].
- CS, carry-less strike (PROVED). For N = M K with M odd: beta(M) divides beta(N) iff beta(M) divides cbar. (beta(M)
  is prime to X.) A strike of the integer machine is a strike of the carry-less machine exactly when the row's bit
  polynomial divides the carries read mod 2.
- XC, the column (PROVED). With v = v_2(k): (6k - 1) XOR (6k + 1) = 2^(v+2) - 2 and pc(6k + 1) - pc(6k - 1) = 1 - v.
  Proof: 6k = 2^(v+1) x odd; 6k - 1 has bits 0..v set and bit v + 1 clear; 6k + 1 has bits 0 and v + 1 set and bits
  1..v clear; the higher bits agree.
- X1 (PROVED). X + 1 divides beta(N) iff pc(N) is even. With XC: when v_2(k) is even exactly one member of column k
  is struck by the carry-less row X + 1 (the string of 3); a carry-less twin column (both beta irreducible) needs
  v_2(k) odd.
- SW, the parity over F_2 (prior art: Swan 1962, Stickelberger at p = 2). For beta(N) squarefree of degree n with r
  irreducible factors over F_2: r = n (mod 2) iff disc(f_N) = 1 (mod 8). The parity of the carry-less factor count
  is a character of the discriminant of the digit polynomial: Pellet's device at q = 2, on the bit strings.

### T1 (pre-registered)

Statement. On the stretches of rungs 5..13 the bit readings of a member (popcount parity; beta(N) irreducible over
F_2; the F_2 factor parity (-1)^r) do not separate the 52 primes from the 11 strikes among the frame-open members,
and the carry-less twin columns are not the twin columns.
Predictions, with numbers.
- (a) CI and CS on every split N = M K (M prime) of every composite member; XC and X1 on the 40 interior columns;
  SW on every member with beta(N) squarefree: 0 exceptions.
- (b) Carry-free strikes of row g in its stretch: exactly 119 = 7 x 17 and 221 = 13 x 17 of the 11.
- (c) Carry-less twin columns among the 40: exactly k = 10, 24, 40, the pairs (59, 61), (143, 145), (239, 241), all
  at v_2(k) odd. Twin columns: 15. Common: 10 and 40. Column 24 has both members composite (143 = 11 x 13,
  145 = 5 x 29).
- (d) Each reading takes both values on the primes and on the strikes. Instances: 25 (strike; pc 3, beta irreducible,
  parity -1), 77 (strike; pc 4, so X + 1 divides beta), 31 (prime; beta irreducible), 29 (prime; pc 4,
  beta = (X + 1)(X^3 + X + 1), parity +1).
What refutes it. (a): any exception (then the proof and the script are both rechecked). (b), (c): a different list,
which is then the record. (d): a reading constant on the 11 strikes with the other value at all 52 primes.
Child if (d) is refuted: that reading on the stretches of rungs 17..31, and its proof from CI. Child if (d) holds: the
carry polynomial c of the strikes g m of a stretch as a function of m - g, the one input the bits add to the F_2[X]
residues.

## T1 results (`session46.py`)

Members 88 (N = 6k -+ 1, 25 <= N < 289); frame-open 63: 52 primes, 11 strikes; 40 interior columns.

(a) The laws.
- CI: 67 splits N = M K, 0 exceptions (the identity, the popcount form, the F_2 form, c = 0 iff cbar = 0 iff carry-free).
- CS: 0 exceptions on the 67 splits.
- XC: 0 exceptions on the 40 columns. X1: 0 exceptions on the 88 members.
- SW: 71 members with beta(N) squarefree, 0 exceptions.

(b) The strikes of row g in its stretch.

| N = g m | bits | pc(N) = pc(g) pc(m) - carries | c (support) | beta(g) divides beta(N) | beta(m) divides beta(N) | beta(N) over F_2 (factors as numbers) |
|---|---|---|---|---|---|---|
| 25 = 5 x 5 | 11001 | 3 = 4 - 1 | X^2 | no | no | 25 |
| 35 = 5 x 7 | 100011 | 3 = 6 - 3 | X^4 + X^3 + X^2 | no | yes | 7, 13 |
| 49 = 7 x 7 | 110001 | 3 = 9 - 6 | X^4 + X^3 + X^2 + X (c_2 = c_3 = 2) | yes | yes | 7, 11 |
| 77 = 7 x 11 | 1001101 | 4 = 9 - 5 | X^5 + X^4 + X^3 + X^2 + X | no | no | 3, 59 |
| 91 = 7 x 13 | 1011011 | 5 = 9 - 4 | X^5 + X^4 + X^3 + X^2 | no | no | 91 |
| 119 = 7 x 17 | 1110111 | 6 = 6 - 0 | 0 | yes | yes | 3, 3, 3, 3, 7 |
| 121 = 11 x 11 | 1111001 | 5 = 9 - 4 | X^4 + X^3 + X^2 + X | no | no | 7, 19 |
| 143 = 11 x 13 | 10001111 | 5 = 9 - 4 | X^6 + X^5 + X^4 + X^3 | no | no | 143 |
| 169 = 13 x 13 | 10101001 | 4 = 9 - 5 | X^6 + X^5 + X^4 + X^3 + X^2 | no | no | 3, 103 |
| 221 = 13 x 17 | 11011101 | 6 = 6 - 0 | 0 | yes | yes | 3, 3, 3, 3, 13 |
| 247 = 13 x 19 | 11110111 | 7 = 9 - 2 | X^4 + X^3 | no | no | 247 |

- Carry-free strikes: 119 and 221, exactly as predicted. Both are g x 17 (17 = 10001).
- With carries, the integer strike is also a carry-less strike at 35 (by the string of 7) and 49 (by the string of 7):
  beta(35) = beta(7) beta(13), beta(49) = beta(7) beta(11). By CS the string of 7 divides cbar there.
- beta(N) is irreducible over F_2 at 4 of the 11 strikes (25, 91, 143, 247).

(c) The columns.
- beta(N) irreducible over F_2 at 32 of the 88 members: 25, 31, 37, 41, 47, 55, 59, 61, 67, 73, 91, 97, 103, 109, 115,
  131, 137, 143, 145, 157, 167, 185, 191, 193, 203, 211, 229, 239, 241, 247, 253, 283.
- Carry-less twin columns: k = 10, 24, 32, 40, with v_2(k) = 1, 3, 5, 3. The prediction "exactly 10, 24, 40" is FALSE AS
  STATED: instance k = 32, (191, 193), both strings irreducible over F_2.
- Twin columns: 15 (5, 7, 10, 12, 17, 18, 23, 25, 30, 32, 33, 38, 40, 45, 47). Common: 10, 32, 40. Column 24 is a
  carry-less twin with both members composite (143 = 11 x 13, 145 = 5 x 29). 12 of the 15 twin columns are not
  carry-less twins.
- 26 columns have v_2(k) even; at each of the 26 exactly one member is struck by the carry-less row X + 1.

(d) The readings on the 63 frame-open members.

| reading | primes (52) | strikes (11) | separates |
|---|---|---|---|
| popcount even / odd | 17 / 35 (29 even, 31 odd) | 4 / 7 (even: 77, 119, 169, 221) | no |
| beta reducible / irreducible over F_2 | 30 / 22 (29 reducible, 31 irreducible) | 7 / 4 (irreducible: 25, 91, 143, 247) | no |
| F_2 factor parity +1 / -1 | 23 / 29 (29: +1, 31: -1) | 5 / 6 (+1: 35, 49, 77, 121, 169) | no |

The F_2 factor parity equals lambda at 34 of the 63 members (29 of 52 primes, 5 of 11 strikes).

Scorecard: (a) holds; (b) holds; (c) FALSE AS STATED at k = 32, the other three columns as predicted; (d) holds. The
cell 1b x S is run.

## What the cell gives

Mechanism. A bit string under XOR and shift is a polynomial over F_2. The bitwise tool reads the residues of beta(N)
modulo the irreducible polynomials over F_2: a second machine on the same strings, with its own rows and its own
parity (SW, 0 exceptions on 71 members). The integer machine meets it through the carry polynomial alone:
beta(M K) = beta(M) beta(K) + X cbar (CI), and an integer strike is a carry-less strike exactly when the row's string
divides cbar (CS). On the stretches of rungs 5..13 that happens at 3 of the 11 strikes for row g (49, 119, 221) and at
4 for either factor (with 35).
What the tool reads, restated: residues in F_2[X], plus the carries. The non-residue input the bits add is c. No
reading that leaves c out separates the primes from the strikes of a stretch (d).
Remark (PROVED). f_N is monic in base 2, so a factorisation of f_N over Z reduces mod 2 to a factorisation of beta(N):
r(f_N) <= r_2(N), the carry-less factor count. Example: f_35 = (X^2 + X + 1)(X^3 - X^2 + 1) reduces to
beta(7) beta(13).

## Laws (register)

- CI (line U, PROVED). N = M K in base 2: f_M f_K = f_N + (2 - X) c(X), c the carry polynomial; pc(M) pc(K) =
  pc(N) + c(1); beta(M) beta(K) = beta(N) + X cbar; c = 0 iff cbar = 0 iff carry-free.
- CS (line U, PROVED). For M odd: beta(M) divides beta(M K) iff beta(M) divides cbar.
- XC (line U, PROVED). (6k - 1) XOR (6k + 1) = 2^(v+2) - 2 and pc(6k + 1) - pc(6k - 1) = 1 - v, v = v_2(k).
- X1 (line U, PROVED). X + 1 divides beta(N) iff pc(N) is even; a carry-less twin column needs v_2(k) odd.

## Where line U stands

The tally after the session: 75 cells, 35 run, 40 not run; in the six non-residue rows 15 run, 15 not run.
What the non-residue rows give so far: rows 10 and 12 give (P) for a given column (P3, CK); rows 4b and 13 give the
size, which is (S); rows 1b and 11 read "composite" from a factorisation (VF, CF) or F_2[X] residues with the carries
(CI).
OPEN, the exact statement: a tool that reads a non-residue input and gives, on one of the five objects, (P) at both
members of some column for every machine size (with (S), a twin column in every window).

## Next

In the tally's order the next not-run cell of a non-residue row is 1b x H (bitwise on the digits x the home period);
T1 shows that 1b reads the same two things on every object, F_2[X] residues and c.
Proposed next test: 12 x H, the certificate CK on the home period. Object: column i of the home period at scale s is
k = 6 P_s^2 + i, with index 6k = 36 P_s^2 + 6i. A home row p (5 <= p <= s) divides the index iff p divides i, so the
home rows' part of the index is read from the offset i alone. To pre-register then, at s = 7, 11, 13: the home-open
columns whose index has a home-row part at least the cube root of the member, certified by the home rows alone,
listed against the twins of the period.
Child of T1, registered: the carry polynomial c of the strikes g m of a stretch as a function of m - g.

Parked (owner, session 47), not closed: the line stands as above. 12 x H is not run (CK is PROVED, so
"certified = twins" on any subfamily is fixed in advance). The carry child stays on the tree, not run.
