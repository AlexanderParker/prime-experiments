# Session 74. Line S: the mirror line at the real tuple, and (J) at q = 31

Date: 2026-12-05. Owner's check of session 73: 0 differences (LineSK34Legs rebuilt alone, 19 theorems on the three
axioms; the aligned counts, inside columns, n*, exact L2, the (ii) instance and exception counts, and (ii') at
q = 29 and 31 recomputed by the owner's own code; the turn-symmetry proof read and stands).

Correction carried into this session: FW at L2 is N(L2) = 0 with the kernel window Ico 0 L2 (`FW_of_lt_two`), so
R(q) <= L2 - 1. In the class frame a run strikes the columns 1..e - 1, so FW is e <= L2 for every tuple:
- no peak ends at a fixed column > L2;
- T3 is at N = L2: no tuple strikes every fixed column of [1, L2];
- at the real tuple: n* <= L2 for every q >= 5 (q = 5: n* = L2 = 2, equality).

Owner's re-run of (ii') at N = L2: q = 29 (N = 91) 35 of 35; q = 31 (N = 115) 13 hold, 18 equal, 4 over by one.

## 0. Pre-registration (written before any computation)

### Part 1, the mirror line at the real tuple

Do the kernel laws decide it? The construction is decided by argument from `MirrorLegs`, `LineSK34Legs` and the
owner's facts M1 to M4 (prior art: the sieve of Eratosthenes, one line, not re-derived). The new steps:
- (a) At the real tuple, with z' = floor(sqrt(6N + 1)): a column n of the window zone (6n + 1 < (q + 1)^2) is aligned
  iff 6n - 1 and 6n + 1 are primes above q (`window_prime` both legs, and a prime above q is open). So T3 at the real
  tuple at N = L2 is: a twin pair (6n - 1, 6n + 1) with q < 6n - 1 and n <= L2(q). The window statement is a twin
  pair in (q, (q + 1)^2).
- The descent (new, by argument): if the real machine z'' (z'' the largest prime <= sqrt(6 L2(q) + 1)) has an
  aligned column in (t0, t0 + L2(z'')], with t0 = floor((q + 1)/6), and C(q): t0 + L2(z'') <= L2(q), then
  n*(q) <= L2(q). The column is open to the rows up to z'' and below (z'' + 1)^2, so both numbers are primes above q.
  The aligned column of machine z'' in that window is given by FW(z'') applied to one tuple: the real tuple of z''
  seen from origin t0.
- (b) Every tuple is the real tuple seen from an origin t (CRT: each row's class pair {u, u + h} is a translate of the
  real pair {-k_p, k_p}; row 5's class a is t mod 5). The run end of the tuple is the gap from t to the next aligned
  column of the real sequence. The height h(t) = min(t mod P, P - t mod P) orders tuples by the size of the numbers
  6(t + n) +- 1 at their columns. The height lemma (by argument): a landing of row p at column t + n lies on U_z (the
  columns open to the rows up to z) only if its cofactor (6(t + n) +- 1)/p is 1 or has every prime factor above z;
  so row p hits U_z more than once only if 6(h + N) + 1 >= p z+, z+ the least prime above z.
- No ordering by the row-wise distances |t mod p| alone can decide e: t = 1 and t = -1 have the same distances.
- (c) The turn symmetry adds nothing on n* beyond the pairing ±n and M1: by argument, written in section 2.

Checks (computation only of statements at small q, and of the peaks already on disk):
- K1. C(q): floor((q + 1)/6) + L2(z''(q)) <= L2(q), and z''(q) < q, for every prime 7 <= q < 400 (the written proof
  covers q >= 400). Prediction: 0 exceptions.
- K2. The descent at q = 7..31: the aligned column of machine z'' in (t0, t0 + L2(z'')] exists and is aligned for
  machine q. Prediction: 0 exceptions.
- K3. The origins of the top peaks on disk (s70_peaks_19, 23, 29.json, the listed tuples with e >= c* - 2): each
  tuple's origin t (t = u_real - u_p mod p, u_real = -6^-1 mod p; t = a mod 5) reproduces its e as the gap of the real
  sequence from t (gate, 0 differences). Prediction: every height satisfies 6 h + 1 > (q + 1)^2 (outside the window
  zone), and h/P is spread over (0, 1/2) with no concentration near 0. Refutation: a top peak in the window zone.
- K4. The distance-profile instance: at q = 11, e(1) = 2 and e(-1) = 1 (n* = 3, column 0 aligned).

Added after K1 to K4 ran, before K5 ran: the descent holds for any machine z with (i) 6(t0 + L2(z)) + 1 < (z + 1)^2
and (ii) t0 + L2(z) <= L2(q), not only for z'. The least such z, z_min(q), is near sqrt(q).
- K5. z_min(q) for q = 7..31, 97, 199, 397, 1009, 10007, with (ii) at z_min, and the descent's column at z_min equal
  to n* at q = 7..31. Prediction: z_min(q) / sqrt(q) between 1 and 3; (ii) holds at every q listed; the column
  found at z_min equals n* at q = 7..31.

### Part 2, (J) at q = 31, N = L2 = 115

Do the kernel laws decide it? No. The count reduces it to a finite exact search: at a phasing (class a, row 7 phase)
with S = sum over p > z of max_v hits(p, v, U) >= |U|, a cover needs sum over p of hits >= |U|, so every row above z
sits at a phase with hits >= max - (S - |U|), and the hits overlap in at most S - |U| columns. z = 10, the small rows
are {7}, the rows above z are 11..31.

Prediction: S, |U| reproduce the owner's count (13 hold, 18 equal, 4 over by one), and no choice of near-maximal
phases covers U at any of the 22 phasings with S >= |U|. Then T3 holds at q = 31 in every class: no tuple strikes
every fixed column of [1, 115], so FW(31) (e <= 115 for every tuple). Refutation: a cover, which would be a tuple of
machine 5..31 with e > 115 = L2(31).

The child statement, written from what (J) shows: at a phasing with S >= |U|, two rows above sqrt(N) at near-maximal
phases share a column of U.

## 1. Results of the checks (`work/S/session74.py`)

**K1, C(q).** For every prime 7 <= q < 400, floor((q + 1)/6) + L2(z') <= L2(q) and z' < q, where
z' = floor(sqrt(6 L2(q) + 1)). There are 0 exceptions; the smallest margin is 3, at q = 7. Samples:

| q | L2(q) | z' | rows up to | L2(z') | t0 | t0 + L2(z') | margin |
|---|---|---|---|---|---|---|---|
| 7 | 6 | 6 | 5 | 2 | 1 | 3 | 3 |
| 11 | 13 | 8 | 7 | 6 | 2 | 8 | 5 |
| 13 | 23 | 11 | 11 | 13 | 2 | 15 | 8 |
| 17 | 36 | 14 | 13 | 23 | 3 | 26 | 10 |
| 19 | 51 | 17 | 17 | 36 | 3 | 39 | 12 |
| 23 | 70 | 20 | 19 | 51 | 4 | 55 | 15 |
| 29 | 91 | 23 | 23 | 70 | 5 | 75 | 16 |
| 31 | 115 | 26 | 23 | 70 | 5 | 75 | 40 |
| 97 | 666 | 63 | 61 | 343 | 16 | 359 | 307 |
| 199 | 2081 | 111 | 109 | 888 | 33 | 921 | 1160 |
| 397 | 5178 | 176 | 173 | 1617 | 66 | 1683 | 3495 |

**K2, the descent at z'.** At every q = 7..31, the first aligned column of machine z' in (t0, t0 + L2(z')] is
aligned for machine q. It is exactly n*: 2, 3, 3, 5, 5, 5, 7, 7. There are 0 exceptions.

**K3, the origins of the top peaks on disk.** The gate passes: each listed tuple's origin t reproduces its e as the
gap of the real sequence from t, with 0 differences on 501, 53 and 8 tuples (q = 19, 23, 29). No tuple lies in the
window zone (6h + 1 > (q + 1)^2 for every tuple).
- q = 19: h/P is spread over (0, 1/2), with counts by tenths 96, 94, 134, 76, 101. Two of the 20 tuples at the top
  e = 25 have origins 110 and P - 135 (h/P = 0.0001). These are the real twin gap from (659, 661) to (809, 811),
  just past the window zone (which ends at column 66).
- q = 23: the top tuples (e = 34) have h/P = 0.34 and 0.49.
- q = 29: the top tuples (e = 43) have h/P = 0.186.

The prediction "outside the window zone" holds. The prediction "no concentration near 0" holds by tenths, but the top
gap of machine 19 is a true twin gap at a low height.

**K4.** At q = 11, the origins t = 1 and t = -1 have the same row-wise distances (1, 1, 1), and e(1) = 2 while
e(-1) = 1.

**K5, the least machine for the descent.** z_min(q) is the least z with 6(t0 + L2(z)) + 1 < (z + 1)^2. Its values:

| q | 7 | 11 | 13 | 17 | 19 | 23 | 29 | 31 | 97 | 199 | 397 | 1009 | 10007 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| z_min | 5 | 5 | 5 | 5 | 5 | 6 | 6 | 6 | 15 | 22 | 28 | 46 | 125 |
| z_min / sqrt(q) | 1.89 | 1.51 | 1.39 | 1.21 | 1.15 | 1.25 | 1.11 | 1.08 | 1.52 | 1.56 | 1.41 | 1.45 | 1.25 |
| t0 + L2(z_min) | 3 | 4 | 4 | 5 | 5 | 6 | 7 | 7 | 39 | 84 | 136 | 367 | 2616 |
| L2(q) | 6 | 13 | 23 | 36 | 51 | 70 | 91 | 115 | 666 | 2081 | 5178 | 18,049 | 332,303 |

At q = 7..31 the column the descent finds at z_min is n*, and it is aligned for machine q. The prediction held:
z_min / sqrt(q) lies between 1 and 3, and (ii) holds at every q listed.

## 2. Part 1: the mirror line at the real tuple, as a construction

### 2.1 The origin pair (PROVED)

Home is column 0, the pair (-1, +1), and it is open on both legs (`home_open`). The real tuple strikes row p in the
classes +k_p and -k_p, with k_p = (p + 1)/6 or (p - 1)/6 (M1). These are the column where p itself sits
(6 k_p -+ 1 = p) and its mirror image. So home is the midpoint of every row's short arc, of length 2 k_p, at once.
The real tuple is the only tuple with this symmetry (session 73).

### 2.2 The rule for a step (PROVED)

Every row's counter advances by 1 per column (session 73, `twin_cell_iff`). A column is a step of a leg when no row
is at that leg's struck value. It is aligned when every row avoids both of its struck values.

### 2.3 Where each row first lands (PROVED, M1)

Row p is silent on the columns 1..k_p - 1 and lands first at its own column k_p, on the cell holding p itself. By the
turn the same holds on -1..-(k_p - 1). So on [1, n] only the rows p <= 6n + 1 have landed.

### 2.4 How each landing relates to the last (PROVED, written)

Row p lands at column n iff 6n + 1 or 6n - 1 equals p m with m coprime to 6. So its landings are indexed by the
cofactors m = 1, 5, 7, 11, 13, ... in turn. Successive cofactors differ by 4 and 2 alternately, so successive
landings are p - 2 k_p (the long arc) and 2 k_p (the short arc) apart.

The landing with cofactor m is shared with every row r that divides m: the column is r's landing with cofactor
p m / r. A landing is unshared only when m = 1 (the own column) or when every prime factor of m is above q.

### 2.5 The target zone (PROVED)

- The prefix: every column n with 6n + 1 <= q is struck (M2). The own columns of all rows lie in n <= (q + 1)/6.
- In the window zone 6n + 1 < (q + 1)^2, a column n >= 1 is aligned iff 6n - 1 and 6n + 1 are primes above q
  (`aligned_iff_twin`, kernel K35).
- In [1, N], a row p > z' = floor(sqrt(6N + 1)) lands only on its own column or on columns already struck by a row
  up to z' (M4: the cofactor is below sqrt(6N + 1)).

### 2.6 (a): what T3 and the window statement are at the real tuple, and the descent

**T3 at N = L2 at the real tuple** is n* <= L2(q). In columns: some column of (floor((q + 1)/6), L2(q)] is aligned.
In numbers: a twin pair (6n - 1, 6n + 1) with q < 6n - 1 and n <= L2(q), that is, a twin pair in (q, 6 L2(q) + 1].
In rows:
- the rows 5..z' at their real phases must leave a column of (floor((q + 1)/6), L2(q)] open;
- the rows above z' act only at their own columns, all of them in the prefix.

The rows that still act number 7 of 8 at q = 29 (5..23), 7 of 9 at q = 31, 38 of 76 at q = 397, and the rows up
to about 1.6 sqrt(q) ln q in general.

**The window statement** (n* < (q + 1)^2/6) is a twin pair in (q, (q + 1)^2). There z' is about q and every row acts
at every landing.

**The descent (PROVED: kernel K35 together with the written C(q)).** Take q >= 7, t0 = floor((q + 1)/6), and a
machine z with:
- (i) 6(t0 + L2(z)) + 1 < (z + 1)^2;
- (ii) t0 + L2(z) <= L2(q).

Suppose the real machine z has an aligned column n in (t0, t0 + L2(z)]. Then:
- n is aligned for machine q (`first_aligned_le`, `descent_aligned`): its numbers are open to the rows up to z and
  below (z + 1)^2, so they are primes; they are above q because 6n - 1 >= 6(t0 + 1) - 1 > q;
- so n*(q) <= t0 + L2(z) <= L2(q).

The hypothesis is FW(z) at one tuple of machine z: the real tuple of z seen from origin t0.

- z = z' satisfies (i) and (ii) for every q >= 7 by C(q), so the least such z, z_min(q), exists and z_min <= z'. L2 is
  nondecreasing in the machine (ln(P/2) grows and -ln(1 - d) shrinks), so (ii) holds at z_min as well.
- z_min(q) is about 1.1 to 1.9 sqrt(q) (K5).

**C(q), PROVED for every prime q >= 7.** The claim is floor((q + 1)/6) + L2(z') <= L2(q), with z' < q.
- L2(q) >= ln(P(q)/2)/x(q) and L2(z') <= ln(P(z')/2)/x(z') + 1, where x = -ln(1 - d).
- d(q) <= d(z') gives x(q) <= x(z'). So L2(q) - L2(z') >= (theta(q) - theta(z'))/x(q) - 1, with
  x(q) <= ln(7/4) = 0.5596 for q >= 7.
- Bounds used (Rosser–Schoenfeld 1962):
  - theta(x) < 1.01624 x;
  - theta(x) > x (1 - 1/ln x) for x >= 41;
  - prod over p <= x of (1 - 1/p) > e^-gamma / ln x (1 - 1/(2 ln^2 x)).
- d(q) = prod over 5..q of (1 - 1/p)^2 (1 - 1/(p - 1)^2), with the second product at least C2/(3/4) = 0.8802.
- For q >= 400 these give:
  - d(q) > 2.428 / ln^2 q;
  - L2(q) <= 0.4186 q ln^2 q + 1;
  - z' <= 1.585 sqrt(q) ln q < q;
  - theta(q) - theta(z') >= 0.8331 q - 1.6108 sqrt(q) ln q.
- That is at least 0.5596 ((q + 1)/6 + 1) for q >= 400. The difference is 102 at q = 400 and increases from there.
- The primes 7 <= q < 400 are checked exactly (K1): 0 exceptions.

**Where Part 1 stands (OPEN).** For every q >= 7: the real machine z_min(q) has an aligned column in
(t0(q), t0(q) + L2(z_min(q))]. In numbers this is a twin pair in (q, 6(t0 + L2(z_min)) + 1]: length about
6 L2(1.5 sqrt q), against 6 L2(q) for T3 at the real tuple.
- It follows from FW at the machine z_min(q), which is about 1.5 sqrt(q), at one tuple.
- The tuple lies inside that machine's window zone, so the statement is again a twin pair in a short interval, and a
  further descent repeats the same form.
- So the mirror line at q stands on line S at a machine of size about sqrt(q). FW for every machine implies it, and
  then n*(q) <= q/6 + L2(z_min(q)), far below L2(q). With FW known at the machines up to 29 (the earlier enumerations)
  and at 31 ((J) below), the chain gives n* <= L2 at, for instance, q = 97, 199 and 397 (z_min = 15, 22, 28).

### 2.7 (b): what separates the real tuple from the tuples at c*

**Every tuple is the real tuple seen from an origin (PROVED, written, CRT).** Row p's class pair {u, u + h} is the
real pair {-k_p, k_p} shifted by t = u_real - u (mod p), with u_real = -6^-1. Row 5's class is a = t mod 5. So the
tuples are the origins t mod P. The run end of a tuple is e(t), the gap from t to the next aligned column of the real
sequence. The K3 gate reproduces every e on disk.

**The top tuples start at aligned columns (PROVED).** If column t is not aligned, then e(t - 1) = e(t) + 1. So the
maximum over all t is attained only at aligned origins: every tuple at the overall c* is the real tuple seen from the
aligned column that opens the longest gap, and the real tuple is the one seen from home.
- FW is: every gap between consecutive aligned columns of the real sequence is at most L2.
- n* <= L2 is the statement for the first gap alone.

**No ordering by the row-wise distances: FALSE AS STATED.** The statement "e is determined by the distances
min(t mod p, p - t mod p) of the rows from their own columns" fails at q = 11: t = 1 and t = -1 have the same
distances (1, 1, 1) and e = 2 and 1 (K4). The turn preserves every distance and does not preserve e.

**What does order the tuples: the height (PROVED, written).** The height is h(t) = min(t mod P, P - t mod P), the
distance of the origin from home on the whole torus. At height h the numbers at the window's columns are at most
6(h + N) + 1 in size.
- A landing of row p lies on U_z (the columns open to the rows up to z) only if its cofactor m is 1 or has every prime
  factor above z, that is m = 1 or m >= z+, with z+ the least prime above z.
- So row p hits U_z beyond its own column only if 6(h + N) + 1 >= p z+.
- If 6(h + N) + 1 < (z+)^2, every row above z hits U_z at most at its own column, as at the real tuple (h = 0, M4).
- A tuple covers E_N only if the sum of the hits of the rows above z on U_z reaches |U_z|. At low height every row
  above z contributes at most 1, so the low tuples behave like the real tuple.
- At height of order P the cofactors are large, the large rows' landings decouple from the small rows, and the large
  rows can sit at near-maximal phases on U_z. That is where the top tuples of q = 23 and 29 sit (h/P = 0.34 to 0.49
  and 0.19).

At q = 19, though, the top gap is reached at height 110, a true twin gap just past the window zone. There the large
rows still land only on shared columns, and the gap comes from the small rows alone. Height bounds what the large rows
can add; it does not order e.

### 2.8 (c): what the turn symmetry adds (PROVED, written)

The turn maps the tuple of origin t to the tuple of origin -t, and e(-t) is the backward gap from t. Its only fixed
origin is t = 0 (P is odd). At home it gives:
- the aligned columns nearest home are +n* and -n*;
- the struck runs on the two sides mirror each other;
- the step-difference palindrome (session 73).

n* depends only on the columns 1..n*. The turn carries these to -n*..-1, a disjoint set, and so places no
constraint on n*. The symmetric tuple is the real tuple, so the symmetry is M1 itself.

So the turn adds nothing on n* beyond the pairing ±n and M1.

## 3. Part 2: (J) at q = 31, N = L2 = 115

The count reproduces the owner's: at the 35 phasings (class a, row 7 phase), (ii') holds at 13, S = |U| at 18, and
S = |U| + 1 at 4.

At each of the 22 phasings with S >= |U| the search was exact. A cover must put every row above z = 10 (rows 11..31)
at a phase with hits >= max - (S - |U|), with total overlap at most S - |U|. The near-maximal phase sets per row have
1 to 14 members. The search visited 4 to 141 nodes per phasing and found **0 covers at all 22 phasings**.

**T3 at q = 31 in every class (PROVED at q = 31, an instance).** No tuple of machine 5..31 strikes every fixed column
of [1, 115]. So FW(31): e <= L2(31) = 115 for every tuple. The machine 5..31 had not been enumerated; the count with
this search decides it.

**What decides it:**
- At the 18 phasings with S = |U|, a cover needs disjoint hits. At every one of them some pair of rows is forced to
  share a column of U at every choice of near-maximal phases: 2 to 7 forced pairs per phasing, with (11, 13) forced at
  all 18.
- At the 4 phasings with S = |U| + 1, (a, row 7 phase) = (0, 3), (1, 2), (3, 4) and (4, 3), no pair is
  forced: the near-maximal sets are larger (4 to 14 phases). The search still finds no cover, so the exclusion comes
  from three or more rows together.

**The every-q form, argument first.** "Two rows above sqrt N at near-maximal phases share a column of U" is FALSE AS
STATED. Instance: q = 31, a = 0, row 7 at phase 3 (S - |U| = 1): no pair of rows is forced, yet no cover exists.
- The statement that matches what (J) shows is (J'): at every phasing with S >= |U|, the near-maximal phases force a
  total overlap greater than S - |U|. At those phasings (J') is T3 restated (ROOT).
- When S = |U| it reduces to one forced pair.
- For large q, S - |U| >= (s_big - 1)|U| grows with q and the near-maximal sets grow, so no single pair can carry it.
  Two rows above sqrt N with p p' > N share at most 4 columns of [1, N] at any phases.

## 4. The kernel: `LineSK35Descent`

`C:/dev/primes/proofs/LineSK35Descent.lean` imports `LineSK34Legs`. It has 5 theorems: `open_of_prime_gt`,
`descent_open`, `descent_aligned`, `aligned_iff_twin`, `first_aligned_le`. Built alone with one thread: 0 errors and
0 warnings at the first build.

Audit (`LineSAxioms.lean`, regenerated): 495 theorems in 38 files, 0 sorryAx, 0 errors. The 5 new theorems use
propext, Classical.choice and Quot.sound. Output: `work/S/session74_axioms.txt`.

The wording corrections (e <= L2, T3 at N = L2) were made in session72.md, session73.md, STATE.md and TREE.md. No
new run was made for them.

## 5. The ledger of line S, sessions 50 to 74

Kinds: K = kernel; KH = kernel with hypotheses (each named); W = written only; N = computed.

| session | PROVED entry | kind | where; the hypotheses |
|---|---|---|---|
| 50 | size form of M; the class machine; the columns at the mirror centre | W | |
| 50 | EL'(q) at 5..13; S2(q) at 5..29 | N | enumerations |
| 51 | D | K | `LineSK3LemmaK.D_product` |
| 51 | D1 | K | `LineSK9Pairs.D1_tooth`, `D1_twin` |
| 51 | PH0; the need identity; R1 | K | `PH0`, `PH0_phase`, `need_identity`, `R1` |
| 51 | E | KH | `E_bound`; hypothesis NoShare(up; S, {y}) |
| 51 | E, run form (up = the rows above 3L + 1) | K | `LineSK17RunE.E_run_twin`, `E_run_tooth`; NoShare derived from `twin_one_each_sharp` (exact: `sharp_example`) |
| 51 | the forms of the hazard | W | |
| 51 | N(L) even (L >= 1) | K | `LineSK22Even.Nwin_twin_even`, `Nwin_le_one` (rows p >= 5; primality and coprimality not used) |
| 51 | the first lap, N(q) <= rho P for q > 10^7 | N | C_q < 1.4174 and the two estimates of Rosser and Schoenfeld |
| 52 | OnePrimeWalk | K | `OnePrimeWalk.lean` |
| 52 | C0 | KH + N | `C0_conditional` (the two Rosser–Schoenfeld bounds) for q >= 101; q <= 97 by the table |
| 52 | M1 one tooth with its exact sum; L d^2 | K | `M1_exact`, `M1_le`, with `pair_tooth` |
| 52 | the closed form of the shortfall (g / phi(g)^2) | W | |
| 52 | the pairs a multiple of r apart at most 1/r | K | `M1_multiples` |
| 52 | E C(X, 2) = sum (L - j) P(0, j open) | K | `LineSK18PairSum.choose_two_tooth` (rows p > 0); `choose_two_mean` for any shift-invariant pair law |
| 52 | Var X <= L d (1 - d) | KH | `ranges_sum` with `M1_le`; hypothesis: the variance identity (its pair part is now `choose_two_tooth`; E X^2 = E X + 2 E C(X, 2) and E X = L d not assembled) |
| 52 | C1 two teeth | W | |
| 52 | C2 | K | `C2_le`, `C2_ge` |
| 52 | GF at L <= 46 and L <= 10, every q | KH + N | C2 (K) on the machines of the rows below L/2 (one tooth) or up to 3L - 2 (two teeth), whose GF is the integer certificate (N) |
| 52 | C3; PAIR(1) | K; KH | `C3_window`, `C3_mean`; `PAIR_one` with the hypothesis E N_2 = (L - 2r) P(0, 2r) (E C(X, 2) now K) |
| 53 | (I1), (I2) | K | `I1`, `I2`, `I1_gen` |
| 53 | OS gives SB, TS; TS gives GF; SB gives the exponential form | K | `OS_gives_SB`, `OS_gives_TS`, `TS_gives_GF` (mean, mass, d < 1), `SB_gives_exp` |
| 53 | B2: OS through an easy row | K | `OS_easy` (d >= 0, |V| <= L) |
| 53 | B2: an independent row; one period (TS and OS) | K | `indep_T`, `indep_TS`, `period_T`, `period_TS`; coefficients `LineSK16Coeff.period_Tk`, `period_OS` (A = d P, A <= P, the law moved up by A), `indep_OS` (the thinning G_b(z) = G_a(theta + (1 - theta) z)) |
| 53 | OS at L <= 58 (one tooth), L <= 10 (two teeth), every q | KH + N | the easy-row step K; OS on 2..5 and 2..7 K on the machine (`os_2_3_5_machine`, `os_2_7_machine` through `osAt_link`); 2..11 to 2..23 and 5..5 to 5..23 N |
| 53 | B3: the recursion of T through any row | K | `T_any_row` |
| 54 | theorem A; G_q(z) >= (1/P_y) z^(delta X_y) | K | `theorem_A_exact`, `theorem_A_bound`, `theorem_A_starts` |
| 54 | the gate in closed form | K | `gate_binomial`, `gate_binomial_at`, `gate_exp`, `gate_exp_at`, `K_ge_dI` |
| 54 | the step of rho (band factor) | K | `LineSK23DeltaRho.Phi_step` (r prime, the rows below primes other than r), `rho_step` (L > 0, Phi(L) != 0) |
| 54 | lemma K; theorems F, Z | K | `K_left`, `K_right`, `theorem_F_tooth`, `theorem_Z_tooth` |
| 54 | the instance of Z | KH + N | `exceeds_of_Z_tooth`; the count C and the product bounds |
| 54 | B2: the chain frame, tilt map, base | K | `tilt_map`, `tilt_one`, `row_two_base`, `chain_le` |
| 54 | (I3); the chain identity of the step law; the closed form of Delta_2 | K | `I3`; `delta_chain`, `delta_step`; `LineSK23DeltaRho.delta_two` (every z), `delta_two_tilt` |
| 54 | B3: D through an easy row; DK passes an easy row | K | `D_recursion`; `DK_easy` (P(Y = 1) = d on M) |
| 54 | DK: independent row; one period | K (period); KH (independent) | `period_Dk`, `period_DK`; `indep_NC`, `indep_D`, `indep_DK` (hypotheses: the share of the next column of both laws, the thinning of both) |
| 54 | NC at L <= 57 | N | DK cells on B_L and the gap tables |
| 54 | B4: D through any row | K | `D_any_row` |
| 55 | B1: which classes exceed which statement | K | `exceed_GF_iff`, `exceed_EXP_iff` (theta >= 0), `Z_LEM_necessary` |
| 55 | B2: Proposition R | K (a); KH + N (b) | `PropR_a`; `rho_lower` (the bounds of pi and of d_y), `PropR_b_LEM`, `PropR_b_GF_EXP`; the range of g and the grid N |
| 55 | B2 (c): kappa >= 0.895 exceeded | N | sieve counts and product bounds |
| 55 | B4: the row step with a cut share; the bound of E SH | W | |
| 56 | theorem A_R; the identity of a band; Z_B; B6 | K | K2, K6, K4, K5 theorems |
| 56 | the two-term bound | K | `bonferroni_count`, `two_term`, `abel_blocks`, `abel_bound`, `block_majorant`; its instances N |
| 56 | theorem B; the instances of B2 to B4 | W + N | Rankin, the bounds of pi, theta and the product |
| 57 | A2_R; the gate with twin products | K | K2 theorems with `twinRow` |
| 57 | lemma K2; theorem Z2 | K | `tail_twin`, `twin_one_each`, `theorem_Z_twin` |
| 57 | the instance of Z2 | KH + N | `exceeds_of_Z_twin`; C = 20,410,209 and the product bounds |
| 57 | the band identity in two teeth; the four-case count | K | `band_twin`; `four_case` (y1 <= y2, 6L + 1 below the squares) |
| 57 | theorem B in two teeth | W + N | as theorem B |
| 59 | the twin covering of the aligned classes below independent | N | 51 cells |
| 60 | F3: the class average and the reduction | K | `LineSK15Classes.class_average`, `exactC_eq_c`, `F3_reduction`, `F3_period`, `F3_twin`, `exists_class_above` |
| 60 | GF of the row 5 alone, every L, every z >= 0 | K | `row_five_base` |
| 60 | GF of the rows 5, 7 at L <= 200 at the tilts | N | exact rationals |
| 60 | D_f <= 0 at every class of y = 5, 7, every L <= W | N | 5..19 to 5..29, the chain gated against the runs count |
| 60 | R_i + U_i <= 0 at every column (mu^U_i >= delta) | K | `LineSK20Chain.muU_twin` (rows p >= 2; any class, any column, any marking of the old rows), from `harris`, `monP_cover`, `Elev_chain_ge`, `chain_ge`, `muU_ge` |
| 61 | the twin lemma at L from D_f <= 0 at the five classes of the row 5 | K | `LineSK19Compose.twin_from_row5` (rows prime, distinct); `Nwin_row5` |
| 61 | below one start: lemma at L = N(L) = 0 = every class empty = D_f <= 0 at every class | KH | `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`; hypothesis P (1 - d)^L < 1 |
| 61 | a class with a start left has D_f > 0 | KH | `class_left_above` (`c_ge_inv`, `class_pow_le`); hypothesis P (1 - d)^L < 1 |
| 61 | the per-class form of FW at W | KH | `FW_classes_C0`; hypotheses: the two bounds of Rosser and Schoenfeld, q >= 101 (as `C0_conditional`) |
| 61 | the rows above 3L + 1 cover at most independently (the rest of the split >= 0) | K | `LineSK21Split.rest_nonneg` (big rows prime, p >= 5, p >= 3L + 2) |
| 61 | the prefix slack s_f(i) >= 0 along every class of y = 5, 7 | N | 5..19 to 5..29, gated against the runs count |
| 61 | every drop of s_f at y = 5 covered by the gains of the earlier columns sharing a class or a phase with it (T1h) | N | 57 spending columns on 5..19 to 5..29, 0 exceptions |
| 62 | a drop needs a link: no phase on c and an earlier column gives mu >= delta | K | `LineSK24Link.no_link_no_drop` (any rows, any phases; no primality) |
| 62 | T3h (each gain paid once, forward, by a linked row) gives s_f >= 0 at every prefix | K | `t3h_prefix` |
| 62 | T3h on the five classes of the row 5 | N | 5..19, 5..23, 5..29, 57 drops, 0 exceptions (maximum flow and oldest-first) |
| 62 | N(L) <= P (1 - d)^L < 2 gives N(L) = 0; N does not increase with the window; FW from the lemma at one L <= W | K | `FW_of_lt_two`, `Nwin_anti`, `FW_two` (rows p >= 5, L >= 1) |
| 62 | the C0 form with the factor 2 | K | `lt_two_of_rate` |
| 62 | the lemma at L is D_f <= 0 at the five classes, below two starts | KH | `FW_iff_classes_two`; hypothesis P (1 - d)^L < 2 |
| 62 | the least L with P (1 - d)^L < 2 | N | 51, 70, 91 against W = 57, 84, 135 (q = 19, 23, 29); table q = 5..131 |
| 63 | the class covering does not depend on the order of the chain (H1) | K | `LineSK25Order.chainProd_eq`, `chainProd_order` (every row with a phase, every prefix with a start left), `c_empty`, `telescope` |
| 63 | negative windows of a row-5 class need the row 7 (link distance 2) | N | 587 sets F of primes 7..53, prod F <= 2e5: 225 of 225 sets with the row 7, 0 of 362 without |
| 63 | an order with every prefix >= 0 exists iff the window is >= 0 | N | the test family, 176 of 176 windows, exact subset search |
| 63 | the greedy order keeps every prefix >= 0, and T3h holds in it | N | the test family, 176 of 176 (recorded as computed) |
| 63 | every negative window has a free row p > L (H2) | N | 677 of 677; 3 of 14,900 windows with every free row p <= L |
| 64 | at L >= p every phase of the row p strikes two columns of the window | K | `LineSK26Real.twin_two_strikes` (p prime, p >= 5), with `six_ne_zero`, `two_ne_zero_zmod` |
| 64 | at L >= q no row reaches 3L + 2 (the rest of the split is empty) | K | `no_rows_above` |
| 64 | the comb sum of C1 split by the part of g on the rows above L | K | `comb_split` |
| 64 | both groups of the split <= 0 (H_1: the rows <= L alone; H_rest) | N | every L <= 250, every prime q in [L, 3L + 1], 10,812 cells, 0 exceptions |
| 64 | at L >= q the link losses of a class stay below its R + U gains (Lambda <= G, losses / G <= 0.784) | N | 5..19, 5..23, 5..29, every alive L >= q, 136 cells, 0 exceptions |
| 64 | every class of the row 5 empty below the factor-2 L | N | from L = 25, 34, 43 against 51, 70, 91 (q = 19, 23, 29); 24 and 33 gated by the direct sieve |
| 65 | the longest struck run of 5..19, 5..23, 5..29 is 24, 33, 42 | N | the open columns built by the Chinese remainder theorem over the whole period |
| 65 | U1: 1 - mu_k <= (1 - mu^U_k) + beta_k, the loss at a linked column at most the share on a linking phase | K | `LineSK27Death.union_core`, `union_bound` (any rows under `RowOK`, `FreshInv`), `union_twin` (rows prime >= 5; old rows with their phases on c striking E), with `rowOK_chain`, `allOK_twin`, `freshInv_cover` |
| 65 | the death move: at a column every alive tuple leaves open, every one-row move onto it opens a pin of that row | K | `death_move` (valid tuples), `strike_has_row`, `valid_set`, `opn_set_hit`, `opn_set_pin` |
| 65 | two teeth: a phase is fixed by one column in each of its classes; the other phases on one class are the neighbours f -+ 3^-1 | K | `twin_rigid`, `twin_neighbour_minus`, `twin_neighbour_plus` (p prime >= 5) |
| 65 | the law of the death (X(c) iff the class survives c; the class dies where Y(c)) | K + W | the parts above; the assembly over tuples written |
| 65 | rigidity is kept as the window grows; a rigid tuple dies at its own first open fixed column | W | |
| 65 | at the death every row has a pin at a non-link distance; every alive tuple rigid on 5..23, 5..29 | N | 1,275, 66, 35 pairs; 11 of 11, 5 of 5 tuples (1 of 255 on 5..19) |
| 66 | U1 in two teeth with K20's old marking: no hypothesis beyond the rows prime >= 5 | K | `LineSK28Rigid.oldOK_of_old`, `union_twin_old` (with `twin_hit_shift`) |
| 66 | a one-row move keeps E struck iff the new phase strikes every pin of the row | K | `move_keeps_iff` (with `opnOff`, `opn_set_eq`) |
| 66 | the death law over tuples: the class dies at c iff no valid alive tuple has a one-row move onto c keeping E struck; iff every such move misses a pin | K | `death_iff`, `death_iff_pins` (any rows) |
| 66 | alive and pins persist as the window grows; a rigid row has no move at any larger window | K | `alive_mono`, `pin_persist`, `rigid_persist` |
| 66 | two teeth: the row strikes c iff c is congruent to one of its two pins; the phase is the only one on both pins; a rigid tuple has no alive one-row neighbour | K | `twin_hit_pins`, `rigid_phase_unique`, `rigid_no_move`, `rigid_isolated` (p prime >= 5) |
| 66 | a rigid tuple ends its run at the first fixed column congruent to no pin modulo its row | K | `rigid_run` (with `opn_iff_rows`); check 17 of 17 |
| 66 | the placement in first-pin order holds at every step where g_k is a pin | W | section 2.3 |
| 66 | at the death the rigid point lies 2 to 7 columns before c*; the pins are 83 to 92 per cent of E | N | 17 rigid tuples on 5..19, 5..23, 5..29 |
| 67 | the mirror walk on the leg e, one proof for both legs, no factor step: home open; the mirror image 6P + e of the other leg's home on the leg e and open; the first stop at a column at most P; an open number below (q + 1)^2 a prime above q | K | `MirrorLegs.leg_walk` (`home_open`, `mirror_home`, `first_stop`, `window_prime`) |
| 67 | the landing of a leg below (q + 1)^2 iff a prime of that leg in (q, (q + 1)^2); one leg lands by Bertrand; both legs land for 5 <= q < 788537 | K | `lands_iff_first`, `lands_iff_prime`, `one_leg_lands`, `both_legs_land_upto` |
| 67 | the pair shift: row p strikes the right cell at n iff the left cell at n + h_p; the version n - h_p false | K | `shift_law`, `shift_minus_false` |
| 67 | a row leaves both cells of a column open iff the columns since its last left strike are neither 0 nor p - h_p | K | `twin_cell_iff` (p prime >= 5); check 0 of 412 columns |
| 67 | row 5 strikes a cell next to every twin column, by the class mod 5; two neighbouring twin columns start at n = 2 mod 5 | K | `twin_neighbour_five`, `quad_class_five`; check 0 of 112 twins |
| 67 | the columns h_p back from a right strike and h_p on from a left strike are free of the row on both legs | K | `back_column_free`, `fore_column_free` |
| 67 | the gap words of the twins on 5..5 to 5..29: equal stops 0.471, alternation 0.226, one-row blocks 0.596 to 1.0 | N | 104 gaps, 112 twins |
| 68 | (e) of the mirror walk for every q >= 5: the first stop of each leg in the window and a prime above q | KH | `MirrorLegs.leg_walk_lands` (hypothesis `LegsLand`; prior art Breusch 1932) |
| 68 | (e) for 5 <= q < 788537 | K | `MirrorLegs.both_legs_land_upto` |
| 68 | the one-class move: a row pinned in one class keeps every pin at the neighbour phase f - h or f + h; the tuple has an alive one-row neighbour | K | `LineSK29Move.one_class_move`, `one_class_neighbour` (with `twin_hit_minus_move`, `twin_hit_plus_move`, `not_dvd_h`) |
| 68 | the placement law at the pin steps | K | `placement_pin_step` (any rows, any linear order) |
| 68 | a rigid tuple of m twin rows has 2m distinct pins: 2m <= \|E\| | K | `pins_card` (with `opnOff_other`) |
| 68 | every run ends at the class death or before | K | `dies_ends` |
| 68 | a tuple rigid at r: e - r <= c*(a) - f_2m(a) | W | section 4, steps 1 to 4 (from `rigid_run`, `dies_ends`, `pins_card`) |
| 68 | a tuple rigid at r ends its run before r + q; at most three struck fixed columns after r | N | every tuple of every class on 5..19, 5..23, 5..29: 91 tuples with a rigid point, e - r0 at most 2, 5, 7, 0 exceptions |
| 69 | the window of a rigid tuple: a column is open iff it is congruent to no pin; the run ends at the class death c or before; 2m <= \|E\|; r is at least the 2m-th fixed column | K | `LineSK30Window.rigid_window` (valid tuple, a pin in each class over E = {x in Fx \| x <= r}, the class dying at c; no alive hypothesis) |
| 69 | at a class death every row of every valid alive tuple has a pin, and each phase of the row on c misses one | K | `death_row_pinned` (with `twin_phase_on`) |
| 69 | every column has a phase of the twin row on it (p prime, p >= 5) | K | `twin_phase_on` |
| 69 | a non-rigid tuple's one-class neighbour ends its run at or after the tuple's own end | K | `one_class_neighbour` with E = the fixed columns below e; 0 exceptions in 1781 + 47 moves |
| 69 | the neighbour passes e iff e is congruent to the moved row's new residue (u - h after an A-move, u + 2h after a B-move); passing e it ends at c* | N | every tuple with e >= c* - 2 on 5..19, 5..23, 5..29 (120 neighbours pass e, all to c*) |
| 69 | a tuple with a rigid point strikes at most R2 fixed columns after r0 (T2) | N | 91 tuples on 5..19, 5..23, 5..29, 0 exceptions; no map (section 2.3) |
| 70 | N1: a tuple with a row pinned in one class over the fixed columns below e has a valid one-row neighbour u' != f striking all of them, open only at e or later | K | `LineSK31Peak.neighbour_end_ge` (no hypothesis that the tuple strikes those columns) |
| 70 | the peak law: every row of a peak has a pin below e, and every phase of that row on e misses one of its pins | K | `peak_row_pinned` (`IsPeak`, `EndsAt`) |
| 70 | a peak of m rows has m distinct pins: m <= \|E\|, e at least the (m+1)-th fixed column | K | `peak_card` |
| 70 | every run end is at most the end of some peak; the walk along moves that pass e terminates | KH | `exists_peak_above` (hypothesis: every valid tuple leaves some column of the finite set Fx open), with `exists_end` |
| 70 | in a class dying at c, every tuple ending at c is a peak and every run end is at most c: c* is the largest peak end | K | `death_peak` |
| 70 | a tuple ending at e is a peak iff every row is pinned and every row pinned in one class only has its new residue (u - h, u + 2h) off e | W | section 1, from `move_keeps_iff` (gates (c), (d): 8080 covers and the peaks at c* - 1, c* - 2 checked by the definition) |
| 70 | the least peak end is the (m+1)-th fixed column, and every least peak is an exact partition (one pin per row, k = m) | N | all 15 classes of 5..19, 5..23, 5..29 |
| 70 | the peaks: 5529, 41,730, 400,634; rigid share 0.054, 0.067, 0.015 per cent; mode of k is m - 1 | N | every peak of 5..19, 5..23, 5..29 by the cover search from the pins |
| 70 | on 5..29, c* - 1 (classes 0, 1) is struck by row 13 alone in class A for the one tuple alive there | N | session 65 tuples; `work/S/session70a.py` |
| 71 | the peak test: a valid tuple ending at e is a peak iff every row has a pin below e and every row with all pins in one class has its new residue off e | K | `LineSK32PeakIff.peak_iff` (h_p with p \| 3h - 1), with `one_class_onto`, `hit_zmod`, `exists_shift` |
| 71 | a row pinned in both classes has no phase on e whose move keeps E struck | K | `both_pinned_passes` |
| 71 | in a class dying at c, every run end lies below the end of a pinned tuple ending at c or before, and every tuple ending at c is pinned: c is the largest end of a pinned tuple | KH | `cstar_pinned` (hypothesis: every valid tuple leaves some column of Fx open) |
| 71 | a peak is a local maximum of the run end under one-row moves | K | `peak_local_max` |
| 71 | a one-row neighbour that ends below the tuple's end is never a peak; two peaks with different ends are never one-row neighbours | K | `no_descent` (with `opnOff_of_opn`) |
| 71 | at a peak, D (the columns struck twice or more) <= the fixed columns in [f_{m+1}, e) < e - f_{m+1} for e >= f_{m+1} + 2 | W | section 4, from `peak_card` |
| 71 | the peaks at c* on 5..23 and 5..29 (and at c* - 2) have D = 2 to 4, and every such column is the residue repeat of a pin | N | 11 + 26 and 5 + 3 peaks; on 5..19, 205 of 255 and 189 of 246 |
| 72 | F1: five consecutive terms of a progression of difference p coprime to 5 hold exactly three fixed columns; of k terms at most 3 floor(k/5) + min(3, k mod 5) | K | `LineSK33Budget.block_three`, `fixed_ap_blocks`, `fixed_ap_le` |
| 72 | the strike identity: when E is struck, the strikes summed equal \|E\| + the sum over E of (mult - 1) | K | `strike_identity` |
| 72 | the bare count: if s(q) < 1 then e - 1 <= (4 + 6m)/(1 - s(q)); 218 and 582 at q = 19, 23, above L2 = 51, 70 | W | section 1, steps 1 and 2 |
| 72 | O >= (pair coincidences) - (triple coincidences) in E; a pair forces at least 3 floor(floor(N/(p p'))/5) fixed coincidences per class, none when p p' > N | W | section 1, 3b (from `fixed_ap_blocks` with difference p p', and mult - 1 >= C(mult, 2) - C(mult, 3)) |
| 73 | A2: the turn n -> P - n exchanges the legs; the aligned columns are symmetric about P/2 | K | `LineSK34Legs.leg_swap`, `leg_swap'`, `aligned_swap` |
| 73 | equal steps at the mirror; k_L(P) = k_L(n - 1) + k_R(P - n) + 1 and its mirror; D(P - n) = D(n - 1); the steps at P - a for aligned a | K | `window_swap`, `steps_mirror`, `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`, `mirror_steps_aligned` (1 <= n <= P) |
| 73 | an aligned column strictly inside (0, P), t P/5 = 2 mod 5; the first aligned column n* exists, n* < P; k_L(n*) + k_R(n*) <= n* + 1 | K | `aligned_inside`, `first_aligned` (q >= 5), `steps_first_aligned` |
| 73 | n* is the run end of line S's real tuple (class a = 0, real phases), so FW(q) implies n* <= L2(q); the real tuple is the only tuple symmetric under the turn | W | section 2.5 |
| 73 | the averaging identity: sum over v of hits(p, v, U) = 2 \|U\| for every row p > z, so the sum of the row maxima is at least s_big \|U\| | W | section 3.2 |
| 73 | T3 at q = 29 by count: at all 35 phasings of the rows up to z the row maxima above z sum below \|U\| (instance) | N | section 3.2 |
| 74 | in the window zone (6n + 1 < (q + 1)^2) column n >= 1 is aligned iff 6n - 1, 6n + 1 are primes above q; a column aligned for a machine z with its numbers above q and below (z + 1)^2 is aligned for q | K | `LineSK35Descent.open_of_prime_gt`, `descent_open`, `descent_aligned`, `aligned_iff_twin`, `first_aligned_le` |
| 74 | C(q): floor((q + 1)/6) + L2(z') <= L2(q) and z' < q, z' = floor sqrt(6 L2(q) + 1), every prime q >= 7 | W | section 2.6: Rosser–Schoenfeld bounds for q >= 400; exact check 7 <= q < 400, smallest margin 3 |
| 74 | the descent: if the real machine z (6(t0 + L2(z)) + 1 < (z + 1)^2, t0 = floor((q + 1)/6)) has an aligned column in (t0, t0 + L2(z)], then n*(q) <= t0 + L2(z) <= L2(q); FW at z_min(q) (about 1.5 sqrt q) at one tuple implies the mirror line at q | W | section 2.6 (K35 and C(q)) |
| 74 | every tuple is the real tuple seen from an origin t (CRT); e(t - 1) = e(t) + 1 at a non-aligned t, so the overall c* is attained only at aligned origins; the turn adds nothing on n* beyond ±n and M1 | W | sections 2.7, 2.8 |
| 74 | the height lemma: at height h, row p hits U_z beyond its own column only if 6(h + N) + 1 >= p z+ | W | section 2.7 |
| 74 | T3 at q = 31, N = 115, every class: (ii') at 13 phasings, exact near-maximal search with 0 covers at the other 22; FW(31) (instance) | N | section 3 |

FALSE AS STATED this session:
- "e is determined by the row-wise distances of the origin from the rows' own columns": q = 11, t = 1 and t = -1,
  distances (1, 1, 1), e = 2 and 1.
- "two rows above sqrt N at near-maximal phases share a column of U": q = 31, N = 115, a = 0, row 7 phase 3
  (S - |U| = 1, no pair forced, no cover).
Withdrawn: session 73's "n* < L2(q) at q = 5" (the target is n* <= L2(q), equality at q = 5).

## 6. Where line S stands

PROVED in the kernel this session: `LineSK35Descent` (5 theorems): the window zone at the real tuple and the descent.
The kernel holds 495 theorems in 38 files, on the axioms propext, Classical.choice and Quot.sound or fewer.

The mirror line at the real tuple stands at: for every q >= 7, the real machine z_min(q) (about 1.5 sqrt q) has an
aligned column in (t0(q), t0(q) + L2(z_min(q))]. OPEN. It follows from FW at the machine z_min(q) at one tuple, and
it gives n*(q) <= L2(q).

T3 holds at q = 31 (FW(31)), by the count and an exact search.

Step 3 for every q stands at (J'): at every phasing with S >= |U|, the near-maximal phases force a total overlap
greater than S - |U|. This is T3 restated (ROOT). At S = |U| it is one forced pair; at S = |U| + 1 (q = 31) three
or more rows act together.

The twin line stands at FW(q). OPEN.

## 7. Next test

(K), pre-register first: at the 4 phasings of q = 31 with S = |U| + 1, the least sets of rows above z whose
near-maximal choices force a total overlap of 2 or more, or leave a column of U unreachable. Then, argument first:
- write the mechanism in the rows' own terms (U is periodic mod 35, so a row's near-maximal phases depend on its
  residue mod 35 and its h);
- write the every-q statement it suggests.

## 8. Prior art

M1 to M4 and the window-zone rule are the sieve of Eratosthenes. The descent (a Jacobsthal-type bound at a machine
of size about sqrt(x) gives a twin pair in a short interval after x) is the standard link between Jacobsthal's
function and prime gaps. The explicit bounds are Rosser and Schoenfeld (1962).
