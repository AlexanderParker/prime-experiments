# Session 49, line S: the corrected step statement EL'(q), by the number of hits

2026-11-27. Script: `session49.py` (parts F, SL, X). Third session of the gate set at session 47.

Wording from this session on (owner): an attempt on a statement is an approach; a machine or comb that breaks a
statement is an exception; an old opening that lies on the comb is a hit. Kernel names stay as they are.

The machine: column c is struck by row p (a prime, 5 <= p <= q) iff p divides 6c - 1 or 6c + 1, i.e. c = +-u_p
(mod p), u_p = 6^(-1) mod p; the two teeth of row p stand a_p = 2 u_p = 3^(-1) (mod p) apart. An opening is a column
no row strikes. F(q) is the largest gap between consecutive openings, F_k(q) the largest sum of k consecutive gaps.
E_q(a, n) is the longest stretch between two openings whose interior openings (the hits) all lie on a comb
{x, x + a} + nZ.

## 0. Corrections taken

- EL(q) as stated in session 48 ("for every lap n > q and every a, E_q(a, n) <= F(q) + n") is FALSE AS STATED at
  q = 29: lap 30, a = 7, E = 77 against F + n = 73 (owner's run F; checked in section 6). "Prime lap or not" reads
  from now on "any lap that shares no prime factor with an old row". session48.md, TREE.md, STATE.md corrected.
- The session 48 prediction "the tightest words hold a gap equal to q" is true at q = 23 and FALSE AS STATED at
  q <= 13 (owner's run E: 2, 1, 2 at q = 5; 5, 1, 5 at q = 7; 5, 6, 5 at q = 11; 7, 5, 11 at q = 13).

## 1. Owner's runs (recorded as the owner's)

E. EL on every lap q < n <= 2 F(q). q = 17: 252 combs; q = 19: 535; q = 23: 1024; 0 exceptions. With the argument
   for n > 2 F(q) (session 48, read by the owner: holds), EL(q) holds at every lap for q <= 23. Words within 3 of the
   bound: q = 5: 2, 1, 2 and 2, 2, 1 (lap 6); q = 7: 5, 1, 5 (laps 8, 9) and 3, 2, 5 (lap 8); q = 11: 5, 6, 5
   (lap 12); q = 13: 7, 5, 11 (laps 14, 15) and 7, 5, 11, 2 (lap 16); q = 17, 19: none; q = 23: 5, 23, 4, 23, 5
   (lap 27) only.
F. EL(29) on the laps 30..86 (machine 5..29, full period, 214,708,725 openings; F = 43, F_2 = 55, F_3 = 65; 1639
   combs). One exception: lap 30, a = 7, E = 77 against 73; the stretch o_0 = 289,373,950, gaps 28, 7, 23, 7, 12
   (open columns at offsets 0, 28, 35, 58, 65, 77). Lap 30 is a multiple of row 5; the interior openings are
   3, 0, 3, 0 mod 5, both open classes of row 5 on that comb, so row 5 strikes no tooth position of the comb. Every
   other lap holds: closest -9 (lap 31, a = 3, E = 65 = F_3) on the 24 laps that share no factor with a row;
   closest -10 (lap 35) on the other laps that share one.
G. Hits needed. In run C the 23 exceptions first pass the bound at 2 hits (1 step: (7, 11, 13, 17, 19) + 5, 18
   against 17), 3 hits (7 steps), 4 hits (11 steps), 5 hits (4 steps); none at 1 hit. The lap-30 stretch and the
   tight word of 23 have 4 hits. On the 120 steps with the new row on top the closest margins are -6, -4, -14 at
   1, 2, 3 hits.
H. Chains with one or two hits lie on a comb at every lap (x = the first hit, a = the gap between the two hits). So
   EL at a lap n contains F_2(q) <= F(q) + n and F_3(q) <= F(q) + n, statements about sums of consecutive gaps of
   one machine. Measured: F_2 = 4, 7, 11, 16, 25, 31, 39, 55 and F_3 = 5, 11, 16, 23, 28, 35, 50, 65 at q = 5..29.

## 2. Pre-registration: check of run F (test 1)

- Statement. (a) The columns 289,373,950 + j, j = 0..77, of the machine 5..29, taken from the definition (which
  rows divide 6c - 1 or 6c + 1), are open exactly at j = 0, 28, 35, 58, 65, 77. (b) With the comb routine of
  session 48: at lap 30, E(7, 30) = 77 and every other tooth distance has E <= 73; at lap 31 the largest E is 65,
  at a = 3.
- Gates. The machine 5..29 has 214,708,725 openings, F = 43, F_2 = 55, F_3 = 65. The routine, run in segments for
  memory, equals the cyclic routine of session 48 on the machines 5..19 (laps 5..40) and 5..23 (laps 24, 25, 27,
  30, 31, 35). E(10, 31) = F(31) = 58 (the ladder value: 31 = 6 * 5 + 1, tooth distance 10).
- Prediction: 0 differences from the owner's numbers.
- What refutes: any difference. Child then: the differing stretch column by column.

## 3. The statement EL'(q)

EL'(q): for every lap n > q that shares no prime factor with a row 5..q, and every tooth distance a,
E_q(a, n) <= F(q) + n.

Two hypotheses, each measured necessary.
- H1, the lap is above every old row. Without it: run C (23 exceptions, new row 5 or 7 under old rows up to 19) and
  the laps n <= q of the session 48 table.
- H2, the lap shares no prime factor with an old row. Without it: run F (lap 30 = 6 * 5 at the machine 5..29).
Both hold for the next prime row q', so EL'(q) contains the step F(q') <= F(q) + q'.

The laps EL' admits. Between q and q' an admissible lap is a number 2^i 3^j: a composite n < q' has a prime factor
below q, which H2 allows only if it is 2 or 3, and a prime factor above q would make n >= 2 q' . So the least
admissible lap is n_min(q) = min(q', least 2^i 3^j above q) = 6, 8, 12, 16, 18, 23, 24, 31 at q = 5..29.

What H2 does (the pinning of a row, PROVED). A set of hits o + D is open at row p iff o avoids the classes
+-u_p - d (mod p), d in D. Two hits one lap apart, d and d + n, fall in one class of row p when p divides n and in
two classes when it does not. So a row that divides the lap is pinned by half the hits. At row 5 (struck classes
1, 4; open classes 0, 2, 3): the four hits of the shape D = {0, A, n, n + A} need three classes at most, so for
5 not dividing n: 5 | A, or n = +-2 and A = +-n (mod 5); for 5 | n every A passes. The lap-30 exception has A = 7.
The tight word of 23 at lap 27 has A = 23 = -27 (mod 5), n = 2 (mod 5): it passes the filter by the second door.

Status.
- EL(q), every lap n > q: FALSE AS STATED at q = 29 (lap 30, a = 7, 77 against 73).
- EL'(5), EL'(7), EL'(11), EL'(13): PROVED (session 48 table to 2 F(q), forced above).
- EL'(17), EL'(19), EL'(23): MEASURED on every lap q < n <= 2 F(q) (owner's run E: 252, 535, 1024 combs, 0
  exceptions, laps that share a row included); forced above 2 F(q) (PROVED).
- EL'(29): MEASURED on the 24 admissible laps 31..86 (owner's run F, 0 exceptions, closest -9); forced above 86.
- EL'(q) for every q: OPEN. Next test: section 9.

## 4. EL' by the number of hits

A stretch with t hits is t + 1 consecutive gaps g_0, h_1, .., h_(t-1), g_t of the machine 5..q; L is their sum. It
lies on a comb of lap n iff the residues of the inner gaps h_i mod n, zeros dropped, alternate a, -a, a, .. .
Slice t of EL'(q): every stretch with t hits on a comb of an admissible lap n has L <= F(q) + n.

Tools that hold for every q (each PROVED).

- T0, the neighbour gap. One gap of the stretch is at most F, so L <= F + (L - largest gap). A stretch whose gaps
  other than the largest sum to at most n satisfies the slice.
- T1, forced sizes (session 48). For n > F no inner gap is 0 mod n, and the inner gaps are exactly a, n - a, a, ..
  For n > 2 F a stretch has at most two hits.
- T2, the one-row exchange (lemma EX1; corrected, owner, session 50: it is the lift read on the machine without
  row p, not new). Let o be an opening with neighbours o- < o < o+, and p a row. Let L_p
  be the last column in (o-, o) that p alone strikes (o- if there is none), R_p the first such column in (o, o+)
  (o+ if none). Then R_p - L_p <= F.
  Proof. Translate by a multiple T of P/p, P the period: every row other than p strikes c + T iff it strikes c,
  and row p strikes c + T iff c = +-u_p - T (mod p). P/p is prime to p, so T can move the comb of row p to any
  phase and leaves every other row in place. Choose the phase that puts a tooth on o. Every column strictly between
  L_p and R_p other than o was struck by a row other than p, and still is; o is struck by p. So the columns
  L_p + 1 .. R_p - 1 are a struck run of the machine, inside a gap of length at least R_p - L_p.
  Consequences. (i) g_0 + g_1 <= F + (L_p - o-) + (o+ - R_p) for every row p. (ii) A stretch of two gaps longer
  than F holds, for every row, a column that row alone strikes. (iii) The same with more hits: around each hit,
  the window bounded by the nearest columns p alone strikes, the other hits and the ends is at most F.
  Prior art: the single-residue exchange of covering arguments. (Owner, session 50: inside the stretch the
  openings of M - p are the hit and the columns p alone strikes, so L_p, o, R_p are consecutive openings of
  M - p and R_p - L_p <= F_2(M - p) <= F(M), the deletion ladder of card D02.b.7.)
- T3, the pinning filter of section 3.
- T4, the lift (corrected, owner, session 50: the deletion ladder of card D02.b.7 taken one row at a time; not
  new). F_(k+1)(M) <= F_k(M + p') for every prime p' outside M: at one of two phases row p' strikes a
  chosen interior opening, and k + 1 gaps of M lie inside k gaps of M + p'. So F_2(q) <= F(q'), F_3(q) <= F_2(q')
  <= F(q'').

### Slice 1 (two gaps)

Statement S1(q): two consecutive gaps of the machine 5..q sum to at most F(q) + n for every admissible n. No comb
is in it: S1(q) is F_2(q) - F(q) <= n_min(q).

Proved for every q: every pair with a gap of at most n (T0); every pair in which some row has
(L_p - o-) + (o+ - R_p) <= n (T2).
Proved at single q: q = 5..29 from the exact values (F_2 - F = 2, 2, 4, 5, 7, 6, 5, 12 against 6, 8, 12, 16, 18,
23, 24, 31).
MEASURED, q = 31..61, from T4 and the ladder of the cards: F_2(q) - F(q) <= F(q') - F(q) = 30, 3, 12, 15, 27, 16,
19, 34 at q = 31..61 against n_min = 32, 41, 43, 47, 48, 54, 61, 64; 0 exceptions, closest 30 against 32 at q = 31.

Exceptions when H1 is dropped: every lap below F_2 - F, e.g. the machine 5..29 at laps 8 and 9 (55 against 51 and
52; both share no row), the machine 5..17 at lap 6 (25 against 24). H2 plays no part in this slice.

Where the proof stops: two adjacent gaps g_0, g_1, both longer than n. The proof needs a gap of length at least
g_0 + g_1 - n. T0 gives the longer of the two; T2 gives R_p - L_p for each row p. The missing step is a row whose
nearest columns of its own on the two sides of the hit stand at least g_0 + g_1 - n apart, or a second move after
the first exchange. No machine to 29 holds such a pair (F_2 < 2 n_min + 2 at every q <= 29). The first on record
is in the machine 5..59: the adjacent gaps 102 and 63 inside the record of 61 (owner's run B), 165 against
F(59) + 61 = 222.

Check of the tools against the exceptions: at the machine 5..29, lap 8, the record pair has both gaps above 8, so
T0 does not bound it; T2 gives every row a loss of at least F_2 - F = 12 there (EX1), so it does not bound it. Both
tools use H1 only through the size of the lap: the lap is compared with a gap of the stretch (T0) or with the loss
of one row (T2), and a lap above every row is above every loss that is at most one lap of a row.

### Slice 2 (three gaps)

Statement S2(q): three consecutive gaps sum to at most F(q) + n for every admissible n. No comb is in it (two hits
lie on a comb at every lap): S2(q) is F_3(q) - F(q) <= n_min(q). S2 contains S1.

Proved for every q: every triple whose two smaller gaps sum to at most n (T0).
Proved at single q: q = 5..29 from the exact values (F_3 - F = 3, 6, 9, 12, 10, 10, 16, 22 against 6, 8, 12, 16,
18, 23, 24, 31).
MEASURED, q = 37..59, from T4 and the ladder: F_3(q) - F(q) <= F(q'') - F(q) = 15, 27, 42, 43, 35, 53 against
n_min = 41, 43, 47, 48, 54, 61, 0 exceptions. At q = 31 the ladder gives only F_3 - F <= 33 against 32.

Exception when H1 is dropped (run G): (7, 11, 13, 17, 19) with lap 5, F_3 = 18 against 12 + 5.

Where the proof stops: three gaps g_0, h, g_2 whose two smaller sum to more than n. One exchange strikes one hit and
leaves the other open; a single row strikes both hits only when h = 0 or +-a_p (mod p). The missing step is the
slice 1 step taken twice with one loss of n in all.

### Slice 3 (four gaps, the first congruence)

Statement S3(q): four consecutive gaps g_0, h_1, h_2, g_3 with n | h_1, or n | h_2, or n | h_1 + h_2, for an
admissible n, sum to at most F(q) + n. Two forms:
- the lap inside one gap, h_1 = k n (or h_2): the statement reads g_0 + h_2 + g_3 + (k - 1) n <= F(q);
- the lap across two gaps, h_1 + h_2 = k n: the statement reads g_0 + g_3 + (k - 1) n <= F(q).

Proved for every q: the slice is empty for n > 2 F and holds only the second form with k = 1 for n > F (T1); T0;
the filter T3 on which pairs (h_1, n) occur.

Exceptions when H1 is dropped (run G): 7 steps of run C first pass the bound at three hits.

Where the proof stops: the second form with k = 1. The three hits are o_1, o_1 + h_1, o_1 + n, and the statement
is g_0 + g_3 <= F(q): the two gaps that flank a pair of gaps of total exactly one lap fit together in one gap.
Adjacent gaps reach F_2 > F, so the bound belongs to the lap between them, and the flanks are not adjacent, so not
even the slice 1 step applies. One exchanged row strikes o_1 and o_1 + n together only when n = 0 or +-a_p (mod p);
H2 excludes the first.

### Slice 4 (five gaps, the shape of both tight words)

Statement S4(q): five consecutive gaps whose three inner gaps follow a comb of an admissible lap sum to at most
F(q) + n. The shape with no gap a multiple of the lap is A, B, A' with A = A' = a and B = -a (mod n); for n > F it
is exactly A, B, A with A + B = n, and the statement reads g_0 + A + g_4 <= F(q).

Proved for every q: T0; T1; at row 5, for 5 not dividing n, the shape A, B, A needs 5 | A, or n = +-2 and A = +-n
(mod 5) (T3).

Exceptions. H2 dropped: lap 30 at the machine 5..29, gaps 28, 7, 23, 7, 12: 28 + 7 + 12 = 47 against 43. H1
dropped (run G): 11 steps of run C first pass the bound at four hits. Tightest instance: the machine 5..23, lap 27,
gaps 5, 23, 4, 23, 5: 5 + 23 + 5 = 33 against 34.

Where the proof stops: the same construction as slice 3, with two pairs of hits one lap apart (o_1, o_1 + n and
o_1 + A, o_1 + n + A). The filter T3 is what tells lap 30 from lap 27 at row 5; it removes shapes and gives no
length.

### The first slice that does not close

Slice 1. Exact statement where it stands, OPEN: for every q and every lap n > q that shares no prime factor with a
row 5..q, two adjacent gaps of the machine 5..q that are both longer than n sum to at most F(q) + n. The step where
the proof stops: from such a pair, a gap of length at least g_0 + g_1 - n.

Ideas for slice 1, each with the hypothesis it uses and its check against the exceptions of the slice (the laps
below F_2 - F; runs G and F hold no exception at one hit).
1. The neighbour gap (T0). Uses H1 through the size of the lap. At the exceptions both gaps exceed the lap: no
   bound. Closed part: every pair with a gap of at most n.
2. The one-row exchange (T2). Uses H1 through the size of the lap against the loss of one row. At the exceptions
   every row loses at least F_2 - F: no bound. It is the only tool on the list that builds a gap from the stretch.
   Two ways to realise it: the window between the nearest columns the row alone strikes (EX1, test X); the gap the
   exchange leaves when the second tooth of the moved row is counted (a column of the row's own that stands
   +-a_p from the hit mod p stays struck).
3. The lift (T4). Uses H1 and the next prime row: S1 at the lap q' follows from the step F(q') <= F(q) + q'. It
   reads the slice from the ladder (the measured part above) and proves nothing by itself.
Strongest: idea 2.

## 5. Pre-registration of the slice table and of test X

### Test 2, the slice table (SL)

- Statement. For q = 5..29 and every admissible lap q < n <= 2 F(q): the longest stretch with t hits on a comb of
  lap n, t = 1..9, by a direct scan of the gap sequence (windows of t + 1 gaps), with no use of the comb routine.
- Gates. F, F_2, F_3 as in run H. For q <= 23 the largest slice at each lap equals the largest E of the comb
  routine.
- Predictions. Slice 1: F_2 - F - n_min = -4, -6, -8, -11, -11, -17, -19, -19 at q = 5..29. Slice 2:
  F_3 - F - n_min = -3, -2, -3, -4, -8, -13, -8, -9. Slices 3 and up: 0 exceptions; q = 13: slice 3 at lap 16,
  word 7, 5, 11, 2, margin -2; q = 23: slice 4 at lap 27, word 5, 23, 4, 23, 5, margin -1; q = 29: no slice above
  -9. At lap 30 on the machine 5..29: slice 4 exceeds by 4, slices 1 to 3 hold. No pair of adjacent gaps both above
  n_min at any q <= 29 (arithmetic: F_2 < 2 n_min + 2). Triples whose two smaller gaps sum above n_min: possible by
  size only at q = 23 and 29; predicted present at both.
- What refutes: an exception on an admissible lap (EL' is then FALSE AS STATED at that q); a slice that differs
  from the comb routine.
- Child: the slice and lap of the closest margin at each q.

### Test 3, the one-row exchange at one hit (test X)

- Object. For every opening o of the machine 5..q (every stretch of two gaps), and every row p: the window
  w_p = R_p - L_p of T2, the best window W = max over p, the loss S - W with S = g_0 + g_1.
- Gate. W <= F(q) at every opening (EX1 is proved; an excess is an error in the proof or the script). The number of
  openings is the product of p - 2.
- Statement aimed at, for every q. EXL(q): every stretch of two gaps of the machine 5..q has a row whose exchange
  loses at most q, S - W <= q. With EX1 it gives F_2(q) <= F(q) + q, which is S1(q) at every lap above q, with no
  use of the neighbour gap.
- Predictions. EXL(q) holds at q = 5..29, 0 exceptions. Largest loss 2 at q = 5 (the stretch 2, 2; by hand) and at
  least 4 at q = 7 (the stretch at openings 10, 12, 17: both rows lose 4; by hand). On the F_2-record stretches
  the exchange returns less than a record gap for q >= 7 (W < F), with a loss between F_2 - F and q. Every stretch
  longer than F has no row without a column of its own (consequence (ii) of EX1, a second gate). At q = 29 the
  best row of the long stretches is one of the top rows 19, 23, 29 in most of them.
- What refutes. A stretch with S - W > q: EXL(q) is FALSE AS STATED, the stretch is recorded. W > F: EX1 or the
  script is wrong.
- Scale reading registered in advance. At q <= 29 every stretch has S <= F_2 < 2 q + 2, so a window of about one
  lap of the top row is enough. EXL at a q where pairs longer than 3 q exist needs windows above 2 q; the test
  reports W against q on the long stretches for that reason.
- Child if EXL holds: the same windows at the stored pair 102, 63 of the machine 5..59 (three stretches of big
  integers, no period of a machine above 29). Child if it fails: the exchange with the second tooth counted, then
  the two-row exchange.

## 6. Results of test 1: run F checked, 0 differences

Run: `uv run --no-project --with numpy python session49.py F <cache folder>`, 48 s.

- (a) The 78 columns from the definition: open at offsets 0, 28, 35, 58, 65, 77; gaps 28, 7, 23, 7, 12. The four
  interior openings are 3, 0, 3, 0 mod 5 and 8, 15, 8, 15 mod 30. The comb positions inside the stretch (classes 8
  and 15 mod 30) are the offsets 5, 28, 35, 58, 65: the four hits and one position struck by rows 11 and 19. Row 5
  strikes 31 of the 78 columns and no comb position. 47 columns are struck by one row only.
- Gates: the machine 5..29 has period 1,078,282,205, 214,708,725 openings, F = 43, F_2 = 55, F_3 = 65. The
  segmented routine equals the cyclic routine on the machines 5..19 (laps 5..40) and 5..23 (laps 24, 25, 27, 30,
  31, 35): 0 differences. E(10, 31) = 58 = F(31).
- (b) Lap 30: E by a = 1..15 is 60, 62, 70, 65, 65, 60, 77, 60, 65, 68, 60, 60, 68, 58, 58 against F + n = 73. One
  exception, a = 7, E = 77. Four stretches hold it: o_0 = 289,373,950 and 475,284,675 (gaps 28, 7, 23, 7, 12) and
  their mirrors 602,997,453 and 788,908,178 (gaps 12, 7, 23, 7, 28).
- Lap 31: E by a = 1..15 is 60, 62, 65, 60, 58, 62, 62, 55, 63, 58, 65, 58, 55, 58, 55 against 74. Largest 65,
  margin -9, at a = 3 (gaps 39, 3, 23 and the mirror) and also at a = 11 (gaps 35, 20, 10 and the mirror; the inner
  gap 20 is 31 - 11). The owner's report names a = 3; the value is the same.

Scorecard: prediction holds, 0 differences.

## 7. Results of test 2: the slice table

Run: `uv run --no-project --with numpy python session49.py SL <cache folder>`, 56 s. Gates: F, F_2, F_3 as in run
H at every q; for q <= 23 the largest slice equals the largest E of the comb routine at every admissible lap to
2 F(q), 0 differences.

| q | F | F_2 (stretches; word) | F_3 (stretches; word) | n_min | slice 1 | slice 2 | slice 3, closest | slice 4, closest | most hits |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 2 | 4 (1; 2, 2) | 5 (3; 2, 1, 2) | 6 | -4 | -3 | empty | empty | 2 |
| 7 | 5 | 7 (2; 2, 5) | 11 (1; 5, 1, 5) | 8 | -6 | -2 | empty | empty | 2 |
| 11 | 7 | 11 (6; 5, 6) | 16 (2; 5, 6, 5) | 12 | -8 | -3 | empty | empty | 2 |
| 13 | 11 | 16 (8; 5, 11) | 23 (4; 7, 5, 11) | 16 | -11 | -4 | -2, lap 16: 7, 5, 11, 2 | empty | 3 |
| 17 | 18 | 25 (4; 7, 18) | 28 (10; 3, 7, 18) | 18 | -11 | -8 | -5, lap 18: 10, 5, 13, 3 | -6, lap 18: 2, 2, 16, 2, 8 | 4 |
| 19 | 25 | 31 (4; 21, 10) | 35 (8; 10, 7, 18) | 23 | -17 | -13 | -11, lap 23: 12, 2, 21, 2 | -9, lap 23: 12, 2, 21, 2, 2 | 4 |
| 23 | 34 | 39 (2; 34, 5) | 50 (2; 23, 4, 23) | 24 | -19 | -8 | -6, lap 27: 5, 23, 4, 23 | -1, lap 27: 5, 23, 4, 23, 5 | 4 |
| 29 | 43 | 55 (6; 30, 25) | 65 (4; 35, 20, 10) | 31 | -19 | -9 | -10, lap 32: 3, 25, 7, 30 | -12, lap 32: 5, 23, 9, 23, 3 | 4 |

The slice columns give L - F - n at the closest admissible lap (slices 1 and 2 at n_min).

- EL'(q) on every admissible lap to 2 F(q), q = 5..29: 0 exceptions.
- Slices 5 to 9 are empty at every q <= 29: no stretch of the machines 5..29 has five hits on a comb of an
  admissible lap. At q <= 11 slices 3 and up are empty, so EL'(5), EL'(7), EL'(11) are the two comb-free
  statements S1 and S2.
- Lap 30 at the machine 5..29 (shares row 5): slice 1: -18; slice 2: -8; slice 3: -5 (35, 20, 10, 3); slice 4: +4
  (28, 7, 23, 7, 12). The exception is in slice 4 alone.
- The hard case of slice 1 (two adjacent gaps both above n_min): absent at every q <= 29; the largest smaller gap
  of an adjacent pair is 2, 2, 5, 7, 11, 13, 17, 25. The hard case of slice 2 (a triple whose two smaller gaps sum
  above n_min): present at q = 23 (27 against 24) and q = 29 (35 against 31), absent below.
- The two-gap record of the machine 5..29 is 30, 25 and 35, 20: it does not hold the record gap 43.

Scorecard: every prediction holds.

What H2 does on the comb (PROVED). A row p that does not divide n strikes exactly two of every p consecutive
positions of each tooth class x + nZ (the position x + nk runs through every class mod p as k runs through p
values). A row that divides n strikes every position of a tooth class or none. At lap 30 the tooth classes 8 and 15
are 3 and 0 mod 5, both open at row 5: on that comb the machine 5..29 acts as the machine 7..29, a machine of the
kind run C found exceptions in.

## 8. Results of test 3 (test X): the one-row exchange at one hit

Run: `uv run --no-project --with numpy python session49.py X`, 104 s; the refuting stretch read from the
definition by `session49.py D 29 219896045`.

| q | stretches of two gaps | largest W (F) | largest loss, best row | largest loss, top row | loss above q | largest of min(loss, smaller gap) | F_2 - F | loss on the F_2-record stretches |
|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 2 (2) | 2 | 2 | 0 | 2 | 2 | 2 |
| 7 | 15 | 4 (5) | 4 | 4 | 0 | 2 | 2 | 4 |
| 11 | 135 | 7 (7) | 5 | 5 | 0 | 5 | 4 | 4 (2 stretches), 5 (4) |
| 13 | 1,485 | 11 (11) | 7 | 7 | 0 | 5 | 5 | 5 (8) |
| 17 | 22,275 | 18 (18) | 12 | 16 | 0 | 7 | 7 | 12 (4) |
| 19 | 378,675 | 25 (25) | 15 | 20 | 0 | 8 | 6 | 6 (2), 8 (2) |
| 23 | 7,952,175 | 32 (34) | 22 | 31 | 0 | 11 | 5 | 22 (2) |
| 29 | 214,708,725 | 39 (43) | 32 | 40 | 4 | 25 | 12 | 27 (4), 32 (2) |

- Gates. W <= F at every one of the 223,063,488 stretches: EX1 holds. The numbers of openings are the products of
  p - 2. Every stretch longer than F (3, 4, 20, 88, 124, 400, 130, 216 of them at q = 5..29) holds a column of its
  own for every row: consequence (ii) holds.
- EXL(q) holds at q = 5..23, 0 exceptions. EXL(29) is FALSE AS STATED: 4 stretches lose more than 29 (two lose 32
  at S = 55, two lose 30 at S = 53), 2 of them more than n_min = 31. Refuting instance: the machine 5..29, hit at
  column 219,896,045, gaps 35 and 20 (a two-gap record, inside the three-gap record 35, 20, 10). Columns each row
  alone strikes, as offsets from the hit:
  row 5: -24, -21, -14, -9, -1, 4, 9, 11, 16 (window 5); row 7: -32, -27, -25, -13, 8 (21); row 11: -30, -15, -8,
  7, 18 (15); row 13: -7, -3 (23); row 17: -28, -22, -5, 12 (17); row 19: -23, -17, 2 (19); row 23: -10, 5, 13
  (15); row 29: -12, -2 (22). Best window 23, by row 13: loss 32 against q = 29.
- The exchange returns a record gap from the two-gap record at q = 5, 11, 13, 19 (W = F on 1, 2, 8, 2 record
  stretches): there F_2 - F is exactly the loss of one moved row. It does not at q = 7, 17, 23, 29 (losses 4, 12,
  22, 27 to 32 against F_2 - F = 2, 7, 5, 12).
- The neighbour gap and the exchange together (the smaller of the two losses, largest over all stretches): 2, 2, 5,
  5, 7, 8, 11, 25 against F_2 - F = 2, 2, 4, 5, 7, 6, 5, 12 and n_min = 6, 8, 12, 16, 18, 23, 24, 31. Through
  q = 19 every stretch of two gaps has one of the two certificates within 2 of the truth; at q = 23 and 29 the two
  are 6 and 13 above it.
- Best row on the stretches longer than F at q = 29: rows 7, 11, 13, 17, 19, 23, 29 on 34, 28, 18, 30, 36, 20, 50
  of the 216.

Scorecard.
- EXL(q) for q = 5..29, 0 exceptions: FALSE AS STATED at q = 29 (instance above). Holds at q = 5..23.
- Largest loss 2 at q = 5, at least 4 at q = 7: holds (2 and 4).
- "W < F on the F_2-record stretches for q >= 7": FALSE AS STATED at q = 11 (2 of 6 record stretches have W = 7 =
  F), q = 13 (all 8, W = 11), q = 19 (2 of 4, W = 25). Holds at q = 7, 17, 23, 29.
- "On the record stretches the loss is at most q": FALSE AS STATED at q = 29 (32).
- "Every stretch longer than F holds a column of its own for every row": holds, 985 stretches.
- "At q = 29 the best row of the long stretches is a top row (19, 23, 29) in most of them": FALSE AS STATED, 106 of
  216.
- Scale reading registered in advance: the largest loss is 2, 4, 5, 7, 12, 15, 22, 32 against q = 5..29; it passes
  q at 29, where the longest stretch reaches 1.9 q. The best window on the two-gap records of 29 is 28 and 23,
  under one lap of the top row.

What the test gives. The one-row exchange in its window form is exact on the two-gap record at four machines and is
not the construction slice 1 needs: at the machine 5..29 no single moved row turns the pair 35, 20 into a gap
within 29 of its length. In that stretch every row has a column of its own within 17 columns of the hit on the left
and every row but 13 and 29 within 12 on the right: each row that could strike the hit is held by its own columns
close to it.

## 9. Where line S stands

- EL(q), every lap n > q: FALSE AS STATED at q = 29 (lap 30, a = 7, 77 against 73).
- EL'(q): PROVED at q = 5, 7, 11, 13. MEASURED at q = 17, 19, 23 (owner's run E, every lap to 2 F(q), 0
  exceptions; the admissible laps again in test 2) and at q = 29 (owner's run F and test 2, the 24 admissible laps
  31..86, 0 exceptions, closest -9); forced above 2 F(q) (PROVED). OPEN for every q.
- Slice 1, S1(q): two consecutive gaps sum to at most F(q) + n. PROVED at q = 5..29 (exact values). MEASURED at
  q = 31..61 (lift and the ladder of the cards, 8 values, 0 exceptions, closest 30 against 32 at q = 31). For every
  q it is OPEN at this exact statement: two adjacent gaps of the machine 5..q, both longer than a lap n > q that
  shares no prime factor with a row, sum to at most F(q) + n. The proof stops at the step that builds, from such a
  pair, a gap of length at least g_0 + g_1 - n. The neighbour gap (T0) and the one-row exchange (T2, EX1) are
  PROVED and cover every pair with a gap of at most n or a row whose nearest own columns stand g_0 + g_1 - n apart;
  the one-row exchange is measured short of the step at q = 29 (EXL FALSE AS STATED, loss 32).
- Slices 2, 3, 4: statements and stopping steps in section 4; each contains the step of slice 1. Slices 5 and up
  are empty at q <= 29 on admissible laps (MEASURED, test 2).
- PROVED for every machine (corrected, session 50: EX1 and the lift are the deletion ladder of card D02.b.7 and
  are not new; the action of a row on a comb stands as stated): EX1 (the one-row exchange and its consequence that a stretch of two gaps longer
  than F holds a column of its own for every row); the lift F_(k+1)(q) <= F_k(q'); the action of a row on a comb
  (two of every p positions of a tooth class when p does not divide the lap, all or none when it does).

## 10. Next test

The exchange with more than one row, on the 985 stretches of two gaps longer than F of the machines 5..29
(3, 4, 20, 88, 124, 400, 130, 216 at q = 5..29), by full search over the phases of the moved rows inside the
stretch.
- Object: for a stretch and a set K of rows, G_K = the longest gap that contains the old hit in any configuration
  that differs from the stretch only in the phases of the rows of K. One row: the two phases that strike the hit,
  second tooth counted. Two rows: every pair and every pair of phases.
- Statement aimed at, for every q. DEP(q): every stretch of two gaps of the machine 5..q, of length S, reaches a gap
  of length at least S - q by moving at most ceil(S / q) rows. At q <= 29 this is two rows.
- Prediction to register: with one row and the second tooth counted the pair 35, 20 of the machine 5..29 stays
  short (best gap under 26); with two rows all 216 long stretches of 29 reach S - 29, and the two-gap records at
  q = 7, 17, 23 reach F (loss exactly F_2 - F).
- What refutes: a long stretch that two moved rows leave more than q short. Child then: three rows on that stretch.
- With the owner's word, the same windows at the stored pair 102, 63 of the machine 5..59 (three stretches of big
  integers; no period of a machine above 29 is sieved): the first place where slice 1 has its hard case.

## Corrections (session 50)

- The lift (T4) is the deletion ladder of card D02.b.7 taken one row at a time; EX1 (T2) is that ladder read on
  the machine without row p. Neither is new (owner).
- The next test of section 10 was run by the owner (run I, session50.md). The prediction "with one row and the
  second tooth counted the pair 35, 20 of the machine 5..29 stays short (best gap under 26)" is FALSE AS STATED:
  row 11 builds a gap of 28. "With two rows all 216 long stretches of 29 reach S - 29" holds (largest loss 23).
  "The two-gap records at q = 7, 17, 23 reach F" holds.
- S1 and S2 above 29: the cards hold exact values, F_2 = 68, 90, 103, 116, 134, 159 at q = 31..53 and
  F_3 = 85, 97, 110, 125 at q = 31..43. So F_2 - F = 10, 2, 12, 13, 16, 14 and F_3 - F = 27, 9, 19, 22; at q = 31
  slice 2 reads 27 against 32 (the ladder bound 33 against 32 is replaced). The hard case of slice 1 is on
  record at the machine 5..47 already: its two-gap record is 54, 80 (card alignment-rules, L985).
