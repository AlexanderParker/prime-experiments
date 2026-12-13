# Session 144, line S: deepFree n in the chain, and the test DP (is a missing deep end carried up the tower?)

Child of session 143 (its next test DP, section 8 there). Sections 0 to 3 were written before `session144a.py` was
written or run.

## 0. Record point applied

- deepFree n (deepSink n k at unboundedly many k) is entered in the chain: `unstick_S.md` section 11 (table 11.1,
  arrows in 11.2, the note in 11.3) and `line_S_construction.md` section 13 (the chain of one-base statements).

## 1. Definitions

- Base n >= 1, X = 6n, T(x) = x^3 - 3x, T^k(X) = 6 m_k, legs T^k(X) -+ 1, N_k = 2 * 3^(k+1), F_k = N_k - 1.
- A column x has members 1 - 6x and 1 + 6x; its level is v_3(x). A twin column: `sinkCol y` (K96). A step x -> z:
  1 - 6z divides 1 + 6x (`step_iff_dvd`, K66); x -> -x (`mirror_step`); `creach` its closure (K66).
- The full reach tree R_k(n): every column y with creach m_k y. R_(k+1)(n) = R_k(n') for 6n' = T(6n).
- **deepSink n k** (K105): there are m with T^k(6n) = 6m and a twin column y with creach m y and 3^k | y.
- **deepFree n** (K105): for every K some k >= K with deepSink n k.
- keepSink n k, keepFree n: as in `session141.md` section 1 (written definitions).

## 2. Part 1: deepFree n in the chain

### 2.1 Kernel: `proofs/LineSK105Deep.lean` (imports `LineSK104Reach`, namespace `LineS`)

| name | statement | proof |
|---|---|---|
| `deepSink`, `deepFree` | the definitions above | - |
| `deep_size` | y != 0 and 3^k \| y give 3^k <= \|y\| | `Int.le_of_dvd` with `abs_pos`, `dvd_abs` |
| `deep_high` | deepFree n -> highSink n | take k >= N.toNat; 3^k > N (`nat_lt_three_pow`, `pow_le_pow_right₀`, `Int.self_le_toNat`); the deep twin column has \|y\| >= 3^k |
| `level_deep` | levelFree n -> deepFree n | a twin row y of a level-k leg has 3^k \| y (`int_row_column`, K83) and lies in the leg tree (`leg_rows_reach`, K66) |

Build: first the form of the brief, `cmd /c "cd /d C:\dev\primes\proofs && lake env lean --threads=1
LineSK105Deep.lean > <log> 2>&1"`: finished in 64 s, empty log. The object file was then written with the explicit
LEAN_PATH form of session 143 (`lake env` paths passed to `lean --threads=1 -o`): exit 0, empty output. Audit
(`session144_axioms.txt`, `LineSAxioms.lean` through K105): 1,406 lines, 0 errors, sorryAx 0. `deep_size` uses
propext and Quot.sound; `deep_high` and `level_deep` use propext, Classical.choice and Quot.sound. Build logs are
kept outside `work/S`.

### 2.2 Written: keepFree n => deepFree n

keepSink n k gives deepSink n k. A kept walk starts at a row (a prime factor of a leg, or a prime leg) and steps
from a prime p to a prime dividing its slot 2 - p*; each step is a creach step (`step_iff_dvd`, `mirror_step`, K66),
so the twin column it ends at is in R_k(n). Every prime on a kept walk has depth >= k (rows by `tower_deep`, K89;
kept steps by definition), and a prime member of depth >= k sits in a column of level >= k (`member_level`, K101).
Hence keepFree n => deepFree n. WRITTEN here (keepSink is a written definition, so the arrow stays out of the kernel).

### 2.3 The chain, each arrow with its status

| arrow | status |
|---|---|
| levelFree n => keepFree n | written, session 141 (a row with a prime slot is a kept walk of length 1) |
| keepFree n => deepFree n | written, session 144 (section 2.2) |
| levelFree n => deepFree n | PROVED, `level_deep` (K105) |
| deepFree n => highSink n | PROVED, `deep_high` (K105) |
| highSink n => twinUnb | PROVED, `high_twin` (K97) |

### 2.4 The reverse arrows next to deepFree n

| reverse | at one level | between the unbounded statements |
|---|---|---|
| deepFree n => keepFree n | FALSE AS STATED at (34, 1): R_1(34) holds the twin columns 3 (17, 19) and 12 (71, 73) of level 1; keepSink 34 1 is false (session 143, section 3.3) | OPEN |
| highSink n => deepFree n | FALSE AS STATED at (1, 2), read as "R_k(n) holds a twin column of size >= 3^k, hence one of level >= k": R_2(1) holds the twin column 17 (101, 103), level 0, size 17 >= 9, and no twin column of level >= 2 (session 143, section 3.3) | OPEN |

## 3. Part 2: pre-registration of the test DP (`session144a.py`)

### 3.1 The statement

DP: for every base n >= 1 and level k >= 1, if R_k(n) holds no twin column of level >= k, then R_(k+1)(n) holds no
twin column of level >= k + 1. Gate: the 12 bases n = 23, 69, 184, 377, 422, 550, 630, 737, 856, 1078, 2353, 2675
(every base n = 1..3000 with no deep end in R_1(n), session 143), read at k + 1 = 2. DP is refuted by one of the 12
with a twin column of level >= 2 in R_2(n). This set is the whole wide set at level 1; no level above 2, no other base.

### 3.2 Whether K50-K104 decide DP

They do not. What they fix about R_(k+1)(n):
- The leg column m_(k+1) has level v_3(n) + k + 1 (v_3(T(x)) = v_3(x) + 1 for 3 | x: x^2 - 3 has v_3 exactly 1).
- The first layer is deep. Every prime factor of a level-(k+1) leg has depth >= k + 1 (`tower_deep`, `leg_deep`, K89),
  every divisor d of a leg is then +-1 mod N_(k+1) (`pm_prod`, K101), and the column of d has level >= k + 1
  (`member_level`, K101). A composite d has a composite member d*, so a twin column one step from the leg column is
  a row with a prime slot (slotRow n (k+1)).
- The legs T(Y) -+ 1 are fixed by Y modulo every prime q (`tower_return`, K84; C3), not their split. No law of
  K50-K104 ties the divisors of T(Y) -+ 1, or of the numbers 2 - d* built from them, to those of Y -+ 1.

### 3.3 Predictions (structural only)

- **P1 (DP).** Predicted FALSE AS STATED. Mechanism: the split of T(6n) -+ 1 is not fixed by the split of 6n -+ 1
  (C33's stop object); the first layer of R_2(n) is all deep (section 3.2), and its further columns are the columns
  of the divisors of the numbers 2 - d* that the walk builds, whose splits the level-1 tree never reads. Instance that
  breaks P1: every one of the 12 trees complete with no twin column of level >= 2 (DP then holds on the gate). A base
  whose tree is cut at the bound with none found decides nothing.
- **P2 (the kind of the first deep end).** At every base that refutes DP, the first twin column of level >= 2 found
  breadth-first (a shortest path) is reached through a composite divisor or through a column of level < 2 (the two
  kinds of session 143 section 5); never by a path of prime divisors through columns of level >= 2 only. Such a
  prime path is a kept walk, so P2 also says keepSink n 2 fails at every refuting base. Instance that breaks P2: a
  refuting base whose first deep end is reached by a path of prime steps through columns of level >= 2 (this includes
  a twin row of the legs, distance 1, and twin legs, distance 0).

### 3.4 What each outcome gives for deepFree n

- P1 holds (DP refuted at a base n): a base without a deep end at level 1 has one at level 2; failing deepSink is
  not carried up the tower at n, and deepFree n stays OPEN there. Child: the mechanism by which the tower of one base
  creates a deep end that the level below lacked, read in its own coordinate (which split of T(6n) -+ 1, which number
  2 - d* the walk builds, carries the deep prime).
- P1 breaks (DP holds at all 12, every tree complete): child: the mechanism that carries the failure up the tower. If
  DP held at a base n for every k, deepFree n would fail at n, and highSink n there would need shallow ends.

### 3.5 Method and bound

Breadth-first walk on |x| classes from the leg column m_2 = T^2(6n) / 6: from a class c, every divisor d > 1 of
6c - 1 and of 6c + 1 gives the class of d; a twin column is not expanded (it reaches only itself, its mirror and 0,
`sink_closed`, K96). Signed columns = 2 * (classes) + 1 (the pairs +-c and the column 0). Every factorization
complete (sympy `factorint`, no cap). Bound: 300 s of wall time per base, checked after each class; the 12 bases run
one after another in increasing order. Gates: R_1(23) and R_1(69) have 8 and 12 classes (session 143); the probe of
primes-ce found R_2(23) and R_2(69) complete at 12,351 and 43,585 signed columns.

### 3.6 Scorecard

| id | prediction | refuted by |
|---|---|---|
| P1 | DP FALSE AS STATED on the gate | all 12 trees complete with no twin column of level >= 2 |
| P2 | first deep end at each refuting base: composite or detour | a first deep end on a prime path through columns of level >= 2 |

## 4. Results (`session144a.py`, `session144a_out.txt`, `session144a_deep.txt`; `session144b.py`, `session144b_out.txt`)

### 4.1 Gates

- Level 1: the 12 trees R_1(n) have 8, 12, 9, 9, 14, 7, 10, 7, 16, 7, 6, 12 classes, none with a twin column of level
  >= 1 (session 143 reproduced: 8 at n = 23, 12 at n = 69).
- Level 2: R_2(23) complete at 6,175 classes = 12,351 signed columns; R_2(69) complete at 21,792 classes = 43,585
  signed columns. Both equal the probe of primes-ce.

### 4.2 DP at k + 1 = 2

| n | R_2(n) complete | classes | signed columns | twin columns found | of level >= 2 | first deep end (column, level, members) | distance | own window | kind | DP at n |
|---|---|---|---|---|---|---|---|---|---|---|
| 23 | yes | 6,175 | 12,351 | 411 | 36 | 270, 3, (1619, 1621) | 1 | yes | prime path (twin row) | refuted |
| 69 | yes | 21,792 | 43,585 | 1,138 | 122 | 10830406027357647, 2, (64982436164145881, 64982436164145883) | 1 | no | prime path (twin row) | refuted |
| 184 | yes | 327,889 | 655,779 | 11,489 | 1,283 | 18, 2, (107, 109) | 1 | yes | prime path (twin row) | refuted |
| 377 | yes | 1,167,718 | 2,335,437 | 34,698 | 3,906 | 641898, 3, (3851387, 3851389) | 1 | no | prime path (twin row) | refuted |
| 422 | yes | 619,047 | 1,238,095 | 19,924 | 2,179 | 7036129035, 2, (42216774209, 42216774211) | 1 | no | prime path (twin row) | refuted |
| 550 | no (300 s) | 1,272,898 | 2,545,797 | 36,594 | 4,026 | 18, 2, (107, 109) | 1 | yes | prime path (twin row) | refuted |
| 630 | no (300 s) | 1,217,684 | 2,435,369 | 35,247 | 3,957 | 28723471329836448, 3, (172340827979018687, 172340827979018689) | 1 | no | prime path (twin row) | refuted |
| 737 | no (300 s) | 1,012,512 | 2,025,025 | 28,266 | 3,088 | 18, 2, (107, 109) | 1 | yes | prime path (twin row) | refuted |
| 856 | no (300 s) | 1,060,737 | 2,121,475 | 28,965 | 3,231 | 18, 2, (107, 109) | 2 | yes | composite | refuted |
| 1078 | no (300 s) | 1,259,576 | 2,519,153 | 35,426 | 3,981 | 32148, 2, (192887, 192889) | 2 | no | composite | refuted |
| 2353 | no (300 s) | 1,033,784 | 2,067,569 | 28,957 | 3,199 | 693, 2, (4157, 4159) | 3 | no | composite | refuted |
| 2675 | no (300 s) | 924,478 | 1,848,957 | 24,104 | 2,612 | 4484873097, 3, (26909238581, 26909238583) | 1 | no | prime path (twin row) | refuted |

A cut tree decides DP when it holds a deep end, since every column found is in R_2(n): all 12 bases refute DP.
Every twin column of level >= 2 found, with its level and own-window mark, is in `session144a_deep.txt`; the counts
of twin columns per level are in `session144a_out.txt`. The deepest found: column 9565938 = 2 * 3^14, members
(57395627, 57395629), level 14, in R_2(550), in its own window.

### 4.3 The witness paths

- Twin rows (distance 1, nine bases). The leg T^2(6n) -+ 1 has a twin prime of depth >= 2 as a factor:
  n = 23: 18142892124112291339 = 109 * 1621 * 102682635161851 has two twin rows, 1621 (column 270) and 109 (column
  18), both at distance 1; breadth-first lists 1621 first. n = 184, 737: 109 divides the leg; n = 550: 107 divides
  it. n = 69, 630: the twin member is the large prime cofactor of the leg
  (357256603579507550950303 = 1997 * 2753 * 64982436164145883; 157552727153666402507097209074019 = 53 * 593 *
  29087552953 * 172340827979018687). n = 377, 422, 2675: a middle factor.
- Composite (three bases), read by `session144b.py`. From a column x, a member M = 1 -+ 6x split as M = a* b*
  steps to the column of b*, whose other member 2 - b* satisfies a* (2 - b*) = (2a* - 1) +- 6x.
  - n = 856: M = 1 - 6 m_2 = -53 * b*, b* = 35058853 * 618946984151 * 2162210456033; a* = -53, 2a* - 1 = -107;
    2 - b* = 107 * 438495701175645286761796738771. The prime 107 divides both 2a* - 1 and the center 6 m_2 =
    T^2(6 * 856): 107 = 2 * 53 + 1 and 107 | T^2(5136). Then 107 -> column 18 (107, 109).
  - n = 1078: M = 1 + 6 m_2, b* = -(20681 * 7533673813), a* = -(486323 * 261473000792851); 2 - b* = 5 * 8599 *
    18787 * 192887; 192887 divides (2a* - 1) - 6x and neither term. Then 192887 -> column 32148 (192887, 192889).
  - n = 2353: three steps, each the cofactor of a single prime: a* = 54163 (leg), then a* = 163, then the twin
    member 4157 of 2 - b* = -(5 * 7^2 * 4157 * 117109567 * 21160687749730079); the deep primes divide the sums
    (2a* - 1) +- 6x and neither term.

## 5. Mechanism

1. Two kinds create the deep end at level 2 that level 1 lacked, both read in the coordinate of the column the step
   leaves (its center 6x and its members 1 -+ 6x).
   - **Row kind.** A twin prime p of depth >= 2 divides T^2(6n) -+ 1. In the base's coordinate this is the T-orbit
     of 6n modulo p reaching +-1 at step 2; it is fixed by n modulo p (`tower_return`, K84; C3). At level 1 the same
     p would need the orbit at +-1 at step 1, a different residue set; nothing in the failure at level 1 removes it.
   - **Cofactor kind.** For a split M = a* b* of a member of column x, the column of b* carries
     2 - b* = ((2a* - 1) +- 6x) / a*. A prime p not dividing a* lies there iff 6x = -+(2a* - 1) mod p: an offset of
     the center 6x by the tooth 2a* - 1 of the removed factor. This is K82's `slot_shift` with the two factors
     swapped (C12); a re-derivation, stopped here. At n = 856 the tooth and the center share the prime: a* = -53,
     2a* - 1 = -107, and 107 divides the center T^2(6n); at n = 1078 and 2353 the deep prime divides the sum only.
   - **The deep-only tree is not complete for deep ends** (primes-ce's check, recorded in session 145). Walking each
     tree keeping only columns of level >= k finds no twin column of level >= k at (34, 1), (2, 2), (7, 2), (8, 2),
     (9, 2), (11, 2), where the full tree finds 2, 3, 1, 3, 2, 1; at (2600, 1), (23, 2) and (69, 2) it finds some.
     Deep ends are reached through columns of level < k: the detours of session 143 are needed, not incidental.
2. What the failure at level 1 does not carry. R_1(n) and R_2(n) are trees of different numbers: the legs
   T(Y) -+ 1 are fixed by Y modulo each prime (C3), not their split (C33's stop object), and every divisor d of a
   level-2 leg is +-1 mod N_2, so the first layer of R_2(n) is all deep (section 3.2). The deep ends of R_2(n) at
   the 12 bases come from that first layer (nine twin rows) or from the slots of its cofactors (three).
3. Shared columns. All twelve level-2 trees hold the same smallest deep twin columns (18, 45, 72, 135, 270, ...,
   in their own windows, `session144a_deep.txt`). A fixed column y serves only the levels k <= v_3(y).

## 6. Decisions, counterpoints and adjudications

### 6.1 Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| kernel part | deep_high, with deepFree n in the chain | `deep_high`, `deep_size`, `level_deep` built and audited | PROVED (K105) |
| P1 | DP FALSE AS STATED | 12 of 12 gate bases have a twin column of level >= 2 in R_2(n) (5 trees complete) | DP FALSE AS STATED, as predicted |
| P2 | first deep end: composite or detour | 9 of 12 first deep ends are twin rows (distance 1, prime); 3 composite (856, 1078, 2353), 0 detour | P2 FALSE AS STATED |

### 6.2 Counterpoints and adjudications

- DP. Counterpoint: the refuting ends are residue facts (a twin prime of depth >= 2 dividing a leg is fixed by n
  modulo that prime, C3), inputs the blocked model shares (Sh1, `unstick_S.md` section 12), and small window columns
  such as 18 (107, 109) that every large tree reaches; refuting DP says nothing about ends at unboundedly many levels.
  Adjudication: DP was registered per level, and it is FALSE AS STATED by one complete tree: n = 23, R_1(23) with 8
  classes and no deep end, R_2(23) complete with the twin row 1621 | T^2(138) + 1, column 270, level 3. The
  counterpoint bounds what the refutation gives: it removes one way deepFree n could fail (a carried absence) and
  gives no deep end at any level above 2. A fixed column y serves only k <= v_3(y), so the small shared columns
  drop out level by level.
- P2. Counterpoint: session 143's 0 of 777 prime-kept paths was a property of its gate (bases without keepSink at
  level 1); P2 carried that selection to a level where the gate does not select. Adjudication: P2 is FALSE AS STATED
  at 9 bases; the reading is that the level-1 selection fixes nothing about the rows of the level-2 legs, which is
  DP's own content. The composite kind occurs at the other three, and every composite step there is a cofactor slot.
- The wide-check rule. The wide set at level 1 is the gate itself (every base n <= 3000 with no deep end in R_1(n));
  the test read all 12, so the refutation is adjudicated on the full wide set.

### 6.3 What the outcome gives for deepFree n

- DP FALSE AS STATED at all 12 gate bases: a base without a deep end at level 1 has one at level 2. The absence of
  deep ends is not carried one level up at any base of the gate; deepFree n stays OPEN at every base.
- At the nine row bases, slotRow n 2 holds (a twin row of a level-2 leg), so levelFree n's level-2 instance and
  keepSink n 2 hold there; at n = 856, 1078 and 2353 there is no twin row of a level-2 leg (breadth-first finds no
  deep end at distance 1).

## 7. Laws and their status

- `deep_size`, `deep_high`, `level_deep`: PROVED (K105).
- keepFree n => deepFree n: written (section 2.2).
- DP: FALSE AS STATED (n = 23, k = 1).
- P2 (the first deep end is composite or detour): FALSE AS STATED (n = 23, k = 2: twin row 1621).
- The cofactor slot a* (2 - b*) = (2a* - 1) +- 6x: PROVED as K82 `slot_shift` with the factors swapped; a
  re-derivation, recorded in one line.

## 8. Open items and the next test

- CLOSED here: deepFree n in the chain (K105); DP (FALSE AS STATED); P2 (FALSE AS STATED).
- Measurement with no structural content: the tree sizes, the counts of twin columns per level.
- OPEN on the part alone: the child of DP's refutation, the mechanism that creates a deep end at level k + 1 in its
  own coordinate. The two kinds are re-readings (C3 for rows, C12 for cofactor slots); what is not on record is any
  link between the trees of two levels of one base.
- Next test (for the next session, pre-register first). TI, the tower inclusion: "for every base n >= 1 and level
  k >= 1, creach m_(k+1) m_k", i.e. R_k(n) is contained in R_(k+1)(n). If TI held, every deep end of level >= k + 1
  in R_k(n) would be a deep end of R_(k+1)(n), and deepFree n would follow from deep ends of unboundedly many levels
  in the trees of one base (R_2(550) already holds a level-14 end). Refuted by one complete tree R_(k+1)(n) without
  m_k; gate: the five complete level-2 trees (n = 23, 69, 184, 377, 422) with k = 1. Whether K50-K105 decide TI is
  the first item of its pre-registration.
- TI: FALSE AS STATED, decided by primes-ce's independent check after this session (record point applied in session
  145). R_2(23) and R_2(69) are complete and do not hold the level-1 leg columns m_1 = 437943 (n = 23) and
  m_1 = 11826117 (n = 69), so R_1(n) is not contained in R_2(n) at these two bases. TI is not run. Counterpoint: TI
  asked for the whole level-1 tree; a weaker link (the columns of R_k(n) below a size that R_(k+1)(n) covers) is not
  touched by these instances. Adjudication: TI as stated is refuted by two complete trees; the weaker link is the
  object of session 145 (the covering bound).

## 9. Files

- `work/S/session144.md` (this file).
- `session144a.py` with `session144a_out.txt` (20.9 kB) and `session144a_deep.txt` (374 kB); the full output of
  `session144a.py` (6.8 MB: every twin column found) is kept outside `work/S`, and `session144b.py` cut it to these
  two files. `session144b.py` also reads the composite steps (`session144b_out.txt`).
- `session144_axioms.txt` (1,406 lines).
- `C:/dev/primes/proofs/LineSK105Deep.lean` (imports `LineSK104Reach`), olean written; `LineSAxioms.lean` extended
  with K105.
- `unstick_S.md` section 11 and `line_S_construction.md` section 13 (the chain) and section 15 (the session list):
  deepFree n and session 144.
