# Session 5 (2026-11-21): the generator, stretches as the unit, carry-over, pair-class kernel

Script `session5.py` (modes gen, stretch, lock, holder; output of stretch in `s5_stretch.txt`).
Kernel: `GearColumnGen.lean`.

## 1. The generator, law C9. PROVED by argument (kernel statement `pair_generator` written, compile not finished)

For a prime row h >= 5 and every integer d: some x has row h striking both x and x + d exactly
when h divides (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2).
Mechanism: row h strikes x exactly when 6x = 0, 1 or -1 (mod h) (C2 read in the coordinate 6x).
Two strikes at distance d put 6x and 6x + 6d both in {0, 1, -1}, so 6d is one of the nine
differences, -2..2. Conversely each value of 6d in -2..2 is realised by a pair of tooth values.
Check: every row 5..500 and every d in 1..600, 0 mismatches.

Rows by distance (h >= 5 dividing 6d - 2 .. 6d + 2):
d = 1: 5, 7; d = 2: 5, 7, 11, 13; d = 3: 5, 17, 19; d = 4: 5, 11, 13, 23; d = 5: 5, 7, 29, 31.
Row 5 is in every list: 6d - 2 .. 6d + 2 are five consecutive integers.

The pair table from the generator. Inside a struck run of two rows, two positions of one row at
distance d need d in that row's list.
- h, k >= 17: neither row has distance 1 or 2, so neighbours belong to different rows and the
  ends of a run of three would be one row at distance 2. L = 2.
- 11 or 13 with k >= 17: 11, 13 have distance 2 and 4 but not 1; k has neither 1 nor 2. In four
  positions k holds at most the two ends, so h holds two neighbours. L = 3.
- 5 or 7 with k >= 11: the small row strikes blocks of three (distance 1 and 2), leaves two (row 5)
  or four (row 7) residues open in a row; k has no distance 1, so it adds at most one position at
  each end of one block. L = 5 exactly when k has distance 4 (k = 11, 13, 23), else 4.
- (11, 13): both rows have distances 2 and 4: they interleave three teeth each. L = 6.
- (5, 7): both rows have distance 1: L = 8 (blocks 4-6, 6-8, 9-11).

Consequence, the run law (kernel statements `sparse_row`, `sparse_run`, not yet checked): a row h > 6d + 2 never strikes x
and x + d; so a row with 6L < h + 4 (in particular h > 6L + 2) strikes a struck run of length L
at most once.

Two regimes for a run of length L: SPARSE, rows h > 6L + 2 (at most one strike inside the run);
DENSE, rows h <= 6L + 2 (several strikes possible, at the distances of the generator).

The GC window is in the dense regime for every acting row, at every q:

| q | window | L | rows (largest) | 6L + 2 | largest row / (6L + 2) | strikes of the largest row in the window |
|---|---|---|---|---|---|---|
| 191 | 33..191 | 159 | 11 rows (31) | 956 | 0.0324 | 16 |
| 1009 | 169..1009 | 841 | 21 rows (73) | 5048 | 0.0145 | 33 |
| 7553 | 1260..7553 | 6294 | 47 rows (211) | 37766 | 0.0056 | 89 |

The largest row is about sqrt(6q), the threshold about 5q, so the ratio falls like 1/sqrt(q). The
sparse regime belongs to short runs: the pair runs (L <= 8) and the stretch pieces near the
rows' own scale.

## 2. Stretches as the unit

Stretch(h) = positions [s_h, s_h'), s_h = (h^2 - 1)/6, h' the next prime. The stretches tile
every position >= 4 (s_5 = 4). On stretch(h) the acting rows are exactly the primes <= h (C3),
and by C7 its openings are those of the rows below h minus N_h.

GC_q in stretches (statement W). For q >= 185, with lo = floor((q + 1)/6) + 1, let a be the row
whose stretch holds lo and b the row whose stretch holds q:
  GC_q  <=>  E[lo, s_a') + sum over rows a < h < b of E(h) + E[s_b, q] > 0,
where E[x, y) counts open gear columns. a is the largest prime with a^2 <= 6 lo + 1 (about
sqrt(q)), b the largest prime with b^2 <= 6q + 1 (about sqrt(6q)): the window holds the stretches
of the rows from about sqrt(q) to about sqrt(6q). Checked for every q in [185, 10^5]:
0 mismatches. Example q = 1009: window 169..1009 = end piece 169..227 of row 31, the full
stretches of rows 37, 41, 43, 47, 53, 59, 61, 67, 71, and the end piece 888..1009 of row 73.

Stretch-length law, C10 (PROVED by argument; kernel statement `stretch_length`, not yet checked): l(h) = s_h' - s_h = (h' - h)(h' + h)/6
= g(2h + g)/6 with g = h' - h, and 4 | l(h). Reason: 24 | h^2 - 1 for every prime h >= 5
(`sq_sub_one_24`). Checked for every row 5..5000.

Empty stretches. Rows h <= 5000 with E(h) = 0 (33 rows): 17, 19, 29, 31, 37, 71, 83, 101, 107, 127,
137, 149, 191, 197, 227, 229, 239, 277, 461, 541, 641, 827, 1031, 1091, 1301, 1427, 1481, 1487,
1877, 1997, 2237, 2381, 3467. The pre-registered "only small rows" is FALSE AS STATED: empties
continue to h = 3467 (length 2312). The gap g = h' - h of an empty stretch is 2 in 25 of the 33,
4 in 5, 6 in 3, never 8 or more (among rows 17..3467 the gaps 2, 4, 6, 8 occur 89, 95, 117, 45
times). An empty stretch is a short stretch: l(h) = g(2h + g)/6 is smallest at g = 2.

What an empty stretch requires of the rows below (residue form; kernel statements `struck_iff_triple`,
`stretch_row_residue`, not yet checked). Write position s_h + i. Row 2 strikes s_h + i exactly when i is even,
because s_h = 0 (mod 4). Row 3 strikes it when s_h + i = 0 (mod 3). Row k >= 5 strikes it exactly
when k divides the three consecutive numbers h^2 + 6i - 2, h^2 + 6i - 1, h^2 + 6i, i.e. when
6i = -h^2 + e (mod k) for e = 0, 1 or 2. So each row below sees the stretch through the single
residue h^2 mod k, and strikes it in three classes of i mod k. E(h) = 0 exactly when every odd i
in [0, l(h)) with s_h + i not divisible by 3 is hit by some row 5 <= k < h through h^2 mod k, or
lies in N_h. Row 5's phase is fixed by h mod 5: h = +-1 gives s_h = 0 (mod 5) (row 5 strikes the
first position), h = +-2 gives s_h = 3 (mod 5).

Worked instances (first striker of every position; full lists in `s5_stretch.txt`):

h = 17, stretch 48..59 (12 positions), h^2 mod k: 5:4, 7:2, 11:3, 13:3.
48:2 49:5 50:2 51:3 52:2 53:11 54:2 55:5 56:2 57:3 58:2 59:5.
Counts: row 2 six, row 3 two, row 5 three, row 11 one. Sole strikers: 53 (11), 58 (2), 59 (5).
N_17 = {54} (6*54 - 1 = 323 = 17*19), already struck by row 2.

h = 29, stretch 140..159 (20), h^2 mod k: 5:1, 7:1, 11:5, 13:9, 17:8, 19:5, 23:13.
140:2 141:3 142:2 143:11 144:2 145:5 146:2 147:3 148:2 149:5 150:2 151:5 152:2 153:3 154:2 155:5
156:2 157:23 158:2 159:3. Counts: 2 ten, 3 four, 5 four, 11 one, 23 one. Sole: 151 (5), 157 (23).

h = 31, stretch 160..227 (68), h^2 mod k: 5:1, 7:2, 11:4, 13:12, 17:9, 19:11, 23:18, 29:4.
160:2 161:5 162:2 163:11 164:2 165:3 166:2 167:7 168:2 169:5 170:2 171:3 172:2 173:17 174:2 175:5
176:2 177:3 178:2 179:5 180:2 181:5 182:2 183:3 184:2 185:5 186:2 187:11 188:2 189:3 190:2 191:5
192:2 193:13 194:2 195:3 196:2 197:7 198:2 199:5 200:2 201:3 202:2 203:7 204:2 205:5 206:2 207:3
208:2 209:5 210:2 211:5 212:2 213:3 214:2 215:5 216:2 217:7 218:2 219:3 220:2 221:5 222:2 223:7
224:2 225:3 226:2 227:29.
Counts: 2 thirty-four, 3 eleven, 5 thirteen, 7 five, 11 two, 13 one, 17 one, 29 one.
Sole: 163 (11), 172 (2), 173 (17), 177 (3), 199 (5), 205 (5), 213 (3), 215 (5), 227 (29).

h = 37, stretch 228..279 (52), h^2 mod k: 5:4, 7:4, 11:5, 13:4, 17:9, 19:1, 23:12, 29:6, 31:5.
228:2 229:5 230:2 231:3 232:2 233:11 234:2 235:5 236:2 237:3 238:2 239:5 240:2 241:5 242:2 243:3
244:2 245:5 246:2 247:13 248:2 249:3 250:2 251:5 252:2 253:7 254:2 255:3 256:2 257:23 258:2 259:5
260:2 261:3 262:2 263:19 264:2 265:5 266:2 267:3 268:2 269:5 270:2 271:5 272:2 273:3 274:2 275:5
276:2 277:11 278:2 279:3.
Counts: 2 twenty-six, 3 nine, 5 eleven, 7 one, 11 two, 13 one, 19 one, 23 one.
Sole: 233 (11), 257 (23), 263 (19), 268 (2), 277 (11), 278 (2).

The stretches of 29, 31, 37 (positions 140..279, 140 positions) lie inside one struck run, from 138 (after the opening 137) to 282 (before the opening 283): a struck run of 145 positions, the 137 -> 283 gap of R.1. Rows 2, 3, 5 take 122 of the 140
first strikes; rows 7 and up take 18, every one of them on an odd position not divisible by 3
and not struck by 5.

## 3. Carry-over

Gear-5 lock (card gear5_lock, law 1). HOLDS on the three-tooth machine, with changes.
- Statement carried: in every maximal struck run of a machine containing row 5, row 5 strikes
  m_5(L) positions, its maximum over phases.
- Proof (four cases instead of five): row 5 now has teeth 4, 0, 1 and open residues 2, 3 only.
  The open flanks s - 1 and s + L put s - 1 and s + L in {2, 3} (mod 5). s - 1 = 3: the run
  starts on a block (s = 4) and ends at residue 1 (L = 3 mod 5) or 2 (L = 4 mod 5); s - 1 = 2:
  the run starts at residue 3 and ends at residue 1 (L = 4) or 2 (L = 0). In all four cases row
  5's count is 3 floor(L/5) + min(L mod 5, 3), the maximum.
- Changes: (a) maximal runs have L = 0, 3 or 4 (mod 5) only (in the two-tooth machine every L
  occurs); (b) the phase is pinned to s = 3 or 4 (mod 5), two phases instead of three; (c) the
  residual left to the other rows is L - m_5(L) = 2 floor(L/5) + [L = 4 mod 5] (two-tooth:
  floor(3L/5)); (d) the slot rule loses the slot 29|31: every opening is p = 2 or 3 (mod 5), so
  its members are 11|13 (p = 2) or 17|19 (p = 3) mod 30; p = 0 (mod 5) is tooth 0; (e) gear 5
  owns a flank at every opening, always exactly one (two-tooth: both flanks when k = 0 mod 5).
- Check: every maximal struck run over the full period, rows {2, 3, 5..Q} and {5..Q},
  Q = 7, 11, 13, 17, 19: 0 violations (286,720 runs at Q = 19 with rows 2, 3); L mod 5 only in
  {0, 3, 4}; opening residues mod 5 only {2, 3}.

Holder law (card theory_tree g108). HOLDS verbatim: for a fixed struck stretch the set of rows that
are the sole striker of some position can only shrink as rows are added (a position already
struck can gain strikers, never lose one, and a new row cannot become a sole striker because
every position already has one). Check: every maximal run (length >= 2) of the machines
Q = 11, 13, 17, followed through every larger prime up to 29: 19,325 runs, 0 violations.
Change: rows 2 and 3 are holders too (row 2 is the sole striker of 58 at h = 17, 172 at h = 31,
268 and 278 at h = 37).
