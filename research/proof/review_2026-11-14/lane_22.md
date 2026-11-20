# Lane 22 reader report (review 2026-11-14)

## Files and line ranges read

| file | range listed | range read |
|---|---|---|
| research/proof/top_machine_6.md | 1-876 | 1-876 |
| research/proof/top_machine_7.md | 1-823 | 1-823 |
| research/proof/top_machine_8.md | 1-759 | 1-759 |
| research/proof/top_machine_lean.md | 1-1780 | 1-1780 |

READ STATUS: every line in the lane 22 list was read, in the order listed, with the Read tool in
consecutive chunks. Nothing in the list was left unread. Nothing outside the list was opened
(other than the list file `research/proof/review_2026-11-14/lists/lane_22.txt` itself).

Line numbers below are the source line numbers of the named document. "L57" etc. are the
document's own law numbers; "(line N)" is a source line.

---

# 1. research/proof/top_machine_6.md (lines 1-876 read)

Title (line 1): "The zone of tranquillity (branch R4.b.vii)". Parent R4.b.iv, `top_machine_4.md`
(line 8). Register note (lines 3-6): "L57-L66 = W76-W85"; this document's L57-L59 "CLASH with
`top_machine_5.md`'s; the register resolves the clash".

## a. OBJECTS

1. **The machine** (lines 34-35): "`G = {primes p : q < p <= Q}`, acting in pair coordinates on `[1, N]`. Gear `g` strikes the pair `n` iff `g | n` or `g | n + 2`."
2. **Admissible** (lines 37-39): "a single integer `n` **admissible** (for `(q, Q)`) iff no gear divides it, i.e. `n` has no prime factor in `(q, Q]`. The pair `n` is open iff `n` and `n + 2` are both admissible. Write `A(q, Q)` for the admissible set."
3. **Smooth/rough split** (lines 41-43): "Every `n` factors uniquely as `n = s * r` with `s` the `q`-smooth part ... and `r` the rough part (all prime factors `> q`). `n` is admissible iff every prime factor of `r` exceeds `Q`."
4. **Stratum** (lines 46-47): "the part of the zone with `n/Q` in a dyadic band, which is what limits the smooth cofactor".
5. **Family** (lines 47, 354-356): "a pair `(s, s')` of smooth cofactors"; "Every open pair `(n, n + 2)` of the zone carries a label `(s, s')`: the smooth parts of its two members ... the pair solves `s' P' - s P = 2`."
6. **Active family** (line 48): "one whose smooth cofactor fits below the height in question".
7. **Gap alignment** (lines 21-22): "several gears' dominoes lining up into a run of struck pairs, i.e. a gap between consecutive open pairs."
8. **The zone** (lines 169, 789): "The zone `(Q, Q^2]`"; "The zone is `(Q, Q^2]`, and the manager's reading is the right definition - but its rule begins at 1."
9. **`p_1`** (lines 77-79, 595): "`p_1 = nextprime(Q)`", "the handover point is `p_1` and not `Q`".
10. **Zone record / `A(q, N)`** (lines 11-12, 573-574, 587-588): the record above the largest gear; "The `A(q, N)` of `top_machine_4.md` and the zone record of this branch are the same object".
11. **The four pair types** (lines 126-129, 358-363): (large, large), (smooth, large), (large, smooth), "(smooth, smooth) = Stormer".
12. **`nextadm(x)`** (lines 195-196, 476-477, 673-674): "min ( the least q-smooth number >= x , min over q-smooth s of s * nextprime( max(Q, ceil(x/s)) ) )".
13. **The pair walk by iteration** (lines 487-488): "take `y = nextadm(x)`; accept if `nextadm(y + 2) = y + 2`, else restart from `y + 1`".
14. **`g0`** (lines 216, 501, 522): "the first gear with `g0^2 > Q`"; "`g0 = nextprime(sqrt Q)`, so `g0^2` is the first square of a gear lying above `Q`".
15. **The proved prime-gap bound** (lines 136-139, 685-688): "max ( p' - p - 1 ) over such consecutive prime pairs" in `(Q, 2Q]` with no `q`-smooth number between.
16. **The great alignment** (lines 414-420): "The largest struck block of the whole machine begins at `s_k + 1`, one above the last `q`-smooth pair below `Q`, and runs *through the zone's lower edge* until the first open pair above `Q`."
17. **Record profile per dyadic stratum** (lines 422-441): the record taken stratum by stratum; "The profile is U-shaped".

## b. EXACT LAWS

1. **L57 (W76) zone rule** (lines 597-611): for every `n <= Q^2`, "n admissible <=> n = s P with s q-smooth and P either 1 or a prime > Q". Status: proof block lines 604-606 ("QED"); evidence "45 machines, `q = 5..17`, `Q = 50..10^4`, every cell of `[1, Q^2]`: **0 exceptions.**" (line 608). "This contains L46 (`top_machine_4.md`) as the case `P = 1`" (line 609).
2. **L58 (W77) two edges** (lines 613-623): "The first admissible `n` that is not `q`-smooth is `p_1 = nextprime(Q)`; the first `n` at which L57 fails is `p_1^2`. There is **no transition band**". Status: proof block lines 618-620; evidence "45 of 45 for each, at every `q`" (line 622).
3. **L59 (W78) stratification** (lines 625-636): "`s <= x / p_1`, and the largest `q`-smooth number below `x / p_1` is attained. In the bottom stratum `(Q, 2Q]` therefore **admissible = prime or `q`-smooth**". Status: proof block lines 631-632; evidence "**0 pairs violating `s <= n/p_1`** among 5.4 million" (line 636), `q = 5`, `Q = 10^4`.
4. **L60 (W79) family decomposition** (lines 638-655): open pairs of `(Q, Q^2]` with both rough parts large = disjoint union over `q`-smooth pairs `(s, s')` with `gcd(s, s') | 2` of `{(sP, s'P') : P, P' prime > Q, s'P' - sP = 2}`, plus finitely many with a smooth member and the Stormer pairs; "The number of families is at most `Psi(Q, q)^2`". Status: proof block lines 650-651; evidence "1,510 families, **0 with `gcd` outside `{1, 2}`**, the (large, large) type carrying 99.9916% of 5,376,501 open pairs" (lines 653-654).
5. **L61 (W80) exact count and `q`-independence** (lines 657-669): "#{admissible n <= X} = Psi(X, q) + sum over q-smooth s <= X/p_1 of ( pi(X/s) - pi(Q) ) for every X <= Q^2"; "raising `q` adds families and changes none. In particular the family `(1, 1)` contributes `pi_2(Q^2) - pi_2(Q)` at every `q`." Status: no proof block; evidence only: "13 machines, **0 mismatches** on the admissible count and on the open-pair set" (line 666); nine leading families identical at `q = 5` and `q = 11`; "440,107 is exactly `pi_2(10^8) - pi_2(10^4)`" (lines 667-669).
6. **L62 (W81) walk in the zone** (lines 671-682): the `nextadm` closed form, "an `O(Psi(x/Q, q))`-term minimum with no scan of the line". Status: no proof block; evidence "11,489,920 positions at five machines, **0 mismatches** for `nextadm`; 600,000 walks at three machines, **0 mismatches** for the pair walk, mean 2.31 to 3.50 iterations, max 40" (lines 681-682).
7. **L63 (W82) alignments always occur** (lines 684-694): "record of the zone >= max ( p' - p - 1 )". Status: proof block lines 690-691; evidence "48 machines, **0 exceptions**; the ratio of the truth to the bound is 3.22 to 24.00" (line 693).
8. **L64 (W83) record profile is a U** (lines 696-706): per-stratum records "371, 419, 187, 143, 116, 141, 141, 155, 203, 200, 242, 261, 270, 311"; "The bottom stratum makes the record at **28 of 48** machines". Status: measured; "Stratum tables at seven machines; positions at 48" (line 706).
9. **L65 (W84) no upper bound available, and the reason** (lines 708-717): "The record of the zone is therefore **exactly as hard to bound above as the gaps of the family `(1, 1)`**". Status: stated as an argument plus a "Reading"; no proof block, no evidence line other than "the truth exceeds the prime-gap bound by 3.2 to 24.0" (line 713).
10. **L66 (W85) L4 and W1 survive onto the range** (lines 719-726): "a gap of exactly 3 struck pairs - distance 4 - never occurs: **0 in 49,433,381 gaps** over seven machines"; distance-3 and distance-5 counts "agree to within 0.02% exactly when 7 is not a gear ... and disagree by 28% when it is". Status: measured, seven full spectra; "L4 (`top_machine_1.md`) was proved for a wheel, and the range inherits it because the argument is local" (lines 725-726).
11. **`g0^2 = Q (1 + O(g0/sqrt Q))`** (line 534): "measured 2.0%, 1.3%, 0.5%, 0.2% and 0.05% above `Q`"; table lines 525-532 (six values of `Q`, 1,000 to 10^7). Status: measured; no law number.
12. **Cross-check with `A(q, N)`** (lines 576-588): "**8 of 8, value and position.**" Status: measured, pre-registered to the unit.
13. **Family `(1,1)` count identity** (lines 381-382): "its count 440,107 is exactly `pi_2(10^8) - pi_2(10^4) = 440,312 - 205`". Status: measured at `q = 5`, `Q = 10^4`, and again at `q = 11`.
14. **Section 8 table "What holds without exception"** (lines 841-854): twelve statements each with exception count **0**: zone rule (45 machines), handover (45), first failure at `nextprime(Q)^2` (45), stratification bound (5.4 million open pairs), family gcd (1,510 families, 5.4 million pairs), enumeration = sieve (13 machines), exact count (13), `nextadm` (11,489,920 positions), pair walk (600,000 walks), record >= prime-gap bound (48 machines), cross-check tm4 (8 machines), no gap of distance 4 (49,433,381 gaps).

## c. UNEXPLAINED REGULARITIES

1. Distance-3 and distance-5 gap counts nearly equal exactly when 7 is not a gear (lines 467-470, 721-723): "297,276 against 297,230 at `q = 7`, 432,223 against 432,253 at `q = 11`, but 146,337 against 186,660 at `q = 5`". The document names it "W1 (`top_machine_1.md`) surviving from the wheel onto the range as an approximate equality"; no mechanism for the approximate equality on the range is given here.
2. At the largest machines the record is always low in the zone (lines 449-450): "At the largest machines measured (`Q = 10^4`, all six values of `q`) the record is at 1.35 to 2.63 `Q` in every case." The U competition is described (lines 442-446) but which end wins is not derived; "The bottom wins at **28 of 48** machines, and the losses are close" (line 448).
3. Truth-to-bound ratio (line 411): "Record `>=` the proved bound at 48 of 48, ratio 3.22 to 24.00". No mechanism for the size of the excess.
4. `record/(log Q)^2` climbs 1.60 to 4.94 (lines 566-569): "which is what a first-hit maximum over a set of density `~ 1/(log Q)^2` in a window of length `~ Q` does ... but the sample is seven points and no law is claimed."
5. The first open pair above `Q` is a few cells in (lines 417-419): "7, 5, 25 and 19 cells into the zone" at `Q = 10^4, 3,162, 2,000, 1,000` (`q = 5`). Stated as a fact ("because the first open pair above `Q` is close to `Q`"); no mechanism.
6. Length-1 gaps dominate (line 464): "length 1 is by far the commonest (21% to 44% of all gaps)". No mechanism.
7. Pair-walk cost (lines 496-497, 682): "2.3 to 3.5 iterations", max 23, 24, 40. No mechanism.
8. Mirror families have near-equal counts in the census table (lines 371-379): (3,1) 313,608 / (1,3) 312,952; (1,5) 129,590 / (5,1) 128,924; (2,4) 125,011 / (4,2) 124,660; (1,9) 112,132 / (9,1) 111,819. The table shows it; the document makes no remark on it.
9. Both record endpoints are `(1,1)` "at 4 of 6 machines with `Q = 10^4`" but "13 of 42" overall (line 829, lines 455-456). Conditional statement given (lines 457-459); no mechanism for when the bottom stratum makes the record.
10. Open density peaks "near `x = Q^{1.5}`" (lines 325-328): two forces are named; the location of the peak is not derived.

## d. OWNER'S WORDS

1. Lines 16-19, verbatim: "I think there is something close to Q - sqrt(Q), or the first gear whose square is greater than Q, which after which there is a zone of tranquillity; that zone should be completely knowable, and ideally we should be able to know if and where upper machine gap alignments always occur in that zone and how big they are."
   Followed through: yes, it is the whole branch. What happened, part by part:
   - "`Q - sqrt(Q)`": "**Nothing is at `Q - sqrt(Q)`.**" (line 516); "`Q - sqrt(Q)` is not an edge of anything: at `q = 5`, `Q = 10^4` it sits 9,740 cells inside a single struck block that runs from 161 to 10,006" (lines 793-795). A reading was kept: "`N - sqrt(N)` is the *length* of the region above the largest gear, not an edge inside it" (lines 863-864; prediction Z13 lines 206-214).
   - "the first gear whose square is greater than Q": pre-registered Z14 predicted nothing there (lines 216-220); result "**refuted, in the owner's favour**: `g0` is inert, but `g0^2 = Q(1 + o(1))` **is** the zone's lower edge" (line 835); "**The owner's second number is right.**" (line 772).
   - "that zone should be completely knowable": "**The zone is completely knowable in four senses and unknowable in one.**" (line 797): rule, enumeration, count, walk; not as a bound (lines 715-717).
   - "if and where upper machine gap alignments always occur ... and how big": "**Alignments always occur, and we know where and how big.**" (line 804); proved floor L63; record 183 to 419 at `1.35 Q` to `2.63 Q` at `Q = 10^4` (lines 808-810).
2. Lines 24-25, "Construction rule (R4, owner): the top machine on the raw line, on its own; no clutch, no bottom machine beyond `q`-smoothness as a definition; no interpretation against the twin conjecture." Followed: "No interpretation against the twin conjecture is offered; the clutch does not appear." (line 814).
3. Lines 21-22: "*Gap alignment* here means what the owner means" (definition adopted, see a.7).

(Lines 59-60 attribute Z1 to "the manager's reading", not to the owner.)

## e. CLOSINGS

1. "`Q - sqrt(Q)` as an edge of the zone" (lines 860-864). Class (i), refuting instance quoted: "At `q = 5`, `Q = 10^4` the whole of `(160, 10,007)` is one struck block of 9,846 pairs and `Q - sqrt(Q) = 9,900` is inside it; the rule, the density and the striker statistics are the same on both sides."
2. "A monotone density through the zone" (lines 865-867; also 329). Class (i): "the density is unimodal, 0.0140 at the bottom, 0.0771 near `Q^{1.5}`, 0.0482 at the top."
3. "The record is always made at the bottom of the zone" (lines 868-870). Class (i): "False at 20 of 48 machines"; instance "at `q = 5`, `Q = 3,162` the top of the zone wins 200 against 193" (lines 448-449).
4. "The record block is always bounded by two twin primes" (lines 871-873; 455-461). Class (i): "True at 13 of 42, and at 4 of 6 at the largest `Q`"; instance "At `q = 5`, `Q = 3,162` the record's endpoints are `(1, 3)` and `(2, 24)`" (line 459).
5. "An upper bound on the zone record" (lines 874-876). Class (iii), closed by a label: "Not attempted beyond identifying the obstruction, which is exact (L65): the bottom stratum of the zone is the family `(1, 1)`. This is where the branch stops, by the rule against re-deriving; the object is named, not attacked." Supporting text: L65 "any such bound is a lower bound for a linear twin-prime problem" (lines 710-711); prior-art line "the families `s'P' - sP = 2` are the general linear prime pairs of the Hardy-Littlewood conjectures, and unconditional gap bounds for the family `(1, 1)` are not available - which is L65" (lines 781-783). Pre-registered as Z9 before any computation (lines 161-165): "no unconditional upper bound can be produced by this branch". No refuting instance.
6. Z14 "nothing at `g0` or `g0^2`" (lines 216-220). Class (i): refuted by the table at lines 525-532 ("`g0^2` is another matter", line 522).
7. Z11 monotone growth of the record with `Q` (line 832). Class (i): "the growth is not monotone (137 at `Q = 500` against 119 at `Q = 1,000`)".
8. A growth law for the zone record (lines 566-569). Class (v)-with-stated-reason: "Nothing is fitted here ... the sample is seven points and no law is claimed." (Pre-registration line 190: "**no fit is offered until the mechanism is measured.**")

## f. LOOSE ENDS

1. Upper bound on the zone record: "the object is named, not attacked" (line 876); parent's standing note "*OPEN: a bound above the zone*" (line 12) remains open in the sense of a bound.
2. Growth of the zone record with `Q`: "no fit is offered until the mechanism is measured" (line 190); "no law is claimed" (line 569). Nothing later in the document picks it up.
3. Z3's two further predictions are not reported in the results: "thereafter the density of rule-failures among admissible numbers grows like the density of numbers with exactly two prime factors above `Q`" (lines 88-89) and "the general rule on `(Q^k, Q^{k+1}]` is 'smooth times at most `k` primes above `Q`'" (lines 91-92). Section 3.1 and the scorecard (line 824) report only the first failure at `p_1^2`.
4. Z11's position claims: "the zone record's position as a fraction of `Q^2` tends to 0 like `1/Q`, while as a multiple of `Q` it stays bounded" (lines 187-188). The scorecard line 832 reports growth and the ratio; position/`Q` values in the table include 229.02, 3,124.95, 95.33 (lines 547, 551, 556); line 565-566 states "falls like `1/Q`" at `Q = 10^4` only.
5. Hand estimate "about 100 smooth values `s <= 10^4`" and "a few thousand ordered pairs" (lines 110-112) against measured "1,510 distinct `(s, s')` families are used, out of 175 smooth values below `Q`" (line 365): the scorecard (line 825) does not compare the two.
6. The record made at the top of the zone: "when it is made at the top of the zone its endpoints carry large cofactors" (lines 458-459); the top-of-zone record blocks (endpoints `(1,3)`, `(2,24)`; `(2,4)`, `(1,3)`, `(1,5)`, `(2,12)`, lines 459-461) get no further treatment.
7. W1 on the range as "an approximate equality" (line 470): no follow-up on the 0.02% residual.
8. (smooth, large) / (large, smooth) pairs "computable from the **finite smooth list alone**" (lines 127-128): counts 229 and 220 are reported (lines 361-362); the computation from the smooth list alone is not separately reported.

## g. CONSTRUCTION ARGUMENTS

1. Zone rule (lines 604-606): "Admissible means every prime factor of the rough part of `n` exceeds `Q`. Two such primes have product `> Q^2 >= n`, so at most one occurs, and it occurs to the first power for the same reason." Reaches QED. Stops at `p_1^2`: "L57 fails first where two primes above `Q` can multiply below the tested height, i.e. at `p_1^2`" (lines 619-620).
2. No transition band (lines 72-74, 618): "for `n <= Q` a prime factor `> Q` cannot divide `n` at all. So the two rules never disagree"; "Below `p_1` no prime exceeding `Q` divides any `n`, so `P = 1` is forced". Reaches QED.
3. Stratification (line 631): "`s = n/P < x/Q`, and `P >= p_1` gives `s <= x/p_1`; attainment is by taking `P = p_1`." Reaches QED.
4. Bottom stratum (lines 141-142): "in `(Q, 2Q]` a smooth cofactor `s >= 2` would force `P = n/s <= Q`, so admissible means prime or `q`-smooth". Complete.
5. Family gcd (lines 650-651): "`gcd(s, s')` divides `s'P' - sP = 2` because `P, P'` exceed `Q` and are therefore coprime to every smooth number." Reaches QED.
6. Alignments must occur (lines 690-691): "By L59 an admissible `n` in `(Q, 2Q]` is prime or `q`-smooth; an `n` strictly inside a prime gap is neither." Reaches QED as a lower bound. Stops at the bound: "the truth is 3.2 to 24.0 times that floor" (line 806).
7. Upper bound cannot be had (lines 708-713): "An upper bound on the record would need a lower bound on the density of open pairs in a short interval above `Q`; by L59 the open pairs there are the solutions of `P' - P = 2` in primes above `Q`, so any such bound is a lower bound for a linear twin-prime problem." Exact stop line: lines 875-876, "This is where the branch stops, by the rule against re-deriving; the object is named, not attacked."
8. The U (lines 326-328, 442-446): "Two forces: the number of usable cofactors grows with height, but each family's own density falls like `1/(log(x/s) log(x/s'))`, and at the top of the zone `log x = 2 log Q`"; "At the bottom the zone is family-starved ... but the stratum is short; at the top there are 1,510 families but `log x = 2 log Q`". Stops at the measured tally: "The bottom wins at **28 of 48** machines" (line 448).
9. Nothing at `Q - sqrt(Q)` (lines 81-82, 518-520): "the smooth rule holds unchanged from 1 up to `p_1`, so no density, rule or striker change can be located there"; "No density, no rule and no striker statistic changes there, because there is nothing there to change." Complete.
10. The great alignment belongs to `[1, Q]` (lines 416-420): "Its part inside the zone is short, because the first open pair above `Q` is close to `Q`". Stops at the four measured values (7, 5, 25, 19 cells).
11. `q`-independence (lines 384-387, 662-663): "Raising `q` adds families; it never changes one ... counts each of which is a property of the integers and not of the machine." Stated with evidence (nine families at `q = 5` and `q = 11`); no proof block.
12. Non-monotone growth (lines 561-562): "because the record is the maximum of two competing objects that each have their own scatter". Stops there.
13. `g0^2` as the edge (lines 535-537): "it names `Q` in the machine's own vocabulary - the first gear whose square has left the region in which every gear strikes its own square." Supported by the table lines 525-532.
14. The walk (lines 677-679): "The mex over residues of L30 ... is replaced, in the zone, by a minimum over smooth scalings of the next-prime function: the walk in the zone is a prime-gap object, not a residue object." Evidence only.
15. L4 on the range (lines 725-726): "the range inherits it because the argument is local." Stops there (argument itself is in `top_machine_1.md`).

---

# 2. research/proof/top_machine_7.md (lines 1-823 read)

Title (line 1): "Closing the wheels' open laws (branch R7)". Parents `top_machine_4.md` (L53 an
"*observation*") and `top_machine_2.md` (L25 "OPEN claim verified to `d = 16`") (lines 5-9).
Numbering note (line 3): this document's L67-L75 are register numbers W86-W94.

## a. OBJECTS

1. **The wheels** (lines 11-13, 364-366): "the top machine `G` as a wheel of pairwise coprime odd gears acting on the pair coordinate"; "`G` is a finite set of pairwise coprime odd integers `g >= 3` (gears), acting on the pair coordinate by striking `n` when `n = 0` or `n = -2` mod `g`; `m = |G|`, `W = prod G`, `q' = min G`".
2. **`F_top(G)`** (lines 12-13, 366): "the longest run of consecutive struck pairs per period".
3. **Gap census `N_d(G)`** (line 13) and "the covering problem of L16 that both reduce to".
4. **Free / loaded wheels** (lines 13-15): "Free wheels = every gear above `2m`; loaded wheels = small gears present".
5. **Core / tail** (lines 14-15, 29, 367): "core gears = those at most `F + 1`; tail gears = the rest"; "`core(L) = {g in G : g <= L + 1}` and `t(L) = #{g in G : g > L + 1}`".
6. **Core phase vector** (lines 29-31): "assigns each core gear a residue and leaves the uncovered set `U = [0, L) \ (union of the core gears' traces)`".
7. **Domino cost `D(U)`** (lines 31-32, 394-395): "the sum, over the maximal step-2 runs of `U` inside each of the two parity classes, of `ceil(run/2)`".
8. **Trace of a gear** (lines 370-371): "a residue `a = (-x) mod g`; the gear's **trace** in `[0, L)` is `{c in [0, L) : c = a or a - 2 mod g}`".
9. **Pieces** (lines 40-41, 211-216): "a distance-2 domino or a single cell"; the **end pair** `{0, L-1}` (at `g = L + 1`) and the **wrap pair** `{0, L-2}` or `{1, L-1}` (at `g = L`); together "the ends-joining pieces" (lines 218, 693-694).
10. **Empty-core cost `D(L)`** (lines 64-67): "`D(L) = ceil(ceil(L/2)/2) + ceil(floor(L/2)/2) = 2 floor(L/4) + min(L mod 4, 2)`".
11. **`Lcap(G)`** (lines 304, 450): "`max { L : L <= 2 t(L) + sum over core of 2 ceil(L/g) }`".
12. **Universal regime** (lines 89, 484-485): "`g > d + 2` for every gear".
13. **`A(S)`, `e(S)`, `c_e(d)`, `M_k(d)`** (lines 89-92, 485-487): "`A(S) = {0, 2, d, d + 2} union {j, j + 2 : j in S}`", "`e(S) = |A(S)|`", "`c_e(d) = sum over S with e(S) = e of (-1)^{|S|}`", "`M_k(d) = sum_e c_e(d) e^k`".
14. **Pieces `J_p` and `r(d)`** (lines 95-97, 489-492): "`r(d)` = the least number of pieces `J_p = {p-2, p} n [1, d-1]`, `p in [1, d+1]`, `p != 2`, `p != d`, whose union is `[1, d-1]`", "`r(d) = infinity` when no such family exists".
15. **`B`, `u_p`, `f`** (lines 494-498): "`B = {0, 2, d, d+2}`", "`u_p(x) = 1 - prod_{j in J_p} (1 - x_j)`, the indicator that `p` is covered by one of the chosen dominoes", "`f(x) = 4 + sum over p not in B of u_p(x)`".
16. **Lean-shape definitions** (lines 546-560): `Offs`, `E` ("`E_g(S)`, the forbidden residues of n modulo g"), `ConsecOpen`, `Ncount`.
17. **K1, K2, K3** (lines 562-595): local characterisation; inclusion-exclusion over the interior positions with event "`A i` = position `n + i` is *not* struck"; CRT product per subset.
18. **The ledger classes** (lines 610-613): "(a) closed by this branch, (b) a measurement or a compute cutoff with no structural content, (c) the twin conjecture in disguise and not the wheels' business, (d) genuinely open on the wheels alone."

## b. EXACT LAWS

1. **L67 (W86) piece law** (lines 369-391): trace of `g > L + 1` is "always a subset of a distance-2 domino, and always inside one parity class"; `g = L + 1` may show the end pair; `g = L` a wrap pair; `g <= L - 1` a `g`-periodic trace. Status: proof block lines 379-386 ("QED"). Reading (line 388): "**A gear can join the two ends of the window if and only if `g <= L + 1`.**"
2. **L68 (W87) matching lemma** (lines 393-408): "`U` is contained in the union of `k` pieces, each a distance-2 pair or a single cell, **iff** `k >= D(U)`." Status: proof block lines 398-405; evidence "32,766 sets, **0 mismatches**" (`L = 1..14`).
3. **L69 (W88) loaded record rule** (lines 410-446): "`[0, L)` is coverable <=> min over core phase vectors of `D(U)` <= `t(L)`"; "`F_top(G) = max { L : min over core phase vectors of D_L(U) <= t(L) }`". Status: proved, necessity lines 421-425, sufficiency lines 427-435, monotonicity lines 437-440; evidence "**0 mismatches** against a full-period cyclic scan on **6,659** pairwise-coprime odd gear sets with period up to 24,000,000, of which **5,006 are loaded**; **0 of 13** ...; **0 of 8,855**" (lines 442-445).
4. **L70 (W89) capacity bound** (lines 448-458): "`F_top(G) <= Lcap(G)`". Status: proof block lines 452-453; evidence "37 gear sets, **0 violations**; equality at 10 of them, all with an empty core".
5. **L71 (W90) parity law, derived** (lines 460-467): "`max { L : D(L) <= m } = 2m - (m mod 2)`. Hence for a free wheel `F_top = 2m - (m mod 2)`". Status: derived as corollary of L69 (derivation lines 241-249); evidence "`m = 1..200`, **0 mismatches**; ... `L = 0..399`, **0 mismatches**".
6. **L72 (W91) sharp threshold, derived** (lines 469-482): "`q' >= 2m + 1` (`m` even), `q' >= 2m + 3` (`m` odd)". Status: derived (cases lines 473-478); evidence "8 values of `m`, three values of `q'` each, **0 mismatches**".
7. **L73 (W92) moment vanishing** (lines 484-510): "`M_k(d) = 0` for every `k` less than `r(d)`". Status: "PROVED", proof block lines 494-510; verified "exact over `d = 2..26`, up to 33,554,432 subsets per length, integer arithmetic, **0 failures**" (lines 314-315).
8. **L74 (W93) `r(d) = D(d - 1)`; `d = 4` degenerate** (lines 512-526). Status: argued in the statement from L68 ("singletons never reduce the count"); evidence "`d = 2..20`, **0 mismatches** (`d = 4` returning IMPOSSIBLE); the first non-vanishing `k` of `M_k(d)` equals `r(d)` at every `d = 2..26`, **0 exceptions**; `M_k(4) = 0` measured at `k = 0..8`".
9. **L75 (W94) degree law's converse** (lines 528-534): "`M_{r(d)}(d) != 0` at every `d = 2..26` except `d = 4`: **0 exceptions of 24**." Status: "measured"; "*Not proved*". "With L73 this makes `deg N_d = m - r(d)` exact".
10. **Free tiling iff parity law** (lines 291-299): "**the cover is a free tiling exactly when the parity law holds**". Status: derived in text ("L55's equivalence (b) = (c), derived").
11. **Wrong-boundary control** (lines 223-234): core `{g <= L}` against the scan: "**605**, every one exactly 1 short"; "sets where a break is even possible (`F + 1` is a gear) ... 1,422"; "At the other 817 the boundary gear is present at `L + 1` but the cover does not need it". Status: measured on 6,659 sets.
12. **Triple/quadruple tables reproduced** (lines 189-192): "`m = 3` gives `F = 5` at 1,330 sets and `6` at the 210 containing 7; `m = 4` gives `8` at 5,985 and `9` at the 1,330 containing 7". Status: computed from the rule, 0 of 8,855 mismatches.
13. **`r(d)` and `M_{r(d)}(d)` tables, `d = 2..26`** (lines 320-328). Status: exact computation; `r(d)` "computed three ways ... **0 mismatches**" (lines 316-318).
14. **Universal signatures** (lines 332-335): "`c_e(3) = c_e(5) = (1, -2, 1)` at `e = 4, 5, 6`"; "`c_e(6) = (1, -1, -3, 5, -2)` at `e = 4..8`". Status: computed, agree with published.
15. **K1, K2, K3 and assembled L22** (lines 562-602): "`N_d(G) = sum over S subset of [1, d-1] of (-1)^{|S|} prod over g in G of (g - |E_g(S)|)`". Status: proof sketches (lines 568-570, 580-583, 593-594); "Verified assembled: 5 wheels, `d = 1..10`, **0 mismatches**"; not in the kernel (ledger (d) item 3).
16. **Section 10 table "Holds without exception (the count)"** (lines 787-802): fourteen rows, each **0** exceptions (the wrong-boundary row: "605 of 6,659 ... **0** other sizes of failure"; capacity bound "**0** (exact at 10)").

## c. UNEXPLAINED REGULARITIES

1. Non-cancellation at `k = r(d)` (lines 528-534, 816-819): "`M_{r(d)}(d) != 0` at every `d = 2..26` except `d = 4`: **0 exceptions of 24**"; "no argument here rules out cancellation".
2. The values of `M_{r(d)}(d)` (lines 323, 328): -2, 2, 0, 2, -18, 96, 24, 24, -480, 6480, 1440, 720, -25200, 645120, 120960, 40320, -2177280, 90720000, 14515200, 3628800, -279417600, 17244057600, 2395008000, 479001600, -49816166400. Tabulated; no closed form is given (the document says only that the coefficient "is `r(d)!` times an alternating sum over the minimal covers", lines 532-533).
3. Which sets break under the wrong boundary (lines 229-237): 605 of the 1,422 sets where `F + 1` is a gear break; described as "the ones whose record cover genuinely needs the ends-joining piece", with examples (`{7,9,11}`, `{7,11,13}`, `{7,9,13}`); no criterion is given for the 605 against the other 817 beyond the `q' = F + 1` case.
4. Capacity-bound slack on loaded wheels (lines 305-310): "slack 6 at `{13..41}` (18 against 24), 9 at `{7,11,13,17}` (9 against 18), 123 at `{7..31}` (32 against 155)"; "progressively loose"; no rule for the slack.

## d. OWNER'S WORDS

none quoted. (Scope statements appear without attribution: line 15 "Nothing on a range, nothing about the motor, no clutch."; line 762 "No interpretation against the twin conjecture is offered; no clutch, no motor." The numbering note at line 3 is signed "harvester, 2026-09-06".)

## e. CLOSINGS

Ledger (a), "Closed by this branch - 6" (lines 615-624). These are closings by a proof or derivation in this document (positive closures; none of classes (i)-(v) names that case, nearest is "proved inside the repo"):
1. "L31 as a formula" (line 619): "**closed**: L69, an iff with both directions proved".
2. "The vanishing moments" (line 620): "**closed**: L73, proved; verified to `d = 26`".
3. "`r(d)` in closed form" (line 621): "**closed**: L74".
4. "L26's `d = 4` exception" (line 622): "**closed**: not an exception - `r(4) = infinity`".
5. "L18 universal record multiplicity" (line 623): "**closed** modulo L75" (L75 is "*Not proved*", line 532).
6. "free-domino tiling iff `q' > F + 1`" (line 624): "**closed**: the cover is a free tiling iff `D(F) <= m` iff `F = 2m - (m mod 2)` iff the parity law".

Ledger (b), "Measurements or compute cutoffs, no structural content - 5" (lines 630-638):
7. "The census beyond `d = 20`" (line 634). Closed with the words "a cost, not a law: both routes are `2^(d-1)`". Class: nearest (iv) (closed as a cost / a count); no refuting instance.
8. "The largest ladder rungs are lower bounds" (line 635). "a search cutoff. L69 decides any single length exactly and L70 caps the ladder in closed form". Class: nearest (iv)/(v), reason given is cutoff.
9. "L32, L33 and L21 at small `q'`" (line 636). "a budget item, and in any case range statements, not wheel ones". Class: (v) with a budget reason / relabelled as outside the wheels.
10. "L18 below `q' = 7`" (line 637). "not a law there, and L25 already says why: the gear-independence hypothesis `g > d + 2` is violated. Nothing left to find". Class: (ii), cited to L25.
11. "A bijection behind W1" (line 638). "answered no - every shift and reflection refuted - and L24 plus this branch's `c_e(3) = c_e(5) = (1,-2,1)` give the reason: an identity of integer signature *vectors*, not of sets". Class: (i) (refutations are in `top_machine_1.md` / `top_machine_2.md`, not quoted here).

Ledger (c), "The conjecture in disguise - 2, and NOT the wheels' business" (lines 640-649):
12. "An upper bound on the zone record" (line 644). Class (iii): "an upper bound on the record is a lower bound for a linear twin-prime problem. **This is the range, not the wheels**". No refuting instance.
13. "An upper bound on the walk above `Q`" (line 645). Class (iii): "a two-dimensional sieve lower bound in a short interval. Again the range, not the wheels". No refuting instance.

Section 11 "Dead ends" (lines 806-823):
14. "The additive form `F_core + 2t - defect`" (lines 808-810). Class (i) by citation: "Already refuted in `top_machine_4.md` (L54)"; reason "a core gear inside a longer window contributes `2 ceil(L/g)` cells, and the additive form prices it at 2. Not re-entered."
15. "Making the minimisation cheap by pruning alone" (lines 811-815). Class (v)-with-reason: "still exponential; no polynomial route was found in this branch". Survives as ledger (d) item 1.
16. "Proving `M_{r(d)} != 0` by the same top-coefficient argument" (lines 816-819). Stopped: "The argument that kills `k < r(d)` says nothing at `k = r(d)` ... left as a stated open item rather than asserted." Class: not closed, left open.
17. "Reading `r(d)` off the census by a transfer matrix" (lines 820-823). "Not re-entered - `top_machine_2.md` already showed the DP has `2^(d-1)` states." Class: (ii) by citation of a cost.

Scorecard:
18. P3's named refuting instances (line 772). Class (i): "the three sets named in advance (`{9,11,13,17}`, `{13,17,19,23,29,31}`, `{17,19,23,29,31,37,41,43}`) are **not** among them."
19. P4's scan range (line 773): "The scan cap was lowered from the pre-registered `2 x 10^8` to `2.4 x 10^7` so that all 6,659 sets could be scanned inside the lane's budget". A reduction of a pre-registered range, reason: budget.

## f. LOOSE ENDS

1. Ledger (d) item 1 (lines 653-659): "is there an algorithm polynomial in `L` and `|core|` (or a closed form) for `min over core phase vectors of D_L(U)`?" Attack named (transfer matrix / DP). "This is the natural child branch." (Not picked up within this document; `top_machine_8.md` is that child branch, see section 3 of this report.)
2. Ledger (d) item 2 (lines 660-665): "`M_{r(d)}(d) != 0` (L75). Measured 0 exceptions to `d = 26`, unproved." Attack named: "the sum is a product of two one-dimensional sums; evaluate them." "This is the one arithmetic step between L73 and a full proof of L25" (lines 533-534).
3. Ledger (d) item 3 (lines 666-668): "L22 in the kernel. The shape is now written ... only K2's general `Finset.powerset` inclusion-exclusion is new machinery."
4. Ledger (d) item 4 (lines 669-674): "A per-gear parity-refined bound ... ask whether the refined `Lcap` equals `F_top` ... whether it is ever tight on a loaded wheel."
5. Lines 602-604: "Carrying L22 into the kernel carries L4, L9, L15, L18 and (with L73 and L74 ...) L25 and L26 with it." Stated as a consequence, not done here.
6. L18 "closed modulo L75" (line 623): rests on the unproved item 2.
7. `r(d)` by independent exact set cover only "to `d = 20`" (lines 316-317, 521) while the moments run to `d = 26`.
8. Line 634: "a specific wheel with small gears still needs the full sum" (census beyond `d = 20`).
9. Line 773: gear sets with period between `2.4 x 10^7` and the pre-registered `2 x 10^8` were not scanned.
10. Line 3 / register: "Future documents number from W103."

## g. CONSTRUCTION ARGUMENTS

1. What a gear can show (lines 379-386): "The two teeth are the residues `a` and `a - 2` mod `g`. Each residue class meets a window of length `L <= g` in at most one cell, so for `g >= L` the trace has at most two cells, at positions `c1 = c2 + 2` or `c1 = c2 + 2 - g`. The second case needs ... `g <= L + 1`; so for `g > L + 1` only the first occurs and the two cells differ by exactly 2." Reaches QED.
2. Pre-registered form of the same (lines 46-50): a gear `g > L + 1` shows a domino or one cell "*because* its two teeth are at distance 2 and `L - 1 < g - 2`".
3. Ends-joining pieces cross parity (lines 218-220, 389-391): "their separations are `L - 1` and `L - 2`, not 2, so at the corresponding parity of `L` they cross parity - the only pieces in the whole machine that can. Counting `g = L + 1` as a tail gear therefore breaks the rule."
4. Matching lemma (lines 398-405): "A piece meets `U` in at most two cells and those two are at distance 2, hence in the same parity class ... That graph is a disjoint union of paths ... a path on `j` vertices has maximum matching `floor(j/2)`". Reaches QED.
5. Necessity of L69 (lines 421-425): "the tail gears must cover `U`. By L67 each tail gear's trace is contained in a distance-2 domino, so by L68 covering `U` needs at least `D(U)` of them".
6. Sufficiency of L69 (lines 427-435): "Since `g > L + 1` and `0 <= c < L`, the residues `c` and `c + 2` are their own representatives modulo `g` ... The gears are pairwise coprime, so CRT produces a single `x` realising every chosen phase simultaneously". Reaches QED.
7. Monotonicity (lines 437-440): "restricting a cover of `[0, L)` to `[0, L')` for `L' < L` leaves the same phases covering every cell - so the coverable lengths are an initial segment".
8. Capacity bound (lines 452-453): "A cover of `[0, L)` covers `L` cells; by L67 a tail gear's trace has at most 2 cells and a core gear's at most `2 ceil(L/g)`." Reaches QED; stops as a bound: "progressively loose on loaded wheels with small gears" (line 307); refinement left as ledger (d) item 4.
9. Parity law (lines 241-249): empty core, "its two parity classes are single step-2 runs of `ceil(L/2)` and `floor(L/2)` cells"; "The defect `-(m mod 2)` is the one cell with no partner inside its own parity class."
10. Threshold, even `m` (lines 280-283): "the core gear sits at `g = L`, its ends-joining piece is the wrap pair `{0, L-2}`, and what remains is two step-2 runs of `m` and `m - 1` cells: cost `m/2 + m/2 = m`, one more than the `t = m - 1` tail gears. The cover fails".
11. Threshold, odd `m` (lines 285-289): "what remains is two runs of `m - 1` cells **each** - and `m - 1` is even, so each tiles exactly ... The cover closes; the parity law dies ... That single parity bit - whether `m - 1` is even - is the whole of the `+2`."
12. Free tiling iff parity law (lines 292-297): "(since `D` is non-decreasing) iff `F <= 2m - (m mod 2)`; and `F >= 2m - (m mod 2)` always (attainment, which needs no hypothesis at all)".
13. When a break is possible (lines 229-231): "A break *requires* `F + 1` to be a gear, because at length `L` the only gear whose classification changes is `g = L + 1`". Exact stop: "the record actually drops at **605** of those 1,422 - the ones whose record cover genuinely needs the ends-joining piece" (no criterion follows).
14. Why the three named sets do not break (lines 234-237, 772): "at `q' = F + 1` ... the record is already a free tiling".
15. Why 7 splits the triple/quadruple tables (lines 191-192): "because 7 is the only gear among 7..97 that is at most `L + 1` at those record lengths".
16. Moment vanishing (lines 502-510): "a monomial of the multilinear form of a function that does not depend on some variable `x_j` cannot be the full monomial ... if fewer than `r(d)` pieces are available in any term - which is the case whenever `k < r(d)` ... no term depends on all `d - 1` variables". Reaches QED. Exact stop: lines 532-534, "*Not proved:* the top coefficient at `k = r(d)` is `r(d)!` times an alternating sum over the minimal covers, and no argument here rules out cancellation"; again lines 816-818.
17. `r(d) = D(d-1)` and `d = 4` (lines 513-519, 337-343): "By L68 singletons never reduce the count ... The two excluded pieces `J_2` and `J_d` are also singletons ... **except at `d = 4`**, where they are the only pieces containing position 2 at all; there the covering is impossible".
18. Additive form (lines 809-810): "a core gear inside a longer window contributes `2 ceil(L/g)` cells, and the additive form prices it at 2."
19. Cost of the minimisation (lines 658-659): "the run structure of `U` is local, so the cost is a sum of local terms and the obstruction is only the phases' global periodicity." Exact stop: line 813, "no polynomial route was found in this branch".
20. No primality used (lines 170-171, 358): "nothing in this branch uses primality, only pairwise coprimality and oddness"; "The composite gear 9 behaves like any other gear at every stage".
21. K1 / K2 / K3 (lines 568-570, 580-583, 593-594): "Proof in one step from the definitions ... No arithmetic beyond `mod` rewriting"; "no property of the machine enters"; "exactly the existing `wheel_count` argument with the per-gear allowed set `Finset.range g \ E d S g`". Stop: not yet in the kernel (line 666).
22. Zone record bound restated (line 644): "by L59 the zone's open pairs are `P' - P = 2` in primes above `Q`; an upper bound on the record is a lower bound for a linear twin-prime problem." Stop: "**This is the range, not the wheels**".

---

# 3. research/proof/top_machine_8.md (lines 1-759 read)

Title (line 1): "The wheels' last open laws (branch R8)". Parent `top_machine_7.md` (R7), whose
ledger 6(d) left four items (lines 5-9). Numbering note (line 3): laws here are register W95-W102.
Spawning observation (lines 9-11): R7's attack note "the minimal covers are enumerable in closed
form ... so the sum is a product of two one-dimensional sums; evaluate them."

## a. OBJECTS

1. **The wheels** (lines 13-18): "pairwise coprime odd gears `G` acting on the pair coordinate with teeth `0` and `-2` (dominoes `{x, x+2}`), the record `F_top(G)`, the gap census `N_d(G)`, and the covering problem both reduce to"; core gears `<= L + 1`, tail the rest; domino cost `D(U)`.
2. **Pieces of length `d`** (lines 27-28): "the family `J_p = {p-2, p} n [1, d-1]`, `p in [1, d+1]`, `p != 2, d` (L73)".
3. **Cover** (line 28): "a subfamily whose union is `[1, d-1]`".
4. **`C_t(d)`** (lines 28-29): "the number of covers with exactly `t` pieces; a *minimum cover* has `t = r(d)`".
5. **Half-index** (lines 29-31): "the coordinate `i = c/2` on the even cells and `i = (c-1)/2` on the odd cells of a window, in which a domino `{c, c+2}` is an adjacent pair `{i, i+1}`".
6. **Half-turn** (lines 31-32): "`H = 2^{-1} mod W_core = (W_core + 1)/2` (not to be confused with the *antipode* `n = 2, -4` of document 1 or the column antipode `(P +- 1)/2`)".
7. **`mu(P)`** (lines 49-50, 476): "sum over T subset of P with union T = [1,d-1] of (-1)^{|T|}".
8. **Cover polynomial** (line 89): "`sum_t C_t(d) (1 - z)^t z^{d + 3 - t}`".
9. **`P_G(e)` and `Delta`** (lines 100-101, 461): "`P_G(e) = prod_{g in G} (g - e)` and `Delta` the forward difference in `e`".
10. **`W_core`** (line 132): "`W_core = prod core`".
11. **Adjacent-teeth core wheel `Q`** (lines 133-135, 567-569): "position `i` struck iff some core gear has `i = u_g` or `u_g - 1 mod g`"; "the struck set of the core gears with teeth `{0, -1}` at phases `u_g = 2^{-1} a_g mod g`".
12. **Window cost `c_ell(x)`** (lines 569-570): "the domino cost (pieces = adjacent pairs and singletons) of the unstruck part of `[x, x + ell)` in `Q`".
13. **Decoupled minimum** (lines 140-143): `min_x c_e(x) + min_x c_o(x)` against `min_x [c_e(x) + c_o(x + H)]`; "the decoupled record formula".
14. **The two adjacent-pair grids** (line 148): "`{2j, 2j+1}` and `{2j+1, 2j+2}`".
15. **Anchoring** (lines 155-156): "some optimal phasing at `L = F` has a core gear striking cell 0 ... likewise for cell `L - 1`".
16. **`A_g(L)`** (lines 171-172, 590-591): "the set of achievable pairs `(|trace n even|, |trace n odd|)` over its `g` phases".
17. **`Lcap2(G)`** (lines 179, 593-594): the parity-refined capacity bound.
18. **Three levels at `L = F + 1`** (lines 189-192): "capacity (`Lcap2`), counts-with-overlap (`min_v ceil(|U_e|/2) + ceil(|U_o|/2)` over actual phase vectors, which sees overlaps but not runs), and exact `D`"; hence the "overlap kind" and the "run-parity kind" (lines 416-417).
19. **Core density** (lines 394-396): "`rho = sum_{g <= F+2} 2/g` (the fraction of cells the core could cover if its traces never overlapped)".
20. **Two-state transfer matrix** (lines 94, 535-538): per parity class; "the state is 'the pair ending here was taken'".

## b. EXACT LAWS

1. **W95 non-cancellation with the sign** (lines 464-481): "`M_{r(d)}(d) = (-1)^{r(d)} r(d)! C_{r(d)}(d)`, and `C_{r(d)}(d) >= 1` whenever `r(d)` is finite; hence `M_{r(d)}(d) != 0` for every `d != 4`." Status: proof block lines 471-478; evidence "`d = 2..26`, **0 mismatches of 25**; the 34 minimum covers of `d <= 14` each have `mu = (-1)^r` by direct summation, **0 exceptions**". "closes `top_machine_7.md` L75".
2. **W96 minimum-cover count in closed form** (lines 483-503): "`C_{r(d)}(d) = d/4 - 1 (d = 0 mod 4), 1 (d = 1 mod 4), (d+6)/4 (d = 2 mod 4), ((d+1)/4)^2 (d = 3 mod 4)`, so a wheel of exactly `r(d)` gears, all above `d + 2`, has exactly `r(d)! C_{r(d)}(d)` gaps of length `d` per period." Status: proof block lines 492-499; evidence "`d = 2..26`, **0 mismatches**; the eight published multiplicities, **0 mismatches of 8**; the census by scan on 5 wheels and by L22 on a sixth, **0 mismatches of 8**".
3. **W97 universal signature = cover polynomial** (lines 505-522): "`sum_e c_e(d) z^e = sum_t C_t(d) (1 - z)^t z^{d + 3 - t}`". Status: proof block lines 510-513; corollaries lines 515-519 (L73, W95, L74, L4, L24); evidence "every coefficient, `d = 2..26`, **0 mismatches**".
4. **W98 census as a cover sum, and its cost** (lines 524-541): "`N_d(G) = sum_{t = r(d)}^{m} C_t(d) (-1)^t (Delta^t P_G)(d + 3 - t)`"; "`deg N_d = m - r(d)`"; `C_t(d)` "computable by a two-state transfer matrix in `O(d^2)`". Status: proof block lines 534-538; evidence "27 universal `(d, G)` cases against L22 and scans, **0 mismatches**; transfer matrix against brute force `d = 2..22`, **0 mismatches**; signatures tabulated to `d = 60`".
5. **W99 bijection behind the universal record multiplicity** (lines 543-556): "`N_d = r(d)! C_{r(d)}(d)` with no inclusion-exclusion". Status: proof block lines 549-554; evidence "the 8 scan/L22 cases of 3.3, **0 mismatches**".
6. **W100 second moment** (lines 558-564): "`M_{r+1}(d) = (-1)^r (r+1)!/2 [C_r(d) (2d + 6 - r) - 2 C_{r+1}(d)]`" for `d >= 3`, `d != 4`. Status: proof lines 559-563; evidence "`d = 3..26`, **0 mismatches**".
7. **W101 half-turn law** (lines 566-588): "`F_top(G) = max { L : min over x in Z_{W_core} of c_{ceil(L/2)}(x) + c_{floor(L/2)}(x + H) <= t(L) }`". Status: proof block lines 577-580; evidence "19,896 phase vectors of 200 loaded sets, **0 mismatches**; the record re-decided by full enumeration on 6,659 sets, **0 mismatches**".
8. **W102 parity-refined capacity bound** (lines 590-606): "`F_top(G) <= Lcap2(G)`", "`Lcap2 <= Lcap`". Status: proof block lines 598-601; evidence "6,659 sets, **0 violations** of either inequality; exact on all 1,653 free sets and on every set with core density `rho < 0.376` (3,184 with `rho < 0.3`, 3,349 of 3,350 with `rho < 0.4`); never exact above `rho = 0.7`; vacuous at `rho >= 1`".
9. **Decoupling fails** (lines 361-364, 585-586): "on **3,611 of 5,006** loaded sets"; "1,060 of 1,986 single-core sets, 981 of 1,377 with two core gears, 581 of 654 with three, and **all** 688, 250 and 51 sets with four, five and six". Status: measured, full enumeration.
10. **Run structure matters** (lines 371-372, 586-587): "On **1,875** loaded sets the counts-only criterion ... wrongly says 'coverable' at `L = F + 1`". Status: measured.
11. **Anchoring** (lines 377-381, 587-588): "some minimiser has a core gear striking cell 0 on 4,796 of 5,006 loaded sets, and cell `L - 1` on the same 4,796. The **210 exceptions are all** the sets `{7} u {four gears > 13}` at `F = 12`, `t = 4`, core `{7}`". Status: measured, 0 exceptions to the description of the 210 (line 738).
12. **How special the optimum is** (lines 330-343): median 4 distinct `D` values, median 5.71% of phase vectors at the minimum; "exactly one minimising phase vector (necessarily self-mirror under `c -> L - 1 - c`) on **1,515** loaded sets, exactly two on **1,450**, and 19 sets with only 2 minimisers among more than a million phase vectors". Status: measured over 5,006 loaded sets.
13. **Enumeration re-decides every record** (lines 322-324): "`min D <= t` at `L = F` and `min D > t` at `L = F + 1` on all **6,659** sets, **0 mismatches** against `F_rule`".
14. **The cost of the scan** (lines 353-357): "largest core period in the family is `W_core = 5,766,215` at `{5,7,13,19,23,29}` - and there `W_core = W`"; "`sum W_core = 182,554,029` against `sum W = 33,595,744,071`; the median `W / W_core` is 29,939". Status: measured.
15. **Slack by core density** (table lines 398-405; text 407-412): "`Lcap2` is exact on **every** set with `rho < 0.376`"; "the first loose set is `{9,13,17,19,23,25}`, `F = 14`, core `{9,13}`, `rho = 2/9 + 2/13 = 0.376`, `Lcap2 = 29`; the densest exact set is `{5,7,17}`, `rho = 0.686`. Above `rho = 0.7` the bound is never exact". Status: measured on 6,659 sets.
16. **What the slack is made of** (lines 414-419): loose at `L = F + 1` on 2,577 loaded sets; counts level refuses 702 ("the overlap kind"); "the remaining **1,875** are refused only by the run structure `D`". Status: measured.
17. **Census zero above the record** (lines 316-318): "where `r(d) > m` the census is zero ... the record itself, `F_top = max{d : r(d) <= m} - 1`, L26, now with the count attached". Status: stated with three instances.
18. **Tables** (lines 252-263, 279-292, 302-306): `r(d)`, `C_r(d)`, `M_{r(d)}(d)` for `d = 2..26`; `C_t(d)` for `d = 2..14`; continuation "`r(27) = 14, C = 49, M = 4271736268800`; `r(30) = 15, C = 9`; `r(31) = 16, C = 64`; `r(40) = 20, C = 9`; `r(50) = 25, C = 14`; `r(60) = 30, C = 14`". Status: exact to 26 against `moments.py`; beyond 26 by transfer matrix only.
19. **In-use density** (lines 629-633): "in use, `rho = sum_{q < p <= Q} 2/p ~ 2 log(log Q / log q)` exceeds 1 as soon as `Q > q^{1.65}`, so no capacity bound reaches the in-use record". Status: stated in one line; no evidence line.
20. **Section 10 table "Holds without exception (the count)"** (lines 723-738): fourteen rows each **0** exceptions, including "`Lcap2 = F` at core density `< 0.376` | 3,349 sets", "decoupling fails at four or more core gears | 989 sets", "anchoring exceptions are `{7} + four gears > 13`, `F = 12` | 210".

## c. UNEXPLAINED REGULARITIES

1. `Lcap2 = F` on every set with `rho < 0.376`, 3,349 sets, 0 exceptions (lines 407-409, 736). The ledger says "Two measurements with a mechanism attached: the exactness threshold of W102 (why the first loose set is `{9,13}` at `rho = 0.376`)" (lines 621-622); the text names the first loose set (lines 407-409) and gives the general statement "slack is of order `1/(1 - rho)`" (line 412); no derivation of the threshold value appears.
2. Decoupling fails at every set with four or more core gears: "**all** 688, 250 and 51 sets" (line 364), "989 sets | **0**" (line 737). No mechanism for "all".
3. The record cover is unique up to reflection on 2,965 loaded sets: "exactly one minimising phase vector ... on **1,515** loaded sets, exactly two on **1,450**" (lines 341-343, 654-655); "19 sets with only 2 minimisers among more than a million phase vectors". No mechanism.
4. "cell 0 on 4,796 of 5,006 loaded sets, and cell `L - 1` on the same 4,796" (line 378). The coincidence of the two counts is not commented on (the exceptions are explained, lines 379-385).
5. "Above `rho = 0.7` the bound is never exact" (lines 409-410) and "the densest exact set is `{5,7,17}`, `rho = 0.686`". Stated; no mechanism beyond "density bounds".
6. Distribution of the number of distinct `D` values at `L = F` (lines 338-339): 2: 1,015; 3: 1,256; 4: 1,087; 5: 430; 6: 376; 7: 482; 8: 222; 9: 83; 10: 39; 11: 15; 12: 1. Reported as measurement.
7. Decoupling failure rate rises with core size (lines 363-364): 1,060 of 1,986; 981 of 1,377; 581 of 654; then all. No mechanism.
8. The run-parity kind outnumbers the overlap kind "by 2.7 to 1" (lines 418-419). No mechanism for the ratio.

## d. OWNER'S WORDS

No statement is attributed to the owner in this document. Two hypotheses are attributed to "the task" (the brief), quoted here because the document treats them as given from outside:
1. Lines 188-189: "The task's hypothesis - 'the loose cases are exactly the ones where core dominoes overlap each other'". Followed through: tested at three levels (P17). Result: "refuted: the run-parity kind is the larger by 2.7 to 1" (lines 418-419); "Refuted 1,875 to 702 the other way" (line 754).
2. Lines 383-385 and 749: "that is the 'fixed parity pattern' the task asked about, and it is a pattern of the *uncovered* set, not of the gear"; dead end "'Each core gear's dominoes align with a fixed parity pattern.' Impossible as stated: consecutive dominoes of one gear are `g` apart in half-index, `g` odd, so they alternate grids. What is true is a pattern of the uncovered set at the optimum (3.5), not of any gear." Followed through: P11 / E2, 1,875 sets.

(Scope lines without attribution: lines 17-18 "Nothing about the motor, no clutch."; lines 691-692 "No clutch, no motor, nothing against the twin conjecture.")

## e. CLOSINGS

Ledger (lines 612-627):
1. R7 item 1, "the cost of `min_U D_L(U)`" (line 616). "**reduced and reclassified** ... No polynomial algorithm is found or claimed, and the classes provably cannot be decoupled (3,611 refutations) - the coupling is the problem. What remains is a **complexity question**, not a structural one: the one-class Jacobsthal function is computed by exhaustive search in the literature too. Ledger class **(b)**". Class (iii): closed by a label ("complexity question", outside name "Jacobsthal function" and "in the literature too"); no refuting instance that a polynomial method cannot exist.
2. R7 item 2, "`M_{r(d)}(d) != 0`" (line 617). "**closed**: W95, proved, with sign and count". Positive closure by proof.
3. R7 item 3, "L22 in the kernel" (line 618). Handed to "the Formalist's" lane; not closed.
4. R7 item 4, "a parity-refined capacity bound" (line 619). "**closed**: W102, proved, with its regime measured". Positive closure by proof.
5. R7 ledger (b) "the census beyond `d = 20`" (lines 648-649): "closed for the universal regime (a wheel with a gear `<= d + 2` still needs L22's full sum)". Positive closure by W98, partial.
6. Global statement (line 625): "**Plainly: on paper, the wheels now have no open structural item.**"
7. Capacity route for the in-use machine (lines 629-633). Class (ii), argued inside the document: "`rho` ... exceeds 1 as soon as `Q > q^{1.65}`, so no capacity bound reaches the in-use record - the same fact as document 4 L52 (the tail is empty in use) and the novel index's 'moment-degree-ceiling' entry".

Section 11 "Dead ends" (lines 742-759):
8. "Decoupling the parity classes" (lines 744-746). Class (i): "false on 3,611 of 5,006 loaded sets, already at `{5,7}`, `L = 5`".
9. "Dropping the runs" (lines 747-748). Class (i): "wrong on 1,875 sets"; instance `{5,7,9,17}` at `L = 15`: "the capacity bound says cost 0, the counts level says cost 1, the true minimum `D` is 2" (lines 373-375).
10. "Each core gear's dominoes align with a fixed parity pattern" (lines 749-751). Class (ii): "Impossible as stated: consecutive dominoes of one gear are `g` apart in half-index, `g` odd, so they alternate grids."
11. "Anchoring a core gear at cell 0 as a WLOG" (lines 752-753). Class (i): "210 exceptions; the mechanism is a unique optimal phase with both dominoes interior."
12. "Loose exactly when the core dominoes overlap" (line 754). Class (i): "Refuted 1,875 to 702 the other way."
13. "A capacity bound with small slack everywhere" (lines 755-757). Class (i)/(ii): "Both bounds are density bounds; slack of order `1/(1 - rho)`, vacuous at `rho >= 1`. The pre-registered 'max slack 4' and the two hand values (9, 20; actual 10, 22) were wrong."
14. "A polynomial algorithm for the minimisation" (lines 758-759). "Not found; the structural reductions (W101) are exact, and the remaining question is algorithmic. Not re-entered." Class (v)-with-stated-reason / (iii) (relabelled "algorithmic").

Scorecard:
15. P16 (line 715): "**half refuted**: all free exact; loaded 2,413 of 5,006 (48%, not a majority ...); 'max slack 4' badly wrong ...; hand values were 10 and 22, not 9 and 20". Class (i).

## f. LOOSE ENDS

1. Kernel coverage (line 626): "the Formalist's lane; L67-L69 in progress, W95-W102 written in `Finset` shape". (Picked up in `top_machine_lean.md`; see section 4 of this report.)
2. Complexity of the core minimisation (line 627): "a question about algorithms". "Not re-entered" (line 759).
3. L22 in the kernel by the shorter route (line 618): "`N_d` is a `Finset` sum over covers with a closed-form count, no `Finset.powerset` inclusion-exclusion needed in the universal regime". Offered, not done here.
4. Non-universal census (line 649): "a wheel with a gear `<= d + 2` still needs L22's full sum".
5. The exactness threshold of W102 (lines 621-622): "why the first loose set is `{9,13}` at `rho = 0.376`" is listed as having "a mechanism attached"; no mechanism text for the threshold follows.
6. `Lcap2` "beyond the scan (`>= 3m + 39`)" (table lines 398-405; line 410 "almost always runs past the scan limit `3m + 40`"): 20 + 364 + 479 + 298 sets whose `Lcap2` was not determined within the scan limit.
7. Values beyond `d = 26` (lines 302-306) come from the transfer matrix alone; brute-force agreement is to `d = 22` (line 276), `moments.py` to `d = 26`.
8. `mu(P)` checked cover by cover only for `d <= 14` (34 covers, line 249).
9. The in-use regime (lines 356-357, 629-633): "When the tail is empty the reduction buys nothing, which is the in-use regime"; "no capacity bound reaches the in-use record". Nothing is offered for the in-use record.
10. Uniqueness of the record cover up to reflection (lines 341-343): measured, no follow-up.

## g. CONSTRUCTION ARGUMENTS

1. Non-cancellation (lines 425-428; proof 471-478): "At `k = r(d)` only minimum covers have covering subfamilies (themselves), so each contributes `(-1)^r`; nothing else contributes; nothing can cancel." Reaches QED.
2. Count factorises over parity (lines 428-431; proof 492-498): "because dominoes never cross parity: an even run tiles in one way, an odd run of `2a + 1` cells has `a` interior double-covers and one cover per end singleton, and the end singletons are exactly `{1}` and `{d-1}`". Reaches QED.
3. `d = 0 mod 4` (lines 269-270): "the odd class has neither, `d/4 - 1`, which is `0` at `d = 4` - L4 again".
4. Cover polynomial (lines 433-438; proof 510-513): "`M_k = 0` below `r` because `(1-z)^t` vanishes to order `t` at `z = 1`; the degree of `N_d` is `m - r` because `Delta^t` lowers degree by `t`; `d = 4` has no cover." Reaches QED.
5. The bijection (lines 440-445; proof 549-554): "a gap of length `d` at `n` forces each gear's trace inside `[n+1, n+d-1]` to be one piece ... the `m` pieces must cover, so they are a minimum cover with a bijection to the gears, and CRT makes each such assignment exactly one `n` mod `W`." Reaches QED.
6. Two classes as two windows (lines 447-451; proof 577-580): "Multiplication by `2^{-1}` mod `W_core` conjugates the teeth `{0, -2}` to `{0, -1}`; the even cells `2i` ... become `i` ... and the odd cells `2i + 1` become `i + 2^{-1}`, i.e. the window starting half a turn round the core wheel." Reaches QED.
7. Decoupling must fail (lines 365-369): at `{5,7}`, `L = 5`, "no single phase does both - every phase gives `D = 2 > t`. The two classes want the one gear's domino in different places, and the half-turn locks them to one phase." Exact stop: line 616, "the coupling is the problem. What remains is a **complexity question**".
8. A gear's dominoes cannot keep a fixed parity pattern (lines 146-150, 451-453, 749-750): "Consecutive dominoes of one core gear are `g` apart in half-index, `g` odd, so they alternate between the two adjacent-pair grids ...; the run between two consecutive dominoes of the same gear, when no other gear intervenes, has length `g - 2`, odd, and costs `(g-1)/2` pieces for `g - 2` cells: one half-piece of waste per interior run." Stops at "when no other gear intervenes".
9. The run structure (lines 373-375): `{5,7,9,17}` at `L = 15`: "the uncovered cells can be made few but not adjacent."
10. Anchoring exceptions (lines 379-385): "the single core gear has a **unique** optimal phase, `a = 3`, trace `{1, 3, 8, 10}`, which leaves `U_e = {0,2,4,6}` and `U_o = {5,7,9,11}` - two runs of four, cost `2 + 2 = 4 = t`. Every phase that strikes cell 0 ... leaves an odd run in a class and costs 5." Complete for the 210 sets.
11. Parity-refined bound (lines 598-601): "At any phase vector the even class has at least `ceil(L/2) - sum a_g` uncovered cells and needs at least half that many tail pieces, likewise the odd class, and a tail piece serves one class (L67)". Reaches QED. Exact stop: lines 410-412, "at `rho >= 1` it is vacuous by construction (the capacity criterion `L(1 - rho) <= 2t + rounding` holds at every `L`). Both capacity bounds are density bounds".
12. Capacity bounds cannot reach the in-use machine (lines 629-633): "in use, `rho` ... exceeds 1 as soon as `Q > q^{1.65}`, so no capacity bound reaches the in-use record". Stops there.
13. The `W_core` scan (lines 353-357): "When the tail is empty the reduction buys nothing, which is the in-use regime (document 4 L52); the reduction is exactly the tail's period."
14. Census zero above the record (lines 316-318): "where `r(d) > m` the census is zero ... `F_top = max{d : r(d) <= m} - 1`".
15. Second moment (lines 559-563): the three kinds of sequences of length `r + 1`; "`sum_P #(minimum covers inside P) = C_r (d - 1 - r)`". Reaches QED.
16. Transfer matrix (lines 535-538): "a run of `ell` cells is covered ... iff, scanning left to right, every cell is met by the pair ending at it, the pair starting at it, or its singleton".
17. L24's coincidence (lines 294-296): "the two signatures agree because `(z + (1 - z))^2 = 1`".

---

# 4. research/proof/top_machine_lean.md (lines 1-1780 read)

Title (line 1): "The top machine in the kernel (Formalist, round 32)". The document is a running
kernel ledger, one part per Formalist round. Because of its length it is reported in two
stretches, each with subsections a to g.

## Stretch 1: lines 1-1562 (Rounds 32 to 38)

Round headings: R32 (line 1), R33 "the Finset-indexed CRT, and the two laws it closes" (line 175),
R34 "the walk - the next open pair, the next twin candidate, the holes" (line 391), R35 "the stack
of machines, and the exhaust" (line 679), R36 "the loaded record rule, and `CutMono` discharged"
(line 892), R37 "the gap census law L22 (W22) in the kernel" (line 1203), R38 "the arc floor E4 for
any separations, and the +4 laws in both directions" (line 1391).

### a. OBJECTS

R32 (lines 17-24):
1. `Strikes g n` : "`(g : ℤ) ∣ n ∨ (g : ℤ) ∣ (n + 2)`".
2. `IsOpen G n` : "`∀ g ∈ G, ¬ Strikes g n`".
3. `StrikesR` / `OpenN` : the "residue form", "`r % g = 0 ∨ (r + 2) % g = 0`".
4. `ColOpen G k` : "column coordinate", "`∀ g ∈ G, ¬ ((g : ℤ) ∣ 6 * k - 1 ∨ (g : ℤ) ∣ 6 * k + 1)`".
   Lines 26-27: "`G` is an arbitrary `Finset ℕ`. **No theorem assumes primality**".

R33:
5. `anchor m j` (lines 220-221): "`if j < (m + 1) / 2 then 4 * j else 4 * (j - (m + 1) / 2) + 1`", the domino anchor of gear `j`.
6. `SignR` / `SignsN` (lines 318-319): "`SignR g n := n % g = 1 ∨ (n + 1) % g = 0`; two residues per gear, `1` and `g - 1`".

R34:
7. `off g y` (lines 402-405): "the least `j >= 0` with `g | y + j`, i.e. `(-y) mod g`".
8. `Res` / `mexS` (lines 424-426): `Res G x` = union over gears of `{off g x, off g (x + 2)}`; `mexS` its mex.
9. `StrikesN` / `OpenNum` (lines 467-468): "The single-number view": `(g : ℤ) ∣ n`; no gear divides `n`.
10. `IsStart G n` (lines 469-470): "`OpenNum G n ∧ OpenNum G (n + 1) ∧ OpenNum G (n + 2)`" (a run-of-three start, the "twin candidate").
11. `Res3` / `mexT` (lines 471-473): three offsets per gear and their mex.
12. `BothR` / `BothN` (lines 554-555): "`¬ StrikesR g r ∧ ¬ StrikesR g (r + d)`", and for every gear.
13. `CorrTeeth g d` / `corrCoeff g d` (lines 572, 594-597): "`{off g 0, off g 2, off g (d:ℤ), off g ((d:ℤ)+2)}`"; the per-gear factor `g - 2`, `g - 3` or `g - 4`.

R35 (lines 692-708), with line 711: "The owner's vocabulary: tier 1 is the motor, tier 2 the wheels, `cut q k` is tier `k`'s period and the lower edge of tier `k + 2`":
14. `gearsIoc a b` / `primesLE C` : primes in `(a, b]`; `gearsIoc 1 C`.
15. `cut q` : `cut q 0 = q`, `cut q 1 = ∏ gearsIoc 1 q`, `cut q (k+2) = ∏ gearsIoc (cut q k) (cut q (k+1))`.
16. `tier q` : `tier q 0 = ∅`, `tier q 1 = gearsIoc 1 q`, `tier q (k+2) = gearsIoc (cut q k) (cut q (k+1))`.
17. `stack q k` : union of `tier q (j+1)` for `j <= k`.
18. `Spans g M` : "`(∏ h ∈ M, h) ≤ g`".
19. `Smooth q n` : "`∀ p : ℕ, p.Prime → p ∣ n → p ≤ q`".
20. `CutMono q k` : "`∀ j < k, cut q j ≤ cut q (j + 1)`".

R36 (lines 906-918):
21. `trace g n L` : "what gear g shows in [0, L)".
22. `Piece x` / `CoveredBy S k` / `domCost S` : "`{x, x + 2}` -- a distance-2 domino"; `S` inside the union of at most `k` pieces; "`sInf {k | CoveredBy S k}` -- D(S)".
23. `run a j` : "`(Finset.range j).image (fun i => a + 2 * i)`".
24. `core G L` / `tailG G L` : gears `g ≤ L + 1` / gears `L + 1 < g`.
25. `uncovered C n L` : cells of `[0, L)` struck by no gear of `C`.
26. `Coverable G L` : "`∃ n : ℤ, ∀ i : ℕ, i < L → ¬ IsOpen G (n + (i : ℤ))`"; "literally the membership predicate of `parity_law`'s set" (line 921).

R37 (lines 1219-1234):
27. `ConsecOpen` / `ConsecOpenN` : "n and n + d are consecutive open pairs: both open, nothing open strictly between"; residue form.
28. `Ncount G d` : "the census N_d(G): residues mod the wheel at which n, n + d are consecutive open".
29. `Offs d S` / `E d S g` : "the offsets n must avoid, and E_g(S) = their negatives mod g".
30. `AvoidN G F n` : "`∀ g ∈ G, n % g ∉ F g`", "the general per-gear avoidance predicate behind K3".

R38 (lines 1422-1431; namespace `ArcFloor`, an engine object, lines 1398-1401):
31. `Hit g s c k` / `strikeSet g s c L` : "gear g, teeth at cyclic separation s, phase c: column k is struck iff k = c or c + s (mod g)"; the struck columns of the run `[0, L)`.
32. `arc g s` : "`min s (g - s)` -- a_g (for s < g)".
33. `maxStrike` / `minStrike` : sup / inf over phases of the strike count, "max_g(L)", "min_g(L)".
34. `jointMax` / `jointMin` : sup / inf over independent phase pairs of the union's size.
35. `collision` / `coincidence` : "`maxStrike g s L + maxStrike h t L - jointMax g s h t L` -- c(g,h;L)"; the same with `min` -- "k(g,h;n)".

### b. EXACT LAWS

All rows below are stated as kernel theorems (namespace `TopMachine` unless marked); status as written in the document's ledgers.

R32 ledger (lines 53-83), all "proved" unless noted:

| # | law | Lean name | hypothesis | line |
|---|---|---|---|---|
| 1 | L1 teeth | `strikesR_iff` | `3 ≤ g` | 55 |
| 2 | L1 count `g-2` | `card_open_residues` | `3 ≤ g` | 56 |
| 3 | L2 arcs `(g-3, 1)` | `open_residues` | `3 ≤ g` | 57 |
| 4 | L2 shield `n = -1` | `not_strikes_neg_one` | `2 ≤ g` | 58 |
| 5 | L3 partner law | `partner` | none | 59 |
| 6 | L3 dominoes `{x, x+2}` | `strikes_iff_domino` | none | 60 |
| 7 | L4 forbidden gap 4 | `open_of_open_add_four`, `no_gap_four` | none | 61 |
| 8 | L5 wheel count `prod (g-2)` | `wheel_count` | gears `≥ 3`, pairwise coprime | 62 |
| 9 | L5 CRT engine | `card_filter_crt` | `a, b` coprime, residue-invariant predicates | 63 |
| 10 | L6 shield open | `shield_open` | gears `≥ 2` | 64 |
| 11 | L6 antipode `n = 2`, `n = -4` | `two_open`, `neg_four_open` | gears `≥ 5` | 65 |
| 12 | L6 origin clump | `clump_open`, `origin_clump` | gears `≥ q' ≥ 3` | 66 |
| 13 | L7 mirror | `strikes_mirror`, `open_mirror` | none | 67 |
| 14 | L7 unique fixed point | `mirror_fixed_iff` | none | 68 |
| 15 | L8 sufficiency | `strikes_affine`, `open_affine` | `c = ±1` mod each gear | 69 |
| 16 | L8 necessity, one gear | `affine_teeth` | `g` odd, `g ∤ c` | 70 |
| 17 | L8 adjacency | `affine_step` (+ `affine_one`, `affine_neg_one`) | none | 71 |
| 18 | L8 group is exactly `(Z/2)^m` | - | "R32: **will not close**; **closed in R33**" | 72 |
| 19 | L10 run `< q' - 2` | `no_long_run`, `run_lt` | `5 ≤ q'`, `q' ∈ G` | 73 |
| 20 | L10 run `q' - 3` attained | `run_attained` | gears `≥ q' ≥ 3` | 74 |
| 21 | L10 chain `< q' - 1` | `no_long_chain2`, `chain2_lt` | `q'` odd, `3 ≤ q'`, `q' ∈ G` | 75 |
| 22 | L10 chain `q' - 2` attained | `chain2_attained` | `q'` odd, gears `≥ q' ≥ 3` | 76 |
| 23 | L12 chain law | `chain_law` | none | 77 |
| 24 | L13 merge law | `merge_law` | none | 78 |
| 25 | L17 parity, upper bound | `parity_core`, `parity_upper` | gears odd and `> 2m + 1` | 79 |
| 26 | L17 parity, attainment | - | "R32: **will not close**; **closed in R33**" | 80 |
| 27 | L19 conjugacy | `strikes_iff_col`, `conjugacy` | `6k ≡ n+1` mod each gear | 81 |
| 28 | L19 the column exists | `exists_column` | `gcd(6, W) = 1`, gears `∣ W` | 82 |
| 29 | L19 against `Census.lo/hi` | `conjugacy_census` | `1 ≤ k` | 83 |

R33:
30. `exists_crt`, `crt_unique` (lines 185-202): Finset-indexed CRT, existence and uniqueness modulo the product. Proved, pairwise coprime.
31. `exists_avoiding` (lines 207-211): `V.card < g` gives a residue avoiding `V`. Proved ("pigeonhole").
32. `parity_attained` (lines 235-237, 248-250): a run of `2 * G.card - G.card % 2` struck pairs exists. Proved; hypothesis pairwise coprime only: "The lower bound needs NO size and NO oddness hypothesis".
33. `parity_law` (lines 239-247): "`parity_law` is L17 in full: the longest run of consecutive struck pairs is EXACTLY `2m - (m mod 2)`" (an `IsGreatest`). Proved; gears odd, `2m + 1 < g`, pairwise coprime.
34. L8 necessity assembly (lines 265-288): `symm_not_dvd_mul` ("No primality, no size beyond `g ≥ 2`"), `isolate` (gears `≥ 5`), `affine_gear`. Proved.
35. `affine_group_of_unit`, `affine_group`, `affine_group_form` (lines 291-306): every symmetry is "`n ↦ c(n + 1) - 1` ... with `c = ±1` modulo every gear". Status (line 386): "proved (necessity unconditional for prime gears; general form under invertibility)".
36. `exists_symmetry` (lines 312-314): every sign vector occurs. Proved, by CRT.
37. `sign_count` (lines 322-323): the count is `2 ^ G.card`. Proved; gears `≥ 3`, pairwise coprime.

R34 (ledger lines 657-665):
38. `off` lemmas (lines 409-415): `off_lt`, `dvd_add_off`, `off_eq_of_dvd`, `off_eq_iff`, `off_zero`, `off_two`. Proved.
39. L30 `mex_form` (lines 428-442): "**the next open pair at or after `x` is exactly `x + mexS G x`**" (`IsLeast`). Proved; "`2m < g` (openness half only)" (line 659).
40. L31 `mexS_le`, `mexS_le_parity` (lines 448-460): `mexS ≤ 2m`; `mexS ≤ 2m - (m mod 2)`. Proved; gears odd, `2m + 1 < g` for the sharp form.
41. L34 `triple_mex_form`, `mexT_le` (lines 475-481): the next run-of-three start is `x + mexT G x`; `mexT ≤ 3m`. Proved; `3m < g`.
42. L35 `triple_upper`, `triple_attained`, `triple_law` (lines 486-500): "`triple_law` is **L35 in full: `F_3(G) = 3m` exactly**". Proved; `3m + 3 <= g`, pairwise coprime.
43. L45 triple holes (lines 530-546): `start_of_start_add_two`, `start_of_start_add_three`, `no_start_gap_two_three`, `no_start_gap`: "the twin-candidate gap census has holes exactly at 2 and 3". Proved; "**No hypothesis whatever** - not even `0 < g`".
44. L45 pair hole `d = 4` (lines 548-549, 665): `no_pair_gap_four`. Proved, none.
45. L44 `corr_prod`, `card_both_residues`, `corrTeeth_card_*`, `pair_corr` (lines 557-609): the count of `n` with `OpenN G n ∧ OpenN G (n + d)` over a period is `∏ corrCoeff g d` (factors `g - 2` / `g - 3` / `g - 4`, table lines 582-587). Proved; `5 <= g`, pairwise coprime.

R35 (ledger lines 867-880):
46. Stride containment (lines 721-728): `card_dvd_window_le_one`, `card_strikes_window_le_two`, `spans_two_below`, `stride_containment`: a gear of tier `k + 3` strikes at most 2 pairs in any window of one period of tier `k + 1`. Proved; `P < g`.
47. `isOpen_add_period`, `tier_pattern_repeats` (lines 729-736). Proved.
48. Non-containment (lines 741-753): `lt_prod_of_two_le`, `not_spans_self`, `gear_le_period_below`, `not_spans_below`. Proved; "tier has 2 or more gears".
49. Exhaust cap `exhaust_home_or_echo` (lines 758-759): `C < n ≤ C^2`, `C < p`, `p ∣ n` give `n = p` or a prime `≤ C` divides `n`. Proved; "**Primality of the exhaust gear is never used**" (line 766).
50. `openNum_iff_prime`, `open_iff_twin` (lines 760-763): on `(C, C^2]` open for `primesLE C` iff prime / iff twin primes. Proved; `2 <= C`.
51. `stack_eq_primesLE`, `exhaust_gear_gt_cut`, `exhaust_silent`, `stack_open_iff_twin` (lines 774-783). Proved under `CutMono` in R35; "unconditional for every prime base `q >= 5`" after R36 (lines 1133-1135).
52. `le_prod_primesLE` (`n <= n#`), `cut_zero_le_one`, `cutMono_one`, `stack_one`, `wheels_open_iff_twin` (lines 796-810): "motor plus wheels leave a pair open on `(q#, (q#)^2]` iff it is a twin prime", "**no hypothesis beyond `q >= 2`**". Proved (Bertrand).
53. Zone laws (lines 815-831): `smooth_zone_num`, `smooth_zone` ("L46 exactly"), `wheels_smooth_zone`, `quiet_zone` ("the manager's reading of R4.b.vii, arithmetic half": open on `n ≤ Q^2` iff `n = s * P`, `s` smooth, `P = 1` or a prime above `Q`). Proved.

R36 (ledger lines 1171-1188):
54. L67 tail piece (lines 927-934): `trace_subset_domino`, `trace_card_le_two`, `trace_one_parity`. Proved; "**no hypothesis except `L + 1 < g`**".
55. L67 two teeth, two separations (lines 939-946): `trace_subset_off`, `off_pair_diff`. Proved.
56. L67 ends-joining (lines 949-971): `trace_crosses_parity_iff` (crossing parity iff `g ≤ L + 1`, for `g` odd, `5 ≤ g`, `4 ≤ L ≤ g`) and `ends_join_iff` (striking both `0` and `L - 1` iff `g = L + 1`). Proved; ledger line 1176: "proved, and SHARPER (`g = L + 1`, not `g <= L + 1`)".
57. L68 (lines 976-1000): `piece_one_parity`, `card_le_two_mul_of_coveredBy`, `domCost_union_parity`, `domCost_run` (`domCost (run a j) = (j + 1) / 2`). Proved. "L68 general maximal-run formula | - | **not attempted**" (line 1181).
58. L69 (lines 1005-1049): `cost_le_tail_of_coverable` (necessity, hypothesis "**none**"), `coverable_of_cost_le_tail` (sufficiency, pairwise coprime), `loaded_record_rule`, `record_set_eq`, `record_isGreatest_iff`, `coverable_mono`. Proved.
59. L71 (lines 1054-1088): `boundary_cost` (`domCost (range L) = 2 * (L / 4) + min (L % 4) 2`), `boundary_greatest`, `parity_law_of_rule` ("**a second, independent proof of L17**"), `rule_gives_parity_law`, `parity_law_agrees`. Proved.
60. X12/X13 `CutMono` from `q = 5` (lines 1097-1135): `prod_gearsIoc_split`, `exists_prime_mem_gearsIoc`, `four_mul_lt_prod_gearsIoc`, `thirty_le_cut_one`, `eight_mul_le_cut_one`, `cut_two_gt_four_mul`, `cut_succ_gt_four_mul` (`4 * cut q k < cut q (k + 1)`), `cutMono_of_five_le`. Proved; "`q` prime and `5 <= q` and nothing else".

R37 (ledger lines 1366-1375):
61. K1 (lines 1244-1264): `mod_eq_off_iff`, `strikesR_add_iff`, `not_mem_E_iff`, `avoidN_E_iff`, `avoidN_E_empty_iff`, `not_openN_add_iff`, `consecOpenN_iff_residues`, `consecOpenN_iff_avoid`. Proved; `0 < g`.
62. K2 `card_filter_forall_not` (lines 1269-1281). "proved, general (any `A`, `J`, `P`)".
63. K3 `card_avoid_prod`, `card_range_filter_not_mem`, `card_avoid_E`, `pair_corr_teeth` (lines 1286-1305). Proved; gears positive, pairwise coprime.
64. L22 / W22 `gap_census`, `gap_census_int`, `gap_census_raw` (lines 1310-1328): `Ncount G d = ∑ S ∈ (Ioo 0 d).powerset, (-1)^S.card * ∏ g ∈ G, (g - (E d S g).card)`. "**proved**"; "every gear positive, gears pairwise coprime. No `g >= 5`, no `g > d + 2`, no primality, no odd-gear hypothesis".
65. L4 / W24 from the formula (lines 1333-1344): `offs_four_insert_two`, `E_four_insert_two`, `gap_four_zero` (`Ncount G 4 = 0`). Proved.

R38 (namespace `ArcFloor`; ledger lines 1544-1553):
66. E4 arc floor (table lines 1449-1465): `arc_le_dist`, `card_le_one_of_arc`, `maxStrike_eq_one`, `hit_self`, `exists_unstruck`, `arc_floor_of_arc_ge`, `arc_floor`, `collision_eq_zero_of_three_le`, `collision_two_eq_zero`, `collision_eq_zero_of_arcs`, `jointMax_le_add`, `jointMin_le_add`, `jointMax_comm`. "**proved** | `3 <= g`, `3 <= h` (or nothing, in the arcs-`>= 2` form)".
67. E4 `L = 2` exception (lines 1461-1462): `collision_two_of_arc_one` (`= 1`), `maxStrike_two_of_arc_one`. Proved, none.
68. File 21 Theorem 3 (line 1548): "(was a certificate) | `collision_eq_zero_of_arcs` + `arc_real_ge_two` | **proved**, for the real teeth at `g >= 5` and beyond them".
69. E5 and file 21 Theorem 1 (table lines 1497-1508): `hit_periodic`, `card_strikeSet_add`, `card_filter_union_range`, `card_union_add`, `maxStrike_add`, `minStrike_add`, `jointMax_add`, `jointMin_add`, `collision_add` (`c(g, h; L + gh) = c(g, h; L) + 4`), `coincidence_add` (`k(g, h; n + gh) = k(g, h; n) + 4`), `collision_add_mul`, `coincidence_add_mul`, `four_mul_div_le_collision`. "**proved** | distinct teeth, `Coprime g h`".

Pre-formalisation checks and audits (measured, not kernel):
70. R32 (lines 33-49): every statement reproduced on a brute-force model "with **zero exceptions**" (arcs for gears 5..37; wheel counts 495, 1485, 2805, 5355, 7425, 25245, 135, 126225; parity law on 16 scanned wheels; "the 8 affine maps at `W = 1001`").
71. R33 (lines 252-256, 343-347): "all 389 gear sets of `m = 1..11` ... **0 failures**"; "gears `{5, 7, 11}`, `W = 385`, all `385 x 385` affine maps ... exactly **8 = 2^3** preserve the open set".
72. R34 (lines 613-623): pair mex form on three wheels "**0 mismatches**; max walk 5"; triple mex form on two wheels "max walk **9 = 3m**"; correlation `d = 0..39`, "**0 mismatches**".
73. R35 (lines 835-840): bounded brute force, each "0 failures" (`n <= n#` for `n < 400`; open-iff-twin at `C = 30`; exhaust cap; zone law and quiet zone at `q = 5, Q = 30`; stride containment for gears 31, 37, 101, 1009).
74. Audit statements, every round (lines 11-13, 157-167, 179-180, 366-374, 396-397, 642-649, 686-687, 853-860, 900-901, 1155-1162, 1211-1213, 1357-1361, 1414-1416, 1532-1539): "zero sorries, no `native_decide`, no `decide`, no `Lean.ofReduceBool`"; declaration counts 59, 29, 70, 48, 63, 41 ("310 declarations across seven libs"), 66 ("376 declarations across eight libs").

### c. UNEXPLAINED REGULARITIES

1. Lines 619-620: "the number of run-of-three starts is `2240` and `4480`, both `= prod (g - 3)` (the branch's table)". Checked in the scratch script; no Lean statement of this count is listed in the round's ledger (lines 657-665).
2. Lines 343-346: at `{5, 7, 11}` every open-set-preserving affine map has "`c` a unit"; for composite gears invertibility "is NOT derived in this generality" (lines 331-333).
3. Lines 444-445: sharpness of `2m < g` for the mex form rests on "the 36 mismatches at `{7,11,13,17}`, a computation, not a theorem".

### d. OWNER'S WORDS

No verbatim quotation of the owner appears in this stretch. References to the owner:
1. Lines 28-29: "The owner's construction (primes above `q`, so `g ≥ 7`) satisfies all of them"; lines 338-339: "The owner's gears are the primes above `q`, so `affine_group` covers the construction". Followed through: every theorem is stated for arbitrary `Finset ℕ` with exact hypotheses; primality is used in one place only (lines 340-341).
2. Lines 684-685: "node R4.b.viii (the owner's stack)". Followed through as Round 35 (`MachineStack.lean`): tiers, cuts, stride containment, exhaust cap, `stack_open_iff_twin`; `CutMono` carried in R35 and proved from `q = 5` in R36. What happened (lines 886-888): "the file caps the search space and adds no bound on the in-use machine, which is the instrument still missing at every cut."
3. Lines 711-713: "The owner's vocabulary: tier 1 is the motor, tier 2 the wheels, `cut q k` is tier `k`'s period and the lower edge of tier `k + 2`". Adopted as the definitions `tier`, `cut`.

(Line 826-827 attributes `quiet_zone` to "the manager's reading of R4.b.vii". Lines 1197-1198: "the `CutMono` transcription requested mid-round" - requester not named.)

### e. CLOSINGS

1. R32, L8 "the symmetry group is exactly `(Z/2)^m`" (lines 93-106): "will not close in this round" - "What is missing is the *assembly* ... That is a `Finset`-indexed CRT existence lemma, not built here". Reopened and "closed in R33" (lines 72, 382-386). Not a final closing.
2. R32, L17 attainment (lines 108-120): "Not attempted this round; the branch's evidence for attainment is the 170-case cover search in `ladder.py`, not a proof." "closed in R33" (line 387).
3. Reuse of `MergeLaw.lean` / `TwoTeeth.lean` (lines 124-134): dropped with a reason: "the top machine's teeth are `0` and `-2` - an *offset* pair, not a symmetric one ... the reuse would have cost more than it saved."
4. Invertibility of `c` at a composite gear (lines 329-341): "NOT derived in this generality"; carried as hypothesis `hunit`. Reason: "for a composite gear with `1 < gcd(c, g) < g` the shift argument of `symm_not_dvd_mul` yields no contradiction". Left as a hypothesis; no refuting instance.
5. Sharpness of the mex hypothesis (lines 444-445): "Sharpness is NOT claimed in Lean". Class (v)-with-reason ("a computation, not a theorem").
6. R34 "**Not attempted this round**" (lines 667-675): L32 ("needs the mex over the truncated union ... a different `Finset` construction"), L33 ("needs the harmonic sum `H_S` and so rationals"), L36-L39, L40-L43 ("they need roots of unity and a DFT, which nothing in these four files has"), L22 (done later in R37). Reasons are missing machinery; no refutation.
7. R35 `CutMono` (lines 786-793): "NOT derived, and why it cannot be here" - "a prime-density statement ... not stack arithmetic, and it is **false at the bottom for `q = 2, 3`**: the cuts at `q = 3` are `3, 6, 5, 1, ...`, so tier 3 is the single gear `{5}` and tier 4 is EMPTY". Class (i) for `q = 2, 3` (instance quoted). Then discharged for prime `q >= 5` in R36 (lines 1090-1135).
8. R35 "**Not attempted**" (lines 882-888): `CutMono` beyond the first step (later done); "nonemptiness of a tier at height `k >= 2` (same input)"; "anything about WHERE the openings are on the quiet zone".
9. R36, the literal reading of L67 (lines 956-965). Class (ii), proved in the kernel: "FALSE for 'joining the ends' read literally as *striking both `0` and `L - 1`*: that happens only at `g = L + 1` (`ends_join_iff`)."
10. R36, L68's general maximal-run formula (lines 995-1000, 1181): "it was not attempted, and it is NOT needed anywhere below". Class (v)-with-reason.
11. R36 "**Not attempted this round**" (lines 1190-1198): L70 ("the core count `2 ceil(L/g)` needs a per-gear window census that is not in the kernel"), L73/L74 ("need the multilinear expansion over `{0,1}^{d-1}` and a Boolean-cube Mobius inversion, which nothing in these files has"), L22 via K1-K3 (done in R37).
12. R37 "**Not attempted this round**" (lines 1377-1386): L73 and L74; "None of the three pieces is in the kernel; the first is mechanical, the third is the branch's actual content." Also line 1375: "L15 `d = 1`, L9, L18 as instances | - | not written out".
13. R38, file 21's note (lines 1480-1482). Class (ii), proved in the kernel: "**File 21's note 'any correct proof must use `3 a_g = g -+ 1`' is refuted in the kernel**: no statement above mentions the separation's value".
14. R38, the hypothesis `g, h >= 5` (lines 1469-1479): "**`g, h >= 5` is not needed; `3 <= g` on the near gear is, and it is sharp.**" Removed by proof; sharpness by the instance "`g = 2, s = 1` strikes every column of every run ... (a remark, not in the kernel)".
15. R38 "**Not attempted this round**" (lines 1555-1561; ledger 1552-1553): the capacity formula `maxStrike g s L = 2 (L / g) + e` ("not consumed by E4 or Theorem 1"); file 21 Theorem 2 ("not in the brief"); "Theorem 4's fifteen-number table for `(5, 7)` (a finite computation, for a certificate file, not here)".
16. Mathlib tools not used, with reasons: `ZMod.chineseRemainder`, `Nat.chineseRemainderOfList` (lines 198-202); `Finset.inclusion_exclusion_card_inf_compl` (lines 1279-1281).

### f. LOOSE ENDS

(Items that no later round of this document picks up, through line 1780.)
1. Lines 132-134: "`MergeLaw.newgap_le` remains the right vehicle if a spectrum/qualifying-bound ladder is ever wanted on the raw line; nothing here blocks that."
2. Lines 329-341: invertibility at a composite gear, hypothesis `hunit`, not derived.
3. Lines 444-445: sharpness of the mex form's `2m < g`.
4. Lines 668-670: L32, "the general mex form for gear sets with small gears".
5. Lines 671-672: L33, "the counting bound".
6. Lines 672-673: L36-L39, "the walk distribution `C(j)`, its closed form, the hop law and the nested form".
7. Lines 673-675: L40-L43, "everything spectral and bitwise".
8. Line 885: "nonemptiness of a tier at height `k >= 2`" (not stated as a theorem after R36's `cut_succ_gt_four_mul`).
9. Lines 886-888: "anything about WHERE the openings are on the quiet zone - the file caps the search space and adds no bound on the in-use machine, which is the instrument still missing at every cut."
10. Lines 995-998: L68's "sum over maximal runs" identity.
11. Lines 1046-1049: "The existence of a greatest element is not asserted in general" for the record set.
12. Lines 1190-1192: L70, the capacity bound.
13. Lines 1193-1195, 1377-1386: L73 (moment vanishing) and L74 (`r(d) = D(d-1)`); with them W23's evaluation `|E_g(S)| = e(S)` for gears `> d + 2` (lines 1380-1382).
14. Line 1375: L15, L9, L18 as instances of `gap_census` "not written out".
15. Lines 1552, 1555-1557: file 20 Lemma 2's capacity formula `2 floor(L/g) + e`.
16. Lines 1553, 1557-1559: file 21 Theorem 2, the shared-arc law.
17. Lines 1560-1561: Theorem 4's table for `(5, 7)`.
18. Lines 1476-1478: the sharpness instance for `3 <= g` is "a remark, not in the kernel".
19. `top_machine_8.md`'s laws W95-W102 (and `top_machine_7.md` L72, L75) are not mentioned in any ledger of this document through R38.

### g. CONSTRUCTION ARGUMENTS

1. Lines 96-98 (`affine_teeth`): an affine map preserving gear `g`'s struck set has `(c, b) ≡ (1, 0)` or `(-1, -2)` mod `g` - "the branch's one-line argument, that the map must permute the tooth pair `{0, -2}`". In the kernel.
2. Lines 104-106: "`affine_step` shows the map translates consecutive pairs by exactly `c`, so adjacency survives iff `c = ±1` in `ℤ_W`."
3. Lines 112-116 (`parity_upper`): "each gear's strikes inside a window of length `≤ g - 2` lie in one distance-2 domino, hence in ONE parity class; the even and odd positions are therefore covered by disjoint gear pools of at most two positions each, and for odd `m` the two ceilings `⌈m/2⌉` cannot both be paid out of `m` gears". Exact stop in R32: lines 116-118, "Attainment needs a *construction* ... Same missing lemma as L8." Resumed and finished in R33.
4. Lines 126-130: `TwoTeeth.Kill` "has its teeth symmetric about `0`, whereas the top machine's teeth are `0` and `-2` - an *offset* pair, not a symmetric one".
5. Lines 194-197 (`exists_crt`): "the new modulus is coprime to the product of the old ones, so the old solution is corrected by a multiple of that product".
6. Lines 224-232, 248-250 (`parity_attained`): the first `ceil(m/2)` gears tile the even positions, the rest the odd; "a gear always strikes both ends of the domino its residue names - so oddness and `g > 2m + 1` are used only by the upper bound."
7. Lines 276-280 (`symm_not_dvd_mul`): "if a gear divided `c`, then `n` and `n + tP` ... would have images congruent modulo EVERY gear, so openness would be invariant under `n ↦ n + tP`; but `P` is invertible mod `g`, so some `t` slides the always-open shield `n = -1` onto `g`'s own tooth."
8. Lines 281-285 (`isolate`): "At each other gear only four residues are forbidden ... and the gear has at least five, so `exists_avoiding` supplies a residue".
9. Lines 286-288 (`affine_gear`): "with every other gear missing both `n` and its image, 'open' IS '`g` does not strike', so preserving the open set is preserving `g`'s struck set."
10. Lines 331-338, exact stop of the L8 necessity argument at composite gears: "for a composite gear with `1 < gcd(c, g) < g` the shift argument of `symm_not_dvd_mul` yields no contradiction and the counting behind `exists_avoiding` would need `2 + 2 gcd(c, g) < g`."
11. Lines 437-442 (`open_mexS`): "a set of `2m` numbers cannot contain all of `0..2m` ... so the mex is below every gear, and for `r < g` the only strikes of `g` in `[x, x+g)` are its two listed residues."
12. Lines 455-458 (`mexS_le_parity`): "every position below the mex is struck, so `mexS` is a run of consecutive struck pairs, and round 32's `parity_upper` (L17) bounds such a run".
13. Lines 505-510 (`triple_upper`): "if `3m` consecutive positions were all non-starts, the mex at the first of them would exceed `3m`, contradicting `mexT_le`"; "the mex route needs only `3m < g`, one notch weaker than the branch's `3m + 3 <= g`".
14. Lines 512-517 (`triple_attained`): "gear `j` is asked by `exists_crt` to divide `n + 3j + 2`, and that single multiple kills all three starts `3j`, `3j+1`, `3j+2`".
15. Lines 519-525: "`parity_attained` tiles with the GAPPED domino `{x, x+2}`, which lives in one parity class, so `anchor` must split the gears into an even pool and an odd pool and one cell is lost when `m` is odd ... `triple_attained` tiles with the SOLID triomino, which needs no split and loses nothing ... The parity defect is a property of the separation, not of the tooth count."
16. Lines 539-542 (L45): "If `x` and `x + d` are both run-of-three starts with `d` in `{2, 3}`, the three unstruck numbers of each overlap enough to make `x + 1` a start as well, so the two are never CONSECUTIVE".
17. Lines 562-565, 589-591 (L44): "'both open' is a per-gear condition, so it factors"; "`5 <= g` is used in exactly one place: the cases `g | d +- 2` need `g` not to divide 4, to rule out the SECOND collision".
18. Lines 733-736: "Two teeth, so two positions: `card_strikes_window_le_two` is the union of the two one-multiple counts at `x` and at `x + 2`."
19. Lines 750-753: "Spanning is a threshold, not a matter of degree: it starts exactly two tiers down. One tier down it fails for every tier with two or more gears, and the only escape is the degenerate single-gear tier (its 'silent top'), where the gear IS the period."
20. Lines 766-769 (exhaust cap): "`n = p m` with `m >= 2` forces `m (C+1) <= C C`, hence `m < C`, hence a prime factor of `n` at or below the cut."
21. Lines 788-793 (`CutMono`): "a prime-density statement about `(cut q j, cut q (j+1)]`, not stack arithmetic". Exact stop in R35: "So it is carried explicitly." Resumed in R36 (item 28).
22. Lines 805-810 (`le_prod_primesLE`): "`n = p m` with `p` least ... Bertrand supplies a prime in `(m, 2m]` ... `n# >= p' m# > m m >= p m = n`."
23. Lines 827-829 (`quiet_zone`): "the 'at most one' coming from `p r >= (Q+1)^2 > Q^2` for two prime factors above `Q`."
24. Lines 945-946, 956-971 (L67): "`off_pair_diff` is the whole content: a gear's two teeth are at separation `2`, or at separation `g - 2` the other way round, and **nothing else**"; "the crossing separation is `g - 2`, which fits in the window exactly when `g <= L + 1`"; "the tail hypothesis `g > L + 1` is the right one either way, because it is the negation of the crossing condition"; the restriction `L <= g` "is necessary, not cosmetic: for `g < L` a gear may fail to reach the ends at all (e.g. `g = 5`, `L = 10` ...)".
25. Lines 987-993 (L68): "a piece meets any set in at most two cells, so `k >= |S| / 2`"; "pieces never cross parity, so a cover splits into two disjoint pools and the costs ADD". Exact stop: lines 995-998, the general maximal-run identity "was not attempted".
26. Lines 1021-1032 (L69): necessity - "Every gear that strikes an uncovered cell is a tail gear by definition, and `trace_subset_domino` ... puts its whole trace inside one piece"; sufficiency - "a gear given the residue `-(c + 2)` strikes both `c` and `c + 2` whatever its size ... A tail gear's EXTRA strikes inside the window ... can only help a cover, never hurt it."
27. Lines 1076-1083 (`parity_law_of_rule`): "at `L = 2m - (m mod 2)` every gear is above `L + 1`, so the core is empty ... **oddness is used exactly once and exactly here** - at even `m` the hypothesis `g > 2m + 1` leaves `g = 2m + 2` possible in principle, and it is oddness that pushes `g` to `2m + 3`".
28. Lines 1114-1130 (`CutMono` from `q = 5`): "ONE strong induction on `b` with a halving step, and no logarithm appears"; "the motor carries `2, 3, 5` and `q`, so `q# >= 30q`"; "at `q = 5` it is the finite evaluation `7 * 11 * 13 = 1001 > 120 = 4 * 30`".
29. Lines 1321-1328 (`gap_census`): "the size hypotheses of the branch are only needed to EVALUATE `|E_g(S)|` (W23's universality), not to state or prove the law."
30. Lines 1338-1342 (`gap_four_zero`): "At `d = 4` the interior position `2` contributes the offsets `2` and `4`, both already among the boundary offsets `{0, 2, 4, 6}`, so `E_g(S u {2}) = E_g(S)` ... the two products agree and the signs differ, and the sum is `0`."
31. Lines 1434-1436: "**the one-orbit / CRT reduction is not used for E4 at all**, only E5's count `|U| = 2g + 2h - 4` needs CRT."
32. Lines 1471-1479 (`exists_unstruck`): "three consecutive columns have three distinct residues mod `g >= 3` and a gear has two teeth, so at EVERY phase some column of the first three is unstruck"; "The far gear ... needs no size hypothesis at all - `L <= arc h t` with `L >= 1` already forces `h >= 2 L`"; "`3 <= g` cannot be dropped: `g = 2, s = 1` strikes every column of every run".
33. Lines 1510-1516 (+4 laws): "a one-tooth gear carries one strike per period, not two"; "the union count `gh - (g-2)(h-2)` is CRT; for `g = h` the period is `g`, not `g^2`"; "`max` and `min` handled by the same per-phase identity (`card_union_add`), so the two directions are one proof".

## Stretch 2: lines 1563-1780 (Rounds 39 and 40)

Round headings: R39 "theorem (E) at one step (E6), (E) in its true form, and prefix inheritance
(E7)" (line 1563), file `proofs/OneStepE.lean`, sources `lengthen_never_precede.md` and
`position_frontier.md` (lines 1570-1571); R40 "(2026-09-11): the core leftover,
`proofs/CoreLeftover.lean`" (line 1751), "Written by the Formalist lane (stopped at a session
limit with five build errors), finished by the manager" (lines 1753-1754).

### a. OBJECTS

1. `SmallFactor q n` (line 1584): "`∃ p, p.Prime ∧ 5 ≤ p ∧ p ≤ q ∧ p ∣ n` -- a gear of {5..q} divides n".
2. `Blocked q k` (line 1585): "`SmallFactor q (6 * k - 1) ∨ SmallFactor q (6 * k + 1)` -- column k struck".
3. `W q'` (line 1586): "`(q' ^ 2 - 1) / 6` -- the square column".
4. `MaxRun q a b` (lines 1587-1588): "maximal run a..b": every column `a..b` blocked, `a - 1` and `b + 1` not blocked.
5. `hgap` (lines 1593-1595): "'`q'` is the next prime after `q`' enters only as `hgap : ∀ p, p.Prime → p < q' → p ≤ q` (no prime strictly between)".
6. Home column and exception set (lines 1640, 1656-1658): "the home column `(q' + 1)/6`", "the square column `W`", "the document's `N_1 ∪ N_2`".
7. `Rough B n`, `PrimeOrSemiprime B n`, `primesIn N` (lines 1760-1761): "no prime factor below B"; "the primes in [5, N]".
8. `Covered / leftover / run / record` (lines 1761-1762): "for an abstract `Struck : N -> Prop`".

### b. EXACT LAWS

R39 (namespace `OneStepE`; ledger lines 1737-1749):
1. (E) general form (lines 1612-1615, 1739): `blocked_iff_of_sqrt_le`, `blocked_iff_min_sqrt`: `Blocked q k ↔ Blocked r k` for `sqrt(6k+1) <= r <= q`, `q < 6k - 1`. "**proved**"; "The true general form needs no next prime at all" (line 1609).
2. (E) as `position_frontier.md` states it (lines 1616-1617, 1740): `blocked_iff_sqrt`. "**proved inside the prefix** `6k + 1 < q'^2`".
3. (E) outside the prefix (lines 1605-1608, 1741): `E_needs_prefix : Blocked 7 8 ∧ ¬ Blocked 5 8 ∧ Nat.sqrt (6 * 8 + 1) = 7`. "**refuted** at `q = 5, k = 8`".
4. E6, one step (lines 1630-1638, 1742): `blocked_succ_iff`: for `6k + 1 < q'^2`, `Blocked q' k ↔ Blocked q k ∨ 6 * k - 1 = q' ∨ 6 * k + 1 = q'`. "**proved**".
5. E6, exception set `N_1 ∪ N_2` (lines 1643-1658, 1743): `blocked_succ_W`, `blocked_W_iff` ("N_2: new iff q'^2 - 2 prime"), `home_minus_open_iff` ("N_1: new iff (q', q'+2) twin"), `home_plus_blocked` ("q' = 1 (mod 6): never new"), `new_iff`, `not_new_of_ne`. "**proved**"; "`new_iff` is E6 verbatim".
6. `h(q') <= d_0(M)`, equality iff twin (lines 1662-1671, 1744): `blocked_of_lo_lt`, `le_lo_of_open`, `home_isLeast_open`. "**proved**".
7. Reduction (R), one member (lines 1676-1677, 1745): `smallFactor_iff_not_prime`, `smallFactor_of_lt`: for `n` coprime to 6, `q < n < q'^2`, `SmallFactor q n ↔ ¬ n.Prime`. Proved.
8. Square-column identities (lines 1680-1681): `exists_sq_eq_six`, `six_mul_W_add_one` ("`6 * W q' + 1 = q'^2` for `q'` coprime to 6"). Proved.
9. E7, pointwise (lines 1688-1691, 1746): `blocked_succ_iff_of_ne`, `blocked_succ_iff_of_not_new`. "**proved**".
10. E7, maximal runs (lines 1692-1708, 1747): `maxRun_succ` ("a maximal run of `M + q'` inside `[2, W - 1]` ... is a maximal run of `M` with the same first and last column") and the converse `maxRun_succ_of`. "**proved**".
11. E7, the frontier clause `R_min` (lines 1710-1712, 1748): "**not formalised** (no `R_min`, `d_0`, `F_pre` objects in the corpus)".
12. E8, the induction step (line 1749): "not attempted (not in the brief; needs the frontier objects)".

R40 (namespace `CoreLeftover`; lines 1764-1780; no status table, each listed as a kernel theorem):
13. "**S11 rigidity**" (lines 1764-1767): `rigidity`, `card_eq_card_primesIn`, `eq_minFac_pow`: "a Finset of integers in [5, N], pairwise coprime, each coprime to 6, with at least as many members as there are primes in [5, N], consists of prime powers and its least-prime-factor map is a bijection onto those primes."
14. "**The two-prime lemma**" (lines 1768-1769): `primeOrSemiprime_of_rough_lt_cube`: "1 < n < B^3 and B-rough gives n prime or n = p q with primes p, q >= B. No hypothesis on B."
15. "**The depth lemma, slot form**" (lines 1770-1772): `twin_of_rough`, `slot_types_of_rough`, `twin_of_not_blocked`, `slot_types_of_not_blocked`, `not_blocked_iff_twin`: "both members B-rough and n + 2 < B^2 gives a twin; below B^3 each member is a prime or a two-prime product."
16. "**S12 the crossing**" (lines 1773-1778): `leftover_eq_zero_iff`, `exists_leftover_zero_iff`, `run_isGreatest`, `le_record_iff`, `sInf_leftover_eq_zero_iff`, `min_leftover_eq_zero_iff_record`, `crossing`, `crossing_core`: "the minimum leftover over a section is 0 iff the record (the longest fully covered run beginning in the section) is at least L"; `blocked_unbounded_open`.
17. "**The section identity**" (lines 1779-1780): `leftover_eq_card_twins`, `stretch_twins`: "inside a stretch below (q + 1)^2 the leftover of {5..q} is exactly the number of twin slots in it."

Audits:
18. R39 (lines 1578-1579, 1721-1733): "32 declarations (4 defs, 28 theorems), zero sorries ... The ledger is now 408 declarations across nine libs"; green, 740 jobs. R40 (lines 1755-1758): "green at 1036 jobs. Zero sorries; no `decide`, `native_decide` or `Lean.ofReduceBool`. Audit of twenty declarations".

### c. UNEXPLAINED REGULARITIES

none.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. Theorem (E) as `position_frontier.md` states it, outside the prefix (lines 1599-1609). Class (i), refuting instance held in the kernel: "`E_needs_prefix : Blocked 7 8 ∧ ¬ Blocked 5 8 ∧ Nat.sqrt (6 * 8 + 1) = 7`" - "(`q = 5`, `k = 8`, members `47, 49`, `6k - 1 = 47 > 5`; `sqrt 49 = 7` and `7 | 49`, but `{5}` strikes neither member)". "Its proof uses `sqrt(n) < q'` silently".
2. The hypothesis `6k - 1 > q` (lines 1623-1625). Kept, with an instance: "cannot be dropped: column `1 = (5, 7)` is blocked by `{5..7}` and `sqrt 7 = 2`."
3. The corpus's existing column predicates (lines 1571-1576): `TopMachineWheel.ColOpen` and `Census.lo`/`Census.hi` not used; "neither gives the engine `{5..q}` as an object. So the predicate is defined afresh". Dropped with a reason.
4. E7's frontier clause (lines 1710-1712): "is not formalised: it needs `R_min`, `d_0`, `F_pre` as objects, none of which the corpus has." Class (v)-with-reason (missing objects).
5. E8, the induction step (line 1749): "not attempted (not in the brief; needs the frontier objects)". Class (v)-with-reason.
6. A replacement core (lines 1764-1767). Class (ii), proved in the kernel (`rigidity`): "A pairwise-coprime replacement core does not exist."

### f. LOOSE ENDS

1. Lines 1710-1712, 1748: E7's frontier clause "`R_min^{M+q'}(L) = R_min^M(L)` for `d_0(M+q') <= L <= F_pre(M)`", not formalised.
2. Line 1749: E8, the induction step, not attempted.

(None of the loose ends listed under Stretch 1 is picked up in Rounds 39 or 40. The Round 40 section, lines 1751-1780, has no "not attempted" list; the document ends at line 1780 with the section identity.)

### g. CONSTRUCTION ARGUMENTS

1. Lines 1599-1602: (E)'s original proof "uses `sqrt(n) < q'` silently, i.e. the column is in the prefix; without that the statement is false".
2. Lines 1620-1625 ((E), "Mechanism, as proved"): "a gear `p <= q` dividing a member `n > q` shows `n` composite (`p ≠ 1`, `p ≠ n`), so the least prime factor of `n` has square `<= n <= 6k + 1` ..., is `>= 5` because `n` is coprime to 6 ..., and is a gear of `{5..r}` for every `r >= sqrt(6k+1)`. The hypothesis `6k - 1 > q` is used exactly once, to rule out `n = p` (a prime member that is itself a gear)".
3. Lines 1634-1638 (E6): "Below its square the new gear's only new strike is at its home column: if `q' | n` with `n < q'^2` and `n ≠ q'` then `n` is composite, its least prime factor `r` has `r * r <= n < q'^2` so `r < q'`, hence `r <= q` by `hgap`, and `r >= 5`."
4. Lines 1668-1671 (`home_isLeast_open`): "every column whose lower member is below `q'` is struck by `{5..q}` (a prime member below `q'` is a gear; a composite one has a prime factor `<= sqrt < q'`). That is the identity `h(q') <= d_0(M)` ... with equality iff twin."
5. Lines 1680-1683 (square column): "`{5..q}` does not strike `q'^2` ... this is where `q < q'` rather than `q ≤ q'` is forced - at `q = q'` the old engine strikes the square".
6. Lines 1702-1705 (`maxRun_succ`): "the home column cannot lie in such a run at all, because every column below it is blocked under `{5..q}` (`blocked_of_lo_lt`), so the open neighbour `a - 1 >= 1` would be blocked - the run would have started at column 1."
7. Lines 1705-1708 (`maxRun_succ_of`): "the run through the square column keeps its start and grows into the section; the run next to a new home column fuses with the initial run".
8. Lines 1710-1712, exact stop of the E7 line in the kernel: "The frontier clause of E7 ... is not formalised: it needs `R_min`, `d_0`, `F_pre` as objects, none of which the corpus has. `maxRun_succ` is the statement it is proved from."
9. Lines 1764-1767 (S11): a pairwise-coprime set in [5, N], coprime to 6, with at least as many members as primes in [5, N] "consists of prime powers and its least-prime-factor map is a bijection onto those primes. A pairwise-coprime replacement core does not exist."
10. Lines 1768-1772 (two-prime and depth lemmas): "1 < n < B^3 and B-rough gives n prime or n = p q with primes p, q >= B"; "both members B-rough and n + 2 < B^2 gives a twin".
11. Lines 1773-1778 (S12): "the minimum leftover over a section is 0 iff the record ... is at least L; for the engine {5..6L+1} as the core the hypothesis 'some slot beyond every x is open' is discharged by `blocked_unbounded_open` (an explicit open column with members 1 and 3 modulo every gear)."
12. Lines 1779-1780 (section identity): "inside a stretch below (q + 1)^2 the leftover of {5..q} is exactly the number of twin slots in it." The document ends here.

---

# Item counts

| document | a objects | b laws | c regularities | d owner's words | e closings | f loose ends | g construction arguments |
|---|---|---|---|---|---|---|---|
| top_machine_6.md | 17 | 14 | 10 | 3 | 8 | 8 | 15 |
| top_machine_7.md | 18 | 16 | 4 | 0 | 19 | 10 | 22 |
| top_machine_8.md | 20 | 20 | 8 | 2 | 15 | 10 | 17 |
| top_machine_lean.md, stretch 1 | 35 | 74 | 3 | 3 | 16 | 19 | 33 |
| top_machine_lean.md, stretch 2 | 8 | 18 | 0 | 0 | 6 | 2 | 12 |
| total | 98 | 142 | 25 | 8 | 64 | 49 | 99 |

Notes on the counts: under d, `top_machine_6.md` has one verbatim owner quotation (lines 16-19)
and two owner-attributed rules; `top_machine_8.md`'s two items are attributed to "the task", not
to the owner; `top_machine_lean.md`'s three are references to the owner's construction, stack and
vocabulary with no verbatim quotation. Under e, closings by a proof (positive closures) are
listed and counted alongside the five classes, each marked as such.

LANE 22 COMPLETE
