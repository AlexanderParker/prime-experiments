# research/proof/top_machine_6.md

## Objects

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

## Laws, each with its status

1. **L57 (W76) zone rule** (lines 597-611): for every `n <= Q^2`, "n admissible <=> n = s P with s q-smooth and P either 1 or a prime > Q". Status: proof block lines 604-606 ("QED"); evidence "45 machines, `q = 5..17`, `Q = 50..10^4`, every cell of `[1, Q^2]`: **0 exceptions.**" (line 608). "This contains L46 (`top_machine_4.md`) as the case `P = 1`" (line 609).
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

## Regularities whose mechanism is open

1. Distance-3 and distance-5 gap counts nearly equal exactly when 7 is not a gear (lines 467-470, 721-723): "297,276 against 297,230 at `q = 7`, 432,223 against 432,253 at `q = 11`, but 146,337 against 186,660 at `q = 5`". The document names it "W1 (`top_machine_1.md`) surviving from the wheel onto the range as an approximate equality"; mechanism: open for the approximate equality on the range is given here.
2. At the largest machines the record is always low in the zone (lines 449-450): "At the largest machines measured (`Q = 10^4`, all six values of `q`) the record is at 1.35 to 2.63 `Q` in every case." The U competition is described (lines 442-446) but which end wins is not derived; "The bottom wins at **28 of 48** machines, and the losses are close" (line 448).
3. Truth-to-bound ratio (line 411): "Record `>=` the proved bound at 48 of 48, ratio 3.22 to 24.00". mechanism: open for the size of the excess.
4. `record/(log Q)^2` climbs 1.60 to 4.94 (lines 566-569): "which is what a first-hit maximum over a set of density `~ 1/(log Q)^2` in a window of length `~ Q` does ... but the sample is seven points and no law is claimed."
5. The first open pair above `Q` is a few cells in (lines 417-419): "7, 5, 25 and 19 cells into the zone" at `Q = 10^4, 3,162, 2,000, 1,000` (`q = 5`). Stated as a fact ("because the first open pair above `Q` is close to `Q`"); mechanism: open.
6. Length-1 gaps dominate (line 464): "length 1 is by far the commonest (21% to 44% of all gaps)". mechanism: open.
7. Pair-walk cost (lines 496-497, 682): "2.3 to 3.5 iterations", max 23, 24, 40. mechanism: open.
8. Mirror families have near-equal counts in the census table (lines 371-379): (3,1) 313,608 / (1,3) 312,952; (1,5) 129,590 / (5,1) 128,924; (2,4) 125,011 / (4,2) 124,660; (1,9) 112,132 / (9,1) 111,819. The table shows it; the document makes no remark on it.
9. Both record endpoints are `(1,1)` "at 4 of 6 machines with `Q = 10^4`" but "13 of 42" overall (line 829, lines 455-456). Conditional statement given (lines 457-459); mechanism: open for when the bottom stratum makes the record.
10. Open density peaks "near `x = Q^{1.5}`" (lines 325-328): two forces are named; the location of the peak is not derived.

## Construction arguments

1. Zone rule (lines 604-606): "Admissible means every prime factor of the rough part of `n` exceeds `Q`. Two such primes have product `> Q^2 >= n`, so at most one occurs, and it occurs to the first power for the same reason." Reaches QED.
2. No transition band (lines 72-74, 618): "for `n <= Q` a prime factor `> Q` cannot divide `n` at all. So the two rules never disagree"; "Below `p_1` no prime exceeding `Q` divides any `n`, so `P = 1` is forced". Reaches QED.
3. Stratification (line 631): "`s = n/P < x/Q`, and `P >= p_1` gives `s <= x/p_1`; attainment is by taking `P = p_1`." Reaches QED.
4. Bottom stratum (lines 141-142): "in `(Q, 2Q]` a smooth cofactor `s >= 2` would force `P = n/s <= Q`, so admissible means prime or `q`-smooth". Complete.
5. Family gcd (lines 650-651): "`gcd(s, s')` divides `s'P' - sP = 2` because `P, P'` exceed `Q` and are therefore coprime to every smooth number." Reaches QED.
6. Alignments must occur (lines 690-691): "By L59 an admissible `n` in `(Q, 2Q]` is prime or `q`-smooth; an `n` strictly inside a prime gap is neither." Reaches QED as a lower bound.
8. The U (lines 326-328, 442-446): "Two forces: the number of usable cofactors grows with height, but each family's own density falls like `1/(log(x/s) log(x/s'))`, and at the top of the zone `log x = 2 log Q`"; "At the bottom the zone is family-starved ... but the stratum is short; at the top there are 1,510 families but `log x = 2 log Q`".
9. Nothing at `Q - sqrt(Q)` (lines 81-82, 518-520): "the smooth rule holds unchanged from 1 up to `p_1`, so no density, rule or striker change can be located there"; "No density, no rule and no striker statistic changes there, because there is nothing there to change." Complete.
10. The great alignment belongs to `[1, Q]` (lines 416-420): "Its part inside the zone is short, because the first open pair above `Q` is close to `Q`".
11. `q`-independence (lines 384-387, 662-663): "Raising `q` adds families; it never changes one ... counts each of which is a property of the integers and not of the machine." Stated with evidence (nine families at `q = 5` and `q = 11`); no proof block.
12. Non-monotone growth (lines 561-562): "because the record is the maximum of two competing objects that each have their own scatter". Stops there.
13. `g0^2` as the edge (lines 535-537): "it names `Q` in the machine's own vocabulary - the first gear whose square has left the region in which every gear strikes its own square." Supported by the table lines 525-532.
14. The walk (lines 677-679): "The mex over residues of L30 ... is replaced, in the zone, by a minimum over smooth scalings of the next-prime function: the walk in the zone is a prime-gap object, not a residue object." Evidence only.
15. L4 on the range (lines 725-726): "the range inherits it because the argument is local." Stops there (argument itself is in `top_machine_1.md`).
---

## The owner's words

"**The owner's second number is right.**" (line 772).
2. Lines 24-25, "Construction rule (R4, owner): the top machine on the raw line, on its own; no clutch, no bottom machine beyond `q`-smoothness as a definition; no interpretation against the twin conjecture."
3. Lines 21-22: "*Gap alignment* here means what the owner means" (definition adopted, see a.7). (Lines 59-60 attribute Z1 to "the manager's reading", not to the owner.)

## Open leads

1. Upper bound on the zone record: "the object is named, not attacked" (line 876); parent's standing note "*OPEN: a bound above the zone*" (line 12) remains open in the sense of a bound.
2. Growth of the zone record with `Q`: "no fit is offered until the mechanism is measured" (line 190); "no law is claimed" (line 569). Nothing later in the document picks it up.
3. Z3's two further predictions are not reported in the results: "thereafter the density of rule-failures among admissible numbers grows like the density of numbers with exactly two prime factors above `Q`" (lines 88-89) and "the general rule on `(Q^k, Q^{k+1}]` is 'smooth times at most `k` primes above `Q`'" (lines 91-92). Section 3.1 and the scorecard (line 824) report only the first failure at `p_1^2`.
4. Z11's position claims: "the zone record's position as a fraction of `Q^2` tends to 0 like `1/Q`, while as a multiple of `Q` it stays bounded" (lines 187-188). The scorecard line 832 reports growth and the ratio; position/`Q` values in the table include 229.02, 3,124.95, 95.33 (lines 547, 551, 556); line 565-566 states "falls like `1/Q`" at `Q = 10^4` only.
5. Hand estimate "about 100 smooth values `s <= 10^4`" and "a few thousand ordered pairs" (lines 110-112) against measured "1,510 distinct `(s, s')` families are used, out of 175 smooth values below `Q`" (line 365): the scorecard (line 825) does not compare the two.
6. The record made at the top of the zone: "when it is made at the top of the zone its endpoints carry large cofactors" (lines 458-459); the top-of-zone record blocks (endpoints `(1,3)`, `(2,24)`; `(2,4)`, `(1,3)`, `(1,5)`, `(2,12)`, lines 459-461) get no further treatment.
8. (smooth, large) / (large, smooth) pairs "computable from the **finite smooth list alone**" (lines 127-128): counts 229 and 220 are reported (lines 361-362); the computation from the smooth list alone is not separately reported.
