# R: the proved chain ending at K (2026-11-21)

Source: `proofs/range_proof.md` sections 2, 3, 5. Every arrow here is PROVED with its kernel name.

## Down to the target

- K (every twin node s >= 29 has its next twin node t with t + 2 <= s#)
  <=> every twin node s >= 29 is Good (definition; `Good`, `NextNode`)
  <=> RangeAll <=> RangeStatement q at every prime q >= 7 (Lemma 10: `range_iff_all_good`,
  `rangePrime_iff_all_good`, `rangeAll_of_all_good`)
  => twin pairs unbounded (Lemma 11: `twins_unbounded_of_rangeAll`; Lemma 7:
  `range_implies_unbounded`).
- Other equivalent forms of K: E1 to E10 (`range_proof.md` 3.4), among them the reach form
  (`reach_unbounded_iff`), the rung form (`good_iff_exists_rung`), no terminal node
  (Lemma 14(f), `bad_iff_terminal`).
- Finite part: RangeStatement q for 7 <= q <= 39,377,242,978 (Lemma 28, witnesses (29, 31),
  (59, 61), c_198437).

## Arrows into K whose converse is not proved

- S1 (copy form) => K (Lemma 15, `copy_range_implies_rangeStatement`); K => S1 OPEN.
- S2 (missed-copy chain) => S1 => K; converses OPEN.
- S3 (fixed cut) => S1; converse OPEN.
- S4 (NS, two rungs) => K (Lemma 13, `all_good_of_ns`); converse OPEN.
- W(s) => W2(s) => S1_s => Good s (N11); converses OPEN.
- H3_s => Good s (N20); H_t => Good t (N23); converses OPEN.
- New this session: GC_q => RangeStatement q (R.1, below); converse OPEN.

## The first step with no proof

K itself, OPEN. Every arrow from K down to "infinitely many twin primes" is in the kernel, and every
statement above K is a strengthening of K.

## R.1 GC_q (this session)

GC_q: some gear p with p <= q < 6p - 1 has its gear column (6p - 1, 6p + 1) open.
GC_q => RangeStatement q: the pair has lower leg 6p - 1 > q and upper leg 6p + 1 <= 6q + 1 <=
q# for q >= 7 (and < q^2, so machine q alone decides it).

Result (`gear_columns.py`, output `gc_1e8.txt`): MEASURED for every prime q in [7, 10^8],
0 exceptions. 91,120 open gear columns p <= 10^8; first 2, 3, 5, 7, 17, 23, 47, 103, 107, 137,
283, 313. Largest ratio of consecutive open gear columns: 2.4286 (7 -> 17); above 100: 2.0657
(137 -> 283); above 10^3: 1.27395; 10^4: 1.05948; 10^5: 1.02206; 10^6: 1.0028; 10^7: 1.00071.
Largest gap: 12,324 after 30,802,483. Pre-registered ratio clause "below 2 above 100" is FALSE
AS STATED at 137 -> 283 (2.0657); the GC clause (ratio below 6) holds.

## R.1.1 Mutual strikes between gear columns (this session)

PROVED for every machine size, kernel `GearColumnMutual.mutual_strike_bound`,
`GearColumnMutual.mutual_strike_list`, `GearColumnMutual.mutual_strike_list_real`
(file `C:/dev/primes/proofs/GearColumnMutual.lean`; axioms propext, Classical.choice,
Quot.sound only).

Statement: for primes 5 <= h < g, if gear h strikes column g and gear g strikes column h, then
(h, g) is one of (5, 29), (5, 31), (7, 41), (7, 43), (11, 13).

Argument from the construction:
1. g strikes column h: g divides 6h + e2, e2 = +-1. Write 6h + e2 = c g. Since h < g and both
   are odd, 6h + 1 < 6g, so 1 <= c <= 5.
2. h strikes column g: 6g + e1 = d h, e1 = +-1.
3. Multiply step 2 by c and use step 1: c d h = 6 c g + c e1 = 36 h + 6 e2 + c e1. So
   h (c d - 36) = c e1 + 6 e2.
4. With c in 1..5, c e1 + 6 e2 is nonzero and of size at most 11. So h <= 11.
5. g = (6h + e2)/c <= 67. The finite range gives the five pairs.

Mechanism read off the list: in four of the five pairs c = 1, so g is a leg of h's own column
(29, 31 are the legs of column 5; 41, 43 of column 7); gear g strikes column h because it is
its member, and h strikes column g because 6g = +-6 (mod h) lands on +-1 only for h = 5, 7.
The fifth is 13 | 65 = 6*11 - 1 (c = 5) with 11 | 77 = 6*13 - 1.
Above gear 13 every strike between two gear columns runs one way: if h closes column g, column
h is not closed by g.

Check: exhaustive search over g <= 10^5 gives exactly the same five pairs.
