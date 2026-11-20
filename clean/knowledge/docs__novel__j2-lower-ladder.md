# docs/novel/j2-lower-ladder.md

## Objects

1. It is NOT the machine's real-teeth record `F(M)`: the real twin-candidate gap at `p_n#` is `6 F(M)` (12, 30, 42, 66, 108, 150, 204 for n = 3..9), strictly below `h_2` from n = 5." (L3).
2. `j_2(P(z)) - 1`: "the longest interval [1, L] such that for some even E every n in [1, L] has n or n + E divisible by a prime <= z" (L14-15); restated as "every z-ROUGH n in [1, L] has n + E divisible by some prime <= z" (L18).
3. The ordinary (one-class) Jacobsthal problem `j`: "the same statement with 'every z-rough n' replaced by 'every n'" (L20-21).
4. The construction's sets and phases: `T_0 = {1} cup {primes in (z, L]}` (L134); GREEDY PHASE over odd primes `p <= w := z^{1-eps'}` (L136-143); MATCHING PHASE giving "each surviving q in T its own unused prime p in (w, z]" (L145-146); `A(w) = prod_{3<=p<=w} (p-2)/(p-1)` (L141).
5. The extreme-value model: "survivor density V(z), largest gap ~ log(period x density)/density", giving `h_2 ~ 2.56 z (log z)^2` and `j ~ 1.78 z log z` (L52-54).
6. Covering capacity `sum_p omega(p)/p` (L78-79).
7. Paired-minus-ordinary LOCAL EXPONENT gap (L58-60).
8. `j_k`: "the k-classes-per-prime Jacobsthal function" (L213).
9. The layered construction: "class 0 on a SPLIT range `[2,P) u (z1,x/4]`" with the second class "running the identical trick on `n+2` instead of `n`, so the joint survivor set is the twin primes rather than the primes" (L219-223).
10. The named problems (P1) to (P5) (L92-107, L257-264).

## Laws, each with its status

1. The restatement 1a: "proved, one line, script-checked exactly at z = 3..13"; "Brute-forced against Ziller-Morack's h_2 at z = 3, 5, 7, 11, 13: exact agreement" (L12, L23-24).
2. THEOREM (P1): `h_2(P(z)) >= (1/(2 e^{-gamma} C_2) + o(1)) z log z = (1.3490 + o(1)) z log z` (L28). All asserted." (L154-158).
3. Certificates as run: "L/(z (log z)^2) sits near 0.7 for z = 10^3..10^5 (varying < 1.25x) while L/(z log z) climbs" (L37-38). Measured.
4. On Ziller-Morack's 21 exact values: "c z^2 and c z (log z)^2 fit EQUALLY WELL (implied-constant spread 1.87x each)"; "h_2/(z^2-z) FALLS 0.962 -> 0.499 over z = 13..73; h_2/(z log^2 z) RISES 1.754 -> 1.951" (L47-51). Measured.
5. Model comparison: "measured/model is 0.78-0.92 for h_2 (z >= 7, excluding the z = 5 outlier 1.64) and 0.34-0.47 for j" (L54-55). Measured.
6. Local exponent gap "measured on ranges 11..29 / 23..47 / 43..73 / 11..73, is 0.753 / 0.474 / 0.328 / 0.568 - always in (0.2, 0.8) ... ASSERTED in-script" (L58-62).
7. "h_2/j runs 1.33x..2.51x the density ratio W(z)/V(z) ..., drifting UP; in exponent terms h_2/j = (W/V)^t with t = 1.22..1.51" (L63-65).
8. Capacity: paired `sum_p omega(p)/p` is 2.19/2.41/3.01 at z = 13/19/73 against ordinary 1.34/1.46/1.76; "The ordinary capacity reaches those same paired values at z ~ 4e3 / 5e4 / 3e5 / 6e6 (computed exactly in-script)" (L79-83).
9. `A(w) = (2 e^{-gamma} C_2 + o(1))/log w` "(standard; in-script check: ratio 1.0000 at w = 10^6)" (L141-143).
10. Round 25 (bookkeeping): `j_k(P(x)) >> x A^(2k-1) C^k/((5k)^k B^(2k))`; `h_2(P(z)) >> z (log z)^3 (logloglog z)^2 / (100 (loglog z)^4)` (L211-217). Status then: "asymptotic bookkeeping, NOT a written-out proof. SUPERSEDED BY SECTION 8" (L226-227).
11. THEOREM (P2'), round 26: "Let pi_2(t) <= c_1 t/(log t)^2 for t >= t_1. Status: "it is a theorem" (L227); `research/j2_layer_proof.py`, "ALL ASSERTIONS GREEN" (L278).
12. "The greedy lemma is EXACT, not approximate. Two classes mod p always capture at least `2N/p` - no `O(N/p^2)` loss (proof in the write-up, 40,000 random distributions asserted)." (L296-298).
13. "`P = A^5` is admissible only for `k <= 3`; for `k >= 4` it is too small and round 25's `(5k)^k` is too optimistic. The POWER `2k-1` ... is unaffected." (L303-305).
14. k = 1 calibration: "returns `(1+o(1)) x A C/B^2` against Rankin's proved `e^gamma = 1.781072` - ... our constant a factor 1.781 BELOW his" (L309-312).
15. "the construction does not exist at all below `log z ~ 300`, because the greedy range `[P, z1]` is empty there" (L272-274).
16. "proved upper p_n^8.04162 explicit / p_n^(4.266+eps) by citation". (Earlier lines give the explicit upper as "z^15", L100 and L163, and the gap as running "to `z^7.94`", L262.)

## Regularities whose mechanism is open

1. The greedy's measured extra logarithm: "L/(z (log z)^2) sits near 0.7 for z = 10^3..10^5 (varying < 1.25x) ... the construction as executed already tracks the one-extra-logarithm law; only its worst-case analysis loses the second log" (L37-40). Open ("named, not attempted this round", L174-177).
2. Opposite drifts on the 21 exact values: `h_2/(z^2-z)` falls, `h_2/(z log^2 z)` rises; "Neither settles." (L50-51).
3. `h_2/j` against the density ratio "drifting UP", `t = 1.22..1.51` (L63-65).
4. "the z = 5 outlier 1.64" in measured/model (L55).

## Construction arguments

1. The restatement: "The n that are themselves divisible are covered for free, so the condition is exactly: every z-ROUGH n in [1, L] has n + E divisible by some prime <= z ... the paired problem covers a set THINNER BY A FACTOR ~ log z - one logarithm, not a power" (L15-23). Completed.
2. "for h_2 the free 0-classes eat every smooth number, and c z log z becomes elementary" (L124-125). Completed (as (P1)).
3. The greedy step: "every element of the current survivor set T is coprime to p, so T meets only the p - 1 nonzero classes mod p, and the largest holds at least |T|/(p-1) elements" (L137-139). Completed.
5. "the construction does not exist at all below `log z ~ 300`, because the greedy range `[P, z1]` is empty there" (L272-274). Completed.
6. The header's separation of adversary and machine: `h_2` is the "free-class" function, and "the real twin-candidate gap at `p_n#` is `6 F(M)` ..., strictly below `h_2` from n = 5" (L3). Stated as a note; the line stops there. LANE 26 COMPLETE

## Open leads

1. "FALSIFICATION TARGET (decidable): one exact h_2(p_n#) beyond p_n = 73 separates the models ... a dedicated run at 151+ decides." (L109-112); restated at L265-267 and L365-367. No such run is reported.
2. (P3): open (L98-101), then "PRICED ... NOT REACHABLE" (L356-361); "the sharpened conjecture `h_2 = z(log z)^{3+o(1)}`" (L362).
3. "(P5), the k-class family upper side, remains open" (L363-364; posed L263-264).
4. "whether greedy's measured extra logarithm (1b) can be proved directly (the size of the largest residue class of the primes in (z, L] mod p is a mean-value / large-sieve statement - named, not attempted this round)" (L174-177).
5. (P4), the reframe of ZM Conjecture 6 as "TRUE WITH ROOM" (L102-107), rests on 1c's model; after the model is demoted in 7a (L237-253) (P4) is not restated.
7. FKMPT "does not treat two free classes per prime. Flagged RELAY-SOURCED; re-verify verbatim before citing." (L195-198). Section 8-bis reads the paper first-hand and reports that Remark 7 "names our sieving system explicitly" (L321-326); the round-24 sentence is left in place.
