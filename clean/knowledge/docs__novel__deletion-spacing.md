# docs/novel/deletion-spacing.md

## Objects

1. Lap deletions: "When a new gear q is added to the machine, its deletions of old openings happen lap by lap (see `merge-law.md`): within one lap the deleted openings all lie in two fixed residue classes mod q" (L5-7); the classes are `{phi, phi+1} mod q` in the adjacent frame (L32, L43).
2. Adjacent frame: "every odd prime q, gear 3 included, blocks the adjacent pair {o, o+1} mod q; all machine positions and gaps live in this frame, and are exactly 3x the k-frame quantities" (L13-15).
3. k-frame: "slot k = (6k-1, 6k+1), teeth at +-6^{-1} mod q" (L21).
4. Chains: "runs of consecutive deletions (chains, up to 6 literal members)" (L33-34).

## Laws, each with its status

1. Lemma (deletion spacing): "Let M be a machine with exposed set E, and add gear q coprime to the period. Within one lap, any two consecutive deleted points of E are at least q - 1 apart. The bound is tight: it is attained at q = 13 and q = 19." (L17-19). Status: "PROVED (elementary, three-line case analysis); tightness SCRIPT-VERIFIED" (L40); "Not formalised in Lean" (L57).
2. Measured minimum spacings against `q - 1`: "12 vs 12 (q = 13), 18 vs 16 (q = 17), 18 vs 18 (q = 19), 24 vs 22 (q = 23)" (L50-52).
3. k-frame form: "the same argument gives the corresponding (q +- 1)/3-scale spacing (the project's law list records it as 'deletion spacing (q+-1)/3'); the adjacent-frame statement above is the proved and measured primary form" (L21-23).
4. "a stretch of length G contains at most 1 + G/(q-1) deletions, so a chain of k deletions needs span >= (k-1)(q-1)" (L61-62); span law "span >= floor((k-1)/2)*q in the k-frame law list" (L62-63).
5. "The k = 2 case of the chain condition reproduces the lemma: a single interior gap must be 0 or +-1 mod q and at least 3, hence at least q - 1" (L55-56).
6. "when q - 1 > F(M) no interior gap can qualify, so only k = 1 chains exist" (L65-66), "the k = 2 hinge of the saturation theorem (separate entry)".

## Regularities whose mechanism is open

1. Tightness is attained at q = 13 (12 vs 12) and q = 19 (18 vs 18) and not at q = 17 (18 vs 16) or q = 23 (24 vs 22) (L50-52). reason: open for which q attain the bound.

## Construction arguments

1. The lemma's proof: "Within one lap the deleted points lie in two residue classes {phi, phi+1} mod q, so any two deleted points differ by 0 or +-1 mod q. Old gaps are at least 3, so two distinct exposed points differ by at least 3. A difference delta >= 3 with delta = 0 mod q gives delta >= q; with delta = 1 mod q gives delta >= q + 1 (delta = 1 itself is excluded); with delta = -1 mod q gives delta >= q - 1. So delta >= q - 1." (L42-46). Completed.
2. "So a stretch of length G contains at most 1 + G/(q-1) deletions, long merges are rare, and the growth of the maximum gap under one added gear is governed by q, not by the old maximum - the mechanical reason an increment law in q is possible at all." (L8-11).
3. "when q - 1 > F(M) no interior gap can qualify, so only k = 1 chains exist" (L65-66). Completed under that hypothesis.
---

## Open leads

1. "Not formalised in Lean." (L57).
2. "The increment law F(M+q') - F(M) <= alpha*q' (open link of the project's route to the target): this lemma is why the increment is q-scale at all." (L75-76).
3. The k-frame "(q+-1)/3" form is asserted from "the same argument" (L21-23); no separate proof or measurement is given here.
4. "Ziller-Morack Conjecture 6 / paired Jacobsthal growth: bounds the per-prime growth mechanism of h_2-type functions." (L77-78).
