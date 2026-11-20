# docs/novel/saturation-theorem.md

## Objects

- a1. F(M): "the machine's largest gap between openings (the paired Jacobsthal object in the 6k+-1 frame)" (L5-6).
- a2. F2(M): "the largest sum of two ADJACENT gaps" (L6); "the maximum over the old gap word of the sum of two adjacent gaps" (L20).
- a3. Chain with k deletions; a k = 1 chain is "a single deleted opening, merging its two adjacent gaps" (L47-50).
- a4. Merge transform and its laps: "each opening of M is deleted in some lap of the merge transform" (L50-51).
- a5. The two regimes: saturated (q - 1 > F(M)) and the consecutive chain (q' = next prime after y, where "one always has q' < F(M)") (L22-23).
- a6. Deletion-spacing lemma (deletion-spacing.md): an interior gap "0 or +-1 mod q and at least 3, hence at least q - 1" (L47-49).

## Laws, each with its status

- b1. Theorem (saturation): "Let M be a machine with maximum gap F(M), and let q be a prime coprime to M's period with q - 1 > F(M). Then F(M+q) = F2(M)" (L15-20). Status "PROVED (elementary, from the chain condition and the deletion-spacing lemma); SCRIPT-VERIFIED over 48 pairs with zero violations. Not kernel-checked." (L44-45).
- b2. "F(M+q) >= F2(M) always (a k = 1 chain needs no interior structure)" (L28-29, L74). Stated as elementary.
- b3. "along the consecutive chain (q' = next prime after y) one always has q' < F(M), so the theorem covers far-gear additions only" (L22-24), cited to constructor.md R15.
- b4. Corollary, checked directly: "machine {5, 7} plus any of q = 11, 13, 17, 19, 23, 29, 37, 41, 53 gives F = 21, increment 6 every time" (L60-61; L39-40).
- b5. "F2 is independently computable by search (rust2/src/bin/holegap.rs), validated against the pattern in all seven cases y = 7..29" (L62-64).
- b6. Adjacent kernel material: "proofs/Spectrum.lean (merged_eq, merged_le_spectrum: merged length is a window sum, F(M+q) <= F_{k_max+1}(M))" (L65-66).
- b7. "for every prime q > F(M) + 1 coprime to the period, the paired Jacobsthal value of M+q equals F2(M)" (L81-82).

## Regularities whose mechanism is open

- c1. "along the consecutive chain ... one always has q' < F(M)" (L22-23): stated as always, by citation (R15); mechanism: open.

## Construction arguments

- g1. "above q - 1 > F(M) no chain of two or more deletions can exist (its interior gap would have to be 0 or +-1 mod q and at least 3, hence at least q - 1 > F(M), impossible), while every adjacent pair of old gaps IS merged somewhere (each opening is deleted in some lap), so the maximum saturates at F2(M) exactly" (L32-35); proof text L47-52. Complete (QED L52).
- g2. "F(M+q) >= F2(M) always (a k = 1 chain needs no interior structure)" (L28-29). Complete as stated.
- g3. "the compliant and the needed regimes are disjoint" (L23-24).

## Open leads

- f1. "the saturation equality itself and the deletion-spacing lemma it rests on are paper proofs only" (L67-68).
- f2. "The one-tooth analogue (with the same proof shape) would evaluate ordinary g(P*q) for all large q from the gap word of P" (L82-83; L93-94); "in the ordinary one-class frame the analogous statement looks derivable from Holt & Rudd's machinery with modest effort" (L130-131). Not carried out.
