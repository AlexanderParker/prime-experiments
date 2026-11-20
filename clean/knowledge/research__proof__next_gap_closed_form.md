# research/proof/next_gap_closed_form.md

## Objects

- a1. "Closed form": "an explicit finite expression in the machine's residues that evaluates to the gap with a certificate, not a formula in p alone" (lines 3-5).
- a2. The mex form of the next opening: "for a gear set G of m gears all larger than 2m, the next open pair after x is x + mex{ (-x) mod g, (-x - 2) mod g : g in G }" (lines 10-12).
- a3. The in-use form with a certificate: "replace each gear's residue by its arithmetic progression truncated at a bound B: M_B(x) = mex of the union over gears of { r_g + k g <= B }, with r_g the gear's residues after x" (lines 19-22).
- a4. Core / tail: "on a stretch of L slots the gears at most 6L + 1 (the core) decide, the gears above (the tail) contribute at most one domino each" (lines 23-25).
- a5. The fold: "gears 2 and 3 leave the slots (6j - 1, 6j + 1); gears 2, 3, 5 leave the anchor's cycle of 30 with its three slots per cycle" (lines 26-27).
- a6. The assembled function: "C = the primes at most B (the core) and T = the primes in (B, sqrt(p + B)] (the tail). Then g(p) = mex( U_core(p, B) union { (-p) mod q : q in T } ) where U_core(p, B) = the union over q in C of { ((-p) mod q) + k q : k >= 0, <= B }" (lines 33-38).
- a7. The folded form: U_core "loses its three smallest progressions, replaced by 'the next anchor-open position after p', a lookup in one cycle of 30" (lines 53-55).
- a8. The twin version: "g_2(p) = mex(U_core^2 union { (-p) mod q, (-p-2) mod q : q in T })"; "The next twin after p is p + g_2(p)" (lines 76-79).

## Laws, each with its status

- b2. "The true hypothesis (top_machine_5.md, L50): the mex form is exact iff the machine's record is below its smallest gear, F_top < q', not 'gears > 2m'" (lines 17-18). Status as cited: L50 of top_machine_5.md.
- b3. In-use form: "(top_machine_5.md, L57; exact on 890,501 walks)" - "if M_B(x) < B the answer is exact (every strike below B is listed)" (lines 19-22). Measured, 890,501 walks.
- b4. Core / tail split: "KERNEL `loaded_record_rule`, round 36" (line 23).
- b5. Square-root rule: "KERNEL `OneStepE.blocked_iff_sqrt` ...: a number below P^2 with no prime factor below P is prime" (lines 28-29).
- b6. Assembled `g(p)`: "certified exact whenever g(p) < B" (lines 38-40). Status: assembled from the pieces above; no separate kernel name.
- b7. Twin version: "exact when g_2 < B (top_machine_5.md L57 measured this on {5..31}; the free-regime half is `mex_form` in the kernel)" (lines 77-79).

## Construction arguments

- g2. Tail and core: "a gear q > B strikes at most one position in (p, p + B], namely its first multiple after p, at offset (-p) mod q. Why the core needs its progression: a gear q <= B strikes about B/q positions in the stretch" (lines 42-44).
- g3. Certificate: "then every strike of every gear below sqrt(p + B) on (p, p + B] is in the set, and by the square-root rule the least missing position is prime" (lines 39-40).
- g4. "the free-manifold regime (every gear above the record), which the primes never satisfy because 2, 3, 5, 7 are gears" (lines 65-66).

## Open leads

- f1. A formula in p alone: "the last section says what one would require" (lines 5-6); what is stated is that "no expression on the record compresses" the residues (line 64). Nothing later in this document takes it further.
- f2. A bound on `g(p)`: "would need a bound on the mex over the residues, i.e. on the longest run of consecutive positions each hit by some residue progression" (lines 67-68).
