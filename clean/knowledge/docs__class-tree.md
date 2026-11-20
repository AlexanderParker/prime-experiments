# docs/class-tree.md

## Objects

- The class tree: "**A node at level i** = a residue class mod P_i = a spot description under every umbrella so far." (L7). "The tree the umbrella picture suggests is a real object (the turn-law tree of `twin-prime-program.md` section 17e; the nested classes of section 1h)" (L3-5).
- Children: "**Adding gear q** splits each node into q children - the q phases the new gear can present, one per lap of the old machine. The turn law kills exactly 2 of them (the children landing on the new gear's teeth, positions closed-form from the slip); q-2 survive, the shield-child (= 0 mod q) among them." (L8-11).
- Fully-shielded branch: "k = 0 mod everything (slot 0, primorial multiples); generic twins are all-umbrella branches." (L13-14).
- Smallest-representative-first search: "the constructor, tree-shaped" (L27-28).
- Sufficient sub-set / graded window: "gears <= z are exact on slots whose members stay below nextprime(z)^2. The subset needed depends on where in the window you look, not on the window top." (L48-50).
- Depth needed for a twin: "depth = isqrt(twin member + 2)" (L52).
- Event horizon: the top gear's "whole unique contribution is the boundary: its self-pair at the bottom edge and its square at the horizon" (L72-73).
- Nudge home: "nudge home 595 of the {5,7,11,13} machine is (3569, 3571)" (L78-79). Not defined further here.
- Layer: "one layer = one prime retiring into the working set, horizon advancing y^2 -> y'^2." (L81-82).
- Pseudo-twin: "a pseudo-twin like (209,211) = (11*19, prime) that only q can unmask" (L96); "PT = pseudo-twin (partner prime, the deciding kills)" (L175).
- Minimal subset: the smallest gear set that is exact on the window (L93-105).
- Fragile slot: "'q is necessary' = 'q owns a lone-killer fragile slot in the window'" (L108-109); "fragile (degree 1 - the deciding pseudo-twin slots)" (L196-197).
- Square gate: "descending exclusion halts at the first q with q^2 - 2 prime, because a gear's square is its first root kill" (L131-133). Floor-setters: "Gears with q^2 - 2 prime are permanent floor-setters, each owning an eternal square pseudo-twin." (L146).
- Coprimes of a gear (the second killer category after squares): catalogued per gear for the 23-window, with pseudo-twin count and in-set/out-set split (L153-164); "in-set coprimes are the crossed teeth of the pair machines (143, 221, 437)" (L167-168).
- Territory map: "Per gear: shadow zone (< q^2, always covered by smaller gears), then the root-kill territory [q^2, 169)." (L174-175).
- Overlap map / degree census: twins (degree 0), fragile (degree 1), double, hub (L196-199). Hub: "slot 24 = (143,145): the 11x13 product plus gear 5 on the partner - a pair-lattice act landing inside a lower gear's lattice" (L198-199).
- Joint umbrella and umbrella-jumping: "a twin IS a slot whose joint umbrella exists over the certifying set (graded depth: gears <= sqrt(member)). Umbrella-jumping - next joint umbrella, read its interval in closed form, hop past" (L214-216).
- Stack certificate: "per-gear rooms, minima = the binding gears" (L221); example slot 23 = (137,139) "pinched to width 1 from three directions" (L221-223).
- Stride/window ratio (L227-232, L249-254).

## Laws, each with its status

- Turn law on children: kills exactly 2 of q; q-2 survive (L9-10). Status: cited (turn law).
- "**The tree is never extinct**: every node has >= q-2 >= 3 children (prod(q-2) >= 1, proven)." (L12). Status: proven.
- "**Sound prune (proven, section 17e):** the level-i ancestor of slot k is k mod P_i <= k, so discarding branches whose smallest representative exceeds the search bound never loses an answer within the bound." (L25-27). Status: proven, cited to twin-prime-program.md section 17e.
- "The tree provably always has open branches, and one within F_k(y) of any point" (L33-34). Status: "provably".
- "**No subset covers the whole window.** Every gear's square is an in-window root kill on a candidate (q^2 = 1 mod 6 always - squares of gears are always right members), so dropping gear q falsely opens slot (q^2-1)/6 whenever q^2-2 is prime." (L44-46). Instance: "Drop 13 from the y=13 set and slot 28 = (167, 169) reports as a twin." (L46-47).
- Graded window (L48-50). Status: stated as a "one-line fact".
- First-twin depth table (L54-58): y = 41, 109, 197, 389; first twins (59,61), (137,139), (227,229), (419,421); depth 7, 11, 15, 20; gears kept 2/11, 3/27, 4/43, 6/75. Status: measured, four rows. "Needed depth averages 0.42*sqrt(6y)" (L60). "(17,19) needs zero gears >= 5" (L61).
- "'the first twin sits close above y' is an empirical input (corpus 12a: within 169 of y for all y <= 3163)" (L61-63). Status: measured, y <= 3163, no exceptions stated.
- "**Event-horizon theorem** (two lines, verified y = 13..79): any composite member strictly inside (y, y^2) has a prime factor <= sqrt(M) < y, so the top gear is never the root cause of an interior kill - gears STRICTLY BELOW y decide the open interior exactly." (L70-72). False positives "precisely when y^2 - 2 is prime (167, 359, 839, 1367, 1847, 2207, 3719, 5039 across the tested range)" (L74-75). "The exclusion works exactly once per window: the second gear's square lies strictly inside." (L75-76).
- "the primorial-scale unwind does NOT always yield twins - nudge home 595 of the {5,7,11,13} machine is (3569, 3571) with 3569 = 43*83." (L78-79). Status: instance.
- "**Layer law** (verified for the nine layers 13->17 .. 43->47)": the newly activated gear's entire novel workload is "1. retro-closing the old horizon square y^2 (owed iff y^2-2 prime), and 2. the slots y*c for primes c in (y, y'^2/y) - one to three explicit numbers per layer (Bertrand: y'^2/y < 4y) - each owed iff its partner member is prime." (L81-86). "Seven of nine tested layers owe nothing in-band at all; the exceptions are 221 = 13*17 (beside prime 223) and 437 = 19*23 (beside prime 439)." (L88-90). Status: verified on nine layers, 2 exceptions named.
- "Necessity law: gear q is needed iff one of its root kills pairs with a PRIME partner in the window ... Verified exact for y = 13..59" (L95-96); table L98-105 (y=13 minimal {5,7,13}, dropped 11; y=17 dropped 17; y=23 dropped 23; y=31 dropped 31; y=41 dropped 41; y=47 dropped 41; y=59 dropped 53, 59).
- "The minimal set is all gears minus the newest one or two, and droppability is transient (11 returns at y=17 when the window reaches (209,211); 41 survives dropped through y=47)." (L107-108). Status: read from the table, y = 13..59.
- 13-set downward exclusion: "{5,7} alone reproduce every twin in the window, recovering (11,13) itself, with only the conceded horizon slot (167,169) false. 11's five window kills, accounted: 11 = real twin; 55, 77 caught on the member side (by 5, by 7); 121, 143 caught on the partner side (119 = 7*17, 145 = 5*29)." (L115-118). Status: worked example.
- "The floor: gear 7 is indispensable - (47,49) and (77,79) each pair a 7-root-kill with a prime." (L124-125).
- Square gate (L129-146): "descending exclusion halts at the first q with q^2 - 2 prime, because a gear's square is its first root kill (q^2 < q*r), met before any coprime." Table L135-141 (windows 13 to 47..59, stop gears 7, 13, 19, 29, 37, 43/47). "The governing sequence is the primality of q^2 - 2 down the gear list (prime at 5, 7, 13, 19, 29, 37, 43, 47; composite at 11, 17, 23, 31, 41, 53, 59 in range). Exclusion depth = the run of consecutive composites from the top" (L143-145). Status: "Corrected by exact computation" (L130); stopper "virtually always" the square (L130).
- Coprime census laws for the 23-window (L166-170): "coprimes appear exactly one step below the top (horizon theorem in coprime language); counts fan downward like pi(y^2/q) - pi(q); in-set coprimes are the crossed teeth of the pair machines (143, 221, 437); the pseudo-twin fraction rises as q falls". Table L157-164 (gear 23: 0; 19: 1 coprime, 1 pseudo-twin; 17: 4, 3; 13: 6, 4; 11: 10, 6; 7: 17, 10; 5: 24, 18). Status: catalogued for one window.
- Territory map of the 13-set (L177-184): gear 5, 9 kills (8 PT); gear 7, 6 kills (5 PT); gear 11, 2 kills (0 PT); gear 13, 0 interior kills, square 169 at the horizon. Status: exact listing.
- Degree census of slots 2..28: "9 twins (degree 0), 10 fragile (degree 1 ...), 7 double (5 pair products + 2 crossed ...), 1 hub" (L196-199). Status: exact listing.
- "**Composite root law (verified):** every squarefree product of set gears acts unshadowed exactly once per window - at its own value - if it fits at all." (L201-202); "six pairs, six products, no more ... no triple product fits (385 > 169), so zero same-member triples" (L203-205). Status: verified in the 13-window.
- Umbrella-jumping "pinpointed all 55 twins of the 47-window, every one verified prime, with the six prime quadruplets of the range appearing automatically as width-2 umbrellas" (L216-219). Status: verified, one window.
- Scale table to y = 2003 (L227-232): twins 202, 574, 2557, 8087, 26870; max stride 35, 83, 154, 242, 252; stride/window 2.1% down to 0.04%. "All twins verified prime" (L234).
- "Full-set sieving is provably equivalent to graded inside a window (below its square a gear's bites are always shadowed; no member > y can be a bare gear)" (L246-247). Status: "provably".
- Table to y = 100003 (L249-254): max stride 365, 478, 634, 882, 1005; stride/window 8.8e-5 down to 6.0e-7. Status: measured, members to 10^10.
- "The stride itself tracks ~ 0.45-0.49 * log^3(member)/6 slots across the whole range" (L257-258). Status: measured.
- "Quadruplet share (width-2 umbrellas) holds near 1.7% throughout." (L236). Status: measured, y = 101..2003.

## Regularities whose mechanism is open

- "Needed depth averages 0.42*sqrt(6y); the kept fraction collapses toward zero." (L60). mechanism: open.
- First twin "within 169 of y for all y <= 3163" (L62-63). Called "an empirical input".
- "Seven of nine tested layers owe nothing in-band at all" (L88-89). The two exceptions are named; mechanism: open for the seven.
- "The minimal set is all gears minus the newest one or two" for y = 13..59 (L107). Tied later to runs of composite q^2-2 from the top (L143-145); why the run is one or two is given only as "the q^2-2 primes are too dense for that in this range" (L150-151).
- Square gate stops the descent before any coprime stopper "in every window from 17 up" (L149-150). Reason given: "the q^2-2 primes are too dense for that in this range" (L151); mechanism: open for that density.
- "the pseudo-twin fraction rises as q falls - gear 5's first six coprimes (35,55,65,85,95,115) all sit beside primes (37,53,67,83,97,113)" (L168-169); "gear 5 has 8 of 9 kills beside primes, gear 7 has 5 of 6" (L191). mechanism: open.
- "the three composite partners in the whole map (119, 121, 145) are precisely the mutual-coverage slots" (L191-192). Observed in the 13-window; mechanism: open.
- "Near-balance observed: 9 twins vs 10 fragile slots - the window's thin margin between real twins and pseudo-twins" (L209-210). mechanism: open.
- "Quadruplet share (width-2 umbrellas) holds near 1.7% throughout." (L236). mechanism: open.
A named shape; mechanism: open.
- Stride/window ratio "collapses from 2.1e-2 (y=101) to 6.0e-7 - five orders of magnitude across three orders of y" (L256-257). Measured; described as "Reduction A's slack, measured" (L260).

## Construction arguments

- Tree never extinct: "Adding gear q splits each node into q children ... The turn law kills exactly 2 of them ... q-2 survive" so "every node has >= q-2 >= 3 children" (L8-12).
- Sound prune: "the level-i ancestor of slot k is k mod P_i <= k, so discarding branches whose smallest representative exceeds the search bound never loses an answer within the bound" (L25-27). Complete.
- Sideways jump: "changing one level's residue moves the representative by that level's idempotent" (L32-33). This is the stated reason the tree argument stops (L33-35).
- Squares are always in-window root kills: "q^2 = 1 mod 6 always - squares of gears are always right members ... so dropping gear q falsely opens slot (q^2-1)/6 whenever q^2-2 is prime" (L44-46). Complete.
- Event horizon: "any composite member strictly inside (y, y^2) has a prime factor <= sqrt(M) < y, so the top gear is never the root cause of an interior kill" (L70-72).
- Layer law: the newly activated gear's "entire novel workload" is the old horizon square and "the slots y*c for primes c in (y, y'^2/y) ... (Bertrand: y'^2/y < 4y)"; "Everything else in the fresh band is closed by the old gears." (L82-88).
- Necessity: "gear q is needed iff one of its root kills pairs with a PRIME partner in the window" (L95-96).
- Square gate: "a gear's square is its first root kill (q^2 < q*r), met before any coprime" (L132-133).
- Coprimes one step below the top: "coprimes appear exactly one step below the top (horizon theorem in coprime language)" (L166). Complete as stated.
- Composite root law: "Same-member joint hits of a pair are qr*j with j = +-1 mod 6; j = 5 already overflows the window (5*35 = 175 > 169), so each pair scores exactly one product coincidence ... and no triple product fits (385 > 169) ... Beyond its product, a coprime's multiples carry a smaller cofactor and fall into that gear's lattice" (L202-206). Stated for the 13-window;
- Flat sieving: "below its square a gear's bites are always shadowed; no member > y can be a bare gear, so big windows sieve flat" (L246-247). Complete.
- Graded-depth bug as construction fact: extending a joint umbrella rightward "claims slots where the tower has activated a NEW gear inside the interval (a square crossing mid-umbrella)" (L239-241). Resolved by judging "every slot at its own graded depth" (L242).
---

## The owner's words

No statement is attributed to the human by name in this document. The following are quoted or reported hypotheses whose source the document does not state.

## Open leads

- "proving that closeness would be stronger than Reduction A" (L63): the closeness of the first twin above y stays an empirical input; nothing later.
- "Unification: 'q is necessary' = 'q owns a lone-killer fragile slot in the window' - the one-away census of docs/band-attribution.md and the minimal-subset question are the same object." (L108-110). Nothing later in this document uses the unification.
- "droppability is transient (... 41 survives dropped through y=47)" (L107-108). No rule for when a dropped gear returns beyond the two cases.
- "a coprime stopper is possible in principle (11's 209 = 11*19 beside prime 211) ... Coprime stoppers need a run of square-luck directly above them, and the q^2-2 primes are too dense for that in this range." (L148-151). Not tested beyond the range y <= 59.
- "The governing sequence is the primality of q^2 - 2 down the gear list" (L143). Nothing later about that sequence.
- "Near-balance observed: 9 twins vs 10 fragile slots" (L209). Observed in one window; nothing later.
- "the tower's complexity lives in the number of layers, never inside one" (L91). Nothing later in this document takes the layer count further.
- The stride/window measurements (L235-236, L256-260) are measurements of "Reduction A's slack"; the document ends there.
