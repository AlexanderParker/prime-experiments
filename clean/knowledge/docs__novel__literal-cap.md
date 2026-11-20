# docs/novel/literal-cap.md

## Objects

1. **Slot** - L13: "Slot k = the pair (6k-1, 6k+1)."
2. **Gear and teeth** - L13-15: "Gear (prime) q >= 5 blocks slot k iff k = +-u' (mod q) with u' = round(q/6) (equivalently k = +-(6^{-1}) mod q) - the gear's two \"teeth\"."
3. **Machine M_y** - L15: "The machine M_y runs gears 5..y".
4. **Corridor mod 35 / exposed set E** - L15-17: "the 15-element exposed set E = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33} of residues mod 35 left twin-eligible by gears 5 and 7 (15 = (5-2)(7-2))."
5. **Literal link** - L17-18: "a literal link connects two kills of gear q' at spacing s = 2u or q'-s (mod q') - opposite teeth - with the letters alternating".
6. **Literal chain** - L18-20: "a maximal run of such links all of whose members lie in E mod 35 (they must: every opening is exposed)." Plain form L6-8: "a run of consecutive kills built purely from the gear's own two teeth - each step of the run moves by the exact tooth spacing, with no padding."
7. **Tooth walk** - L24-26: "wpos t s r ph i = (r + ((i + ph) / 2) * t + (if (i + ph) % 2 = 1 then s else 0)) % 35 with t = q' mod 35, s = sOf(q' mod 210) = (2u) mod 35, base residue r, phase ph in {0,1}."
8. **capC(c), the per-class cap** - L65-67.
9. **Padded link / padded run** - L54 and L91: "a padded link (a gap >= q' in M)"; "Padded runs (spacing 0 mod q', cost >= q' in M)".

## Laws, each with its status

1. **`no_run_seven`** - L27-28, L73-75: "for every c < 210 with gcd(c, 210) = 1, every r < 35 and both phases, the walk has NO run of 7 consecutive members inside E". Kernel ("Kernel `decide`; no `native_decide` anywhere in the ledger"), proofs/LiteralCap.lean.
2. **`literal_chain_le_six`** - L28-30, L78: "any literal chain of walk members that are all Exposed has length L <= 6 ..., with NO upper bound on q'." Kernel.
3. **`cap_six_classes_sharp`** - L30-31, L79: "the classes admitting a 6-run are exactly {37, 53, 83, 127, 157, 173} mod 210". Kernel.
4. **`s_eq` (class reduction)** - L76-77: "`(2 * u) % 35 = sOf (q % 210)` under `6*u + 1 = q or 6*u = q + 1`, so the walk data depends on q' mod 210 only." Kernel.
5. **Full cap spectrum** - L35-36: "cap 2 3 4 6 / #cls 24 4 14 6". Kernel since round 20 (L63-69): "`LiteralCapTable.cap_table_maximal` / `cap_table_realized` ... `literal_chain_le_capC` ... `cap_two/three/four/six_classes`, `no_cap_five`, `cap_spectrum_counts` pin the census {2:24, 3:4, 4:14, 6:6} as kernel theorems - standard three axioms".
6. **Script confirmation** - L70: "against every prime q' <= 5000, 0 mismatches".
8. **Fuel census against caps** - L52-54: "measured k_max 2, 2, 3, 2, 4 against caps 2, 2, 4, 3, 4 - saturated at gears 17, 19, 31"; "forbids literal k = 5 at q' = 31".
9. **Part (B)** - L98-99: "literal span <= 5 letters, span < (10/3) q' - is fully kernel-checked and universal".
10. **Fuel bound** - L101: "k_max <= cap(q' mod 210)".
11. **Polignac generalisation** - L103-104: "the same statement over every even gap d is the Polignac cap (docs/novel/polignac-cap.md), ceiling 12."
12. **Build facts** - L72: "`proofs/LiteralCap.lean` (round 13, 998 jobs, zero sorries)"; axiom footprint L80-82.

## Regularities whose mechanism is open

1. L8-11 and L35-36: the cap takes only the values 2, 3, 4, 6 over the 48 classes (24 / 4 / 14 / 6), and never 5 (`no_cap_five`, L67). Established by finite kernel computation; no structural reason is written.
2. L30-31: the ceiling is attained at "exactly {37, 53, 83, 127, 157, 173} mod 210". reason: open for these six classes.
3. L45-49: generic (t, s) walks reach runs of 8, 10 and 140, the coupled ones stop at 6 - "The restriction to invertible classes mod 210 - i.e. the arithmetic linking t and s through u' = round(q'/6) - does real work." What that work is, is not derived; the document rests on the 48 x 35 x 2 x 7 check (L40-41).
4. L52-54: measured k_max equals the cap at gears 17, 19, 31 and is below it at the other two listed gears (3 against 4, 2 against 3). No account of which gears saturate.

## Construction arguments

1. L19-20: chain members "must" lie in E: "every opening is exposed."
2. L76-77 with L40-41: the walk data "depends on q' mod 210 only", so "one finite computation (48 classes x 35 bases x 2 phases x 7 steps) settles the behaviour of every prime gear forever."
3. L47-49: "The restriction to invertible classes mod 210 - i.e. the arithmetic linking t and s through u' = round(q'/6) - does real work. So the cap is a property of the coupled arithmetic of q', not of the exposed set alone."
4. L53-54: the cap "forces any longer killed run to buy a padded link (a gap >= q' in M)."
5. L98-100: with (B) universal, "(D) inherits a finite, pinned word list per step (<= 6 words, from q' mod 210 alone)."
6. Where it stops - L90-92: "the cap covers LITERAL chains only. Padded runs (spacing 0 mod q', cost >= q' in M) escape it; their count is bounded only by budget arithmetic + the onset gate."
---

## The owner's words

None. (L86 quotes the statement's provenance, "constructor R20 (\"Literal chains have at most 6 members, for every gear, forever\")" - a lane, not the human.)

## Open leads

1. L120-121: "The word-list enumeration as a function of q' mod 210 (part (A)) is computed but not yet kernel-checked - the named open formalisation target 1 in the formalist ledger." (L115 in the same section writes "(A)/(B) closed".)
2. L99-100 and L115: "the sole open part (D) inherits a finite, pinned word list per step (<= 6 words, from q' mod 210 alone)".
3. L91-92: padded runs - "their count is bounded only by budget arithmetic + the onset gate."
5. L108-110: "Relevant to anyone modelling Eratosthenes-sieve merge dynamics (Holt-Rudd style cycle-of-gaps recursions) since it caps a natural class of long-range events in the recursion."
