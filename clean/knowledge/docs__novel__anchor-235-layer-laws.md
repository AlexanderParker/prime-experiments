# docs/novel/anchor-235-layer-laws.md

## Objects

- Lower machine and new gear (14-16): "The new gear `g` sits on top of the lower machine `M = {5..g-}` and can only delete lower openings that land on its two teeth."
- Tooth and step (26-27): "tooth `u = 6^{-1} mod g`, `d = 2u mod g` (`d_g` in the anchor doc; `s` / `2u'` in the twin-route documents)".
- Hit (27-28): "A slot `x` is a HIT of `g` iff `x = +-u mod g`".
- Two-class set at phase r (28-29): "`{r, r + d} mod g`, and the teeth ARE the two-class set at phase `-u` (`AnchorChain.teeth_eq_phase`)".
- Admissible gap classes (34-35): "the gap sizes that can carry a second hit are the classes `{d_g, g - d_g, g, g + d_g, 2g - d_g, ...}` cut at `F_M + 1`".
- Chain depth `D_g` (52-53): "longest run of consecutive lower openings with residues in one set {r, r + d_g}".
- `F_bc` (57-60): "the anchor doc's BLOCKED-COUNT record (`F_bc = 17` at machine 17) and `F_bc + 1` is the merged gap = the corpus max-gap record `F(M+g)`".
- `A_kill(M -> g)` and `L(M)` (22-24, 68-69): "the longest run of consecutive lower openings a single phase can delete is exactly the project's kill arity"; "`L` the longest realised legal word".
- Nested formula (71-76): "the enlarged machine's next opening after `x` is `nextM` iterated once past the run of hits, `nextG x = nextM^[k+1] x` when the first `k` lower openings after `x` are hits and the `(k+1)`-st is not."
- Two-class threshold (156): "`s_min(g) = min(d_g, g - d_g)`".

## Laws, each with its status

- (L1) T3 half (36-38): "a run in a two-class set never steps the same way twice". Status: kernel, `no_two_up`, `no_two_down`.
- (L1) admissible-gap list and its realisation (103): "**SCRIPT-VERIFIED**, full periods `{5..23}`, 'holds without exception'".
- (L2) neighbour-of-hit (40-43; 104): "for every `g >= 5`, if `x` is a hit then `x + 1` is not". Status: "**KERNEL-CHECKED** for every `g >= 5` from `6u = 1` alone", `AnchorChain.neighbour_of_hit`.
- (L3) copies realise every phase once (45-49; 105): "**KERNEL-CHECKED**, machine-free", `AnchorChain.copy_phase`, `phase_bijective`.
- (L3) record law at machine 17 (60-63; 106): "phase table 16 16 18 18 18 16 18 18 16 15 16 18 18 16 18 18 18, max 18". Status: "**KERNEL-CHECKED** at both ends (phase table by `decide +kernel` per phase; corpus record by `Machine17.gap_le` + witness `(117, 135)`); NOT derived one from the other (no correctness proof of the walk against `Machine17.nextOp`)".
- (L3) record ladder (107): "`F_bc = 4, 6, 10, 17, 24, 33, 42` (blocked count; corpus max-gap `5, 7, 11, 18, 25, 34, 43`) at `{5..7}`..`{5..29}`; corpus `58, 88, 91` at 31/37/41". Status: "**SCRIPT-VERIFIED, exact** (corpus values reproduced; the 31/37 rows over FULL lower periods, the 41 row a deliberate 36.9% sweep whose two answers are exact because the sample gives the lower half and C14's COV-SAT `F(41) = 91` the upper)".
- Nested formula recursion (108): "**KERNEL-CHECKED**, abstract in the machine", `AnchorChain.hop_zero`, `hop_iter`, `hop_one`.
- Nested formula equals the walk at every slot (109): "**SCRIPT-VERIFIED** on full periods `{5,7}` .. `{5..19}`".
- (L4) `D_g = A_kill(M -> g)` (65-69; 110): "**SCRIPT-VERIFIED**, 7 for 7 (`D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`), identity by argument, open in the kernel"; "With Constructor's R89, `D_g = A_kill = L(M) + 1`" (68).
- Size of the reduction (88-91): "`F = 42` for `{5..29}` from 7,952,175 lower openings instead of a 6.5e9-slot period (819x smaller)".
- Two-class copy count (155): "each lower generator is removed in exactly one copy; two-class: exactly two (harvester `hr_twoclass_r30.py` A)"; two-class threshold "`s_min(g) = min(d_g, g - d_g)`, sharp (harvester follow-on, round 30)" (156).

## Regularities whose mechanism is open

- 106: the machine-17 phase table "16 16 18 18 18 16 18 18 16 15 16 18 18 16 18 18 18" (the maximum 18 at ten of the seventeen phases). mechanism: open for the pattern.
- 110: `D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`.
- 133-134: "`L(47) = 4` is the current maximum and the row `1,1,1,2,1,3,3,2,2,2,4,3` (m11..m53) is non-monotone."

## Construction arguments

- 14-17: "The new gear `g` sits on top of the lower machine `M = {5..g-}` and can only delete lower openings that land on its two teeth. Four facts decide everything the new gear does, and they are about RESIDUES MOD `g` of the lower openings, not about the slots".
- 31-35: chain law: "two consecutive lower openings `x < y` are both deleted by `g` (at some phase) iff `y - x = 0` or `+-d_g mod g`".
- 36-38: "three slots in one two-class set cannot be reached by two `+d` steps or two `-d` steps unless `2d = 0` - a run in a two-class set never steps the same way twice."
- 40-43: "if `x` is a hit then `x + 1` is not, because `d = 2u = 3^{-1}` and `3^{-1} = +-1 mod g` would force `g | 2` or `g | 4`. This is what licenses the nested formula's `x + 1` restart after a hit."
- 46-55: "when `P_M` is a unit mod `g` the map `j -> -u - j P_M` is a bijection of `Z_g`, so the `g` copies realise every deletion phase exactly once. Therefore, on ONE lower period ... `F_bc(M+g) + 1` = max over such runs (all phases r) of (gap before) + (run span) + (gap after)".
- 65-68: "both count co-deletable runs of consecutive `M`-openings, and C10's word legality ('prefix-sum range `<= 1`') is exactly 'all in one two-class set'."
- 117-122: "the whole per-layer behaviour of the machine is decided by residues of the lower gaps mod `g` (L1), so a layer is a finite formula of depth `D_g` (9f), and the record of the next machine is a one-lower-period scan (L3) ... whatever bounds one bounds the other."

## The owner's words

No sentence is quoted from the owner. Line 3-4: "Register entry written by the harvester, round 30, on the manager's instruction, for results established by the manager's anchor-235 line".

## Open leads

- 111 and 133-135: "Is `D_g` (= `A_kill` = `L(M) + 1`) bounded? Open ... Half of the derivation target (`agents-shared.md` STATE OF THE DERIVATION, round 29)."
- 106 and 136-138: "Whether the phase-reduction record law can be derived in the kernel from the walk (a correctness proof of `chain_depth.py`'s walk against `Machine17.nextOp`), which would make (L3) a single kernel theorem at 17 rather than two verified ends."
- 110: (L4) "identity by argument, open in the kernel".
- 107: the machine-41 row is "a deliberate 36.9% sweep".
- 125-127: the one-class analogue "is implicit in Holt-Rudd's recursion but, as far as searched, never used as a computation of Jacobsthal's function."
- 160: Hagedorn 2009 "NOT OBTAINED (HTTP 403 twice)".
