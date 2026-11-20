# docs/proofs/09-record-law-and-nested-formula.md

## Objects

- `g`, `u`, `d`, `M'`: "`g` is a gear not in `M`, `u = u_g` its tooth value (`6u = g -+ 1`), `d := 2u`, teeth `{u, -u} mod g`; `M' := M + g` has period `Pg`" (L16-17).
- Phase: "a residue `r in Z_g`"; two-class set of phase `r`: "`{r, r + d} subset Z_g`" (L18-19).
- Phase-`r` sequence: "`S_r := { x in N : x mod P in O_M and x mod g not in {r, r + d} }`" (L27-29).
- `next_M(x)`, `next_G(x)`, hit `H`: "`next_M(x)` be the least element of `M` above `x`, and `next_G(x)` the least element of `M` above `x` not in `H`" (L52-55).
- Chain depth `D_g`: "the longest run of consecutive hits" (L62); "the longest run of consecutive lower openings all on the teeth of `g` in one copy" (L129-130).
- Kernel-side objects at machine 17: `lowOpen(k)`, `surv r y := lowOpen(y mod 5005) and y mod 17 not in {r, r + 6}` (L90-93); `tOf r = ((31 - r) * 5) mod 17` (L95); `openT17` "machine 17's own opening test written in the same shape" (L97-98); the walk `mg` over `[0, 5005 + 64)` (L100-103).
- Admissible gaps (for a chain): "the elements of `{d, g - d, g, g + d, ...}` at most `F(M) + 1`" (L133-134).

## Laws, each with its status

- Theorem 1 (phase reduction), (i): "`x in S_r iff x + t_r P is an opening of M'`, and `r -> t_r` is a bijection of `Z_g`; the phase `r = -u` is `M'` itself (`t = 0`)" (L31-35). (ii): "`F(M') = max over r in Z_g of max{ z - y : y < z consecutive in S_r, 0 <= y < P }`" (L37). (iii): every gap of `S_r` is a gap of `M` or "gap before + run span + gap after" (L41-44). Status: "Theorem 1 in the abstract: `AnchorChain.copy_phase`, `AnchorChain.phase_bijective` (step 1); steps 2-3 written" (L144-145). Measured: "the phase reduction reproduces the records at `{5..7} .. {5..29}` from full lower periods, at 31 and 37, and at 41 on a partial sweep (`F = 42` for `{5..29}` from 7,952,175 lower openings instead of a `6.5e9`-column period)" (L150-152). (As written: this document gives `F = 42` for `{5..29}`; file 20 L309 gives "`F({5..q}) = 5,7,11,18,25,34,43,58` at `q = 7..31`", i.e. 43 at `q = 29`, and file 21 L404 lists `F(M) - 1` as 42 there.)
- Theorem 2 (record law at machine 17, "kernel-checked at both ends"): phase maxima "`16, 16, 18, 18, 18, 16, 18, 18, 16, 15, 16, 18, 18, 16, 18, 18, 18` for `r = 0..16`, maximum `18`; and `F({5, 7, 11, 13, 17}) = 18` exactly, attained at the openings `117` and `135`" (L46-50). Status: kernel `AnchorRecord17.surv_shift`, `AnchorRecord17.openT17_iff`, `AnchorRecord17.mg0 .. mg16`, `AnchorRecord17.record_max`, `Machine17.gap_le`, `AnchorRecord17.gap18_realized`, `AnchorRecord17.F17_eq_18` (L96-107; full list L139-144).
- Theorem 3 (nested next-opening formula): if the first `k` lower openings above `x` are all hits and the next is not, "`next_G(x) = next_M^{k+1}(x)`" (L52-59). Status: kernel `AnchorChain.nextM`, `nextG`, `nextM_le_nextG`, `hop_zero`, `lt_iterate`, `M_iterate`, `iterate_le_of_hits`, `hop_iter`, `hop_one` "(all abstract in the machine)" (L145-148). Measured: "the nested formula equals the walk at every column on the full periods `{5, 7} .. {5..19}`" (L152-153).
- Chain depth values: "`D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`" (L134-135). Status: "measured per machine"; "`D_g` bounded is OPEN; by file 10 it equals `A_kill = L + 1`" (L135).
- Arithmetic used at machine 17: "`5005 = 7 (mod 17)` and `7^{-1} = 5 (mod 17)`" (L94).
- Records obtained with the law: "`58, 88, 91` at 31/37/41 on machine 29's period, `161` at 59 on machine 23's period" (L184-185); "the `L = 1` row of the phase table is `F_2` of the lower machine" (L185-186).

## Regularities whose mechanism is open

- Chain depth stays small: "`D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`" (L134-135), with "nothing in the residue arithmetic bounds its length; `D_g` is a fact about the SIZES of the lower gaps" (L132-133) and "`D_g` bounded is OPEN" (L135).
- The seventeen per-phase maxima at machine 17 take only the values 15, 16, 18 (L49); the list is given with no account of which phases reach 18.

## Construction arguments

- Every placement of the new gear is one phase of the old cycle: "`x + tP` is on a tooth of `g` iff ... `x mod g in {r, r + d}` with `r = -u - tP`. Solving for `t`: `t = (-u - r) P^{-1} =: t_r`, a bijection `r -> t_r` since `P` is a unit mod `g`" (L69-72).
- The walk must land on the `(k+1)`-th lower opening: "`next_G(x) != m_i` (because `m_i` is a hit and `next_G(x)` is not), so `next_G(x) > m_i`, hence `next_G(x) >= m_{i+1}` by minimality" (L121-124).
- The length of a run of hits cannot be bounded by residues: "such a run alternates freely between the two classes `r` and `r + d`, so nothing in the residue arithmetic bounds its length; `D_g` is a fact about the SIZES of the lower gaps" (L131-133).

## Open leads

- "`D_g` bounded is OPEN" (L135). Files 10-13 restate it as "`L` bounded" and give caps on `L`; it remains stated open there.
"The identity \"max over phases = `F(17)`\" is therefore verified at both ends (`18` and `18`) rather than derived from one to the other" (L111-112).
- Theorem 1 "steps 2-3 written" (L145): no kernel statement of (ii) and (iii) in the abstract.
- Phase reduction checked "at 41 on a partial sweep" (L151).
