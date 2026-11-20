# docs/band-attribution.md

## Objects

- Bands: "Bands are `B_h = (p_h^2, p_{h+1}^2]` over consecutive primes" (L4).
- Candidate pair and its band: "a candidate pair `(6k-1, 6k+1)` lives in the band containing its midpoint" (L4-5).
- Root gear of a composite member: "each composite member is attributed to its root gear `q = lpf(m)` (unique by law L2), and `q` to the band containing it" (L5-6).
- Fresh blocks: "in any band, gear `q`'s fresh blocks sit at `q*r` with `r` running over the *primes* in `band/q`" (L7-8).
- Fresh semiprimes / fresh-kill census: "fresh semiprimes `q*r` with `r` prime; the rest decompose recursively. The fresh-kill census pairs gear bands with cofactor bands far above them" (L34-36).
- One-away dead pair and lone killer: "'one-away' - exactly one composite member" (L37-38); "The lone killer's band distribution" (L38).
- Tower-half: "the band containing `sqrt` of band `h`'s numbers" (L24).

## Laws, each with its status

- Root gear uniqueness: "its root gear `q = lpf(m)` (unique by law L2)" (L5-6). Status: cited as law L2.
- Lower-triangular cutoff: "deaths in band `h` draw root gears only from bands up to the tower-half ... a hard lower-triangular cutoff, exact by law L3" (L23-25). Status: cited as exact by law L3.
- Per-band ledger: "every band contributes, matching the exact `2/q` ledger per band" (L31); "The counts are consistent with (and implied by) the exact `E_q = 0` ledger" (L47-48). Status: called exact; no kernel name given here.
- Measured, to midpoint 6e6: "Gears `{5,7}` account for 39.60% of all 1,587,153 member-kills; `{11..23}` for 24.57%; band `<=7^2` (gears 29..47) for 9.41%" (L29-30).
- Measured, to 6e6: "50.5% of composite members are fresh semiprimes `q*r` with `r` prime" (L33-34).
- Measured, to 6e6: "Of 962,085 dead pairs, 337,017 were 'one-away'"; lone killer's band distribution "`{5,7}` 45.9%, `{11..23}` 23.2%, then a fat tail with ~15% from bands `<=11^2` upward" (L37-39).
- Measured, to 6e6: "from band `<=13^2` on, the lone-killing member is a semiprime in essentially every case (from `<=19^2` on: every case without exception)" (L39-40). Exception count from <=19^2 on: 0; from <=13^2 on: "essentially every case" (no number given).
- Matrix rows (L14-21), e.g. band <=53^2: cand 100, twin 13, dead 87, root-gear bands 63 / 37 / 19 / 1. Status: computed by `research/band_attribution.py`.

## Regularities whose mechanism is open

- Lone killers in high bands are semiprimes without exception from band <=19^2 on (L39-40). The document names it ("high-band killers act *exclusively* through fresh semiprime re-entry - the 'coprime blocking' mechanism", L41-42) but gives no derivation of why the exception count is zero.
- "the shares decay slowly - every band contributes ... No band is negligible" (L31-32). Tied to "the exact `2/q` ledger per band" by the word "matching"; no further mechanism.

## Construction arguments

- Feedback argument: "in any band, gear `q`'s fresh blocks sit at `q*r` with `r` running over the *primes* in `band/q`, so the machine's blockers in each band are its own output from lower bands, re-entered as structure (the concrete form of the feedback loop of `twin-prime-program.md` section 17d)" (L7-9).
- Cutoff argument: "deaths in band `h` draw root gears only from bands up to the tower-half (the band containing `sqrt` of band `h`'s numbers) - a hard lower-triangular cutoff, exact by law L3" (L23-25). Stated as complete; not continued.
- Locational argument: "volume pressure on twin candidates comes from the small gears, whose lattices any window sees in full; the *deciding* pressure at the margin comes from semiprime re-entry of primes from far-away bands, which is precisely the bounded-depth-invisible mechanism" (L48-51).

## Open leads

- "Any by-construction argument for the persistence of twins must therefore control the placement of the products `q*r` against the 1,5 slots - a bilinear statement about pairs of machine outputs, not a per-gear statement." (L51-53). Nothing later in this document picks it up.
- "the fragile, invisible-from-below cases of section 23b" (L42-43): pointer to twin-prime-program.md section 23b; nothing further here.
- "(shown to band <=53^2; full matrix from the script)" (L11): the remaining rows up to band 168 are not in the document.
