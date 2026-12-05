import Mathlib
import GearColumnRun

/-!
# Least period of the three-tooth machine, and the stretch law
(clean room nodes R.1.3 and R.3, 2026-11-21)

* `least_period`: for a finite set `S` of prime rows, `d` is a period of the open set exactly
  when `∏ S ∣ d`. So the least period is `∏ S` (with rows 2, 3 and the gears to `Q`: `Q#`).
* `stretch_law` (law C6): for a row `h ≥ 7` with next prime `h'`, a position `p` with
  `h² ≤ 6p + 1 < h'²` that row `h` strikes and no row below `h` strikes has
  `6p - 1 = h m` or `6p + 1 = h m` with `m` prime, `h < m`, `h m < h'²`.
* `square_not_new`: if `6p + 1 = h²` then row 2 strikes `p`.
-/

namespace GearColumnRun

open GearColumnThree

/-! ## Least period -/

theorem exists_unstruck (h : ℕ) (hp : h.Prime) : ∃ a : ℕ, a < h ∧ ¬ Struck h a := by
  rcases (show h = 2 ∨ h = 3 ∨ 5 ≤ h by
      have := hp.two_le
      by_contra H
      push Not at H
      obtain ⟨H1, H2, H3⟩ := H
      interval_cases h <;> revert hp H1 H2 <;> norm_num) with rfl | rfl | h5
  · exact ⟨1, by norm_num, by decide⟩
  · exact ⟨1, by norm_num, by decide⟩
  · have : Fact h.Prime := ⟨hp⟩
    have hc := count_one_row h h5
    have hpos : 0 < ((Finset.range h).filter (fun p : ℕ => ¬ Struck h p)).card := by omega
    obtain ⟨a, ha⟩ := Finset.card_pos.mp hpos
    simp only [Finset.mem_filter, Finset.mem_range] at ha
    exact ⟨a, ha.1, ha.2⟩

theorem exists_open (S : Finset ℕ) (hS : ∀ h ∈ S, h.Prime) : ∃ r : ℕ, Open S r := by
  induction S using Finset.induction_on with
  | empty => exact ⟨0, fun h hh => absurd hh (Finset.notMem_empty h)⟩
  | @insert a S haS ih =>
    have ha := hS a (Finset.mem_insert_self a S)
    have hS' : ∀ h ∈ S, h.Prime := fun h hh => hS h (Finset.mem_insert_of_mem hh)
    obtain ⟨r, hr⟩ := ih hS'
    obtain ⟨a0, ha0, hna0⟩ := exists_unstruck a ha
    have hco : Nat.Coprime a (∏ h ∈ S, h) := by
      apply Nat.Coprime.prod_right
      intro h hh
      exact (Nat.coprime_primes ha (hS' h hh)).mpr (fun H => haS (H ▸ hh))
    let k := Nat.chineseRemainder hco a0 r
    have hk1 : k.1 % a = a0 := by
      have := k.2.1; unfold Nat.ModEq at this; rw [this, Nat.mod_eq_of_lt ha0]
    have hk2 : k.1 % (∏ h ∈ S, h) = r % (∏ h ∈ S, h) := k.2.2
    refine ⟨k.1, ?_⟩
    intro h hh
    rcases Finset.mem_insert.mp hh with rfl | hh
    · rw [struck_mod (dvd_refl h), hk1]; exact hna0
    · have hd := Finset.dvd_prod_of_mem (f := fun i : ℕ => i) hh
      rw [struck_mod hd, hk2, ← struck_mod hd]
      exact hr h hh

theorem struck_of_zmod_zero {h : ℕ} {x : ℤ} (hx : (x : ZMod h) = 0) : Struck h x := by
  rw [struck_zmod, hx]; ring

theorem exists_shift (h : ℕ) (hp : h.Prime) (d : ℤ) (hd : ¬ (h : ℤ) ∣ d) :
    ∃ a : ℕ, ¬ Struck h a ∧ Struck h (a + d) := by
  have : Fact h.Prime := ⟨hp⟩
  by_contra H
  push Not at H
  -- the unstruck set is closed under `+ d`, on all integers
  have hcl : ∀ x : ℤ, ¬ Struck h x → ¬ Struck h (x + d) := by
    intro x hx
    have hh0 : (0 : ℤ) < h := by exact_mod_cast hp.pos
    set a : ℕ := (x % h).toNat with ha
    have hxa : x = (a : ℤ) + h * (x / h) := by
      rw [ha, Int.toNat_of_nonneg (Int.emod_nonneg x (ne_of_gt hh0))]
      have := Int.emod_add_ediv_mul x h
      linarith
    have hm : (h : ℤ) ∣ h * (x / h) := dvd_mul_right _ _
    have hsa : ¬ Struck h a := by rw [hxa, struck_add_dvd hm] at hx; exact hx
    have := H a hsa
    rw [hxa, show (a : ℤ) + h * (x / h) + d = (a + d) + h * (x / h) by ring,
      struck_add_dvd hm]
    exact this
  obtain ⟨a0, -, hna0⟩ := exists_unstruck h hp
  have hall : ∀ k : ℕ, ¬ Struck h ((a0 : ℤ) + k * d) := by
    intro k
    induction k with
    | zero => simpa using hna0
    | succ n ih =>
      have := hcl _ ih
      rwa [show (a0 : ℤ) + n * d + d = a0 + ((n + 1 : ℕ) : ℤ) * d by push_cast; ring] at this
  have hd0 : (d : ZMod h) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]; exact hd
  set y : ZMod h := -(a0 : ZMod h) * (d : ZMod h)⁻¹
  apply hall y.val
  apply struck_of_zmod_zero
  push_cast
  rw [ZMod.natCast_zmod_val, mul_assoc, inv_mul_cancel₀ hd0]
  ring

/-- Every row of `S` divides a period of the open set of `S`. -/
theorem row_dvd_period (S : Finset ℕ) (hS : ∀ h ∈ S, h.Prime) (d : ℤ)
    (hper : ∀ p : ℤ, Open S (p + d) ↔ Open S p) : ∀ h ∈ S, (h : ℤ) ∣ d := by
  intro h hh
  by_contra hd
  have hp := hS h hh
  obtain ⟨a, hna, hsa⟩ := exists_shift h hp d hd
  have hR : ∀ j ∈ S.erase h, j.Prime := fun j hj => hS j (Finset.mem_of_mem_erase hj)
  obtain ⟨r, hr⟩ := exists_open (S.erase h) hR
  have hco : Nat.Coprime h (∏ j ∈ S.erase h, j) := by
    apply Nat.Coprime.prod_right
    intro j hj
    exact (Nat.coprime_primes hp (hR j hj)).mpr (fun H => (Finset.ne_of_mem_erase hj) H.symm)
  let k := Nat.chineseRemainder hco a r
  have hk1 : k.1 % h = a % h := k.2.1
  have hk2 : k.1 % (∏ j ∈ S.erase h, j) = r % (∏ j ∈ S.erase h, j) := k.2.2
  have hopen : Open S (k.1 : ℤ) := by
    intro j hj
    by_cases hjh : j = h
    · subst hjh
      rw [struck_mod (dvd_refl j), hk1, ← struck_mod (dvd_refl j)]
      exact hna
    · have hjR : j ∈ S.erase h := Finset.mem_erase.mpr ⟨hjh, hj⟩
      have hd' := Finset.dvd_prod_of_mem (f := fun i : ℕ => i) hjR
      rw [struck_mod hd', hk2, ← struck_mod hd']
      exact hr j hjR
  have hopen' := (hper (k.1 : ℤ)).mpr hopen
  apply hopen' h hh
  have hdiv : (h : ℤ) ∣ (k.1 : ℤ) - a := by
    have : a ≡ k.1 [MOD h] := hk1.symm
    exact Nat.modEq_iff_dvd.mp this
  rw [show (k.1 : ℤ) + d = (a + d) + ((k.1 : ℤ) - a) by ring, struck_add_dvd hdiv]
  exact hsa

/-- The least period: `d` is a period of the open set of the rows `S` exactly when
`∏ S ∣ d`. -/
theorem least_period (S : Finset ℕ) (hS : ∀ h ∈ S, h.Prime) (d : ℤ) :
    (∀ p : ℤ, Open S (p + d) ↔ Open S p) ↔ ((∏ h ∈ S, h : ℕ) : ℤ) ∣ d := by
  constructor
  · intro hper
    have hrow := row_dvd_period S hS d hper
    rw [Int.natCast_dvd]
    apply Finset.prod_primes_dvd
    · intro h hh; exact (hS h hh).prime
    · intro h hh; exact Int.natCast_dvd.mp (hrow h hh)
  · intro hdv p
    unfold Open
    refine forall₂_congr fun h hh => ?_
    have : (h : ℤ) ∣ d :=
      dvd_trans (Int.natCast_dvd_natCast.mpr (Finset.dvd_prod_of_mem (f := fun i : ℕ => i) hh)) hdv
    rw [struck_add_dvd this]

/-! ## The stretch law (law C6) -/

/-- The square `h²` is never a new strike: `6p + 1 = h²` forces row 2 to strike `p`. -/
theorem square_not_new {h p : ℕ} (hp : h.Prime) (h5 : 5 ≤ h) (hsq : 6 * p + 1 = h * h) :
    2 ∣ p := by
  have hodd : h % 2 = 1 := by
    by_contra H
    rcases hp.eq_one_or_self_of_dvd 2 (Nat.dvd_of_mod_eq_zero (by omega)) with H' | H' <;> omega
  obtain ⟨a, rfl⟩ : ∃ a, h = 2 * a + 1 := ⟨h / 2, by omega⟩
  obtain ⟨b, hb⟩ := Nat.even_mul_succ_self a
  have : 6 * p = 4 * (a * (a + 1)) := by nlinarith
  omega

theorem sq_mod_six {h : ℕ} (hp : h.Prime) (h5 : 5 ≤ h) : h * h % 6 = 1 := by
  have h2 : h % 2 = 1 := by
    by_contra H
    rcases hp.eq_one_or_self_of_dvd 2 (Nat.dvd_of_mod_eq_zero (by omega)) with H' | H' <;> omega
  have h3 : h % 3 ≠ 0 := by
    intro H
    rcases hp.eq_one_or_self_of_dvd 3 (Nat.dvd_of_mod_eq_zero H) with H' | H' <;> omega
  have : h % 6 = 1 ∨ h % 6 = 5 := by omega
  rw [Nat.mul_mod]
  rcases this with H | H <;> rw [H]

/-- Law C6, the stretch law. -/
theorem stretch_law {h h' p : ℕ} (hp : h.Prime) (h7 : 7 ≤ h) (hlt : h < h')
    (hnext : ∀ r, r.Prime → h < r → h' ≤ r)
    (hlo : h * h ≤ 6 * p + 1) (hhi : 6 * p + 1 < h' * h')
    (hstr : h ∣ p * (6 * p - 1) * (6 * p + 1))
    (hnew : ∀ k, k.Prime → k < h → ¬ k ∣ p * (6 * p - 1) * (6 * p + 1)) :
    ∃ m, m.Prime ∧ h < m ∧ h * m < h' * h' ∧ (6 * p - 1 = h * m ∨ 6 * p + 1 = h * m) := by
  -- Bertrand: h' ≤ 2h
  obtain ⟨r, hr, hr1, hr2⟩ := Nat.exists_prime_lt_and_le_two_mul h (by omega)
  have hb : h' ≤ 2 * h := le_trans (hnext r hr hr1) hr2
  have hcube : h' * h' ≤ h * (h * h) := by nlinarith
  have hp1 : 1 ≤ p := by nlinarith
  -- every prime factor of a factor of the product is at least h
  have hge : ∀ x k, x ∣ p * (6 * p - 1) * (6 * p + 1) → k.Prime → k ∣ x → h ≤ k := by
    intro x k hx hk hkx
    by_contra H
    push Not at H
    exact hnew k hk H (dvd_trans hkx hx)
  -- the cofactor of a member divisible by h
  have cof : ∀ N, N ∣ p * (6 * p - 1) * (6 * p + 1) → N ≤ 6 * p + 1 → h * h ≤ N →
      ∀ m, N = h * m → (m.Prime ∧ h ≤ m) := by
    intro N hN hNle hNge m hm
    have hm1 : 2 ≤ m := by
      by_contra H; push Not at H
      interval_cases m <;> nlinarith
    have hq := Nat.minFac_prime (show m ≠ 1 by omega)
    have hqm : Nat.minFac m ∣ m := Nat.minFac_dvd m
    have hqh : h ≤ Nat.minFac m := hge N _ hN hq (hm ▸ Dvd.dvd.mul_left hqm h)
    by_cases hmp : m.Prime
    · exact ⟨hmp, le_trans hqh (Nat.minFac_le (by omega))⟩
    · exfalso
      have hsq : Nat.minFac m ^ 2 ≤ m := Nat.minFac_sq_le_self (by omega) hmp
      have : h * h ≤ m := by nlinarith
      have : h * (h * h) ≤ N := by rw [hm]; exact Nat.mul_le_mul_left h this
      omega
  rcases (Nat.Prime.dvd_mul hp).mp hstr with hd | hd
  · rcases (Nat.Prime.dvd_mul hp).mp hd with hd | hd
    · -- tooth 0: h ∣ p
      exfalso
      obtain ⟨t, rfl⟩ := hd
      rcases Nat.lt_or_ge t 2 with ht | ht
      · interval_cases t
        · omega
        · nlinarith
      · have hq := Nat.minFac_prime (show t ≠ 1 by omega)
        have hqh : h ≤ Nat.minFac t := hge (h * t) _
          (Dvd.dvd.mul_right (Dvd.dvd.mul_right (dvd_refl _) _) _) hq
          (Dvd.dvd.mul_left (Nat.minFac_dvd t) h)
        have : h ≤ t := le_trans hqh (Nat.minFac_le (by omega))
        nlinarith
    · -- 6p - 1 = h m
      obtain ⟨m, hm⟩ := hd
      have hN : 6 * p - 1 ∣ p * (6 * p - 1) * (6 * p + 1) :=
        Dvd.dvd.mul_right (Dvd.dvd.mul_left (dvd_refl _) _) _
      have hge2 : h * h ≤ 6 * p - 1 := by
        rcases Nat.lt_or_ge (6 * p - 1) (h * h) with H | H
        · exfalso
          have hmlt : m < h := by
            by_contra H'; push Not at H'
            have := Nat.mul_le_mul_left h H'
            omega
          have hm1 : 1 ≤ m := by
            rcases Nat.eq_zero_or_pos m with H0 | H0
            · rw [H0, mul_zero] at hm; omega
            · exact H0
          rcases Nat.lt_or_ge m 2 with H2 | H2
          · have : m = 1 := by omega
            subst this
            rw [mul_one] at hm
            have : 6 * p + 1 = h + 2 := by omega
            nlinarith
          · have hq := Nat.minFac_prime (show m ≠ 1 by omega)
            have := hge _ _ hN hq (hm ▸ Dvd.dvd.mul_left (Nat.minFac_dvd m) h)
            have := Nat.minFac_le (show 0 < m by omega)
            omega
        · exact H
      obtain ⟨hmp, hmh⟩ := cof _ hN (by omega) hge2 m hm
      have hne : m ≠ h := by
        intro H; subst H
        have := sq_mod_six hp (by omega)
        omega
      exact ⟨m, hmp, lt_of_le_of_ne hmh (Ne.symm hne), by omega, Or.inl hm⟩
  · -- 6p + 1 = h m
    obtain ⟨m, hm⟩ := hd
    have hN : 6 * p + 1 ∣ p * (6 * p - 1) * (6 * p + 1) := Dvd.dvd.mul_left (dvd_refl _) _
    obtain ⟨hmp, hmh⟩ := cof _ hN le_rfl hlo m hm
    have hne : m ≠ h := by
      intro H; subst H
      have h2 := square_not_new hp (by omega) hm
      exact hnew 2 Nat.prime_two (by omega)
        (Dvd.dvd.mul_right (Dvd.dvd.mul_right h2 _) _)
    exact ⟨m, hmp, lt_of_le_of_ne hmh (Ne.symm hne), by omega, Or.inr hm⟩

/-- Law C7, the map between scales: in the stretch of row `h ≥ 7`, `p` is an open gear column
exactly when no row below `h` strikes `p` and `p` is not one of the located positions
`6p ∓ 1 = h m` (`m` prime, `h < m`, `h m < h'²`). -/
theorem stretch_map {h h' p : ℕ} (hp : h.Prime) (h7 : 7 ≤ h) (hlt : h < h')
    (hnext : ∀ r, r.Prime → h < r → h' ≤ r)
    (hlo : h * h ≤ 6 * p + 1) (hhi : 6 * p + 1 < h' * h') :
    (p.Prime ∧ (6 * p - 1).Prime ∧ (6 * p + 1).Prime) ↔
      ((∀ k, k.Prime → k < h → ¬ k ∣ p * (6 * p - 1) * (6 * p + 1)) ∧
        ¬ ∃ m, m.Prime ∧ h < m ∧ h * m < h' * h' ∧ (6 * p - 1 = h * m ∨ 6 * p + 1 = h * m)) := by
  have hp7 : 7 ≤ p := by nlinarith
  have hph : h < p := by nlinarith
  constructor
  · rintro ⟨a, b, c⟩
    refine ⟨fun k hk hkh hd => ?_, ?_⟩
    · have := (window_law p hp7).mp ⟨a, b, c⟩ k hk (by nlinarith)
      exact this hd
    · rintro ⟨m, hm, hhm, -, H | H⟩
      · exact Nat.not_prime_mul (by omega) (by have := hm.two_le; omega) (H ▸ b)
      · exact Nat.not_prime_mul (by omega) (by have := hm.two_le; omega) (H ▸ c)
  · rintro ⟨hbelow, hN⟩
    apply (window_law p hp7).mpr
    intro k hk hsq hd
    rcases lt_trichotomy k h with hkh | rfl | hkh
    · exact hbelow k hk hkh hd
    · exact hN (stretch_law hp h7 hlt hnext hlo hhi hd hbelow)
    · have : k < h' := by nlinarith
      have := hnext k hk hkh
      omega

end GearColumnRun
