import LineSK1Machine

/-!
# Line S, K22: N(L) is even

Two teeth, rows `ps` (every `p ≥ 5`), `P = ∏ ps`.  The column `n` is struck when some row divides `6n - 1`
or `6n + 1` (`stc`).  `N(L)` (`Nwin twinRow ps (Ico 0 L)`) counts the starts `s < P` with the columns
`s .. s + L - 1` all struck.

The mirror `n ↦ -n` carries a struck column to a struck column (`6(-n) ∓ 1 = -(6n ± 1)`), and the period
`P` carries the start `s` to `σ(s) = (1 - L - s) mod P`, the start of the mirrored window.  `σ` is an
involution of the struck starts.  A fixed start has `2s + L - 1 = P q`; its window holds the column `y` with
`2y = 2s + L - 1` (L odd) or `2y + 1 = 2s + L - 1` (L even), and a row `p | P` on `6y ± 1` would divide
`±1`, `-2` or `-4`.  So `σ` has no fixed point and `N(L)` is even for every `L ≥ 1`.

* `even_card_of_invol`: a finite set closed under an involution with no fixed point has even size.
* `Xs_twin_zero_iff`: the machine's count in the column coordinate (with `opn_twin_iff` of K1).
* `stc_neg`, `stc_add`: the mirror and the period.
* `Nwin_twin_even`: `N(L)` even, `L ≥ 1`; rows `p ≥ 5`, no primality and no coprimality used.
* `Nwin_le_one`: `N(L) ≤ 1` gives `N(L) = 0`.
-/

open Finset

namespace LineS

theorem even_card_of_invol (σ : ℕ → ℕ) (n : ℕ) : ∀ (s : Finset ℕ), s.card = n → (∀ x ∈ s, σ x ∈ s) →
    (∀ x ∈ s, σ (σ x) = x) → (∀ x ∈ s, σ x ≠ x) → Even s.card := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro s hn hc hi hf
    rcases s.eq_empty_or_nonempty with h | ⟨a, ha⟩
    · simp [h]
    · have hσa : σ a ∈ s.erase a := Finset.mem_erase.mpr ⟨hf a ha, hc a ha⟩
      have hc1 := Finset.card_erase_of_mem ha
      have hc2 := Finset.card_erase_of_mem hσa
      have hpos : 0 < (s.erase a).card := Finset.card_pos.mpr ⟨_, hσa⟩
      set t := (s.erase a).erase (σ a) with ht
      have hcard : t.card + 2 = s.card := by omega
      have hmem : ∀ x, x ∈ t ↔ x ∈ s ∧ x ≠ a ∧ x ≠ σ a := by
        intro x; simp only [ht, Finset.mem_erase]; tauto
      have ht' := ih t.card (by omega) t rfl
        (by
          intro x hx
          obtain ⟨hxs, hxa, hxσ⟩ := (hmem x).mp hx
          refine (hmem _).mpr ⟨hc x hxs, ?_, ?_⟩
          · intro h; apply hxσ; rw [← h, hi x hxs]
          · intro h; apply hxa; rw [← hi x hxs, h, hi a ha])
        (fun x hx => hi x ((hmem x).mp hx).1)
        (fun x hx => hf x ((hmem x).mp hx).1)
      rw [← hcard]
      exact ht'.add even_two

/-- The column `n` is struck by a row of `ps` (two teeth). -/
def stc (ps : List ℕ) (n : ℤ) : Prop := ∃ p ∈ ps, (p:ℤ) ∣ 6 * n - 1 ∨ (p:ℤ) ∣ 6 * n + 1

theorem Xs_twin_zero_iff (ps : List ℕ) (V : Finset ℤ) (s : ℕ) :
    Xs twinRow ps V s = 0 ↔ ∀ x ∈ V, stc ps ((s:ℤ) + x) := by
  unfold Xs X openSet
  rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  apply forall₂_congr
  intro x _
  rw [opn_twin_iff]
  simp only [stc, not_forall, not_not, exists_prop]

theorem stc_neg (ps : List ℕ) (n : ℤ) : stc ps (-n) ↔ stc ps n := by
  unfold stc
  apply exists_congr
  intro p
  apply and_congr_right
  intro _
  have e1 : 6 * -n - 1 = -(6 * n + 1) := by ring
  have e2 : 6 * -n + 1 = -(6 * n - 1) := by ring
  rw [e1, e2, dvd_neg, dvd_neg]
  tauto

theorem stc_add (ps : List ℕ) (M : ℤ) (hM : ∀ p ∈ ps, (p:ℤ) ∣ M) (n k : ℤ) :
    stc ps (n + M * k) ↔ stc ps n := by
  unfold stc
  apply exists_congr
  intro p
  apply and_congr_right
  intro hp
  have hd : (p:ℤ) ∣ 6 * (M * k) := dvd_mul_of_dvd_right (dvd_mul_of_dvd_left (hM p hp) k) 6
  have e1 : 6 * (n + M * k) - 1 = (6 * n - 1) + 6 * (M * k) := by ring
  have e2 : 6 * (n + M * k) + 1 = (6 * n + 1) + 6 * (M * k) := by ring
  rw [e1, e2, dvd_add_left hd, dvd_add_left hd]

/-- `N(L)` is even for every `L ≥ 1`. -/
theorem Nwin_twin_even (ps : List ℕ) (h5 : ∀ p ∈ ps, 5 ≤ p) (L : ℕ) (hL : 1 ≤ L) :
    Even (Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ))) := by
  set P := ps.prod with hPdef
  have hPpos : 0 < P := List.prod_pos (fun p hp => by have := h5 p hp; omega)
  have hPz : (0:ℤ) < P := by exact_mod_cast hPpos
  have hdvd : ∀ p ∈ ps, (p:ℤ) ∣ (P:ℤ) := fun p hp => by exact_mod_cast List.dvd_prod hp
  set σ : ℕ → ℕ := fun s => ((1 - (L:ℤ) - s) % (P:ℤ)).toNat with hσ
  have hσz : ∀ s : ℕ, ((σ s : ℕ) : ℤ) = (1 - (L:ℤ) - s) % (P:ℤ) := by
    intro s
    simp only [hσ]
    exact Int.toNat_of_nonneg (Int.emod_nonneg _ hPz.ne')
  have hσlt : ∀ s, σ s < P := by
    intro s
    have h1 := Int.emod_lt_of_pos (1 - (L:ℤ) - s) hPz
    have h2 := hσz s
    omega
  have hσq : ∀ s : ℕ, ∃ q : ℤ, ((σ s : ℕ) : ℤ) = 1 - L - s + P * q := by
    intro s
    refine ⟨-((1 - (L:ℤ) - s) / P), ?_⟩
    rw [hσz, Int.emod_def]
    ring
  unfold Nwin
  apply even_card_of_invol σ _ _ rfl
  · intro s hs
    rw [Finset.mem_filter] at hs ⊢
    refine ⟨Finset.mem_range.mpr (hσlt s), ?_⟩
    rw [Xs_twin_zero_iff] at hs ⊢
    intro x hx
    rw [Finset.mem_Ico] at hx
    obtain ⟨q, hq⟩ := hσq s
    have hy : ((L:ℤ) - 1 - x) ∈ Finset.Ico (0:ℤ) L := by
      rw [Finset.mem_Ico]
      omega
    have h := hs.2 _ hy
    rw [hq, show 1 - (L:ℤ) - s + P * q + x = -((s:ℤ) + (L - 1 - x)) + P * q by ring,
      stc_add ps P hdvd, stc_neg]
    exact h
  · intro s hs
    rw [Finset.mem_filter, Finset.mem_range] at hs
    have h1 := hσz (σ s)
    obtain ⟨q, hq⟩ := hσq s
    rw [hq] at h1
    have e : (1 - (L:ℤ) - (1 - L - s + P * q)) % P = (s:ℤ) := by
      rw [show (1 - (L:ℤ) - (1 - L - s + P * q)) = (s:ℤ) + P * (-q) by ring,
        Int.add_mul_emod_self_left]
      exact Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hs.1)
    rw [e] at h1
    exact_mod_cast h1
  · intro s hs hfix
    rw [Finset.mem_filter, Xs_twin_zero_iff] at hs
    obtain ⟨q, hq⟩ := hσq s
    rw [hfix] at hq
    obtain ⟨t, ht | ht⟩ := Nat.even_or_odd' L
    · have hL' : (L:ℤ) = 2 * t := by exact_mod_cast ht
      have hx : ((t:ℤ) - 1) ∈ Finset.Ico (0:ℤ) L := by
        rw [Finset.mem_Ico]
        omega
      obtain ⟨p, hp, hd⟩ := hs.2 _ hx
      have hp5 : (5:ℤ) ≤ p := by exact_mod_cast h5 p hp
      have hD : (p:ℤ) ∣ P * q := dvd_mul_of_dvd_left (hdvd p hp) q
      rcases hd with hd | hd
      · have h3 := dvd_sub hd (dvd_mul_of_dvd_right hD 3)
        rw [show 6 * ((s:ℤ) + ((t:ℤ) - 1)) - 1 - 3 * ((P:ℤ) * q) = -4 by
          linear_combination 3 * hq - 3 * hL', dvd_neg] at h3
        have := Int.le_of_dvd (by norm_num) h3
        omega
      · have h3 := dvd_sub hd (dvd_mul_of_dvd_right hD 3)
        rw [show 6 * ((s:ℤ) + ((t:ℤ) - 1)) + 1 - 3 * ((P:ℤ) * q) = -2 by
          linear_combination 3 * hq - 3 * hL', dvd_neg] at h3
        have := Int.le_of_dvd (by norm_num) h3
        omega
    · have hL' : (L:ℤ) = 2 * t + 1 := by exact_mod_cast ht
      have hx : (t:ℤ) ∈ Finset.Ico (0:ℤ) L := by
        rw [Finset.mem_Ico]
        omega
      obtain ⟨p, hp, hd⟩ := hs.2 _ hx
      have hp5 : (5:ℤ) ≤ p := by exact_mod_cast h5 p hp
      have hD : (p:ℤ) ∣ P * q := dvd_mul_of_dvd_left (hdvd p hp) q
      rcases hd with hd | hd
      · have h3 := dvd_sub hd (dvd_mul_of_dvd_right hD 3)
        rw [show 6 * ((s:ℤ) + (t:ℤ)) - 1 - 3 * ((P:ℤ) * q) = -1 by
          linear_combination 3 * hq - 3 * hL', dvd_neg] at h3
        have := Int.le_of_dvd (by norm_num) h3
        omega
      · have h3 := dvd_sub hd (dvd_mul_of_dvd_right hD 3)
        rw [show 6 * ((s:ℤ) + (t:ℤ)) + 1 - 3 * ((P:ℤ) * q) = 1 by
          linear_combination 3 * hq - 3 * hL'] at h3
        have := Int.le_of_dvd (by norm_num) h3
        omega

/-- `N(L) ≤ 1` gives `N(L) = 0`. -/
theorem Nwin_le_one (ps : List ℕ) (h5 : ∀ p ∈ ps, 5 ≤ p) (L : ℕ) (hL : 1 ≤ L)
    (h1 : Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) ≤ 1) : Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) = 0 := by
  obtain ⟨k, hk⟩ := Nwin_twin_even ps h5 L hL
  omega

end LineS
