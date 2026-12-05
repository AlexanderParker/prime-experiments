import MirrorLegs

/-!
# Line S, K34: the two legs as one walk

The machine `q` of `MirrorLegs`: rows `5..q`, `P` their product, the leg `e` the numbers `6 n + e`.  Column `n` is
aligned when it is open on both legs.  `steps q e n` is the number of steps of the leg `e` from home to column `n`:
the open columns of the leg in `[1, n]`.

* `leg_swap`, `leg_swap'` (A2): the turn `n ↦ P - n` exchanges the legs.  `aligned_swap`: it keeps the aligned
  columns.
* `window_swap`: the open columns of the left leg in `[a, b]` and of the right leg in `[P - b, P - a]` are equal in
  number.
* `steps_mirror`: both legs take the same number of steps from home to the mirror.
* `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`: the step difference
  `D n = steps 1 n - steps (-1) n` satisfies `D (P - n) = D (n - 1)` for `1 ≤ n ≤ P`.
* `mirror_steps_aligned`: at an aligned column `a` with `1 ≤ a ≤ P`, the left leg reaches `P - a` after
  `steps (-1) P - steps 1 a` steps and the right leg after `steps 1 P - steps (-1) a`.
* `aligned_inside`, `first_aligned`: for `q ≥ 5` an aligned column lies strictly between home and the mirror (a
  multiple of `P / 5` that is `2 mod 5`), so the first aligned column `n*` above home exists and `n* < P`.
* `steps_first_aligned`: at the first aligned column `n*`, `steps (-1) n* + steps 1 n* ≤ n* + 1`.
-/

open Finset

namespace MirrorLegs

instance (q : ℕ) (N : ℤ) : Decidable (IsOpen q N) := by unfold IsOpen; infer_instance

/-- Column `n` is aligned: open on both legs. -/
def Aligned (q n : ℕ) : Prop := IsOpen q (leg (-1) n) ∧ IsOpen q (leg 1 n)

instance (q n : ℕ) : Decidable (Aligned q n) := by unfold Aligned; infer_instance

/-- The steps of the leg `e` from home to column `n`: its open columns in `[1, n]`. -/
def steps (q : ℕ) (e : ℤ) (n : ℕ) : ℕ := ((Icc 1 n).filter (fun m => IsOpen q (leg e m))).card

/-- A2: the turn `n ↦ P - n` sends the left leg to the right leg. -/
theorem leg_swap {q n : ℕ} (hn : n ≤ P q) : IsOpen q (leg (-1) n) ↔ IsOpen q (leg 1 (P q - n)) := by
  have e : leg 1 (P q - n) = 6 * (P q : ℤ) - leg (-1) n := by
    unfold leg; rw [Nat.cast_sub hn]; ring
  rw [e]
  constructor
  · intro h p hp hd
    exact h p hp ((dvd_sub_right (dvd_mul_of_dvd_right (row_dvd_P hp) 6)).mp hd)
  · intro h p hp hd
    exact h p hp ((dvd_sub_right (dvd_mul_of_dvd_right (row_dvd_P hp) 6)).mpr hd)

/-- A2, the other way: the turn sends the right leg to the left leg. -/
theorem leg_swap' {q n : ℕ} (hn : n ≤ P q) : IsOpen q (leg 1 n) ↔ IsOpen q (leg (-1) (P q - n)) := by
  have h := leg_swap (q := q) (Nat.sub_le (P q) n)
  rw [Nat.sub_sub_self hn] at h
  exact h.symm

theorem aligned_swap {q n : ℕ} (hn : n ≤ P q) (h : Aligned q n) : Aligned q (P q - n) :=
  ⟨(leg_swap' hn).mp h.2, (leg_swap hn).mp h.1⟩

/-- The left leg's open columns in `[a, b]` and the right leg's in `[P - b, P - a]` are equal in number. -/
theorem window_swap {q a b : ℕ} (hab : a ≤ b) (hb : b ≤ P q) :
    ((Icc a b).filter (fun m => IsOpen q (leg (-1) m))).card =
      ((Icc (P q - b) (P q - a)).filter (fun m => IsOpen q (leg 1 m))).card := by
  apply Finset.card_nbij' (fun m => P q - m) (fun m => P q - m)
  · intro m hm
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_Icc] at hm ⊢
    exact ⟨⟨by omega, by omega⟩, (leg_swap (by omega)).mp hm.2⟩
  · intro m hm
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_Icc] at hm ⊢
    exact ⟨⟨by omega, by omega⟩, (leg_swap' (by omega)).mp hm.2⟩
  · intro m hm
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_Icc] at hm
    dsimp only
    omega
  · intro m hm
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_Icc] at hm
    dsimp only
    omega

/-- Counting from column 0: home is open on both legs, so it adds one. -/
theorem count_from_zero {q : ℕ} {e : ℤ} (he : e = 1 ∨ e = -1) (n : ℕ) :
    ((Icc 0 n).filter (fun m => IsOpen q (leg e m))).card = steps q e n + 1 := by
  unfold steps
  have h0 : IsOpen q (leg e 0) := home_open he q
  rw [← Finset.insert_Icc_add_one_left_eq_Icc (Nat.zero_le n), Finset.filter_insert]
  simp only [h0, ↓reduceIte]
  rw [Finset.card_insert_of_notMem (by simp)]
  rfl

/-- Splitting `[1, N]` at `n`. -/
theorem split_count (f : ℕ → Prop) [DecidablePred f] {n N : ℕ} (h1 : 1 ≤ n) (h2 : n ≤ N + 1) :
    ((Icc 1 N).filter f).card = ((Icc 1 (n - 1)).filter f).card + ((Icc n N).filter f).card := by
  have hd : Disjoint ((Icc 1 (n - 1)).filter f) ((Icc n N).filter f) := by
    rw [Finset.disjoint_left]
    intro m h1' h2'
    simp only [Finset.mem_filter, Finset.mem_Icc] at h1' h2'
    omega
  rw [← Finset.card_union_of_disjoint hd]
  congr 1
  ext m
  simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_Icc]
  constructor
  · rintro ⟨⟨ha, hb⟩, hf⟩
    by_cases hm : m < n
    · exact Or.inl ⟨⟨ha, by omega⟩, hf⟩
    · exact Or.inr ⟨⟨by omega, hb⟩, hf⟩
  · rintro (⟨⟨ha, hb⟩, hf⟩ | ⟨⟨ha, hb⟩, hf⟩)
    · exact ⟨⟨ha, by omega⟩, hf⟩
    · exact ⟨⟨by omega, hb⟩, hf⟩

/-- Both legs take the same number of steps from home to the mirror. -/
theorem steps_mirror (q : ℕ) : steps q (-1) (P q) = steps q 1 (P q) := by
  have h := window_swap (q := q) (Nat.zero_le (P q)) le_rfl
  rw [Nat.sub_self, Nat.sub_zero, count_from_zero (Or.inr rfl), count_from_zero (Or.inl rfl)] at h
  omega

/-- The left leg read from the mirror: `steps_L P = steps_L (n - 1) + steps_R (P - n) + 1`. -/
theorem steps_palindrome_left {q n : ℕ} (h1 : 1 ≤ n) (hn : n ≤ P q) :
    steps q (-1) (P q) = steps q (-1) (n - 1) + steps q 1 (P q - n) + 1 := by
  have hs := split_count (fun m => IsOpen q (leg (-1) m)) h1 (N := P q) (by omega)
  have hw := window_swap (q := q) hn le_rfl
  rw [Nat.sub_self, count_from_zero (Or.inl rfl)] at hw
  unfold steps
  rw [hs, hw]
  unfold steps
  ring

/-- The right leg read from the mirror: `steps_R P = steps_R (n - 1) + steps_L (P - n) + 1`. -/
theorem steps_palindrome_right {q n : ℕ} (h1 : 1 ≤ n) (hn : n ≤ P q) :
    steps q 1 (P q) = steps q 1 (n - 1) + steps q (-1) (P q - n) + 1 := by
  have hs := split_count (fun m => IsOpen q (leg 1 m)) h1 (N := P q) (by omega)
  have hw := window_swap (q := q) (Nat.zero_le (P q - n)) (Nat.sub_le (P q) n)
  rw [Nat.sub_sub_self hn, Nat.sub_zero, count_from_zero (Or.inr rfl)] at hw
  unfold steps
  rw [hs, ← hw]
  unfold steps
  ring

/-- The step difference is a palindrome: `D (P - n) = D (n - 1)` with `D = steps_R - steps_L`. -/
theorem step_diff_palindrome {q n : ℕ} (h1 : 1 ≤ n) (hn : n ≤ P q) :
    steps q 1 (P q - n) + steps q (-1) (n - 1) = steps q (-1) (P q - n) + steps q 1 (n - 1) := by
  have a := steps_palindrome_left (q := q) h1 hn
  have b := steps_palindrome_right (q := q) h1 hn
  have c := steps_mirror q
  omega

/-- One more column: `steps e n = steps e (n - 1) + 1` when column `n ≥ 1` is open on the leg `e`. -/
theorem steps_open {q n : ℕ} {e : ℤ} (h1 : 1 ≤ n) (ho : IsOpen q (leg e n)) :
    steps q e n = steps q e (n - 1) + 1 := by
  unfold steps
  rw [split_count (fun m => IsOpen q (leg e m)) h1 (N := n) (by omega), Finset.Icc_self,
    Finset.filter_singleton]
  simp only [ho, ↓reduceIte, Finset.card_singleton]

/-- The steps at the mirrored aligned column. -/
theorem mirror_steps_aligned {q a : ℕ} (h1 : 1 ≤ a) (ha : a ≤ P q) (hal : Aligned q a) :
    steps q (-1) (P q - a) + steps q 1 a = steps q (-1) (P q) ∧
      steps q 1 (P q - a) + steps q (-1) a = steps q 1 (P q) := by
  have l := steps_palindrome_left (q := q) h1 ha
  have r := steps_palindrome_right (q := q) h1 ha
  have sl := steps_open (q := q) h1 hal.1
  have sr := steps_open (q := q) h1 hal.2
  have c := steps_mirror q
  constructor <;> omega

/-- The rows other than 5. -/
def Q (q : ℕ) : ℕ := ∏ p ∈ (rows q).erase 5, p

theorem five_mem {q : ℕ} (hq : 5 ≤ q) : 5 ∈ rows q := mem_rows.mpr ⟨le_rfl, hq, by norm_num⟩

theorem P_eq {q : ℕ} (hq : 5 ≤ q) : P q = 5 * Q q := by
  unfold P Q
  exact (Finset.mul_prod_erase (rows q) (fun p => p) (five_mem hq)).symm

theorem five_not_dvd_Q (q : ℕ) : ¬ 5 ∣ Q q := by
  unfold Q
  apply Prime.not_dvd_finsetProd (Nat.prime_five.prime)
  intro p hp h
  have hp' := Finset.mem_erase.mp hp
  have hpr := (mem_rows.mp hp'.2).2.2
  exact hp'.1 ((Nat.prime_dvd_prime_iff_eq Nat.prime_five hpr).mp h).symm

/-- A column that every row other than 5 divides and that is `2 mod 5` is aligned. -/
theorem aligned_of {q n : ℕ} (hQ : Q q ∣ n) (h5 : n % 5 = 2) : Aligned q n := by
  have key : ∀ e : ℤ, (e = 1 ∨ e = -1) → IsOpen q (leg e n) := by
    intro e he p hp hd
    by_cases hp5 : p = 5
    · subst hp5
      unfold leg at hd
      push_cast at hd
      rcases he with rfl | rfl <;> omega
    · have hpQ : p ∣ Q q := Finset.dvd_prod_of_mem _ (Finset.mem_erase.mpr ⟨hp5, hp⟩)
      have hpn : (p : ℤ) ∣ 6 * (n : ℤ) :=
        dvd_mul_of_dvd_right (Int.natCast_dvd_natCast.mpr (dvd_trans hpQ hQ)) 6
      exact row_not_dvd_side he hp ((dvd_add_right hpn).mp hd)
  exact ⟨key (-1) (Or.inr rfl), key 1 (Or.inl rfl)⟩

/-- An aligned column strictly between home and the mirror. -/
theorem aligned_inside {q : ℕ} (hq : 5 ≤ q) : ∃ n, 0 < n ∧ n < P q ∧ Aligned q n := by
  have hP := P_eq hq
  have hQpos : 0 < Q q := by
    have := P_pos q
    omega
  have h5 := five_not_dvd_Q q
  have hr : Q q % 5 = 1 ∨ Q q % 5 = 2 ∨ Q q % 5 = 3 ∨ Q q % 5 = 4 := by omega
  rcases hr with hr | hr | hr | hr
  · exact ⟨2 * Q q, by omega, by omega, aligned_of (Dvd.intro_left 2 rfl) (by omega)⟩
  · exact ⟨1 * Q q, by omega, by omega, aligned_of (Dvd.intro_left 1 rfl) (by omega)⟩
  · exact ⟨4 * Q q, by omega, by omega, aligned_of (Dvd.intro_left 4 rfl) (by omega)⟩
  · exact ⟨3 * Q q, by omega, by omega, aligned_of (Dvd.intro_left 3 rfl) (by omega)⟩

/-- The first aligned column `n*` above home exists and lies below the mirror. -/
theorem first_aligned {q : ℕ} (hq : 5 ≤ q) :
    ∃ n, 1 ≤ n ∧ n < P q ∧ Aligned q n ∧ ∀ m, 1 ≤ m → m < n → ¬ Aligned q m := by
  classical
  have hex : ∃ n, 1 ≤ n ∧ n < P q ∧ Aligned q n := by
    obtain ⟨n, h0, hP, ha⟩ := aligned_inside hq
    exact ⟨n, h0, hP, ha⟩
  refine ⟨Nat.find hex, (Nat.find_spec hex).1, (Nat.find_spec hex).2.1, (Nat.find_spec hex).2.2, ?_⟩
  intro m hm hlt ha
  exact Nat.find_min hex hlt ⟨hm, by have := (Nat.find_spec hex).2.1; omega, ha⟩

/-- Before the first aligned column each column is open on at most one leg, so the two legs together take at most
`n* + 1` steps to reach `n*`. -/
theorem steps_first_aligned {q n : ℕ} (h : ∀ m, 1 ≤ m → m < n → ¬ Aligned q m) :
    steps q (-1) n + steps q 1 n ≤ n + 1 := by
  unfold steps
  set A := (Icc 1 n).filter (fun m => IsOpen q (leg (-1) m))
  set B := (Icc 1 n).filter (fun m => IsOpen q (leg 1 m))
  have hu : (A ∪ B).card ≤ n := by
    have : A ∪ B ⊆ Icc 1 n := Finset.union_subset (Finset.filter_subset _ _) (Finset.filter_subset _ _)
    have := Finset.card_le_card this
    simpa using this
  have hi : (A ∩ B).card ≤ 1 := by
    have : A ∩ B ⊆ {n} := by
      intro m hm
      simp only [A, B, Finset.mem_inter, Finset.mem_filter, Finset.mem_Icc] at hm
      simp only [Finset.mem_singleton]
      by_contra hne
      exact h m hm.1.1.1 (by omega) ⟨hm.1.2, hm.2.2⟩
    have := Finset.card_le_card this
    simpa using this
  have := Finset.card_union_add_card_inter A B
  omega

end MirrorLegs
