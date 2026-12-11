import LineSK56Align

/-!
# Line S, K57: the alignment congruence at every depth, the exception, the size law

Word constant `wE`, head first: `wE [] = 2`, `wE (k :: w) = 2 - (1 - 6k) wE w` (the start number of the backward
walk with word `w` from the number 2).

* `wE_eq`: `wE w = 1 + g S + 6 g C`.
* `walk_start_number`, `start_mod_q`: a walk from `x` to `y` has `1 - 6x = wE w - g S (1 + 6y)`; so the start
  number is `wE w` modulo `q = 1 + 6y`, the number at `-y`.
* `align_word_N`, `align_word_N'`: for a row `p` of `N = Y - 1` (`-N = p* (1 - 6t)`) walking with `w` to `y`,
  `q ∣ N'` iff `q ∣ 2 - wE w (1 - 6t)`; the mirror form for a row of `N'`.
* `align_word_nil`, `align_word_nil_iff`: the empty word gives `q ∣ 12 t`, i.e. `q ∣ t` (`align_depth0_N`).
* `wE_six`: `wE w = 1 + g (mod 6)`.
* `align_exception`: `wE w (1 - 6t) = 2` forces `t = 0` and `wE w = 2`.
* `wE_no_one`, `align_exception_word`: a word with no letter 0 (no cofactor 1) has `wE w ≠ 0`, and `wE w = 2` only
  for the empty word.
* `wE_abs`: `|wE w| ≤ 7 |S| - 5`.
* `align_size_law`: if `q ∣ N'`, `7 < |q|` and `wE w (1 - 6t) ≠ 2`, then `(|q| - 2)(|q| - 7) ≤ 7 |N|`.
-/

namespace LineS

def wE : List ℤ → ℤ
  | [] => 2
  | k :: w => 2 - (1 - 6 * k) * wE w

theorem wE_eq (w : List ℤ) : wE w = 1 + wsg w * wS w + 6 * wsg w * wC w := by
  induction w with
  | nil => simp [wE, wsg, wS, wC]
  | cons k w ih =>
    simp only [wE, wsg, wS, wC]
    rw [ih]
    linear_combination (-6 * k) * wsg_sq w

theorem walk_start_number (w : List ℤ) (x y : ℤ) (h : cwalk w x y) :
    1 - 6 * x = wE w - wsg w * wS w * (1 + 6 * y) := by
  have h1 := cwalk_affine w x y h
  have hsq := wsg_sq w
  rw [wE_eq]
  linear_combination 6 * wsg w * h1 + 6 * x * hsq

theorem start_mod_q (w : List ℤ) (x y : ℤ) (h : cwalk w x y) : (1 + 6 * y) ∣ (1 - 6 * x) - wE w :=
  ⟨-(wsg w * wS w), by rw [walk_start_number w x y h]; ring⟩

theorem align_word_N (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : -(Y - 1) = ps * (1 - 6 * t)) : (1 + 6 * y) ∣ Y + 1 ↔ (1 + 6 * y) ∣ 2 - wE w * (1 - 6 * t) := by
  have hs := walk_start_number w x y h
  have e : Y + 1 = (2 - wE w * (1 - 6 * t)) + (1 + 6 * y) * (wsg w * wS w * (1 - 6 * t)) := by
    linear_combination (-1) * hu - (1 - 6 * t) * hs - (1 - 6 * t) * hp
  rw [e, dvd_add_left (dvd_mul_right _ _)]

theorem align_word_N' (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : Y + 1 = ps * (1 - 6 * t)) : (1 + 6 * y) ∣ Y - 1 ↔ (1 + 6 * y) ∣ wE w * (1 - 6 * t) - 2 := by
  have hs := walk_start_number w x y h
  have e : Y - 1 = (wE w * (1 - 6 * t) - 2) + (1 + 6 * y) * (-(wsg w * wS w * (1 - 6 * t))) := by
    linear_combination hu + (1 - 6 * t) * hs + (1 - 6 * t) * hp
  rw [e, dvd_add_left (dvd_mul_right _ _)]

theorem align_word_nil (t : ℤ) : 2 - wE [] * (1 - 6 * t) = 12 * t := by
  simp only [wE]; ring

theorem align_word_nil_iff (y t : ℤ) : (1 + 6 * y) ∣ 2 - wE [] * (1 - 6 * t) ↔ (1 + 6 * y) ∣ t := by
  rw [align_word_nil]
  have hc : IsCoprime (1 + 6 * y) 12 := by
    have := coprime_twelve (-y)
    rwa [show 1 - 6 * -y = 1 + 6 * y by ring] at this
  exact ⟨fun h => hc.dvd_of_dvd_mul_left h, fun h => h.mul_left 12⟩

theorem wE_six (w : List ℤ) : (6 : ℤ) ∣ wE w - 1 - wsg w := by
  induction w with
  | nil => simp [wE, wsg]
  | cons k w ih =>
    obtain ⟨a, ha⟩ := ih
    refine ⟨-a + k * wE w, ?_⟩
    simp only [wE, wsg]
    linear_combination (-1) * ha

theorem align_exception (w : List ℤ) (t : ℤ) (h : wE w * (1 - 6 * t) = 2) : t = 0 ∧ wE w = 2 := by
  have hd : (1 - 6 * t) ∣ 2 := ⟨wE w, by rw [← h]; ring⟩
  have h1 := Int.le_of_dvd (by norm_num) hd
  have h2 := Int.le_of_dvd (by norm_num) ((neg_dvd).2 hd)
  have ht : t = 0 := by omega
  subst ht
  refine ⟨rfl, ?_⟩
  linarith

theorem wE_no_one (w : List ℤ) (h0 : ∀ k ∈ w, k ≠ 0) : (wE w = 2 → w = []) ∧ wE w ≠ 0 := by
  induction w with
  | nil => simp [wE]
  | cons k w ih =>
    have hk : k ≠ 0 := h0 k (List.mem_cons_self ..)
    obtain ⟨_, ih2⟩ := ih (fun z hz => h0 z (List.mem_cons_of_mem k hz))
    simp only [wE]
    constructor
    · intro h
      exfalso
      have : (1 - 6 * k) * wE w = 0 := by linarith
      rcases mul_eq_zero.1 this with h1 | h1
      · omega
      · exact ih2 h1
    · intro h
      have hd : (1 - 6 * k) ∣ 2 := ⟨wE w, by linarith⟩
      have h1 := Int.le_of_dvd (by norm_num) hd
      have h2 := Int.le_of_dvd (by norm_num) ((neg_dvd).2 hd)
      omega

theorem align_exception_word (w : List ℤ) (t : ℤ) (h0 : ∀ k ∈ w, k ≠ 0) (h : wE w * (1 - 6 * t) = 2) :
    w = [] ∧ t = 0 := by
  obtain ⟨ht, hE⟩ := align_exception w t h
  exact ⟨(wE_no_one w h0).1 hE, ht⟩

theorem wE_abs (w : List ℤ) : |wE w| ≤ 7 * |wS w| - 5 := by
  rw [wE_eq]
  have hg := wsg_abs w
  have e1 : |1 + wsg w * wS w + 6 * wsg w * wC w| ≤ |1 + wsg w * wS w| + |6 * wsg w * wC w| :=
    abs_add_le _ _
  have e2 : |1 + wsg w * wS w| ≤ |(1 : ℤ)| + |wsg w * wS w| := abs_add_le _ _
  have e3 : |wsg w * wS w| = |wS w| := by rw [abs_mul, hg, one_mul]
  have e4 : |6 * wsg w * wC w| = 6 * |wC w| := by rw [abs_mul, abs_mul, hg]; norm_num
  have e5 : |wC w| ≤ |wS w| - 1 := Int.le_sub_one_iff.mpr (wC_lt w)
  rw [abs_one] at e2
  linarith

theorem align_size_law (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : -(Y - 1) = ps * (1 - 6 * t)) (hq : 7 < |1 + 6 * y|) (hal : (1 + 6 * y) ∣ Y + 1)
    (hne : wE w * (1 - 6 * t) ≠ 2) : (|1 + 6 * y| - 2) * (|1 + 6 * y| - 7) ≤ 7 * |Y - 1| := by
  have hd := (align_word_N w h hp hu).1 hal
  have hnz : 2 - wE w * (1 - 6 * t) ≠ 0 := sub_ne_zero.2 (Ne.symm hne)
  have h1 : |1 + 6 * y| ≤ |2 - wE w * (1 - 6 * t)| :=
    Int.le_of_dvd (abs_pos.2 hnz) ((abs_dvd_abs _ _).2 hd)
  have h2 : |2 - wE w * (1 - 6 * t)| ≤ 2 + |wE w| * |1 - 6 * t| := by
    have := abs_add_le (2 : ℤ) (-(wE w * (1 - 6 * t)))
    rw [← sub_eq_add_neg, abs_neg, abs_mul, abs_two] at this
    exact this
  have hE := wE_abs w
  have hs := walk_start_number w x y h
  have e : wsg w * wS w * (1 + 6 * y) = wE w - ps := by rw [hp]; linear_combination hs
  have e2 : |wsg w * wS w * (1 + 6 * y)| = |wS w| * |1 + 6 * y| := by
    rw [abs_mul, abs_mul, wsg_abs, one_mul]
  have h3 : |wS w| * |1 + 6 * y| ≤ |wE w| + |ps| := by
    rw [← e2, e]
    have := abs_add_le (wE w) (-ps)
    rwa [← sub_eq_add_neg, abs_neg] at this
  have hN : |Y - 1| = |ps| * |1 - 6 * t| := by rw [← abs_neg (Y - 1), hu, abs_mul]
  have A0 : |wE w| * |1 - 6 * t| ≤ (7 * |wS w| - 5) * |1 - 6 * t| :=
    mul_le_mul_of_nonneg_right hE (abs_nonneg _)
  have A1 : |1 + 6 * y| - 2 ≤ 7 * |wS w| * |1 - 6 * t| := by
    have hc0 := abs_nonneg (1 - 6 * t)
    have e3 : (7 * |wS w| - 5) * |1 - 6 * t| = 7 * |wS w| * |1 - 6 * t| - 5 * |1 - 6 * t| := by ring
    linarith
  have A2 : |wS w| * (|1 + 6 * y| - 7) ≤ |ps| := by
    have e4 : |wS w| * (|1 + 6 * y| - 7) = |wS w| * |1 + 6 * y| - 7 * |wS w| := by ring
    linarith
  have B1 := mul_le_mul_of_nonneg_right A1 (by linarith : (0 : ℤ) ≤ |1 + 6 * y| - 7)
  have B2 := mul_le_mul_of_nonneg_left A2 (by positivity : (0 : ℤ) ≤ 7 * |1 - 6 * t|)
  rw [hN]
  calc (|1 + 6 * y| - 2) * (|1 + 6 * y| - 7) ≤ 7 * |wS w| * |1 - 6 * t| * (|1 + 6 * y| - 7) := B1
    _ = 7 * |1 - 6 * t| * (|wS w| * (|1 + 6 * y| - 7)) := by ring
    _ ≤ 7 * |1 - 6 * t| * |ps| := B2
    _ = 7 * (|ps| * |1 - 6 * t|) := by ring

end LineS
