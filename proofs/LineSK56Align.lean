import LineSK55Mirror

/-!
# Line S, K56: the word end map, the word-level landing mirror, the two-word line, the depth-0 alignment

A walk with cofactor columns `w = [k_1, ..., k_d]` (first step first) runs through columns
`x = x_0, x_1, ..., x_d = y` with `cplus k_i x_i = -x_(i-1)`. Word constants, head first:
`wS w = s_1 ... s_d` (`s_i = 1 - 6 k_i`), `wsg w = (-1)^d`, `wC [] = 0`, `wC (k :: w) = -(wsg w) k + (1 - 6k) wC w`.

* `cwalk_affine`: the end map, `wS w * y = wsg w * x + wC w`.
* `wS_append`, `wsg_append`, `wC_append`, `cwalk_append`: the composition law of words.
* `cwalk_back`, `cwalk_start_unique`: every end column has exactly one start column for every word.
* `word_mirror`: two walks with the same word land on a mirror pair iff `x + x' = -2 (wsg w) (wC w)`;
  `word_mirror_one` is the length-1 case (`landing_mirror` of K55).
* `mirror_walk`, `mirror_start_shift`: the same-word mirror start is always an integer column with a walk to `-y`,
  and it equals `x - 2 (wsg w) (wS w) y`.
* `wsg_abs`, `wC_lt`: `|wC w| < |wS w|` for every word, so the mirror point `-(wsg w)(wC w)` lies within
  `|wS w|` of home.
* `two_word_line`: walks with words `w` (to `y`) and `w'` (to `-y`) have starts on the line
  `wsg w * wS w' * x + wsg w' * wS w * x'' = -(wS w' * wC w + wS w * wC w')`.
* `align_depth0_N`, `align_depth0_N'`: for a row `p` of `N = Y - 1` with `-N = p* (1 - 6t)`, the partner
  `q = 2 - p*` divides `N' = Y + 1` iff `q ∣ t`; the same for a row of `N'`.
-/

namespace LineS

def wS : List ℤ → ℤ
  | [] => 1
  | k :: w => (1 - 6 * k) * wS w

def wsg : List ℤ → ℤ
  | [] => 1
  | _ :: w => -wsg w

def wC : List ℤ → ℤ
  | [] => 0
  | k :: w => -wsg w * k + (1 - 6 * k) * wC w

def cwalk : List ℤ → ℤ → ℤ → Prop
  | [], x, y => x = y
  | k :: w, x, y => ∃ z, cplus k z = -x ∧ cwalk w z y

theorem wsg_sq (w : List ℤ) : wsg w * wsg w = 1 := by
  induction w with
  | nil => simp [wsg]
  | cons k w ih => simp only [wsg, neg_mul_neg]; exact ih

theorem wS_ne_zero (w : List ℤ) : wS w ≠ 0 := by
  induction w with
  | nil => simp [wS]
  | cons k w ih => simp only [wS]; exact mul_ne_zero (by omega) ih

theorem cwalk_affine (w : List ℤ) (x y : ℤ) (h : cwalk w x y) : wS w * y = wsg w * x + wC w := by
  induction w generalizing x with
  | nil => simp only [cwalk] at h; simp [wS, wsg, wC, h]
  | cons k w ih =>
    simp only [cwalk] at h
    obtain ⟨z, hz, hw⟩ := h
    have e := ih z hw
    unfold cplus at hz
    simp only [wS, wsg, wC]
    linear_combination (1 - 6 * k) * e + wsg w * hz

theorem wS_append (w1 w2 : List ℤ) : wS (w1 ++ w2) = wS w1 * wS w2 := by
  induction w1 with
  | nil => simp [wS]
  | cons k w ih => simp only [List.cons_append, wS, ih]; ring

theorem wsg_append (w1 w2 : List ℤ) : wsg (w1 ++ w2) = wsg w1 * wsg w2 := by
  induction w1 with
  | nil => simp [wsg]
  | cons k w ih => simp only [List.cons_append, wsg, ih]; ring

theorem wC_append (w1 w2 : List ℤ) : wC (w1 ++ w2) = wsg w2 * wC w1 + wS w1 * wC w2 := by
  induction w1 with
  | nil => simp [wC, wS]
  | cons k w ih => simp only [List.cons_append, wC, wS, wsg_append, ih]; ring

theorem cwalk_append (w1 w2 : List ℤ) (x y : ℤ) :
    cwalk (w1 ++ w2) x y ↔ ∃ z, cwalk w1 x z ∧ cwalk w2 z y := by
  induction w1 generalizing x with
  | nil =>
    simp only [List.nil_append, cwalk]
    constructor
    · intro h; exact ⟨x, rfl, h⟩
    · rintro ⟨z, rfl, h⟩; exact h
  | cons k w ih =>
    simp only [List.cons_append, cwalk]
    constructor
    · rintro ⟨z, hz, h⟩
      obtain ⟨u, h1, h2⟩ := (ih z).1 h
      exact ⟨u, ⟨z, hz, h1⟩, h2⟩
    · rintro ⟨u, ⟨z, hz, h1⟩, h2⟩
      exact ⟨z, hz, (ih z).2 ⟨u, h1, h2⟩⟩

theorem cwalk_back (w : List ℤ) (y : ℤ) : ∃ x, cwalk w x y := by
  induction w with
  | nil => exact ⟨y, by simp [cwalk]⟩
  | cons k w ih =>
    obtain ⟨z, hz⟩ := ih
    refine ⟨-cplus k z, ?_⟩
    simp only [cwalk]
    exact ⟨z, by rw [neg_neg], hz⟩

theorem cwalk_start_unique (w : List ℤ) (x x' y : ℤ) (h : cwalk w x y) (h' : cwalk w x' y) : x = x' := by
  have h1 := cwalk_affine w x y h
  have h2 := cwalk_affine w x' y h'
  have hsq := wsg_sq w
  linear_combination (x' - x) * hsq + wsg w * h2 - wsg w * h1

theorem word_mirror (w : List ℤ) (x x' y y' : ℤ) (h : cwalk w x y) (h' : cwalk w x' y') :
    y' = -y ↔ x + x' = -2 * wsg w * wC w := by
  have h1 := cwalk_affine w x y h
  have h2 := cwalk_affine w x' y' h'
  have hsq := wsg_sq w
  constructor
  · intro hy
    subst hy
    linear_combination (-wsg w) * h1 + (-wsg w) * h2 - (x + x') * hsq
  · intro hx
    have e : wS w * (y' + y) = 0 := by linear_combination h1 + h2 + wsg w * hx - 2 * wC w * hsq
    rcases mul_eq_zero.1 e with e | e
    · exact absurd e (wS_ne_zero w)
    · linarith

theorem word_mirror_one (k x x' y y' : ℤ) (h : cwalk [k] x y) (h' : cwalk [k] x' y') :
    y' = -y ↔ x + x' = -2 * k := by
  rw [word_mirror [k] x x' y y' h h']
  simp only [wsg, wC]
  constructor <;> intro e <;> linear_combination e

theorem mirror_walk (w : List ℤ) (x y : ℤ) (h : cwalk w x y) : cwalk w (-2 * wsg w * wC w - x) (-y) := by
  obtain ⟨x'', h''⟩ := cwalk_back w (-y)
  have e := (word_mirror w x x'' y (-y) h h'').1 rfl
  have e2 : x'' = -2 * wsg w * wC w - x := by linear_combination e
  rw [← e2]
  exact h''

theorem mirror_start_shift (w : List ℤ) (x y : ℤ) (h : cwalk w x y) :
    -2 * wsg w * wC w - x = x - 2 * wsg w * wS w * y := by
  have h1 := cwalk_affine w x y h
  have hsq := wsg_sq w
  linear_combination 2 * wsg w * h1 + 2 * x * hsq

theorem two_word_line (w w' : List ℤ) (x x'' y : ℤ) (h : cwalk w x y) (h' : cwalk w' x'' (-y)) :
    wsg w * wS w' * x + wsg w' * wS w * x'' = -(wS w' * wC w + wS w * wC w') := by
  have h1 := cwalk_affine w x y h
  have h2 := cwalk_affine w' x'' (-y) h'
  linear_combination (-wS w') * h1 + (-wS w) * h2

theorem wsg_abs (w : List ℤ) : |wsg w| = 1 := by
  induction w with
  | nil => simp [wsg]
  | cons k w ih => simp only [wsg, abs_neg, ih]

theorem wC_lt (w : List ℤ) : |wC w| < |wS w| := by
  induction w with
  | nil => simp [wC, wS]
  | cons k w ih =>
    simp only [wC, wS]
    have hk : |k| < |1 - 6 * k| := by
      rcases abs_cases k with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
        rcases abs_cases (1 - 6 * k) with ⟨h3, h4⟩ | ⟨h3, h4⟩ <;> rw [h1, h3] <;> omega
    have h1 : |-wsg w * k + (1 - 6 * k) * wC w| ≤ |k| + |1 - 6 * k| * |wC w| := by
      calc _ ≤ |-wsg w * k| + |(1 - 6 * k) * wC w| := abs_add_le _ _
        _ = |k| + |1 - 6 * k| * |wC w| := by rw [abs_mul, abs_mul, abs_neg, wsg_abs, one_mul]
    have h2 : |1 - 6 * k| * |wC w| ≤ |1 - 6 * k| * (|wS w| - 1) :=
      mul_le_mul_of_nonneg_left (Int.le_sub_one_iff.mpr ih) (abs_nonneg _)
    rw [abs_mul]
    linarith

theorem coprime_twelve (k : ℤ) : IsCoprime (1 - 6 * k) 12 := ⟨1 - 6 * k, k - 3 * k ^ 2, by ring⟩

theorem align_depth0_N {Y ps t q kq : ℤ} (hq : q = 2 - ps) (hk : q = 1 - 6 * kq)
    (hu : -(Y - 1) = ps * (1 - 6 * t)) : q ∣ Y + 1 ↔ q ∣ t := by
  have e : Y + 1 = 12 * t + q * (1 - 6 * t) := by linear_combination (6 * t - 1) * hq - hu
  have hc : IsCoprime q 12 := by rw [hk]; exact coprime_twelve kq
  rw [e, dvd_add_left (dvd_mul_right q _)]
  exact ⟨fun h => hc.dvd_of_dvd_mul_left h, fun h => h.mul_left 12⟩

theorem align_depth0_N' {Y ps t q kq : ℤ} (hq : q = 2 - ps) (hk : q = 1 - 6 * kq)
    (hu : Y + 1 = ps * (1 - 6 * t)) : q ∣ Y - 1 ↔ q ∣ t := by
  have e : Y - 1 = -(12 * t + q * (1 - 6 * t)) := by linear_combination (1 - 6 * t) * hq + hu
  have hc : IsCoprime q 12 := by rw [hk]; exact coprime_twelve kq
  rw [e, dvd_neg, dvd_add_left (dvd_mul_right q _)]
  exact ⟨fun h => hc.dvd_of_dvd_mul_left h, fun h => h.mul_left 12⟩

end LineS
