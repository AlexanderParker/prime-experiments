import LineSK63Word

/-!
# Line S, K64: mirror walks of the two legs meeting on one twin column

Level value `Y = T^k X = 6 m`, left leg `N = Y - 1`, right leg `N' = Y + 1`. A walk with word `w` from the column `x`
lands on the column `y`; its last row is `1 - 6y` and its end member is `1 + 6y`.

* `mirror_align`: two walks with the same word, one from a row of the left leg landing on `y`, one from a row of the
  right leg landing on `-y`: the column `y` carries `1 + 6y` as a row of `N'` and `1 - 6y` as a row of `N` iff
  `1 + 6y ∣ 2 - wE c` and `1 - 6y ∣ wE c' - 2`.
* `member_coprime`, `tooth_law`, `tooth_column`, `walk_tooth`: that joint condition is
  `(1 + 6y)(1 - 6y) ∣ Y - 6y`, that is `(1 + 6y)(1 - 6y) ∣ m - y`: the level column lies on the tooth of `y`. The word,
  the start rows and the cofactors drop out.
* `tooth_cross`: on the tooth `m - y = j (1 + 6y)(1 - 6y)` each leg's cofactor column at its member is `j` times the
  other member: `-N = (1 - 6y)(1 - 6 j (1 + 6y))`, `N' = (1 + 6y)(1 - 6 (-j (1 - 6y)))`.
* `tooth_size`: off the level pair (`m ≠ y`) a tooth landing has `36 y^2 - 1 ≤ |m - y|`.
* `center_walk`, `mirror_center`: the walk with word `w` from the center column `-wsg wC` lands on column `0`, and a
  mirrored pair starts at `-wsg wC ± wsg wS y`.
* `cwalk_swap`: a walk landing on `y` followed by the two-cycle step `0` lands on `-y`.
* `leg_cplus`, `leg_cplus'`, `leg_arrow_N`, `leg_arrow_N'`, `leg_bridge_N`, `leg_bridge_N'`: the left leg as a whole
  sits at the column `m` (signed number `1 - 6m = -N`) and its arrows are the rows of `N'`; the right leg sits at the
  column `-m` and its arrows are the rows of `N`. Every walk from a row of one leg extends by one step to a walk from
  the whole other leg (the bridge; a walk of prime rows when that leg is prime).
-/

namespace LineS

theorem mirror_align (w : List ℤ) {x x' y t t' Y ps ps' : ℤ} (h : cwalk w x y) (h' : cwalk w x' (-y))
    (hp : ps = 1 - 6 * x) (hp' : ps' = 1 - 6 * x') (hu : -(Y - 1) = ps * (1 - 6 * t))
    (hu' : Y + 1 = ps' * (1 - 6 * t')) :
    ((1 + 6 * y) ∣ Y + 1 ∧ (1 - 6 * y) ∣ Y - 1) ↔
      ((1 + 6 * y) ∣ 2 - wE w * (1 - 6 * t) ∧ (1 - 6 * y) ∣ wE w * (1 - 6 * t') - 2) := by
  have a := align_word_N w h hp hu
  have b := align_word_N' w h' hp' hu'
  rw [show (1 + 6 * -y) = 1 - 6 * y by ring] at b
  rw [a, b]

theorem member_coprime (y : ℤ) : IsCoprime (1 + 6 * y) (1 - 6 * y) :=
  ⟨1 - 3 * y, -3 * y, by ring⟩

theorem tooth_law (Y y : ℤ) :
    ((1 + 6 * y) ∣ Y + 1 ∧ (1 - 6 * y) ∣ Y - 1) ↔ (1 + 6 * y) * (1 - 6 * y) ∣ Y - 6 * y := by
  constructor
  · rintro ⟨⟨b, hb⟩, ⟨d, hd⟩⟩
    exact (member_coprime y).mul_dvd ⟨b - 1, by linear_combination hb⟩ ⟨d + 1, by linear_combination hd⟩
  · rintro ⟨a, ha⟩
    exact ⟨⟨a * (1 - 6 * y) + 1, by linear_combination ha⟩, ⟨a * (1 + 6 * y) - 1, by linear_combination ha⟩⟩

theorem tooth_column {Y m : ℤ} (hY : Y = 6 * m) (y : ℤ) :
    ((1 + 6 * y) ∣ Y + 1 ∧ (1 - 6 * y) ∣ Y - 1) ↔ (1 + 6 * y) * (1 - 6 * y) ∣ m - y := by
  rw [tooth_law, show Y - 6 * y = 6 * (m - y) by rw [hY]; ring]
  have hc : IsCoprime ((1 + 6 * y) * (1 - 6 * y)) 6 := ⟨1, 6 * y ^ 2, by ring⟩
  exact ⟨fun h => hc.dvd_of_dvd_mul_left h, fun h => h.mul_left 6⟩

theorem walk_tooth (w : List ℤ) {x x' y t t' Y ps ps' : ℤ} (h : cwalk w x y) (h' : cwalk w x' (-y))
    (hp : ps = 1 - 6 * x) (hp' : ps' = 1 - 6 * x') (hu : -(Y - 1) = ps * (1 - 6 * t))
    (hu' : Y + 1 = ps' * (1 - 6 * t')) :
    ((1 + 6 * y) ∣ 2 - wE w * (1 - 6 * t) ∧ (1 - 6 * y) ∣ wE w * (1 - 6 * t') - 2) ↔
      (1 + 6 * y) * (1 - 6 * y) ∣ Y - 6 * y :=
  (mirror_align w h h' hp hp' hu hu').symm.trans (tooth_law Y y)

theorem tooth_cross {Y m y j : ℤ} (hY : Y = 6 * m) (hj : m - y = j * ((1 + 6 * y) * (1 - 6 * y))) :
    -(Y - 1) = (1 - 6 * y) * (1 - 6 * (j * (1 + 6 * y))) ∧
      Y + 1 = (1 + 6 * y) * (1 - 6 * (-(j * (1 - 6 * y)))) := by
  constructor
  · linear_combination (-1 : ℤ) * hY + (-6 : ℤ) * hj
  · linear_combination hY + 6 * hj

theorem tooth_size {m y : ℤ} (hd : (1 + 6 * y) * (1 - 6 * y) ∣ m - y) (hne : m ≠ y) :
    36 * y ^ 2 - 1 ≤ |m - y| := by
  have h1 : |(1 + 6 * y) * (1 - 6 * y)| ∣ |m - y| := (abs_dvd_abs _ _).2 hd
  have h2 : |(1 + 6 * y) * (1 - 6 * y)| ≤ |m - y| := Int.le_of_dvd (abs_pos.2 (sub_ne_zero.2 hne)) h1
  have h3 : 36 * y ^ 2 - 1 ≤ |(1 + 6 * y) * (1 - 6 * y)| := by
    calc 36 * y ^ 2 - 1 = -((1 + 6 * y) * (1 - 6 * y)) := by ring
      _ ≤ _ := neg_le_abs _
  linarith

theorem center_walk (w : List ℤ) : cwalk w (-(wsg w * wC w)) 0 := by
  obtain ⟨x0, hx0⟩ := cwalk_back w 0
  have e := cwalk_affine w x0 0 hx0
  have hsq := wsg_sq w
  have hx : x0 = -(wsg w * wC w) := by linear_combination (-wsg w) * e + (-x0) * hsq
  rw [← hx]
  exact hx0

theorem mirror_center (w : List ℤ) {x x' y : ℤ} (h : cwalk w x y) (h' : cwalk w x' (-y)) :
    x = -(wsg w * wC w) + wsg w * wS w * y ∧ x' = -(wsg w * wC w) - wsg w * wS w * y := by
  have h1 := cwalk_affine w x y h
  have h2 := cwalk_affine w x' (-y) h'
  have hsq := wsg_sq w
  constructor
  · linear_combination (-wsg w) * h1 + (-x) * hsq
  · linear_combination (-wsg w) * h2 + (-x') * hsq

theorem cwalk_swap (w : List ℤ) {x y : ℤ} (h : cwalk w x y) : cwalk (w ++ [0]) x (-y) := by
  refine (cwalk_append w [0] x (-y)).2 ⟨y, h, ?_⟩
  simp only [cwalk]
  exact ⟨-y, by unfold cplus; ring, rfl⟩

theorem leg_cplus {Y m k z : ℤ} (hY : Y = 6 * m) (h : Y + 1 = (1 - 6 * k) * (1 - 6 * z)) : cplus k z = -m := by
  unfold cplus
  have h6 : (6 : ℤ) * (k + z - 6 * k * z) = 6 * (-m) := by linear_combination h - hY
  exact mul_left_cancel₀ (by norm_num) h6

theorem leg_cplus' {Y m k z : ℤ} (hY : Y = 6 * m) (h : -(Y - 1) = (1 - 6 * k) * (1 - 6 * z)) :
    cplus k z = -(-m) := by
  unfold cplus
  have h6 : (6 : ℤ) * (k + z - 6 * k * z) = 6 * (-(-m)) := by linear_combination h + hY
  exact mul_left_cancel₀ (by norm_num) h6

theorem leg_arrow_N {Y m k z : ℤ} (hY : Y = 6 * m) (h : Y + 1 = (1 - 6 * k) * (1 - 6 * z)) : cwalk [k] m z :=
  ⟨z, leg_cplus hY h, rfl⟩

theorem leg_arrow_N' {Y m k z : ℤ} (hY : Y = 6 * m) (h : -(Y - 1) = (1 - 6 * k) * (1 - 6 * z)) :
    cwalk [k] (-m) z :=
  ⟨z, leg_cplus' hY h, rfl⟩

theorem leg_bridge_N (w : List ℤ) {Y m k z y : ℤ} (hY : Y = 6 * m) (h : Y + 1 = (1 - 6 * k) * (1 - 6 * z))
    (hw : cwalk w z y) : cwalk (k :: w) m y :=
  ⟨z, leg_cplus hY h, hw⟩

theorem leg_bridge_N' (w : List ℤ) {Y m k z y : ℤ} (hY : Y = 6 * m) (h : -(Y - 1) = (1 - 6 * k) * (1 - 6 * z))
    (hw : cwalk w z y) : cwalk (k :: w) (-m) y :=
  ⟨z, leg_cplus' hY h, hw⟩

end LineS
