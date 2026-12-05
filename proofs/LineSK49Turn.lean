import LineSK48Mirror

/-!
# Line S, K49: the turn against one row's replay

The leg line: column `j` holds `6 j - 1`; the turn `M_0` sends `j` to `-j`, the number `x` to `-x - 2`.  Row `r`'s
replay: the tooth `m` sits at column `k_r + r* m` and holds `r* (6 m - 1)`, with `r* = 1 - 6 k_r`.

* `own_turn`, `own_turn_lands`, `own_turn_zero`: the turn sends row `p`'s own column into row `r`'s replay iff
  `r ∣ p* - 2`, at the tooth `m` with `p* = 2 + r* (6 m - 1)`; `m = 0` iff `p* + r* = 2`.
* `partner_never`, `partner_index`, `index_tooth`, `partner_strike`: a row dividing the multiplier never strikes the
  turn partner; a row `r` with `r ∣ u w - 1` strikes it exactly where it strikes the mirror with index `w`, the tooth
  `m ≡ a - h w`.
* `openc_umul`, `cofactor_pair`, `turn_pair`: the cofactor pair `(x, -u x - 2)` has the open pattern of the mirror with
  index `τ`, `τ ≡ 1/u` at the rows not dividing `u` and `τ ≡ 0` at the rows dividing `u`; for `u` with no row up to
  the cut the tooth pair `(u x, -u x - 2)` has the same pattern.
* `index_exists`: for `u ≡ 1 (mod 6)` with no row up to the cut there is an integer `s` with every row dividing
  `u (3 s + 1) - 1`.
* `home_aligned`, `home_inverse`: home is aligned about the index `t` iff no row divides `2 t - 1`; with `t w ≡ 1`
  this is `2 - w`.
* `link_line`, `link_iff`, `link_defect`, `link_base`, `link_step`, `coprime_rows`, `link_halves`, `no_both`: the
  link between two replays.
* `split_exists`, `split_unique`, `sign_fix`, `cofactor_leg`: the split of a number across the cut.
* `openc_congr`, `carry_mod`: the carry on alignment sets modulo the rows.
-/

namespace LineS

theorem own_turn {ps rs kp kr m : ℤ} (hp : ps = 1 - 6 * kp) (hr : rs = 1 - 6 * kr) :
    -kp = kr + rs * m ↔ ps = 2 + rs * (6 * m - 1) := by
  have e : rs * (6 * m - 1) = 6 * (rs * m) - rs := by ring
  rw [e]
  generalize rs * m = w
  omega

theorem own_turn_lands {r : ℕ} {ps rs kp kr : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (hrs : rs.natAbs = r)
    (hp : ps = 1 - 6 * kp) (hk : rs = 1 - 6 * kr) :
    (r : ℤ) ∣ ps - 2 ↔ ∃ m, -kp = kr + rs * m := by
  constructor
  · intro h
    have e : 6 * (-kp) - 1 = ps - 2 := by omega
    exact comb_is_carry hr h5 hrs hk (by rw [e]; exact h)
  · rintro ⟨m, hm⟩
    have e := (own_turn hp hk).mp hm
    have hpu : (r : ℤ) ∣ rs := Int.natCast_dvd.mpr (by simp [hrs])
    rw [e, show 2 + rs * (6 * m - 1) - 2 = rs * (6 * m - 1) by ring]
    exact dvd_mul_of_dvd_left hpu _

theorem own_turn_zero {ps rs kp kr : ℤ} (hp : ps = 1 - 6 * kp) (hr : rs = 1 - 6 * kr) :
    -kp = kr ↔ ps + rs = 2 := by
  omega

theorem partner_never {r : ℕ} {u : ℤ} (h5 : 5 ≤ r) (hu : (r : ℤ) ∣ u) (x : ℤ) :
    ¬ (r : ℤ) ∣ -(u * x) - 2 := by
  intro h
  have h2 : (r : ℤ) ∣ 2 := by
    have := dvd_sub (dvd_neg.mpr (dvd_mul_of_dvd_left hu x)) h
    rwa [show -(u * x) - (-(u * x) - 2) = (2 : ℤ) by ring] at this
  have := Int.le_of_dvd (by norm_num) h2
  omega

theorem index_tooth {r : ℕ} {a h w : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (ha : (r : ℤ) ∣ 6 * a - 1)
    (hh : (r : ℤ) ∣ 3 * h - 1) (m : ℤ) :
    (r : ℤ) ∣ -(6 * m - 1) - 2 * w ↔ (r : ℤ) ∣ m - (a - h * w) := by
  have e : -(6 * m - 1) - 2 * w =
      -(6 * (m - (a - h * w))) + (2 * w * (3 * h - 1) - (6 * a - 1)) := by ring
  rw [e, dvd_add_left (dvd_sub (dvd_mul_of_dvd_right hh _) ha), dvd_neg]
  exact six_mul_iff hr h5 _

theorem not_dvd_of_unit {r : ℕ} {u w : ℤ} (hr : r.Prime) (hw : (r : ℤ) ∣ u * w - 1) : ¬ (r : ℤ) ∣ u := by
  intro h
  have h1 : (r : ℤ) ∣ 1 := by
    have := dvd_sub (dvd_mul_of_dvd_left h w) hw
    rwa [show u * w - (u * w - 1) = (1 : ℤ) by ring] at this
  have := Int.eq_one_of_dvd_one (by positivity) h1
  have := hr.two_le
  omega

theorem partner_index {r : ℕ} {u w : ℤ} (hr : r.Prime) (hw : (r : ℤ) ∣ u * w - 1) (x : ℤ) :
    (r : ℤ) ∣ -(u * x) - 2 ↔ (r : ℤ) ∣ -x - 2 * w := by
  have hu := not_dvd_of_unit hr hw
  have e : -(u * x) - 2 = u * (-x - 2 * w) + 2 * (u * w - 1) := by ring
  rw [e, dvd_add_left (dvd_mul_of_dvd_right hw 2)]
  constructor
  · intro h
    rcases (Nat.prime_iff_prime_int.mp hr).dvd_or_dvd h with h' | h'
    · exact absurd h' hu
    · exact h'
  · intro h
    exact dvd_mul_of_dvd_right h u

theorem partner_strike {r : ℕ} {u w a h : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (hw : (r : ℤ) ∣ u * w - 1)
    (ha : (r : ℤ) ∣ 6 * a - 1) (hh : (r : ℤ) ∣ 3 * h - 1) (m : ℤ) :
    (r : ℤ) ∣ -(u * (6 * m - 1)) - 2 ↔ (r : ℤ) ∣ m - (a - h * w) := by
  rw [partner_index hr hw]
  exact index_tooth hr h5 ha hh m

theorem openc_umul {c : ℕ} {u : ℤ} (hu : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ (r : ℤ) ∣ u) (x : ℤ) :
    openc c (u * x).natAbs ↔ openc c x.natAbs := by
  constructor
  · intro h r hr h5 hc hd
    apply h r hr h5 hc
    rw [Int.natAbs_mul]
    exact Dvd.dvd.mul_left hd _
  · intro h r hr h5 hc hd
    apply h r hr h5 hc
    have hd' : (r : ℤ) ∣ u * x := Int.natCast_dvd.mpr hd
    rcases (Nat.prime_iff_prime_int.mp hr).dvd_or_dvd hd' with h' | h'
    · exact absurd h' (hu r hr h5 hc)
    · exact Int.natCast_dvd.mp h'

theorem cofactor_pair {c : ℕ} {v tau : ℤ}
    (h : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c →
      ((r : ℤ) ∣ v ∧ (r : ℤ) ∣ tau) ∨ (r : ℤ) ∣ v * tau - 1) (x : ℤ) :
    (openc c x.natAbs ∧ openc c (-(v * x) - 2).natAbs) ↔
      (openc c x.natAbs ∧ openc c (-x - 2 * tau).natAbs) := by
  have key : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ (r : ℤ) ∣ x →
      ((r : ℤ) ∣ -(v * x) - 2 ↔ (r : ℤ) ∣ -x - 2 * tau) := by
    intro r hr h5 hc hx
    rcases h r hr h5 hc with ⟨hv, ht⟩ | hw
    · constructor
      · intro hd
        exact absurd hd (partner_never h5 hv x)
      · intro hd
        exfalso
        apply hx
        have := dvd_add hd (dvd_mul_of_dvd_right ht 2)
        rwa [show -x - 2 * tau + 2 * tau = -x by ring, dvd_neg] at this
    · exact partner_index hr hw x
  constructor
  · rintro ⟨hx, hy⟩
    refine ⟨hx, fun r hr h5 hc hd => hy r hr h5 hc ?_⟩
    have hx' : ¬ (r : ℤ) ∣ x := fun h' => hx r hr h5 hc (Int.natCast_dvd.mp h')
    exact Int.natCast_dvd.mp ((key r hr h5 hc hx').mpr (Int.natCast_dvd.mpr hd))
  · rintro ⟨hx, hy⟩
    refine ⟨hx, fun r hr h5 hc hd => hy r hr h5 hc ?_⟩
    have hx' : ¬ (r : ℤ) ∣ x := fun h' => hx r hr h5 hc (Int.natCast_dvd.mp h')
    exact Int.natCast_dvd.mp ((key r hr h5 hc hx').mp (Int.natCast_dvd.mpr hd))

theorem turn_pair {c : ℕ} {u t : ℤ} (h : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r : ℤ) ∣ u * t - 1)
    (x : ℤ) :
    (openc c (u * x).natAbs ∧ openc c (-(u * x) - 2).natAbs) ↔
      (openc c x.natAbs ∧ openc c (-x - 2 * t).natAbs) := by
  have hu : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ (r : ℤ) ∣ u :=
    fun r hr h5 hc => not_dvd_of_unit hr (h r hr h5 hc)
  rw [openc_umul hu x]
  exact cofactor_pair (fun r hr h5 hc => Or.inr (h r hr h5 hc)) x

theorem index_exists {c : ℕ} {u : ℤ} (hu6 : u % 6 = 1)
    (hu : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ (r : ℤ) ∣ u) :
    ∃ s : ℤ, ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r : ℤ) ∣ u * (3 * s + 1) - 1 := by
  classical
  have hcopP : IsCoprime u (∏ r ∈ (Finset.range (c + 1)).filter (fun r => r.Prime ∧ 5 ≤ r), (r : ℤ)) := by
    apply IsCoprime.prod_right
    intro r hrS
    rw [Finset.mem_filter, Finset.mem_range] at hrS
    exact ((Prime.coprime_iff_not_dvd (Nat.prime_iff_prime_int.mp hrS.2.1)).mpr
      (hu r hrS.2.1 hrS.2.2 (by omega))).symm
  have hcop3 : IsCoprime u 3 := ⟨1, -(2 * (u / 6)), by omega⟩
  obtain ⟨a, b, hab⟩ := hcop3.mul_right hcopP
  have hu' : u = 6 * (u / 6) + 1 := by omega
  have h3 : a - 1 = 3 * (-(b * ∏ r ∈ (Finset.range (c + 1)).filter (fun r => r.Prime ∧ 5 ≤ r), (r : ℤ))
      - 2 * (u / 6) * a) := by
    linear_combination hab - a * hu'
  refine ⟨-(b * ∏ r ∈ (Finset.range (c + 1)).filter (fun r => r.Prime ∧ 5 ≤ r), (r : ℤ)) - 2 * (u / 6) * a,
    fun r hr h5 hc => ?_⟩
  have hmem : r ∈ (Finset.range (c + 1)).filter (fun r => r.Prime ∧ 5 ≤ r) :=
    Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), hr, h5⟩
  have hrP := Finset.dvd_prod_of_mem (fun r : ℕ => (r : ℤ)) hmem
  rw [← h3, show a - 1 + 1 = a by ring]
  have e : u * a - 1 = -(3 * b) * ∏ r ∈ (Finset.range (c + 1)).filter (fun r => r.Prime ∧ 5 ≤ r), (r : ℤ) := by
    linear_combination hab
  rw [e]
  exact dvd_mul_of_dvd_right hrP _

theorem home_aligned (c : ℕ) (t : ℤ) :
    openc c (-(-1) - 2 * t).natAbs ↔ ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ (r : ℤ) ∣ 2 * t - 1 := by
  have e : -(-1) - 2 * t = -(2 * t - 1) := by ring
  rw [e]
  constructor
  · intro h r hr h5 hc hd
    exact h r hr h5 hc (Int.natCast_dvd.mp (dvd_neg.mpr hd))
  · intro h r hr h5 hc hd
    exact h r hr h5 hc (dvd_neg.mp (Int.natCast_dvd.mpr hd))

theorem home_inverse {r : ℕ} {t w : ℤ} (hr : r.Prime) (hw : (r : ℤ) ∣ t * w - 1) :
    (r : ℤ) ∣ 2 * t - 1 ↔ (r : ℤ) ∣ 2 - w := by
  have hwn : ¬ (r : ℤ) ∣ w := not_dvd_of_unit hr (by rw [show w * t - 1 = t * w - 1 by ring]; exact hw)
  have e : w * (2 * t - 1) = 2 * (t * w - 1) + (2 - w) := by ring
  constructor
  · intro h
    have := dvd_mul_of_dvd_right h w
    rwa [e, dvd_add_right (dvd_mul_of_dvd_right hw 2)] at this
  · intro h
    have h2 : (r : ℤ) ∣ w * (2 * t - 1) := by
      rw [e]
      exact dvd_add (dvd_mul_of_dvd_right hw 2) h
    rcases (Nat.prime_iff_prime_int.mp hr).dvd_or_dvd h2 with h' | h'
    · exact absurd h' hwn
    · exact h'

theorem link_line {rs rs' kr kr' m m' : ℤ} :
    (kr + rs * m = -(kr' + rs' * m')) ↔ rs * m + rs' * m' = -(kr + kr') := by
  constructor <;> intro h <;> linarith

theorem link_iff {rs rs' kr kr' m m' : ℤ} (hr : rs = 1 - 6 * kr) (hr' : rs' = 1 - 6 * kr') :
    (kr + rs * m = -(kr' + rs' * m')) ↔ rs * (6 * m - 1) + rs' * (6 * m' - 1) = -2 := by
  have e : rs * (6 * m - 1) + rs' * (6 * m' - 1) = 6 * (rs * m) + 6 * (rs' * m') - rs - rs' := by ring
  rw [e]
  generalize rs * m = w
  generalize rs' * m' = w'
  omega

theorem link_defect {rs rs' kr kr' : ℤ} (hr : rs = 1 - 6 * kr) (hr' : rs' = 1 - 6 * kr') :
    6 * (-(kr + kr')) = rs + rs' - 2 := by
  omega

theorem link_base {rs rs' kr kr' : ℤ} (hr : rs = 1 - 6 * kr) (hr' : rs' = 1 - 6 * kr') :
    -(kr + kr') = 0 ↔ rs + rs' = 2 := by
  omega

theorem link_step {rs rs' m m' n n' D : ℤ} (hco : IsCoprime rs rs') (hrs' : rs' ≠ 0)
    (h1 : rs * m + rs' * m' = D) (h2 : rs * n + rs' * n' = D) :
    ∃ z, n = m + rs' * z ∧ n' = m' - rs * z := by
  have e : rs * (n - m) = rs' * (m' - n') := by linarith
  have hd : rs' ∣ rs * (n - m) := ⟨m' - n', e⟩
  obtain ⟨z, hz⟩ := hco.symm.dvd_of_dvd_mul_left hd
  have e2 : rs' * (m' - n') = rs' * (rs * z) := by
    rw [← e, hz]
    ring
  have e3 := mul_left_cancel₀ hrs' e2
  exact ⟨z, by linarith, by linarith⟩

theorem coprime_rows {r r' : ℕ} {rs rs' : ℤ} (hr : r.Prime) (hr' : r'.Prime) (hne : r ≠ r')
    (hrs : rs.natAbs = r) (hrs' : rs'.natAbs = r') : IsCoprime rs rs' := by
  rw [Int.isCoprime_iff_gcd_eq_one, Int.gcd_eq_natAbs, hrs, hrs']
  exact (Nat.coprime_primes hr hr').mpr hne

theorem link_halves {rs rs' m m' D : ℤ} (h : rs * m + rs' * m' = D) :
    rs' ∣ rs * m - D ∧ rs ∣ rs' * m' - D :=
  ⟨⟨-m', by linarith⟩, ⟨-m, by linarith⟩⟩

theorem no_both {r : ℕ} {X Y : ℤ} (h5 : 5 ≤ r) (h : X + Y = -2) : ¬ ((r : ℤ) ∣ X ∧ (r : ℤ) ∣ Y) := by
  rintro ⟨hX, hY⟩
  have h2 : (r : ℤ) ∣ 2 := by
    have := dvd_neg.mpr (dvd_add hX hY)
    rwa [h, show -(-2 : ℤ) = 2 by norm_num] at this
  have := Int.le_of_dvd (by norm_num) h2
  omega

theorem split_exists (c q : ℕ) : ∀ n : ℕ, 0 < n → ∃ v y : ℕ, n = v * y ∧
    (∀ p : ℕ, p.Prime → p ∣ v → c < p ∧ p ≤ q) ∧ (∀ p : ℕ, p.Prime → p ∣ y → ¬ (c < p ∧ p ≤ q)) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn
    by_cases h : ∃ p : ℕ, p.Prime ∧ p ∣ n ∧ c < p ∧ p ≤ q
    · obtain ⟨p, hp, ⟨m, rfl⟩, hcp, hpq⟩ := h
      have hm : 0 < m := Nat.pos_of_ne_zero (by rintro rfl; simp at hn)
      have hlt : m < p * m := by nlinarith [hp.two_le]
      obtain ⟨v, y, rfl, hv, hy⟩ := ih m hlt hm
      refine ⟨p * v, y, by ring, ?_, hy⟩
      intro p' hp' hd
      rcases (Nat.Prime.dvd_mul hp').mp hd with h' | h'
      · rw [(Nat.prime_dvd_prime_iff_eq hp' hp).mp h']
        exact ⟨hcp, hpq⟩
      · exact hv p' hp' h'
    · refine ⟨1, n, by ring, fun p hp hd => ?_, fun p hp hd hpq => h ⟨p, hp, hd, hpq⟩⟩
      have := Nat.le_of_dvd one_pos hd
      have := hp.two_le
      omega

theorem split_unique {c q v y v' y' : ℕ} (h : v * y = v' * y')
    (hv : ∀ p : ℕ, p.Prime → p ∣ v → c < p ∧ p ≤ q) (hy : ∀ p : ℕ, p.Prime → p ∣ y → ¬ (c < p ∧ p ≤ q))
    (hv' : ∀ p : ℕ, p.Prime → p ∣ v' → c < p ∧ p ≤ q)
    (hy' : ∀ p : ℕ, p.Prime → p ∣ y' → ¬ (c < p ∧ p ≤ q)) : v = v' := by
  have c1 : Nat.Coprime v y' := Nat.coprime_of_dvd (fun k hk h1 h2 => hy' k hk h2 (hv k hk h1))
  have c2 : Nat.Coprime v' y := Nat.coprime_of_dvd (fun k hk h1 h2 => hy k hk h2 (hv' k hk h1))
  have d1 : v ∣ v' := c1.dvd_of_dvd_mul_right ⟨y, h.symm⟩
  have d2 : v' ∣ v := c2.dvd_of_dvd_mul_right ⟨y', h⟩
  exact Nat.dvd_antisymm d1 d2

theorem sign_fix {n : ℕ} (h2 : ¬ 2 ∣ n) (h3 : ¬ 3 ∣ n) : ∃ v : ℤ, v.natAbs = n ∧ v % 6 = 1 := by
  rcases (by omega : n % 6 = 1 ∨ n % 6 = 5) with h | h
  · exact ⟨n, by simp, by omega⟩
  · exact ⟨-(n : ℤ), by simp, by omega⟩

theorem cofactor_leg {v X Y : ℤ} (hv : v % 6 = 1) (hX : X % 6 = 5) (h : X = v * Y) : Y % 6 = 5 := by
  have hv' : v = 6 * (v / 6) + 1 := by omega
  have e : X - Y = 6 * ((v / 6) * Y) := by linear_combination h + Y * hv'
  generalize (v / 6) * Y = w at e
  omega

theorem openc_congr {c : ℕ} {n n' : ℤ} (h : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r : ℤ) ∣ n - n') :
    openc c n.natAbs ↔ openc c n'.natAbs := by
  constructor
  · intro ho r hr h5 hc hd
    apply ho r hr h5 hc
    have := dvd_add (h r hr h5 hc) (Int.natCast_dvd.mpr hd)
    rw [show n - n' + n' = n by ring] at this
    exact Int.natCast_dvd.mp this
  · intro ho r hr h5 hc hd
    apply ho r hr h5 hc
    have := dvd_sub (Int.natCast_dvd.mpr hd) (h r hr h5 hc)
    rw [show n - (n - n') = n' by ring] at this
    exact Int.natCast_dvd.mp this

theorem carry_mod {c : ℕ} {u k t j m : ℤ} (hk : u = 1 - 6 * k)
    (hu : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ (r : ℤ) ∣ u)
    (hj : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r : ℤ) ∣ j - (k + u * m)) :
    (openc c (6 * j - 1).natAbs ∧ openc c (-(6 * j - 1) - 2 * (u * t)).natAbs) ↔
      (openc c (6 * m - 1).natAbs ∧ openc c (-(6 * m - 1) - 2 * t).natAbs) := by
  have e1 : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r : ℤ) ∣ (6 * j - 1) - u * (6 * m - 1) := by
    intro r hr h5 hc
    rw [show (6 * j - 1) - u * (6 * m - 1) = 6 * (j - (k + u * m)) by rw [hk]; ring]
    exact dvd_mul_of_dvd_right (hj r hr h5 hc) 6
  have e2 : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c →
      (r : ℤ) ∣ (-(6 * j - 1) - 2 * (u * t)) - u * (-(6 * m - 1) - 2 * t) := by
    intro r hr h5 hc
    rw [show (-(6 * j - 1) - 2 * (u * t)) - u * (-(6 * m - 1) - 2 * t) =
      -((6 * j - 1) - u * (6 * m - 1)) by ring]
    exact dvd_neg.mpr (e1 r hr h5 hc)
  rw [openc_congr e1, openc_congr e2, openc_umul hu, openc_umul hu]

end LineS
