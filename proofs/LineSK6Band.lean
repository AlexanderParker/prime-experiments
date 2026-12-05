import Mathlib

/-!
# Line S, K6: the fixed columns of a band (B1 of session 56)

A band `(y1, y2]`, `y1 ≤ y2`; a length `L` below the square of every prime above `y2` (that is,
`L < nextprime(y2)^2`).  A number `n` is band-free when no prime of the band divides it, and
`y1`-smooth when every prime factor is at most `y1`.

* `band_factor`: a band-free `n` with `1 ≤ n ≤ L` is `y1`-smooth, or `s * t` with `s` `y1`-smooth and
  `t` one prime above `y2`.
* `band_unique`: the factorisation `s * t` is unique.
* `band_count`: one tooth, the count identity
  `C = Ψ(L, y1) + Σ_(s ≤ L, y1-smooth) #{primes t in (y2, L / s]}`,
  the written form `Ψ(L, y1) + Σ_(s ≤ L / y2) (π(L / s) - π(y2))` with the difference of the prime counts
  written as the count of the primes in `(y2, L / s]`.
* `band_twin`: two teeth: for `6 L + 1` below the square of every prime above `y2`, each of
  `6 n - 1`, `6 n + 1` (`1 ≤ n ≤ L`) that is band-free is `y1`-smooth or `s * t` with `t` one prime
  above `y2`.

Prior art: the Dickman–de Bruijn count `Ψ`; Buchstab's identity.
-/

open Finset

namespace LineS

def Smooth (y n : ℕ) : Prop := ∀ p, p.Prime → p ∣ n → p ≤ y

def BandFree (y1 y2 n : ℕ) : Prop := ∀ p, p.Prime → p ∣ n → ¬ (y1 < p ∧ p ≤ y2)

open scoped Classical in
theorem band_factor (y1 y2 L n : ℕ) (hL : ∀ p, p.Prime → y2 < p → L < p ^ 2) (hn1 : 1 ≤ n)
    (hnL : n ≤ L) (hb : BandFree y1 y2 n) :
    Smooth y1 n ∨ ∃ s t, n = s * t ∧ Smooth y1 s ∧ t.Prime ∧ y2 < t := by
  by_cases hs : Smooth y1 n
  · exact Or.inl hs
  right
  unfold Smooth at hs
  push_neg at hs
  obtain ⟨t, ht, htn, hty⟩ := hs
  have hty2 : y2 < t := by
    by_contra h
    exact hb t ht htn ⟨hty, by omega⟩
  obtain ⟨s, rfl⟩ := htn
  refine ⟨s, t, by ring, ?_, ht, hty2⟩
  intro r hr hrs
  by_contra hry
  push_neg at hry
  have hry2 : y2 < r := by
    by_contra h
    exact hb r hr (Dvd.dvd.mul_left hrs t) ⟨hry, by omega⟩
  have hs0 : 0 < s := by
    rcases Nat.eq_zero_or_pos s with h | h
    · subst h; simp at hn1
    · exact h
  have hrs' : r ≤ s := Nat.le_of_dvd hs0 hrs
  have h1 : t * r ≤ t * s := Nat.mul_le_mul_left t hrs'
  have h2 : L < t * r := by
    rcases le_total t r with h | h
    · have := hL t ht hty2
      calc L < t ^ 2 := this
        _ = t * t := by ring
        _ ≤ t * r := Nat.mul_le_mul_left t h
    · have := hL r hr hry2
      calc L < r ^ 2 := this
        _ = r * r := by ring
        _ ≤ t * r := Nat.mul_le_mul_right r h
  omega

theorem band_unique (y1 : ℕ) (s t s' t' : ℕ) (hs : Smooth y1 s) (hs' : Smooth y1 s') (ht : t.Prime)
    (ht' : t'.Prime) (hty : y1 < t) (hty' : y1 < t') (h : s * t = s' * t') : s = s' ∧ t = t' := by
  have hdvd : t ∣ s' * t' := ⟨s, by rw [← h]; ring⟩
  rcases (Nat.Prime.dvd_mul ht).mp hdvd with h1 | h1
  · exact absurd (hs' t ht h1) (by omega)
  · have htt : t = t' := (Nat.prime_dvd_prime_iff_eq ht ht').mp h1
    subst htt
    exact ⟨Nat.eq_of_mul_eq_mul_right ht.pos h, rfl⟩

theorem not_smooth_mul (y1 s t : ℕ) (ht : t.Prime) (hty : y1 < t) : ¬ Smooth y1 (s * t) := by
  intro h
  have := h t ht (dvd_mul_left t s)
  omega

open scoped Classical in
/-- The count identity of a band, one tooth. -/
theorem band_count (y1 y2 L : ℕ) (hy : y1 ≤ y2) (hL : ∀ p, p.Prime → y2 < p → L < p ^ 2) :
    ((Icc 1 L).filter (BandFree y1 y2)).card
      = ((Icc 1 L).filter (Smooth y1)).card
        + ∑ s ∈ (Icc 1 L).filter (Smooth y1), ((Ioc y2 (L / s)).filter Nat.Prime).card := by
  set A := (Icc 1 L).filter (Smooth y1)
  set Pairs := A.sigma (fun s => (Ioc y2 (L / s)).filter Nat.Prime)
  have hpairs : Pairs.card = ∑ s ∈ A, ((Ioc y2 (L / s)).filter Nat.Prime).card := Finset.card_sigma _ _
  rw [← hpairs]
  set B := Pairs.image (fun x => x.1 * x.2)
  have hinj : Set.InjOn (fun x : (_ : ℕ) × ℕ => x.1 * x.2) Pairs := by
    intro x hx y hy hxy
    simp only [Pairs, Finset.coe_sigma, Set.mem_sigma_iff, Finset.mem_coe, Finset.mem_filter,
      Finset.mem_Icc, Finset.mem_Ioc, A] at hx hy
    have := band_unique y1 x.1 x.2 y.1 y.2 hx.1.2 hy.1.2 hx.2.2 hy.2.2 (by omega) (by omega) hxy
    exact Sigma.ext this.1 (heq_of_eq this.2)
  have hBcard : B.card = Pairs.card := Finset.card_image_of_injOn hinj
  have hdisj : Disjoint A B := by
    rw [Finset.disjoint_left]
    intro n hnA hnB
    obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hnB
    simp only [Pairs, Finset.mem_sigma, Finset.mem_filter, Finset.mem_Ioc] at hx
    simp only [A, Finset.mem_filter] at hnA
    exact not_smooth_mul y1 x.1 x.2 hx.2.2 (by omega) hnA.2
  have hunion : (Icc 1 L).filter (BandFree y1 y2) = A ∪ B := by
    ext n
    simp only [Finset.mem_filter, Finset.mem_Icc, Finset.mem_union, A, B, Finset.mem_image, Pairs,
      Finset.mem_sigma, Finset.mem_Ioc]
    constructor
    · rintro ⟨⟨h1, h2⟩, hb⟩
      rcases band_factor y1 y2 L n hL h1 h2 hb with hs | ⟨s, t, rfl, hs, ht, hty⟩
      · exact Or.inl ⟨⟨h1, h2⟩, hs⟩
      · right
        have hs0 : 0 < s := Nat.pos_of_ne_zero (by rintro rfl; simp at h1)
        have hsL : s ≤ L := by
          have := Nat.le_mul_of_pos_right s ht.pos
          omega
        have htL : t ≤ L / s := by rw [Nat.le_div_iff_mul_le hs0, mul_comm]; exact h2
        exact ⟨⟨s, t⟩, ⟨⟨⟨hs0, hsL⟩, hs⟩, ⟨hty, htL⟩, ht⟩, rfl⟩
    · rintro (⟨⟨h1, h2⟩, hs⟩ | ⟨x, ⟨⟨⟨hx1, hx2⟩, hxs⟩, ⟨hxy, hxL⟩, hxp⟩, rfl⟩)
      · refine ⟨⟨h1, h2⟩, ?_⟩
        intro p hp hd hb
        have := hs p hp hd
        omega
      · have hx0 : 0 < x.1 := by omega
        have hmul : x.2 * x.1 ≤ L := (Nat.le_div_iff_mul_le hx0).mp hxL
        refine ⟨⟨Nat.mul_pos hx0 hxp.pos, by rw [mul_comm]; exact hmul⟩, ?_⟩
        intro p hp hd hb
        rcases (Nat.Prime.dvd_mul hp).mp hd with h | h
        · have := hxs p hp h; omega
        · have := (Nat.prime_dvd_prime_iff_eq hp hxp).mp h
          omega
  rw [hunion, Finset.card_union_of_disjoint hdisj, hBcard]

/-- Two teeth: each band-free number `6 n ∓ 1` with `1 ≤ n ≤ L` is `y1`-smooth or a `y1`-smooth
number times one prime above `y2`, when `6 L + 1` is below the square of every prime above `y2`. -/
theorem band_twin (y1 y2 L n : ℕ) (hL : ∀ p, p.Prime → y2 < p → 6 * L + 1 < p ^ 2) (hn1 : 1 ≤ n)
    (hnL : n ≤ L) (N : ℕ) (hN : N = 6 * n - 1 ∨ N = 6 * n + 1) (hb : BandFree y1 y2 N) :
    Smooth y1 N ∨ ∃ s t, N = s * t ∧ Smooth y1 s ∧ t.Prime ∧ y2 < t := by
  apply band_factor y1 y2 (6 * L + 1) N hL _ _ hb
  · rcases hN with rfl | rfl <;> omega
  · rcases hN with rfl | rfl <;> omega

end LineS
