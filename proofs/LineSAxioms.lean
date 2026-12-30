import LineSK1Machine
import LineSK2ThmA
import LineSK3LemmaK
import LineSK4ThmFZ
import LineSK5Step
import LineSK6Band
import LineSK7Identities
import LineSK7RowClosure
import LineSK7EasyRow
import LineSK8Signs
import LineSK9Pairs
import LineSK10AnyRow
import LineSK11Gate
import LineSK12TwinCount
import LineSK13Check
import LineSK14Link
import LineSK15Classes
import LineSK16Coeff
import LineSK17RunE
import LineSK18PairSum
import LineSK19Compose
import LineSK20Chain
import LineSK21Split
import LineSK22Even
import LineSK23DeltaRho
import LineSK24Link
import LineSK25Order
import LineSK26Real
import LineSK27Death
import LineSK28Rigid
import LineSK29Move
import LineSK30Window
import LineSK31Peak
import LineSK32PeakIff
import LineSK33Budget
import MirrorLegs
import LineSK34Legs
import LineSK35Descent
import LineSK36Life
import LineSK37Curve
import LineSK38Cubic
import LineSK39CubeLayer
import LineSK40FourthLayer
import LineSK41Crossing
import LineSK42EighthLayer
import LineSK43LocalSlack
import LineSK44OddLayers
import LineSK45Cut
import LineSK46Sign
import LineSK47Carry
import LineSK48Mirror
import LineSK49Turn
import LineSK50Walk
import LineSK51Up
import LineSK52Climb
import LineSK53Stuck
import LineSK54Tooth
import LineSK55Mirror
import LineSK56Align
import LineSK57Size
import LineSK58Order
import LineSK59Pair
import LineSK60Transfer
import LineSK61Sign
import LineSK62Hand
import LineSK63Word
import LineSK64Meet
import LineSK65Cross
import LineSK66One
import LineSK67Layer
import LineSK68Succ
import LineSK69Basin
import LineSK70Split
import LineSK71Reads
import LineSK72Mirror
import LineSK73Tower
import LineSK74Legs
import LineSK75Chain
import LineSK76Carry
import LineSK77Split
import LineSK78Private
import LineSK79Forest
import LineSK80Split
import LineSK81Dual
import LineSK82Slot
import LineSK83Free
import LineSK84Return
import LineSK85Regime
import LineSK86Window
import LineSK87Cells
import LineSK88Ray
import LineSK89Deep
import LineSK90Base
import LineSK91Floor
import LineSK92Block
import LineSK93Gears
import LineSK94Carry
import LineSK95Period
import LineSK96Sink
import LineSK97Floor
import LineSK98Slot
import LineSK99Reach
import LineSK100Part
import LineSK101Depth
import LineSK102Keep
import LineSK103Shallow
import LineSK104Reach
import LineSK105Deep
import LineSK106Cover
import LineSK107Band
import LineSK108Glue
import LineSK109Window
import LineSK110Tooth
import LineSK111TowerBand
import LineSK112GearMirror
import LineSK113DeepLine
import LineSK114Cap

-- LineSK1Machine: 30 theorems
#print axioms LineS.Ex_congr
#print axioms LineS.Ex_add
#print axioms LineS.Ex_smul
#print axioms LineS.Ex_sub
#print axioms LineS.Ex_sum
#print axioms LineS.Ex_mono
#print axioms LineS.Ex_nonneg
#print axioms LineS.Ex_const
#print axioms LineS.Ex_append
#print axioms LineS.opn_append
#print axioms LineS.Ex_open
#print axioms LineS.X_eq_sum
#print axioms LineS.Ex_X
#print axioms LineS.Ex_class
#print axioms LineS.share_pin
#print axioms LineS.sum_pinned_prod
#print axioms LineS.theorem_A_exact
#print axioms LineS.crt_sum
#print axioms LineS.period_link
#print axioms LineS.mod_cast_eq
#print axioms LineS.dvd_mod_add_iff
#print axioms LineS.dvd_mod_add_iff6
#print axioms LineS.opn_tooth_iff
#print axioms LineS.opn_twin_iff
#print axioms LineS.tooth_hit_card
#print axioms LineS.share_tooth
#print axioms LineS.twin_hit_card
#print axioms LineS.share_twin
#print axioms LineS.Nwin_div
#print axioms LineS.mean_pow
-- LineSK2ThmA: 16 theorems
#print axioms LineS.Ex_jensen
#print axioms LineS.Ex_ge_class
#print axioms LineS.good_applyPins
#print axioms LineS.opn_applyPins
#print axioms LineS.X_applyPins
#print axioms LineS.classShare_nonneg
#print axioms LineS.theorem_A_bound
#print axioms LineS.pinsOk_pinsOf
#print axioms LineS.classShare_pinsOf
#print axioms LineS.freeProd_pinsOf
#print axioms LineS.fixedSet_pinsOf
#print axioms LineS.fixedSet_tooth
#print axioms LineS.agree_pinsOf
#print axioms LineS.class_mean
#print axioms LineS.theorem_A_starts
#print axioms LineS.theorem_A_tooth
-- LineSK3LemmaK: 31 theorems
#print axioms LineS.openSet_cons
#print axioms LineS.c_nil
#print axioms LineS.c_cons
#print axioms LineS.c_nonneg
#print axioms LineS.c_le_one
#print axioms LineS.c_mono
#print axioms LineS.avg_prod_le
#print axioms LineS.D_product
#print axioms LineS.c_single
#print axioms LineS.c_le_prod
#print axioms LineS.K_right
#print axioms LineS.pow_sub_pow_le
#print axioms LineS.scalar_step
#print axioms LineS.delta_nonneg
#print axioms LineS.card_hit_union
#print axioms LineS.K_left_union
#print axioms LineS.K_left
#print axioms LineS.Ex_exp_weight
#print axioms LineS.tail_chernoff
#print axioms LineS.prod_le_exp
#print axioms LineS.tail_mgf
#print axioms LineS.exp_sub_one_le
#print axioms LineS.neg_log_le
#print axioms LineS.tele_tooth
#print axioms LineS.sum_tooth_le
#print axioms LineS.tele_twin
#print axioms LineS.sum_twin_le
#print axioms LineS.tail_tooth
#print axioms LineS.tail_twin
#print axioms LineS.tooth_one_each
#print axioms LineS.twin_one_each
-- LineSK4ThmFZ: 25 theorems
#print axioms LineS.Ex_mono_supp
#print axioms LineS.supp_length
#print axioms LineS.openSet_append
#print axioms LineS.split_c
#print axioms LineS.share_of_hitEach
#print axioms LineS.prod_share_of_hitEach
#print axioms LineS.hitEach_subset
#print axioms LineS.openSet_subset
#print axioms LineS.theorem_F
#print axioms LineS.fixedSet_mono
#print axioms LineS.openSet_fixed
#print axioms LineS.theorem_Z
#print axioms LineS.coprime_of_primes
#print axioms LineS.good_map
#print axioms LineS.c_eq_N
#print axioms LineS.hitEach_tooth
#print axioms LineS.hitEach_twin
#print axioms LineS.delta_tooth
#print axioms LineS.delta_twin
#print axioms LineS.theorem_F_tooth
#print axioms LineS.theorem_Z_tooth
#print axioms LineS.fixedSet_twin
#print axioms LineS.theorem_Z_twin
#print axioms LineS.exceeds_of_Z_tooth
#print axioms LineS.exceeds_of_Z_twin
-- LineSK5Step: 9 theorems
#print axioms LineS.Ex_prodPh
#print axioms LineS.open_mul_prodPh
#print axioms LineS.step_joint
#print axioms LineS.step_hist
#print axioms LineS.list_prod_div
#print axioms LineS.step_conditional
#print axioms LineS.tooth_hit_iff
#print axioms LineS.row_fixed
#print axioms LineS.row_free
-- LineSK6Band: 5 theorems
#print axioms LineS.band_factor
#print axioms LineS.band_unique
#print axioms LineS.not_smooth_mul
#print axioms LineS.band_count
#print axioms LineS.band_twin
-- LineSK7Identities: 10 theorems
#print axioms LineS.abel
#print axioms LineS.tailE_succ
#print axioms LineS.tailP_succ
#print axioms LineS.I1
#print axioms LineS.Uk_succ_sub
#print axioms LineS.I2
#print axioms LineS.I1_gen
#print axioms LineS.I3
#print axioms LineS.log_le_div_e
#print axioms LineS.C0_conditional
-- LineSK7RowClosure: 16 theorems
#print axioms LineS.pow_drop
#print axioms LineS.pow_drop'
#print axioms LineS.C3_window
#print axioms LineS.pow_tangent
#print axioms LineS.IS_nonneg
#print axioms LineS.SH_nonneg
#print axioms LineS.SH_zero
#print axioms LineS.C3_mean
#print axioms LineS.pow_card_open
#print axioms LineS.prod_struck
#print axioms LineS.C2_inner_le
#print axioms LineS.C2_le
#print axioms LineS.prod_open_prodPh
#print axioms LineS.prod_le_pow_delta
#print axioms LineS.C2_inner_ge
#print axioms LineS.C2_ge
-- LineSK7EasyRow: 5 theorems
#print axioms LineS.easy_row
#print axioms LineS.T_point
#print axioms LineS.T_recursion
#print axioms LineS.D_point
#print axioms LineS.D_recursion
-- LineSK8Signs: 18 theorems
#print axioms LineS.easy_count
#print axioms LineS.theta_le_one
#print axioms LineS.OS_easy
#print axioms LineS.card_open_insert
#print axioms LineS.DK_easy
#print axioms LineS.Uk_eq_zero_of_lt
#print axioms LineS.Tk_eq_zero_of_lt
#print axioms LineS.OS_gives_SB
#print axioms LineS.OS_gives_TS
#print axioms LineS.hasDerivAt_Gf
#print axioms LineS.le_at_one
#print axioms LineS.TS_gives_GF
#print axioms LineS.SB_gives_exp
#print axioms LineS.Gf_zero
#print axioms LineS.Gd_one
#print axioms LineS.Gf_one
#print axioms LineS.indep_T
#print axioms LineS.indep_TS
-- LineSK9Pairs: 24 theorems
#print axioms LineS.PH0
#print axioms LineS.PH0_phase
#print axioms LineS.struck_append
#print axioms LineS.need_identity
#print axioms LineS.E_bound
#print axioms LineS.R1
#print axioms LineS.noShare_tooth_adj
#print axioms LineS.noShare_twin_adj
#print axioms LineS.D1_tooth
#print axioms LineS.D1_twin
#print axioms LineS.Ex_open2
#print axioms LineS.tooth_hit_both
#print axioms LineS.share2_tooth
#print axioms LineS.pair_tooth
#print axioms LineS.prod_primes_dvd
#print axioms LineS.all_dvd_iff
#print axioms LineS.wt_nonneg
#print axioms LineS.pair_expand
#print axioms LineS.M1_exact
#print axioms LineS.sum_wt_sq
#print axioms LineS.M1_le
#print axioms LineS.M1_multiples
#print axioms LineS.ranges_sum
#print axioms LineS.PAIR_one
-- LineSK10AnyRow: 11 theorems
#print axioms LineS.Ex_append_one
#print axioms LineS.X_append_one
#print axioms LineS.sum_mc
#print axioms LineS.taylor
#print axioms LineS.d2_gT
#print axioms LineS.d2_le
#print axioms LineS.second_gT
#print axioms LineS.second_le
#print axioms LineS.T_any_row
#print axioms LineS.D_first
#print axioms LineS.D_any_row
-- LineSK11Gate: 40 theorems
#print axioms LineS.gate_binomial
#print axioms LineS.gate_binomial_at
#print axioms LineS.gate_exp
#print axioms LineS.gate_exp_at
#print axioms LineS.K_ge_dI
#print axioms LineS.log_mix_ge
#print axioms LineS.exceed_GF_iff
#print axioms LineS.exceed_EXP_iff
#print axioms LineS.log_one_sub_le
#print axioms LineS.Z_LEM_necessary
#print axioms LineS.K_le_neglog
#print axioms LineS.Ie_le_one
#print axioms LineS.PropR_a
#print axioms LineS.rho_lower
#print axioms LineS.PropR_b_LEM
#print axioms LineS.PropR_b_GF_EXP
#print axioms LineS.tilt_map
#print axioms LineS.tilt_one
#print axioms LineS.chain_le
#print axioms LineS.delta_chain
#print axioms LineS.delta_step
#print axioms LineS.cnt2_add_two
#print axioms LineS.cnt2_one
#print axioms LineS.cnt2_even
#print axioms LineS.cnt2_odd
#print axioms LineS.amgm_pow
#print axioms LineS.row_two_base
#print axioms LineS.period_T
#print axioms LineS.period_TS
#print axioms LineS.indep_NC
#print axioms LineS.indep_D
#print axioms LineS.period_NC
#print axioms LineS.bonferroni_point
#print axioms LineS.count_dvd_all
#print axioms LineS.bonferroni_count
#print axioms LineS.floor_ge
#print axioms LineS.two_term
#print axioms LineS.abel_blocks
#print axioms LineS.abel_bound
#print axioms LineS.block_majorant
-- LineSK12TwinCount: 5 theorems
#print axioms LineS.bandFree_of_smooth
#print axioms LineS.bandFree_of_stp
#print axioms LineS.not_smooth_and_stp
#print axioms LineS.bandFree_iff
#print axioms LineS.four_case
-- LineSK13Check: 2 theorems
#print axioms LineS.os_2_3_5
#print axioms LineS.os_2_7
-- LineSK14Link: 16 theorems
#print axioms LineS.foldl_mul_eq
#print axioms LineS.len_filter_range
#print axioms LineS.cntW_succ
#print axioms LineS.cntW_le
#print axioms LineS.isOpenC_iff
#print axioms LineS.Ico_nat_succ
#print axioms LineS.X_tooth_eq
#print axioms LineS.bump_length
#print axioms LineS.bump_getD
#print axioms LineS.hist_fold
#print axioms LineS.replicate_getD
#print axioms LineS.histC_getD
#print axioms LineS.foldl_ite_sum
#print axioms LineS.osAt_link
#print axioms LineS.os_2_3_5_machine
#print axioms LineS.os_2_7_machine
-- LineSK15Classes: 18 theorems
#print axioms LineS.class_average
#print axioms LineS.exactC_eq_c
#print axioms LineS.Ex_pow_X
#print axioms LineS.F3_reduction
#print axioms LineS.exists_class_above
#print axioms LineS.F3_period
#print axioms LineS.dTw_append
#print axioms LineS.F3_twin
#print axioms LineS.twin5_hit_iff
#print axioms LineS.Ico_zero_succ
#print axioms LineS.X5_eq
#print axioms LineS.sum5
#print axioms LineS.S5_add5
#print axioms LineS.S5_mul
#print axioms LineS.Ex_row5
#print axioms LineS.pow3_le
#print axioms LineS.rem5_le
#print axioms LineS.row_five_base
-- LineSK16Coeff: 16 theorems
#print axioms LineS.Ico_sum_eq
#print axioms LineS.shift_sum
#print axioms LineS.Tk_as_sum
#print axioms LineS.period_Tk
#print axioms LineS.period_OS
#print axioms LineS.period_Dk
#print axioms LineS.period_DK
#print axioms LineS.nonnegCoeff_C
#print axioms LineS.nonnegCoeff_X
#print axioms LineS.nonnegCoeff_add
#print axioms LineS.nonnegCoeff_mul
#print axioms LineS.nonnegCoeff_pow
#print axioms LineS.nonnegCoeff_sum
#print axioms LineS.coeff_nonneg_of_tilt
#print axioms LineS.indep_OS
#print axioms LineS.indep_DK
-- LineSK17RunE: 4 theorems
#print axioms LineS.twin_one_each_sharp
#print axioms LineS.sharp_example
#print axioms LineS.E_run_twin
#print axioms LineS.E_run_tooth
-- LineSK18PairSum: 8 theorems
#print axioms LineS.Ico_zero_succ2
#print axioms LineS.X_succ
#print axioms LineS.X_as_sum
#print axioms LineS.choose_two_succ
#print axioms LineS.choose_two_step
#print axioms LineS.choose_two_pairs
#print axioms LineS.choose_two_mean
#print axioms LineS.choose_two_tooth
-- LineSK19Compose: 12 theorems
#print axioms LineS.dTw_nonneg
#print axioms LineS.dTw_le_one
#print axioms LineS.dTw_five
#print axioms LineS.Nwin_row5
#print axioms LineS.twin_from_row5
#print axioms LineS.FW_iff_empty
#print axioms LineS.classes_empty_iff
#print axioms LineS.FW_iff_classes
#print axioms LineS.c_ge_inv
#print axioms LineS.class_pow_le
#print axioms LineS.class_left_above
#print axioms LineS.FW_classes_C0
-- LineSK20Chain: 14 theorems
#print axioms LineS.lev_nonneg
#print axioms LineS.Elist_nonneg
#print axioms LineS.harris
#print axioms LineS.monP_cover
#print axioms LineS.chainLev_T
#print axioms LineS.chainLev_ok
#print axioms LineS.TopOk_chain
#print axioms LineS.Elev_chain_ge
#print axioms LineS.prod_le_Elist
#print axioms LineS.chainLevs_ok
#print axioms LineS.chainLevs_length
#print axioms LineS.chain_ge
#print axioms LineS.muU_ge
#print axioms LineS.muU_twin
-- LineSK21Split: 3 theorems
#print axioms LineS.good_twin
#print axioms LineS.prod_share_twin
#print axioms LineS.rest_nonneg
-- LineSK22Even: 6 theorems
#print axioms LineS.even_card_of_invol
#print axioms LineS.Xs_twin_zero_iff
#print axioms LineS.stc_neg
#print axioms LineS.stc_add
#print axioms LineS.Nwin_twin_even
#print axioms LineS.Nwin_le_one
-- LineSK23DeltaRho: 9 theorems
#print axioms LineS.tooth2_hit
#print axioms LineS.X2_eq
#print axioms LineS.X2_zero
#print axioms LineS.X2_one
#print axioms LineS.Ex_row2
#print axioms LineS.delta_two
#print axioms LineS.delta_two_tilt
#print axioms LineS.Phi_step
#print axioms LineS.rho_step
-- LineSK24Link: 7 theorems
#print axioms LineS.no_link_no_drop
#print axioms LineS.t3h_prefix
#print axioms LineS.Nwin_anti
#print axioms LineS.FW_of_lt_two
#print axioms LineS.FW_two
#print axioms LineS.lt_two_of_rate
#print axioms LineS.FW_iff_classes_two
-- LineSK25Order: 4 theorems
#print axioms LineS.c_empty
#print axioms LineS.telescope
#print axioms LineS.chainProd_eq
#print axioms LineS.chainProd_order
-- LineSK26Real: 5 theorems
#print axioms LineS.six_ne_zero
#print axioms LineS.two_ne_zero_zmod
#print axioms LineS.twin_two_strikes
#print axioms LineS.no_rows_above
#print axioms LineS.comb_split
-- LineSK27Death: 20 theorems
#print axioms LineS.indB_cons
#print axioms LineS.indO_cons
#print axioms LineS.indB_bounds
#print axioms LineS.indO_bounds
#print axioms LineS.prodLev_bounds
#print axioms LineS.Ex_nonpos
#print axioms LineS.union_core
#print axioms LineS.union_bound
#print axioms LineS.freshInv_cover
#print axioms LineS.rowOK_chain
#print axioms LineS.allOK_twin
#print axioms LineS.union_twin
#print axioms LineS.valid_set
#print axioms LineS.opn_set_hit
#print axioms LineS.opn_set_pin
#print axioms LineS.death_move
#print axioms LineS.strike_has_row
#print axioms LineS.twin_rigid
#print axioms LineS.twin_neighbour_minus
#print axioms LineS.twin_neighbour_plus
-- LineSK28Rigid: 21 theorems
#print axioms LineS.twin_hit_shift
#print axioms LineS.oldOK_of_old
#print axioms LineS.union_twin_old
#print axioms LineS.opn_set_eq
#print axioms LineS.move_keeps_iff
#print axioms LineS.set_self_of_get
#print axioms LineS.valid_mem
#print axioms LineS.valid_length
#print axioms LineS.lt_of_get
#print axioms LineS.death_iff
#print axioms LineS.death_iff_pins
#print axioms LineS.alive_mono
#print axioms LineS.pin_persist
#print axioms LineS.opn_iff_rows
#print axioms LineS.twin_hit_pins
#print axioms LineS.rigid_phase_unique
#print axioms LineS.rigid_no_move
#print axioms LineS.rigid_persist
#print axioms LineS.get_some_of_len
#print axioms LineS.rigid_isolated
#print axioms LineS.rigid_run
-- LineSK29Move: 9 theorems
#print axioms LineS.opnOff_other
#print axioms LineS.twin_hit_minus_move
#print axioms LineS.twin_hit_plus_move
#print axioms LineS.one_class_move
#print axioms LineS.not_dvd_h
#print axioms LineS.one_class_neighbour
#print axioms LineS.placement_pin_step
#print axioms LineS.pins_card
#print axioms LineS.dies_ends
-- LineSK30Window: 3 theorems
#print axioms LineS.twin_phase_on
#print axioms LineS.death_row_pinned
#print axioms LineS.rigid_window
-- LineSK31Peak: 7 theorems
#print axioms LineS.hit_set_opn
#print axioms LineS.exists_end
#print axioms LineS.exists_peak_above
#print axioms LineS.death_peak
#print axioms LineS.peak_row_pinned
#print axioms LineS.peak_card
#print axioms LineS.neighbour_end_ge
-- LineSK32PeakIff: 9 theorems
#print axioms LineS.hit_zmod
#print axioms LineS.one_class_onto
#print axioms LineS.both_pinned_passes
#print axioms LineS.exists_shift
#print axioms LineS.peak_iff
#print axioms LineS.cstar_pinned
#print axioms LineS.opnOff_of_opn
#print axioms LineS.peak_local_max
#print axioms LineS.no_descent
-- LineSK33Budget: 6 theorems
#print axioms LineS.block_residue
#print axioms LineS.block_three
#print axioms LineS.fixed_ap_sum_block
#print axioms LineS.fixed_ap_blocks
#print axioms LineS.fixed_ap_le
#print axioms LineS.strike_identity
-- MirrorLegs: 27 theorems
#print axioms MirrorLegs.mem_rows
#print axioms MirrorLegs.P_pos
#print axioms MirrorLegs.row_dvd_P
#print axioms MirrorLegs.row_not_dvd_side
#print axioms MirrorLegs.home_open
#print axioms MirrorLegs.mirror_home
#print axioms MirrorLegs.exists_open
#print axioms MirrorLegs.first_stop
#print axioms MirrorLegs.leg_pos
#print axioms MirrorLegs.window_prime
#print axioms MirrorLegs.leg_walk
#print axioms MirrorLegs.leg_mono
#print axioms MirrorLegs.lands_iff_first
#print axioms MirrorLegs.lands_iff_prime
#print axioms MirrorLegs.lands_of_prime
#print axioms MirrorLegs.one_leg_lands
#print axioms MirrorLegs.both_legs_land_upto
#print axioms MirrorLegs.leg_walk_lands
#print axioms MirrorLegs.shift_law
#print axioms MirrorLegs.shift_minus_false
#print axioms MirrorLegs.prime_dvd_six_mul_iff
#print axioms MirrorLegs.twin_cell_iff
#print axioms MirrorLegs.twin_neighbour_five
#print axioms MirrorLegs.not_dvd_small
#print axioms MirrorLegs.back_column_free
#print axioms MirrorLegs.fore_column_free
#print axioms MirrorLegs.quad_class_five
-- LineSK34Legs: 19 theorems
#print axioms MirrorLegs.leg_swap
#print axioms MirrorLegs.leg_swap'
#print axioms MirrorLegs.aligned_swap
#print axioms MirrorLegs.window_swap
#print axioms MirrorLegs.count_from_zero
#print axioms MirrorLegs.split_count
#print axioms MirrorLegs.steps_mirror
#print axioms MirrorLegs.steps_palindrome_left
#print axioms MirrorLegs.steps_palindrome_right
#print axioms MirrorLegs.step_diff_palindrome
#print axioms MirrorLegs.steps_open
#print axioms MirrorLegs.mirror_steps_aligned
#print axioms MirrorLegs.five_mem
#print axioms MirrorLegs.P_eq
#print axioms MirrorLegs.five_not_dvd_Q
#print axioms MirrorLegs.aligned_of
#print axioms MirrorLegs.aligned_inside
#print axioms MirrorLegs.first_aligned
#print axioms MirrorLegs.steps_first_aligned
-- LineSK35Descent: 5 theorems
#print axioms MirrorLegs.open_of_prime_gt
#print axioms MirrorLegs.descent_open
#print axioms MirrorLegs.descent_aligned
#print axioms MirrorLegs.aligned_iff_twin
#print axioms MirrorLegs.first_aligned_le
-- LineSK36Life: 8 theorems
#print axioms MirrorLegs.rows_mono
#print axioms MirrorLegs.aligned_mono
#print axioms MirrorLegs.aligned_add_P
#print axioms MirrorLegs.blockers
#print axioms MirrorLegs.blocker_own_or_large
#print axioms MirrorLegs.struck_eventually
#print axioms MirrorLegs.unblockable
#print axioms MirrorLegs.root_iff_twin
-- LineSK37Curve: 13 theorems
#print axioms LineS.T_sub_two
#print axioms LineS.T_add_two
#print axioms LineS.T_sub_one
#print axioms LineS.T_add_one
#print axioms LineS.six_dvd_T
#print axioms LineS.six_dvd_T_three
#print axioms LineS.not_dvd_small_int
#print axioms LineS.step_coprime
#print axioms LineS.T_modEq
#print axioms LineS.orbit_neg_two
#print axioms LineS.orbit_two
#print axioms LineS.orbit_coprime
#print axioms LineS.linear_live
-- LineSK38Cubic: 8 theorems
#print axioms LineS.Tc_neg
#print axioms LineS.Tc_S
#print axioms LineS.S_cycle
#print axioms LineS.right_squares
#print axioms LineS.left_squares
#print axioms LineS.right_type
#print axioms LineS.left_type
#print axioms LineS.band
-- LineSK39CubeLayer: 4 theorems
#print axioms LineS.T_unit
#print axioms LineS.cube_layer
#print axioms LineS.disc_cubic
#print axioms LineS.reduced_first
-- LineSK40FourthLayer: 4 theorems
#print axioms LineS.D4_unit
#print axioms LineS.quartic_split
#print axioms LineS.norm_two
#print axioms LineS.power_layer
-- LineSK41Crossing: 5 theorems
#print axioms LineS.pock_order
#print axioms LineS.pock_row
#print axioms LineS.prime_of_large_factors
#print axioms LineS.size_left
#print axioms LineS.size_right
-- LineSK42EighthLayer: 7 theorems
#print axioms LineS.D8_unit
#print axioms LineS.D8_comp
#print axioms LineS.comm_eight
#print axioms LineS.comm_four
#print axioms LineS.norm_one_two_even
#print axioms LineS.norm_one_two_odd
#print axioms LineS.norm_one_four
-- LineSK43LocalSlack: 4 theorems
#print axioms LineS.slack_superadd
#print axioms LineS.crt_once
#print axioms LineS.pair_cap
#print axioms LineS.pair_cap4
-- LineSK44OddLayers: 6 theorems
#print axioms LineS.avg_hits
#print axioms LineS.group_cap
#print axioms LineS.D9_unit
#print axioms LineS.D5_unit
#print axioms LineS.l_tower
#print axioms LineS.three_shares
-- LineSK45Cut: 4 theorems
#print axioms LineS.cut_raise
#print axioms LineS.hits_mono
#print axioms LineS.count_floor
#print axioms LineS.deciding_bound
-- LineSK46Sign: 8 theorems
#print axioms LineS.omega_mul
#print axioms LineS.liou_mul
#print axioms LineS.liou_flip
#print axioms LineS.carry
#print axioms LineS.no_double
#print axioms LineS.pow_le_prod
#print axioms LineS.omega_le_two
#print axioms LineS.det_comb
-- LineSK47Carry: 8 theorems
#print axioms LineS.openc_mul
#print axioms LineS.Fc_mul
#print axioms LineS.openc_carry
#print axioms LineS.open_fail
#print axioms LineS.Fc_flip
#print axioms LineS.Fc_carry
#print axioms LineS.one_tooth
#print axioms LineS.two_teeth
-- LineSK48Mirror: 14 theorems
#print axioms LineS.six_mul_iff
#print axioms LineS.row_one_tooth
#print axioms LineS.mirror_tooth
#print axioms LineS.keep_open
#print axioms LineS.row_moves
#print axioms LineS.row_of
#print axioms LineS.centre_even
#print axioms LineS.centre_odd
#print axioms LineS.carry_num
#print axioms LineS.carry_mirror
#print axioms LineS.carry_comp
#print axioms LineS.aligned_carry
#print axioms LineS.comb_is_carry
#print axioms LineS.ladder_top
-- LineSK49Turn: 28 theorems
#print axioms LineS.own_turn
#print axioms LineS.own_turn_lands
#print axioms LineS.own_turn_zero
#print axioms LineS.partner_never
#print axioms LineS.index_tooth
#print axioms LineS.not_dvd_of_unit
#print axioms LineS.partner_index
#print axioms LineS.partner_strike
#print axioms LineS.openc_umul
#print axioms LineS.cofactor_pair
#print axioms LineS.turn_pair
#print axioms LineS.index_exists
#print axioms LineS.home_aligned
#print axioms LineS.home_inverse
#print axioms LineS.link_line
#print axioms LineS.link_iff
#print axioms LineS.link_defect
#print axioms LineS.link_base
#print axioms LineS.link_step
#print axioms LineS.coprime_rows
#print axioms LineS.link_halves
#print axioms LineS.no_both
#print axioms LineS.split_exists
#print axioms LineS.split_unique
#print axioms LineS.sign_fix
#print axioms LineS.cofactor_leg
#print axioms LineS.openc_congr
#print axioms LineS.carry_mod
-- LineSK50Walk: 19 theorems
#print axioms LineS.row_mod6
#print axioms LineS.arrow_signed
#print axioms LineS.row_factor
#print axioms LineS.arrow_exists
#print axioms LineS.arrow_down_one
#print axioms LineS.arrow_down_five
#print axioms LineS.arrow_up
#print axioms LineS.not_twin_down
#print axioms LineS.twin_arrow_lower
#print axioms LineS.twin_arrow_upper
#print axioms LineS.walk_ends
#print axioms LineS.twin_pair_closed
#print axioms LineS.closed_has_twin
#print axioms LineS.twin_minimal
#print axioms LineS.minimal_is_twin
#print axioms LineS.turn_multiplier
#print axioms LineS.landing_own
#print axioms LineS.arrows_of_multiplier
#print axioms LineS.prime_open
-- LineSK51Up: 6 theorems
#print axioms LineS.carry_arrow
#print axioms LineS.common_arrow_lost
#print axioms LineS.progression_rows
#print axioms LineS.square_step
#print axioms LineS.level_column
#print axioms LineS.level_multiplier
-- LineSK52Climb: 8 theorems
#print axioms LineS.climb_dvd_iff
#print axioms LineS.step_one_arrow
#print axioms LineS.climb_three
#print axioms LineS.step_one_N_left
#print axioms LineS.step_one_N_right
#print axioms LineS.step_one_N'_left
#print axioms LineS.step_one_N'_right
#print axioms LineS.level_own_column
-- LineSK53Stuck: 11 theorems
#print axioms LineS.above_walk
#print axioms LineS.walk_step_above
#print axioms LineS.walk_rows_above
#print axioms LineS.climb_iff_high
#print axioms LineS.high_not_stuck
#print axioms LineS.twin_closed_above
#print axioms LineS.reach_above_row
#print axioms LineS.high_or_stuck
#print axioms LineS.climb_iff_not_stopped
#print axioms LineS.base_upper_stuck
#print axioms LineS.level_row_size
-- LineSK54Tooth: 12 theorems
#print axioms LineS.tc_six
#print axioms LineS.level_six
#print axioms LineS.level_arrows_N
#print axioms LineS.level_arrows_N'
#print axioms LineS.dvd_twelve_mul
#print axioms LineS.partner_tooth_N
#print axioms LineS.partner_tooth_N'
#print axioms LineS.arrow_inherit
#print axioms LineS.arrow_inherit_column
#print axioms LineS.cube_lift
#print axioms LineS.five_lift
#print axioms LineS.five_column
-- LineSK55Mirror: 14 theorems
#print axioms LineS.turn_dvd
#print axioms LineS.cplus_spec
#print axioms LineS.cplus_comm
#print axioms LineS.three_coprime
#print axioms LineS.cplus_dvd
#print axioms LineS.cplus_strict
#print axioms LineS.cfold_prod
#print axioms LineS.cfold_perm
#print axioms LineS.split_low
#print axioms LineS.split_one_low
#print axioms LineS.sole_step_dvd
#print axioms LineS.tc_column
#print axioms LineS.level_pair_v3
#print axioms LineS.landing_mirror
-- LineSK56Align: 19 theorems
#print axioms LineS.wsg_sq
#print axioms LineS.wS_ne_zero
#print axioms LineS.cwalk_affine
#print axioms LineS.wS_append
#print axioms LineS.wsg_append
#print axioms LineS.wC_append
#print axioms LineS.cwalk_append
#print axioms LineS.cwalk_back
#print axioms LineS.cwalk_start_unique
#print axioms LineS.word_mirror
#print axioms LineS.word_mirror_one
#print axioms LineS.mirror_walk
#print axioms LineS.mirror_start_shift
#print axioms LineS.two_word_line
#print axioms LineS.wsg_abs
#print axioms LineS.wC_lt
#print axioms LineS.coprime_twelve
#print axioms LineS.align_depth0_N
#print axioms LineS.align_depth0_N'
-- LineSK57Size: 13 theorems
#print axioms LineS.wE_eq
#print axioms LineS.walk_start_number
#print axioms LineS.start_mod_q
#print axioms LineS.align_word_N
#print axioms LineS.align_word_N'
#print axioms LineS.align_word_nil
#print axioms LineS.align_word_nil_iff
#print axioms LineS.wE_six
#print axioms LineS.align_exception
#print axioms LineS.wE_no_one
#print axioms LineS.align_exception_word
#print axioms LineS.wE_abs
#print axioms LineS.align_size_law
-- LineSK58Order: 23 theorems
#print axioms LineS.lucV_add_two
#print axioms LineS.lucV_prod
#print axioms LineS.lucV_triple
#print axioms LineS.level_lucas
#print axioms LineS.lucV_field
#print axioms LineS.lucV_two_iff
#print axioms LineS.lucas_order_dvd
#print axioms LineS.ord_six_iff
#print axioms LineS.ord_three_iff
#print axioms LineS.div_gcd_three
#print axioms LineS.level_field
#print axioms LineS.order_law_N_field
#print axioms LineS.order_law_N'_field
#print axioms LineS.closure_cast_zero
#print axioms LineS.closure_small_ne
#print axioms LineS.root_exists
#print axioms LineS.order_law_N
#print axioms LineS.order_law_N'
#print axioms LineS.order_law_zero
#print axioms LineS.level_row_classify
#print axioms LineS.level_once
#print axioms LineS.cross_arrow_N
#print axioms LineS.cross_arrow_N'
-- LineSK59Pair: 23 theorems
#print axioms LineS.level_neg
#print axioms LineS.side_swap
#print axioms LineS.layer_order
#print axioms LineS.layer_down
#print axioms LineS.cube_field
#print axioms LineS.frob_root
#print axioms LineS.order_frob
#print axioms LineS.gate_depth
#print axioms LineS.gate_column
#print axioms LineS.tc_fiber
#print axioms LineS.fiber_field
#print axioms LineS.pair_depth
#print axioms LineS.pair_two_cycle
#print axioms LineS.pair_gate_column
#print axioms LineS.pairH_one
#print axioms LineS.pairH_homog
#print axioms LineS.pairH_mod
#print axioms LineS.pairH_neg
#print axioms LineS.pair_core
#print axioms LineS.pair_form_lower
#print axioms LineS.pair_form_upper
#print axioms LineS.pair_both
#print axioms LineS.triangle_one
-- LineSK60Transfer: 22 theorems
#print axioms LineS.root_complex
#print axioms LineS.lucV_comp
#print axioms LineS.tc_lucV
#print axioms LineS.lucV_tc
#print axioms LineS.lucV_level
#print axioms LineS.lucV_sub_dvd
#print axioms LineS.lucV_zero_odd
#print axioms LineS.lucV_odd_dvd
#print axioms LineS.six_transfer
#print axioms LineS.lucV_one_three
#print axioms LineS.lucV_neg_one_three
#print axioms LineS.lucV_one
#print axioms LineS.lucV_neg_one
#print axioms LineS.level_transfer
#print axioms LineS.gate_transfer
#print axioms LineS.tree_undo
#print axioms LineS.layer_shift
#print axioms LineS.layer_shift_even
#print axioms LineS.tree_orbit
#print axioms LineS.tree_orbit_class
#print axioms LineS.tower_lower
#print axioms LineS.tower_upper
-- LineSK61Sign: 16 theorems
#print axioms LineS.int_pow_card
#print axioms LineS.u_ne_pm_one
#print axioms LineS.pow_frob_split
#print axioms LineS.pow_frob_torus
#print axioms LineS.small_order_exclude
#print axioms LineS.gate_iff_pow
#print axioms LineS.above_R_clear
#print axioms LineS.split_iff_square
#print axioms LineS.gate_split_mod3
#print axioms LineS.gate_character
#print axioms LineS.lower_gate_sign
#print axioms LineS.upper_gate_sign
#print axioms LineS.cyclic_dpow
#print axioms LineS.pair_D1_lower
#print axioms LineS.pair_D1_upper
#print axioms LineS.zero_class_block
-- LineSK62Hand: 17 theorems
#print axioms LineS.tc_dvd_sub
#print axioms LineS.tc_iter_dvd_sub
#print axioms LineS.hand_shift
#print axioms LineS.hand_value
#print axioms LineS.hand_value'
#print axioms LineS.mirror_offset
#print axioms LineS.mirror_offset'
#print axioms LineS.hand_column
#print axioms LineS.level_read
#print axioms LineS.hand_level
#print axioms LineS.hand_level'
#print axioms LineS.tc_iter_plus_two
#print axioms LineS.tc_iter_minus_two
#print axioms LineS.low_levels
#print axioms LineS.hand_low
#print axioms LineS.hand_low'
#print axioms LineS.hand_gate
-- LineSK63Word: 12 theorems
#print axioms LineS.word_value
#print axioms LineS.word_value'
#print axioms LineS.word_offset
#print axioms LineS.word_offset'
#print axioms LineS.word_level
#print axioms LineS.word_level'
#print axioms LineS.word_gate
#print axioms LineS.word_gate'
#print axioms LineS.wE_append
#print axioms LineS.word_offset_zero
#print axioms LineS.wE_two_cycle
#print axioms LineS.wE_detour
-- LineSK64Meet: 16 theorems
#print axioms LineS.mirror_align
#print axioms LineS.member_coprime
#print axioms LineS.tooth_law
#print axioms LineS.tooth_column
#print axioms LineS.walk_tooth
#print axioms LineS.tooth_cross
#print axioms LineS.tooth_size
#print axioms LineS.center_walk
#print axioms LineS.mirror_center
#print axioms LineS.cwalk_swap
#print axioms LineS.leg_cplus
#print axioms LineS.leg_cplus'
#print axioms LineS.leg_arrow_N
#print axioms LineS.leg_arrow_N'
#print axioms LineS.leg_bridge_N
#print axioms LineS.leg_bridge_N'
-- LineSK65Cross: 24 theorems
#print axioms LineS.gate_step_N
#print axioms LineS.gate_stay_N
#print axioms LineS.gate_step_N'
#print axioms LineS.gate_stay_N'
#print axioms LineS.gate_later_N
#print axioms LineS.gate_later_N'
#print axioms LineS.gate_cop_iff
#print axioms LineS.fix_arrow_R
#print axioms LineS.fix_arrow_L
#print axioms LineS.fix_arrow_R'
#print axioms LineS.fix_arrow_L'
#print axioms LineS.cross_level_NR
#print axioms LineS.cross_level_NL
#print axioms LineS.cross_level_N'R
#print axioms LineS.cross_level_N'L
#print axioms LineS.gate_miss_L
#print axioms LineS.gate_miss_R
#print axioms LineS.gate_miss_L'
#print axioms LineS.gate_miss_R'
#print axioms LineS.step_of_dvd
#print axioms LineS.arrow_step
#print axioms LineS.common_arrow
#print axioms LineS.gate_bridge_N
#print axioms LineS.gate_bridge_N'
-- LineSK66One: 25 theorems
#print axioms LineS.dvd_of_step
#print axioms LineS.step_iff_dvd
#print axioms LineS.mirror_step
#print axioms LineS.mirror_cycle
#print axioms LineS.div_step
#print axioms LineS.creach_refl
#print axioms LineS.creach_trans
#print axioms LineS.creach_mirror
#print axioms LineS.creach_step
#print axioms LineS.creach_div
#print axioms LineS.creach_mirror_iff
#print axioms LineS.creach_neg_closed
#print axioms LineS.creach_div_closed
#print axioms LineS.walk_closed
#print axioms LineS.creach_least
#print axioms LineS.legs_one_tree
#print axioms LineS.leg_rows_reach
#print axioms LineS.meet_iff_reach
#print axioms LineS.level_one_tree
#print axioms LineS.step_shrink
#print axioms LineS.step_mirror_or_shrink
#print axioms LineS.step_col_bound
#print axioms LineS.step_col_le
#print axioms LineS.walk_col_le
#print axioms LineS.creach_col_le
-- LineSK67Layer: 11 theorems
#print axioms LineS.leg_step_iff
#print axioms LineS.leg_step_iff'
#print axioms LineS.unit_row_dvd
#print axioms LineS.unit_tree
#print axioms LineS.top_tree
#print axioms LineS.row_size
#print axioms LineS.row_above
#print axioms LineS.twin_row_above
#print axioms LineS.neighbor_tooth_R
#print axioms LineS.neighbor_tooth_L
#print axioms LineS.tooth_period
-- LineSK68Succ: 12 theorems
#print axioms LineS.base_align
#print axioms LineS.tc_iter_neg
#print axioms LineS.orbit_sync
#print axioms LineS.edge_sync
#print axioms LineS.basin_two
#print axioms LineS.basin_neg_two
#print axioms LineS.edge_level
#print axioms LineS.tc_three_step
#print axioms LineS.level_three_exact
#print axioms LineS.tc_grow
#print axioms LineS.leg_succ
#print axioms LineS.succ_unbounded
-- LineSK69Basin: 14 theorems
#print axioms LineS.frob_fixed
#print axioms LineS.trace_two_iff
#print axioms LineS.half_torus
#print axioms LineS.lucV_sq
#print axioms LineS.basin_pow
#print axioms LineS.pow_basin
#print axioms LineS.gear_torus
#print axioms LineS.dickson_teeth
#print axioms LineS.tooth_half
#print axioms LineS.even_gear
#print axioms LineS.two_gear
#print axioms LineS.square_block
#print axioms LineS.gear_three
#print axioms LineS.edge_order
-- LineSK70Split: 8 theorems
#print axioms LineS.trace_eq
#print axioms LineS.torus_trace_int
#print axioms LineS.power_image
#print axioms LineS.pow_split
#print axioms LineS.image_split
#print axioms LineS.basin_split
#print axioms LineS.two_step
#print axioms LineS.four_two_square
-- LineSK71Reads: 6 theorems
#print axioms LineS.nonsq_two_mul
#print axioms LineS.two_gear_ls
#print axioms LineS.three_reads
#print axioms LineS.five_pair
#print axioms LineS.three_block
#print axioms LineS.five_block
-- LineSK72Mirror: 7 theorems
#print axioms LineS.half_ls
#print axioms LineS.class_read
#print axioms LineS.jac_four
#print axioms LineS.forward_classes
#print axioms LineS.neighbor_member_coprime
#print axioms LineS.self_class
#print axioms LineS.mirror_class
-- LineSK73Tower: 9 theorems
#print axioms LineS.tower_self
#print axioms LineS.dickson_self
#print axioms LineS.tower_class
#print axioms LineS.tower_t_one
#print axioms LineS.self_parity
#print axioms LineS.jac_shift
#print axioms LineS.jac_two_shift
#print axioms LineS.self_odd_block
#print axioms LineS.self_even_step
-- LineSK74Legs: 9 theorems
#print axioms LineS.six_tower
#print axioms LineS.leg_common_three
#print axioms LineS.leg_unit
#print axioms LineS.legs_disjoint
#print axioms LineS.gear_one_leg
#print axioms LineS.lucV_step
#print axioms LineS.lucV_grow
#print axioms LineS.lucV_lt
#print axioms LineS.image_not_twin
-- LineSK75Chain: 11 theorems
#print axioms LineS.prime_neg_iff'
#print axioms LineS.twin_column
#print axioms LineS.chain_ab
#print axioms LineS.chain_bd
#print axioms LineS.chain_cd
#print axioms LineS.row_column
#print axioms LineS.row_column_y
#print axioms LineS.mirror_slot_class
#print axioms LineS.edge_three
#print axioms LineS.mirror_pin_L
#print axioms LineS.mirror_pin_R
-- LineSK76Carry: 10 theorems
#print axioms LineS.next_leg_L
#print axioms LineS.next_leg_R
#print axioms LineS.hand_pin_L
#print axioms LineS.hand_pin_R
#print axioms LineS.carry_LL
#print axioms LineS.carry_LR
#print axioms LineS.carry_RL
#print axioms LineS.carry_RR
#print axioms LineS.row_align_same
#print axioms LineS.row_align_cross
-- LineSK77Split: 6 theorems
#print axioms LineS.cofactor_unique
#print axioms LineS.row_exchange
#print axioms LineS.cross_sum
#print axioms LineS.cross_target
#print axioms LineS.same_target
#print axioms LineS.mirror_prime_steps
-- LineSK78Private: 4 theorems
#print axioms LineS.target_leg_L
#print axioms LineS.target_leg_R
#print axioms LineS.target_gate_L
#print axioms LineS.target_gate_R
-- LineSK79Forest: 6 theorems
#print axioms LineS.row_class
#print axioms LineS.tower_point_row
#print axioms LineS.private_tower
#print axioms LineS.transfer_level
#print axioms LineS.transfer_row
#print axioms LineS.six_odd
-- LineSK80Split: 8 theorems
#print axioms LineS.mod_step_total
#print axioms LineS.split_mod_free
#print axioms LineS.target_split_mod
#print axioms LineS.crt_free
#print axioms LineS.edge_of_residue
#print axioms LineS.edge_class
#print axioms LineS.power_level_field
#print axioms LineS.power_level
-- LineSK81Dual: 4 theorems
#print axioms LineS.power_duality
#print axioms LineS.six_iff
#print axioms LineS.twin_duality
#print axioms LineS.edge_power
-- LineSK82Slot: 6 theorems
#print axioms LineS.slot_shift
#print axioms LineS.slot_shift'
#print axioms LineS.opposite_slot
#print axioms LineS.opposite_slot'
#print axioms LineS.slot_prime_leg
#print axioms LineS.slot_free
-- LineSK83Free: 20 theorems
#print axioms LineS.three_six
#print axioms LineS.int_row_column
#print axioms LineS.col_size
#print axioms LineS.nat_lt_three_pow
#print axioms LineS.tower_split
#print axioms LineS.mirror_unbounded
#print axioms LineS.mirror_iff_level
#print axioms LineS.level_orbit
#print axioms LineS.level_base
#print axioms LineS.base_three
#print axioms LineS.row_exists
#print axioms LineS.three_base
#print axioms LineS.level_unbounded
#print axioms LineS.tower_three
#print axioms LineS.cofactor_three
#print axioms LineS.cofactor_depth
#print axioms LineS.col_floor
#print axioms LineS.leg_floor
#print axioms LineS.align_opp_size
#print axioms LineS.align_same_size
-- LineSK84Return: 10 theorems
#print axioms LineS.tower_return
#print axioms LineS.tower_period
#print axioms LineS.hand_return
#print axioms LineS.tc_iter_neg_two
#print axioms LineS.tc_iter_two
#print axioms LineS.tc_iter_one
#print axioms LineS.tc_iter_neg_one
#print axioms LineS.return_no_row
#print axioms LineS.slot_return
#print axioms LineS.slot_return'
-- LineSK85Regime: 14 theorems
#print axioms LineS.prime_five
#print axioms LineS.prime_floor
#print axioms LineS.regime_prime
#print axioms LineS.member_gt
#print axioms LineS.twin_cert
#print axioms LineS.unit_class
#print axioms LineS.leg_class
#print axioms LineS.leg_column
#print axioms LineS.deep_row
#print axioms LineS.deep_member
#print axioms LineS.regime_twin_iff
#print axioms LineS.cert_slot
#print axioms LineS.cert_level
#print axioms LineS.cert_iff
-- LineSK86Window: 17 theorems
#print axioms LineS.gear_free_prime
#print axioms LineS.member_floor
#print axioms LineS.small_not_dvd
#print axioms LineS.bridge
#print axioms LineS.prime_big_not_dvd
#print axioms LineS.open_mono
#print axioms LineS.window_carry
#print axioms LineS.offset_tooth
#print axioms LineS.window_eq
#print axioms LineS.floor_succ
#print axioms LineS.strike_step
#print axioms LineS.three_free
#print axioms LineS.tooth_return
#print axioms LineS.square_column
#print axioms LineS.square_column_not_prime
#print axioms LineS.floor_column
#print axioms LineS.tooth_fermat
-- LineSK87Cells: 20 theorems
#print axioms LineS.cert_window
#print axioms LineS.window_base
#print axioms LineS.small_factor
#print axioms LineS.double_member
#print axioms LineS.double_window
#print axioms LineS.double_open
#print axioms LineS.strike_p1
#print axioms LineS.strike_p2
#print axioms LineS.strike_p12
#print axioms LineS.strike_p3
#print axioms LineS.strike_p4
#print axioms LineS.cell_col
#print axioms LineS.cell_whole
#print axioms LineS.cell_sum
#print axioms LineS.cut_origin
#print axioms LineS.unit_ge
#print axioms LineS.identity_trivial
#print axioms LineS.floor_teeth
#print axioms LineS.floor_strike
#print axioms LineS.floor_cell
-- LineSK88Ray: 2 theorems
#print axioms LineS.aligned_iff
#print axioms LineS.ray_cover
-- LineSK89Deep: 20 theorems
#print axioms LineS.deep_five
#print axioms LineS.tower_six
#print axioms LineS.six_deep
#print axioms LineS.leg_deep
#print axioms LineS.tower_deep
#print axioms LineS.deep_floor
#print axioms LineS.deep_prime
#print axioms LineS.deep_open
#print axioms LineS.leg_open
#print axioms LineS.member_deep
#print axioms LineS.open_deep
#print axioms LineS.window_deep
#print axioms LineS.congr_deep
#print axioms LineS.two_fixed
#print axioms LineS.twin_congr
#print axioms LineS.cube_ge
#print axioms LineS.tc_nine
#print axioms LineS.tower_big
#print axioms LineS.window_tower
#print axioms LineS.leg_window
-- LineSK90Base: 10 theorems
#print axioms LineS.row_once
#print axioms LineS.row_square
#print axioms LineS.rows_crt
#print axioms LineS.finite_rows
#print axioms LineS.window_col
#print axioms LineS.col_big
#print axioms LineS.window_list
#print axioms LineS.cert_win
#print axioms LineS.window_finite
#print axioms LineS.cert_finite
-- LineSK91Floor: 7 theorems
#print axioms LineS.window_order
#print axioms LineS.floor_cap
#print axioms LineS.floor_side
#print axioms LineS.floor_window
#print axioms LineS.cert_row_win
#print axioms LineS.cert_loc
#print axioms LineS.finite_rows_pos
-- LineSK92Block: 16 theorems
#print axioms LineS.int_escape
#print axioms LineS.nat_escape
#print axioms LineS.line_escape
#print axioms LineS.line_unblocked
#print axioms LineS.blocker_outside
#print axioms LineS.list_mem_le_sum
#print axioms LineS.tower_levels
#print axioms LineS.tower_unblocked
#print axioms LineS.ray_period
#print axioms LineS.ray_period_mul
#print axioms LineS.ray_class
#print axioms LineS.period_exists
#print axioms LineS.ray_zero_free
#print axioms LineS.ray_center_big
#print axioms LineS.ray_unblocked
#print axioms LineS.ray_blocked_iff
-- LineSK93Gears: 20 theorems
#print axioms LineS.member_six
#print axioms LineS.minFac_ge_five
#print axioms LineS.composite_strike
#print axioms LineS.d_blocked
#print axioms LineS.crt_pair
#print axioms LineS.sq_dvd_not_prime
#print axioms LineS.gear_above
#print axioms LineS.coprime_sq_gear
#print axioms LineS.pos_six
#print axioms LineS.d_classes
#print axioms LineS.d_prime
#print axioms LineS.line_class_need
#print axioms LineS.prime_eq_gear
#print axioms LineS.twin_iff_gears
#print axioms LineS.multiple_twin
#print axioms LineS.side_clear
#print axioms LineS.basin_clear
#print axioms LineS.stack_prime
#print axioms LineS.stack_witness
#print axioms LineS.stack_iff
-- LineSK94Carry: 39 theorems
#print axioms LineS.deep_mul
#print axioms LineS.deep_natAbs
#print axioms LineS.tc_expand
#print axioms LineS.tdr_coprime
#print axioms LineS.hensel_step
#print axioms LineS.hensel_pow
#print axioms LineS.prime_root
#print axioms LineS.deep_root_nat
#print axioms LineS.deep_root
#print axioms LineS.deep_root_neg
#print axioms LineS.aligned_iff_deep
#print axioms LineS.deep_mod_nat
#print axioms LineS.deep_mod
#print axioms LineS.aligned_three
#print axioms LineS.twin_level
#print axioms LineS.aligned_twin
#print axioms LineS.twin_out
#print axioms LineS.poly_support
#print axioms LineS.poly_inherit
#print axioms LineS.not_prime_of_dvd
#print axioms LineS.inherit_twin
#print axioms LineS.fresh_twin
#print axioms LineS.tower_square
#print axioms LineS.tower_coprime
#print axioms LineS.tower_three_up
#print axioms LineS.tower_value_aligned
#print axioms LineS.ray_square
#print axioms LineS.ray_coprime
#print axioms LineS.ray_three
#print axioms LineS.ray_window
#print axioms LineS.double_deep
#print axioms LineS.double_coprime
#print axioms LineS.double_not_prime
#print axioms LineS.aligned_neg
#print axioms LineS.tower_drop
#print axioms LineS.ray_drop
#print axioms LineS.double_drop
#print axioms LineS.edge_aligned
#print axioms LineS.box_edge
-- LineSK95Period: 48 theorems
#print axioms LineS.nine_pow
#print axioms LineS.pos_sq
#print axioms LineS.ray_shift
#print axioms LineS.dist_square
#print axioms LineS.dist_law
#print axioms LineS.dist_back
#print axioms LineS.cop_three
#print axioms LineS.gear_not_six
#print axioms LineS.period_dvd
#print axioms LineS.fermat_half
#print axioms LineS.period_of_prime
#print axioms LineS.period_half
#print axioms LineS.period_sub_one
#print axioms LineS.strike_class
#print axioms LineS.first_lt_period
#print axioms LineS.first_iff
#print axioms LineS.recur_iff
#print axioms LineS.period_le_half
#print axioms LineS.meets_pm
#print axioms LineS.meets_neg
#print axioms LineS.meets_mod
#print axioms LineS.meets_three
#print axioms LineS.meets_pow
#print axioms LineS.zmod_nine
#print axioms LineS.zmod_ne
#print axioms LineS.orbit_roots
#print axioms LineS.meets_iff_orbit
#print axioms LineS.meets_iff_pow
#print axioms LineS.meets_every_iff
#print axioms LineS.period_three
#print axioms LineS.period_minus
#print axioms LineS.period_deep
#print axioms LineS.cube_test
#print axioms LineS.three_part
#print axioms LineS.period_cube
#print axioms LineS.cube_root_one
#print axioms LineS.period_free
#print axioms LineS.tdr_sq
#print axioms LineS.row_three
#print axioms LineS.class_free
#print axioms LineS.cleared_coprime
#print axioms LineS.cleared_window
#print axioms LineS.cleared_exists
#print axioms LineS.member_strikes
#print axioms LineS.member_first
#print axioms LineS.member_period
#print axioms LineS.twin_blocks
#print axioms LineS.window_member
-- LineSK96Sink: 11 theorems
#print axioms LineS.sink_neg
#print axioms LineS.prime_dvd_cases
#print axioms LineS.sink_closed
#print axioms LineS.strike_descends
#print axioms LineS.strike_descends'
#print axioms LineS.strike_step_of
#print axioms LineS.down_step
#print axioms LineS.twin_sink_aux
#print axioms LineS.twin_sink
#print axioms LineS.twin_sink_lt
#print axioms LineS.leg_sink
-- LineSK97Floor: 30 theorems
#print axioms LineS.above_ne
#print axioms LineS.floor_keep
#print axioms LineS.abs_dvd_of
#print axioms LineS.pstep_creach
#print axioms LineS.pstep_lt_aux
#print axioms LineS.pstep_lt
#print axioms LineS.sink_no_pstep
#print axioms LineS.freach_above
#print axioms LineS.freach_creach
#print axioms LineS.floor_end_aux
#print axioms LineS.floor_end
#print axioms LineS.maximal_end
#print axioms LineS.floor_dichotomy
#print axioms LineS.tc_iter_ge
#print axioms LineS.leg_above
#print axioms LineS.leg_dichotomy
#print axioms LineS.slot_floor
#print axioms LineS.level_high
#print axioms LineS.high_twin
#print axioms LineS.twin_iff_reach
#print axioms LineS.split_one
#print axioms LineS.split_neg
#print axioms LineS.class_floor
#print axioms LineS.slot_no_deep
#print axioms LineS.deep_slot
#print axioms LineS.level_floor
#print axioms LineS.floor_high
#print axioms LineS.col_of_prime
#print axioms LineS.leg_step
#print axioms LineS.leg_not_stop
-- LineSK98Slot: 21 theorems
#print axioms LineS.tower_add_two
#print axioms LineS.tower_sub_two
#print axioms LineS.ls_congr
#print axioms LineS.ls_square
#print axioms LineS.leg_plus
#print axioms LineS.leg_minus
#print axioms LineS.side_law
#print axioms LineS.slot_ls
#print axioms LineS.slot_one_four
#print axioms LineS.slot_three_four
#print axioms LineS.side_cell
#print axioms LineS.two_eight
#print axioms LineS.side_cell_eight
#print axioms LineS.plus_cell
#print axioms LineS.minus_cell
#print axioms LineS.base_three_cell
#print axioms LineS.base_eleven_cell
#print axioms LineS.three_char
#print axioms LineS.neg_one_sq
#print axioms LineS.side_cell_three
#print axioms LineS.minus_leg_three
-- LineSK99Reach: 26 theorems
#print axioms LineS.tower_add_prod
#print axioms LineS.tower_sub_prod
#print axioms LineS.pow_class
#print axioms LineS.pow_class_int
#print axioms LineS.sq_plus_add
#print axioms LineS.sq_plus_sub
#print axioms LineS.sq_minus_add
#print axioms LineS.sq_minus_sub
#print axioms LineS.leg_square
#print axioms LineS.cube_plus
#print axioms LineS.cube_minus
#print axioms LineS.cube_conj
#print axioms LineS.quot_plus
#print axioms LineS.quot_minus
#print axioms LineS.shadow_plus
#print axioms LineS.shadow_minus
#print axioms LineS.not_dvd_lower
#print axioms LineS.shadow_ls_plus
#print axioms LineS.shadow_ls_minus
#print axioms LineS.pow_level
#print axioms LineS.nine_plus
#print axioms LineS.nine_minus
#print axioms LineS.cyc_pow
#print axioms LineS.root_depth
#print axioms LineS.root_three
#print axioms LineS.slot_pow
-- LineSK100Part: 19 theorems
#print axioms LineS.slot_member
#print axioms LineS.above_iff
#print axioms LineS.gear_col
#print axioms LineS.member_coprime_six
#print axioms LineS.stop_iff
#print axioms LineS.prod_stop
#print axioms LineS.cell_stop
#print axioms LineS.two_big
#print axioms LineS.inv_unique
#print axioms LineS.inv_eq
#print axioms LineS.inv_flip
#print axioms LineS.pair_sign
#print axioms LineS.level_down
#print axioms LineS.floor_up
#print axioms LineS.stop_up
#print axioms LineS.stop_neg
#print axioms LineS.slot_step
#print axioms LineS.twin_slot_gear
#print axioms LineS.pow_level_minus
-- LineSK101Depth: 16 theorems
#print axioms LineS.pm_mul
#print axioms LineS.pm_cancel
#print axioms LineS.pm_neg
#print axioms LineS.pm_prod
#print axioms LineS.depth_mono
#print axioms LineS.depth_pair
#print axioms LineS.least_twice
#print axioms LineS.two_depth
#print axioms LineS.member_level
#print axioms LineS.member_level'
#print axioms LineS.member_prod
#print axioms LineS.gear_level
#print axioms LineS.lattice_above
#print axioms LineS.step_down
#print axioms LineS.floor_col
#print axioms LineS.cell_walk
-- LineSK102Keep: 3 theorems
#print axioms LineS.keep_gear
#print axioms LineS.keep_both
#print axioms LineS.keep_step
-- LineSK103Shallow: 6 theorems
#print axioms LineS.pow_lift
#print axioms LineS.pow_keep_one
#print axioms LineS.pow_keep
#print axioms LineS.shallow_single
#print axioms LineS.slot_single
#print axioms LineS.slot_tooth
#print axioms LineS.high_reach

#print axioms LineS.deep_size
#print axioms LineS.deep_high
#print axioms LineS.level_deep

#print axioms LineS.cover_tooth
#print axioms LineS.miss_factor
#print axioms LineS.cover_link
#print axioms LineS.cover_deep
#print axioms LineS.cover_free
#print axioms LineS.regime_two
#print axioms LineS.iter_modEq
#print axioms LineS.tooth_glue
#print axioms LineS.tooth_glue_iff
#print axioms LineS.cone_window_prime
#print axioms LineS.cone_window_pair
#print axioms LineS.deep_window_twin
#print axioms LineS.deep_dvd
#print axioms LineS.deep_odd
#print axioms LineS.deep_six
#print axioms LineS.deep_two
#print axioms LineS.int_not_prime_mul
#print axioms LineS.six_pow_ge
#print axioms LineS.toothP_comp
#print axioms LineS.toothM_comp
#print axioms LineS.pm_form
#print axioms LineS.abs_class
#print axioms LineS.prime_abs_two
#print axioms LineS.N_not_dvd_two
#print axioms LineS.toothP_alg
#print axioms LineS.toothM_alg
#print axioms LineS.toothP_of_deep
#print axioms LineS.toothM_of_deep
#print axioms LineS.band_cert
#print axioms LineS.prime_deep
#print axioms LineS.band_conv
#print axioms LineS.tooth_strip
#print axioms LineS.zone_twin
#print axioms LineS.band_open_iff
#print axioms LineS.band_twin_unb
#print axioms LineS.tc_27
#print axioms LineS.tower_cube
#print axioms LineS.cube_floor_lt
#print axioms LineS.band_tower
#print axioms LineS.sc_ge
#print axioms LineS.sc_27
#print axioms LineS.twist_cube
#print axioms LineS.band_twist
#print axioms LineS.gear_coprime
#print axioms LineS.gear_strike
#print axioms LineS.toothP_gear
#print axioms LineS.toothM_gear
#print axioms LineS.band_gear_P
#print axioms LineS.band_gear_M
#print axioms LineS.deep_line
#print axioms LineS.deep_half
#print axioms LineS.half_deep
#print axioms LineS.deep_iff
#print axioms LineS.deep_transfer
#print axioms LineS.cover_half
#print axioms LineS.line_twin
#print axioms LineS.band_line
#print axioms LineS.band_deep
#print axioms LineS.cap_four
#print axioms LineS.cap
#print axioms LineS.cap_dvd
#print axioms LineS.cap_le
#print axioms LineS.nine_split
#print axioms LineS.cap_lift
#print axioms LineS.cap_union
