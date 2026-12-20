/**
 * Closed-Loop Epistemic Text Ingestion & Metacognitive Comprehension Calibration Engine
 * (`ts/src/epistemic-comprehension.ts`).
 *
 * Solves the core illusion-of-understanding problem in text ingestion:
 * instead of treating low token perplexity or RAG chunk storage as "understanding", DICK:
 *   1. Lifts ingested text sentences into formal typed definitions, taxonomic/property beliefs
 *      (`ProbabilisticLogicTMS`), signed causal mechanisms (`StructuralCausalModel`), and
 *      quantitative invariants (partition sums, arithmetic ledgers, hard operating bounds).
 *   2. Identifies `UNGROUNDED_SYMBOL` gaps (terms used as causal/logical arguments that are neither
 *      defined in the text nor grounded in DICK's ontology) and `OPAQUE_UNPARSED` sentences.
 *   3. Predicts *a priori* comprehension confidence `predictedConfidence` via an online-learned
 *      metacognitive linear-logistic calibrator `OnlineComprehensionCalibrator` BEFORE testing.
 *   4. Withholds the raw surface text and executes a **Closed-Book Self-Examination Suite**:
 *        - Multi-hop transitive deduction & causal forward propagation (`A -> B -> C`),
 *        - Anti-fallacy asymmetry check (rejecting backward causal fallacy `do(C=1) => A`),
 *        - Counterfactual mediator-blocking check (`do(A=1, B=0) => C stays baseline`),
 *        - TMS logical contradiction & quantitative invariant consistency verification.
 *   5. Compares `predictedConfidence` against objective closed-book verification `verifiedScore`,
 *      updates the metacognitive calibrator weights via Brier-loss gradient descent (shrinking
 *      overconfidence / illusion-of-understanding over experience), admits verified claims into
 *      persistent session memory, quarantines unverified/contradictory claims, and synthesizes
 *      targeted clarifying questions for every comprehension gap.
 */
import { StructuralCausalModel } from "./causal.js";
import { ProbabilisticLogicTMS, type KnowledgeGraphAdapter } from "./logic-tms.js";
export type ExtractedClaimKind = "definition" | "taxonomic_isa" | "property_rel" | "causal_edge" | "quantitative_binding" | "quantitative_bound";
export interface ExtractedTextClaim {
    id: string;
    sentenceIndex: number;
    rawSentence: string;
    kind: ExtractedClaimKind;
    subject: string;
    relation: string;
    object: string;
    scopeCondition?: string;
    defeasible?: boolean;
    exceptionOverride?: boolean;
    quantifier?: "universal" | "existential";
    negated?: boolean;
    polarity?: 1 | -1;
    numericValue?: number;
    numericUnit?: string;
    boundKind?: "max" | "min";
    status: "admitted" | "quarantined";
    quarantineReason?: string;
}
export interface ComprehensionProbeResult {
    id: string;
    kind: "multihop_causal_entailment" | "causal_mediation_counterfactual" | "anti_fallacy_asymmetry" | "regime_switching_counterfactual" | "defeasible_specificity_override" | "temporal_precedence_consistency" | "taxonomic_process_composition" | "necessary_vs_sufficient_asymmetry" | "disjunctive_syllogism_elimination" | "physical_law_conservation" | "transitive_comparative_deduction" | "celarent_universal_exclusion" | "biconditional_equivalence_symmetry" | "existential_subcontrary_compatibility" | "modus_tollens_chain_deduction" | "conjunctive_prerequisite_interlock" | "symmetric_transitive_equivalence" | "exclusive_xor_elimination" | "cardinality_cap_saturation" | "constructive_dilemma_proof_by_cases" | "destructive_dilemma_contrapositive" | "camestres_shared_predicate_exclusion" | "darii_ferio_existential_syllogism" | "baroco_festino_existential_exclusion" | "darapti_felapton_shared_subtype_witness" | "subset_cardinality_monotonicity" | "frechet_conjunction_probability_bound" | "inclusion_exclusion_union_probability" | "bayes_conditional_probability_reconciliation" | "total_probability_partition_reconciliation" | "expected_value_lottery_reconciliation" | "markov_chebyshev_tail_probability_bound" | "variance_covariance_psd_reconciliation" | "markov_stationary_detailed_balance" | "shannon_entropy_reconciliation" | "binomial_trial_moment_reconciliation" | "poisson_variance_rate_reconciliation" | "kl_divergence_gibbs_reconciliation" | "geometric_first_success_reconciliation" | "mutual_information_entropy_reconciliation" | "littles_queueing_law_reconciliation" | "exponential_memoryless_hazard_reconciliation" | "mm1_queueing_sojourn_reconciliation" | "uniform_interval_moment_reconciliation" | "gaussian_zscore_standardization_reconciliation" | "hypergeometric_fpc_moment_reconciliation" | "negative_binomial_waiting_reconciliation" | "jensen_shannon_divergence_reconciliation" | "erlang_b_blocking_loss_reconciliation" | "pareto_heavy_tail_mean_reconciliation" | "wien_blackbody_displacement_conservation" | "chi_squared_variance_reconciliation" | "planck_photon_energy_conservation" | "beta_distribution_mean_reconciliation" | "lc_resonant_frequency_conservation" | "coupon_collector_expected_draws_reconciliation" | "rc_cutoff_frequency_conservation" | "zipf_rank_frequency_reconciliation" | "radioactive_half_life_decay_conservation" | "student_t_variance_reconciliation" | "optical_diopter_focal_length_conservation" | "gamma_shape_rate_mean_reconciliation" | "decibel_power_gain_conservation" | "hash_pairwise_collision_reconciliation" | "angular_velocity_period_conservation" | "laplace_double_exponential_variance_reconciliation" | "spring_mass_oscillation_period_conservation" | "multinomial_negative_covariance_reconciliation" | "torricelli_efflux_speed_conservation" | "weibull_survival_probability_reconciliation" | "snell_refraction_law_conservation" | "lognormal_median_reconciliation" | "bragg_xray_diffraction_conservation" | "gumbel_extreme_value_variance_reconciliation" | "malus_polarizer_intensity_conservation" | "rayleigh_variance_reconciliation" | "brewster_polarization_angle_conservation" | "erlang_multistage_variance_reconciliation" | "doppler_acoustic_frequency_shift_conservation" | "logistic_distribution_variance_reconciliation" | "pascal_hydraulic_press_force_conservation" | "irwin_hall_uniform_sum_variance_reconciliation" | "thin_lens_gaussian_imaging_conservation" | "dirichlet_simplex_marginal_variance_reconciliation" | "wheatstone_bridge_resistance_ratio_conservation" | "fisher_f_distribution_mean_reconciliation" | "non_inverting_opamp_voltage_gain_conservation" | "bates_uniform_mean_variance_reconciliation" | "compton_xray_wavelength_shift_conservation" | "triangular_distribution_variance_reconciliation" | "fresnel_normal_reflectance_conservation" | "arcsine_distribution_variance_reconciliation" | "atwood_pulley_acceleration_conservation" | "kumaraswamy_distribution_median_reconciliation" | "rc_time_constant_conservation" | "maxwell_boltzmann_second_moment_reconciliation" | "rl_inductive_time_constant_conservation" | "lomax_distribution_mean_reconciliation" | "young_double_slit_fringe_spacing_conservation" | "nakagami_power_variance_reconciliation" | "rydberg_hydrogen_transition_wavelength_conservation" | "inverse_gaussian_variance_conservation" | "rlc_quality_factor_conservation" | "fisk_log_logistic_mean_conservation" | "ideal_transformer_turns_voltage_conservation" | "frechet_extreme_value_median_reconciliation" | "kepler_third_law_orbital_period_conservation" | "burr_xii_distribution_median_reconciliation" | "supersonic_mach_cone_angle_conservation" | "dagum_distribution_median_reconciliation" | "helmholtz_coil_midpoint_field_conservation" | "gompertz_survival_median_reconciliation" | "jurin_capillary_rise_height_conservation" | "benini_distribution_median_reconciliation" | "fabry_perot_finesse_conservation" | "birnbaum_saunders_variance_reconciliation" | "roche_rigid_tidal_limit_conservation" | "topp_leone_distribution_median_reconciliation" | "moseley_kalpha_xray_energy_conservation" | "chen_distribution_median_reconciliation" | "sagnac_interferometer_fringe_shift_conservation" | "wigner_semicircle_variance_reconciliation" | "larmor_precession_frequency_conservation" | "marchenko_pastur_upper_edge_reconciliation" | "alfven_mhd_wave_speed_conservation" | "shanker_distribution_mean_reconciliation" | "langmuir_plasma_frequency_conservation" | "xgamma_distribution_mean_reconciliation" | "debye_screening_length_conservation" | "akasha_distribution_mean_reconciliation" | "biot_savart_loop_field_conservation" | "ishita_distribution_mean_reconciliation" | "poynting_radiation_pressure_conservation" | "sujatha_distribution_mean_reconciliation" | "josephson_junction_frequency_conservation" | "aradhana_distribution_mean_reconciliation" | "cherenkov_cone_angle_conservation" | "pranav_distribution_mean_reconciliation" | "von_klitzing_hall_resistance_conservation" | "rani_distribution_mean_reconciliation" | "cyclotron_gyration_frequency_conservation" | "amarendra_distribution_mean_reconciliation" | "lorentz_magnetic_force_conservation" | "devya_distribution_mean_reconciliation" | "faraday_induction_emf_conservation" | "shambhu_distribution_mean_reconciliation" | "de_broglie_matter_wavelength_conservation" | "garima_distribution_mean_reconciliation" | "skin_depth_electromagnetic_conservation" | "rama_distribution_mean_reconciliation" | "acoustic_impedance_reflection_conservation" | "janardan_distribution_mean_reconciliation" | "nernst_membrane_potential_conservation" | "shukla_distribution_mean_reconciliation" | "michaelis_menten_velocity_conservation" | "chris_jerry_distribution_mean_reconciliation" | "mosfet_saturation_current_conservation" | "lindley_distribution_mean_reconciliation" | "hagen_poiseuille_flow_conservation" | "zeghdoudi_distribution_mean_reconciliation" | "stokes_settling_velocity_conservation" | "xlindley_distribution_mean_reconciliation" | "henderson_hasselbalch_ph_conservation" | "ailamujia_distribution_mean_reconciliation" | "beer_lambert_absorbance_conservation" | "suja_distribution_mean_reconciliation" | "hall_effect_voltage_conservation" | "komal_distribution_mean_reconciliation" | "langmuir_adsorption_coverage_conservation" | "bilal_distribution_mean_reconciliation" | "raoult_vapor_pressure_conservation" | "exponentiated_exponential_mean_reconciliation" | "vant_hoff_osmotic_pressure_conservation" | "graham_effusion_ratio_conservation" | "seebeck_thermoelectric_voltage_conservation" | "newton_cooling_temperature_conservation" | "quasi_lindley_distribution_mean_reconciliation" | "arrhenius_rate_constant_conservation" | "inverse_gamma_distribution_mean_reconciliation" | "clausius_clapeyron_vapor_pressure_conservation" | "beta_prime_distribution_mean_reconciliation" | "darcy_porous_seepage_flow_conservation" | "inverse_chi_squared_mean_reconciliation" | "henry_gas_solubility_conservation" | "yule_simon_distribution_mean_reconciliation" | "wiedemann_franz_thermal_conductivity_conservation" | "logarithmic_series_distribution_mean_reconciliation" | "carnot_heat_engine_efficiency_conservation" | "half_normal_distribution_mean_reconciliation" | "torricelli_efflux_velocity_conservation" | "borel_branching_distribution_mean_reconciliation" | "brewster_polarization_angle_conservation" | "skellam_poisson_difference_variance_reconciliation" | "malus_polarizer_intensity_conservation" | "benford_leading_digit_probability_reconciliation" | "compton_scattering_shift_conservation" | "chi_distribution_mean_reconciliation" | "otto_cycle_efficiency_conservation" | "brayton_cycle_efficiency_conservation" | "diesel_cycle_efficiency_conservation" | "beta_binomial_mean_reconciliation" | "optical_critical_angle_conservation" | "negative_hypergeometric_mean_reconciliation" | "pouillet_wire_resistance_conservation" | "polya_aeppli_mean_reconciliation" | "archimedes_buoyant_force_conservation" | "delaporte_distribution_mean_reconciliation" | "manning_open_channel_velocity_conservation" | "discrete_weibull_survival_reconciliation" | "lorentz_time_dilation_conservation" | "dirichlet_multinomial_variance_reconciliation" | "atkinson_cycle_efficiency_conservation" | "log_cauchy_median_reconciliation" | "sabine_reverberation_time_conservation" | "zeta_power_law_ratio_reconciliation" | "fick_diffusive_molar_flux_conservation" | "com_poisson_successive_ratio_reconciliation" | "van_der_waals_real_gas_pressure_conservation" | "tsiolkovsky_rocket_deltav_conservation" | "vis_viva_orbital_velocity_conservation" | "stirling_engine_isothermal_work_conservation" | "folded_normal_second_moment_reconciliation" | "weber_droplet_number_conservation" | "froude_open_channel_number_conservation" | "erlang_waiting_mean_reconciliation" | "biot_lumped_capacitance_number_conservation" | "raised_cosine_variance_reconciliation" | "strouhal_vortex_shedding_number_conservation" | "kesten_mckay_spectral_edge_reconciliation" | "prandtl_momentum_thermal_number_conservation" | "u_quadratic_variance_reconciliation" | "bond_eotvos_capillary_number_conservation" | "knudsen_rarefied_flow_number_conservation" | "peclet_advection_diffusion_number_conservation" | "nusselt_convective_heat_number_conservation" | "sherwood_convective_mass_number_conservation" | "pert_beta_mean_reconciliation" | "schmidt_momentum_mass_number_conservation" | "log_uniform_reciprocal_mean_reconciliation" | "lewis_thermal_mass_number_conservation" | "damkohler_reaction_residence_number_conservation" | "capillary_viscous_interfacial_number_conservation" | "ohnesorge_viscous_capillary_number_conservation" | "deborah_viscoelastic_relaxation_number_conservation" | "rossby_coriolis_geophysical_number_conservation" | "ekman_rotating_viscous_number_conservation" | "hartmann_mhd_lorentz_number_conservation" | "graetz_thermal_entrance_number_conservation" | "wrapped_cauchy_circular_variance_conservation" | "brinkman_viscous_dissipation_number_conservation" | "dean_curved_pipe_vortex_number_conservation" | "womersley_pulsatile_arterial_number_conservation" | "cardioid_circular_variance_conservation" | "marangoni_thermocapillary_number_conservation" | "jakob_phase_change_enthalpy_number_conservation" | "eckert_compressible_enthalpy_number_conservation" | "galilei_gravity_viscous_number_conservation" | "magnetic_reynolds_dynamo_number_conservation" | "lundquist_alfven_reconnection_number_conservation" | "stuart_mhd_interaction_number_conservation" | "elsasser_dynamo_magnetostrophic_number_conservation" | "grashof_natural_convection_number_conservation" | "bejan_irreversible_pressure_drop_number_conservation" | "eotvos_bubble_buoyancy_number_conservation" | "roshko_vortex_shedding_number_conservation" | "shields_sediment_incipient_motion_conservation" | "rouse_suspended_sediment_number_conservation" | "stefan_solidification_phase_change_conservation" | "generalized_pareto_pot_mean_reconciliation" | "tukey_lambda_quantile_iqr_reconciliation" | "bagnold_granular_shear_number_conservation" | "morton_bubble_viscosity_capillary_number_conservation" | "rician_fading_second_moment_reconciliation" | "skew_normal_delta_shift_reconciliation" | "boussinesq_buoyant_plume_number_conservation" | "ursell_shallow_water_nonlinearity_conservation" | "hoyt_quadrature_major_variance_reconciliation" | "iribarren_surf_similarity_number_conservation" | "keulegan_carpenter_oscillatory_number_conservation" | "thiele_porous_catalyst_modulus_conservation" | "bodenstein_axial_dispersion_number_conservation" | "stanton_convective_heat_transfer_number_conservation" | "colburn_heat_transfer_jh_factor_conservation" | "hatta_reactive_absorption_number_conservation" | "lockhart_martinelli_two_phase_parameter_conservation" | "gradient_richardson_shear_stability_number_conservation" | "weissenberg_viscoelastic_shear_number_conservation" | "bingham_viscoplastic_yield_number_conservation" | "sommerfeld_journal_bearing_number_conservation" | "archard_sliding_wear_loss_reconciliation" | "wakeby_flood_frequency_median_reconciliation" | "karlovitz_turbulent_flame_number_conservation" | "semenov_thermal_runaway_number_conservation" | "forchheimer_non_darcy_porous_number_conservation" | "dukhin_electrokinetic_surface_conduction_conservation" | "frank_kamenetskii_conductive_ignition_conservation" | "markstein_flame_stretch_number_conservation" | "zeldovich_combustion_activation_number_conservation" | "spalding_droplet_vaporization_transfer_number_conservation" | "taylor_couette_centrifugal_number_conservation" | "gortler_concave_boundary_layer_number_conservation" | "blake_kozeny_packed_bed_reynolds_conservation" | "hersey_stribeck_lubrication_number_conservation" | "casson_blood_yield_number_conservation" | "alfven_mach_magnetosheath_number_conservation" | "ostrogradsky_internal_heating_number_conservation" | "batchelor_turbulent_scalar_scale_ratio_conservation" | "corrsin_turbulent_shear_isotropy_conservation" | "cowling_mhd_magnetic_energy_ratio_conservation" | "plasma_beta_thermal_magnetic_pressure_conservation" | "hall_electron_magnetization_parameter_conservation" | "ozmidov_stratified_overturn_scale_conservation" | "porous_darcy_permeability_number_conservation" | "darcy_weisbach_pipe_head_loss_conservation" | "herschel_bulkley_apparent_viscosity_conservation" | "gibbs_donnan_membrane_counterion_ratio_conservation" | "starling_transcapillary_filtration_flux_conservation" | "hill_allosteric_fractional_occupancy_conservation" | "freundlich_heterogeneous_adsorption_capacity_conservation" | "kirpichev_boundary_heat_flux_number_conservation" | "gukhman_adiabatic_evaporation_number_conservation" | "saville_electrohydrodynamic_stress_number_conservation" | "cross_shear_thinning_rheology_viscosity_conservation" | "sisko_high_shear_power_law_viscosity_conservation" | "carreau_viscoelastic_shear_thinning_viscosity_conservation" | "langelier_carbonate_saturation_index_conservation" | "ryznar_water_stability_index_conservation" | "monod_chemostat_specific_growth_rate_conservation" | "haldane_substrate_inhibited_growth_rate_conservation" | "lineweaver_burk_double_reciprocal_velocity_conservation" | "nernst_planck_electrodiffusive_ionic_flux_conservation" | "fenske_minimum_distillation_stages_conservation" | "kremser_countercurrent_absorption_recovery_conservation" | "chandrasekhar_magnetoconvection_number_conservation" | "hinze_turbulent_emulsion_drop_diameter_conservation" | "streeter_phelps_initial_oxygen_deficit_rate_conservation" | "gapon_soil_cation_exchange_selectivity_conservation" | "vanselow_ion_exchange_mole_selectivity_conservation" | "lykov_porous_moisture_thermal_diffusivity_conservation" | "posnov_thermogradient_moisture_migration_conservation" | "kossovich_evaporative_drying_heat_number_conservation" | "bulygin_vapor_pressure_drying_number_conservation" | "predvoditelev_transient_cooling_rate_number_conservation" | "pomerantsev_volumetric_heat_source_number_conservation" | "rebinder_sensible_to_evaporative_drying_number_conservation" | "miniovich_porous_filter_permeability_number_conservation" | "fedorov_fluidized_particle_settling_number_conservation" | "kondratyev_regular_thermal_regime_uniformity_conservation" | "leverett_porous_capillary_j_function_conservation" | "horton_transient_infiltration_excess_depth_conservation" | "turc_catchment_evapotranspiration_balance_conservation" | "kostiakov_power_law_cumulative_infiltration_conservation" | "chezy_open_channel_uniform_velocity_conservation" | "rittinger_comminution_surface_energy_conservation" | "scheil_gulliver_solidification_solute_conservation" | "budyko_radiative_dryness_index_conservation" | "priestley_taylor_equilibrium_evaporation_conservation" | "green_ampt_wetting_front_infiltration_rate_conservation" | "philip_two_term_sorptive_infiltration_conservation" | "holtan_available_storage_infiltration_rate_conservation" | "bazin_open_channel_discharge_coefficient_conservation" | "strickler_gravel_bed_smoothness_coefficient_conservation" | "gaudin_schuhmann_comminution_passing_fraction_conservation" | "rammler_pulverized_particle_attenuation_exponent_conservation" | "avrami_isothermal_extended_volume_fraction_conservation" | "penman_combination_evaporation_balance_conservation" | "thornthwaite_monthly_potential_evapotranspiration_conservation" | "blaney_criddle_consumptive_use_factor_conservation" | "hargreaves_samani_reference_evapotranspiration_conservation" | "makkink_radiation_evapotranspiration_conservation" | "oudin_temperature_potential_evapotranspiration_conservation" | "exner_sediment_continuity_bed_aggradation_conservation" | "engelund_hansen_total_sediment_load_conservation" | "terzaghi_effective_vertical_stress_conservation" | "skempton_undrained_excess_pore_pressure_conservation" | "atterberg_clay_liquidity_index_conservation" | "dupuit_forchheimer_phreatic_seepage_discharge_conservation" | "hantush_jacob_leaky_aquifer_factor_conservation" | "casagrande_a_line_plasticity_index_conservation" | "thiem_confined_steady_pumping_rate_conservation" | "hvorslev_borehole_slug_conductivity_conservation" | "bouwer_rice_unconfined_slug_conductivity_conservation" | "westergaard_stratified_vertical_stress_conservation" | "newmark_circular_footing_centerline_stress_conservation" | "vesic_cavity_expansion_rigidity_index_conservation" | "meyerhof_eccentric_footing_line_capacity_conservation" | "janbu_corrected_slice_safety_factor_conservation" | "fellenius_ordinary_slice_safety_factor_conservation" | "vanrijn_suspended_reference_concentration_conservation" | "zyserman_fredsoe_sheet_flow_concentration_conservation" | "ackers_white_alluvial_transport_parameter_conservation" | "theis_transient_confined_well_drawdown_conservation" | "boulton_delayed_yield_drainage_length_conservation" | "meyerpeter_muller_gravel_bedload_intensity_conservation" | "schmertmann_strain_influence_footing_settlement_conservation" | "jaky_at_rest_horizontal_earth_stress_conservation" | "hardin_small_strain_resonant_shear_modulus_conservation" | "drnevich_hyperbolic_secant_shear_modulus_conservation" | "menard_borehole_pressuremeter_modulus_conservation" | "marchetti_flat_dilatometer_material_index_conservation" | "mononobe_okabe_seismic_wall_thrust_conservation" | "ishihara_liquefaction_cyclic_stress_ratio_conservation" | "brinch_hansen_undrained_bearing_capacity_conservation" | "hjulstrom_fluvial_entrainment_velocity_conservation" | "carman_kozeny_packed_bed_pressure_gradient_conservation" | "gidaspow_dense_fluidized_interphase_drag_conservation" | "moench_double_porosity_fracture_drawdown_conservation" | "morgenstern_price_interslice_safety_factor_conservation" | "darendeli_curvature_cyclic_shear_modulus_conservation" | "mindlin_subsurface_point_load_stress_conservation" | "burmister_two_layer_pavement_deflection_conservation" | "winkler_subgrade_beam_deflection_conservation" | "pasternak_shear_layer_subgrade_reaction_conservation" | "broms_cohesive_lateral_pile_capacity_conservation" | "yalin_saltation_bedload_intensity_conservation" | "matlock_soft_clay_cyclic_py_resistance_conservation" | "vlasov_thin_walled_warping_stress_conservation" | "idriss_magnitude_scaled_liquefaction_resistance_conservation" | "barton_rock_joint_shear_strength_conservation" | "bandis_hyperbolic_joint_closure_conservation" | "deere_rock_quality_designation_conservation" | "bieniawski_rmr_deformation_modulus_conservation" | "gassmann_fluid_substitution_bulk_modulus_conservation" | "klinkenberg_gas_slippage_permeability_conservation" | "timoshenko_shear_beam_tip_deflection_conservation" | "ramberg_osgood_elastoplastic_strain_conservation" | "basquin_total_fatigue_strain_amplitude_conservation" | "reissner_mindlin_plate_shear_resultant_conservation" | "shanley_inelastic_column_buckling_conservation" | "palmgren_miner_cumulative_fatigue_damage_conservation" | "goodman_mean_stress_fatigue_utilization_conservation" | "soderberg_yield_fatigue_utilization_conservation" | "dugdale_strip_yield_ctod_conservation" | "barenblatt_cohesive_zone_energy_conservation" | "drucker_prager_pressure_yield_conservation" | "ludwik_strain_hardening_flow_stress_conservation" | "hollomon_power_law_true_stress_conservation" | "voce_saturation_hardening_stress_conservation" | "tresca_maximum_shear_yield_conservation" | "huber_biaxial_distortion_energy_yield_conservation" | "johnson_cook_viscoplastic_dynamic_flow_conservation" | "norton_power_law_steady_creep_conservation" | "larson_miller_creep_rupture_parameter_conservation" | "monkman_grant_creep_rupture_time_conservation" | "kachanov_continuum_damage_effective_stress_conservation" | "paris_erdogan_fatigue_crack_growth_conservation" | "gurson_tvergaard_porous_void_yield_conservation" | "neuber_notch_hyperbola_energy_product_conservation" | "peterson_fatigue_notch_sensitivity_conservation" | "lame_thick_cylinder_bore_hoop_stress_conservation" | "orowan_dislocation_loop_bypass_shear_conservation" | "hall_petch_grain_boundary_yield_conservation" | "cottrell_solute_pinning_stress_conservation" | "nabarro_herring_lattice_creep_conservation" | "coble_grain_boundary_creep_conservation" | "lever_rule_phase_fraction_conservation" | "sieverts_diatomic_gas_solubility_conservation" | "darken_chemical_interdiffusivity_conservation" | "zener_dispersoid_grain_pinning_conservation" | "lsw_ostwald_coarsening_radius_conservation" | "stern_geary_corrosion_current_conservation" | "pilling_bedworth_oxide_ratio_conservation" | "wagner_parabolic_oxidation_thickness_conservation" | "mott_schottky_depletion_width_conservation" | "ambipolar_carrier_diffusivity_conservation" | "child_langmuir_space_charge_current_conservation" | "haynes_shockley_drift_mobility_conservation" | "shockley_photovoltaic_max_power_conservation" | "early_transistor_collector_current_conservation" | "sand_chronopotentiometric_transition_time_conservation" | "levich_rotating_disk_limiting_current_conservation" | "randles_sevcik_voltammetric_peak_current_conservation" | "kohlrausch_electrolyte_molar_conductivity_conservation" | "peukert_battery_discharge_time_conservation" | "shepherd_cell_discharge_voltage_conservation" | "tauc_bandgap_absorption_ordinate_conservation" | "urbach_subbandgap_tail_ratio_conservation" | "burstein_moss_bandgap_blueshift_conservation" | "varshni_thermal_bandgap_conservation" | "schawlow_townes_laser_linewidth_conservation" | "purcell_cavity_enhancement_conservation" | "rabi_detuned_flopping_frequency_conservation" | "pockels_half_wave_voltage_conservation" | "kerr_nonlinear_b_integral_conservation" | "spitzer_plasma_resistivity_conservation" | "lawson_fusion_ignition_ratio_conservation" | "troyon_tokamak_beta_limit_conservation" | "eyring_reverberation_time_conservation" | "helmholtz_cavity_resonance_frequency_conservation" | "minnaert_bubble_acoustic_frequency_conservation" | "step_index_fiber_numerical_aperture_conservation" | "fiber_normalized_v_number_conservation" | "rayleigh_gaussian_beam_range_conservation" | "mach_zehnder_phase_differential_conservation" | "brillouin_acoustic_frequency_shift_conservation" | "raman_stokes_photon_energy_conservation" | "soliton_dispersion_length_conservation" | "ultrafast_group_velocity_walkoff_length_conservation" | "petermann_mode_mismatch_splice_transmission_conservation" | "sutton_graves_stagnation_heating_conservation" | "chapman_jouguet_detonation_pressure_conservation" | "oberth_periapsis_speed_conservation" | "hill_gravitational_sphere_radius_conservation" | "roche_rigid_tidal_limit_conservation" | "breguet_jet_cruise_range_conservation" | "prandtl_glauert_compressible_lift_conservation" | "ackeret_supersonic_wave_drag_conservation" | "irwin_mode1_stress_intensity_conservation" | "paris_erdogan_fatigue_crack_growth_conservation" | "archard_sliding_adhesive_wear_volume_conservation" | "euler_bernoulli_cantilever_tip_deflection_conservation" | "timoshenko_shear_beam_deflection_conservation" | "euler_column_critical_buckling_conservation" | "torsion_circular_shaft_twist_conservation" | "thin_cylinder_hoop_stress_conservation" | "hertzian_sphere_contact_radius_conservation" | "stribeck_lubrication_number_conservation" | "reynolds_hydrodynamic_slider_load_conservation" | "sommerfeld_journal_bearing_number_conservation" | "basquin_high_cycle_fatigue_amplitude_conservation" | "coffin_manson_plastic_strain_amplitude_conservation" | "palmgren_miner_cumulative_damage_conservation" | "neuber_elastoplastic_notch_product_conservation" | "darcy_porous_discharge_conservation" | "kozeny_carman_bed_permeability_conservation" | "ergun_packed_bed_pressure_drop_conservation" | "washburn_capillary_penetration_conservation" | "stokes_terminal_settling_speed_conservation" | "wen_yu_fluidization_onset_speed_conservation" | "hagen_poiseuille_pipe_flow_conservation" | "colebrook_turbulent_head_loss_conservation" | "chezy_open_channel_speed_conservation" | "vena_contracta_jet_speed_conservation" | "venturi_throat_flow_rate_conservation" | "pitot_stagnation_flow_speed_conservation" | "gauckler_manning_channel_speed_conservation" | "belanger_conjugate_sequent_depth_conservation" | "levenspiel_cstr_fractional_conversion_conservation" | "rankine_active_lateral_pressure_conservation" | "euler_turbomachine_theoretical_head_conservation" | "pelton_wheel_shaft_power_conservation" | "thoma_cavitation_parameter_conservation" | "affinity_scaled_pump_power_conservation" | "kutta_joukowsky_lift_per_span_conservation" | "betz_wind_power_limit_conservation" | "stokes_einstein_particle_diffusivity_conservation" | "souders_brown_allowable_vapor_speed_conservation" | "tms_logical_consistency" | "quantitative_invariant" | "referential_grounding";
    question: string;
    expected: string;
    actual: string;
    passed: boolean;
}
export interface NeuralPkmConsolidationSample {
    question: string;
    expected: string;
    recalled: string;
    recalledCleanly: boolean;
}
export interface NeuralPkmConsolidationReport {
    consolidated: boolean;
    blockedReason?: string;
    model?: string;
    plasticityMode?: string;
    consolidatedCount: number;
    verifiedRecallCount: number;
    updatedParams?: number;
    initLoss?: number;
    finalLoss?: number;
    latencyMs?: number;
    samples?: NeuralPkmConsolidationSample[];
}
export type ComprehensionGapKind = "ungrounded_symbol" | "logical_contradiction" | "quantitative_inconsistency" | "opaque_unparsed_clause" | "failed_closed_book_probe";
export interface ComprehensionGap {
    kind: ComprehensionGapKind;
    location: string;
    detail: string;
    clarifyingQuestion: string;
}
export interface MetacognitiveCalibrationStep {
    featureVector: number[];
    predictedBeforeTest: number;
    verifiedAfterTest: number;
    surpriseGap: number;
    illusionOfUnderstanding: boolean;
    brierBeforeUpdate: number;
    brierAfterUpdate: number;
    totalIngestionsSeen: number;
    runningMeanBrier: number;
}
export interface TextIngestionReport {
    ingestionId: string;
    verdict: "UNDERSTOOD" | "PARTIALLY_UNDERSTOOD" | "NOT_UNDERSTOOD";
    sentenceCount: number;
    parsedSentenceCount: number;
    structuralCoverage: number;
    symbolGroundingRate: number;
    definedInText: Record<string, string>;
    ungroundedSymbols: string[];
    opaqueSentences: Array<{
        index: number;
        text: string;
    }>;
    claims: ExtractedTextClaim[];
    admittedClaims: ExtractedTextClaim[];
    quarantinedClaims: ExtractedTextClaim[];
    probes: ComprehensionProbeResult[];
    gaps: ComprehensionGap[];
    clarifyingQuestions: string[];
    calibration: MetacognitiveCalibrationStep;
    neuralConsolidation?: NeuralPkmConsolidationReport | null;
    markdownSummary: string;
}
export interface CanonicalUnitQuantity {
    family: string;
    canonicalValue: number;
    canonicalUnit: string;
}
export declare function toCanonicalUnit(value: number, rawUnit?: string): CanonicalUnitQuantity;
/**
 * Online Metacognitive Comprehension Calibrator:
 * Predicts P(understood | structural & neural features) BEFORE closed-book verification,
 * then updates weights via Brier-score gradient descent against objective closed-book probe outcomes.
 */
export declare class OnlineComprehensionCalibrator {
    private weights;
    private count;
    private cumulativeBrier;
    private readonly lr;
    constructor(opts?: {
        initialWeights?: number[];
        learningRate?: number;
    });
    predict(features: number[]): number;
    observeAndUpdate(features: number[], verifiedTarget: number): MetacognitiveCalibrationStep;
    exportState(): {
        weights: number[];
        count: number;
        cumulativeBrier: number;
    };
    loadState(st?: {
        weights?: number[];
        count?: number;
        cumulativeBrier?: number;
    } | null): void;
}
export interface EpistemicComprehensionOptions {
    isKnownSymbol?: (term: string) => boolean;
    kgAdapter?: KnowledgeGraphAdapter | null;
    neuralCompatibilityFn?: (passage: string, claimsSummary: string) => Promise<number> | number;
    neuralConsolidateFn?: (facts: Array<{
        prompt: string;
        target: string;
    }>) => Promise<Omit<NeuralPkmConsolidationReport, "consolidated"> | null>;
    supersedePrior?: boolean;
}
/**
 * Stateful per-session Epistemic Comprehension & Ingested Knowledge Engine.
 * Consolidates ONLY verified claims into session memory while quarantining misunderstood or
 * contradictory claims and answering multi-turn follow-up questions over both!
 */
export declare class EpistemicComprehensionEngine {
    readonly calibrator: OnlineComprehensionCalibrator;
    readonly admittedTms: ProbabilisticLogicTMS;
    readonly admittedScm: StructuralCausalModel;
    readonly admittedRegimeEdges: Array<{
        scope: string;
        subject: string;
        object: string;
        polarity: 1 | -1;
        relation: string;
    }>;
    readonly admittedBoundsByMetric: Map<string, ExtractedTextClaim & {
        sourceIngestionId: string;
    }>;
    readonly admittedMinBoundsByMetric: Map<string, ExtractedTextClaim & {
        sourceIngestionId: string;
    }>;
    readonly admittedCausalByScope: Map<string, ExtractedTextClaim & {
        sourceIngestionId: string;
    }>;
    readonly definedGlossary: Map<string, string>;
    readonly admittedQuantities: Map<string, {
        value: number;
        unit: string;
        sentence: string;
    }>;
    private readonly reports;
    private lastRawPassage;
    private lastIngestOpts;
    getReports(): TextIngestionReport[];
    getLatestReport(): TextIngestionReport | null;
    ingest(rawPassage: string, opts?: EpistemicComprehensionOptions): Promise<TextIngestionReport>;
    /**
     * Multi-Turn Interactive Clarification & Quarantine-Promotion Loop:
     * When the latest ingested text had quarantined gaps (`ungrounded_symbol`, `quantitative_inconsistency`)
     * and the user supplies the missing definition(s) and/or numeric correction(s) on the next turn,
     * patch the passage, re-run closed-book self-verification, and promote unlocked claims into session memory!
     */
    tryResolveClarificationAsync(rawPrompt: string): Promise<{
        handled: boolean;
        route: string;
        answer: string;
        report?: TextIngestionReport;
    } | null>;
    /**
     * Answer multi-turn follow-up questions about what DICK did/didn't understand,
     * calibration progress, quarantined contradictions, or closed-book causal/quantitative
     * inferences over admitted claims!
     */
    tryAnswerFollowUp(rawPrompt: string): {
        handled: boolean;
        route: string;
        answer: string;
    } | null;
}
//# sourceMappingURL=epistemic-comprehension.d.ts.map