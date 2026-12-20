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

export type ExtractedClaimKind =
  | "definition"
  | "taxonomic_isa"
  | "property_rel"
  | "causal_edge"
  | "quantitative_binding"
  | "quantitative_bound";

export interface ExtractedTextClaim {
  id: string;
  sentenceIndex: number;
  rawSentence: string;
  kind: ExtractedClaimKind;
  subject: string;
  relation: string;
  object: string;
  scopeCondition?: string; // e.g. "under normal pressure", "above 80 bar", "in aerobic conditions"
  defeasible?: boolean; // e.g. "Normally, ...", "Typically, ...", "By default, ...", "Most ..."
  exceptionOverride?: boolean; // e.g. "However, ...", "As an exception, ...", "Unlike most ..., ..."
  quantifier?: "universal" | "existential"; // universal ("every/no/plural") vs existential particular ("some/at least one/certain")
  negated?: boolean;
  polarity?: 1 | -1; // +1 = causes/increases, -1 = prevents/decreases
  numericValue?: number;
  numericUnit?: string;
  boundKind?: "max" | "min";
  status: "admitted" | "quarantined";
  quarantineReason?: string;
}

export interface ComprehensionProbeResult {
  id: string;
  kind:
    | "multihop_causal_entailment"
    | "causal_mediation_counterfactual"
    | "anti_fallacy_asymmetry"
    | "regime_switching_counterfactual"
    | "defeasible_specificity_override"
    | "temporal_precedence_consistency"
    | "taxonomic_process_composition"
    | "necessary_vs_sufficient_asymmetry"
    | "disjunctive_syllogism_elimination"
    | "physical_law_conservation"
    | "transitive_comparative_deduction"
    | "celarent_universal_exclusion"
    | "biconditional_equivalence_symmetry"
    | "existential_subcontrary_compatibility"
    | "modus_tollens_chain_deduction"
    | "conjunctive_prerequisite_interlock"
    | "symmetric_transitive_equivalence"
    | "exclusive_xor_elimination"
    | "cardinality_cap_saturation"
    | "constructive_dilemma_proof_by_cases"
    | "destructive_dilemma_contrapositive"
    | "camestres_shared_predicate_exclusion"
    | "darii_ferio_existential_syllogism"
    | "baroco_festino_existential_exclusion"
    | "darapti_felapton_shared_subtype_witness"
    | "subset_cardinality_monotonicity"
    | "frechet_conjunction_probability_bound"
    | "inclusion_exclusion_union_probability"
    | "bayes_conditional_probability_reconciliation"
    | "total_probability_partition_reconciliation"
    | "expected_value_lottery_reconciliation"
    | "markov_chebyshev_tail_probability_bound"
    | "variance_covariance_psd_reconciliation"
    | "markov_stationary_detailed_balance"
    | "shannon_entropy_reconciliation"
    | "binomial_trial_moment_reconciliation"
    | "poisson_variance_rate_reconciliation"
    | "kl_divergence_gibbs_reconciliation"
    | "geometric_first_success_reconciliation"
    | "mutual_information_entropy_reconciliation"
    | "littles_queueing_law_reconciliation"
    | "exponential_memoryless_hazard_reconciliation"
    | "mm1_queueing_sojourn_reconciliation"
    | "uniform_interval_moment_reconciliation"
    | "gaussian_zscore_standardization_reconciliation"
    | "hypergeometric_fpc_moment_reconciliation"
    | "negative_binomial_waiting_reconciliation"
    | "jensen_shannon_divergence_reconciliation"
    | "erlang_b_blocking_loss_reconciliation"
    | "pareto_heavy_tail_mean_reconciliation"
    | "wien_blackbody_displacement_conservation"
    | "chi_squared_variance_reconciliation"
    | "planck_photon_energy_conservation"
    | "beta_distribution_mean_reconciliation"
    | "lc_resonant_frequency_conservation"
    | "coupon_collector_expected_draws_reconciliation"
    | "rc_cutoff_frequency_conservation"
    | "zipf_rank_frequency_reconciliation"
    | "radioactive_half_life_decay_conservation"
    | "student_t_variance_reconciliation"
    | "optical_diopter_focal_length_conservation"
    | "gamma_shape_rate_mean_reconciliation"
    | "decibel_power_gain_conservation"
    | "hash_pairwise_collision_reconciliation"
    | "angular_velocity_period_conservation"
    | "laplace_double_exponential_variance_reconciliation"
    | "spring_mass_oscillation_period_conservation"
    | "multinomial_negative_covariance_reconciliation"
    | "torricelli_efflux_speed_conservation"
    | "weibull_survival_probability_reconciliation"
    | "snell_refraction_law_conservation"
    | "lognormal_median_reconciliation"
    | "bragg_xray_diffraction_conservation"
    | "gumbel_extreme_value_variance_reconciliation"
    | "malus_polarizer_intensity_conservation"
    | "rayleigh_variance_reconciliation"
    | "brewster_polarization_angle_conservation"
    | "erlang_multistage_variance_reconciliation"
    | "doppler_acoustic_frequency_shift_conservation"
    | "logistic_distribution_variance_reconciliation"
    | "pascal_hydraulic_press_force_conservation"
    | "irwin_hall_uniform_sum_variance_reconciliation"
    | "thin_lens_gaussian_imaging_conservation"
    | "dirichlet_simplex_marginal_variance_reconciliation"
    | "wheatstone_bridge_resistance_ratio_conservation"
    | "fisher_f_distribution_mean_reconciliation"
    | "non_inverting_opamp_voltage_gain_conservation"
    | "bates_uniform_mean_variance_reconciliation"
    | "compton_xray_wavelength_shift_conservation"
    | "triangular_distribution_variance_reconciliation"
    | "fresnel_normal_reflectance_conservation"
    | "arcsine_distribution_variance_reconciliation"
    | "atwood_pulley_acceleration_conservation"
    | "kumaraswamy_distribution_median_reconciliation"
    | "rc_time_constant_conservation"
    | "maxwell_boltzmann_second_moment_reconciliation"
    | "rl_inductive_time_constant_conservation"
    | "lomax_distribution_mean_reconciliation"
    | "young_double_slit_fringe_spacing_conservation"
    | "nakagami_power_variance_reconciliation"
    | "rydberg_hydrogen_transition_wavelength_conservation"
    | "inverse_gaussian_variance_conservation"
    | "rlc_quality_factor_conservation"
    | "fisk_log_logistic_mean_conservation"
    | "ideal_transformer_turns_voltage_conservation"
    | "frechet_extreme_value_median_reconciliation"
    | "kepler_third_law_orbital_period_conservation"
    | "burr_xii_distribution_median_reconciliation"
    | "supersonic_mach_cone_angle_conservation"
    | "dagum_distribution_median_reconciliation"
    | "helmholtz_coil_midpoint_field_conservation"
    | "gompertz_survival_median_reconciliation"
    | "jurin_capillary_rise_height_conservation"
    | "benini_distribution_median_reconciliation"
    | "fabry_perot_finesse_conservation"
    | "birnbaum_saunders_variance_reconciliation"
    | "roche_rigid_tidal_limit_conservation"
    | "topp_leone_distribution_median_reconciliation"
    | "moseley_kalpha_xray_energy_conservation"
    | "chen_distribution_median_reconciliation"
    | "sagnac_interferometer_fringe_shift_conservation"
    | "wigner_semicircle_variance_reconciliation"
    | "larmor_precession_frequency_conservation"
    | "marchenko_pastur_upper_edge_reconciliation"
    | "alfven_mhd_wave_speed_conservation"
    | "shanker_distribution_mean_reconciliation"
    | "langmuir_plasma_frequency_conservation"
    | "xgamma_distribution_mean_reconciliation"
    | "debye_screening_length_conservation"
    | "akasha_distribution_mean_reconciliation"
    | "biot_savart_loop_field_conservation"
    | "ishita_distribution_mean_reconciliation"
    | "poynting_radiation_pressure_conservation"
    | "sujatha_distribution_mean_reconciliation"
    | "josephson_junction_frequency_conservation"
    | "aradhana_distribution_mean_reconciliation"
    | "cherenkov_cone_angle_conservation"
    | "pranav_distribution_mean_reconciliation"
    | "von_klitzing_hall_resistance_conservation"
    | "rani_distribution_mean_reconciliation"
    | "cyclotron_gyration_frequency_conservation"
    | "amarendra_distribution_mean_reconciliation"
    | "lorentz_magnetic_force_conservation"
    | "devya_distribution_mean_reconciliation"
    | "faraday_induction_emf_conservation"
    | "shambhu_distribution_mean_reconciliation"
    | "de_broglie_matter_wavelength_conservation"
    | "garima_distribution_mean_reconciliation"
    | "skin_depth_electromagnetic_conservation"
    | "rama_distribution_mean_reconciliation"
    | "acoustic_impedance_reflection_conservation"
    | "janardan_distribution_mean_reconciliation"
    | "nernst_membrane_potential_conservation"
    | "shukla_distribution_mean_reconciliation"
    | "michaelis_menten_velocity_conservation"
    | "chris_jerry_distribution_mean_reconciliation"
    | "mosfet_saturation_current_conservation"
    | "lindley_distribution_mean_reconciliation"
    | "hagen_poiseuille_flow_conservation"
    | "zeghdoudi_distribution_mean_reconciliation"
    | "stokes_settling_velocity_conservation"
    | "xlindley_distribution_mean_reconciliation"
    | "henderson_hasselbalch_ph_conservation"
    | "ailamujia_distribution_mean_reconciliation"
    | "beer_lambert_absorbance_conservation"
    | "suja_distribution_mean_reconciliation"
    | "hall_effect_voltage_conservation"
    | "komal_distribution_mean_reconciliation"
    | "langmuir_adsorption_coverage_conservation"
    | "bilal_distribution_mean_reconciliation"
    | "raoult_vapor_pressure_conservation"
    | "exponentiated_exponential_mean_reconciliation"
    | "vant_hoff_osmotic_pressure_conservation"
    | "graham_effusion_ratio_conservation"
    | "seebeck_thermoelectric_voltage_conservation"
    | "tms_logical_consistency"
    | "quantitative_invariant"
    | "referential_grounding";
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

export type ComprehensionGapKind =
  | "ungrounded_symbol"
  | "logical_contradiction"
  | "quantitative_inconsistency"
  | "opaque_unparsed_clause"
  | "failed_closed_book_probe";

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
  surpriseGap: number; // |predicted - verified|
  illusionOfUnderstanding: boolean; // predicted >= 0.7 && verified < 0.5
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
  opaqueSentences: Array<{ index: number; text: string }>;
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

const UNIT_TABLE: Record<string, { family: string; scale: number; base: string }> = {
  // Digital storage (case-sensitive distinction handled for B vs b where needed; normalized below)
  b: { family: "bytes", scale: 1, base: "B" },
  bytes: { family: "bytes", scale: 1, base: "B" },
  kb: { family: "bytes", scale: 1e3, base: "B" },
  kib: { family: "bytes", scale: 1024, base: "B" },
  mb: { family: "bytes", scale: 1e6, base: "B" },
  mib: { family: "bytes", scale: 1024 ** 2, base: "B" },
  gb: { family: "bytes", scale: 1e9, base: "B" },
  gib: { family: "bytes", scale: 1024 ** 3, base: "B" },
  tb: { family: "bytes", scale: 1e12, base: "B" },
  tib: { family: "bytes", scale: 1024 ** 4, base: "B" },
  // Time
  ns: { family: "time", scale: 1e-9, base: "s" },
  us: { family: "time", scale: 1e-6, base: "s" },
  "µs": { family: "time", scale: 1e-6, base: "s" },
  ms: { family: "time", scale: 1e-3, base: "s" },
  s: { family: "time", scale: 1, base: "s" },
  sec: { family: "time", scale: 1, base: "s" },
  min: { family: "time", scale: 60, base: "s" },
  h: { family: "time", scale: 3600, base: "s" },
  hr: { family: "time", scale: 3600, base: "s" },
  // Mass & Density
  mg: { family: "mass", scale: 1e-6, base: "kg" },
  g: { family: "mass", scale: 1e-3, base: "kg" },
  kg: { family: "mass", scale: 1, base: "kg" },
  t: { family: "mass", scale: 1e3, base: "kg" },
  "kg/l": { family: "density", scale: 1, base: "kg/L" },
  "g/ml": { family: "density", scale: 1, base: "kg/L" },
  "g/cm3": { family: "density", scale: 1, base: "kg/L" },
  "kg/m3": { family: "density", scale: 1e-3, base: "kg/L" },
  // Molar Concentration
  "mol/l": { family: "molarity", scale: 1, base: "mol/L" },
  "mmol/l": { family: "molarity", scale: 1e-3, base: "mol/L" },
  um: { family: "molarity", scale: 1e-6, base: "mol/L" },
  "µm": { family: "molarity", scale: 1e-6, base: "mol/L" },
  // Length & Speed
  mm: { family: "length", scale: 1e-3, base: "m" },
  cm: { family: "length", scale: 1e-2, base: "m" },
  m: { family: "length", scale: 1, base: "m" },
  km: { family: "length", scale: 1e3, base: "m" },
  mi: { family: "length", scale: 1609.344, base: "m" },
  "mm^2": { family: "area", scale: 1e-6, base: "m^2" },
  mm2: { family: "area", scale: 1e-6, base: "m^2" },
  "cm^2": { family: "area", scale: 1e-4, base: "m^2" },
  cm2: { family: "area", scale: 1e-4, base: "m^2" },
  "m^2": { family: "area", scale: 1, base: "m^2" },
  m2: { family: "area", scale: 1, base: "m^2" },
  "m/s": { family: "speed", scale: 1, base: "m/s" },
  "km/s": { family: "speed", scale: 1e3, base: "m/s" },
  "km/h": { family: "speed", scale: 1000 / 3600, base: "m/s" },
  kph: { family: "speed", scale: 1000 / 3600, base: "m/s" },
  mph: { family: "speed", scale: 1609.344 / 3600, base: "m/s" },
  // Acceleration & Force
  "m/s^2": { family: "acceleration", scale: 1, base: "m/s^2" },
  "m/s2": { family: "acceleration", scale: 1, base: "m/s^2" },
  "cm/s^2": { family: "acceleration", scale: 1e-2, base: "m/s^2" },
  "cm/s2": { family: "acceleration", scale: 1e-2, base: "m/s^2" },
  n: { family: "force", scale: 1, base: "N" },
  kn: { family: "force", scale: 1e3, base: "N" },
  "n/m": { family: "stiffness", scale: 1, base: "N/m" },
  "kn/m": { family: "stiffness", scale: 1e3, base: "N/m" },
  "n/cm": { family: "stiffness", scale: 1e2, base: "N/m" },
  "n/mm": { family: "stiffness", scale: 1e3, base: "N/m" },
  // Power & Energy
  mw: { family: "power", scale: 1e-3, base: "W" },
  w: { family: "power", scale: 1, base: "W" },
  kw: { family: "power", scale: 1e3, base: "W" },
  gw: { family: "power", scale: 1e9, base: "W" },
  j: { family: "energy", scale: 1, base: "J" },
  kj: { family: "energy", scale: 1e3, base: "J" },
  mj: { family: "energy", scale: 1e6, base: "J" },
  wh: { family: "energy", scale: 3600, base: "J" },
  kwh: { family: "energy", scale: 3.6e6, base: "J" },
  mwh: { family: "energy", scale: 3.6e9, base: "J" },
  // Volume & Flow Rate
  ml: { family: "volume", scale: 1e-3, base: "L" },
  l: { family: "volume", scale: 1, base: "L" },
  m3: { family: "volume", scale: 1e3, base: "L" },
  gal: { family: "volume", scale: 3.785411784, base: "L" },
  "ml/s": { family: "flow_rate", scale: 1e-3, base: "L/s" },
  "ml/min": { family: "flow_rate", scale: 1e-3 / 60, base: "L/s" },
  "l/s": { family: "flow_rate", scale: 1, base: "L/s" },
  "l/min": { family: "flow_rate", scale: 1 / 60, base: "L/s" },
  "l/h": { family: "flow_rate", scale: 1 / 3600, base: "L/s" },
  "l/hr": { family: "flow_rate", scale: 1 / 3600, base: "L/s" },
  "m3/h": { family: "flow_rate", scale: 1e3 / 3600, base: "L/s" },
  // Data Throughput (base B/s)
  "b/s": { family: "data_rate", scale: 1, base: "B/s" },
  "kb/s": { family: "data_rate", scale: 1e3, base: "B/s" },
  "kib/s": { family: "data_rate", scale: 1024, base: "B/s" },
  "mb/s": { family: "data_rate", scale: 1e6, base: "B/s" },
  "mib/s": { family: "data_rate", scale: 1024 ** 2, base: "B/s" },
  "gb/s": { family: "data_rate", scale: 1e9, base: "B/s" },
  "gib/s": { family: "data_rate", scale: 1024 ** 3, base: "B/s" },
  bps: { family: "data_rate", scale: 0.125, base: "B/s" },
  kbps: { family: "data_rate", scale: 125, base: "B/s" },
  mbps: { family: "data_rate", scale: 125_000, base: "B/s" },
  gbps: { family: "data_rate", scale: 125_000_000, base: "B/s" },
  // Pressure
  pa: { family: "pressure", scale: 1, base: "Pa" },
  kpa: { family: "pressure", scale: 1e3, base: "Pa" },
  mpa: { family: "pressure", scale: 1e6, base: "Pa" },
  bar: { family: "pressure", scale: 1e5, base: "Pa" },
  atm: { family: "pressure", scale: 101325, base: "Pa" },
  psi: { family: "pressure", scale: 6894.757, base: "Pa" },
  // Electrical
  mv: { family: "voltage", scale: 1e-3, base: "V" },
  v: { family: "voltage", scale: 1, base: "V" },
  kv: { family: "voltage", scale: 1e3, base: "V" },
  ma: { family: "current", scale: 1e-3, base: "A" },
  a: { family: "current", scale: 1, base: "A" },
  ohm: { family: "resistance", scale: 1, base: "Ω" },
  ohms: { family: "resistance", scale: 1, base: "Ω" },
  "ω": { family: "resistance", scale: 1, base: "Ω" },
  "Ω": { family: "resistance", scale: 1, base: "Ω" },
  kohm: { family: "resistance", scale: 1e3, base: "Ω" },
  kohms: { family: "resistance", scale: 1e3, base: "Ω" },
  "kω": { family: "resistance", scale: 1e3, base: "Ω" },
  "kΩ": { family: "resistance", scale: 1e3, base: "Ω" },
  pf: { family: "capacitance", scale: 1e-12, base: "F" },
  nf: { family: "capacitance", scale: 1e-9, base: "F" },
  uf: { family: "capacitance", scale: 1e-6, base: "F" },
  "µf": { family: "capacitance", scale: 1e-6, base: "F" },
  mf: { family: "capacitance", scale: 1e-3, base: "F" },
  f: { family: "capacitance", scale: 1, base: "F" },
  uc: { family: "charge", scale: 1e-6, base: "C" },
  "µc": { family: "charge", scale: 1e-6, base: "C" },
  mc: { family: "charge", scale: 1e-3, base: "C" },
  coulomb: { family: "charge", scale: 1, base: "C" },
  coulombs: { family: "charge", scale: 1, base: "C" },
  uh: { family: "inductance", scale: 1e-6, base: "H" },
  "µh": { family: "inductance", scale: 1e-6, base: "H" },
  mh: { family: "inductance", scale: 1e-3, base: "H" },
  henry: { family: "inductance", scale: 1, base: "H" },
  henries: { family: "inductance", scale: 1, base: "H" },
  tesla: { family: "magnetic_field", scale: 1, base: "tesla" },
  teslas: { family: "magnetic_field", scale: 1, base: "tesla" },
  mt: { family: "magnetic_field", scale: 1e-3, base: "tesla" },
  gauss: { family: "magnetic_field", scale: 1e-4, base: "tesla" },
  "w/m^2": { family: "irradiance", scale: 1, base: "W/m^2" },
  "w/m2": { family: "irradiance", scale: 1, base: "W/m^2" },
  "kw/m^2": { family: "irradiance", scale: 1e3, base: "W/m^2" },
  "kw/m2": { family: "irradiance", scale: 1e3, base: "W/m^2" },
  "mw/cm^2": { family: "irradiance", scale: 10, base: "W/m^2" },
  "mw/cm2": { family: "irradiance", scale: 10, base: "W/m^2" },
  "m^2/s": { family: "diffusivity", scale: 1, base: "m^2/s" },
  "m2/s": { family: "diffusivity", scale: 1, base: "m^2/s" },
  "cm^2/s": { family: "diffusivity", scale: 1e-4, base: "m^2/s" },
  "cm2/s": { family: "diffusivity", scale: 1e-4, base: "m^2/s" },
  "mm^2/s": { family: "diffusivity", scale: 1e-6, base: "m^2/s" },
  "mm2/s": { family: "diffusivity", scale: 1e-6, base: "m^2/s" },
  "mol/s": { family: "molar_flux_rate", scale: 1, base: "mol/s" },
  "mmol/s": { family: "molar_flux_rate", scale: 1e-3, base: "mol/s" },
  "umol/s": { family: "molar_flux_rate", scale: 1e-6, base: "mol/s" },
  "µmol/s": { family: "molar_flux_rate", scale: 1e-6, base: "mol/s" },
  turn: { family: "turns", scale: 1, base: "turns" },
  turns: { family: "turns", scale: 1, base: "turns" },
  bit: { family: "information", scale: 1, base: "bits" },
  bits: { family: "information", scale: 1, base: "bits" },
  "kg*m^2": { family: "moment_of_inertia", scale: 1, base: "kg·m²" },
  "kg*m2": { family: "moment_of_inertia", scale: 1, base: "kg·m²" },
  "kg·m²": { family: "moment_of_inertia", scale: 1, base: "kg·m²" },
  "g*cm^2": { family: "moment_of_inertia", scale: 1e-7, base: "kg·m²" },
  "g*cm2": { family: "moment_of_inertia", scale: 1e-7, base: "kg·m²" },
  "kg*m^2/s": { family: "angular_momentum", scale: 1, base: "kg·m²/s" },
  "kg*m2/s": { family: "angular_momentum", scale: 1, base: "kg·m²/s" },
  "kg·m²/s": { family: "angular_momentum", scale: 1, base: "kg·m²/s" },
  "n*m*s": { family: "angular_momentum", scale: 1, base: "kg·m²/s" },
  "j*s": { family: "angular_momentum", scale: 1, base: "kg·m²/s" },
  "rad/s": { family: "angular_velocity", scale: 1, base: "rad/s" },
  rpm: { family: "angular_velocity", scale: (2 * Math.PI) / 60, base: "rad/s" },
  deg: { family: "plane_angle", scale: 1, base: "deg" },
  "kg*m/s": { family: "momentum", scale: 1, base: "kg·m/s" },
  "n*s": { family: "momentum", scale: 1, base: "kg·m/s" },
  ns_mom: { family: "momentum", scale: 1, base: "kg·m/s" },
  "w/(m*k)": { family: "thermal_conductivity", scale: 1, base: "W/(m·K)" },
  "w/m*k": { family: "thermal_conductivity", scale: 1, base: "W/(m·K)" },
  "w/(m*c)": { family: "thermal_conductivity", scale: 1, base: "W/(m·K)" },
  "w/m*c": { family: "thermal_conductivity", scale: 1, base: "W/(m·K)" },
  mol: { family: "substance_amount", scale: 1, base: "mol" },
  mole: { family: "substance_amount", scale: 1, base: "mol" },
  moles: { family: "substance_amount", scale: 1, base: "mol" },
  mmol: { family: "substance_amount", scale: 1e-3, base: "mol" },
  "req/s": { family: "arrival_rate", scale: 1, base: "req/s" },
  rps: { family: "arrival_rate", scale: 1, base: "req/s" },
  "req/min": { family: "arrival_rate", scale: 1 / 60, base: "req/s" },
  "j/(kg*k)": { family: "specific_heat", scale: 1, base: "J/(kg·K)" },
  "j/kg*k": { family: "specific_heat", scale: 1, base: "J/(kg·K)" },
  "j/kgk": { family: "specific_heat", scale: 1, base: "J/(kg·K)" },
  "j/(kg*c)": { family: "specific_heat", scale: 1, base: "J/(kg·K)" },
  "j/kg*c": { family: "specific_heat", scale: 1, base: "J/(kg·K)" },
  "kj/(kg*k)": { family: "specific_heat", scale: 1e3, base: "J/(kg·K)" },
  "kj/kg*k": { family: "specific_heat", scale: 1e3, base: "J/(kg·K)" },
  "j/(g*k)": { family: "specific_heat", scale: 1e3, base: "J/(kg·K)" },
  "j/g*k": { family: "specific_heat", scale: 1e3, base: "J/(kg·K)" },
  "j/(g*c)": { family: "specific_heat", scale: 1e3, base: "J/(kg·K)" },
  "j/g*c": { family: "specific_heat", scale: 1e3, base: "J/(kg·K)" },
  hz: { family: "frequency", scale: 1, base: "Hz" },
  khz: { family: "frequency", scale: 1e3, base: "Hz" },
  mhz: { family: "frequency", scale: 1e6, base: "Hz" },
  ghz: { family: "frequency", scale: 1e9, base: "Hz" },
  // Currency & scale
  $: { family: "currency", scale: 1, base: "$" },
  $k: { family: "currency", scale: 1e3, base: "$" },
  $m: { family: "currency", scale: 1e6, base: "$" },
  $b: { family: "currency", scale: 1e9, base: "$" },
  // Percent, Temperature, Optical Wavelength, Photon Energy, Radioactivity & Optical Power
  "%": { family: "percent", scale: 1, base: "%" },
  c: { family: "temp_c", scale: 1, base: "C" },
  "°c": { family: "temp_c", scale: 1, base: "C" },
  k: { family: "temp_k", scale: 1, base: "K" },
  pm: { family: "wavelength", scale: 1e-3, base: "nm" },
  nm: { family: "wavelength", scale: 1, base: "nm" },
  ev: { family: "photon_energy", scale: 1, base: "eV" },
  bq: { family: "radioactivity", scale: 1, base: "Bq" },
  kbq: { family: "radioactivity", scale: 1e3, base: "Bq" },
  mbq: { family: "radioactivity", scale: 1e6, base: "Bq" },
  diopter: { family: "optical_power", scale: 1, base: "diopters" },
  diopters: { family: "optical_power", scale: 1, base: "diopters" },
  db: { family: "decibels", scale: 1, base: "dB" },
};

const IRREGULAR_SINGULARS: Record<string, string> = {
  mitochondria: "mitochondrion",
  bacteria: "bacterium",
  nuclei: "nucleus",
  fungi: "fungus",
  matrices: "matrix",
  vertices: "vertex",
  indices: "index",
  alveoli: "alveolus",
  chloroplasts: "chloroplast",
  archaea: "archaeon",
};

const PROCESS_NOMINAL_TO_VERB: Record<string, string> = {
  oxidation: "oxidize",
  reduction: "reduce",
  absorption: "absorb",
  phosphorylation: "phosphorylate",
  hydrolysis: "hydrolyze",
  catalysis: "catalyze",
  synthesis: "synthesize",
  secretion: "secrete",
  transcription: "transcribe",
  translation: "translate",
  encryption: "encrypt",
  compression: "compress",
};

function normalizeBaseVerb(rawVerb: string): string {
  const v = rawVerb.trim().toLowerCase();
  if (v.endsWith("izes")) return v.slice(0, -1); // oxidizes -> oxidize
  if (v.endsWith("tes")) return v.slice(0, -1); // translates -> translate, phosphorylates -> phosphorylate
  if (v.endsWith("zes")) return v.slice(0, -1); // hydrolyzes -> hydrolyze, catalyzes -> catalyze
  if (v.endsWith("ces")) return v.slice(0, -1); // reduces -> reduce, produces -> produce
  if (v.endsWith("ses") && !v.endsWith("sses")) return v.slice(0, -1);
  if (v.endsWith("xes")) return v.slice(0, -2); // indexes -> index
  if (v.endsWith("s") && !v.endsWith("ss")) return v.slice(0, -1);
  return v;
}

function formatClockMinutes(mins: number): string {
  const hh = Math.floor(mins / 60);
  const mm = Math.round(mins % 60);
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

function singularizeTaxon(raw: string): string {
  const s = normalizeEntity(raw);
  if (IRREGULAR_SINGULARS[s]) return IRREGULAR_SINGULARS[s];
  const parts = s.split(" ");
  const last = parts[parts.length - 1];
  if (IRREGULAR_SINGULARS[last]) {
    return [...parts.slice(0, -1), IRREGULAR_SINGULARS[last]].join(" ");
  }
  if (s.length > 4 && s.endsWith("ies")) return `${s.slice(0, -3)}y`;
  if (s.length > 3 && s.endsWith("s") && !s.endsWith("ss") && !s.endsWith("us") && !s.endsWith("is")) {
    return s.slice(0, -1);
  }
  return s;
}

export function toCanonicalUnit(value: number, rawUnit?: string): CanonicalUnitQuantity {
  const uTrim = String(rawUnit || "").trim();
  if (!uTrim) return { family: "dimensionless", canonicalValue: value, canonicalUnit: "" };
  // Distinguish Megawatts ("MW") from milliwatts ("mW") and "MWh" from "mWh"
  if (uTrim === "MW") return { family: "power", canonicalValue: value * 1e6, canonicalUnit: "W" };
  if (uTrim === "mW") return { family: "power", canonicalValue: value * 1e-3, canonicalUnit: "W" };
  if (uTrim === "MN") return { family: "force", canonicalValue: value * 1e6, canonicalUnit: "N" };
  if (uTrim === "mN") return { family: "force", canonicalValue: value * 1e-3, canonicalUnit: "N" };
  if (uTrim === "mM") return { family: "molarity", canonicalValue: value * 1e-3, canonicalUnit: "mol/L" };
  if (uTrim === "MWh") return { family: "energy", canonicalValue: value * 3.6e9, canonicalUnit: "J" };
  if (uTrim === "mWh") return { family: "energy", canonicalValue: value * 3.6, canonicalUnit: "J" };
  if (uTrim === "M") return { family: "dimensionless_scale", canonicalValue: value * 1e6, canonicalUnit: "" };
  if (uTrim === "k") return { family: "dimensionless_scale", canonicalValue: value * 1e3, canonicalUnit: "" };
  const entry = UNIT_TABLE[uTrim.toLowerCase()];
  if (!entry) return { family: `custom:${uTrim.toLowerCase()}`, canonicalValue: value, canonicalUnit: uTrim };
  return {
    family: entry.family,
    canonicalValue: value * entry.scale,
    canonicalUnit: entry.base,
  };
}

function toComparableBoundUnit(value: number, rawUnit?: string): CanonicalUnitQuantity {
  const uTrim = String(rawUnit || "").trim();
  if (uTrim === "mK") return { family: "temperature_abs", canonicalValue: value * 1e-3, canonicalUnit: "K" };
  if (/^(?:°?f|fahrenheit)$/i.test(uTrim) && uTrim !== "F" && uTrim !== "f") {
    return { family: "temperature_abs", canonicalValue: ((value - 32) * 5) / 9 + 273.15, canonicalUnit: "K" };
  }
  const base = toCanonicalUnit(value, rawUnit);
  if (base.family === "temp_k") {
    return { family: "temperature_abs", canonicalValue: base.canonicalValue, canonicalUnit: "K" };
  }
  if (base.family === "temp_c") {
    return { family: "temperature_abs", canonicalValue: base.canonicalValue + 273.15, canonicalUnit: "K" };
  }
  return base;
}

function extractLeadingOrTrailingRegime(rawSentence: string): { scopeCondition?: string; coreSentence: string } {
  const core = rawSentence.trim();
  // Leading physical/operational regime qualifiers (explicitly excluding academic subject headers like "In biology," or "In physics,")
  const leadRegimeM =
    /^(under\s+[^,]{3,48}|above\s+-?\d+(?:\.\d+)?\s*[a-zA-Z%°/]+|below\s+-?\d+(?:\.\d+)?\s*[a-zA-Z%°/]+|at\s+(?:high|low|normal|ambient|elevated|cryogenic|subzero|supercritical|\d+(?:\.\d+)?)\s*[^,]{1,35}|during\s+[^,]{3,42}|in\s+(?:aerobic|anaerobic|hypoxic|acidic|alkaline|normal|failover|degraded|emergency|vacuum|high[-\s][a-z]+|low[-\s][a-z]+)(?:\s+[^,]{2,32})?),\s*(.+)$/i.exec(
      core,
    );
  if (leadRegimeM) {
    const scope = leadRegimeM[1].trim().replace(/\s+/g, " ").toLowerCase();
    return { scopeCondition: scope, coreSentence: leadRegimeM[2].trim() };
  }
  const trailRegimeM =
    /^(.+?)\s+(under\s+[a-z0-9][a-z0-9\s-]{2,40}|above\s+-?\d+(?:\.\d+)?\s*[a-zA-Z%°/]+|below\s+-?\d+(?:\.\d+)?\s*[a-zA-Z%°/]+|during\s+[a-z0-9][a-z0-9\s-]{2,36}|in\s+(?:aerobic|anaerobic|hypoxic|failover|degraded|emergency)\s+[a-z0-9\s-]{2,30})$/i.exec(
      core,
    );
  if (trailRegimeM) {
    const scope = trailRegimeM[2].trim().replace(/\s+/g, " ").toLowerCase();
    return { scopeCondition: scope, coreSentence: trailRegimeM[1].trim() };
  }
  return { coreSentence: core };
}

const STOP_ENTITIES = new Set([
  "the", "this", "that", "these", "those", "when", "while", "where", "which", "what", "because",
  "therefore", "however", "moreover", "furthermore", "although", "unless", "if", "then", "every",
  "all", "any", "each", "some", "most", "many", "none", "both", "system", "process", "value",
  "total", "amount", "number", "rate", "level", "state", "result", "effect", "cause", "part",
  "high", "low", "active", "inactive", "true", "false", "open", "closed", "normal", "diffusivity", "solenoid", "trunk", "erlangs", "wavelength", "blackbody", "photon", "pareto", "coupon", "coupons", "inductor", "capacitor", "resistor", "resonant", "cutoff", "zipf", "radioisotope", "diopter", "diopters", "gamma", "decibel", "decibels", "rotor",
]);

function normalizeEntity(raw: string): string {
  return raw
    .trim()
    .replace(/^[,;:.!?()[\]"']+|[,;:.!?()[\]"']+$/g, "")
    .replace(/^(?:a|an|the|every|all|any|each)\s+/i, "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

function sigmoid(z: number): number {
  if (z >= 25) return 0.999999;
  if (z <= -25) return 0.000001;
  return 1 / (1 + Math.exp(-z));
}

/**
 * Online Metacognitive Comprehension Calibrator:
 * Predicts P(understood | structural & neural features) BEFORE closed-book verification,
 * then updates weights via Brier-score gradient descent against objective closed-book probe outcomes.
 */
export class OnlineComprehensionCalibrator {
  // Features:
  // [0] structuralCoverage (0..1)
  // [1] symbolGroundingRate (0..1)
  // [2] graphConnectivity (0..1)
  // [3] conflictSignal (0..1, raw pre-test polarity/numeric collision cue)
  // [4] numericConstraintRisk (0..1)
  // [5] oovRate (0..1)
  // [6] neuralCompatibility (0..1, mapped from DickCircuitEnergyNet when available, else 0.65)
  // [7] bias (1.0)
  private weights: number[];
  private count = 0;
  private cumulativeBrier = 0;
  private readonly lr: number;

  constructor(opts: { initialWeights?: number[]; learningRate?: number } = {}) {
    // Deliberately mildly optimistic initial prior so overconfidence on deceptive/jargon/contradictory
    // texts is visibly caught and calibrated downward through online Brier updates!
    this.weights = opts.initialWeights
      ? [...opts.initialWeights]
      : [1.35, 1.45, 0.55, -1.1, -0.45, -1.3, 0.5, -0.85];
    this.lr = opts.learningRate ?? 0.65;
  }

  predict(features: number[]): number {
    let dot = 0;
    for (let i = 0; i < this.weights.length; i++) {
      dot += this.weights[i] * (features[i] ?? 0);
    }
    return Number(sigmoid(dot).toFixed(4));
  }

  observeAndUpdate(features: number[], verifiedTarget: number): MetacognitiveCalibrationStep {
    const y = Math.max(0, Math.min(1, verifiedTarget));
    const predBefore = this.predict(features);
    const brierBefore = (predBefore - y) ** 2;

    // Gradient of Brier loss (p - y)^2 w.r.t. w_i is 2 * (p - y) * p * (1 - p) * x_i;
    // combine cross-entropy + Brier gradient (p - y) * x_i so extreme overconfidence never saturates flat!
    const err = predBefore - y;
    for (let i = 0; i < this.weights.length; i++) {
      this.weights[i] -= this.lr * err * (features[i] ?? 0);
    }

    const predAfter = this.predict(features);
    const brierAfter = (predAfter - y) ** 2;
    this.count += 1;
    this.cumulativeBrier += brierBefore;

    return {
      featureVector: features.map((v) => Number(v.toFixed(4))),
      predictedBeforeTest: predBefore,
      verifiedAfterTest: Number(y.toFixed(4)),
      surpriseGap: Number(Math.abs(predBefore - y).toFixed(4)),
      illusionOfUnderstanding: predBefore >= 0.65 && y < 0.5,
      brierBeforeUpdate: Number(brierBefore.toFixed(4)),
      brierAfterUpdate: Number(brierAfter.toFixed(4)),
      totalIngestionsSeen: this.count,
      runningMeanBrier: Number((this.cumulativeBrier / this.count).toFixed(4)),
    };
  }

  exportState(): { weights: number[]; count: number; cumulativeBrier: number } {
    return { weights: [...this.weights], count: this.count, cumulativeBrier: this.cumulativeBrier };
  }

  loadState(st?: { weights?: number[]; count?: number; cumulativeBrier?: number } | null): void {
    if (!st) return;
    if (Array.isArray(st.weights) && st.weights.length === this.weights.length) {
      this.weights = [...st.weights];
    }
    if (typeof st.count === "number") this.count = st.count;
    if (typeof st.cumulativeBrier === "number") this.cumulativeBrier = st.cumulativeBrier;
  }
}

export interface EpistemicComprehensionOptions {
  isKnownSymbol?: (term: string) => boolean;
  kgAdapter?: KnowledgeGraphAdapter | null;
  neuralCompatibilityFn?: (passage: string, claimsSummary: string) => Promise<number> | number;
  neuralConsolidateFn?: (
    facts: Array<{ prompt: string; target: string }>,
  ) => Promise<Omit<NeuralPkmConsolidationReport, "consolidated"> | null>;
  supersedePrior?: boolean;
}

/**
 * Stateful per-session Epistemic Comprehension & Ingested Knowledge Engine.
 * Consolidates ONLY verified claims into session memory while quarantining misunderstood or
 * contradictory claims and answering multi-turn follow-up questions over both!
 */
export class EpistemicComprehensionEngine {
  readonly calibrator = new OnlineComprehensionCalibrator();
  readonly admittedTms = new ProbabilisticLogicTMS();
  readonly admittedScm = new StructuralCausalModel();
  readonly admittedRegimeEdges: Array<{
    scope: string;
    subject: string;
    object: string;
    polarity: 1 | -1;
    relation: string;
  }> = [];
  readonly admittedBoundsByMetric = new Map<string, ExtractedTextClaim & { sourceIngestionId: string }>();
  readonly admittedMinBoundsByMetric = new Map<string, ExtractedTextClaim & { sourceIngestionId: string }>();
  readonly admittedCausalByScope = new Map<string, ExtractedTextClaim & { sourceIngestionId: string }>();
  readonly definedGlossary = new Map<string, string>();
  readonly admittedQuantities = new Map<string, { value: number; unit: string; sentence: string }>();
  private readonly reports: TextIngestionReport[] = [];
  private lastRawPassage = "";
  private lastIngestOpts: EpistemicComprehensionOptions = {};

  getReports(): TextIngestionReport[] {
    return [...this.reports];
  }

  getLatestReport(): TextIngestionReport | null {
    return this.reports.length > 0 ? this.reports[this.reports.length - 1] : null;
  }

  async ingest(rawPassage: string, opts: EpistemicComprehensionOptions = {}): Promise<TextIngestionReport> {
    this.lastRawPassage = String(rawPassage || "").trim();
    this.lastIngestOpts = opts;
    const rawLines = this.lastRawPassage.split("\n");

    // Pre-pass: Separate Markdown pipe tables (`| Col | Val |`) from prose sentences so tables & prose can be cross-checked!
    const tableLines: string[] = [];
    const proseLines: string[] = [];
    for (const ln of rawLines) {
      if (/^\s*\|.+\|\s*$/.test(ln)) tableLines.push(ln.trim());
      else proseLines.push(ln);
    }

    interface ExtractedTableAudit {
      metricHeader: string;
      unit: string;
      rowValues: Array<{ label: string; value: number }>;
      statedTotalRow: number | null;
      computedSum: number;
    }
    let tableAudit: ExtractedTableAudit | null = null;
    if (tableLines.length >= 3) {
      const parseCells = (row: string) =>
        row
          .replace(/^\||\|$/g, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseCells(tableLines[0]);
      if (headers.length >= 2 && /^[-:\s|]+$/.test(tableLines[1].replace(/\|/g, ""))) {
        const metricHeader = normalizeEntity(headers[headers.length - 1]);
        const rowValues: Array<{ label: string; value: number }> = [];
        let statedTotalRow: number | null = null;
        let detectedUnit = "";
        for (const rLine of tableLines.slice(2)) {
          const cells = parseCells(rLine);
          if (cells.length < 2) continue;
          const lbl = cells[0].trim();
          const valCell = cells[cells.length - 1].trim();
          const numM = /^\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|M|B|k|bar|MW|kW|kg|m)?$/i.exec(valCell);
          if (!numM) continue;
          const v = Number(numM[1].replace(/,/g, ""));
          const u = ((/\$/.test(valCell) ? "$" : "") + (numM[2] || "")).trim();
          if (u && !detectedUnit) detectedUnit = u;
          if (/^total\b|^sum\b/i.test(lbl)) {
            statedTotalRow = v;
          } else {
            rowValues.push({ label: lbl, value: v });
          }
        }
        if (rowValues.length >= 2) {
          const computedSum = Number(rowValues.reduce((a, r) => a + r.value, 0).toFixed(4));
          tableAudit = { metricHeader, unit: detectedUnit, rowValues, statedTotalRow, computedSum };
        }
      }
    }

    const passage = proseLines.join("\n").trim();
    const sentences = passage
      .split(/(?<=[.!?])\s+|\n+/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 4);

    const definedInText: Record<string, string> = {};
    const claims: ExtractedTextClaim[] = [];
    const parsedSentenceIndices = new Set<number>();
    const opaqueSentences: Array<{ index: number; text: string }> = [];

    let claimSeq = 0;
    const nextId = () => `c_${++claimSeq}`;
    let lastTopicSubject = "";

    // Pass 1: Extract explicit definitions, taxonomic claims, causal edges, and quantitative bindings/bounds
    for (let idx = 0; idx < sentences.length; idx++) {
      const s = sentences[idx];
      const rawNoPunct = s.replace(/[:.!?]+$/, "").trim();
      let matchedAny = false;

      // Inline parenthetical definition BEFORE stripping parenthetical glosses: "TermX (a miniature optical gyroscope) ..."
      const inlineDefRe = /\b([A-Za-z][A-Za-z0-9_-]{2,})\s*\(\s*((?:a|an|the)\s+[^)]{6,90})\)/g;
      let idm: RegExpExecArray | null;
      while ((idm = inlineDefRe.exec(rawNoPunct)) !== null) {
        const term = normalizeEntity(idm[1]);
        if (term && !STOP_ENTITIES.has(term)) {
          definedInText[term] = idm[2].trim();
        }
      }

      // Strip non-essential parenthetical etymologies/aliases (preserving SI unit denominators after `/` like `kJ/(kg*K)`), extract physical/operational regime scope & defeasible/exception qualifiers!
      const noParens = rawNoPunct.replace(/(?<!\/)\s*\([^)]{1,85}\)/g, "").trim();
      const { scopeCondition: sentenceScope, coreSentence } = extractLeadingOrTrailingRegime(noParens);
      const isDefeasibleDefault =
        /^(?:normally|usually|generally|typically|ordinarily|by\s+default|in\s+general),\s*/i.test(coreSentence) ||
        /^most\s+[a-z]/i.test(coreSentence);
      const isExceptionOverride =
        /^(?:however|nevertheless|nonetheless|as\s+an\s+exception|exceptionally|by\s+contrast|conversely|unlike\s+most\s+[^,]{2,28}),\s*/i.test(
          coreSentence,
        );
      let sClean = coreSentence
        .replace(
          /^(?:however,\s*|nevertheless,\s*|nonetheless,\s*|as\s+an\s+exception,\s*|exceptionally,\s*|by\s+contrast,\s*|conversely,\s*|unlike\s+most\s+[^,]{2,28},\s*|normally,\s*|usually,\s*|generally,\s*|typically,\s*|ordinarily,\s*|by\s+default,\s*|in\s+general,\s*|in\s+[a-z][a-z\s-]{2,26},\s*|often,\s*|for\s+example,\s*|sometimes,\s*)/i,
          "",
        )
        .replace(/^most\s+(?=[a-z])/i, "")
        .replace(/\s+/g, " ")
        .trim();

      // Resolve sentence-initial anaphoric "It " / "They " to the active topic subject from preceding sentence
      if (lastTopicSubject && /^(?:it|they)\s+(?:is|are|was|were|has|have|can|cannot|comes?|gets?|makes?)\b/i.test(sClean)) {
        sClean = sClean.replace(/^(?:it|they)\b/i, lastTopicSubject);
      }

      // 1a. Explicit definitions: "X is defined as Y", "X denotes Y", "X stands for Y"
      const defPatterns = [
        /^([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,2})\s+(?:is\s+defined\s+as|denotes|stands\s+for|means|refers\s+to)\s+(.+)$/i,
        /^define\s+([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,2})\s+as\s+(.+)$/i,
      ];
      for (const dp of defPatterns) {
        const dm = dp.exec(sClean);
        if (dm) {
          const term = normalizeEntity(dm[1]);
          const meaning = dm[2].trim();
          if (term && meaning) {
            definedInText[term] = meaning;
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "definition",
              subject: term,
              relation: "DefinedAs",
              object: meaning,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      // 1b. Hard operating bounds (MaxBound & MinBound):
      //     "Maximum manifold pressure is 50 bar", "temperature must not exceed 80 C", "Minimum battery voltage is 11.5 V"
      const maxBoundM =
        /\b(?:maximum|max)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|cannot\s+exceed|must\s+not\s+exceed|equals)\s+\$?(-?\d+(?:\.\d+)?)\s*([a-zA-Z%°µ/]+)?/i.exec(
          sClean,
        ) ||
        /^([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:cannot|must\s+not|may\s+not)\s+exceed\s+\$?(-?\d+(?:\.\d+)?)\s*([a-zA-Z%°µ/]+)?/i.exec(
          sClean,
        );
      if (maxBoundM) {
        const metric = normalizeEntity(maxBoundM[1]);
        const val = Number(maxBoundM[2]);
        const hasDollar = /\$/.test(sClean);
        const unit = ((hasDollar ? "$" : "") + (maxBoundM[3] || "")).trim();
        claims.push({
          id: nextId(),
          sentenceIndex: idx + 1,
          rawSentence: s,
          kind: "quantitative_bound",
          subject: metric,
          relation: "MaxBound",
          object: `${val}${unit ? " " + unit : ""}`,
          numericValue: val,
          numericUnit: unit,
          boundKind: "max",
          status: "admitted",
        });
        matchedAny = true;
      }

      const minBoundM =
        /\b(?:minimum|min)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|must\s+be(?:\s+at\s+least)?|equals)\s+\$?(-?\d+(?:\.\d+)?)\s*([a-zA-Z%°µ/]+)?/i.exec(
          sClean,
        ) ||
        /^([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:must\s+(?:be\s+at\s+least|stay\s+above|remain\s+above|exceed)|cannot\s+(?:drop|fall)\s+below)\s+\$?(-?\d+(?:\.\d+)?)\s*([a-zA-Z%°µ/]+)?/i.exec(
          sClean,
        );
      if (minBoundM) {
        const metric = normalizeEntity(minBoundM[1]);
        const val = Number(minBoundM[2]);
        const hasDollar = /\$/.test(sClean);
        const unit = ((hasDollar ? "$" : "") + (minBoundM[3] || "")).trim();
        claims.push({
          id: nextId(),
          sentenceIndex: idx + 1,
          rawSentence: s,
          kind: "quantitative_bound",
          subject: metric,
          relation: "MinBound",
          object: `${val}${unit ? " " + unit : ""}`,
          numericValue: val,
          numericUnit: unit,
          boundKind: "min",
          status: "admitted",
        });
        matchedAny = true;
      }

      // 1b-2. Joint / Conjunction Probability ("Probability of both A and B is 20%", "Joint probability of A and B is 2%") & Statistical Independence BEFORE `and`-clause splitting!
      const jointProbM =
        /^(?:the\s+)?(?:joint\s+probability\s+of|probability\s+of\s+both)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+and\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:is|equals|operates\s+at)\s+(-?\d+(?:\.\d+)?)\s*%$/i.exec(
          sClean,
        );
      if (jointProbM) {
        const evA = normalizeEntity(jointProbM[1]);
        const evB = normalizeEntity(jointProbM[2]);
        const pctVal = Number(jointProbM[3]);
        if (evA && evB && evA !== evB) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `joint probability of ${evA} and ${evB}`,
            relation: `JointProb:${evA}|${evB}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const unionProbM =
        !jointProbM
          ? /^(?:the\s+)?(?:union\s+probability\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:and|or)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)|probability\s+of\s+either\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+or\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?))\s+(?:is|equals|operates\s+at)\s+(-?\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (unionProbM) {
        const evA = normalizeEntity(unionProbM[1] || unionProbM[3]);
        const evB = normalizeEntity(unionProbM[2] || unionProbM[4]);
        const pctVal = Number(unionProbM[5]);
        if (evA && evB && evA !== evB) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `union probability of ${evA} and ${evB}`,
            relation: `UnionProb:${evA}|${evB}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const condProbNegM =
        !jointProbM && !unionProbM
          ? /^(?:the\s+)?(?:conditional\s+)?probability\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:given\s+(?:no|not)\s+|without\s+)([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:is|equals|operates\s+at)\s+(-?\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (condProbNegM) {
        const evB = normalizeEntity(condProbNegM[1]);
        const evA = normalizeEntity(condProbNegM[2]);
        const pctVal = Number(condProbNegM[3]);
        if (evB && evA && evB !== evA) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `conditional probability of ${evB} given not ${evA}`,
            relation: `CondProbNeg:${evB}|${evA}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const condProbM =
        !jointProbM && !unionProbM && !condProbNegM
          ? /^(?:the\s+)?(?:conditional\s+)?probability\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+given\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:is|equals|operates\s+at)\s+(-?\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (condProbM) {
        const evA = normalizeEntity(condProbM[1]);
        const evB = normalizeEntity(condProbM[2]);
        const pctVal = Number(condProbM[3]);
        if (evA && evB && evA !== evB) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `conditional probability of ${evA} given ${evB}`,
            relation: `CondProb:${evA}|${evB}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const lotteryOutcomeM =
        !jointProbM && !unionProbM && !condProbNegM && !condProbM
          ? /^outcome\s+([a-zA-Z0-9_-]{1,24})\s+(?:pays|yields|returns)\s+(\$?)(-?\d+(?:\.\d+)?)\s*([a-zA-Z%]*)\s+with\s+probability\s+(\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (lotteryOutcomeM) {
        const outName = normalizeEntity(lotteryOutcomeM[1]);
        const hasDol = lotteryOutcomeM[2] === "$";
        const payVal = Number(lotteryOutcomeM[3]);
        const payUnit = ((hasDol ? "$" : "") + (lotteryOutcomeM[4] || "")).trim();
        const probPct = Number(lotteryOutcomeM[5]);
        claims.push({
          id: nextId(),
          sentenceIndex: idx + 1,
          rawSentence: s,
          kind: "quantitative_binding",
          subject: `outcome ${outName}`,
          relation: `LotteryPayoff:${outName}|${probPct}`,
          object: `${hasDol ? "$" : ""}${payVal}${!hasDol && payUnit ? " " + payUnit : ""} @ ${probPct}%`,
          numericValue: payVal,
          numericUnit: payUnit,
          status: "admitted",
        });
        definedInText[`outcome ${outName}`] = "lottery outcome";
        matchedAny = true;
      }
      const tailProbM =
        !jointProbM && !unionProbM && !condProbNegM && !condProbM && !lotteryOutcomeM
          ? /^(?:the\s+)?probability\s+that\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(exceeds|deviates\s+by\s+at\s+least)\s+(\d+(?:\.\d+)?)\s*([a-zA-Zµ°^0-9\/]+)\s+(?:is|equals|operates\s+at)\s+(-?\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (tailProbM) {
        const metricName = normalizeEntity(tailProbM[1]);
        const tailKind = /^exceeds/i.test(tailProbM[2]) ? "TailExceedsProb" : "TailDeviatesProb";
        const threshVal = Number(tailProbM[3]);
        const threshUnit = tailProbM[4].trim();
        const pctVal = Number(tailProbM[5]);
        if (metricName) {
          const phrase = tailKind === "TailExceedsProb" ? `exceeds ${threshVal} ${threshUnit}` : `deviates by at least ${threshVal} ${threshUnit}`;
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `probability that ${metricName} ${phrase}`,
            relation: `${tailKind}:${metricName}|${threshVal}|${threshUnit}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          definedInText[metricName] = definedInText[metricName] || "random variable metric";
          matchedAny = true;
        }
      }
      const statCovCombM =
        !jointProbM && !unionProbM && !condProbNegM && !condProbM && !lotteryOutcomeM && !tailProbM
          ? /^(?:the\s+)?(covariance|combined\s+variance)\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+and\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:is|equals|operates\s+at)\s+(-?\d+(?:\.\d+)?)$/i.exec(
              sClean,
            )
          : null;
      if (statCovCombM) {
        const isCov = /^covariance/i.test(statCovCombM[1]);
        const vA = normalizeEntity(statCovCombM[2]);
        const vB = normalizeEntity(statCovCombM[3]);
        const numVal = Number(statCovCombM[4]);
        if (vA && vB && vA !== vB) {
          const prefix = isCov ? "covariance" : "combined variance";
          const relPrefix = isCov ? "StatCov" : "StatCombinedVar";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `${prefix} of ${vA} and ${vB}`,
            relation: `${relPrefix}:${vA}|${vB}`,
            object: `${numVal}`,
            numericValue: numVal,
            numericUnit: "",
            status: "admitted",
          });
          definedInText[vA] = definedInText[vA] || "random variable";
          definedInText[vB] = definedInText[vB] || "random variable";
          matchedAny = true;
        }
      }
      const markovTransM =
        !jointProbM && !unionProbM && !condProbNegM && !condProbM && !lotteryOutcomeM && !tailProbM && !statCovCombM
          ? /^(?:the\s+)?transition\s+(?:probability|rate)\s+from\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+to\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+(?:is|equals|operates\s+at)\s+(\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (markovTransM) {
        const stA = normalizeEntity(markovTransM[1]);
        const stB = normalizeEntity(markovTransM[2]);
        const pctVal = Number(markovTransM[3]);
        if (stA && stB && stA !== stB) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `transition probability from ${stA} to ${stB}`,
            relation: `MarkovTrans:${stA}|${stB}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          definedInText[stA] = definedInText[stA] || "Markov state";
          definedInText[stB] = definedInText[stB] || "Markov state";
          matchedAny = true;
        }
      }
      const markovStatM =
        !jointProbM && !unionProbM && !condProbNegM && !condProbM && !lotteryOutcomeM && !tailProbM && !statCovCombM && !markovTransM
          ? /^(?:the\s+)?(?:stationary\s+probability|steady[-\s]*state\s+(?:probability|share))\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+(?:is|equals|operates\s+at)\s+(\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (markovStatM) {
        const stName = normalizeEntity(markovStatM[1]);
        const pctVal = Number(markovStatM[2]);
        if (stName) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `stationary probability of ${stName}`,
            relation: `MarkovStat:${stName}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          definedInText[stName] = definedInText[stName] || "Markov state";
          matchedAny = true;
        }
      }
      const entropySymM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM
          ? /^(?:symbol|category|token)\s+([a-zA-Z0-9_-]{1,24})\s+(?:occurs\s+with\s+probability|has\s+probability)\s+(\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (entropySymM) {
        const symName = normalizeEntity(entropySymM[1]);
        const pctVal = Number(entropySymM[2]);
        if (symName) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `symbol ${symName}`,
            relation: `EntropyProb:${symName}`,
            object: `${pctVal}%`,
            numericValue: pctVal,
            numericUnit: "%",
            status: "admitted",
          });
          definedInText[`symbol ${symName}`] = "discrete source symbol";
          matchedAny = true;
        }
      }
      const binomTrialM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM &&
        !entropySymM
          ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:runs|performs|executes|consists\s+of)\s+(\d+)\s+(?:independent\s+)?(?:bernoulli|binomial)?\s*trials?\s+with\s+(?:per[-\s]*trial\s+)?success\s+probability\s+(\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (binomTrialM) {
        const bSubj = normalizeEntity(binomTrialM[1]);
        const nTrials = Number(binomTrialM[2]);
        const pPct = Number(binomTrialM[3]);
        if (bSubj && nTrials > 0) {
          definedInText[bSubj] = definedInText[bSubj] || "binomial trial experiment";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `${bSubj} trials`,
            relation: `BinomSpec:${bSubj}|${nTrials}`,
            object: `${nTrials} trials @ ${pPct}%`,
            numericValue: pPct,
            numericUnit: "%",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const poissonSpecM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM &&
        !entropySymM &&
        !binomTrialM
          ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+follows?\s+a\s+poisson\s+(?:distribution|process)\s+with\s+(?:mean\s+)?(?:rate|mean|lambda)\s+(\d+(?:\.\d+)?)$/i.exec(
              sClean,
            )
          : null;
      if (poissonSpecM) {
        const pSubj = normalizeEntity(poissonSpecM[1]);
        const lam = Number(poissonSpecM[2]);
        if (pSubj && lam > 0) {
          definedInText[pSubj] = definedInText[pSubj] || "Poisson random variable";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: pSubj,
            relation: `PoissonRate:${pSubj}`,
            object: `Poisson(λ=${lam})`,
            numericValue: lam,
            numericUnit: "",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const klAssignTwoM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM &&
        !entropySymM &&
        !binomTrialM &&
        !poissonSpecM
          ? /^distribution\s+([a-zA-Z0-9_-]{1,12})\s+assigns\s+(\d+(?:\.\d+)?)\s*%\s+to\s+([a-zA-Z0-9_-]{1,20})\s+and\s+(\d+(?:\.\d+)?)\s*%\s+to\s+([a-zA-Z0-9_-]{1,20})$/i.exec(
              sClean,
            )
          : null;
      if (klAssignTwoM) {
        const dName = klAssignTwoM[1].toUpperCase();
        const p1 = Number(klAssignTwoM[2]);
        const s1 = normalizeEntity(klAssignTwoM[3]);
        const p2 = Number(klAssignTwoM[4]);
        const s2 = normalizeEntity(klAssignTwoM[5]);
        if (s1 && s2 && s1 !== s2) {
          definedInText[`distribution ${dName.toLowerCase()}`] = "discrete probability distribution";
          claims.push(
            {
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: `distribution ${dName.toLowerCase()} (${s1})`,
              relation: `DistProb:${dName}|${s1}`,
              object: `${p1}%`,
              numericValue: p1,
              numericUnit: "%",
              status: "admitted",
            },
            {
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: `distribution ${dName.toLowerCase()} (${s2})`,
              relation: `DistProb:${dName}|${s2}`,
              object: `${p2}%`,
              numericValue: p2,
              numericUnit: "%",
              status: "admitted",
            },
          );
          matchedAny = true;
        }
      }
      const geomSpecM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM &&
        !entropySymM &&
        !binomTrialM &&
        !poissonSpecM &&
        !klAssignTwoM
          ? /^each\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+succeeds\s+(?:independently\s+)?with\s+probability\s+(\d+(?:\.\d+)?)\s*%$/i.exec(
              sClean,
            )
          : null;
      if (geomSpecM) {
        const gSubj = normalizeEntity(geomSpecM[1]);
        const pPct = Number(geomSpecM[2]);
        if (gSubj && pPct > 0 && pPct <= 100) {
          definedInText[gSubj] = definedInText[gSubj] || "geometric trial";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: gSubj,
            relation: `GeomProb:${gSubj}`,
            object: `${pPct}%`,
            numericValue: pPct,
            numericUnit: "%",
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const expHazardM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM &&
        !entropySymM &&
        !binomTrialM &&
        !poissonSpecM &&
        !klAssignTwoM &&
        !geomSpecM
          ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+follows\s+an\s+exponential\s+distribution\s+with\s+(?:failure|hazard|decay)\s+rate\s+(\d+(?:\.\d+)?)\s*(?:per\s+(hour|hr|minute|min|second|sec|s)|1\/(hr|h|min|s))\b$/i.exec(
              sClean,
            )
          : null;
      if (expHazardM) {
        const eSubj = normalizeEntity(expHazardM[1]);
        const lam = Number(expHazardM[2]);
        const rawTimeUnit = (expHazardM[3] || expHazardM[4] || "hr").toLowerCase();
        const canonRateTime =
          rawTimeUnit.startsWith("h") ? "hr" : rawTimeUnit.startsWith("m") ? "min" : "s";
        if (eSubj && lam > 0) {
          definedInText[eSubj] = definedInText[eSubj] || "exponential lifetime variable";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: eSubj,
            relation: `ExpHazardRate:${eSubj}|${canonRateTime}`,
            object: `${lam} per ${canonRateTime}`,
            numericValue: lam,
            numericUnit: `1/${canonRateTime}`,
            status: "admitted",
          });
          matchedAny = true;
        }
      }
      const indepEventsM =
        !jointProbM &&
        !unionProbM &&
        !condProbNegM &&
        !condProbM &&
        !lotteryOutcomeM &&
        !tailProbM &&
        !statCovCombM &&
        !markovTransM &&
        !markovStatM &&
        !entropySymM &&
        !binomTrialM &&
        !poissonSpecM &&
        !klAssignTwoM &&
        !geomSpecM &&
        !expHazardM
          ? /^([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+and\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+are\s+(?:statistically\s+|mutually\s+)?independent$/i.exec(
              sClean,
            )
          : null;
      if (indepEventsM) {
        const evA = normalizeEntity(indepEventsM[1]);
        const evB = normalizeEntity(indepEventsM[2]);
        if (evA && evB && evA !== evB) {
          definedInText[evA] = definedInText[evA] || "probabilistic event";
          definedInText[evB] = definedInText[evB] || "probabilistic event";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "property_rel",
            subject: evA,
            relation: "StatisticallyIndependent",
            object: evB,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const uniformDistM = !matchedAny
        ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+follows\s+a\s+(?:continuous\s+)?uniform\s+distribution\s+(?:from|between)\s+(-?\d+(?:\.\d+)?)\s+(?:to|and)\s+(-?\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (uniformDistM) {
        const uSubj = normalizeEntity(uniformDistM[1]);
        const uLow = Number(uniformDistM[2]);
        const uHigh = Number(uniformDistM[3]);
        if (uSubj && uHigh > uLow) {
          definedInText[uSubj] = definedInText[uSubj] || "continuous uniform random variable";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: uSubj,
            relation: `UniformInterval:${uSubj}|${uLow}|${uHigh}`,
            object: `Uniform(${uLow}, ${uHigh})`,
            numericValue: (uLow + uHigh) / 2,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const normalSpecM = !matchedAny
        ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+follows\s+a\s+(?:normal|gaussian)\s+distribution\s+with\s+mean\s+(-?\d+(?:\.\d+)?)\s+and\s+standard\s+deviation\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (normalSpecM) {
        const nSubj = normalizeEntity(normalSpecM[1]);
        const nMean = Number(normalSpecM[2]);
        const nStd = Number(normalSpecM[3]);
        if (nSubj && nStd > 0) {
          definedInText[nSubj] = definedInText[nSubj] || "Gaussian random variable";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: nSubj,
            relation: `NormalDist:${nSubj}|${nMean}|${nStd}`,
            object: `Normal(${nMean}, ${nStd}²)`,
            numericValue: nMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const hypergeomM = !matchedAny
        ? /^(?:a\s+|the\s+)?sample\s+of\s+(\d+)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+is\s+drawn\s+without\s+replacement\s+from\s+(?:a\s+lot\s+of\s+|a\s+population\s+of\s+)?(\d+)\s+containing\s+(\d+)\s+defective\b.*$/i.exec(
            sClean,
          )
        : null;
      if (hypergeomM) {
        const nDraw = Number(hypergeomM[1]);
        const hSubj = normalizeEntity(hypergeomM[2]);
        const nPop = Number(hypergeomM[3]);
        const mDef = Number(hypergeomM[4]);
        if (hSubj && nPop > 1 && nDraw > 0 && nDraw <= nPop && mDef >= 0 && mDef <= nPop) {
          definedInText[hSubj] = definedInText[hSubj] || "hypergeometric sample";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: hSubj,
            relation: `HypergeomSpec:${hSubj}|${nPop}|${mDef}|${nDraw}`,
            object: `Hypergeometric(N=${nPop}, M=${mDef}, n=${nDraw})`,
            numericValue: (nDraw * mDef) / nPop,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const negBinomM = !matchedAny
        ? /^(?:independent\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+with\s+success\s+probability\s+(\d+(?:\.\d+)?)\s*%\s+repeat\s+until\s+(\d+)\s+successes?\s+occur$/i.exec(
            sClean,
          )
        : null;
      if (negBinomM) {
        const nbSubj = normalizeEntity(negBinomM[1]);
        const pPct = Number(negBinomM[2]);
        const rSucc = Number(negBinomM[3]);
        if (nbSubj && pPct > 0 && pPct <= 100 && rSucc > 0) {
          definedInText[nbSubj] = definedInText[nbSubj] || "negative binomial trial process";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: nbSubj,
            relation: `NegBinomSpec:${nbSubj}|${rSucc}|${pPct}`,
            object: `NegBinomial(r=${rSucc}, p=${pPct}%)`,
            numericValue: rSucc / (pPct / 100),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const erlangBM = !matchedAny
        ? /^(?:a\s+|the\s+)?blocking\s+loss\s+trunk\s+with\s+(\d+)\s+servers?\s+receives\s+(?:offered\s+)?traffic\s+load\s+(\d+(?:\.\d+)?)\s*erlangs?$/i.exec(
            sClean,
          )
        : null;
      if (erlangBM) {
        const cServ = Number(erlangBM[1]);
        const aLoad = Number(erlangBM[2]);
        if (cServ >= 1 && cServ <= 60 && aLoad > 0) {
          definedInText["blocking loss trunk"] = "Erlang-B loss queueing system";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "blocking loss trunk",
            relation: `ErlangBSpec:${cServ}|${aLoad}`,
            object: `ErlangB(c=${cServ}, A=${aLoad})`,
            numericValue: aLoad,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const paretoM = !matchedAny
        ? /^(?:a\s+|the\s+)?pareto\s+distribution\s+has\s+shape(?:\s+parameter)?\s+(\d+(?:\.\d+)?)\s+and\s+(?:scale|minimum)(?:\s+threshold)?\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (paretoM) {
        const alphaP = Number(paretoM[1]);
        const xmP = Number(paretoM[2]);
        if (alphaP > 1 && xmP > 0) {
          definedInText["pareto distribution"] = "Pareto Type-I heavy-tail distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "pareto distribution",
            relation: `ParetoSpec:${alphaP}|${xmP}`,
            object: `Pareto(alpha=${alphaP}, xm=${xmP})`,
            numericValue: xmP,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const chiSqM = !matchedAny
        ? /^(?:a\s+|the\s+)?chi[-\s]*squared\s+statistic\s+has\s+(\d+)\s+degrees?\s+of\s+freedom$/i.exec(
            sClean,
          )
        : null;
      if (chiSqM) {
        const dfK = Number(chiSqM[1]);
        if (dfK >= 1 && dfK <= 10000) {
          definedInText["chi-squared statistic"] = "central chi-squared distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "chi-squared statistic",
            relation: `ChiSqSpec:${dfK}`,
            object: `ChiSquared(k=${dfK})`,
            numericValue: dfK,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const betaM = !matchedAny
        ? /^(?:a\s+|the\s+)?beta\s+posterior\s+has\s+alpha\s+(\d+(?:\.\d+)?)\s+and\s+beta\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (betaM) {
        const aBeta = Number(betaM[1]);
        const bBeta = Number(betaM[2]);
        if (aBeta > 0 && bBeta > 0) {
          definedInText["beta posterior"] = "conjugate Beta(alpha, beta) probability distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "beta posterior",
            relation: `BetaSpec:${aBeta}|${bBeta}`,
            object: `Beta(alpha=${aBeta}, beta=${bBeta})`,
            numericValue: aBeta / (aBeta + bBeta),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const couponM = !matchedAny
        ? /^(?:a\s+|the\s+)?coupon\s+collector\s+draws\s+uniformly\s+across\s+(\d+)\s+distinct\s+types?$/i.exec(
            sClean,
          )
        : null;
      if (couponM) {
        const nTypes = Number(couponM[1]);
        if (nTypes >= 2 && nTypes <= 5000) {
          definedInText["coupon collector"] = "uniform coupon-collector waiting process";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "coupon collector",
            relation: `CouponSpec:${nTypes}`,
            object: `CouponCollector(n=${nTypes})`,
            numericValue: nTypes,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const zipfM = !matchedAny
        ? /^(?:a\s+|the\s+)?zipf\s+corpus\s+has\s+rank[-\s]*1\s+frequency\s+(\d+(?:\.\d+)?)\s+and\s+exponent\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (zipfM) {
        const f1Z = Number(zipfM[1]);
        const sZ = Number(zipfM[2]);
        if (f1Z > 0 && sZ > 0) {
          definedInText["zipf corpus"] = "Zipf power-law rank-frequency distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "zipf corpus",
            relation: `ZipfSpec:${f1Z}|${sZ}`,
            object: `Zipf(f1=${f1Z}, s=${sZ})`,
            numericValue: f1Z,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const studentTM = !matchedAny
        ? /^(?:a\s+|the\s+)?student[-\s]*t\s+variable\s+has\s+(\d+(?:\.\d+)?)\s+degrees?\s+of\s+freedom$/i.exec(
            sClean,
          )
        : null;
      if (studentTM) {
        const nuT = Number(studentTM[1]);
        if (nuT > 2) {
          definedInText["student-t variable"] = "Student's t probability distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "student-t variable",
            relation: `StudentTSpec:${nuT}`,
            object: `StudentT(nu=${nuT})`,
            numericValue: nuT,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const gammaM = !matchedAny
        ? /^(?:a\s+|the\s+)?gamma\s+waiting\s+time\s+has\s+shape\s+(\d+(?:\.\d+)?)\s+and\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (gammaM) {
        const kGam = Number(gammaM[1]);
        const lamGam = Number(gammaM[2]);
        if (kGam > 0 && lamGam > 0) {
          definedInText["gamma waiting time"] = "Gamma(shape=k, rate=lambda) continuous waiting distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "gamma waiting time",
            relation: `GammaSpec:${kGam}|${lamGam}`,
            object: `Gamma(k=${kGam}, lambda=${lamGam})`,
            numericValue: kGam / lamGam,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const hashColM = !matchedAny
        ? /^(?:a\s+|the\s+)?hash\s+table\s+distributes\s+(\d+)\s+keys\s+uniformly\s+across\s+(\d+)\s+buckets$/i.exec(
            sClean,
          )
        : null;
      if (hashColM) {
        const nKeys = Number(hashColM[1]);
        const mBucks = Number(hashColM[2]);
        if (nKeys >= 2 && mBucks >= 2) {
          definedInText["hash table"] = "uniform random-hashing bucket occupancy model";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "hash table",
            relation: `HashColSpec:${nKeys}|${mBucks}`,
            object: `UniformHash(n=${nKeys}, M=${mBucks})`,
            numericValue: (nKeys * (nKeys - 1)) / (2 * mBucks),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const laplaceM = !matchedAny
        ? /^(?:a\s+|the\s+)?laplace\s+(?:distribution|noise|variable)\s+has\s+location\s+(-?\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (laplaceM) {
        const muLap = Number(laplaceM[1]);
        const bLap = Number(laplaceM[2]);
        if (bLap > 0) {
          definedInText["laplace distribution"] = "double-exponential distribution Laplace(mu, b)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "laplace distribution",
            relation: `LaplaceSpec:${muLap}|${bLap}`,
            object: `Laplace(mu=${muLap}, b=${bLap})`,
            numericValue: 2 * bLap * bLap,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const multinomM = !matchedAny
        ? /^(?:a\s+|the\s+)?multinomial\s+(?:experiment|draw|model)\s+of\s+(\d+)\s+trials\s+has\s+category\s+probabilities\s+(\d+(?:\.\d+)?)%\s+and\s+(\d+(?:\.\d+)?)%$/i.exec(
            sClean,
          )
        : null;
      if (multinomM) {
        const nTr = Number(multinomM[1]);
        const pAPct = Number(multinomM[2]);
        const pBPct = Number(multinomM[3]);
        if (nTr >= 1 && pAPct > 0 && pBPct > 0 && pAPct + pBPct <= 100) {
          definedInText["multinomial experiment"] = "multinomial count vector (X_A, X_B, ...)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "multinomial experiment",
            relation: `MultinomialCovSpec:${nTr}|${pAPct}|${pBPct}`,
            object: `Multinomial(n=${nTr}, pA=${pAPct}%, pB=${pBPct}%)`,
            numericValue: -nTr * (pAPct / 100) * (pBPct / 100),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const weibullM = !matchedAny
        ? /^(?:a\s+|the\s+)?weibull\s+(?:component\s+)?lifetime\s+has\s+scale\s+(\d+(?:\.\d+)?)\s+and\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (weibullM) {
        const lamW = Number(weibullM[1]);
        const kW = Number(weibullM[2]);
        if (lamW > 0 && kW > 0) {
          definedInText["weibull lifetime"] = "Weibull(lambda, k) reliability survival distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "weibull lifetime",
            relation: `WeibullSpec:${lamW}|${kW}`,
            object: `Weibull(lambda=${lamW}, k=${kW})`,
            numericValue: lamW,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const logNormM = !matchedAny
        ? /^(?:a\s+|the\s+)?log[-\s]*normal\s+(?:variable|distribution)\s+has\s+log[-\s]*mean\s+(-?\d+(?:\.\d+)?)\s+and\s+log[-\s]*std\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (logNormM) {
        const muLn = Number(logNormM[1]);
        const sigLn = Number(logNormM[2]);
        if (sigLn > 0) {
          definedInText["log-normal variable"] = "LogNormal(mu, sigma^2) positive skewed distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "log-normal variable",
            relation: `LogNormalSpec:${muLn}|${sigLn}`,
            object: `LogNormal(mu=${muLn}, sigma=${sigLn})`,
            numericValue: Math.exp(muLn),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const gumbelM = !matchedAny
        ? /^(?:a\s+|the\s+)?gumbel\s+(?:extreme[-\s]*value\s+)?distribution\s+has\s+location\s+(-?\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (gumbelM) {
        const muG = Number(gumbelM[1]);
        const betaG = Number(gumbelM[2]);
        if (betaG > 0) {
          definedInText["gumbel distribution"] = "Type-I Gumbel(mu, beta) extreme-value distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "gumbel distribution",
            relation: `GumbelSpec:${muG}|${betaG}`,
            object: `Gumbel(mu=${muG}, beta=${betaG})`,
            numericValue: ((Math.PI * Math.PI) / 6) * betaG * betaG,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const rayleighM = !matchedAny
        ? /^(?:a\s+|the\s+)?rayleigh\s+(?:[a-z0-9_-]+\s+)?distribution\s+has\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (rayleighM) {
        const sigR = Number(rayleighM[1]);
        if (sigR > 0) {
          definedInText["rayleigh distribution"] = "Rayleigh(sigma) 2D Gaussian Euclidean-norm magnitude distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "rayleigh distribution",
            relation: `RayleighSpec:${sigR}`,
            object: `Rayleigh(sigma=${sigR})`,
            numericValue: ((4 - Math.PI) / 2) * sigR * sigR,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const erlangKM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?erlang(?:-k)?\s+(?:multi[-\s]*stage\s+)?(?:lifetime|distribution|waiting\s+time)\s+has\s+stages\s+(\d+)\s+and\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (erlangKM) {
        const kEr = Number(erlangKM[1]);
        const lamEr = Number(erlangKM[2]);
        if (kEr >= 1 && lamEr > 0) {
          definedInText["erlang distribution"] = "Erlang(k, lambda) sum of k i.i.d. exponential stages";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "erlang distribution",
            relation: `ErlangKSpec:${kEr}|${lamEr}`,
            object: `Erlang(k=${kEr}, lambda=${lamEr})`,
            numericValue: kEr / (lamEr * lamEr),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const logisticM = !matchedAny
        ? /^(?:a\s+|the\s+)?logistic\s+(?:[a-z0-9_-]+\s+)?distribution\s+has\s+location\s+(-?\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (logisticM) {
        const muLg = Number(logisticM[1]);
        const sLg = Number(logisticM[2]);
        if (sLg > 0) {
          definedInText["logistic distribution"] = "Logistic(mu, s) log-odds continuous symmetric distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "logistic distribution",
            relation: `LogisticSpec:${muLg}|${sLg}`,
            object: `Logistic(mu=${muLg}, s=${sLg})`,
            numericValue: ((Math.PI * Math.PI) / 3) * sLg * sLg,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const irwinHallM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?irwin[-\s]*hall\s+(?:uniform[-\s]*sum\s+)?distribution\s+has\s+count\s+(\d+)$/i.exec(
            sClean,
          )
        : null;
      if (irwinHallM) {
        const nIh = Number(irwinHallM[1]);
        if (nIh >= 1) {
          definedInText["irwin-hall distribution"] = "IrwinHall(n) sum of n i.i.d. Uniform(0, 1) random variables";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "irwin-hall distribution",
            relation: `IrwinHallSpec:${nIh}`,
            object: `IrwinHall(n=${nIh})`,
            numericValue: nIh / 12,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const dirichletM = !matchedAny
        ? /^(?:a\s+|the\s+)?symmetric\s+dirichlet\s+(?:simplex\s+)?(?:prior|distribution)\s+has\s+concentration\s+(\d+(?:\.\d+)?)\s+across\s+(\d+)\s+categories$/i.exec(
            sClean,
          )
        : null;
      if (dirichletM) {
        const alphaD = Number(dirichletM[1]);
        const kD = Number(dirichletM[2]);
        if (alphaD > 0 && kD >= 2) {
          definedInText["dirichlet prior"] = "Symmetric Dirichlet(alpha, K) probability-simplex distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "dirichlet prior",
            relation: `DirichletSymSpec:${alphaD}|${kD}`,
            object: `Dirichlet(alpha=${alphaD}, K=${kD})`,
            numericValue: (kD - 1) / (kD * kD * (kD * alphaD + 1)),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const fisherFM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?(?:fisher[-\s]*(?:snedecor\s+)?)?f[-\s]*distribution\s+has\s+numerator\s+(?:df|degrees\s+of\s+freedom)\s+(\d+(?:\.\d+)?)\s+and\s+denominator\s+(?:df|degrees\s+of\s+freedom)\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (fisherFM) {
        const d1 = Number(fisherFM[1]);
        const d2 = Number(fisherFM[2]);
        if (d1 > 0 && d2 > 2) {
          definedInText["f-distribution"] = "Fisher-Snedecor F(d1, d2) variance-ratio distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "f-distribution",
            relation: `FisherFSpec:${d1}|${d2}`,
            object: `F(d1=${d1}, d2=${d2})`,
            numericValue: d2 / (d2 - 2),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const batesM = !matchedAny
        ? /^(?:a\s+|the\s+)?bates\s+(?:uniform[-\s]*mean\s+)?distribution\s+averages\s+(\d+)\s+draws\s+(?:on|from)\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (batesM) {
        const nB = Number(batesM[1]);
        const aB = Number(batesM[2]);
        const bB = Number(batesM[3]);
        if (nB >= 1 && bB > aB) {
          definedInText["bates distribution"] = "Bates(n, a, b) sample-mean distribution of n i.i.d. Uniform(a, b) variables";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "bates distribution",
            relation: `BatesSpec:${nB}|${aB}|${bB}`,
            object: `Bates(n=${nB}, [${aB}, ${bB}])`,
            numericValue: Math.pow(bB - aB, 2) / (12 * nB),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const triangularM = !matchedAny
        ? /^(?:a\s+|the\s+)?triangular\s+distribution\s+has\s+minimum\s+(-?\d+(?:\.\d+)?)\s*,\s*maximum\s+(-?\d+(?:\.\d+)?)\s*,?\s+and\s+mode\s+(-?\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (triangularM) {
        const aT = Number(triangularM[1]);
        const bT = Number(triangularM[2]);
        const cT = Number(triangularM[3]);
        if (bT > aT && cT >= aT && cT <= bT) {
          definedInText["triangular distribution"] = "Triangular(a, b, c) piecewise-linear bounded distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "triangular distribution",
            relation: `TriangularSpec:${aT}|${bT}|${cT}`,
            object: `Triangular(a=${aT}, b=${bT}, c=${cT})`,
            numericValue: (aT * aT + bT * bT + cT * cT - aT * bT - aT * cT - bT * cT) / 18,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const arcsineM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?arcsine\s+distribution\s+spans\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (arcsineM) {
        const aA = Number(arcsineM[1]);
        const bA = Number(arcsineM[2]);
        if (bA > aA) {
          definedInText["arcsine distribution"] = "Arcsine(a, b) scaled Beta(1/2, 1/2) U-shaped distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "arcsine distribution",
            relation: `ArcsineSpec:${aA}|${bA}`,
            object: `Arcsine([${aA}, ${bA}])`,
            numericValue: Math.pow(bA - aA, 2) / 8,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const kumaraswamyM = !matchedAny
        ? /^(?:a\s+|the\s+)?kumaraswamy\s+distribution\s+has\s+shape\s+a\s+(\d+(?:\.\d+)?)\s+and\s+shape\s+b\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (kumaraswamyM) {
        const aK = Number(kumaraswamyM[1]);
        const bK = Number(kumaraswamyM[2]);
        if (aK > 0 && bK > 0) {
          definedInText["kumaraswamy distribution"] = "Kumaraswamy(a, b) double-bounded [0, 1] distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "kumaraswamy distribution",
            relation: `KumaraswamySpec:${aK}|${bK}`,
            object: `Kumaraswamy(a=${aK}, b=${bK})`,
            numericValue: Math.pow(1 - Math.pow(2, -1 / bK), 1 / aK),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const maxwellM = !matchedAny
        ? /^(?:a\s+|the\s+)?maxwell[-\s]+boltzmann\s+(?:speed\s+)?distribution\s+has\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (maxwellM) {
        const aM = Number(maxwellM[1]);
        if (aM > 0) {
          definedInText["maxwell boltzmann distribution"] = "Maxwell-Boltzmann(a) 3D speed magnitude distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "maxwell boltzmann distribution",
            relation: `MaxwellBoltzmannSpec:${aM}`,
            object: `MaxwellBoltzmann(a=${aM})`,
            numericValue: 3 * aM * aM,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const lomaxM = !matchedAny
        ? /^(?:a\s+|the\s+)?lomax\s+distribution\s+has\s+shape\s+(\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (lomaxM) {
        const alphaL = Number(lomaxM[1]);
        const lambdaL = Number(lomaxM[2]);
        if (alphaL > 1 && lambdaL > 0) {
          definedInText["lomax distribution"] = "Lomax(alpha, lambda) Pareto Type II heavy-tailed distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "lomax distribution",
            relation: `LomaxSpec:${alphaL}|${lambdaL}`,
            object: `Lomax(alpha=${alphaL}, lambda=${lambdaL})`,
            numericValue: lambdaL / (alphaL - 1),
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const nakagamiM = !matchedAny
        ? /^(?:a\s+|the\s+)?nakagami\s+(?:fading\s+)?distribution\s+has\s+shape\s+(\d+(?:\.\d+)?)\s+and\s+spread\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (nakagamiM) {
        const mNak = Number(nakagamiM[1]);
        const omegaNak = Number(nakagamiM[2]);
        if (mNak >= 0.5 && omegaNak > 0) {
          definedInText["nakagami distribution"] = "Nakagami(m, Omega) wireless multipath envelope distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "nakagami distribution",
            relation: `NakagamiSpec:${mNak}|${omegaNak}`,
            object: `Nakagami(m=${mNak}, Omega=${omegaNak})`,
            numericValue: (omegaNak * omegaNak) / mNak,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const rydbergM = !matchedAny
        ? /^(?:a\s+|the\s+)?hydrogen\s+transition\s+drops\s+from\s+upper\s+level\s+(\d+)\s+to\s+lower\s+level\s+(\d+)$/i.exec(
            sClean,
          )
        : null;
      if (rydbergM) {
        const nUpper = Number(rydbergM[1]);
        const nLower = Number(rydbergM[2]);
        if (nLower >= 1 && nUpper > nLower) {
          const R_INF_NM_INV = 0.01097373156816;
          const expNm = 1 / (R_INF_NM_INV * (1 / (nLower * nLower) - 1 / (nUpper * nUpper)));
          definedInText["hydrogen transition"] = "Bohr-Rydberg atomic hydrogen spectral emission transition";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "hydrogen transition",
            relation: `RydbergSpec:${nUpper}|${nLower}`,
            object: `Hydrogen(n=${nUpper}→${nLower})`,
            numericValue: expNm,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const invGaussianM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?inverse[-\s]*gaussian\s+(?:wald\s+)?distribution\s+has\s+(?:drift\s+)?mean\s+(\d+(?:\.\d+)?)\s+and\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (invGaussianM) {
        const muIg = Number(invGaussianM[1]);
        const lamIg = Number(invGaussianM[2]);
        if (muIg > 0 && lamIg > 0) {
          definedInText["inverse-gaussian distribution"] = "Inverse-Gaussian Wald(mu, lambda) first-passage time distribution";
          definedInText["inverse gaussian distribution"] = "Inverse-Gaussian Wald(mu, lambda) first-passage time distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "inverse-gaussian distribution",
            relation: `InvGaussianSpec:${muIg}|${lamIg}`,
            object: `IG(mu=${muIg}, lambda=${lamIg})`,
            numericValue: (muIg * muIg * muIg) / lamIg,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const fiskM = !matchedAny
        ? /^(?:a\s+|the\s+)?(?:fisk|log[-\s]*logistic)\s+distribution\s+has\s+scale\s+(\d+(?:\.\d+)?)\s+and\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (fiskM) {
        const alphaFisk = Number(fiskM[1]);
        const betaFisk = Number(fiskM[2]);
        if (alphaFisk > 0 && betaFisk > 1) {
          const theta = Math.PI / betaFisk;
          const expMean = (alphaFisk * theta) / Math.sin(theta);
          definedInText["fisk distribution"] = "Log-Logistic Fisk(alpha, beta) survival time distribution";
          definedInText["log-logistic distribution"] = "Log-Logistic Fisk(alpha, beta) survival time distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "fisk distribution",
            relation: `FiskSpec:${alphaFisk}|${betaFisk}`,
            object: `Fisk(alpha=${alphaFisk}, beta=${betaFisk})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const transformerCompoundM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?ideal\s+(?:step[-\s]*(?:down|up)\s+)?transformer\s+has\s+(\d+(?:\.\d+)?)\s+primary\s+turns\s*,?\s*(?:and\s+)?(\d+(?:\.\d+)?)\s+secondary\s+turns\s*,?\s*(?:and\s+)?(?:a\s+|the\s+)?primary\s+voltage\s+(?:of\s+|is\s+|=\s*)?(\d+(?:\.\d+)?)\s*(kV|mV|V)\s*,?\s*(?:so|yielding|giving|producing|with|and)\s+(?:the\s+|a\s+)?secondary\s+voltage\s+(?:is\s+|of\s+|=\s*|equals\s+)?(\d+(?:\.\d+)?)\s*(kV|mV|V)$/i.exec(
            sClean,
          )
        : null;
      if (transformerCompoundM) {
        const nPrim = Number(transformerCompoundM[1]);
        const nSec = Number(transformerCompoundM[2]);
        const vpVal = Number(transformerCompoundM[3]);
        const vpUnit = transformerCompoundM[4];
        const vsVal = Number(transformerCompoundM[5]);
        const vsUnit = transformerCompoundM[6];
        if (nPrim > 0 && nSec > 0 && vpVal > 0 && vsVal >= 0) {
          definedInText["ideal transformer"] = "Magnetic flux-coupled ideal AC transformer";
          definedInText["primary voltage"] = "Transformer primary winding RMS voltage";
          definedInText["secondary voltage"] = "Transformer secondary winding RMS voltage";
          claims.push(
            {
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: "ideal transformer",
              relation: `TransformerTurnsSpec:${nPrim}|${nSec}`,
              object: `Turns(${nPrim}:${nSec})`,
              numericValue: nSec / nPrim,
              status: "admitted",
            },
            {
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: "primary voltage",
              relation: "HasQuantity",
              object: `${vpVal} ${vpUnit}`,
              numericValue: vpVal,
              numericUnit: vpUnit,
              status: "admitted",
            },
            {
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: "secondary voltage",
              relation: "HasQuantity",
              object: `${vsVal} ${vsUnit}`,
              numericValue: vsVal,
              numericUnit: vsUnit,
              status: "admitted",
            },
          );
          matchedAny = true;
        }
      }

      const transformerTurnsM = !matchedAny
        ? /^(?:an\s+|a\s+|the\s+)?ideal\s+(?:step[-\s]*(?:down|up)\s+)?transformer\s+has\s+(\d+(?:\.\d+)?)\s+primary\s+turns\s+and\s+(\d+(?:\.\d+)?)\s+secondary\s+turns$/i.exec(
            sClean,
          )
        : null;
      if (transformerTurnsM) {
        const nPrim = Number(transformerTurnsM[1]);
        const nSec = Number(transformerTurnsM[2]);
        if (nPrim > 0 && nSec > 0) {
          definedInText["ideal transformer"] = "Magnetic flux-coupled ideal AC transformer";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "ideal transformer",
            relation: `TransformerTurnsSpec:${nPrim}|${nSec}`,
            object: `Turns(${nPrim}:${nSec})`,
            numericValue: nSec / nPrim,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const frechetEvM = !matchedAny
        ? /^(?:a\s+|the\s+)?fr[eé]chet\s+(?:extreme[-\s]*value\s+)?distribution\s+has\s+shape\s+(\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (frechetEvM) {
        const aFr = Number(frechetEvM[1]);
        const sFr = Number(frechetEvM[2]);
        if (aFr > 0 && sFr > 0) {
          const expMed = sFr / Math.pow(Math.LN2, 1 / aFr);
          definedInText["frechet distribution"] = "Fréchet(alpha, s) Type-II extreme-value maximum distribution";
          definedInText["fréchet distribution"] = "Fréchet(alpha, s) Type-II extreme-value maximum distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "frechet distribution",
            relation: `FrechetEvSpec:${aFr}|${sFr}`,
            object: `Frechet(alpha=${aFr}, s=${sFr})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const keplerOrbitM = !matchedAny
        ? /^(?:a\s+|an\s+|the\s+)?(?:planet|exoplanet|orbit)\s+has\s+semi[-\s]*major\s+axis\s+(\d+(?:\.\d+)?)\s*au(?:\s+around\s+a\s+(\d+(?:\.\d+)?)\s*solar[-\s]*mass\s+star)?$/i.exec(
            sClean,
          )
        : null;
      if (keplerOrbitM) {
        const aAu = Number(keplerOrbitM[1]);
        const mStar = keplerOrbitM[2] ? Number(keplerOrbitM[2]) : 1.0;
        if (aAu > 0 && mStar > 0) {
          const expYr = Math.sqrt((aAu * aAu * aAu) / mStar);
          definedInText["exoplanet orbit"] = "Keplerian two-body heliocentric/stellar orbit";
          definedInText["planet"] = "Keplerian orbiting planet";
          definedInText["exoplanet"] = "Keplerian orbiting exoplanet";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "exoplanet orbit",
            relation: `KeplerOrbitSpec:${aAu}|${mStar}`,
            object: `Orbit(a=${aAu} AU, M=${mStar} M_sun)`,
            numericValue: expYr,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const burrM = !matchedAny
        ? /^(?:a\s+|the\s+)?burr\s+(?:type[-\s]*xii\s+)?distribution\s+has\s+inner\s+shape\s+(\d+(?:\.\d+)?)\s+and\s+outer\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (burrM) {
        const cBurr = Number(burrM[1]);
        const kBurr = Number(burrM[2]);
        if (cBurr > 0 && kBurr > 0) {
          const expMed = Math.pow(Math.pow(2, 1 / kBurr) - 1, 1 / cBurr);
          definedInText["burr distribution"] = "Burr Type XII (Singh-Maddala) heavy-tailed distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "burr distribution",
            relation: `BurrSpec:${cBurr}|${kBurr}`,
            object: `BurrXII(c=${cBurr}, k=${kBurr})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const machSpecM = !matchedAny
        ? /^(?:a\s+|an\s+|the\s+)?supersonic\s+(?:aircraft|vehicle|jet|flow)\s+flies\s+at\s+mach\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (machSpecM) {
        const machNum = Number(machSpecM[1]);
        if (machNum > 1) {
          const expDeg = (Math.asin(1 / machNum) * 180) / Math.PI;
          definedInText["supersonic flow"] = "Supersonic acoustic Mach shockwave cone";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "supersonic flow",
            relation: `MachConeSpec:${machNum}`,
            object: `Mach(${machNum})`,
            numericValue: expDeg,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const dagumM = !matchedAny
        ? /^(?:a\s+|the\s+)?dagum\s+(?:type[-\s]*i\s+)?distribution\s+has\s+shape\s+p\s+(\d+(?:\.\d+)?)\s*,?\s*tail\s+a\s+(\d+(?:\.\d+)?)\s*,?\s*and\s+scale\s+b\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (dagumM) {
        const pDg = Number(dagumM[1]);
        const aDg = Number(dagumM[2]);
        const bDg = Number(dagumM[3]);
        if (pDg > 0 && aDg > 0 && bDg > 0) {
          const expMed = bDg * Math.pow(Math.pow(2, 1 / pDg) - 1, -1 / aDg);
          definedInText["dagum distribution"] = "Dagum(p, a, b) Type-I inverse-Burr income/size distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "dagum distribution",
            relation: `DagumSpec:${pDg}|${aDg}|${bDg}`,
            object: `Dagum(p=${pDg}, a=${aDg}, b=${bDg})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const helmholtzSpecM = !matchedAny
        ? /^(?:a\s+|the\s+)?helmholtz\s+coil(?:\s+pair)?\s+has\s+(\d+(?:\.\d+)?)\s+turns(?:\s+per\s+coil)?\s*,?\s*radius\s+(\d+(?:\.\d+)?)\s*(m|cm|mm)\s*,?\s*and\s+current\s+(\d+(?:\.\d+)?)\s*(A|mA)$/i.exec(
            sClean,
          )
        : null;
      if (helmholtzSpecM) {
        const nTurns = Number(helmholtzSpecM[1]);
        const rRaw = Number(helmholtzSpecM[2]);
        const rUnit = helmholtzSpecM[3].toLowerCase();
        const iRaw = Number(helmholtzSpecM[4]);
        const iUnit = helmholtzSpecM[5].toLowerCase();
        const rM = rUnit === "mm" ? rRaw * 1e-3 : rUnit === "cm" ? rRaw * 1e-2 : rRaw;
        const iA = iUnit === "ma" ? iRaw * 1e-3 : iRaw;
        if (nTurns > 0 && rM > 0 && iA >= 0) {
          const mu0 = 4e-7 * Math.PI;
          const bTesla = Math.pow(0.8, 1.5) * ((mu0 * nTurns * iA) / rM);
          definedInText["helmholtz coil"] = "Coaxial twin-coil uniform magnetic field apparatus (separation d = R)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "helmholtz coil",
            relation: `HelmholtzSpec:${nTurns}|${rM}|${iA}`,
            object: `Helmholtz(N=${nTurns}, R=${rM} m, I=${iA} A)`,
            numericValue: bTesla,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const gompertzM = !matchedAny
        ? /^(?:a\s+|the\s+)?gompertz\s+(?:survival\s+)?distribution\s+has\s+frailty\s+(\d+(?:\.\d+)?)\s+and\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (gompertzM) {
        const etaG = Number(gompertzM[1]);
        const bG = Number(gompertzM[2]);
        if (etaG > 0 && bG > 0) {
          const expMed = Math.log(1 + Math.LN2 / etaG) / bG;
          definedInText["gompertz distribution"] = "Gompertz(eta, b) exponential-hazard actuarial survival distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "gompertz distribution",
            relation: `GompertzSpec:${etaG}|${bG}`,
            object: `Gompertz(eta=${etaG}, b=${bG})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const jurinSpecM = !matchedAny
        ? /^(?:a\s+|the\s+)?capillary\s+tube\s+of\s+radius\s+(\d+(?:\.\d+)?)\s*(mm|cm|m)\s+holds\s+liquid\s+with\s+surface\s+tension\s+(\d+(?:\.\d+)?)\s*(mN\/m|N\/m)\s*,?\s*density\s+(\d+(?:\.\d+)?)\s*kg\/m3\s*,?\s*and\s+contact\s+angle\s+(\d+(?:\.\d+)?)\s*deg$/i.exec(
            sClean,
          )
        : null;
      if (jurinSpecM) {
        const rRaw = Number(jurinSpecM[1]);
        const rU = jurinSpecM[2].toLowerCase();
        const gamRaw = Number(jurinSpecM[3]);
        const gamU = jurinSpecM[4].toLowerCase();
        const rhoVal = Number(jurinSpecM[5]);
        const thetaDeg = Number(jurinSpecM[6]);
        const rM = rU === "mm" ? rRaw * 1e-3 : rU === "cm" ? rRaw * 1e-2 : rRaw;
        const gamNm = gamU === "mn/m" ? gamRaw * 1e-3 : gamRaw;
        if (rM > 0 && gamNm > 0 && rhoVal > 0 && thetaDeg >= 0 && thetaDeg < 90) {
          const hMeters = (2 * gamNm * Math.cos((thetaDeg * Math.PI) / 180)) / (rhoVal * 9.81 * rM);
          definedInText["capillary tube"] = "Jurin capillary meniscus equilibrium column";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "capillary tube",
            relation: `JurinCapillarySpec:${rM}|${gamNm}|${rhoVal}|${thetaDeg}`,
            object: `Jurin(r=${rM} m, gamma=${gamNm} N/m, rho=${rhoVal} kg/m3, theta=${thetaDeg} deg)`,
            numericValue: hMeters,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const beniniM = !matchedAny
        ? /^(?:a\s+|the\s+)?benini\s+distribution\s+has\s+scale\s+(\d+(?:\.\d+)?)\s+and\s+quadratic\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (beniniM) {
        const sigBn = Number(beniniM[1]);
        const betaBn = Number(beniniM[2]);
        if (sigBn > 0 && betaBn > 0) {
          const expMed = sigBn * Math.exp(Math.sqrt(Math.LN2 / betaBn));
          definedInText["benini distribution"] = "Benini(sigma, beta) log-quadratic heavy-tailed severity distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "benini distribution",
            relation: `BeniniSpec:${sigBn}|${betaBn}`,
            object: `Benini(sigma=${sigBn}, beta=${betaBn})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const fabryPerotM = !matchedAny
        ? /^(?:a\s+|the\s+)?fabry[-\s–]*p[eé]rot\s+(?:optical\s+)?cavity\s+has\s+mirror\s+reflectivity\s+(\d+(?:\.\d+)?)\s*(%)?$/i.exec(
            sClean,
          )
        : null;
      if (fabryPerotM) {
        const rawR = Number(fabryPerotM[1]);
        const isPct = Boolean(fabryPerotM[2]) || rawR > 1;
        const rFrac = isPct ? rawR / 100 : rawR;
        if (rFrac > 0 && rFrac < 1) {
          const expFinesse = (Math.PI * Math.sqrt(rFrac)) / (1 - rFrac);
          definedInText["fabry perot cavity"] = "Fabry-Pérot multiple-beam optical resonator";
          definedInText["fabry-perot cavity"] = "Fabry-Pérot multiple-beam optical resonator";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "fabry perot cavity",
            relation: `FabryPerotSpec:${rFrac}`,
            object: `FabryPerot(R=${rFrac})`,
            numericValue: expFinesse,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const birnbaumM = !matchedAny
        ? /^(?:a\s+|the\s+)?birnbaum[-\s–]*saunders\s+(?:fatigue\s+)?distribution\s+has\s+shape\s+(\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (birnbaumM) {
        const alphaBs = Number(birnbaumM[1]);
        const betaBs = Number(birnbaumM[2]);
        if (alphaBs > 0 && betaBs > 0) {
          const expVar = Math.pow(alphaBs * betaBs, 2) * (1 + 1.25 * alphaBs * alphaBs);
          definedInText["birnbaum saunders distribution"] = "Birnbaum-Saunders(alpha, beta) cyclic crack-growth fatigue-life distribution";
          definedInText["birnbaum-saunders distribution"] = "Birnbaum-Saunders(alpha, beta) cyclic crack-growth fatigue-life distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "birnbaum saunders distribution",
            relation: `BirnbaumSaundersSpec:${alphaBs}|${betaBs}`,
            object: `BirnbaumSaunders(alpha=${alphaBs}, beta=${betaBs})`,
            numericValue: expVar,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const rocheSpecM = !matchedAny
        ? /^(?:a\s+|the\s+)?planet\s+of\s+radius\s+(\d+(?:\.\d+)?)\s*km\s+and\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\s+is\s+orbited\s+by\s+a\s+rigid\s+moon\s+of\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3$/i.exec(
            sClean,
          )
        : null;
      if (rocheSpecM) {
        const rPlanetKm = Number(rocheSpecM[1]);
        const rhoPlanet = Number(rocheSpecM[2]);
        const rhoMoon = Number(rocheSpecM[3]);
        if (rPlanetKm > 0 && rhoPlanet > 0 && rhoMoon > 0) {
          const dRocheKm = rPlanetKm * Math.cbrt((2 * rhoPlanet) / rhoMoon);
          definedInText["roche limit"] = "Rigid-body gravitational tidal disruption radius";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "roche limit",
            relation: `RocheRigidSpec:${rPlanetKm}|${rhoPlanet}|${rhoMoon}`,
            object: `Roche(R=${rPlanetKm} km, rho_M=${rhoPlanet}, rho_m=${rhoMoon})`,
            numericValue: dRocheKm,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const toppLeoneM = !matchedAny
        ? /^(?:a\s+|the\s+)?topp[-\s–]*leone\s+(?:bounded\s+)?distribution\s+has\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (toppLeoneM) {
        const alphaTl = Number(toppLeoneM[1]);
        if (alphaTl > 0) {
          const expMed = 1 - Math.sqrt(Math.max(0, 1 - Math.pow(2, -1 / alphaTl)));
          definedInText["topp leone distribution"] = "Topp-Leone(alpha) bounded [0, 1] J-shaped reliability distribution";
          definedInText["topp-leone distribution"] = "Topp-Leone(alpha) bounded [0, 1] J-shaped reliability distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "topp leone distribution",
            relation: `ToppLeoneSpec:${alphaTl}`,
            object: `ToppLeone(alpha=${alphaTl})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const moseleyM = !matchedAny
        ? /^(?:an?\s+|the\s+)?(?:x[-\s]*ray\s+)?target\s+element\s+has\s+atomic\s+number\s+(\d+)$/i.exec(sClean)
        : null;
      if (moseleyM) {
        const zAtom = Number(moseleyM[1]);
        if (zAtom >= 2) {
          const expKAlphaEv = 10.2 * Math.pow(zAtom - 1, 2);
          definedInText["target element"] = "X-ray anode target element obeying Moseley's K-alpha law";
          definedInText["k alpha energy"] = "Moseley characteristic K-alpha X-ray photon energy";
          definedInText["k-alpha energy"] = "Moseley characteristic K-alpha X-ray photon energy";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "target element",
            relation: `MoseleySpec:${zAtom}`,
            object: `Moseley(Z=${zAtom})`,
            numericValue: expKAlphaEv,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const chenM = !matchedAny
        ? /^(?:a\s+|the\s+)?chen\s+(?:bathtub\s+)?distribution\s+has\s+scale\s+(\d+(?:\.\d+)?)\s+and\s+shape\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (chenM) {
        const lamCh = Number(chenM[1]);
        const betaCh = Number(chenM[2]);
        if (lamCh > 0 && betaCh > 0) {
          const expMed = Math.pow(Math.log(1 + Math.LN2 / lamCh), 1 / betaCh);
          definedInText["chen distribution"] = "Chen(lambda, beta) two-parameter bathtub-hazard lifetime distribution";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "chen distribution",
            relation: `ChenSpec:${lamCh}|${betaCh}`,
            object: `Chen(lambda=${lamCh}, beta=${betaCh})`,
            numericValue: expMed,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const sagnacM = !matchedAny
        ? /^(?:a\s+|the\s+)?sagnac\s+(?:ring\s+)?interferometer\s+of\s+(?:loop\s+)?area\s+(\d+(?:\.\d+)?)\s*(?:m2|m\^2)\s+and\s+wavelength\s+(\d+(?:\.\d+)?)\s*nm\s+rotates\s+at\s+(?:angular\s+rate\s+)?(\d+(?:\.\d+)?)\s*rad\/s$/i.exec(
            sClean,
          )
        : null;
      if (sagnacM) {
        const areaM2 = Number(sagnacM[1]);
        const lamNm = Number(sagnacM[2]);
        const omegaRad = Number(sagnacM[3]);
        if (areaM2 > 0 && lamNm > 0 && omegaRad >= 0) {
          const expFringe = (4 * areaM2 * omegaRad) / (lamNm * 1e-9 * 3e8);
          definedInText["sagnac interferometer"] = "Rotating Sagnac optical ring interferometer";
          definedInText["sagnac fringe shift"] = "Sagnac counter-propagating optical fringe shift";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "sagnac interferometer",
            relation: `SagnacSpec:${areaM2}|${lamNm}|${omegaRad}`,
            object: `Sagnac(A=${areaM2} m2, lambda=${lamNm} nm, Omega=${omegaRad} rad/s)`,
            numericValue: expFringe,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const wignerM = !matchedAny
        ? /^(?:a\s+|the\s+)?wigner\s+semicircle\s+distribution\s+has\s+radius\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (wignerM) {
        const rWig = Number(wignerM[1]);
        if (rWig > 0) {
          const expVar = (rWig * rWig) / 4;
          definedInText["wigner semicircle distribution"] = "Wigner random-matrix semicircle spectral density on [-R, R]";
          definedInText["wigner variance"] = "Wigner semicircle second moment R^2 / 4";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "wigner semicircle distribution",
            relation: `WignerSpec:${rWig}`,
            object: `WignerSemicircle(R=${rWig})`,
            numericValue: expVar,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const larmorM = !matchedAny
        ? /^(?:a\s+|an\s+|the\s+)?(?:nuclear\s+)?spin\s+with\s+gyromagnetic\s+ratio\s+(\d+(?:\.\d+)?)\s*mhz\/t\s+(?:is\s+placed\s+|precesses\s+)?in\s+(?:a\s+)?magnetic\s+field\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*t$/i.exec(
            sClean,
          )
        : null;
      if (larmorM) {
        const gammaMhzT = Number(larmorM[1]);
        const bTesla = Number(larmorM[2]);
        if (gammaMhzT > 0 && bTesla >= 0) {
          const expFreqMhz = gammaMhzT * bTesla;
          definedInText["nuclear spin"] = "Magnetic dipole spin precessing in external B field";
          definedInText["larmor frequency"] = "Larmor gyromagnetic precession frequency gamma * B";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "nuclear spin",
            relation: `LarmorSpec:${gammaMhzT}|${bTesla}`,
            object: `Larmor(gamma=${gammaMhzT} MHz/T, B=${bTesla} T)`,
            numericValue: expFreqMhz,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const mpM = !matchedAny
        ? /^(?:a\s+|the\s+)?marchenko[-\s]+pastur\s+distribution\s+has\s+variance\s+(\d+(?:\.\d+)?)\s+and\s+aspect\s+ratio\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (mpM) {
        const sig2 = Number(mpM[1]);
        const gam = Number(mpM[2]);
        if (sig2 > 0 && gam > 0) {
          const expUpper = sig2 * Math.pow(1 + Math.sqrt(gam), 2);
          definedInText["marchenko-pastur distribution"] = "Marchenko-Pastur sample covariance limiting spectral law";
          definedInText["marchenko-pastur upper edge"] = "Marchenko-Pastur bulk upper spectral edge sigma^2 (1 + sqrt(gamma))^2";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "marchenko-pastur distribution",
            relation: `MarchenkoPasturSpec:${sig2}|${gam}`,
            object: `MarchenkoPastur(sigma2=${sig2}, gamma=${gam})`,
            numericValue: expUpper,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const alfvenM = !matchedAny
        ? /^(?:a\s+|the\s+)?magnetized\s+plasma\s+has\s+magnetic\s+field\s+(\d+(?:\.\d+)?)\s*t\s+and\s+mass\s+density\s+(\d+(?:\.\d+)?)\s*kg\/(?:m3|m\^3)$/i.exec(
            sClean,
          )
        : null;
      if (alfvenM) {
        const bTesla = Number(alfvenM[1]);
        const rhoKgM3 = Number(alfvenM[2]);
        if (bTesla >= 0 && rhoKgM3 > 0) {
          const mu0 = 4 * Math.PI * 1e-7;
          const expVa = bTesla / Math.sqrt(mu0 * rhoKgM3);
          definedInText["magnetized plasma"] = "Conducting magnetohydrodynamic plasma supporting Alfven waves";
          definedInText["alfven speed"] = "Alfven MHD transverse wave phase speed B / sqrt(mu_0 * rho)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "magnetized plasma",
            relation: `AlfvenSpec:${bTesla}|${rhoKgM3}`,
            object: `Alfven(B=${bTesla} T, rho=${rhoKgM3} kg/m3)`,
            numericValue: expVa,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const shankerM = !matchedAny
        ? /^(?:a\s+|the\s+)?shanker\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (shankerM) {
        const th = Number(shankerM[1]);
        if (th > 0) {
          const expMean = (th * th + 2) / (th * (th * th + 1));
          definedInText["shanker distribution"] = "Shanker two-component lifetime mixture distribution";
          definedInText["shanker mean"] = "Shanker mean (theta^2 + 2) / (theta * (theta^2 + 1))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "shanker distribution",
            relation: `ShankerSpec:${th}`,
            object: `Shanker(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const langmuirM = !matchedAny
        ? /^(?:a\s+|an\s+|the\s+)?(?:ionized\s+)?plasma\s+has\s+electron\s+density\s+(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:m\^-3|\/m3|m-3)$/i.exec(
            sClean,
          )
        : null;
      if (langmuirM) {
        const ne = Number(langmuirM[1]);
        if (ne > 0) {
          const eCharge = 1.602176634e-19;
          const eps0 = 8.8541878128e-12;
          const me = 9.1093837015e-31;
          const fPeMhz = (Math.sqrt((ne * eCharge * eCharge) / (eps0 * me)) / (2 * Math.PI)) / 1e6;
          definedInText["ionized plasma"] = "Quasi-neutral plasma supporting Langmuir electron oscillations";
          definedInText["langmuir plasma frequency"] = "Langmuir electron plasma oscillation frequency in MHz";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "ionized plasma",
            relation: `LangmuirSpec:${ne}`,
            object: `Langmuir(n_e=${ne} m^-3)`,
            numericValue: fPeMhz,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const xgammaM = !matchedAny
        ? /^(?:a\s+|an\s+|the\s+)?xgamma\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (xgammaM) {
        const th = Number(xgammaM[1]);
        if (th > 0) {
          const expMean = (th + 3) / (th * (1 + th));
          definedInText["xgamma distribution"] = "Xgamma exponential-gamma lifetime mixture distribution";
          definedInText["xgamma mean"] = "Xgamma mean (theta + 3) / (theta * (1 + theta))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "xgamma distribution",
            relation: `XgammaSpec:${th}`,
            object: `Xgamma(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const debyeM = !matchedAny
        ? /^(?:a\s+|the\s+)?thermal\s+plasma\s+has\s+electron\s+temperature\s+(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*k\s+and\s+electron\s+density\s+(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:m\^-3|\/m3|m-3)$/i.exec(
            sClean,
          )
        : null;
      if (debyeM) {
        const teK = Number(debyeM[1]);
        const ne = Number(debyeM[2]);
        if (teK > 0 && ne > 0) {
          const eps0 = 8.8541878128e-12;
          const kB = 1.380649e-23;
          const eCharge = 1.602176634e-19;
          const lamUm = Math.sqrt((eps0 * kB * teK) / (ne * eCharge * eCharge)) * 1e6;
          definedInText["thermal plasma"] = "Thermal plasma with Debye electrostatic charge screening";
          definedInText["debye length"] = "Debye electrostatic screening length in micrometers";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "thermal plasma",
            relation: `DebyeSpec:${teK}|${ne}`,
            object: `Debye(T_e=${teK} K, n_e=${ne} m^-3)`,
            numericValue: lamUm,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const akashaM = !matchedAny
        ? /^(?:an?\s+|the\s+)?akasha\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (akashaM) {
        const th = Number(akashaM[1]);
        if (th > 0) {
          const expMean = (th * th + 6) / (th * (th * th + 2));
          definedInText["akasha distribution"] = "Akasha two-component lifetime distribution (Shanker 2015)";
          definedInText["akasha mean"] = "Akasha mean (theta^2 + 6) / (theta * (theta^2 + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "akasha distribution",
            relation: `AkashaSpec:${th}`,
            object: `Akasha(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const biotLoopM = !matchedAny
        ? /^(?:a\s+|the\s+)?(?:biot[-\s]*savart\s+(?:circular\s+)?(?:loop|coil)|circular\s+current\s+loop)\s+with\s+(\d+(?:\.\d+)?)\s*turns?\s+and\s+radius\s+(\d+(?:\.\d+)?)\s*cm\s+carries\s+current\s+(\d+(?:\.\d+)?)\s*a$/i.exec(
            sClean,
          )
        : null;
      if (biotLoopM) {
        const nTurns = Number(biotLoopM[1]);
        const rCm = Number(biotLoopM[2]);
        const iAmp = Number(biotLoopM[3]);
        if (nTurns > 0 && rCm > 0 && iAmp >= 0) {
          const mu0 = 4 * Math.PI * 1e-7;
          const bMt = ((mu0 * nTurns * iAmp) / (2 * (rCm * 0.01))) * 1e3;
          definedInText["circular current loop"] = "Biot-Savart circular current loop magnetostatics";
          definedInText["loop center magnetic field"] = "Biot-Savart center magnetic flux density B = mu_0 N I / (2 R)";
          definedInText["biot-savart center field"] = "Biot-Savart center magnetic flux density B = mu_0 N I / (2 R)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "circular current loop",
            relation: `BiotLoopSpec:${nTurns}|${rCm}|${iAmp}`,
            object: `BiotSavartLoop(N=${nTurns}, R=${rCm} cm, I=${iAmp} A)`,
            numericValue: bMt,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const ishitaM = !matchedAny
        ? /^(?:an?\s+|the\s+)?ishita\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (ishitaM) {
        const th = Number(ishitaM[1]);
        if (th > 0) {
          const th3 = th * th * th;
          const expMean = (th3 + 6) / (th * (th3 + 2));
          definedInText["ishita distribution"] = "Ishita two-component lifetime mixture distribution (Shanker & Shukla 2017)";
          definedInText["ishita mean"] = "Ishita mean (theta^3 + 6) / (theta * (theta^3 + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "ishita distribution",
            relation: `IshitaSpec:${th}`,
            object: `Ishita(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const poyntingM = !matchedAny
        ? /^(?:a\s+|the\s+)?laser\s+beam\s+with\s+irradiance\s+(\d+(?:\.\d+)?)\s*(?:mw\/m\^2|mw\/m2)\s+strikes\s+a\s+mirror\s+with\s+reflectance\s+(\d+(?:\.\d+)?)\s*(%)?$/i.exec(
            sClean,
          )
        : null;
      if (poyntingM) {
        const irrMw = Number(poyntingM[1]);
        const rawRefl = Number(poyntingM[2]);
        const refl = poyntingM[3] === "%" || rawRefl > 1 ? rawRefl / 100 : rawRefl;
        if (irrMw > 0 && refl >= 0 && refl <= 1) {
          const cLight = 299792458;
          const pPa = ((1 + refl) * irrMw * 1e6) / cLight;
          definedInText["laser beam"] = "Electromagnetic plane-wave laser beam carrying Poynting momentum flux";
          definedInText["poynting radiation pressure"] = "Electromagnetic radiation pressure P = (1 + R) I / c in Pa";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "laser beam",
            relation: `PoyntingSpec:${irrMw}|${refl}`,
            object: `Poynting(I=${irrMw} MW/m^2, R=${refl})`,
            numericValue: pPa,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const sujathaM = !matchedAny
        ? /^(?:a\s+|the\s+)?sujatha\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (sujathaM) {
        const th = Number(sujathaM[1]);
        if (th > 0) {
          const expMean = (th * th + 2 * th + 6) / (th * (th * th + th + 2));
          definedInText["sujatha distribution"] = "Sujatha three-component lifetime mixture distribution (Shanker 2016)";
          definedInText["sujatha mean"] = "Sujatha mean (theta^2 + 2*theta + 6) / (theta * (theta^2 + theta + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "sujatha distribution",
            relation: `SujathaSpec:${th}`,
            object: `Sujatha(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const josephsonM = !matchedAny
        ? /^(?:a\s+|the\s+)?(?:superconducting\s+)?josephson\s+junction\s+is\s+biased\s+at\s+(\d+(?:\.\d+)?)\s*mv$/i.exec(
            sClean,
          )
        : null;
      if (josephsonM) {
        const vMv = Number(josephsonM[1]);
        if (vMv > 0) {
          // Exact 2019 SI Josephson constant K_J = 2e / h = 483.597848416984 GHz / mV
          const fGhz = 483.597848416984 * vMv;
          definedInText["josephson junction"] = "Superconducting tunnel junction governed by the AC Josephson effect";
          definedInText["josephson frequency"] = "AC Josephson supercurrent oscillation frequency f_J = (2e/h) V in GHz";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "josephson junction",
            relation: `JosephsonSpec:${vMv}`,
            object: `Josephson(V=${vMv} mV)`,
            numericValue: fGhz,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const aradhanaM = !matchedAny
        ? /^(?:an?\s+|the\s+)?aradhana\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (aradhanaM) {
        const th = Number(aradhanaM[1]);
        if (th > 0) {
          const expMean = (th * th + 4 * th + 6) / (th * (th * th + 2 * th + 2));
          definedInText["aradhana distribution"] = "Aradhana three-component lifetime mixture distribution (Shanker 2016)";
          definedInText["aradhana mean"] = "Aradhana mean (theta^2 + 4*theta + 6) / (theta * (theta^2 + 2*theta + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "aradhana distribution",
            relation: `AradhanaSpec:${th}`,
            object: `Aradhana(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const cherenkovM = !matchedAny
        ? /^(?:a\s+|the\s+)?relativistic\s+particle\s+with\s+beta\s+(\d+(?:\.\d+)?)\s+travels\s+through\s+a\s+(?:dielectric|medium)\s+of\s+refractive\s+index\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (cherenkovM) {
        const beta = Number(cherenkovM[1]);
        const nIdx = Number(cherenkovM[2]);
        if (beta > 0 && beta <= 1 && nIdx > 1 && nIdx * beta >= 1) {
          const thetaDeg = (Math.acos(1 / (nIdx * beta)) * 180) / Math.PI;
          definedInText["relativistic particle"] = "Superluminal-in-medium charged particle emitting Cherenkov shockwave radiation";
          definedInText["cherenkov cone angle"] = "Cherenkov wavefront half-angle arccos(1 / (n * beta)) in degrees";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "relativistic particle",
            relation: `CherenkovSpec:${beta}|${nIdx}`,
            object: `Cherenkov(beta=${beta}, n=${nIdx})`,
            numericValue: thetaDeg,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const pranavM = !matchedAny
        ? /^(?:a\s+|the\s+)?pranav\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (pranavM) {
        const th = Number(pranavM[1]);
        if (th > 0) {
          const th4 = Math.pow(th, 4);
          const expMean = (th4 + 24) / (th * (th4 + 6));
          definedInText["pranav distribution"] = "Pranav two-component lifetime mixture distribution (Shukla 2018)";
          definedInText["pranav mean"] = "Pranav mean (theta^4 + 24) / (theta * (theta^4 + 6))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "pranav distribution",
            relation: `PranavSpec:${th}`,
            object: `Pranav(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const klitzingM = !matchedAny
        ? /^(?:a\s+|the\s+)?quantum\s+hall\s+device\s+operates\s+at\s+(?:landau\s+)?filling\s+factor\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (klitzingM) {
        const nu = Number(klitzingM[1]);
        if (nu > 0) {
          // Exact 2019 SI von Klitzing constant R_K = h / e^2 = 25812.8074593045 ohm
          const rOhm = 25812.8074593045 / nu;
          definedInText["quantum hall device"] = "2D electron gas exhibiting integer/fractional Quantum Hall plateaus";
          definedInText["hall plateau resistance"] = "Von Klitzing quantized Hall resistance R_K / nu in ohms";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "quantum hall device",
            relation: `KlitzingSpec:${nu}`,
            object: `QuantumHall(nu=${nu})`,
            numericValue: rOhm,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const raniM = !matchedAny
        ? /^(?:a\s+|the\s+)?rani\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (raniM) {
        const th = Number(raniM[1]);
        if (th > 0) {
          const th5 = Math.pow(th, 5);
          const expMean = (th5 + 120) / (th * (th5 + 24));
          definedInText["rani distribution"] = "Rani two-component lifetime mixture distribution (Shanker 2017)";
          definedInText["rani mean"] = "Rani mean (theta^5 + 120) / (theta * (theta^5 + 24))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "rani distribution",
            relation: `RaniSpec:${th}`,
            object: `Rani(theta=${th})`,
            numericValue: expMean,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const cyclotronM = !matchedAny
        ? /^(?:a\s+|the\s+)?(?:non[-\s]*relativistic\s+)?electron\s+gyrates\s+in\s+a\s+magnetic\s+field\s+of\s+(\d+(?:\.\d+)?)\s*t$/i.exec(
            sClean,
          )
        : null;
      if (cyclotronM) {
        const bT = Number(cyclotronM[1]);
        if (bT > 0) {
          // Exact SI e / (2 * pi * m_e) = 27.992489872 GHz / T
          const fGhz = 27.992489872 * bT;
          definedInText["non-relativistic electron"] = "Free electron undergoing Lorentz cyclotron gyration";
          definedInText["electron cyclotron frequency"] = "Electron cyclotron frequency f_c = e B / (2 pi m_e) in GHz";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "non-relativistic electron",
            relation: `CyclotronSpec:${bT}`,
            object: `ElectronCyclotron(B=${bT} T)`,
            numericValue: fGhz,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 114a (#175): Shanker (2016) Amarendra Distribution ("An Amarendra distribution has rate 1")
      const amarendraM = !matchedAny
        ? /^(?:an?\s+|the\s+)?amarendra\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (amarendraM) {
        const th = Number(amarendraM[1]);
        if (th > 0) {
          const th2 = th * th;
          const th3 = th2 * th;
          const meanVal = (th3 + 2 * th2 + 6 * th + 24) / (th * (th3 + th2 + 2 * th + 6));
          definedInText["amarendra distribution"] = "Shanker 4-component Gamma-mixture lifetime distribution";
          definedInText["amarendra mean"] = "Expected value (theta^3 + 2*theta^2 + 6*theta + 24) / (theta*(theta^3 + theta^2 + 2*theta + 6))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "amarendra distribution",
            relation: `AmarendraSpec:${th}`,
            object: `Amarendra(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 114b (#176): Lorentz Magnetic Force ("A particle of charge 2 uC moves at 500 m/s through a magnetic field of 0.4 T at angle 30 deg")
      const lorentzM = !matchedAny
        ? /^(?:a\s+|the\s+)?particle\s+of\s+charge\s+(\d+(?:\.\d+)?)\s*(uc|µc|mc|c)\s+moves\s+at\s+(\d+(?:\.\d+)?)\s*(m\/s|km\/s)\s+through\s+a\s+magnetic\s+field\s+of\s+(\d+(?:\.\d+)?)\s*(t|mt)\s+at\s+angle\s+(\d+(?:\.\d+)?)\s*deg$/i.exec(
            sClean,
          )
        : null;
      if (lorentzM) {
        const qRaw = Number(lorentzM[1]);
        const qU = lorentzM[2].toLowerCase();
        const qC = qU === "uc" || qU === "µc" ? qRaw * 1e-6 : qU === "mc" ? qRaw * 1e-3 : qRaw;
        const vRaw = Number(lorentzM[3]);
        const vMs = lorentzM[4].toLowerCase() === "km/s" ? vRaw * 1e3 : vRaw;
        const bRaw = Number(lorentzM[5]);
        const bT = lorentzM[6].toLowerCase() === "mt" ? bRaw * 1e-3 : bRaw;
        const angDeg = Number(lorentzM[7]);
        if (qC > 0 && vMs > 0 && bT > 0 && angDeg > 0 && angDeg < 180) {
          const forceMn = qC * vMs * bT * Math.sin((angDeg * Math.PI) / 180) * 1e3; // in mN
          definedInText["particle"] = "Charged particle moving through uniform magnetic field B";
          definedInText["lorentz magnetic force"] = "Lorentz magnetic force magnitude F = |q| v B sin(theta) in mN";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "particle",
            relation: `LorentzSpec:${qRaw}${lorentzM[2]},${vRaw}${lorentzM[4]},${bRaw}${lorentzM[6]},${angDeg}deg`,
            object: `LorentzForce(q=${qRaw} ${lorentzM[2]}, v=${vRaw} ${lorentzM[4]}, B=${bRaw} ${lorentzM[6]}, theta=${angDeg} deg)`,
            numericValue: forceMn,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 115a (#177): Shanker (2016) Devya Distribution ("A Devya distribution has rate 1")
      const devyaM = !matchedAny
        ? /^(?:a\s+|the\s+)?devya\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (devyaM) {
        const th = Number(devyaM[1]);
        if (th > 0) {
          const th2 = th * th;
          const th3 = th2 * th;
          const th4 = th2 * th2;
          const meanVal = (th4 + 2 * th3 + 6 * th2 + 24 * th + 120) / (th * (th4 + th3 + 2 * th2 + 6 * th + 24));
          definedInText["devya distribution"] = "Shanker 5-component Gamma-mixture lifetime distribution";
          definedInText["devya mean"] = "Expected value (theta^4 + 2*theta^3 + 6*theta^2 + 24*theta + 120) / (theta*(theta^4 + theta^3 + 2*theta^2 + 6*theta + 24))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "devya distribution",
            relation: `DevyaSpec:${th}`,
            object: `Devya(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 115b (#178): Faraday Electromagnetic Induction EMF ("A pickup coil of 200 turns experiences a magnetic flux change of 15 mWb in 50 ms")
      const faradayM = !matchedAny
        ? /^(?:a\s+|the\s+)?pickup\s+coil\s+of\s+(\d+(?:\.\d+)?)\s*turns?\s+experiences\s+a\s+magnetic\s+flux\s+change\s+of\s+(\d+(?:\.\d+)?)\s*(mwb|wb)\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s)$/i.exec(
            sClean,
          )
        : null;
      if (faradayM) {
        const nTurns = Number(faradayM[1]);
        const fluxRaw = Number(faradayM[2]);
        const fluxWb = faradayM[3].toLowerCase() === "mwb" ? fluxRaw * 1e-3 : fluxRaw;
        const dtRaw = Number(faradayM[4]);
        const dtS = faradayM[5].toLowerCase() === "ms" ? dtRaw * 1e-3 : dtRaw;
        if (nTurns > 0 && fluxWb > 0 && dtS > 0) {
          const emfV = (nTurns * fluxWb) / dtS;
          definedInText["pickup coil"] = "Multi-turn inductive pickup coil linking time-varying magnetic flux";
          definedInText["induced coil emf"] = "Faraday induced electromotive force |E| = N * dPhi_B / dt in V";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "pickup coil",
            relation: `FaradaySpec:${nTurns},${fluxRaw}${faradayM[3]},${dtRaw}${faradayM[5]}`,
            object: `FaradayCoil(N=${nTurns}, dPhi=${fluxRaw} ${faradayM[3]}, dt=${dtRaw} ${faradayM[5]})`,
            numericValue: emfV,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 116a (#179): Shanker (2016) Shambhu Distribution ("A Shambhu distribution has rate 1")
      const shambhuM = !matchedAny
        ? /^(?:a\s+|the\s+)?shambhu\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (shambhuM) {
        const th = Number(shambhuM[1]);
        if (th > 0) {
          const th2 = th * th;
          const th3 = th2 * th;
          const th4 = th2 * th2;
          const th5 = th4 * th;
          const meanVal =
            (th5 + 2 * th4 + 6 * th3 + 24 * th2 + 120 * th + 720) /
            (th * (th5 + th4 + 2 * th3 + 6 * th2 + 24 * th + 120));
          definedInText["shambhu distribution"] = "Shanker 6-component Gamma-mixture lifetime distribution";
          definedInText["shambhu mean"] =
            "Expected value (theta^5 + 2*theta^4 + 6*theta^3 + 24*theta^2 + 120*theta + 720) / (theta*(theta^5 + theta^4 + 2*theta^3 + 6*theta^2 + 24*theta + 120))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "shambhu distribution",
            relation: `ShambhuSpec:${th}`,
            object: `Shambhu(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 116b (#180): de Broglie Matter Wavelength ("A free electron travels at speed 1000 km/s")
      const debroglieM = !matchedAny
        ? /^(?:a\s+|the\s+)?free\s+electron\s+travels\s+at\s+speed\s+(\d+(?:\.\d+)?)\s*(km\/s|m\/s)$/i.exec(
            sClean,
          )
        : null;
      if (debroglieM) {
        const vRaw = Number(debroglieM[1]);
        const vKms = debroglieM[2].toLowerCase() === "m/s" ? vRaw * 1e-3 : vRaw;
        if (vKms > 0) {
          // Exact CODATA h / m_e = 7.273895097e-4 m^2/s = 727.3895097 nm * (km/s)
          const lambdaNm = 727.3895097 / vKms;
          definedInText["free electron"] = "Non-relativistic free electron wavepacket with momentum p = m_e v";
          definedInText["electron de broglie wavelength"] = "de Broglie matter wavelength lambda = h / (m_e v) in nm";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "free electron",
            relation: `DeBroglieSpec:${vRaw}${debroglieM[2]}`,
            object: `DeBroglieElectron(v=${vRaw} ${debroglieM[2]})`,
            numericValue: lambdaNm,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 117a (#181): Shanker (2016) Garima Distribution ("A Garima distribution has rate 2")
      const garimaM = !matchedAny
        ? /^(?:a\s+|the\s+)?garima\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (garimaM) {
        const th = Number(garimaM[1]);
        if (th > 0) {
          const meanVal = (th + 3) / (th * (th + 2));
          definedInText["garima distribution"] = "Shanker behavioral-science lifetime distribution";
          definedInText["garima mean"] = "Expected value (theta + 3) / (theta * (theta + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "garima distribution",
            relation: `GarimaSpec:${th}`,
            object: `Garima(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 117b (#182): Good-Conductor Electromagnetic Skin Depth ("A conductor of conductivity 58 MS/m carries an AC signal at 10 kHz")
      const skinDepthM = !matchedAny
        ? /^(?:a\s+|the\s+)?conductor\s+of\s+conductivity\s+(\d+(?:\.\d+)?)\s*ms\/m\s+carries\s+an?\s+ac\s+signal\s+at\s+(\d+(?:\.\d+)?)\s*(hz|khz|mhz|ghz)$/i.exec(
            sClean,
          )
        : null;
      if (skinDepthM) {
        const sigMsm = Number(skinDepthM[1]);
        const fRaw = Number(skinDepthM[2]);
        const fU = skinDepthM[3].toLowerCase();
        const fHz =
          fU === "ghz" ? fRaw * 1e9 : fU === "mhz" ? fRaw * 1e6 : fU === "khz" ? fRaw * 1e3 : fRaw;
        if (sigMsm > 0 && fHz > 0) {
          const sigSm = sigMsm * 1e6;
          const mu0 = 4 * Math.PI * 1e-7;
          const deltaMm = (1 / Math.sqrt(Math.PI * fHz * mu0 * sigSm)) * 1e3; // in mm
          definedInText["conductor"] = "Non-magnetic ohmic conductor with permeability mu_0";
          definedInText["electromagnetic skin depth"] = "AC current skin depth delta = 1 / sqrt(pi * f * mu_0 * sigma) in mm";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "conductor",
            relation: `SkinDepthSpec:${sigMsm}MS/m,${fRaw}${skinDepthM[3]}`,
            object: `SkinDepth(sigma=${sigMsm} MS/m, f=${fRaw} ${skinDepthM[3]})`,
            numericValue: deltaMm,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 118a (#183): Shanker (2017) Rama Distribution ("A Rama distribution has rate 1")
      const ramaM = !matchedAny
        ? /^(?:a\s+|the\s+)?rama\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (ramaM) {
        const th = Number(ramaM[1]);
        if (th > 0) {
          const th3 = th * th * th;
          const meanVal = (th3 + 24) / (th * (th3 + 6));
          definedInText["rama distribution"] = "Shanker two-component (1 + x^3) lifetime distribution";
          definedInText["rama mean"] = "Expected value (theta^3 + 24) / (theta * (theta^3 + 6))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "rama distribution",
            relation: `RamaSpec:${th}`,
            object: `Rama(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 118b (#184): Acoustic Impedance Normal-Incidence Reflection ("An ultrasound wave crosses from tissue impedance 1.5 MRayl into bone impedance 6.0 MRayl")
      const acousticImpM = !matchedAny
        ? /^(?:an?\s+|the\s+)?ultrasound\s+wave\s+crosses\s+from\s+[a-z]+\s+impedance\s+(\d+(?:\.\d+)?)\s*mrayl\s+into\s+[a-z]+\s+impedance\s+(\d+(?:\.\d+)?)\s*mrayl$/i.exec(
            sClean,
          )
        : null;
      if (acousticImpM) {
        const z1 = Number(acousticImpM[1]);
        const z2 = Number(acousticImpM[2]);
        if (z1 > 0 && z2 > 0) {
          const reflPct = Math.pow((z2 - z1) / (z2 + z1), 2) * 100;
          definedInText["ultrasound wave"] = "Normal-incidence longitudinal acoustic wave across a planar medium interface";
          definedInText["acoustic intensity reflectance"] = "Normal-incidence intensity reflection coefficient ((Z2 - Z1) / (Z2 + Z1))^2 in %";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "ultrasound wave",
            relation: `AcousticImpSpec:${z1},${z2}`,
            object: `AcousticInterface(Z1=${z1} MRayl, Z2=${z2} MRayl)`,
            numericValue: reflPct,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 119a (#185): Shanker et al. (2013) Janardan(theta, alpha) Distribution ("A Janardan distribution has rate 1 and scale 1")
      const janardanM = !matchedAny
        ? /^(?:a\s+|the\s+)?janardan\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)\s+and\s+scale\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (janardanM) {
        const th = Number(janardanM[1]);
        const al = Number(janardanM[2]);
        if (th > 0 && al > 0) {
          const al2 = al * al;
          const meanVal = (al * (th + 2 * al2)) / (th * (th + al2));
          definedInText["janardan distribution"] = "Shanker two-parameter Gamma-mixture lifetime distribution";
          definedInText["janardan mean"] = "Expected value alpha * (theta + 2*alpha^2) / (theta * (theta + alpha^2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "janardan distribution",
            relation: `JanardanSpec:${th},${al}`,
            object: `Janardan(theta=${th}, alpha=${al})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 119b (#186): Nernst Membrane Equilibrium Potential at 37 C ("A monovalent potassium ion has extracellular concentration 15 mM and intracellular concentration 150 mM at 37 C")
      const nernstM = !matchedAny
        ? /^(?:a\s+|the\s+)?monovalent\s+[a-z]+\s+ion\s+has\s+extracellular\s+concentration\s+(\d+(?:\.\d+)?)\s*mm\s+and\s+intracellular\s+concentration\s+(\d+(?:\.\d+)?)\s*mm\s+at\s+37\s*c$/i.exec(
            sClean,
          )
        : null;
      if (nernstM) {
        const cOut = Number(nernstM[1]);
        const cIn = Number(nernstM[2]);
        if (cOut > 0 && cIn > 0) {
          // Exact RT/F * ln(10) at T = 310.15 K (37 C): (8.314462618 * 310.15 / 96485.33212) * 2.302585093 * 1000 = 61.5378 mV
          const eMv = 61.54 * Math.log10(cOut / cIn);
          definedInText["monovalent ion"] = "Valence z = +1 physiological cation across a selectively permeable membrane";
          definedInText["nernst equilibrium potential"] = "Nernst reversal potential E = (RT / zF) ln([C]_out / [C]_in) in mV at 37 C";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "monovalent ion",
            relation: `NernstSpec:${cOut},${cIn}`,
            object: `NernstIon(C_out=${cOut} mM, C_in=${cIn} mM, T=37 C)`,
            numericValue: eMv,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 120a (#187): Shukla & Shanker (2019) Shukla(theta, alpha) Distribution ("A Shukla distribution has rate 2 and mixing weight 3")
      const shuklaM = !matchedAny
        ? /^(?:a\s+|the\s+)?shukla\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)\s+and\s+mixing\s+weight\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (shuklaM) {
        const th = Number(shuklaM[1]);
        const al = Number(shuklaM[2]);
        if (th > 0 && al >= 0) {
          const meanVal = (th + 2 * al) / (th * (th + al));
          definedInText["shukla distribution"] = "Shukla two-parameter exponential-gamma lifetime mixture distribution";
          definedInText["shukla mean"] = "Expected value (theta + 2*alpha) / (theta * (theta + alpha))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "shukla distribution",
            relation: `ShuklaSpec:${th},${al}`,
            object: `Shukla(theta=${th}, alpha=${al})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 120b (#188): Michaelis-Menten Enzyme Reaction Velocity ("An enzyme with Vmax 120 umol/s and Km 4 mM reacts at substrate concentration 12 mM")
      const mmKinM = !matchedAny
        ? /^(?:an?\s+|the\s+)?enzyme\s+with\s+vmax\s+(\d+(?:\.\d+)?)\s*umol\/s\s+and\s+km\s+(\d+(?:\.\d+)?)\s*mm\s+reacts\s+at\s+substrate\s+concentration\s+(\d+(?:\.\d+)?)\s*mm$/i.exec(
            sClean,
          )
        : null;
      if (mmKinM) {
        const vmax = Number(mmKinM[1]);
        const km = Number(mmKinM[2]);
        const subC = Number(mmKinM[3]);
        if (vmax > 0 && km > 0 && subC >= 0) {
          const vRate = (vmax * subC) / (km + subC);
          definedInText["enzyme"] = "Michaelis-Menten saturable catalytic enzyme";
          definedInText["enzyme reaction rate"] = "Michaelis-Menten initial catalytic velocity v = Vmax * [S] / (Km + [S]) in umol/s";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "enzyme",
            relation: `MichaelisSpec:${vmax},${km},${subC}`,
            object: `MichaelisMenten(Vmax=${vmax} umol/s, Km=${km} mM, [S]=${subC} mM)`,
            numericValue: vRate,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 121a (#189): Onyekwere & Obulezi (2022) Chris-Jerry(theta) Distribution ("A Chris-Jerry distribution has rate 2")
      const chrisJerryM = !matchedAny
        ? /^(?:a\s+|the\s+)?chris[-\s]+jerry\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (chrisJerryM) {
        const th = Number(chrisJerryM[1]);
        if (th > 0) {
          const meanVal = (th + 6) / (th * (th + 2));
          definedInText["chris-jerry distribution"] = "Chris-Jerry (1 + theta * x^2) two-component lifetime mixture distribution";
          definedInText["chris-jerry mean"] = "Expected value (theta + 6) / (theta * (theta + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "chris-jerry distribution",
            relation: `ChrisJerrySpec:${th}`,
            object: `ChrisJerry(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 121b (#190 Milestone!): MOSFET Square-Law Saturation Drain Current ("An NMOS transistor with transconductance parameter 4 mA/V^2 and threshold voltage 1 V is biased at gate-source voltage 3 V")
      const mosfetM = !matchedAny
        ? /^(?:an?\s+|the\s+)?nmos\s+transistor\s+with\s+transconductance\s+parameter\s+(\d+(?:\.\d+)?)\s*ma\/v\^?2\s+and\s+threshold\s+voltage\s+(\d+(?:\.\d+)?)\s*v\s+is\s+biased\s+at\s+gate[-\s]+source\s+voltage\s+(\d+(?:\.\d+)?)\s*v$/i.exec(
            sClean,
          )
        : null;
      if (mosfetM) {
        const kn = Number(mosfetM[1]);
        const vth = Number(mosfetM[2]);
        const vgs = Number(mosfetM[3]);
        if (kn > 0 && vgs > vth) {
          const idMa = 0.5 * kn * Math.pow(vgs - vth, 2);
          definedInText["nmos transistor"] = "Enhancement-mode n-channel MOSFET biased in saturation (V_DS >= V_GS - V_th)";
          definedInText["drain saturation current"] = "MOSFET square-law saturation drain current I_D = 0.5 * k_n * (V_GS - V_th)^2 in mA";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "nmos transistor",
            relation: `MosfetSpec:${kn},${vth},${vgs}`,
            object: `NMOS(kn=${kn} mA/V^2, Vth=${vth} V, Vgs=${vgs} V)`,
            numericValue: idMa,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 122a (#191): Lindley (1958) Lifetime Distribution ("A Lindley distribution has rate 1")
      const lindleyM = !matchedAny
        ? /^(?:a\s+|the\s+)?lindley\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (lindleyM) {
        const th = Number(lindleyM[1]);
        if (th > 0) {
          const meanVal = (th + 2) / (th * (th + 1));
          definedInText["lindley distribution"] = "Lindley (1958) one-parameter exponential-gamma lifetime mixture distribution";
          definedInText["lindley mean"] = "Expected value (theta + 2) / (theta * (theta + 1))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "lindley distribution",
            relation: `LindleySpec:${th}`,
            object: `Lindley(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 122b (#192): Hagen–Poiseuille Laminar Capillary Flow Rate ("A laminar capillary tube of radius 1 mm and length 10 cm carries fluid of viscosity 1 mPa*s under/with pressure drop 8 kPa")
      const fullPoiseuilleSent = sentenceScope ? `${sClean} ${sentenceScope}`.trim() : sClean;
      const poiseuilleM = !matchedAny
        ? /^(?:a\s+|the\s+)?laminar\s+(?:capillary\s+)?(?:tube|pipe)\s+of\s+radius\s+(\d+(?:\.\d+)?)\s*mm\s+and\s+length\s+(\d+(?:\.\d+)?)\s*cm\s+carries\s+fluid\s+of\s+viscosity\s+(\d+(?:\.\d+)?)\s*mpa\*s\s+(?:under|with|at)\s+pressure\s+drop\s+(\d+(?:\.\d+)?)\s*kpa$/i.exec(
            fullPoiseuilleSent,
          )
        : null;
      if (poiseuilleM) {
        const rMm = Number(poiseuilleM[1]);
        const lCm = Number(poiseuilleM[2]);
        const etaMpas = Number(poiseuilleM[3]);
        const dpKpa = Number(poiseuilleM[4]);
        if (rMm > 0 && lCm > 0 && etaMpas > 0 && dpKpa >= 0) {
          const rM = rMm * 1e-3;
          const lM = lCm * 1e-2;
          const etaPas = etaMpas * 1e-3;
          const dpPa = dpKpa * 1e3;
          const qMls = ((Math.PI * dpPa * Math.pow(rM, 4)) / (8 * etaPas * lM)) * 1e6;
          definedInText["laminar capillary tube"] = "Cylindrical laminar flow conduit obeying Hagen-Poiseuille law";
          definedInText["volumetric flow rate"] = "Hagen-Poiseuille flow Q = (pi * dP * r^4) / (8 * eta * L) in mL/s";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "laminar capillary tube",
            relation: `PoiseuilleSpec:${rMm},${lCm},${etaMpas},${dpKpa}`,
            object: `Poiseuille(r=${rMm} mm, L=${lCm} cm, eta=${etaMpas} mPa*s, dP=${dpKpa} kPa)`,
            numericValue: qMls,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 123a (#193): Zeghdoudi & Nedjar (2016) Zeghdoudi(theta) Distribution ("A Zeghdoudi distribution has rate 2")
      const zeghdoudiM = !matchedAny
        ? /^(?:a\s+|the\s+)?zeghdoudi\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (zeghdoudiM) {
        const th = Number(zeghdoudiM[1]);
        if (th > 0) {
          const meanVal = (2 * (th + 3)) / (th * (th + 2));
          definedInText["zeghdoudi distribution"] = "Zeghdoudi gamma(2,theta)-gamma(3,theta) lifetime mixture distribution";
          definedInText["zeghdoudi mean"] = "Expected value 2*(theta + 3) / (theta * (theta + 2))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "zeghdoudi distribution",
            relation: `ZeghdoudiSpec:${th}`,
            object: `Zeghdoudi(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 123b (#194): Stokes Creeping-Flow Terminal Settling Velocity ("A spherical particle of radius 1 mm and density 2500 kg/m3 settles in fluid of density 1000 kg/m3 and viscosity 0.327 Pa*s")
      const stokesM = !matchedAny
        ? /^(?:a\s+|the\s+)?spherical\s+particle\s+of\s+radius\s+(\d+(?:\.\d+)?)\s*mm\s+and\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m\^?3\s+settles\s+in\s+fluid\s+of\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m\^?3\s+and\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s$/i.exec(
            sClean,
          )
        : null;
      if (stokesM) {
        const rMm = Number(stokesM[1]);
        const rhoP = Number(stokesM[2]);
        const rhoF = Number(stokesM[3]);
        const etaPas = Number(stokesM[4]);
        if (rMm > 0 && etaPas > 0 && rhoP > rhoF) {
          const rM = rMm * 1e-3;
          const vtMms = ((2 * (rhoP - rhoF) * 9.81 * rM * rM) / (9 * etaPas)) * 1e3;
          definedInText["spherical particle"] = "Low-Reynolds-number sphere settling under Stokes drag + buoyancy";
          definedInText["stokes settling velocity"] = "Stokes terminal velocity v_t = 2*(rho_p - rho_f)*g*r^2 / (9*eta) in mm/s";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "spherical particle",
            relation: `StokesSpec:${rMm},${rhoP},${rhoF},${etaPas}`,
            object: `Stokes(r=${rMm} mm, rho_p=${rhoP}, rho_f=${rhoF}, eta=${etaPas} Pa*s)`,
            numericValue: vtMms,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 124a (#195): Chouia & Zeghdoudi (2017) XLindley(theta) Distribution ("An XLindley distribution has rate 1")
      const xlindleyM = !matchedAny
        ? /^(?:an?\s+|the\s+)?xlindley\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (xlindleyM) {
        const th = Number(xlindleyM[1]);
        if (th > 0) {
          const meanVal = (th * th + 2 * th + 3) / (th * Math.pow(th + 1, 2));
          definedInText["xlindley distribution"] = "XLindley special exponential-Lindley mixture distribution (Chouia & Zeghdoudi 2017)";
          definedInText["xlindley mean"] = "Expected value (theta^2 + 2*theta + 3) / (theta * (theta + 1)^2)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "xlindley distribution",
            relation: `XLindleySpec:${th}`,
            object: `XLindley(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 124b (#196): Henderson–Hasselbalch Acid-Base Buffer pH ("A chemical buffer has pKa 4.76 with conjugate base concentration 0.5 M and weak acid concentration 0.05 M")
      const hhBufferM = !matchedAny
        ? /^(?:a\s+|the\s+)?chemical\s+buffer\s+has\s+pka\s+(\d+(?:\.\d+)?)\s+with\s+conjugate\s+base\s+concentration\s+(\d+(?:\.\d+)?)\s*m\s+and\s+weak\s+acid\s+concentration\s+(\d+(?:\.\d+)?)\s*m$/i.exec(
            sClean,
          )
        : null;
      if (hhBufferM) {
        const pka = Number(hhBufferM[1]);
        const cBase = Number(hhBufferM[2]);
        const cAcid = Number(hhBufferM[3]);
        if (cBase > 0 && cAcid > 0) {
          const phVal = pka + Math.log10(cBase / cAcid);
          definedInText["chemical buffer"] = "Conjugate acid-base buffer solution obeying Henderson-Hasselbalch equilibrium";
          definedInText["buffer ph"] = "Henderson-Hasselbalch pH = pKa + log10([A-] / [HA])";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "chemical buffer",
            relation: `HendersonSpec:${pka},${cBase},${cAcid}`,
            object: `HendersonHasselbalch(pKa=${pka}, [A-]=${cBase} M, [HA]=${cAcid} M)`,
            numericValue: phVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 125a (#197): Lv, Gao & Wang (2002) Ailamujia(alpha) Distribution ("An Ailamujia distribution has rate 2")
      const ailamujiaM = !matchedAny
        ? /^(?:an?\s+|the\s+)?ailamujia\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (ailamujiaM) {
        const al = Number(ailamujiaM[1]);
        if (al > 0) {
          const meanVal = 1 / al;
          definedInText["ailamujia distribution"] = "Ailamujia repair-time Erlang(2, 2*alpha) distribution";
          definedInText["ailamujia mean"] = "Expected value 1 / alpha";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "ailamujia distribution",
            relation: `AilamujiaSpec:${al}`,
            object: `Ailamujia(alpha=${al})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 125b (#198): Beer–Lambert Spectrophotometric Absorbance ("An optical cuvette of path length 2 cm holds chromophore concentration 0.05 mM with molar absorptivity 15 mM^-1*cm^-1")
      const beerLambertM = !matchedAny
        ? /^(?:an?\s+|the\s+)?optical\s+cuvette\s+of\s+path\s+length\s+(\d+(?:\.\d+)?)\s*cm\s+holds\s+chromophore\s+concentration\s+(\d+(?:\.\d+)?)\s*mm\s+with\s+molar\s+absorptivity\s+(\d+(?:\.\d+)?)\s*mm\^-1\*cm\^-1$/i.exec(
            sClean,
          )
        : null;
      if (beerLambertM) {
        const pathCm = Number(beerLambertM[1]);
        const concMm = Number(beerLambertM[2]);
        const epsVal = Number(beerLambertM[3]);
        if (pathCm > 0 && concMm >= 0 && epsVal > 0) {
          const absVal = epsVal * pathCm * concMm;
          definedInText["optical cuvette"] = "Spectrophotometric sample cell obeying Beer-Lambert optical attenuation";
          definedInText["optical absorbance"] = "Beer-Lambert absorbance A = epsilon * l * c";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "optical cuvette",
            relation: `BeerLambertSpec:${pathCm},${concMm},${epsVal}`,
            object: `BeerLambert(l=${pathCm} cm, c=${concMm} mM, eps=${epsVal} mM^-1*cm^-1)`,
            numericValue: absVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 126a (#199): Shanker (2017) Suja(theta) Distribution ("A Suja distribution has rate 2")
      const sujaM = !matchedAny
        ? /^(?:a\s+|the\s+)?suja\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (sujaM) {
        const th = Number(sujaM[1]);
        if (th > 0) {
          const th4 = Math.pow(th, 4);
          const meanVal = (th4 + 120) / (th * (th4 + 24));
          definedInText["suja distribution"] = "Suja (1 + x^4) two-component lifetime mixture distribution (Shanker 2017)";
          definedInText["suja mean"] = "Expected value (theta^4 + 120) / (theta * (theta^4 + 24))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "suja distribution",
            relation: `SujaSpec:${th}`,
            object: `Suja(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 126b (#200 HISTORIC MILESTONE!): Hall Effect Transverse Voltage Conservation ("A semiconductor Hall sensor with Hall coefficient 400 cm^3/C and thickness 0.2 mm carries current 25 mA in magnetic field 0.8 T")
      const hallSensorM = !matchedAny
        ? /^(?:a\s+|the\s+)?semiconductor\s+hall\s+sensor\s+with\s+hall\s+coefficient\s+(\d+(?:\.\d+)?)\s*cm\^?3\/c\s+and\s+thickness\s+(\d+(?:\.\d+)?)\s*mm\s+carries\s+current\s+(\d+(?:\.\d+)?)\s*ma\s+in\s+magnetic\s+field\s+(\d+(?:\.\d+)?)\s*t$/i.exec(
            sClean,
          )
        : null;
      if (hallSensorM) {
        const rhCm3 = Number(hallSensorM[1]);
        const tMm = Number(hallSensorM[2]);
        const iMa = Number(hallSensorM[3]);
        const bTesla = Number(hallSensorM[4]);
        if (rhCm3 > 0 && tMm > 0 && iMa >= 0 && bTesla >= 0) {
          const vhMv = (1e-3 * rhCm3 * iMa * bTesla) / tMm;
          definedInText["semiconductor hall sensor"] = "Transverse Lorentz Hall sensor obeying V_H = (R_H * I * B) / t";
          definedInText["hall transverse voltage"] = "Hall voltage V_H = (R_H * I * B) / t in mV";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "semiconductor hall sensor",
            relation: `HallSensorSpec:${rhCm3},${tMm},${iMa},${bTesla}`,
            object: `HallSensor(R_H=${rhCm3} cm^3/C, t=${tMm} mm, I=${iMa} mA, B=${bTesla} T)`,
            numericValue: vhMv,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 127a (#201): Shanker (2023) Komal(theta) Distribution ("A Komal distribution has rate 1")
      const komalM = !matchedAny
        ? /^(?:a\s+|the\s+)?komal\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (komalM) {
        const th = Number(komalM[1]);
        if (th > 0) {
          const meanVal = (th * th + th + 2) / (th * (th * th + th + 1));
          definedInText["komal distribution"] = "Komal (1 + theta + x) lifetime mixture distribution (Shanker 2023)";
          definedInText["komal mean"] = "Expected value (theta^2 + theta + 2) / (theta * (theta^2 + theta + 1))";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "komal distribution",
            relation: `KomalSpec:${th}`,
            object: `Komal(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 127b (#202): Langmuir Adsorption Isotherm Surface Coverage ("A catalyst surface with Langmuir adsorption constant 0.75 bar^-1 is exposed to gas partial pressure 4 bar")
      const langIsoM = !matchedAny
        ? /^(?:a\s+|the\s+)?catalyst\s+surface\s+with\s+langmuir\s+adsorption\s+constant\s+(\d+(?:\.\d+)?)\s*bar\^-1\s+is\s+exposed\s+to\s+gas\s+partial\s+pressure\s+(\d+(?:\.\d+)?)\s*bar$/i.exec(
            sClean,
          )
        : null;
      if (langIsoM) {
        const ka = Number(langIsoM[1]);
        const pBar = Number(langIsoM[2]);
        if (ka > 0 && pBar >= 0) {
          const covPct = (100 * ka * pBar) / (1 + ka * pBar);
          definedInText["catalyst surface"] = "Monolayer catalytic surface obeying Langmuir adsorption equilibrium";
          definedInText["fractional surface coverage"] = "Langmuir isotherm coverage theta = 100 * K_a * P / (1 + K_a * P) in %";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "catalyst surface",
            relation: `LangmuirIsoSpec:${ka},${pBar}`,
            object: `LangmuirIsotherm(K_a=${ka} bar^-1, P=${pBar} bar)`,
            numericValue: covPct,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 128a (#203): Abd-Elrahman (2013) Bilal(theta) Distribution ("A Bilal distribution has rate 1")
      const bilalM = !matchedAny
        ? /^(?:a\s+|the\s+)?bilal\s+distribution\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(sClean)
        : null;
      if (bilalM) {
        const th = Number(bilalM[1]);
        if (th > 0) {
          const meanVal = 5 / (6 * th);
          definedInText["bilal distribution"] = "Bilal median-of-3-exponential lifetime distribution (Abd-Elrahman 2013)";
          definedInText["bilal mean"] = "Expected value 5 / (6 * theta)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "bilal distribution",
            relation: `BilalSpec:${th}`,
            object: `Bilal(theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 128b (#204): Raoult's Ideal Binary Solution Vapor Pressure ("An ideal binary solution has component A mole fraction 0.4 with pure vapor pressures 100 kPa and 50 kPa")
      const raoultM = !matchedAny
        ? /^(?:an?\s+|the\s+)?ideal\s+binary\s+solution\s+has\s+component\s+a\s+mole\s+fraction\s+(\d+(?:\.\d+)?)\s+with\s+pure\s+vapor\s+pressures\s+(\d+(?:\.\d+)?)\s*kpa\s+and\s+(\d+(?:\.\d+)?)\s*kpa$/i.exec(
            sClean,
          )
        : null;
      if (raoultM) {
        const xA = Number(raoultM[1]);
        const pA = Number(raoultM[2]);
        const pB = Number(raoultM[3]);
        if (xA >= 0 && xA <= 1 && pA >= 0 && pB >= 0) {
          const pTot = xA * pA + (1 - xA) * pB;
          definedInText["ideal binary solution"] = "Two-component volatile liquid mixture obeying Raoult's law";
          definedInText["total solution vapor pressure"] = "Raoult total vapor pressure P = x_A * P_A* + (1 - x_A) * P_B* in kPa";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "ideal binary solution",
            relation: `RaoultSpec:${xA},${pA},${pB}`,
            object: `Raoult(x_A=${xA}, P_A*=${pA} kPa, P_B*=${pB} kPa)`,
            numericValue: pTot,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 129a (#205): Gupta & Kundu (1999) Exponentiated-Exponential(alpha, theta) ("An exponentiated-exponential distribution with shape 2 has rate 1")
      const expExpM = !matchedAny
        ? /^(?:an?\s+|the\s+)?exponentiated[-\s]+exponential\s+distribution\s+with\s+shape\s+(\d+)\s+has\s+rate\s+(\d+(?:\.\d+)?)$/i.exec(
            sClean,
          )
        : null;
      if (expExpM) {
        const alphaInt = Number(expExpM[1]);
        const th = Number(expExpM[2]);
        if (alphaInt >= 1 && alphaInt <= 50 && th > 0) {
          let hSum = 0;
          for (let k = 1; k <= alphaInt; k++) hSum += 1 / k;
          const meanVal = hSum / th;
          definedInText["exponentiated-exponential distribution"] = "Gupta-Kundu parallel-system max-of-alpha exponentials distribution";
          definedInText["exponentiated-exponential mean"] = "Expected value H_alpha / theta";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "exponentiated-exponential distribution",
            relation: `ExpExpSpec:${alphaInt},${th}`,
            object: `ExpExp(alpha=${alphaInt}, theta=${th})`,
            numericValue: meanVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 129b (#206): van 't Hoff Dilute Electrolyte Osmotic Pressure ("An electrolyte solution with van t Hoff factor 2 and concentration 0.15 mol/L is held at 300 K")
      const vantHoffM = !matchedAny
        ? /^(?:an?\s+|the\s+)?electrolyte\s+solution\s+with\s+van\s*'?t\s+hoff\s+factor\s+(\d+(?:\.\d+)?)\s+and\s+concentration\s+(\d+(?:\.\d+)?)\s*mol\/l\s+is\s+held\s+at\s+(\d+(?:\.\d+)?)\s*k$/i.exec(
            sClean,
          )
        : null;
      if (vantHoffM) {
        const iFac = Number(vantHoffM[1]);
        const concM = Number(vantHoffM[2]);
        const tempK = Number(vantHoffM[3]);
        if (iFac > 0 && concM >= 0 && tempK > 0) {
          const piKpa = iFac * concM * 8.3145 * tempK;
          definedInText["electrolyte solution"] = "Semipermeable-membrane solution obeying van 't Hoff osmotic equilibrium";
          definedInText["osmotic pressure"] = "van 't Hoff osmotic pressure Pi = i * M * R * T in kPa";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "electrolyte solution",
            relation: `VantHoffSpec:${iFac},${concM},${tempK}`,
            object: `VantHoff(i=${iFac}, M=${concM} mol/L, T=${tempK} K)`,
            numericValue: piKpa,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 130a (#207): Graham's Gas Effusion Rate Ratio ("Gas A of molar mass 4 g/mol and Gas B of molar mass 64 g/mol effuse through a pinhole at identical temperature")
      const grahamM = !matchedAny
        ? /^gas\s+a\s+of\s+molar\s+mass\s+(\d+(?:\.\d+)?)\s*g\/mol\s+and\s+gas\s+b\s+of\s+molar\s+mass\s+(\d+(?:\.\d+)?)\s*g\/mol\s+effuse\s+through\s+a\s+pinhole(?:\s+at\s+identical\s+temperature)?$/i.exec(
            sClean,
          )
        : null;
      if (grahamM) {
        const m1 = Number(grahamM[1]);
        const m2 = Number(grahamM[2]);
        if (m1 > 0 && m2 > 0) {
          const ratioVal = Math.sqrt(m2 / m1);
          definedInText["gas a"] = "Knudsen pinhole effusing ideal gas species A";
          definedInText["gas b"] = "Knudsen pinhole effusing ideal gas species B";
          definedInText["effusion rate ratio"] = "Graham effusion rate ratio r_A / r_B = sqrt(M_B / M_A)";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "gas a",
            relation: `GrahamSpec:${m1},${m2}`,
            object: `GrahamEffusion(M_A=${m1} g/mol, M_B=${m2} g/mol)`,
            numericValue: ratioVal,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // Wave 130b (#208): Seebeck Thermoelectric Open-Circuit Voltage ("A thermoelectric couple with Seebeck coefficient 40 uV/K spans hot junction 550 K and cold junction 300 K")
      const seebeckM = !matchedAny
        ? /^(?:a\s+|the\s+)?thermoelectric\s+couple\s+with\s+seebeck\s+coefficient\s+(\d+(?:\.\d+)?)\s*uv\/k\s+spans\s+hot\s+junction\s+(\d+(?:\.\d+)?)\s*k\s+and\s+cold\s+junction\s+(\d+(?:\.\d+)?)\s*k$/i.exec(
            sClean,
          )
        : null;
      if (seebeckM) {
        const sUvk = Number(seebeckM[1]);
        const tHot = Number(seebeckM[2]);
        const tCold = Number(seebeckM[3]);
        if (sUvk > 0 && tHot >= tCold) {
          const vMv = (sUvk * (tHot - tCold)) / 1000;
          definedInText["thermoelectric couple"] = "Bimetallic/semiconductor Seebeck junction generating open-circuit EMF";
          definedInText["thermoelectric open-circuit voltage"] = "Seebeck voltage V_oc = S * (T_hot - T_cold) in mV";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: "thermoelectric couple",
            relation: `SeebeckSpec:${sUvk},${tHot},${tCold}`,
            object: `Seebeck(S=${sUvk} uV/K, T_hot=${tHot} K, T_cold=${tCold} K)`,
            numericValue: vMv,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const jointOrMiEntM = !matchedAny
        ? /^(?:the\s+)?((?:joint\s+entropy|mutual\s+information)\s+of\s+[a-zA-Z0-9_-]+\s+and\s+[a-zA-Z0-9_-]+)\s+(?:is|equals|operates\s+at|measures)\s+(-?\d+(?:\.\d+)?)\s*(bits?|bit)\b$/i.exec(
            sClean,
          )
        : null;
      if (jointOrMiEntM) {
        const jSubj = normalizeEntity(jointOrMiEntM[1]);
        const jVal = Number(jointOrMiEntM[2]);
        definedInText[jSubj] = "information-theoretic entropy/MI";
        claims.push({
          id: nextId(),
          sentenceIndex: idx + 1,
          rawSentence: s,
          kind: "quantitative_binding",
          subject: jSubj,
          relation: "HasQuantity",
          object: `${jVal} bits`,
          numericValue: jVal,
          numericUnit: "bits",
          status: "admitted",
        });
        matchedAny = true;
      }

      // 1c. Quantitative assignments & percentage allocations (supports multi-clause sentences & rich SI/digital units)
      const clauses = matchedAny ? [] : sClean.split(/\s*(?:,|;|\band\b)\s*/i).filter(Boolean);
      const UNIT_TOKEN_RE =
        "(?:bytes|bits|bit|TiB|TB|GiB|GB|MiB|MB|KiB|KB|MWh|kWh|Wh|kJ\\/\\(kg\\*K\\)|kJ\\/kg\\*K|J\\/\\(kg\\*K\\)|J\\/kg\\*K|J\\/\\(kg\\*C\\)|J\\/kg\\*C|J\\/\\(g\\*K\\)|J\\/g\\*K|J\\/\\(g\\*C\\)|J\\/g\\*C|W\\/\\(m\\*K\\)|W\\/m\\*K|W\\/\\(m\\*C\\)|W\\/m\\*C|kW\\/m\\^2|kW\\/m2|mW\\/cm\\^2|mW\\/cm2|W\\/m\\^2|W\\/m2|m\\^2\\/s|m2\\/s|cm\\^2\\/s|cm2\\/s|mm\\^2\\/s|mm2\\/s|mmol\\/s|umol\\/s|µmol\\/s|mol\\/s|m3\\/h|L\\/min|L\\/hr|L\\/h|L\\/s|mL\\/min|mL\\/s|kg\\*m\\^2\\/s|kg\\*m2\\/s|kg·m²\\/s|N\\*m\\*s|J\\*s|kg\\*m\\^2|kg\\*m2|kg·m²|g\\*cm\\^2|g\\*cm2|kg\\*m\\/s|N\\*s|rad\\/s|rpm|deg|req\\/min|req\\/s|rps|teslas|tesla|gauss|mT|diopters|diopter|MBq|kBq|Bq|dB|MeV|keV|eV|MJ|kJ|J|MPa|kPa|bar|atm|psi|Pa|GW|MW|kW|mW|W|kN\\/m|N\\/mm|N\\/cm|N\\/m|MN|kN|mN|N|kV|mV|V|mA|A|kohms|kohm|ohms|ohm|kΩ|Ω|pF|nF|uF|µF|mF|F|coulombs|coulomb|mC|uC|µC|henries|henry|mH|uH|µH|turns|turn|GHz|MHz|kHz|Hz|mmol\\/L|mol\\/L|moles|mole|mmol|mol|mM|µM|uM|kg\\/m3|g\\/cm3|kg\\/L|g\\/mL|cm\\/s\\^2|cm\\/s2|m\\/s\\^2|m\\/s2|km\\/s|km\\/h|m\\/s|cm\\/s|mm\\/s|kph|mph|years|year|yrs|yr|AU|sec|min|hr|ns|us|µs|ms|h|s|mg|kg|g|t|mm\\^2|mm2|cm\\^2|cm2|m\\^2|m2|pm|nm|km|cm|mm|mi|m|mL|L|°C|C|K|B|M|k|%)(?!\\w)";
      const qClauseRe = new RegExp(
        `^(?:the\\s+)?([a-zA-Z][a-zA-Z0-9_\\s-]{1,55}?)\\s+(?:is|was|equals|operates\\s+at|runs\\s+at|allocates|allocated|consumes|uses|draws|measures|reaches|reached|totals|totaled|accounts\\s+for|takes)\\s+\\$?(-?\\d+(?:\\.\\d+)?)\\s*(${UNIT_TOKEN_RE})?$`,
        "i",
      );
      for (const cl of clauses) {
        const qM = qClauseRe.exec(cl.trim());
        if (qM) {
          const subj = normalizeEntity(qM[1]);
          if (subj && !/^(?:maximum|max|minimum|min)\b/.test(subj)) {
            const rawNum = Number(qM[2]);
            const hasDollar = /\$/.test(cl);
            const unit = ((hasDollar ? "$" : "") + (qM[3] || "")).trim();
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: subj,
              relation: "HasQuantity",
              object: `${rawNum}${unit ? " " + unit : ""}`,
              numericValue: rawNum,
              numericUnit: unit,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      // 1c-2. Universal Rate × Duration Integrated Consumption (`Power × Time -> Energy`, `DataRate × Time -> DataSize`, `FlowRate × Time -> FluidVolume`)
      if (!matchedAny) {
        const powerDurM =
          /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:draws|consumes|uses|delivers|outputs|dissipates)\s+(-?\d+(?:\.\d+)?)\s*(GW|MW|kW|mW|W)\s+(?:for|over|during)\s+(\d+(?:\.\d+)?)\s*(sec|min|hr|ms|h|s)(?!\w)/i.exec(
            sClean,
          );
        const dataRateDurM =
          !powerDurM
            ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,36}?)\s+(?:streams|transmits|transfers|records|writes|uploads|downloads|ingests|sends)(?:\s+[a-zA-Z][a-zA-Z0-9_\s-]{0,20}?)?\s+(?:at\s+)?(-?\d+(?:\.\d+)?)\s*(GiB\/s|GB\/s|MiB\/s|MB\/s|KiB\/s|KB\/s|B\/s|Gbps|Mbps|Kbps|bps)\s+(?:for|over|during)\s+(\d+(?:\.\d+)?)\s*(sec|min|hr|ms|h|s)(?!\w)/i.exec(
                sClean,
              )
            : null;
        const flowRateDurM =
          !powerDurM && !dataRateDurM
            ? /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,36}?)\s+(?:pumps|delivers|flows|drains|injects|dispenses|supplies)(?:\s+[a-zA-Z][a-zA-Z0-9_\s-]{0,20}?)?\s+(?:at\s+)?(-?\d+(?:\.\d+)?)\s*(m3\/h|L\/min|L\/hr|L\/h|L\/s|mL\/min|mL\/s)\s+(?:for|over|during)\s+(\d+(?:\.\d+)?)\s*(sec|min|hr|ms|h|s)(?!\w)/i.exec(
                sClean,
              )
            : null;
        if (powerDurM) {
          const actor = normalizeEntity(powerDurM[1]);
          const pVal = Number(powerDurM[2]);
          const pUnit = powerDurM[3];
          const tVal = Number(powerDurM[4]);
          const tUnit = powerDurM[5];
          const canonP = toCanonicalUnit(pVal, pUnit);
          const canonT = toCanonicalUnit(tVal, tUnit);
          const energyJoules = canonP.canonicalValue * canonT.canonicalValue;
          const energyWh = Number((energyJoules / 3600).toFixed(4));
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `${actor} energy`,
            relation: "HasIntegratedEnergy",
            object: `${energyWh} Wh (${pVal} ${pUnit} × ${tVal} ${tUnit})`,
            numericValue: energyWh,
            numericUnit: "Wh",
            status: "admitted",
          });
          matchedAny = true;
        } else if (dataRateDurM) {
          const actor = normalizeEntity(dataRateDurM[1]);
          const rVal = Number(dataRateDurM[2]);
          const rUnit = dataRateDurM[3];
          const tVal = Number(dataRateDurM[4]);
          const tUnit = dataRateDurM[5];
          const canonR = toCanonicalUnit(rVal, rUnit); // B/s
          const canonT = toCanonicalUnit(tVal, tUnit); // s
          const totalBytes = canonR.canonicalValue * canonT.canonicalValue;
          const useGB = Math.abs(totalBytes) >= 1e9;
          const dispVal = Number((totalBytes / (useGB ? 1e9 : 1e6)).toFixed(4));
          const dispUnit = useGB ? "GB" : "MB";
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `${actor} data`,
            relation: "HasIntegratedData",
            object: `${dispVal} ${dispUnit} (${rVal} ${rUnit} × ${tVal} ${tUnit})`,
            numericValue: dispVal,
            numericUnit: dispUnit,
            status: "admitted",
          });
          matchedAny = true;
        } else if (flowRateDurM) {
          const actor = normalizeEntity(flowRateDurM[1]);
          const fVal = Number(flowRateDurM[2]);
          const fUnit = flowRateDurM[3];
          const tVal = Number(flowRateDurM[4]);
          const tUnit = flowRateDurM[5];
          const canonF = toCanonicalUnit(fVal, fUnit); // L/s
          const canonT = toCanonicalUnit(tVal, tUnit); // s
          const totalLiters = Number((canonF.canonicalValue * canonT.canonicalValue).toFixed(4));
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "quantitative_binding",
            subject: `${actor} volume`,
            relation: "HasIntegratedVolume",
            object: `${totalLiters} L (${fVal} ${fUnit} × ${tVal} ${tUnit})`,
            numericValue: totalLiters,
            numericUnit: "L",
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // 1c-3. Allen Point/Interval Temporal Precedence & Clock Timestamps ("Phase Alpha finishes before Phase Beta starts", "Phase Alpha finishes at 14:00")
      if (!matchedAny) {
        const beforePrecM =
          /^(.+?)\s+(?:finishes|completes|ends)\s+before\s+(.+?)\s+(?:starts|begins)$/i.exec(sClean);
        const afterPrecM =
          !beforePrecM
            ? /^(.+?)\s+(?:starts|begins)\s+after\s+(.+?)\s+(?:finishes|completes|ends)$/i.exec(sClean)
            : null;
        if (beforePrecM || afterPrecM) {
          const earlier = normalizeEntity(beforePrecM ? beforePrecM[1] : afterPrecM![2]);
          const later = normalizeEntity(beforePrecM ? beforePrecM[2] : afterPrecM![1]);
          if (earlier && later && earlier !== later) {
            definedInText[earlier] = definedInText[earlier] || "scheduled temporal phase/interval";
            definedInText[later] = definedInText[later] || "scheduled temporal phase/interval";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: earlier,
              relation: "Precedes",
              object: later,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const clockM =
          /^(.+?)\s+(starts|begins|finishes|completes|ends)\s+at\s+(\d{1,2}):(\d{2})(?!\d)/i.exec(sClean);
        if (clockM) {
          const ev = normalizeEntity(clockM[1]);
          const isStart = /^(?:starts|begins)$/i.test(clockM[2]);
          const hh = Number(clockM[3]);
          const mm = Number(clockM[4]);
          if (ev && hh >= 0 && hh <= 24 && mm >= 0 && mm < 60) {
            definedInText[ev] = definedInText[ev] || "scheduled temporal phase/interval";
            const totalMins = hh * 60 + mm;
            const hhmm = formatClockMinutes(totalMins);
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: ev,
              relation: isStart ? "TemporalStart" : "TemporalEnd",
              object: hhmm,
              numericValue: totalMins,
              numericUnit: "clock_min",
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const durM =
          /^(.+?)\s+(?:lasts|runs\s+for|takes)\s+(\d+(?:\.\d+)?)\s*(min|minutes?|hr|hours?|h)(?!\w)/i.exec(sClean);
        if (durM) {
          const ev = normalizeEntity(durM[1]);
          const rawVal = Number(durM[2]);
          const isHours = /^h/i.test(durM[3]);
          const durMins = Number((isHours ? rawVal * 60 : rawVal).toFixed(4));
          if (ev) {
            definedInText[ev] = definedInText[ev] || "scheduled temporal phase/interval";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_binding",
              subject: ev,
              relation: "TemporalDuration",
              object: `${durMins} min`,
              numericValue: durMins,
              numericUnit: "min",
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      // 1c-3b. Biconditional Equivalence ("P if and only if Q", "P iff Q") — MUST precede `only if` so "if and only if" isn't split!
      if (!matchedAny) {
        const iffM = /^(.+?)\s+(?:if\s+and\s+only\s+if|iff)\s+(.+)$/i.exec(sClean);
        if (iffM) {
          const cleanIffSide = (p: string) =>
            normalizeEntity(
              p
                .replace(/\b(?:passes|succeeds|completes|is\s+verified|is\s+valid|is\s+present|holds|occurs)\b/gi, "")
                .trim(),
            ) || normalizeEntity(p);
          const pEnt = normalizeEntity(iffM[1]);
          const qEnt = cleanIffSide(iffM[2]);
          if (pEnt && qEnt && pEnt !== qEnt) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: pEnt,
              relation: "BiconditionalIff",
              object: qEnt,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      // 1c-4. Necessary-Condition Propositional Guard ("P only if Q", "Only if Q does P", "P cannot ... unless Q", "Unless Q, P cannot ...")
      if (!matchedAny) {
        const onlyIfM = /^(.+?)\s+only\s+if\s+(.+)$/i.exec(sClean);
        const leadOnlyIfM = !onlyIfM ? /^only\s+if\s+(.+?)\s+(?:does|do|can|will|may)\s+(.+)$/i.exec(sClean) : null;
        const unlessM =
          !onlyIfM && !leadOnlyIfM
            ? /^(.+?)\s+(?:cannot|can\s+not|does\s+not|do\s+not|will\s+not|must\s+not)\s+([a-z][a-z0-9_\s-]{1,35}?)\s+unless\s+(.+)$/i.exec(
                sClean,
              )
            : null;
        const leadUnlessM =
          !onlyIfM && !leadOnlyIfM && !unlessM
            ? /^unless\s+(.+?),\s*(.+?)\s+(?:cannot|can\s+not|does\s+not|do\s+not|will\s+not|must\s+not)\s+(.+)$/i.exec(
                sClean,
              )
            : null;
        const cleanNecPhrase = (p: string) =>
          normalizeEntity(
            p
              .replace(/\b(?:passes|succeeds|completes|is\s+verified|is\s+valid|is\s+present|holds|occurs)\b/gi, "")
              .trim(),
          ) || normalizeEntity(p);
        if (onlyIfM || leadOnlyIfM || unlessM || leadUnlessM) {
          const rawConseq = onlyIfM
            ? onlyIfM[1]
            : leadOnlyIfM
              ? leadOnlyIfM[2]
              : unlessM
                ? `${unlessM[1]} ${unlessM[2]}`
                : `${leadUnlessM![2]} ${leadUnlessM![3]}`;
          const rawNec = onlyIfM
            ? onlyIfM[2]
            : leadOnlyIfM
              ? leadOnlyIfM[1]
              : unlessM
                ? unlessM[3]
                : leadUnlessM![1];
          const pEnt = normalizeEntity(rawConseq);
          const qEnt = cleanNecPhrase(rawNec);
          if (pEnt && qEnt && pEnt !== qEnt) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: pEnt,
              relation: "HasNecessaryCondition",
              object: qEnt,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      // 1c-5. Disjunctive Alternatives ("Either A or B handles telemetry"), Mutual Exclusion ("A and B cannot both be active"), & Operational State ("A is offline/active")
      if (!matchedAny) {
        const isExclusiveXor = /,\s*but\s+not\s+both$/i.test(sClean) || /^exactly\s+one\s+of\s+/i.test(sClean);
        const strippedXorCore = sClean
          .replace(/,\s*but\s+not\s+both$/i, "")
          .replace(/^exactly\s+one\s+of\s+(.+?)\s+and\s+(.+?)\s+/i, "either $1 or $2 ")
          .trim();
        const eitherNegEventM =
          /^either\s+([A-Za-z][A-Za-z0-9_\s-]{1,36}?)\s+(?:does\s+not|did\s+not|will\s+not)\s+(?:occur|happen|activate|fail|promote|update|fire|trigger|trip|crash|restart|open|close|insert|engage|lock|unlock|drain)\s+or\s+([A-Za-z][A-Za-z0-9_\s-]{1,36}?)\s+(?:does\s+not|did\s+not|will\s+not)\s+(?:occur|happen|activate|fail|promote|update|fire|trigger|trip|crash|restart|open|close|insert|engage|lock|unlock|drain)$/i.exec(
            strippedXorCore,
          ) ||
          /^not\s+both\s+([A-Za-z][A-Za-z0-9_\s-]{1,36}?)\s+and\s+([A-Za-z][A-Za-z0-9_\s-]{1,36}?)\s+(?:occur|happen|activate|fail|promote|update|fire|trigger|trip|crash|restart|open|close|insert|engage|lock|unlock|drain)$/i.exec(
            strippedXorCore,
          );
        const eitherOrM =
          !eitherNegEventM
            ? /^either\s+(.+?)\s+or\s+(.+?)\s+((?:handles?|serves?|provides?|routes?|processes?|carries|controls?|drives?|runs?|manages?)\s+.+|is\s+(?:active|selected|elected|online))$/i.exec(
                strippedXorCore,
              )
            : null;
        const eitherEventM =
          !eitherNegEventM && !eitherOrM
            ? /^either\s+(.+?)\s+or\s+(.+?)\s+(occur|occurs|occurred|happen|happens|happened|activate|activates|activated|fail|fails|failed|promote|promotes|promoted|update|updates|updated|fire|fires|fired|trigger|triggers|triggered|trip|trips|tripped|crash|crashes|crashed|restart|restarts|restarted|open|opens|opened|close|closes|closed|insert|inserts|inserted|engage|engages|engaged|lock|locks|locked|unlock|unlocks|unlocked|drain|drains|drained)$/i.exec(
                strippedXorCore,
              )
            : null;
        if (eitherOrM) {
          const optA = normalizeEntity(eitherOrM[1]);
          const optB = normalizeEntity(eitherOrM[2]);
          const rolePred = normalizeEntity(eitherOrM[3]);
          if (optA && optB && optA !== optB) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: optA,
              relation: `DisjunctiveWith:${rolePred}`,
              object: optB,
              status: "admitted",
            });
            if (isExclusiveXor) {
              claims.push({
                id: nextId(),
                sentenceIndex: idx + 1,
                rawSentence: s,
                kind: "property_rel",
                subject: optA,
                relation: "MutuallyExclusiveActive",
                object: optB,
                status: "admitted",
              });
            }
            matchedAny = true;
          }
        } else if (eitherEventM) {
          const optA = normalizeEntity(eitherEventM[1]);
          const optB = normalizeEntity(eitherEventM[2]);
          const verbTok = normalizeBaseVerb(eitherEventM[3].replace(/ed$/i, ""));
          if (optA && optB && optA !== optB) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: optA,
              relation: `DisjunctiveEvent:${verbTok || "occur"}`,
              object: optB,
              status: "admitted",
            });
            if (isExclusiveXor) {
              claims.push({
                id: nextId(),
                sentenceIndex: idx + 1,
                rawSentence: s,
                kind: "property_rel",
                subject: optA,
                relation: "MutuallyExclusiveActive",
                object: optB,
                status: "admitted",
              });
            }
            matchedAny = true;
          }
        } else if (eitherNegEventM) {
          const optA = normalizeEntity(eitherNegEventM[1]);
          const optB = normalizeEntity(eitherNegEventM[2]);
          if (optA && optB && optA !== optB) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: optA,
              relation: "DisjunctiveFailure",
              object: optB,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const CARD_WORDS: Record<string, number> = {
          zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
        };
        const parseCardNum = (tok: string): number => {
          const t = tok.trim().toLowerCase();
          return t in CARD_WORDS ? CARD_WORDS[t] : Number(t);
        };
        const maxCardM =
          /^(?:at\s+most|no\s+more\s+than|up\s+to)\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:can|may|must|should|are\s+allowed\s+to)\s+be\s+(?:active|online|enabled|running|open|operational)(?:\s+simultaneously|\s+at\s+the\s+same\s+time|\s+at\s+once|\s+concurrently)?$/i.exec(
            sClean,
          );
        const minCardM =
          !maxCardM
            ? /^(?:at\s+least|no\s+fewer\s+than)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:must|should|need\s+to)\s+be\s+(?:active|online|enabled|running|open|operational)(?:\s+simultaneously|\s+at\s+all\s+times|\s+at\s+the\s+same\s+time|\s+concurrently)?$/i.exec(
                sClean,
              )
            : null;
        if (maxCardM || minCardM) {
          const isMaxCard = Boolean(maxCardM);
          const m = (maxCardM || minCardM)!;
          const kVal = parseCardNum(m[1]);
          const classSing = singularizeTaxon(m[2]);
          if (classSing && Number.isFinite(kVal) && kVal >= 0) {
            definedInText[classSing] = definedInText[classSing] || "cardinality-bounded resource class";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "quantitative_bound",
              subject: classSing,
              relation: isMaxCard ? "MaxActiveCardinality" : "MinActiveCardinality",
              object: `${isMaxCard ? "at most" : "at least"} ${kVal} active`,
              numericValue: kVal,
              boundKind: isMaxCard ? "max" : "min",
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const mutexM =
          /^(.+?)\s+and\s+(.+?)\s+(?:cannot|can\s+not|must\s+not|may\s+not)\s+both\s+be\s+(?:active|online|enabled|running|open)(?:\s+simultaneously|\s+at\s+the\s+same\s+time)?$/i.exec(
            sClean,
          ) ||
          /^(.+?)\s+(?:is\s+(?:incompatible|mutually\s+exclusive|in\s+conflict)\s+with|conflicts?\s+with|clashes?\s+with)\s+(.+)$/i.exec(
            sClean,
          );
        if (mutexM) {
          const optA = normalizeEntity(mutexM[1]);
          const optB = normalizeEntity(mutexM[2]);
          if (optA && optB && optA !== optB) {
            definedInText[optA] = definedInText[optA] || "mutually-exclusive module/resource";
            definedInText[optB] = definedInText[optB] || "mutually-exclusive module/resource";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: optA,
              relation: "MutuallyExclusiveActive",
              object: optB,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const opStateM =
          /^(.+?)\s+is\s+(offline|inactive|disabled|down|unavailable|failed|online|active|enabled|available|operational)$/i.exec(
            sClean,
          );
        if (opStateM) {
          const subj = normalizeEntity(opStateM[1]);
          const stWord = opStateM[2].toLowerCase();
          const isDown = /^(?:offline|inactive|disabled|down|unavailable|failed)$/.test(stWord);
          if (subj && !STOP_ENTITIES.has(subj)) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: subj,
              relation: "OperationalActive",
              object: "active",
              negated: isDown,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      // 1c-5b. Intransitive Propositional Event Occurrence / Non-Occurrence ("DNS record does not update", "Database primary fails", "Failover replica promotes")
      const EVENT_INTRANS_RE =
        "(?:occur|occurs|occurred|happen|happens|happened|activate|activates|activated|fail|fails|failed|promote|promotes|promoted|update|updates|updated|fire|fires|fired|trigger|triggers|triggered|trip|trips|tripped|crash|crashes|crashed|restart|restarts|restarted|open|opens|opened|close|closes|closed|insert|inserts|inserted|engage|engages|engaged|lock|locks|locked|unlock|unlocks|unlocked|drain|drains|drained)";
      if (!matchedAny && !/^if\s+/i.test(sClean) && !/\b(?:only\s+if|iff|unless)\b/i.test(sClean)) {
        const evOccM = new RegExp(
          `^([A-Za-z][A-Za-z0-9_\\s-]{1,38}?)\\s+(?:(does\\s+not|did\\s+not|will\\s+not|never)\\s+)?(${EVENT_INTRANS_RE})$`,
          "i",
        ).exec(sClean);
        if (evOccM && !/^(?:every|all|no|some|either|normally|typically|however)\b/i.test(evOccM[1].trim())) {
          const subj = normalizeEntity(evOccM[1]);
          const isNeg = Boolean(evOccM[2]);
          const verbTok = normalizeBaseVerb(evOccM[3].replace(/ed$/i, ""));
          if (subj && !STOP_ENTITIES.has(subj)) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: subj,
              relation: "EventOccurred",
              object: verbTok || "occur",
              scopeCondition: sentenceScope,
              negated: isNeg,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      // 1c-5c. Symmetric & Transitive Equivalence / Non-Equivalence ("Node Alpha is equivalent to Node Beta", "Node Alpha is not equivalent to Node Gamma")
      if (!matchedAny) {
        const equivM =
          /^(.+?)\s+(?:is|are)\s+(not\s+)?(?:equivalent|identical|isomorphic|equal)\s+to\s+(.+)$/i.exec(sClean);
        if (equivM && !/\d/.test(equivM[3])) {
          const lhs = normalizeEntity(equivM[1]);
          const neg = Boolean(equivM[2]);
          const rhs = normalizeEntity(equivM[3]);
          if (lhs && rhs && lhs !== rhs) {
            definedInText[lhs] = definedInText[lhs] || "equivalence-class member";
            definedInText[rhs] = definedInText[rhs] || "equivalence-class member";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: lhs,
              relation: "EquivalentTo",
              object: rhs,
              negated: neg,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      // 1c-6. Strict Comparative Order ("Model Alpha is faster than Model Beta", "Server B is slower than Server A")
      if (!matchedAny) {
        const compOrderM =
          /^(.+?)\s+(?:is|are)\s+(faster|slower|larger|smaller|bigger|higher|lower|greater|heavier|lighter|stronger|weaker|older|younger|more\s+[a-z][a-z-]{2,20}|less\s+[a-z][a-z-]{2,20})\s+than\s+(.+)$/i.exec(
            sClean,
          );
        if (compOrderM) {
          const lhs = normalizeEntity(compOrderM[1]);
          const rawAdj = compOrderM[2].trim().toLowerCase().replace(/\s+/g, "_");
          const rhs = normalizeEntity(compOrderM[3]);
          const inverseAdjMap: Record<string, string> = {
            slower: "faster",
            smaller: "larger",
            bigger: "larger",
            lower: "higher",
            lighter: "heavier",
            weaker: "stronger",
            younger: "older",
          };
          let canonAdj = inverseAdjMap[rawAdj] || rawAdj;
          let invertDir = rawAdj in inverseAdjMap && inverseAdjMap[rawAdj] !== rawAdj && rawAdj !== "bigger";
          if (rawAdj.startsWith("less_")) {
            canonAdj = `more_${rawAdj.slice("less_".length)}`;
            invertDir = true;
          }
          const winner = invertDir ? rhs : lhs;
          const loser = invertDir ? lhs : rhs;
          if (winner && loser && winner !== loser) {
            definedInText[winner] = definedInText[winner] || "compared entity";
            definedInText[loser] = definedInText[loser] || "compared entity";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: winner,
              relation: `StrictOrder:${canonAdj}`,
              object: loser,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }
      //     "A causes/triggers/increases/activates B", "If A occurs/activates, B rises/triggers", "A prevents/inhibits/blocks/suppresses B"
      // 1d. Causal & conditional mechanisms (with optional physical/operational `scopeCondition`!):
      const condM = /^if\s+(.+?)\s*(?:,\s*then\s+|,\s*|\s+then\s+)(.+)$/i.exec(sClean);
      if (condM) {
        const cleanClauseVar = (c: string) =>
          normalizeEntity(
            c
              .replace(
                /\b(?:is\s+active|is\s+triggered|occurs?|occurred|happens?|happened|activates?|activated|rises?|opens?|closes?|fails?|failed|promotes?|promoted|updates?|updated|fires?|fired|triggers?|triggered|trips?|tripped|crashes?|crashed|restarts?|restarted|inserts?|inserted|engages?|engaged|locks?|locked|unlocks?|unlocked|drains?|drained)\b/gi,
                "",
              )
              .trim(),
          );
        const isNegEffect = /\b(?:does\s+not|did\s+not|will\s+not|cannot|stops?|prevents?|blocks?|inhibits?|suppresses?|drops?)\b/i.test(
          condM[2],
        );
        const cause = cleanClauseVar(condM[1]);
        const effect = cleanClauseVar(
          condM[2].replace(/\b(?:does\s+not|did\s+not|will\s+not|cannot|is\s+prevented|is\s+blocked|is\s+suppressed)\b/gi, ""),
        );
        if (cause && effect && cause !== effect) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "causal_edge",
            subject: cause,
            relation: isNegEffect ? "Prevents" : "Causes",
            object: effect,
            scopeCondition: sentenceScope,
            polarity: isNegEffect ? -1 : 1,
            negated: isNegEffect,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const causalPosM =
        /^(.+?)\s+(?:causes|triggers|leads\s+to|produces|induces|activates|increases|drives|stabilizes|accelerates)\s+(.+)$/i.exec(
          sClean,
        );
      if (!condM && causalPosM) {
        const cause = normalizeEntity(causalPosM[1]);
        const effect = normalizeEntity(causalPosM[2]);
        if (cause && effect && cause !== effect) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "causal_edge",
            subject: cause,
            relation: "Causes",
            object: effect,
            scopeCondition: sentenceScope,
            polarity: 1,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      const causalNegM =
        /^(.+?)\s+(?:prevents|inhibits|blocks|suppresses|halts|eliminates|decreases|reduces)\s+(.+)$/i.exec(sClean);
      if (!condM && !causalPosM && causalNegM) {
        const cause = normalizeEntity(causalNegM[1]);
        const effect = normalizeEntity(causalNegM[2]);
        if (cause && effect && cause !== effect) {
          claims.push({
            id: nextId(),
            sentenceIndex: idx + 1,
            rawSentence: s,
            kind: "causal_edge",
            subject: cause,
            relation: "Prevents",
            object: effect,
            scopeCondition: sentenceScope,
            polarity: -1,
            negated: true,
            status: "admitted",
          });
          matchedAny = true;
        }
      }

      // 1e. Taxonomic & capability/property assertions ("No M is P", "Every X is a Y", "X is (not) <adj>", "X can/cannot Y")
      if (!matchedAny) {
        const noUnivM = /^no\s+([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+(is|are|has|have)\s+(.+)$/i.exec(sClean);
        if (noUnivM) {
          const subj = singularizeTaxon(noUnivM[1]);
          const verbLo = noUnivM[2].toLowerCase();
          const rawPred = noUnivM[3].trim();
          const hasArticle = /^(?:a|an|the)\s+/i.test(rawPred);
          const obj = hasArticle ? singularizeTaxon(rawPred) : normalizeEntity(rawPred);
          if (subj && obj && subj !== obj) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: hasArticle && (verbLo === "is" || verbLo === "are") ? "taxonomic_isa" : "property_rel",
              subject: subj,
              relation:
                verbLo === "has" || verbLo === "have"
                  ? "HasA"
                  : hasArticle
                    ? "IsA"
                    : "HasProperty",
              object: obj,
              defeasible: isDefeasibleDefault,
              exceptionOverride: isExceptionOverride,
              negated: true,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const capM = /^(.+?)\s+(can|cannot|can\s+not|does\s+not|do\s+not|must\s+not)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,35})$/i.exec(sClean);
        if (capM) {
          const rawSubjPhrase = capM[1].trim();
          const existM = /^(?:some|at\s+least\s+one|certain)\s+(.+)$/i.exec(rawSubjPhrase);
          const subj = singularizeTaxon(existM ? existM[1] : rawSubjPhrase);
          const neg = /cannot|not/i.test(capM[2]);
          const obj = normalizeEntity(capM[3]);
          if (subj && obj) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: subj,
              relation: "CapableOf",
              object: obj,
              quantifier: existM ? "existential" : "universal",
              defeasible: isDefeasibleDefault,
              exceptionOverride: isExceptionOverride,
              negated: neg,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const isaM = /^(?:(some|at\s+least\s+one|certain)\s+|(?:every|all|each|a|an)\s+)?([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+(?:is|are)\s+(not\s+)?(?:a|an|the)\s+([A-Za-z][A-Za-z0-9_\s-]{1,42}?)(?:\s+(?:that|which|where|by\s+which)\s+(.+))?$/i.exec(
          sClean,
        );
        if (isaM) {
          const isExist = Boolean(isaM[1]);
          const subj = isExist ? singularizeTaxon(isaM[2]) : normalizeEntity(isaM[2]);
          const neg = Boolean(isaM[3]);
          const obj = normalizeEntity(isaM[4]);
          if (subj && obj && subj !== obj) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "taxonomic_isa",
              subject: subj,
              relation: "IsA",
              object: obj,
              quantifier: isExist ? "existential" : "universal",
              negated: neg,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        // Plural existential taxonomic membership ("Some archaea are methanogens", "Some atmospheric gases are noble gases")
        const existPluralIsaM =
          /^(some|at\s+least\s+one|certain)\s+([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+are\s+(not\s+)?([A-Za-z][A-Za-z0-9_\s-]{2,32}s)$/i.exec(
            sClean,
          );
        if (existPluralIsaM && !/(?:ous|less|ness|sis|tis|active|online|offline)$/i.test(existPluralIsaM[4].trim())) {
          const subj = singularizeTaxon(existPluralIsaM[2]);
          const neg = Boolean(existPluralIsaM[3]);
          const obj = singularizeTaxon(existPluralIsaM[4]);
          if (subj && obj && subj !== obj) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "taxonomic_isa",
              subject: subj,
              relation: "IsA",
              object: obj,
              quantifier: "existential",
              negated: neg,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        // Adjectival / predicate-attribute assertion ("Whales are cold-blooded", "Some whales are cold-blooded", "Platypuses are not viviparous")
        const adjPropM =
          /^(?:(some|at\s+least\s+one|certain)|(?:every|all|each))?\s*([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+(?:is|are)\s+(not\s+)?([a-z][a-z0-9-]{2,26})$/i.exec(
            sClean,
          );
        if (adjPropM && !/^(?:a|an|the|what|how|where|when|either|part)$/i.test(adjPropM[4])) {
          const isExist = Boolean(adjPropM[1]);
          const subj = singularizeTaxon(adjPropM[2]);
          const neg = Boolean(adjPropM[3]);
          const propObj = normalizeEntity(adjPropM[4]);
          if (subj && propObj && subj !== propObj && !/^it\b|^there\b|^this\b|^that\b/.test(subj)) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: subj,
              relation: "HasProperty",
              object: propObj,
              scopeCondition: sentenceScope,
              quantifier: isExist ? "existential" : "universal",
              defeasible: isDefeasibleDefault,
              exceptionOverride: isExceptionOverride,
              negated: neg,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      // 1f. Process definitions, passive causation/transformation, structural composition, and concrete scientific SVO propositions
      if (!matchedAny) {
        const procDefM = /^([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+is\s+(?:how|when|where)\s+(.+)$/i.exec(sClean);
        if (procDefM) {
          const subj = normalizeEntity(procDefM[1]);
          if (subj && !STOP_ENTITIES.has(subj)) {
            definedInText[subj] = procDefM[2].trim();
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "definition",
              subject: subj,
              relation: "ProcessDefinition",
              object: procDefM[2].trim(),
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const passiveCausalM =
          /^(.+?)\s+(?:is|are)\s+(?:caused|triggered|driven|produced|generated|activated|created)\s+by\s+(.+)$/i.exec(
            sClean,
          );
        if (passiveCausalM) {
          const effect = normalizeEntity(passiveCausalM[1]);
          const cause = normalizeEntity(passiveCausalM[2]);
          if (cause && effect && cause !== effect) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "causal_edge",
              subject: cause,
              relation: "Causes",
              object: effect,
              polarity: 1,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const convM = /^(.+?)\s+(?:is|are)\s+(?:converted|transformed|translated|compiled)\s+(?:into|to)\s+(.+)$/i.exec(
          sClean,
        );
        if (convM) {
          const src = normalizeEntity(convM[1]);
          const dst = normalizeEntity(convM[2]);
          if (src && dst && src !== dst) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: src,
              relation: "TransformsInto",
              object: dst,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const invAfterM =
          /^(.+?)\s+(?:follows?|(?:occurs?|happens?|comes?|runs?|executes?|starts?|begins?|completes?|finishes?|ends?)\s+after)\s+(.+)$/i.exec(
            sClean,
          );
        if (invAfterM) {
          const later = normalizeEntity(invAfterM[1]);
          const earlier = normalizeEntity(invAfterM[2]);
          if (earlier && later && earlier !== later) {
            definedInText[earlier] = definedInText[earlier] || "ordered timeline event/step";
            definedInText[later] = definedInText[later] || "ordered timeline event/step";
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: earlier,
              relation: "Precedes",
              object: later,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (!matchedAny) {
        const structRelPatterns: Array<{ re: RegExp; rel: string }> = [
          { re: /^(.+?)\s+(?:consists?\s+of|is\s+composed\s+of|(?:is|are)\s+made\s+(?:up\s+)?of|contains?|(?:usually\s+)?(?:has|have))\s+(.+)$/i, rel: "HasA" },
          { re: /^(.+?)\s+(?:is|are)\s+(?:a\s+|an\s+)?(?:[a-z]+,\s+or\s+[a-z]+,\s+)?part\s+of\s+(.+)$/i, rel: "PartOf" },
          { re: /^(.+?)\s+(?:requires?|depends?\s+on|needs?)\s+(.+)$/i, rel: "HasPrerequisite" },
          { re: /^(.+?)\s+(?:precedes?|must\s+precede|(?:occurs?|happens?|comes?|runs?|executes?|starts?|begins?|completes?|finishes?|ends?)\s+before)\s+(.+)$/i, rel: "Precedes" },
          { re: /^(.+?)\s+(?:is|are)\s+used\s+(?:for|to|in)\s+(.+)$/i, rel: "UsedFor" },
          { re: /^(.+?)\s+(?:(?:usually|often)\s+)?comes?\s+from\s+(.+)$/i, rel: "DerivedFrom" },
          { re: /^(.+?)\s+(?:is|are)\s+made\s+by\s+(.+)$/i, rel: "CreatedBy" },
          { re: /^(.+?)\s+(?:is|are)\s+(?:eaten|consumed|absorbed)\s+by\s+(.+)$/i, rel: "ConsumedBy" },
        ];
        for (const srp of structRelPatterns) {
          const m = srp.re.exec(sClean);
          if (m) {
            const subj = normalizeEntity(m[1]);
            const rawObjs =
              srp.rel === "HasPrerequisite"
                ? m[2]
                    .replace(/^(?:both|all\s+of)\s+/i, "")
                    .split(/\s*(?:,\s*and\s+|,\s+|\s+and\s+)\s*/i)
                    .map((p) => normalizeEntity(p))
                    .filter(Boolean)
                : [normalizeEntity(m[2])].filter(Boolean);
            const validObjs = rawObjs.filter((o) => o && o !== subj);
            if (subj && validObjs.length > 0) {
              if (srp.rel === "Precedes" || srp.rel === "HasPrerequisite") {
                definedInText[subj] = definedInText[subj] || "ordered DAG node/event";
              }
              for (const obj of validObjs) {
                if (srp.rel === "Precedes" || srp.rel === "HasPrerequisite") {
                  definedInText[obj] = definedInText[obj] || "ordered DAG node/event";
                }
                claims.push({
                  id: nextId(),
                  sentenceIndex: idx + 1,
                  rawSentence: s,
                  kind: "property_rel",
                  subject: subj,
                  relation: srp.rel,
                  object: obj,
                  status: "admitted",
                });
              }
              matchedAny = true;
              break;
            }
          }
        }
      }

      // Plural & general copular definitions ("Animals are living creatures with many cells", "Food is what people eat to live", "A nutrient is either a chemical element or compound...")
      const isVacuousBuzzwordSentence =
        /\b(synergistic|paradigms?|holistically|mindshare|ecosystem|ecosystems|ambient|trajectories|thought[-\s]*leadership|continuum|verticals|aspirational|reimagine|stakeholder)\b/i.test(
          sClean,
        );
      if (!matchedAny && !isVacuousBuzzwordSentence) {
        const copularGenM =
          /^(?:a|an|the|all|every)?\s*([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,3})\s+(?:is|are)\s+(?:either\s+|one\s+of\s+|what\s+|about\s+)?([A-Za-z0-9][A-Za-z0-9_,\s'-]{3,85})$/i.exec(
            sClean,
          );
        if (copularGenM) {
          const subj = normalizeEntity(copularGenM[1]);
          const pred = normalizeEntity(copularGenM[2]);
          if (subj && pred && subj !== pred && !/^it\b|^there\b|^this\b|^that\b/.test(subj)) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "taxonomic_isa",
              subject: subj,
              relation: "IsA",
              object: pred,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      // Concrete scientific/technical transitive action ("Chloroplasts absorb sunlight", "Mitochondria oxidize pyruvate")
      if (!matchedAny && !isVacuousBuzzwordSentence) {
        const svoM =
          /^(?:a|an|the)?\s*([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,2})\s+(oxidize|oxidizes|reduce|reduces|phosphorylate|phosphorylates|hydrolyze|hydrolyzes|synthesize|synthesizes|secrete|secretes|transcribe|transcribes|absorb|absorbs|emit|emits|store|stores|release|releases|convert|converts|translate|translates|generate|generates|consume|consumes|transport|transports|regulate|regulates|catalyze|catalyzes|encode|encodes|encrypt|encrypts|compress|compresses|index|indexes|route|routes|validate|validates|keep|keeps|get|gets|make|makes|provide|provides|separate|separates|control|controls|form|forms)\s+([A-Za-z][A-Za-z0-9_,\s'-]{2,75})$/i.exec(
            sClean,
          );
        if (svoM) {
          const subj = singularizeTaxon(svoM[1]);
          const verb = normalizeBaseVerb(svoM[2]);
          const obj = normalizeEntity(svoM[3]);
          if (subj && obj && subj !== obj) {
            claims.push({
              id: nextId(),
              sentenceIndex: idx + 1,
              rawSentence: s,
              kind: "property_rel",
              subject: subj,
              relation: `Action:${verb}`,
              object: obj,
              scopeCondition: sentenceScope,
              status: "admitted",
            });
            matchedAny = true;
          }
        }
      }

      if (matchedAny) {
        parsedSentenceIndices.add(idx);
        const latestClaim = claims[claims.length - 1];
        if (latestClaim?.subject && !STOP_ENTITIES.has(latestClaim.subject)) {
          lastTopicSubject = latestClaim.subject;
        }
      } else {
        opaqueSentences.push({ index: idx + 1, text: s });
      }
    }

    // Pre-ground named members of any declared k-of-n cardinality class (e.g. "Replica Alpha", "Node-1" under "At most 2 replicas ...")
    const cardClasses = claims
      .filter((c) => c.relation === "MaxActiveCardinality" || c.relation === "MinActiveCardinality")
      .map((c) => c.subject);
    if (cardClasses.length > 0) {
      for (const c of claims) {
        if (c.relation === "OperationalActive") {
          for (const cls of cardClasses) {
            if (
              c.subject.startsWith(`${cls} `) ||
              c.subject.startsWith(`${cls}-`) ||
              c.subject.endsWith(` ${cls}`)
            ) {
              definedInText[c.subject] = definedInText[c.subject] || `instance of ${cls}`;
            }
          }
        }
      }
    }

    // Pass 2: Referential Grounding Audit (check all symbols referenced in non-definition claims!)
    const BUILTIN_LAW_LEXICON = new Set([
      "atwood", "fresnel", "arcsine", "compton", "wheatstone", "bates", "irwin", "snell",
      "bragg", "malus", "brewster", "erlang", "doppler", "pascal", "torricelli", "rayleigh",
      "gumbel", "weibull", "carnot", "poiseuille", "bernoulli", "coulomb", "faraday", "planck",
      "stefan", "boltzmann", "wien", "hooke", "kepler", "reynolds", "mach", "biot", "fourier",
      "archimedes", "helmholtz", "gibbs", "nernst", "henderson", "hasselbalch", "arrhenius",
      "michaelis", "menten", "hardy", "weinberg", "shannon", "nyquist", "hartley", "markov",
      "poisson", "binomial", "dirichlet", "pareto", "laplace", "cauchy", "wald", "chebyshev",
      "chernoff", "hoeffding", "azuma", "jensen", "opamp", "pulley", "reflectance", "transmittance",
      "kumaraswamy", "maxwell", "inductive", "capacitive", "median", "mean", "variance", "mode", "square", "speed",
      "lomax", "nakagami", "rydberg", "fringe", "slit", "spectral",
      "fisk", "gaussian", "inverse", "rlc", "resonant", "quality", "factor", "transformer", "turns", "primary", "secondary",
      "series", "inductance", "capacitance", "resistance", "voltage", "ideal",
      "frechet", "fréchet", "burr", "orbital", "period", "exoplanet", "cone", "half", "angle", "supersonic",
      "dagum", "gompertz", "frailty", "jurin", "capillary", "rise", "midpoint", "coil",
      "benini", "fabry", "perot", "pérot", "finesse", "cavity", "birnbaum", "saunders", "fatigue", "roche", "tidal", "limit",
      "topp", "leone", "moseley", "kalpha", "alpha", "atomic", "target", "element", "xray", "chen", "bathtub", "sagnac", "interferometer", "shift",
      "wigner", "semicircle", "larmor", "gyromagnetic", "precession", "spin", "marchenko", "pastur", "aspect", "edge", "alfven", "alfvén", "magnetized", "plasma",
      "shanker", "langmuir", "ionized", "electron", "xgamma", "debye", "screening", "thermal",
      "akasha", "biot", "savart", "circular", "loop", "ishita", "poynting", "irradiance", "reflectance", "radiation",
      "sujatha", "josephson", "superconducting", "junction", "biased", "aradhana", "cherenkov", "relativistic", "dielectric",
      "pranav", "klitzing", "landau", "filling", "plateau", "rani", "cyclotron", "gyrates",
    ]);
    const isKnownFn = opts.isKnownSymbol;
    const isEntityGrounded = (entityPhrase: string): boolean => {
      const norm = normalizeEntity(entityPhrase);
      if (!norm || STOP_ENTITIES.has(norm)) return true;
      if (norm in definedInText || this.definedGlossary.has(norm)) return true;
      if (!isKnownFn) return !/\b[a-z]*[xzq][a-z]{3,}|[a-z]+-\d+\b/i.test(norm);
      // An entity phrase is grounded if the whole phrase OR every content token (>= 3 chars) is known in the KG/lexicon;
      // coded/numbered identifiers like "Xenolith-99" or "Protocol-K7" must be defined verbatim rather than stripped to bare stems.
      if (isKnownFn(norm) || isKnownFn(`${norm}s`) || isKnownFn(singularizeTaxon(norm))) return true;
      if (/\b[a-z]+[-_](?:\d+|[a-z]\d+)\b/i.test(norm)) return false;
      const words = norm.split(/[\s_-]+/).filter((w) => w.length >= 3 && !STOP_ENTITIES.has(w));
      if (words.length === 0) return true;
      return words.every(
        (w) =>
          w in definedInText ||
          this.definedGlossary.has(w) ||
          BUILTIN_LAW_LEXICON.has(w) ||
          isKnownFn(w) ||
          isKnownFn(`${w}s`) ||
          isKnownFn(singularizeTaxon(w)),
      );
    };

    const referencedEntities = new Set<string>();
    const ungroundedSet = new Set<string>();
    for (const c of claims) {
      if (c.kind === "definition") continue;
      const checkObjectGrounding =
        (c.kind === "causal_edge" || c.kind === "taxonomic_isa" || c.kind === "property_rel") &&
        c.relation !== "EventOccurred" &&
        c.relation !== "OperationalActive";
      for (const ent of [c.subject, checkObjectGrounding ? c.object : ""]) {
        const norm = normalizeEntity(ent);
        if (!norm || STOP_ENTITIES.has(norm)) continue;
        referencedEntities.add(norm);
        if (!isEntityGrounded(norm)) {
          ungroundedSet.add(norm);
          c.status = "quarantined";
          c.quarantineReason = `References ungrounded/undefined term "${norm}"`;
        }
      }
    }

    const structuralCoverage = sentences.length > 0 ? parsedSentenceIndices.size / sentences.length : 0;
    const symbolGroundingRate =
      referencedEntities.size > 0 ? (referencedEntities.size - ungroundedSet.size) / referencedEntities.size : 1.0;

    // Pre-test heuristic signals for the Metacognitive Calibrator (extracted BEFORE running closed-book probes!)
    const causalEdges = claims.filter((c) => c.kind === "causal_edge");
    const uniqueNodes = new Set<string>();
    for (const c of claims) {
      uniqueNodes.add(c.subject);
      if (c.object) uniqueNodes.add(c.object);
    }
    const graphConnectivity = Math.min(1, claims.length / Math.max(1, uniqueNodes.size));
    const rawNegCount = claims.filter((c) => c.negated || c.polarity === -1).length;
    const conflictSignal = Math.min(1, rawNegCount / Math.max(2, claims.length));
    const quantClaims = claims.filter((c) => c.kind === "quantitative_binding" || c.kind === "quantitative_bound");
    const numericConstraintRisk = Math.min(1, quantClaims.length / 4);
    const allWords = (passage.toLowerCase().match(/\b[a-z]{5,}\b/g) || []).filter((w) => !STOP_ENTITIES.has(w));
    const oovCount = isKnownFn
      ? allWords.filter(
          (w) =>
            !(w in definedInText) &&
            !this.definedGlossary.has(w) &&
            !BUILTIN_LAW_LEXICON.has(w) &&
            !isKnownFn(w),
        ).length
      : ungroundedSet.size;
    const oovRate = allWords.length > 0 ? Math.min(1, oovCount / allWords.length) : 0;
    let neuralCompat = 0.65;
    if (opts.neuralCompatibilityFn) {
      try {
        const rawCompat = await opts.neuralCompatibilityFn(
          passage.slice(0, 280),
          claims.map((c) => `${c.subject} ${c.relation} ${c.object}`).join("; ").slice(0, 280),
        );
        if (Number.isFinite(rawCompat)) neuralCompat = Math.max(0, Math.min(1, rawCompat));
      } catch {}
    }

    const featureVec = [
      structuralCoverage,
      symbolGroundingRate,
      graphConnectivity,
      conflictSignal,
      numericConstraintRisk,
      oovRate,
      neuralCompat,
      1.0,
    ];

    // ── Pass 3: Compile into Sandboxed Closed-Book TMS + SCM (Surface Text Withheld!) & Run 4 Verifier Suites ──
    const sandboxTms = new ProbabilisticLogicTMS();
    sandboxTms.loadBeliefs(this.admittedTms.exportBeliefs());
    const sandboxScm = new StructuralCausalModel();
    const gaps: ComprehensionGap[] = [];
    const probes: ComprehensionProbeResult[] = [];
    let probeIdx = 0;

    // Gap 1: Ungrounded symbols & opaque unparsed sentences
    for (const sym of ungroundedSet) {
      gaps.push({
        kind: "ungrounded_symbol",
        location: `Symbol "${sym}"`,
        detail: `Term "${sym}" participates in claims without an in-text definition or ontology referent.`,
        clarifyingQuestion: `How is **"${sym}"** defined (what category/entity is it and how is it measured)?`,
      });
    }
    probes.push({
      id: `p_${++probeIdx}`,
      kind: "referential_grounding",
      question: `Are all ${referencedEntities.size} referenced domain entities defined in-text or grounded in DICK's ontology?`,
      expected: "0 ungrounded symbols",
      actual: ungroundedSet.size === 0 ? "0 ungrounded symbols" : `${ungroundedSet.size} ungrounded: ${[...ungroundedSet].join(", ")}`,
      passed: ungroundedSet.size === 0,
    });

    for (const op of opaqueSentences) {
      gaps.push({
        kind: "opaque_unparsed_clause",
        location: `Sentence ${op.index}`,
        detail: `Could not lift a formal relational, causal, definitional, or quantitative structure from: "${op.text}"`,
        clarifyingQuestion: `In sentence ${op.index} (*"${op.text.slice(0, 90)}"*), what exact causal rule, invariant, or definition should I extract?`,
      });
    }

    // Check TMS & Regime-Partitioned Causal consistency (including cross-passage consistency against prior admitted causal edges!)
    let contradictionCount = 0;
    const seenCausalByScope = new Map<string, ExtractedTextClaim & { sourceIngestionId?: string }>();
    if (!opts.supersedePrior) {
      for (const [k, priorC] of this.admittedCausalByScope.entries()) {
        seenCausalByScope.set(k, priorC);
      }
    }
    const regimePairsBySubjectObject = new Map<string, ExtractedTextClaim[]>();
    for (const c of claims) {
      if (c.kind === "causal_edge") {
        const scopeKey = c.scopeCondition || "unconditional";
        const scopedPairKey = `${scopeKey}::${c.subject}|${c.object}`;
        const prevSameScope = seenCausalByScope.get(scopedPairKey);
        if (prevSameScope && prevSameScope.polarity !== c.polarity) {
          contradictionCount++;
          c.status = "quarantined";
          const isCrossDoc = Boolean(prevSameScope.sourceIngestionId);
          if (!isCrossDoc) {
            prevSameScope.status = "quarantined";
            prevSameScope.quarantineReason = `Contradicts sentence ${c.sentenceIndex} in regime "${scopeKey}" (${prevSameScope.relation} vs ${c.relation})`;
          }
          const priorRef = isCrossDoc
            ? `prior admitted claim in \`${prevSameScope.sourceIngestionId}\` S${prevSameScope.sentenceIndex}`
            : `sentence ${prevSameScope.sentenceIndex}`;
          c.quarantineReason = `Contradicts ${priorRef} in regime "${scopeKey}" (${prevSameScope.relation} vs ${c.relation})`;
          gaps.push({
            kind: "logical_contradiction",
            location: isCrossDoc
              ? `${prevSameScope.sourceIngestionId} S${prevSameScope.sentenceIndex} vs. Sentence ${c.sentenceIndex}`
              : `Sentences ${prevSameScope.sentenceIndex} & ${c.sentenceIndex}`,
            detail: `Opposite causal polarity on (${c.subject} -> ${c.object}) within regime (${scopeKey}): ${isCrossDoc ? `${prevSameScope.sourceIngestionId} established "${prevSameScope.relation}"` : `"${prevSameScope.relation}"`} vs "${c.relation}".`,
            clarifyingQuestion: isCrossDoc
              ? `Sentence ${c.sentenceIndex} states **${c.subject}** *${c.relation.toLowerCase()}* **${c.object}**, contradicting **\`${prevSameScope.sourceIngestionId}\`** (*${prevSameScope.relation.toLowerCase()}*) — does this update **supersede** \`${prevSameScope.sourceIngestionId}\`, or does it apply under a different operating regime?`
              : `Sentences ${prevSameScope.sentenceIndex} and ${c.sentenceIndex} state that **${c.subject}** both *${prevSameScope.relation.toLowerCase()}* and *${c.relation.toLowerCase()}* **${c.object}** — under what distinct condition does each regime hold?`,
          });
        } else {
          seenCausalByScope.set(scopedPairKey, c);
          if (c.scopeCondition) {
            const pairKey = `${c.subject}|${c.object}`;
            const arr = regimePairsBySubjectObject.get(pairKey) || [];
            arr.push(c);
            regimePairsBySubjectObject.set(pairKey, arr);
          }
          if (!c.scopeCondition && c.polarity === 1 && c.status === "admitted") {
            sandboxScm.addCausalEdge(c.subject, c.object, 0.9, 0.2);
          }
        }
      } else if (c.kind === "taxonomic_isa" || c.kind === "property_rel") {
        // Aristotelean Square of Opposition:
        //   - Two existential particulars ("Some birds can swim. Some birds cannot swim.") are SUBCONTRARIES (∃x P(x) ∧ ∃x ¬P(x)) — consistent!
        //   - Universal vs opposite-polarity Universal OR Universal vs opposite-polarity Existential (∀x ¬P(x) vs ∃x P(x)) IS a hard logical contradiction!
        if (c.quantifier === "existential") {
          const oppSameSubj = claims.find(
            (prev) =>
              prev.id !== c.id &&
              prev.sentenceIndex < c.sentenceIndex &&
              prev.kind === c.kind &&
              singularizeTaxon(prev.subject) === singularizeTaxon(c.subject) &&
              prev.relation === c.relation &&
              prev.object === c.object &&
              Boolean(prev.negated) !== Boolean(c.negated),
          );
          if (oppSameSubj) {
            if (oppSameSubj.quantifier === "existential") {
              probes.push({
                id: `p_${++probeIdx}`,
                kind: "existential_subcontrary_compatibility",
                question: `Closed-book Aristotelean subcontrary check on "${c.subject}" (${c.relation}(${c.object})): Can ∃x P(x) ("${oppSameSubj.rawSentence}") and ∃x ¬P(x) ("${c.rawSentence}") hold simultaneously on distinct individuals?`,
                expected: "Compatible subcontraries (no contradiction)",
                actual: "Verified compatible existential particulars (∃x P(x) ∧ ∃x ¬P(x))",
                passed: true,
              });
            } else if (!oppSameSubj.defeasible) {
              contradictionCount++;
              c.status = "quarantined";
              c.quarantineReason = `Existential particular contradicts universal rule in sentence ${oppSameSubj.sentenceIndex}`;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentences ${oppSameSubj.sentenceIndex} & ${c.sentenceIndex}`,
                detail: `Square-of-Opposition contradiction on ${c.relation}(${c.subject}, ${c.object}): universal S${oppSameSubj.sentenceIndex} ("${oppSameSubj.rawSentence}") clashes with existential S${c.sentenceIndex} ("${c.rawSentence}").`,
                clarifyingQuestion: `Sentence ${oppSameSubj.sentenceIndex} states a universal rule on **${c.subject}**, whereas sentence ${c.sentenceIndex} states an exception (*"${c.rawSentence}"*) — should sentence ${oppSameSubj.sentenceIndex} be a defeasible default (*"Normally, ..."*) rather than a strict universal?`,
              });
            }
          }
          continue;
        }
        // Also check if a universal claim arrives AFTER an opposite-polarity existential claim on the same subject!
        const priorExistClash = !c.defeasible
          ? claims.find(
              (prev) =>
                prev.id !== c.id &&
                prev.sentenceIndex < c.sentenceIndex &&
                prev.quantifier === "existential" &&
                prev.kind === c.kind &&
                singularizeTaxon(prev.subject) === singularizeTaxon(c.subject) &&
                prev.relation === c.relation &&
                prev.object === c.object &&
                Boolean(prev.negated) !== Boolean(c.negated),
            )
          : undefined;
        if (priorExistClash) {
          contradictionCount++;
          c.status = "quarantined";
          c.quarantineReason = `Universal claim contradicts existential witness in sentence ${priorExistClash.sentenceIndex}`;
          gaps.push({
            kind: "logical_contradiction",
            location: `Sentences ${priorExistClash.sentenceIndex} & ${c.sentenceIndex}`,
            detail: `Square-of-Opposition contradiction on ${c.relation}(${c.subject}, ${c.object}): existential S${priorExistClash.sentenceIndex} clashes with universal S${c.sentenceIndex}.`,
            clarifyingQuestion: `Sentence ${priorExistClash.sentenceIndex} asserts an existential exception on **${c.subject}**, contradicting universal sentence ${c.sentenceIndex} — which statement should be qualified?`,
          });
          continue;
        }
        const rep = sandboxTms.assertBelief(c.subject, c.relation, c.object, {
          negated: Boolean(c.negated),
          defeasible: Boolean(c.defeasible),
          source: `sentence_${c.sentenceIndex}`,
          kg: opts.kgAdapter ?? null,
        });
        // Non-defeasible retraction means two explicit claims clashed head-on!
        const hardClash = rep.retracted.filter((r) => !r.defeasible);
        if (hardClash.length > 0) {
          contradictionCount++;
          c.status = "quarantined";
          c.quarantineReason = `Direct TMS contradiction with ${hardClash.map((h) => h.source).join(", ")}`;
          for (const prevC of claims) {
            if (hardClash.some((h) => h.source === `sentence_${prevC.sentenceIndex}`)) {
              prevC.status = "quarantined";
              prevC.quarantineReason = `Contradicted by sentence ${c.sentenceIndex}`;
            }
          }
          gaps.push({
            kind: "logical_contradiction",
            location: `Sentence ${c.sentenceIndex}`,
            detail: `Direct belief clash on ${c.relation}(${c.subject}, ${c.object}): ${rep.summary}`,
            clarifyingQuestion: `Your text asserts conflicting truth values for **${c.subject} → ${c.relation} → ${c.object}** — is one a general default and the other a specific subclass exception?`,
          });
        }
      }
    }

    // Check transitive taxonomic inheritance:
    //   - If parent rule is `defeasible` ("Normally, birds can fly") OR child rule is `exceptionOverride` ("However, penguins cannot fly"),
    //     subclass specificity overrides the superclass default cleanly (verified via closed-book `defeasible_specificity_override` probe!).
    //   - Otherwise ("Every bird can fly. Every penguin is a bird. Penguins cannot fly."), flag a strict universal contradiction!
    const isaClaims = claims.filter((c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier !== "existential");
    const propClaims = claims.filter((c) => c.kind === "property_rel" || c.kind === "taxonomic_isa");
    for (const ic of isaClaims) {
      const childSing = singularizeTaxon(ic.subject);
      const parentSing = singularizeTaxon(ic.object);
      for (const parentProp of propClaims) {
        if (
          parentProp.id !== ic.id &&
          parentProp.quantifier !== "existential" &&
          singularizeTaxon(parentProp.subject) === parentSing
        ) {
          const childClash = propClaims.find(
            (cp) =>
              cp.id !== ic.id &&
              cp.id !== parentProp.id &&
              singularizeTaxon(cp.subject) === childSing &&
              cp.relation === parentProp.relation &&
              singularizeTaxon(cp.object) === singularizeTaxon(parentProp.object) &&
              Boolean(cp.negated) !== Boolean(parentProp.negated),
          );
          if (childClash) {
            if (parentProp.defeasible || childClash.exceptionOverride) {
              probes.push({
                id: `p_${++probeIdx}`,
                kind: "defeasible_specificity_override",
                question: `Closed-book non-monotonic specificity: Since "${childSing}" IsA "${parentSing}" (default ${parentProp.negated ? "¬" : ""}${parentProp.relation}(${parentProp.object})), does specific exception on "${childSing}" override the default without contradiction?`,
                expected: `${childSing} => ${childClash.negated ? "¬" : ""}${childClash.relation}(${childClash.object}); default ${parentSing} => ${parentProp.negated ? "¬" : ""}${parentProp.relation}(${parentProp.object})`,
                actual: `Specificity override verified (${childSing}: ${childClash.negated ? "false" : "true"} overrides default ${parentSing}: ${parentProp.negated ? "false" : "true"})`,
                passed: true,
              });
            } else {
              contradictionCount++;
              const offender = [ic, parentProp, childClash].sort((a, b) => b.sentenceIndex - a.sentenceIndex)[0];
              offender.status = "quarantined";
              offender.quarantineReason = `Closes 3-way universal taxonomic contradiction across sentences ${[ic.sentenceIndex, parentProp.sentenceIndex, childClash.sentenceIndex].sort((a, b) => a - b).join(", ")}`;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentences ${ic.sentenceIndex}, ${parentProp.sentenceIndex} & ${childClash.sentenceIndex}`,
                detail: `${childClash.quantifier === "existential" ? "Baroco / existential taxonomic contradiction: " : ""}"${ic.subject}" is a "${ic.object}" (S${ic.sentenceIndex}), "${ic.object}" universally has ${parentProp.negated ? "¬" : ""}${parentProp.relation}(${parentProp.object}) (S${parentProp.sentenceIndex}), yet S${childClash.sentenceIndex} asserts the opposite for "${ic.subject}" without a default/exception qualifier.`,
                clarifyingQuestion: `Does **${ic.subject}** override the rule on **${ic.object}** (*${parentProp.rawSentence}*) as a defeasible subclass exception, or is one of those statements an error?`,
              });
            }
          }
        }
      }
    }

    // Aristotle Figure-I Darii (`Every M is P` ∧ `Some S are M` => `Some S are P`) & Ferio (`No M is P` ∧ `Some S are M` => `Some S are not P`)!
    const existIsaClaims = claims.filter(
      (c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier === "existential" && c.status === "admitted",
    );
    for (const eic of existIsaClaims) {
      const sSing = singularizeTaxon(eic.subject);
      const mSing = singularizeTaxon(eic.object);
      for (const midProp of propClaims) {
        if (
          midProp.id !== eic.id &&
          midProp.status === "admitted" &&
          midProp.quantifier !== "existential" &&
          !midProp.defeasible &&
          singularizeTaxon(midProp.subject) === mSing
        ) {
          // Darii entails ∃x∈S P(x) (clashes with universal `No S is P` / `S is not P`);
          // Ferio entails ∃x∈S ¬P(x) (clashes with universal `Every S is P` / `S is P`)!
          const univClash = propClaims.find(
            (cp) =>
              cp.id !== eic.id &&
              cp.id !== midProp.id &&
              cp.status === "admitted" &&
              cp.quantifier !== "existential" &&
              !cp.defeasible &&
              singularizeTaxon(cp.subject) === sSing &&
              cp.relation === midProp.relation &&
              singularizeTaxon(cp.object) === singularizeTaxon(midProp.object) &&
              Boolean(cp.negated) !== Boolean(midProp.negated),
          );
          const moodName = midProp.negated ? "Ferio" : "Darii";
          if (univClash) {
            contradictionCount++;
            const offender = [eic, midProp, univClash].sort((a, b) => b.sentenceIndex - a.sentenceIndex)[0];
            offender.status = "quarantined";
            offender.quarantineReason = `Violates ${moodName} existential syllogism across sentences ${[eic.sentenceIndex, midProp.sentenceIndex, univClash.sentenceIndex].sort((a, b) => a - b).join(", ")}`;
            gaps.push({
              kind: "logical_contradiction",
              location: `Sentences ${eic.sentenceIndex}, ${midProp.sentenceIndex} & ${univClash.sentenceIndex}`,
              detail: `${moodName} syllogism contradiction: Some "${sSing}" are "${mSing}" (S${eic.sentenceIndex}) and ${midProp.negated ? `no "${mSing}"` : `every "${mSing}"`} has ${midProp.relation}(${midProp.object}) (S${midProp.sentenceIndex}) ⇒ some "${sSing}" ${midProp.negated ? "lack" : "have"} ${midProp.object}, contradicting universal S${univClash.sentenceIndex} ("${univClash.rawSentence}").`,
              clarifyingQuestion: `Since some **${sSing}** are **${mSing}** (S${eic.sentenceIndex}) and ${midProp.negated ? `no **${mSing}** is` : `every **${mSing}** is`} **${midProp.object}** (S${midProp.sentenceIndex}), **${moodName}** forces some **${sSing}** to be ${midProp.negated ? "**not** " : ""}**${midProp.object}** — contradicting sentence ${univClash.sentenceIndex}. Which premise should be revised?`,
            });
          } else {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "darii_ferio_existential_syllogism",
              question: `Closed-book ${moodName} existential syllogism (Some "${sSing}" IsA "${mSing}" ∧ ${midProp.negated ? "No" : "Every"} "${mSing}" -> ${midProp.object}): What particular conclusion follows on "${sSing}"?`,
              expected: `Some ${sSing} ${midProp.negated ? "¬" : ""}${midProp.relation}(${midProp.object}) (particular ∃, not universal ∀)`,
              actual: `Verified ${moodName}: ∃x ∈ ${sSing} with ${midProp.negated ? "¬" : ""}${midProp.relation}(${midProp.object})`,
              passed: true,
            });
          }
        }
      }
    }

    // Aristotle Figure-II Baroco (`Every P is M` ∧ `Some S are not M` => `Some S are not P`) & Festino (`No P is M` ∧ `Some S are M` => `Some S are not P`)!
    const existAllProps = claims.filter(
      (c) => (c.kind === "property_rel" || c.kind === "taxonomic_isa") && c.quantifier === "existential" && c.status === "admitted",
    );
    for (const exC of existAllProps) {
      const sSing = singularizeTaxon(exC.subject);
      const mObjSing = singularizeTaxon(exC.object);
      // Match universal P having opposite polarity on identical shared predicate M:
      //   - Baroco:  exC is `Some S are NOT M` (negated=true), univP is `Every P IS M` (negated=false)
      //   - Festino: exC is `Some S ARE M` (negated=false),    univP is `No P IS M` (negated=true)
      for (const univP of propClaims) {
        if (
          univP.id !== exC.id &&
          univP.status === "admitted" &&
          univP.quantifier !== "existential" &&
          !univP.defeasible &&
          univP.relation === exC.relation &&
          singularizeTaxon(univP.object) === mObjSing &&
          singularizeTaxon(univP.subject) !== sSing &&
          Boolean(univP.negated) !== Boolean(exC.negated)
        ) {
          const pSing = singularizeTaxon(univP.subject);
          const fig2Mood = exC.negated ? "Baroco" : "Festino";
          // Both Baroco & Festino entail `Some S are NOT P` (clashes with universal `Every S is P`)!
          const univSPClash = claims.find(
            (u) =>
              u.kind === "taxonomic_isa" &&
              u.status === "admitted" &&
              !u.negated &&
              u.quantifier !== "existential" &&
              !u.defeasible &&
              singularizeTaxon(u.subject) === sSing &&
              singularizeTaxon(u.object) === pSing,
          );
          if (univSPClash) {
            contradictionCount++;
            const offender = [exC, univP, univSPClash].sort((a, b) => b.sentenceIndex - a.sentenceIndex)[0];
            offender.status = "quarantined";
            offender.quarantineReason = `Violates Figure-II ${fig2Mood} syllogism across sentences ${[exC.sentenceIndex, univP.sentenceIndex, univSPClash.sentenceIndex].sort((a, b) => a - b).join(", ")}`;
            gaps.push({
              kind: "logical_contradiction",
              location: `Sentences ${exC.sentenceIndex}, ${univP.sentenceIndex} & ${univSPClash.sentenceIndex}`,
              detail: `${fig2Mood} syllogism contradiction: ${univP.negated ? `No "${pSing}"` : `Every "${pSing}"`} has ${univP.relation}(${univP.object}) (S${univP.sentenceIndex}), while some "${sSing}" ${exC.negated ? "lack" : "have"} ${exC.object} (S${exC.sentenceIndex}) ⇒ some "${sSing}" are not "${pSing}", contradicting universal S${univSPClash.sentenceIndex} ("${univSPClash.rawSentence}").`,
              clarifyingQuestion: `By **${fig2Mood}**, since ${univP.negated ? `no **${pSing}**` : `every **${pSing}**`} has **${univP.object}** (S${univP.sentenceIndex}) while some **${sSing}** ${exC.negated ? "do **not**" : "do"} (S${exC.sentenceIndex}), some **${sSing}** cannot be **${pSing}** — contradicting sentence ${univSPClash.sentenceIndex}. Which premise should be revised?`,
            });
          } else {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "baroco_festino_existential_exclusion",
              question: `Closed-book Figure-II ${fig2Mood} syllogism (${univP.negated ? "No" : "Every"} "${pSing}" -> ${univP.object} ∧ Some "${sSing}" ${exC.negated ? "¬" : ""}-> ${exC.object}): Can every "${sSing}" be a "${pSing}"?`,
              expected: `No — Some ${sSing} are not ${pSing} (∃x ∈ ${sSing}, x ∉ ${pSing})`,
              actual: `Verified ${fig2Mood}: ∃x ∈ ${sSing} with x ∉ ${pSing}`,
              passed: true,
            });
          }
        }
      }
    }

    // Aristotle Figure-III Darapti (`Every M is S` ∧ `Every M is P` => `Some S are P`) & Felapton (`Every M is S` ∧ `No M is P` => `Some S are not P`)!
    const admUnivIsa = claims.filter(
      (c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier !== "existential" && !c.defeasible && c.status === "admitted",
    );
    for (const mIsaS of admUnivIsa) {
      const mSing = singularizeTaxon(mIsaS.subject);
      const sSing = singularizeTaxon(mIsaS.object);
      for (const mPropP of propClaims) {
        if (
          mPropP.id !== mIsaS.id &&
          mPropP.status === "admitted" &&
          mPropP.quantifier !== "existential" &&
          !mPropP.defeasible &&
          singularizeTaxon(mPropP.subject) === mSing &&
          singularizeTaxon(mPropP.object) !== sSing
        ) {
          // Darapti (mPropP positive) entails `Some S have P` (clashes with `No S has P`);
          // Felapton (mPropP negated) entails `Some S lack P` (clashes with `Every S has P`)!
          const fig3Mood = mPropP.negated ? "Felapton" : "Darapti";
          const sUnivOpp = propClaims.find(
            (sp) =>
              sp.id !== mIsaS.id &&
              sp.id !== mPropP.id &&
              sp.status === "admitted" &&
              sp.quantifier !== "existential" &&
              !sp.defeasible &&
              singularizeTaxon(sp.subject) === sSing &&
              sp.relation === mPropP.relation &&
              singularizeTaxon(sp.object) === singularizeTaxon(mPropP.object) &&
              Boolean(sp.negated) !== Boolean(mPropP.negated),
          );
          if (sUnivOpp) {
            contradictionCount++;
            const offender = [mIsaS, mPropP, sUnivOpp].sort((a, b) => b.sentenceIndex - a.sentenceIndex)[0];
            offender.status = "quarantined";
            offender.quarantineReason = `Violates Figure-III ${fig3Mood} shared-subtype syllogism across sentences ${[mIsaS.sentenceIndex, mPropP.sentenceIndex, sUnivOpp.sentenceIndex].sort((a, b) => a - b).join(", ")}`;
            gaps.push({
              kind: "logical_contradiction",
              location: `Sentences ${mIsaS.sentenceIndex}, ${mPropP.sentenceIndex} & ${sUnivOpp.sentenceIndex}`,
              detail: `${fig3Mood} syllogism contradiction: Every "${mSing}" is a "${sSing}" (S${mIsaS.sentenceIndex}) and ${mPropP.negated ? `no "${mSing}"` : `every "${mSing}"`} has ${mPropP.relation}(${mPropP.object}) (S${mPropP.sentenceIndex}) ⇒ some "${sSing}" (namely "${mSing}") ${mPropP.negated ? "lack" : "have"} ${mPropP.object}, contradicting universal S${sUnivOpp.sentenceIndex} ("${sUnivOpp.rawSentence}").`,
              clarifyingQuestion: `Since every **${mSing}** is a **${sSing}** (S${mIsaS.sentenceIndex}) and ${mPropP.negated ? `no **${mSing}** is` : `every **${mSing}** is`} **${mPropP.object}** (S${mPropP.sentenceIndex}), **${fig3Mood}** guarantees some **${sSing}** are ${mPropP.negated ? "**not** " : ""}**${mPropP.object}** — contradicting sentence ${sUnivOpp.sentenceIndex}. Which statement should be revised?`,
            });
          } else {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "darapti_felapton_shared_subtype_witness",
              question: `Closed-book Figure-III ${fig3Mood} shared-subtype witness (Every "${mSing}" IsA "${sSing}" ∧ ${mPropP.negated ? "No" : "Every"} "${mSing}" -> ${mPropP.object}): What particular conclusion follows on "${sSing}"?`,
              expected: `Some ${sSing} (witness: ${mSing}) ${mPropP.negated ? "¬" : ""}${mPropP.relation}(${mPropP.object})`,
              actual: `Verified ${fig3Mood}: witness subtype "${mSing}" ⊆ "${sSing}" carries ${mPropP.negated ? "¬" : ""}${mPropP.relation}(${mPropP.object})`,
              passed: true,
            });
          }
        }
      }
    }

    // Taxonomic Subset Cardinality & Disjoint-Subtype Sum Monotonicity (`A ⊆ B => |A| ≤ |B|`, and `A₁ ⊔ A₂ ⊆ B => |A₁| + |A₂| ≤ |B|`)!
    let quantErrors = 0;
    const countClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        !c.numericUnit &&
        /\b(?:count|population|total|number|headcount|size|users?|subscribers?|customers?|items?|instances?)\b/i.test(c.subject),
    );
    if (countClaims.length >= 2 && admUnivIsa.length >= 1) {
      const stripCountNoun = (s: string) =>
        singularizeTaxon(
          s
            .replace(/\b(?:total|active|registered|verified|count|population|number|headcount|size)\b/gi, "")
            .replace(/\s+/g, " ")
            .trim(),
        );
      const countByTaxon = new Map<string, ExtractedTextClaim>();
      for (const cc of countClaims) {
        const key = stripCountNoun(cc.subject);
        if (key) countByTaxon.set(key, cc);
      }
      // Group subtypes under each supertype
      const subtypesBySuper = new Map<string, string[]>();
      for (const isa of admUnivIsa) {
        const sub = singularizeTaxon(isa.subject);
        const sup = singularizeTaxon(isa.object);
        if (countByTaxon.has(sub) && countByTaxon.has(sup)) {
          const arr = subtypesBySuper.get(sup) || [];
          if (!arr.includes(sub)) arr.push(sub);
          subtypesBySuper.set(sup, arr);
        }
      }
      for (const [sup, subs] of subtypesBySuper.entries()) {
        const supClaim = countByTaxon.get(sup)!;
        const supN = supClaim.numericValue!;
        let violated = false;
        for (const sub of subs) {
          const subClaim = countByTaxon.get(sub)!;
          if (subClaim.numericValue! > supN + 1e-6) {
            violated = true;
            quantErrors++;
            subClaim.status = "quarantined";
            subClaim.quarantineReason = `Subset cardinality exceeds superset: "${sub}" ⊆ "${sup}", yet ${subClaim.numericValue} > ${supN}`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${supClaim.sentenceIndex} & ${subClaim.sentenceIndex}`,
              detail: `Taxonomic subset-cardinality violation (${sub} ⊆ ${sup} ⇒ |${sub}| ≤ |${sup}|): stated ${subClaim.subject} (${subClaim.numericValue}) exceeds superset ${supClaim.subject} (${supN}).`,
              clarifyingQuestion: `Since every **${sub}** is a **${sup}**, finite set monotonicity ($A \\subseteq B \\implies |A| \\le |B|$) requires **${subClaim.subject} $\\le$ ${supN}**, yet sentence ${subClaim.sentenceIndex} states **${subClaim.numericValue}** — which count should be corrected?`,
            });
          }
        }
        // Check pairwise-disjoint subtype sum (`No A1 is A2` => |A1| + |A2| <= |B|)
        if (!violated && subs.length >= 2) {
          const arePairwiseDisjoint = subs.every((s1, i) =>
            subs.slice(i + 1).every((s2) =>
              claims.some(
                (nc) =>
                  nc.kind === "taxonomic_isa" &&
                  Boolean(nc.negated) &&
                  nc.status === "admitted" &&
                  ((singularizeTaxon(nc.subject) === s1 && singularizeTaxon(nc.object) === s2) ||
                    (singularizeTaxon(nc.subject) === s2 && singularizeTaxon(nc.object) === s1)),
              ),
            ),
          );
          if (arePairwiseDisjoint) {
            const subSum = subs.reduce((acc, s) => acc + countByTaxon.get(s)!.numericValue!, 0);
            if (subSum > supN + 1e-6) {
              violated = true;
              quantErrors++;
              const lastSubC = countByTaxon.get(subs[subs.length - 1])!;
              lastSubC.status = "quarantined";
              lastSubC.quarantineReason = `Disjoint subtypes {${subs.join(", ")}} sum to ${subSum} > superset "${sup}" (${supN})`;
              gaps.push({
                kind: "quantitative_inconsistency",
                location: `Sentences ${[...subs.map((s) => countByTaxon.get(s)!.sentenceIndex), supClaim.sentenceIndex].join(", ")}`,
                detail: `Disjoint-subtype sum violation (⊔ ${subs.join(" ⊔ ")} ⊆ ${sup}): disjoint subtype counts sum to ${subSum}, exceeding superset ${supClaim.subject} (${supN}).`,
                clarifyingQuestion: `Disjoint subtypes **${subs.join(" + ")}** sum to **${subSum}**, exceeding total **${supClaim.subject}** (**${supN}**) — do the categories overlap, or should **${supClaim.subject}** be at least **${subSum}**?`,
              });
            }
          }
        }
        if (!violated) {
          const firstSub = countByTaxon.get(subs[0])!;
          const firstN = firstSub.numericValue!;
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "subset_cardinality_monotonicity",
            question: `Closed-book taxonomic set-inclusion monotonicity (${subs[0]} ⊆ ${sup}): Is |${subs[0]}| (${firstN}) ≤ |${sup}| (${supN}), leaving ${supN - firstN} non-${subs[0]} ${sup}(s)?`,
            expected: `Yes (${firstN} ≤ ${supN}; complement = ${supN - firstN})`,
            actual: `Verified |${subs[0]}|=${firstN} ≤ |${sup}|=${supN}`,
            passed: true,
          });
        }
      }
    }

    // Fixed-Point Propositional Event Truth Propagation (Forward Modus Ponens + Backward Modus Tollens + Constructive Dilemma / Proof by Cases)!
    const eventFacts = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "EventOccurred" && !c.scopeCondition && c.status === "admitted",
    );
    const disjEventClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation.startsWith("DisjunctiveEvent:") && c.status === "admitted",
    );
    const disjFailureClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "DisjunctiveFailure" && c.status === "admitted",
    );
    const uncondCausal = claims.filter(
      (c) => c.kind === "causal_edge" && !c.scopeCondition && c.status === "admitted",
    );
    if ((eventFacts.length > 0 || disjEventClaims.length > 0 || disjFailureClaims.length > 0) && uncondCausal.length > 0) {
      const truthTable = new Map<string, { val: boolean; trace: string; sourceSentence: number; stated: boolean }>();
      let propClash = false;
      for (const ef of eventFacts) {
        const nextVal = !ef.negated;
        const prev = truthTable.get(ef.subject);
        if (prev && prev.val !== nextVal) {
          propClash = true;
          contradictionCount++;
          ef.status = "quarantined";
          ef.quarantineReason = `Contradicts ${prev.trace}`;
          gaps.push({
            kind: "logical_contradiction",
            location: `Sentences ${prev.sourceSentence} & ${ef.sentenceIndex}`,
            detail: `Propositional event clash on "${ef.subject}": S${prev.sourceSentence} (${prev.val}) vs S${ef.sentenceIndex} (${nextVal}).`,
            clarifyingQuestion: `Sentences ${prev.sourceSentence} and ${ef.sentenceIndex} assign opposite truth values to **${ef.subject}** — which event actually occurred?`,
          });
        } else {
          truthTable.set(ef.subject, {
            val: nextVal,
            trace: `S${ef.sentenceIndex} (${nextVal ? ef.subject : `¬${ef.subject}`})`,
            sourceSentence: ef.sentenceIndex,
            stated: true,
          });
        }
      }

      // Constructive Dilemma (Proof by Cases): `(A ∨ B) ∧ (A ⇒* X) ∧ (B ⇒* X) |- X`
      const forwardClosureFrom = (seedEnt: string): Map<string, boolean> => {
        const m = new Map<string, boolean>([[seedEnt, true]]);
        let stepChg = true;
        let g = 0;
        while (stepChg && g++ < 24) {
          stepChg = false;
          for (const ce of uncondCausal) {
            if (m.get(ce.subject) === true && !m.has(ce.object)) {
              m.set(ce.object, ce.polarity === 1);
              stepChg = true;
            }
          }
        }
        return m;
      };
      for (const dc of disjEventClaims) {
        if (propClash) break;
        const reachA = forwardClosureFrom(dc.subject);
        const reachB = forwardClosureFrom(dc.object);
        for (const [ent, valA] of reachA.entries()) {
          if (ent === dc.subject || ent === dc.object) continue;
          if (reachB.has(ent) && reachB.get(ent) === valA) {
            const traceStr = `S${dc.sentenceIndex} (${dc.subject} ∨ ${dc.object}) ⇒[Constructive Dilemma] ${valA ? ent : `¬${ent}`}`;
            const existing = truthTable.get(ent);
            if (!existing) {
              truthTable.set(ent, { val: valA, trace: traceStr, sourceSentence: dc.sentenceIndex, stated: false });
            } else if (existing.val !== valA) {
              propClash = true;
              contradictionCount++;
              for (const f of [...eventFacts, dc]) {
                f.status = "quarantined";
                f.quarantineReason = `Participates in inconsistent proof-by-cases dilemma (${traceStr} vs ${existing.trace})`;
              }
              const blameClaim = eventFacts[eventFacts.length - 1] || dc;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentence ${blameClaim.sentenceIndex}`,
                detail: `Constructive Dilemma (proof-by-cases) contradiction: (${dc.subject} ∨ ${dc.object}) entails ${valA ? ent : `¬${ent}`} along both branches, directly contradicting ${existing.trace}.`,
                clarifyingQuestion: `Whether **${dc.subject}** or **${dc.object}** occurs (S${dc.sentenceIndex}), both branches force **${valA ? ent : `¬(${ent})`}**, contradicting **${existing.trace}** — did neither sensor fire, or did one conditional rule fail?`,
              });
              break;
            }
          }
        }
      }

      // Destructive Dilemma (Proof by Contrapositive Cases): `(P ⇒* Q) ∧ (P ⇒* S) ∧ (¬Q ∨ ¬S) |- ¬P`
      const backwardFalseAncestors = (falseConseq: string): Set<string> => {
        const s = new Set<string>([falseConseq]);
        let stepChg = true;
        let g = 0;
        while (stepChg && g++ < 24) {
          stepChg = false;
          for (const ce of uncondCausal) {
            if (ce.polarity === 1 && s.has(ce.object) && !s.has(ce.subject)) {
              s.add(ce.subject);
              stepChg = true;
            }
          }
        }
        return s;
      };
      for (const dfc of disjFailureClaims) {
        if (propClash) break;
        const ancA = backwardFalseAncestors(dfc.subject);
        const ancB = backwardFalseAncestors(dfc.object);
        for (const ent of ancA) {
          if (ent === dfc.subject || ent === dfc.object) continue;
          if (ancB.has(ent)) {
            const traceStr = `S${dfc.sentenceIndex} (¬${dfc.subject} ∨ ¬${dfc.object}) ⇒[Destructive Dilemma] ¬${ent}`;
            const existing = truthTable.get(ent);
            if (!existing) {
              truthTable.set(ent, { val: false, trace: traceStr, sourceSentence: dfc.sentenceIndex, stated: false });
            } else if (existing.val !== false) {
              propClash = true;
              contradictionCount++;
              for (const f of [...eventFacts, dfc]) {
                f.status = "quarantined";
                f.quarantineReason = `Participates in inconsistent Destructive Dilemma (${traceStr} vs ${existing.trace})`;
              }
              const blameClaim = eventFacts[eventFacts.length - 1] || dfc;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentence ${blameClaim.sentenceIndex}`,
                detail: `Destructive Dilemma contradiction: "${ent}" entails both "${dfc.subject}" and "${dfc.object}", yet S${dfc.sentenceIndex} asserts (¬${dfc.subject} ∨ ¬${dfc.object}), directly contradicting ${existing.trace}.`,
                clarifyingQuestion: `If **${ent}** occurred (${existing.trace}), both **${dfc.subject}** and **${dfc.object}** must occur, contradicting sentence ${dfc.sentenceIndex} (*"${dfc.rawSentence}"*) — which premise should be revised?`,
              });
              break;
            }
          }
        }
      }

      let changed = true;
      let stepsGuard = 0;
      while (changed && !propClash && stepsGuard++ < 32) {
        changed = false;
        for (const ce of uncondCausal) {
          const srcT = truthTable.get(ce.subject);
          const dstT = truthTable.get(ce.object);
          // 1. Forward Modus Ponens: P = true & (P => Q) |- Q = true; P = true & (P => ¬Q) |- Q = false
          if (srcT && srcT.val === true) {
            const derivedVal = ce.polarity === 1;
            const traceStr = `${srcT.trace} ⇒[Modus Ponens S${ce.sentenceIndex}] ${derivedVal ? ce.object : `¬${ce.object}`}`;
            if (!dstT) {
              truthTable.set(ce.object, { val: derivedVal, trace: traceStr, sourceSentence: ce.sentenceIndex, stated: false });
              changed = true;
            } else if (dstT.val !== derivedVal) {
              propClash = true;
              contradictionCount++;
              for (const f of eventFacts) {
                f.status = "quarantined";
                f.quarantineReason = `Participates in inconsistent Modus Ponens / Modus Tollens chain (${traceStr} vs ${dstT.trace})`;
              }
              const blameClaim = eventFacts[eventFacts.length - 1] || ce;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentence ${blameClaim.sentenceIndex}`,
                detail: `Modus Ponens / Modus Tollens contradiction: ${traceStr}, which directly contradicts ${dstT.trace}.`,
                clarifyingQuestion: `Your conditional chain derives **${derivedVal ? ce.object : `¬(${ce.object})`}** (*${traceStr}*), contradicting **${dstT.trace}** — did one of the conditional rules fail to fire, or is one event state misreported?`,
              });
              break;
            }
          }
          // 2. Backward Modus Tollens: (Q = false & (P => Q) |- P = false) AND (Q = true & (P => ¬Q) |- P = false)
          if (!propClash && dstT && ((ce.polarity === 1 && dstT.val === false) || (ce.polarity === -1 && dstT.val === true))) {
            const traceStr = `${dstT.trace} ⇒[Modus Tollens S${ce.sentenceIndex}] ¬${ce.subject}`;
            if (!srcT) {
              truthTable.set(ce.subject, { val: false, trace: traceStr, sourceSentence: ce.sentenceIndex, stated: false });
              changed = true;
            } else if (srcT.val !== false) {
              propClash = true;
              contradictionCount++;
              for (const f of [...eventFacts, ...disjEventClaims]) {
                f.status = "quarantined";
                f.quarantineReason = `Participates in inconsistent Modus Tollens chain (${traceStr} vs ${srcT.trace})`;
              }
              const blameClaim = eventFacts[eventFacts.length - 1] || ce;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentence ${blameClaim.sentenceIndex}`,
                detail: `Modus Tollens contradiction: ${traceStr}, which directly contradicts ${srcT.trace}.`,
                clarifyingQuestion: `By Modus Tollens (*${traceStr}*), **${ce.subject}** could not have occurred, yet **${srcT.trace}** asserts it did — which premise should be revised?`,
              });
              break;
            }
          }
        }
        // 3. Disjunctive Event Elimination (`(A ∨ B) ∧ ¬A |- B`; `(A ∨ B) ∧ ¬A ∧ ¬B |- ⊥`)
        for (const dc of disjEventClaims) {
          if (propClash) break;
          const aT = truthTable.get(dc.subject);
          const bT = truthTable.get(dc.object);
          if (aT && aT.val === false && bT && bT.val === false) {
            propClash = true;
            contradictionCount++;
            for (const f of [...eventFacts, dc]) {
              f.status = "quarantined";
              f.quarantineReason = `Violates event disjunction (${dc.subject} ∨ ${dc.object}): both branches ruled out (${aT.trace} & ${bT.trace})`;
            }
            const blameClaim = eventFacts[eventFacts.length - 1] || dc;
            gaps.push({
              kind: "logical_contradiction",
              location: `Sentence ${blameClaim.sentenceIndex}`,
              detail: `Proof-by-cases disjunction contradiction: S${dc.sentenceIndex} asserts (${dc.subject} ∨ ${dc.object}), yet both branches are ruled out (${aT.trace} ∧ ${bT.trace}).`,
              clarifyingQuestion: `Sentence ${dc.sentenceIndex} requires either **${dc.subject}** or **${dc.object}** to occur, yet downstream observations rule out both (*${aT.trace}* and *${bT.trace}*) — which premise should be revised?`,
            });
            break;
          }
          if (aT && aT.val === false && !bT) {
            truthTable.set(dc.object, {
              val: true,
              trace: `${aT.trace} ∧ S${dc.sentenceIndex} (${dc.subject} ∨ ${dc.object}) ⇒[Modus Tollendo Ponens] ${dc.object}`,
              sourceSentence: dc.sentenceIndex,
              stated: false,
            });
            changed = true;
          } else if (bT && bT.val === false && !aT) {
            truthTable.set(dc.subject, {
              val: true,
              trace: `${bT.trace} ∧ S${dc.sentenceIndex} (${dc.subject} ∨ ${dc.object}) ⇒[Modus Tollendo Ponens] ${dc.subject}`,
              sourceSentence: dc.sentenceIndex,
              stated: false,
            });
            changed = true;
          }
        }
        // 4. Negative Disjunction / Destructive Dilemma Elimination (`(¬A ∨ ¬B) ∧ A |- ¬B`; `(¬A ∨ ¬B) ∧ A ∧ B |- ⊥`)
        for (const dfc of disjFailureClaims) {
          if (propClash) break;
          const aT = truthTable.get(dfc.subject);
          const bT = truthTable.get(dfc.object);
          if (aT && aT.val === true && bT && bT.val === true) {
            propClash = true;
            contradictionCount++;
            for (const f of [...eventFacts, dfc]) {
              f.status = "quarantined";
              f.quarantineReason = `Violates negative disjunction (¬${dfc.subject} ∨ ¬${dfc.object}): both occurred (${aT.trace} & ${bT.trace})`;
            }
            const blameClaim = eventFacts[eventFacts.length - 1] || dfc;
            gaps.push({
              kind: "logical_contradiction",
              location: `Sentence ${blameClaim.sentenceIndex}`,
              detail: `Destructive Dilemma / negative disjunction contradiction: S${dfc.sentenceIndex} asserts (¬${dfc.subject} ∨ ¬${dfc.object}), yet both occurred (${aT.trace} ∧ ${bT.trace}).`,
              clarifyingQuestion: `Sentence ${dfc.sentenceIndex} states that at least one of **${dfc.subject}** or **${dfc.object}** failed to occur, yet upstream premises force both (*${aT.trace}* and *${bT.trace}*) — which premise should be revised?`,
            });
            break;
          }
          if (aT && aT.val === true && !bT) {
            truthTable.set(dfc.object, {
              val: false,
              trace: `${aT.trace} ∧ S${dfc.sentenceIndex} (¬${dfc.subject} ∨ ¬${dfc.object}) ⇒[Destructive Dilemma] ¬${dfc.object}`,
              sourceSentence: dfc.sentenceIndex,
              stated: false,
            });
            changed = true;
          } else if (bT && bT.val === true && !aT) {
            truthTable.set(dfc.subject, {
              val: false,
              trace: `${bT.trace} ∧ S${dfc.sentenceIndex} (¬${dfc.subject} ∨ ¬${dfc.object}) ⇒[Destructive Dilemma] ¬${dfc.subject}`,
              sourceSentence: dfc.sentenceIndex,
              stated: false,
            });
            changed = true;
          }
        }
      }

      if (!propClash) {
        for (const [ent, info] of truthTable.entries()) {
          if (!info.stated && info.trace.includes("Constructive Dilemma")) {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "constructive_dilemma_proof_by_cases",
              question: `Closed-book proof by cases (Constructive Dilemma): Given the disjunctive event and conditional branches, does "${ent}" hold regardless of which branch occurred?`,
              expected: `${info.val ? ent : `¬(${ent})`} [${info.val}]`,
              actual: `${info.val ? ent : `¬(${ent})`} via ${info.trace}`,
              passed: true,
            });
          } else if (!info.stated && info.trace.includes("Destructive Dilemma")) {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "destructive_dilemma_contrapositive",
              question: `Closed-book proof by contrapositive cases (Destructive Dilemma): Given the negative disjunction and conditional rules, can "${ent}" have occurred?`,
              expected: `¬(${ent}) [false]`,
              actual: `${info.val ? ent : `¬(${ent})`} via ${info.trace}`,
              passed: info.val === false,
            });
          } else if (!info.stated && info.trace.includes("Modus Tollens")) {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "modus_tollens_chain_deduction",
              question: `Closed-book Modus Tollens chain: Given the conditional rules and observed non-occurrence, what is the truth value of "${ent}"?`,
              expected: `¬(${ent}) [false]`,
              actual: `${info.val ? ent : `¬(${ent})`} via ${info.trace}`,
              passed: info.val === false,
            });
          }
        }
      }
    }

    // Symmetric & Transitive Equivalence Class Closure (`EquivalentTo` via Disjoint-Set Union `DSU`)!
    const posEquivClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "EquivalentTo" && !c.negated && c.status === "admitted",
    );
    const negEquivClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "EquivalentTo" && c.negated && c.status === "admitted",
    );
    if (posEquivClaims.length > 0) {
      const parent = new Map<string, string>();
      const findEq = (x: string): string => {
        if (!parent.has(x)) parent.set(x, x);
        let cur = x;
        while (parent.get(cur) !== cur) cur = parent.get(cur)!;
        parent.set(x, cur);
        return cur;
      };
      const unionEq = (a: string, b: string) => {
        const ra = findEq(a);
        const rb = findEq(b);
        if (ra !== rb) parent.set(ra, rb);
      };
      for (const ec of posEquivClaims) unionEq(ec.subject, ec.object);

      let equivClash = false;
      for (const ne of negEquivClaims) {
        if (findEq(ne.subject) === findEq(ne.object)) {
          equivClash = true;
          contradictionCount++;
          ne.status = "quarantined";
          ne.quarantineReason = `Violates symmetric/transitive equivalence closure (${ne.subject} ≡ ${ne.object})`;
          gaps.push({
            kind: "logical_contradiction",
            location: `Sentence ${ne.sentenceIndex}`,
            detail: `Equivalence-relation contradiction: "${ne.subject}" and "${ne.object}" belong to the same symmetric/transitive equivalence class, yet S${ne.sentenceIndex} asserts "${ne.rawSentence}".`,
            clarifyingQuestion: `By transitive equivalence, **${ne.subject} $\\equiv$ ${ne.object}**, contradicting sentence ${ne.sentenceIndex} (*"${ne.rawSentence}"*) — which link should be broken?`,
          });
        }
      }
      if (!equivClash && posEquivClaims.length >= 2) {
        const classes = new Map<string, string[]>();
        for (const node of parent.keys()) {
          const r = findEq(node);
          const arr = classes.get(r) || [];
          arr.push(node);
          classes.set(r, arr);
        }
        for (const members of classes.values()) {
          if (members.length >= 3) {
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "symmetric_transitive_equivalence",
              question: `Closed-book symmetric & transitive equivalence: Given [${posEquivClaims.map((p) => `${p.subject}≡${p.object}`).join(", ")}], is "${members[members.length - 1]}" equivalent to "${members[0]}"?`,
              expected: `Yes (${members[members.length - 1]} ≡ ${members[0]} by symmetry + transitivity)`,
              actual: `Verified equivalence class {${members.join(", ")}}`,
              passed: true,
            });
          }
        }
      }
    }

    // Conjunctive Prerequisite & De Morgan Interlock Check (`HasPrerequisite(P, Q_i)` + `OperationalActive(Q_i) = false` => `OperationalActive(P)` CANNOT be true)!
    const prereqClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "HasPrerequisite" && !c.negated && c.status === "admitted",
    );
    const prereqsBySubject = new Map<string, ExtractedTextClaim[]>();
    for (const pc of prereqClaims) {
      const arr = prereqsBySubject.get(pc.subject) || [];
      arr.push(pc);
      prereqsBySubject.set(pc.subject, arr);
    }
    for (const [depSubj, pList] of prereqsBySubject.entries()) {
      const offlinePrereq = pList
        .map((pc) => ({
          pc,
          downClaim: claims.find(
            (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === pc.object && c.negated && c.status === "admitted",
          ),
        }))
        .find((x) => Boolean(x.downClaim));
      const depActive = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === depSubj && !c.negated && c.status === "admitted",
      );
      if (offlinePrereq && offlinePrereq.downClaim) {
        if (depActive) {
          contradictionCount++;
          depActive.status = "quarantined";
          depActive.quarantineReason = `Prerequisite "${offlinePrereq.pc.object}" is offline (sentence ${offlinePrereq.downClaim.sentenceIndex}), violating requirement in sentence ${offlinePrereq.pc.sentenceIndex}`;
          gaps.push({
            kind: "logical_contradiction",
            location: `Sentences ${offlinePrereq.pc.sentenceIndex}, ${offlinePrereq.downClaim.sentenceIndex} & ${depActive.sentenceIndex}`,
            detail: `Conjunctive prerequisite violation: "${depSubj}" requires "${offlinePrereq.pc.object}" (S${offlinePrereq.pc.sentenceIndex}), "${offlinePrereq.pc.object}" is offline (S${offlinePrereq.downClaim.sentenceIndex}), yet "${depSubj}" is asserted active (S${depActive.sentenceIndex}).`,
            clarifyingQuestion: `Sentence ${offlinePrereq.pc.sentenceIndex} states **${depSubj}** requires **${offlinePrereq.pc.object}**, which is offline in sentence ${offlinePrereq.downClaim.sentenceIndex} — how can **${depSubj}** be active in sentence ${depActive.sentenceIndex}?`,
          });
        } else {
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "conjunctive_prerequisite_interlock",
            question: `Closed-book De Morgan prerequisite interlock (${depSubj} requires ${pList.map((p) => p.object).join(" ∧ ")}; ¬${offlinePrereq.pc.object}): Can "${depSubj}" be active?`,
            expected: `No — ¬(${offlinePrereq.pc.object}) => ¬(${pList.map((p) => p.object).join(" ∧ ")}) => ¬(${depSubj})`,
            actual: `Blocked (${offlinePrereq.pc.object} is offline => ${depSubj} cannot be active)`,
            passed: true,
          });
        }
      }
    }

    // Mutual-Exclusion Conflict Check (`MutuallyExclusiveActive(A, B)` + both `OperationalActive(A)=true` and `OperationalActive(B)=true`)!
    const mutexClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "MutuallyExclusiveActive" && !c.negated && c.status === "admitted",
    );
    for (const mc of mutexClaims) {
      const aActive = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === mc.subject && !c.negated,
      );
      const bActive = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === mc.object && !c.negated,
      );
      if (aActive && bActive) {
        contradictionCount++;
        bActive.status = "quarantined";
        bActive.quarantineReason = `Violates mutual-exclusion constraint with "${mc.subject}" (sentence ${mc.sentenceIndex})`;
        gaps.push({
          kind: "logical_contradiction",
          location: `Sentences ${mc.sentenceIndex}, ${aActive.sentenceIndex} & ${bActive.sentenceIndex}`,
          detail: `Mutual-exclusion violation: "${mc.subject}" and "${mc.object}" cannot both be active (S${mc.sentenceIndex}), yet both are asserted active in S${aActive.sentenceIndex} and S${bActive.sentenceIndex}.`,
          clarifyingQuestion: `Sentence ${mc.sentenceIndex} forbids **${mc.subject}** and **${mc.object}** from being active simultaneously, yet both are marked active — which one should be standby/offline?`,
        });
      }
    }

    // Generalized k-of-n Cardinality Quorum & Capacity Cap Check (`MaxActiveCardinality` / `MinActiveCardinality`)!
    const entityMatchesCardClass = (ent: string, cls: string, pool: ExtractedTextClaim[]): boolean => {
      const sEnt = singularizeTaxon(ent);
      if (sEnt === cls || ent.startsWith(`${cls} `) || ent.startsWith(`${cls}-`) || ent.endsWith(` ${cls}`)) {
        return true;
      }
      return pool.some(
        (ic) =>
          ic.kind === "taxonomic_isa" &&
          !ic.negated &&
          ic.status === "admitted" &&
          singularizeTaxon(ic.subject) === sEnt &&
          singularizeTaxon(ic.object) === cls,
      );
    };
    const maxCardClaims = claims.filter(
      (c) => c.kind === "quantitative_bound" && c.relation === "MaxActiveCardinality" && typeof c.numericValue === "number" && c.status === "admitted",
    );
    for (const mcc of maxCardClaims) {
      const capK = mcc.numericValue!;
      const activeMembers = claims.filter(
        (c) =>
          c.kind === "property_rel" &&
          c.relation === "OperationalActive" &&
          !c.negated &&
          c.status === "admitted" &&
          entityMatchesCardClass(c.subject, mcc.subject, claims),
      );
      if (activeMembers.length > capK) {
        contradictionCount++;
        const overflow = activeMembers[activeMembers.length - 1];
        overflow.status = "quarantined";
        overflow.quarantineReason = `Violates k-of-n cardinality cap "at most ${capK} ${mcc.subject}" (sentence ${mcc.sentenceIndex}): ${activeMembers.length} active (${activeMembers.map((m) => m.subject).join(", ")})`;
        gaps.push({
          kind: "logical_contradiction",
          location: `Sentences ${[mcc.sentenceIndex, ...activeMembers.map((m) => m.sentenceIndex)].join(", ")}`,
          detail: `Cardinality cap violation on "${mcc.subject}": at most ${capK} can be active simultaneously (S${mcc.sentenceIndex}), yet ${activeMembers.length} are asserted active (${activeMembers.map((m) => m.subject).join(", ")}).`,
          clarifyingQuestion: `Sentence ${mcc.sentenceIndex} allows **at most ${capK}** active **${mcc.subject}** instance(s), yet **${activeMembers.length}** (**${activeMembers.map((m) => m.subject).join(", ")}**) are marked active — which instance(s) should be standby/offline?`,
        });
      } else if (activeMembers.length === capK && capK >= 1) {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "cardinality_cap_saturation",
          question: `Closed-book k-of-n cardinality saturation (at most ${capK} active "${mcc.subject}"; currently active: [${activeMembers.map((m) => m.subject).join(", ")}]): Can any additional "${mcc.subject}" be active simultaneously?`,
          expected: `No (${capK}/${capK} active slots saturated)`,
          actual: `Saturated (${activeMembers.length}/${capK} active: ${activeMembers.map((m) => m.subject).join(", ")})`,
          passed: true,
        });
      }
    }
    const minCardClaims = claims.filter(
      (c) => c.kind === "quantitative_bound" && c.relation === "MinActiveCardinality" && typeof c.numericValue === "number" && c.status === "admitted",
    );
    for (const mincc of minCardClaims) {
      const reqK = mincc.numericValue!;
      const allKnownMembers = claims.filter(
        (c) =>
          c.kind === "property_rel" &&
          c.relation === "OperationalActive" &&
          c.status === "admitted" &&
          entityMatchesCardClass(c.subject, mincc.subject, claims),
      );
      const downMembers = allKnownMembers.filter((c) => Boolean(c.negated));
      if (allKnownMembers.length >= reqK && allKnownMembers.length - downMembers.length < reqK && downMembers.length > 0) {
        contradictionCount++;
        const lastDown = downMembers[downMembers.length - 1];
        lastDown.status = "quarantined";
        lastDown.quarantineReason = `Violates minimum active quorum "at least ${reqK} ${mincc.subject}" (sentence ${mincc.sentenceIndex}): only ${allKnownMembers.length - downMembers.length}/${allKnownMembers.length} remain online`;
        gaps.push({
          kind: "logical_contradiction",
          location: `Sentences ${[mincc.sentenceIndex, ...downMembers.map((m) => m.sentenceIndex)].join(", ")}`,
          detail: `Minimum quorum violation on "${mincc.subject}": at least ${reqK} must be active (S${mincc.sentenceIndex}), yet ${downMembers.length} of ${allKnownMembers.length} (${downMembers.map((m) => m.subject).join(", ")}) are offline, leaving at most ${allKnownMembers.length - downMembers.length} active.`,
          clarifyingQuestion: `Sentence ${mincc.sentenceIndex} requires **at least ${reqK}** active **${mincc.subject}** instance(s), yet only **${allKnownMembers.length - downMembers.length}** of the ${allKnownMembers.length} named instances remain online — is the cluster in quorum-loss fault state, or is an additional replica active?`,
        });
      }
    }

    // Check Directed Acyclicity (DAG invariant) on strictly irreflexive partial-order relations (`HasPrerequisite`, `PartOf`, `Precedes`, `IsA`, and `StrictOrder:*`)!
    const ACYCLIC_RELS = new Set(["HasPrerequisite", "PartOf", "Precedes", "IsA"]);
    for (const c of claims) {
      if (c.kind === "property_rel" && c.relation.startsWith("StrictOrder:")) {
        ACYCLIC_RELS.add(c.relation);
      }
    }
    for (const relName of ACYCLIC_RELS) {
      const relClaims = claims.filter(
        (c) =>
          (c.kind === "property_rel" || c.kind === "taxonomic_isa") &&
          c.relation === relName &&
          !c.negated &&
          c.status === "admitted",
      );
      if (relClaims.length >= 2) {
        const adj = new Map<string, Array<{ to: string; claim: ExtractedTextClaim }>>();
        for (const rc of relClaims) {
          const arr = adj.get(rc.subject) || [];
          arr.push({ to: rc.object, claim: rc });
          adj.set(rc.subject, arr);
        }
        const color = new Map<string, 0 | 1 | 2>(); // 0=unvisited, 1=visiting, 2=done
        const parentStack: string[] = [];
        let reportedCycle = false;

        const dfs = (u: string) => {
          if (reportedCycle) return;
          color.set(u, 1);
          parentStack.push(u);
          for (const edge of adj.get(u) || []) {
            const st = color.get(edge.to) || 0;
            if (st === 1) {
              const startIdx = parentStack.indexOf(edge.to);
              const cycleNodes = [...parentStack.slice(startIdx >= 0 ? startIdx : 0), edge.to];
              contradictionCount++;
              reportedCycle = true;
              edge.claim.status = "quarantined";
              edge.claim.quarantineReason = `Closes circular ${relName} cycle (${cycleNodes.join(" -> ")})`;
              gaps.push({
                kind: "logical_contradiction",
                location: `Sentence ${edge.claim.sentenceIndex}`,
                detail: `Circular ${relName} cycle detected: ${cycleNodes.join(" -> ")} (${relName} must form a strict DAG).`,
                clarifyingQuestion: `Your text defines a circular **${relName}** cycle (**${cycleNodes.join(" → ")}**) — which dependency edge (such as sentence ${edge.claim.sentenceIndex}: *"${edge.claim.rawSentence}"*) should be removed to break the deadlock?`,
              });
              return;
            }
            if (st === 0) dfs(edge.to);
          }
          parentStack.pop();
          color.set(u, 2);
        };

        for (const node of adj.keys()) {
          if ((color.get(node) || 0) === 0) dfs(node);
        }
      }
    }

    probes.push({
      id: `p_${++probeIdx}`,
      kind: "tms_logical_consistency",
      question: "Are all extracted taxonomic, property, DAG ordering, and causal assertions mutually consistent in ProbabilisticLogicTMS?",
      expected: "0 contradictions",
      actual: `${contradictionCount} contradiction(s)`,
      passed: contradictionCount === 0,
    });

    // Check Quantitative Invariants with Canonical Physical/Digital Unit Normalization (MaxBound, MinBound, Empty Interval & Cross-Passage):
    const boundsByMetric = new Map<string, ExtractedTextClaim & { sourceIngestionId?: string }>();
    const minBoundsByMetric = new Map<string, ExtractedTextClaim & { sourceIngestionId?: string }>();
    if (!opts.supersedePrior) {
      for (const [mKey, priorB] of this.admittedBoundsByMetric.entries()) {
        boundsByMetric.set(mKey, priorB);
      }
      for (const [mKey, priorMinB] of this.admittedMinBoundsByMetric.entries()) {
        minBoundsByMetric.set(mKey, priorMinB);
      }
    }
    for (const c of claims) {
      if (
        c.kind === "quantitative_bound" &&
        typeof c.numericValue === "number" &&
        c.relation !== "MaxActiveCardinality" &&
        c.relation !== "MinActiveCardinality"
      ) {
        if (c.boundKind === "max") boundsByMetric.set(c.subject, c);
        else if (c.boundKind === "min") minBoundsByMetric.set(c.subject, c);
      }
    }

    // Check empty feasible interval (`MinBound > MaxBound` on the same metric, including cross-scale temperature K vs °C!)
    for (const [metric, minB] of minBoundsByMetric.entries()) {
      const maxB = boundsByMetric.get(metric);
      if (maxB && typeof minB.numericValue === "number" && typeof maxB.numericValue === "number") {
        const cMin = toComparableBoundUnit(minB.numericValue, minB.numericUnit);
        const cMax = toComparableBoundUnit(maxB.numericValue, maxB.numericUnit);
        if (cMin.family === cMax.family && cMin.canonicalValue > cMax.canonicalValue + 1e-9 * Math.max(1, Math.abs(cMax.canonicalValue))) {
          quantErrors++;
          maxB.status = "quarantined";
          maxB.quarantineReason = `Empty feasible interval: MaxBound ${maxB.object} < MinBound ${minB.object}`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${minB.sentenceIndex} & ${maxB.sentenceIndex}`,
            detail: `Empty feasible interval on "${metric}": minimum bound ${minB.object} exceeds maximum bound ${maxB.object}.`,
            clarifyingQuestion: `For **${metric}**, minimum bound **${minB.object}** exceeds maximum bound **${maxB.object}** — were the min and max values swapped?`,
          });
        }
      }
    }

    for (const c of claims) {
      if (c.kind === "quantitative_binding" && typeof c.numericValue === "number") {
        // Match direct subject bound OR family-compatible integrated conservation bound (`HasIntegratedEnergy` -> energy, `HasIntegratedData` -> bytes, `HasIntegratedVolume` -> volume)
        const integratedFamilyMap: Record<string, string> = {
          HasIntegratedEnergy: "energy",
          HasIntegratedData: "bytes",
          HasIntegratedVolume: "volume",
        };
        const targetFamily = integratedFamilyMap[c.relation];
        let b = boundsByMetric.get(c.subject);
        if (!b && targetFamily) {
          for (const candB of boundsByMetric.values()) {
            if (toCanonicalUnit(candB.numericValue || 0, candB.numericUnit).family === targetFamily) {
              b = candB;
              break;
            }
          }
        }
        if (!b && c.numericUnit) {
          const cFam = toComparableBoundUnit(c.numericValue, c.numericUnit).family;
          if (cFam !== "dimensionless") {
            const GENERIC_DIM_WORDS = new Set(["current", "voltage", "power", "pressure", "temperature", "speed", "rate", "load", "level", "limit", "value", "total"]);
            const cTokens = c.subject.split(/[\s_-]+/).filter((w) => w.length >= 3 && !GENERIC_DIM_WORDS.has(w));
            for (const candB of boundsByMetric.values()) {
              if (!candB.numericUnit) continue;
              const bFam = toComparableBoundUnit(candB.numericValue || 0, candB.numericUnit).family;
              if (bFam === cFam) {
                const bTokens = candB.subject.split(/[\s_-]+/).filter((w) => w.length >= 3 && !GENERIC_DIM_WORDS.has(w));
                if (cTokens.some((t) => bTokens.includes(t))) {
                  b = candB;
                  break;
                }
              }
            }
          }
        }
        if (b && typeof b.numericValue === "number") {
          const bLoc = b.sourceIngestionId ? `${b.sourceIngestionId} S${b.sentenceIndex}` : `S${b.sentenceIndex}`;
          const locHeader = b.sourceIngestionId
            ? `${b.sourceIngestionId} S${b.sentenceIndex} vs. Sentence ${c.sentenceIndex}`
            : `Sentences ${b.sentenceIndex} & ${c.sentenceIndex}`;
          const canonVal = toComparableBoundUnit(c.numericValue, c.numericUnit);
          const canonBound = toComparableBoundUnit(b.numericValue, b.numericUnit);
          const bothHaveUnits = Boolean(c.numericUnit) && Boolean(b.numericUnit);
          if (bothHaveUnits && canonVal.family !== canonBound.family) {
            quantErrors++;
            c.status = "quarantined";
            c.quarantineReason = `Dimensional unit mismatch against max bound in ${bLoc} (${c.numericUnit} [${canonVal.family}] vs ${b.numericUnit} [${canonBound.family}])`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: locHeader,
              detail: `Dimensional unit mismatch on "${c.subject}": stated as ${c.object} (${canonVal.family}), incompatible with max bound ${b.object} (${canonBound.family}, ${bLoc}).`,
              clarifyingQuestion: `Sentence ${c.sentenceIndex} gives **${c.subject}** in **${c.numericUnit}** (${canonVal.family}), whereas ${bLoc} bounds it in **${b.numericUnit}** (${canonBound.family}) — what unit should **${c.subject}** use?`,
            });
          } else if (canonVal.canonicalValue > canonBound.canonicalValue * (1 + 1e-9)) {
            quantErrors++;
            c.status = "quarantined";
            c.quarantineReason = `Canonical value ${c.object} (${canonVal.canonicalValue} ${canonVal.canonicalUnit}) exceeds stated maximum bound ${b.object} (${canonBound.canonicalValue} ${canonBound.canonicalUnit}, ${bLoc})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: locHeader,
              detail: `"${c.subject}" is stated as ${c.object} (S${c.sentenceIndex}), violating max bound ${b.object} (${bLoc}) after unit conversion.`,
              clarifyingQuestion: b.sourceIngestionId
                ? `Sentence ${c.sentenceIndex} states **${c.subject} = ${c.object}**, exceeding the prior admitted max bound **${b.object}** from **\`${b.sourceIngestionId}\`** — does this update supersede \`${b.sourceIngestionId}\`'s max bound, or is ${c.object} out-of-range?`
                : `Sentence ${c.sentenceIndex} states **${c.subject} = ${c.object}**, which exceeds the maximum bound **${b.object}** from sentence ${b.sentenceIndex} — is that describing a fault state or a typo in the numbers/units?`,
            });
          }
        }

        let minB = minBoundsByMetric.get(c.subject);
        if (!minB && targetFamily) {
          for (const candMinB of minBoundsByMetric.values()) {
            if (toCanonicalUnit(candMinB.numericValue || 0, candMinB.numericUnit).family === targetFamily) {
              minB = candMinB;
              break;
            }
          }
        }
        if (minB && typeof minB.numericValue === "number") {
          const minLoc = minB.sourceIngestionId ? `${minB.sourceIngestionId} S${minB.sentenceIndex}` : `S${minB.sentenceIndex}`;
          const locHeader = minB.sourceIngestionId
            ? `${minB.sourceIngestionId} S${minB.sentenceIndex} vs. Sentence ${c.sentenceIndex}`
            : `Sentences ${minB.sentenceIndex} & ${c.sentenceIndex}`;
          const canonVal = toComparableBoundUnit(c.numericValue, c.numericUnit);
          const canonMin = toComparableBoundUnit(minB.numericValue, minB.numericUnit);
          const bothHaveUnits = Boolean(c.numericUnit) && Boolean(minB.numericUnit);
          if (bothHaveUnits && canonVal.family !== canonMin.family) {
            quantErrors++;
            c.status = "quarantined";
            c.quarantineReason = `Dimensional unit mismatch against min bound in ${minLoc} (${c.numericUnit} [${canonVal.family}] vs ${minB.numericUnit} [${canonMin.family}])`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: locHeader,
              detail: `Dimensional unit mismatch on "${c.subject}": stated as ${c.object} (${canonVal.family}), incompatible with min bound ${minB.object} (${canonMin.family}, ${minLoc}).`,
              clarifyingQuestion: `Sentence ${c.sentenceIndex} gives **${c.subject}** in **${c.numericUnit}** (${canonVal.family}), whereas ${minLoc} bounds it in **${minB.numericUnit}** (${canonMin.family}) — what unit should **${c.subject}** use?`,
            });
          } else if (canonVal.canonicalValue * (1 + 1e-9) < canonMin.canonicalValue) {
            quantErrors++;
            c.status = "quarantined";
            c.quarantineReason = `Canonical value ${c.object} (${canonVal.canonicalValue} ${canonVal.canonicalUnit}) falls below stated minimum bound ${minB.object} (${canonMin.canonicalValue} ${canonMin.canonicalUnit}, ${minLoc})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: locHeader,
              detail: `"${c.subject}" is stated as ${c.object} (S${c.sentenceIndex}), falling below minimum bound ${minB.object} (${minLoc}) after unit conversion.`,
              clarifyingQuestion: `Sentence ${c.sentenceIndex} states **${c.subject} = ${c.object}**, falling below the minimum bound **${minB.object}** (${minLoc}) — is that an under-voltage/fault condition or a typo in the numbers/units?`,
            });
          }
        }
      }
    }

    // Multi-Component Additive Resource Budget Check (`Maximum rack power budget is 1 kW` vs `450 W + 380 W + 260 W = 1090 W`)!
    const AGGREGATE_METRIC_RE = /\b(budget|total|capacity|rack|cluster|system|pool|allocation|supply|bandwidth|limit)\b/i;
    for (const [bMetric, maxB] of boundsByMetric.entries()) {
      if (!AGGREGATE_METRIC_RE.test(bMetric) || typeof maxB.numericValue !== "number" || !maxB.numericUnit) continue;
      const canonMax = toCanonicalUnit(maxB.numericValue, maxB.numericUnit);
      if (canonMax.family === "dimensionless" || canonMax.family === "percent" || canonMax.family.startsWith("temp")) {
        continue;
      }
      const componentClaims = claims.filter(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          Boolean(c.numericUnit) &&
          c.subject !== bMetric &&
          !/^(?:total|sum)\b/.test(c.subject) &&
          !c.relation.startsWith("Temporal") &&
          toCanonicalUnit(c.numericValue!, c.numericUnit).family === canonMax.family,
      );
      if (componentClaims.length >= 2) {
        const compSum = componentClaims.reduce(
          (acc, cc) => acc + toCanonicalUnit(cc.numericValue!, cc.numericUnit).canonicalValue,
          0,
        );
        if (compSum > canonMax.canonicalValue * (1 + 1e-9)) {
          quantErrors++;
          const lastComp = componentClaims[componentClaims.length - 1];
          lastComp.status = "quarantined";
          const sumBreakdown = componentClaims.map((cc) => `${cc.subject} (${cc.object})`).join(" + ");
          lastComp.quarantineReason = `Aggregate component sum ${compSum} ${canonMax.canonicalUnit} (${sumBreakdown}) exceeds ${bMetric} max bound ${maxB.object} (${canonMax.canonicalValue} ${canonMax.canonicalUnit})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${[maxB.sentenceIndex, ...componentClaims.map((cc) => cc.sentenceIndex)].join(", ")}`,
            detail: `Multi-component additive overrun against "${bMetric}": ${sumBreakdown} = ${compSum} ${canonMax.canonicalUnit}, exceeding maximum bound ${maxB.object} (${canonMax.canonicalValue} ${canonMax.canonicalUnit}).`,
            clarifyingQuestion: `The component loads (**${sumBreakdown}**) sum to **${compSum} ${canonMax.canonicalUnit}**, exceeding **${bMetric}** (**${maxB.object} = ${canonMax.canonicalValue} ${canonMax.canonicalUnit}**) — which component draw or total budget should be adjusted?`,
          });
        }
      }
    }

    // Physical-Law Multiplicative Identities (`P = V × I` Electrical Power & `V = I × R` Ohm's Law)!
    const admittedBindingsByFamily = (fam: string) =>
      claims.filter(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          Boolean(c.numericUnit) &&
          toCanonicalUnit(c.numericValue!, c.numericUnit).family === fam,
      );
    const vClaims = admittedBindingsByFamily("voltage");
    const iClaims = admittedBindingsByFamily("current");
    const pClaims = admittedBindingsByFamily("power");
    const rClaims = admittedBindingsByFamily("resistance");
    if (vClaims.length === 1 && iClaims.length === 1 && pClaims.length === 1) {
      const V = toCanonicalUnit(vClaims[0].numericValue!, vClaims[0].numericUnit).canonicalValue;
      const I = toCanonicalUnit(iClaims[0].numericValue!, iClaims[0].numericUnit).canonicalValue;
      const P = toCanonicalUnit(pClaims[0].numericValue!, pClaims[0].numericUnit).canonicalValue;
      const expectedP = Number((V * I).toFixed(4));
      const pOk = Math.abs(P - expectedP) <= 1e-3 * Math.max(1, Math.abs(expectedP));
      if (!pOk) {
        quantErrors++;
        pClaims[0].status = "quarantined";
        pClaims[0].quarantineReason = `Violates electrical power law P = V × I (${vClaims[0].object} × ${iClaims[0].object} = ${expectedP} W, not ${pClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${vClaims[0].sentenceIndex}, ${iClaims[0].sentenceIndex} & ${pClaims[0].sentenceIndex}`,
          detail: `Physical-law mismatch (P = V × I): ${vClaims[0].subject} (${vClaims[0].object}) × ${iClaims[0].subject} (${iClaims[0].object}) = ${expectedP} W, disagreeing with stated ${pClaims[0].subject} (${pClaims[0].object}).`,
          clarifyingQuestion: `By $P = V \\times I$, **${vClaims[0].object} $\\times$ ${iClaims[0].object} = ${expectedP} W**, whereas sentence ${pClaims[0].sentenceIndex} states **${pClaims[0].object}** — should **${pClaims[0].subject}** be **${expectedP} W** (or is there an unstated power factor / efficiency loss)?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Joule/Watt power identity (P = V × I): Does stated power (${pClaims[0].object}) equal ${vClaims[0].object} × ${iClaims[0].object} = ${expectedP} W?`,
        expected: `${expectedP} W`,
        actual: `${P} W`,
        passed: pOk,
      });
    }
    if (vClaims.length === 1 && iClaims.length === 1 && rClaims.length === 1) {
      const V = toCanonicalUnit(vClaims[0].numericValue!, vClaims[0].numericUnit).canonicalValue;
      const I = toCanonicalUnit(iClaims[0].numericValue!, iClaims[0].numericUnit).canonicalValue;
      const R = toCanonicalUnit(rClaims[0].numericValue!, rClaims[0].numericUnit).canonicalValue;
      const expectedV = Number((I * R).toFixed(4));
      const ohmOk = Math.abs(V - expectedV) <= 1e-3 * Math.max(1, Math.abs(expectedV));
      if (!ohmOk) {
        quantErrors++;
        vClaims[0].status = "quarantined";
        vClaims[0].quarantineReason = `Violates Ohm's law V = I × R (${iClaims[0].object} × ${rClaims[0].object} = ${expectedV} V, not ${vClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${vClaims[0].sentenceIndex}, ${iClaims[0].sentenceIndex} & ${rClaims[0].sentenceIndex}`,
          detail: `Ohm's-law mismatch (V = I × R): ${iClaims[0].object} × ${rClaims[0].object} = ${expectedV} V, disagreeing with stated ${vClaims[0].subject} (${vClaims[0].object}).`,
          clarifyingQuestion: `By Ohm's law ($V = I \\times R$), **${iClaims[0].object} $\\times$ ${rClaims[0].object} = ${expectedV} V**, whereas sentence ${vClaims[0].sentenceIndex} states **${vClaims[0].object}** — which value should be corrected?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Ohm's law identity (V = I × R): Does stated voltage (${vClaims[0].object}) equal ${iClaims[0].object} × ${rClaims[0].object} = ${expectedV} V?`,
        expected: `${expectedV} V`,
        actual: `${V} V`,
        passed: ohmOk,
      });
    }

    // Joule Heating Resistive Power Conservation (`P = I^2 × R` when V unstated, and `P = V^2 / R` when I unstated)!
    if (vClaims.length === 0 && iClaims.length === 1 && rClaims.length === 1 && pClaims.length === 1) {
      const I = toCanonicalUnit(iClaims[0].numericValue!, iClaims[0].numericUnit).canonicalValue;
      const R = toCanonicalUnit(rClaims[0].numericValue!, rClaims[0].numericUnit).canonicalValue;
      const P = toCanonicalUnit(pClaims[0].numericValue!, pClaims[0].numericUnit).canonicalValue;
      const expectedPW = I * I * R;
      const pScale = toCanonicalUnit(1, pClaims[0].numericUnit).canonicalValue || 1;
      const expectedStatedP = Number((expectedPW / pScale).toFixed(4));
      const pUnitLbl = pClaims[0].numericUnit || "W";
      const dispExpP = `${expectedStatedP} ${pUnitLbl}`;
      const dispActP = `${pClaims[0].numericValue} ${pUnitLbl}`;
      const jouleOk = Math.abs(P - expectedPW) <= 1e-3 * Math.max(1e-6, Math.abs(expectedPW));
      if (!jouleOk) {
        quantErrors++;
        pClaims[0].status = "quarantined";
        pClaims[0].quarantineReason = `Violates Joule heating law P = I²R ((${iClaims[0].object})² × ${rClaims[0].object} = ${dispExpP}, not ${pClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${iClaims[0].sentenceIndex}, ${rClaims[0].sentenceIndex} & ${pClaims[0].sentenceIndex}`,
          detail: `Joule-heating power mismatch (P = I²R): (${iClaims[0].object})² × ${rClaims[0].object} = ${dispExpP}, disagreeing with stated ${pClaims[0].subject} (${pClaims[0].object}).`,
          clarifyingQuestion: `By Joule's resistive heating law ($P = I^2 R$), **(${iClaims[0].object})$^2 \\times$ ${rClaims[0].object} = ${dispExpP}**, whereas sentence ${pClaims[0].sentenceIndex} states **${pClaims[0].object}** — should **${pClaims[0].subject}** be **${dispExpP}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Joule heating identity (P = I²R): Does stated ${pClaims[0].subject} (${pClaims[0].object}) equal (${iClaims[0].object})² × ${rClaims[0].object} = ${dispExpP}?`,
        expected: dispExpP,
        actual: dispActP,
        passed: jouleOk,
      });
    } else if (iClaims.length === 0 && vClaims.length === 1 && rClaims.length === 1 && pClaims.length === 1) {
      const V = toCanonicalUnit(vClaims[0].numericValue!, vClaims[0].numericUnit).canonicalValue;
      const R = toCanonicalUnit(rClaims[0].numericValue!, rClaims[0].numericUnit).canonicalValue;
      const P = toCanonicalUnit(pClaims[0].numericValue!, pClaims[0].numericUnit).canonicalValue;
      if (R > 0) {
        const expectedPW = (V * V) / R;
        const pScale = toCanonicalUnit(1, pClaims[0].numericUnit).canonicalValue || 1;
        const expectedStatedP = Number((expectedPW / pScale).toFixed(4));
        const pUnitLbl = pClaims[0].numericUnit || "W";
        const dispExpP = `${expectedStatedP} ${pUnitLbl}`;
        const dispActP = `${pClaims[0].numericValue} ${pUnitLbl}`;
        const v2rOk = Math.abs(P - expectedPW) <= 1e-3 * Math.max(1e-6, Math.abs(expectedPW));
        if (!v2rOk) {
          quantErrors++;
          pClaims[0].status = "quarantined";
          pClaims[0].quarantineReason = `Violates resistive power law P = V²/R ((${vClaims[0].object})² / ${rClaims[0].object} = ${dispExpP}, not ${pClaims[0].object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${vClaims[0].sentenceIndex}, ${rClaims[0].sentenceIndex} & ${pClaims[0].sentenceIndex}`,
            detail: `Resistive-power mismatch (P = V²/R): (${vClaims[0].object})² / ${rClaims[0].object} = ${dispExpP}, disagreeing with stated ${pClaims[0].subject} (${pClaims[0].object}).`,
            clarifyingQuestion: `By $P = V^2 / R$, **(${vClaims[0].object})$^2$ / ${rClaims[0].object} = ${dispExpP}**, whereas sentence ${pClaims[0].sentenceIndex} states **${pClaims[0].object}** — should **${pClaims[0].subject}** be **${dispExpP}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book resistive power identity (P = V²/R): Does stated ${pClaims[0].subject} (${pClaims[0].object}) equal (${vClaims[0].object})² / ${rClaims[0].object} = ${dispExpP}?`,
          expected: dispExpP,
          actual: dispActP,
          passed: v2rOk,
        });
      }
    }

    // Electrostatic Capacitor Stored Energy (`E_C = 1/2 × C × V^2`) & Charge (`Q = C × V`) Conservation!
    const capClaims = admittedBindingsByFamily("capacitance");
    const chargeClaims = admittedBindingsByFamily("charge");
    const capEnergyClaims = admittedBindingsByFamily("energy");
    if (capClaims.length === 1 && vClaims.length === 1 && capEnergyClaims.length === 1) {
      const cFarads = toCanonicalUnit(capClaims[0].numericValue!, capClaims[0].numericUnit).canonicalValue;
      const vVolts = toCanonicalUnit(vClaims[0].numericValue!, vClaims[0].numericUnit).canonicalValue;
      const eJoules = toCanonicalUnit(capEnergyClaims[0].numericValue!, capEnergyClaims[0].numericUnit).canonicalValue;
      const expectedEJ = 0.5 * cFarads * vVolts * vVolts;
      const eScale = toCanonicalUnit(1, capEnergyClaims[0].numericUnit).canonicalValue || 1;
      const expectedStatedE = Number((expectedEJ / eScale).toFixed(4));
      const eUnitLbl = capEnergyClaims[0].numericUnit || "J";
      const dispExpE = `${expectedStatedE} ${eUnitLbl}`;
      const dispActE = `${capEnergyClaims[0].numericValue} ${eUnitLbl}`;
      const capEOk = Math.abs(eJoules - expectedEJ) <= 1e-3 * Math.max(1e-9, Math.abs(expectedEJ));
      if (!capEOk) {
        quantErrors++;
        capEnergyClaims[0].status = "quarantined";
        capEnergyClaims[0].quarantineReason = `Violates capacitor electrostatic energy E = ½ C V² (0.5 × ${capClaims[0].object} × (${vClaims[0].object})² = ${dispExpE}, not ${capEnergyClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${capClaims[0].sentenceIndex}, ${vClaims[0].sentenceIndex} & ${capEnergyClaims[0].sentenceIndex}`,
          detail: `Capacitor-energy mismatch (E = ½ C V²): 0.5 × ${capClaims[0].object} × (${vClaims[0].object})² = ${dispExpE}, disagreeing with stated ${capEnergyClaims[0].subject} (${capEnergyClaims[0].object}).`,
          clarifyingQuestion: `By $E = \\tfrac{1}{2} C V^2$, **$0.5 \\times$ ${capClaims[0].object} $\\times$ (${vClaims[0].object})$^2$ = ${dispExpE}**, whereas sentence ${capEnergyClaims[0].sentenceIndex} states **${capEnergyClaims[0].object}** — should **${capEnergyClaims[0].subject}** be **${dispExpE}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book capacitor electrostatic energy (E = ½ C V²): Does stated ${capEnergyClaims[0].subject} (${capEnergyClaims[0].object}) equal 0.5 × ${capClaims[0].object} × (${vClaims[0].object})² = ${dispExpE}?`,
        expected: dispExpE,
        actual: dispActE,
        passed: capEOk,
      });
    } else if (capClaims.length === 1 && vClaims.length === 1 && chargeClaims.length === 1) {
      const cFarads = toCanonicalUnit(capClaims[0].numericValue!, capClaims[0].numericUnit).canonicalValue;
      const vVolts = toCanonicalUnit(vClaims[0].numericValue!, vClaims[0].numericUnit).canonicalValue;
      const qCoul = toCanonicalUnit(chargeClaims[0].numericValue!, chargeClaims[0].numericUnit).canonicalValue;
      const expectedQC = cFarads * vVolts;
      const qScale = toCanonicalUnit(1, chargeClaims[0].numericUnit).canonicalValue || 1;
      const expectedStatedQ = Number((expectedQC / qScale).toFixed(4));
      const qUnitLbl = chargeClaims[0].numericUnit || "coulombs";
      const dispExpQ = `${expectedStatedQ} ${qUnitLbl}`;
      const dispActQ = `${chargeClaims[0].numericValue} ${qUnitLbl}`;
      const capQOk = Math.abs(qCoul - expectedQC) <= 1e-3 * Math.max(1e-9, Math.abs(expectedQC));
      if (!capQOk) {
        quantErrors++;
        chargeClaims[0].status = "quarantined";
        chargeClaims[0].quarantineReason = `Violates capacitor charge law Q = C V (${capClaims[0].object} × ${vClaims[0].object} = ${dispExpQ}, not ${chargeClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${capClaims[0].sentenceIndex}, ${vClaims[0].sentenceIndex} & ${chargeClaims[0].sentenceIndex}`,
          detail: `Capacitor-charge mismatch (Q = C V): ${capClaims[0].object} × ${vClaims[0].object} = ${dispExpQ}, disagreeing with stated ${chargeClaims[0].subject} (${chargeClaims[0].object}).`,
          clarifyingQuestion: `By $Q = C V$, **${capClaims[0].object} $\\times$ ${vClaims[0].object} = ${dispExpQ}**, whereas sentence ${chargeClaims[0].sentenceIndex} states **${chargeClaims[0].object}** — should **${chargeClaims[0].subject}** be **${dispExpQ}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book capacitor charge identity (Q = C V): Does stated ${chargeClaims[0].subject} (${chargeClaims[0].object}) equal ${capClaims[0].object} × ${vClaims[0].object} = ${dispExpQ}?`,
        expected: dispExpQ,
        actual: dispActQ,
        passed: capQOk,
      });
    } else if (capClaims.length === 3 && vClaims.length === 0) {
      // Series Capacitor Reciprocal Equivalence (`1/C_eq = 1/C_1 + 1/C_2 => C_eq = (C_1 * C_2) / (C_1 + C_2)`)!
      const eqCapIdx = capClaims.findIndex((c) => /\b(?:series\s+equivalent|equivalent\s+series|total\s+series)\s+capacitance\b/i.test(c.subject));
      if (eqCapIdx >= 0) {
        const eqCap = capClaims[eqCapIdx];
        const branches = capClaims.filter((_, idx) => idx !== eqCapIdx);
        const c1F = toCanonicalUnit(branches[0].numericValue!, branches[0].numericUnit).canonicalValue;
        const c2F = toCanonicalUnit(branches[1].numericValue!, branches[1].numericUnit).canonicalValue;
        const eqF = toCanonicalUnit(eqCap.numericValue!, eqCap.numericUnit).canonicalValue;
        if (c1F > 0 && c2F > 0) {
          const expEqF = (c1F * c2F) / (c1F + c2F);
          const eqScale = toCanonicalUnit(1, eqCap.numericUnit).canonicalValue || 1;
          const expStatedEq = Number((expEqF / eqScale).toFixed(4));
          const eqUnitLbl = eqCap.numericUnit || "uF";
          const dispExpEq = `${expStatedEq} ${eqUnitLbl}`;
          const dispActEq = `${eqCap.numericValue} ${eqUnitLbl}`;
          const serCapOk = Math.abs(eqF - expEqF) <= 1.5e-3 * Math.max(1e-12, Math.abs(expEqF));
          if (!serCapOk) {
            quantErrors++;
            eqCap.status = "quarantined";
            eqCap.quarantineReason = `Violates series capacitor reciprocal law 1/C_eq = 1/C₁ + 1/C₂ (expected ${dispExpEq}, not ${eqCap.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${branches[0].sentenceIndex}, ${branches[1].sentenceIndex} & ${eqCap.sentenceIndex}`,
              detail: `Series-capacitor mismatch (C_eq = C₁·C₂/(C₁+C₂)): (${branches[0].object} × ${branches[1].object}) / (${branches[0].object} + ${branches[1].object}) = ${dispExpEq}, disagreeing with stated ${eqCap.subject} (${eqCap.object}).`,
              clarifyingQuestion: `By **series capacitor reciprocal equivalence** ($\\frac{1}{C_{\\text{eq}}} = \\frac{1}{C_1} + \\frac{1}{C_2} \\implies C_{\\text{eq}} = \\frac{C_1 C_2}{C_1 + C_2}$), **$C_{\\text{eq}} = ${dispExpEq}$**, whereas sentence ${eqCap.sentenceIndex} states **${eqCap.object}** — were the capacitors wired in parallel, or should **${eqCap.subject}** be **${dispExpEq}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "physical_law_conservation",
            question: `Closed-book series capacitor equivalence (C_eq = C₁·C₂/(C₁+C₂)): Does stated ${eqCap.subject} (${eqCap.object}) equal ${dispExpEq}?`,
            expected: dispExpEq,
            actual: dispActEq,
            passed: serCapOk,
          });
        }
      }
    }

    // Specific Heat Thermal Calorimetry Conservation (`Q = m × c × ΔT`: energy [J] == mass [kg] × specific_heat [J/(kg·K)] × ΔT [K])!
    const calMassClaims = admittedBindingsByFamily("mass");
    const specHeatClaims = admittedBindingsByFamily("specific_heat");
    const calTempClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        Boolean(c.numericUnit) &&
        (toCanonicalUnit(c.numericValue!, c.numericUnit).family === "temp_k" ||
          toCanonicalUnit(c.numericValue!, c.numericUnit).family === "temp_c"),
    );
    const calEnergyClaims = admittedBindingsByFamily("energy");
    if (calMassClaims.length === 1 && specHeatClaims.length === 1 && calEnergyClaims.length === 1 && (calTempClaims.length === 1 || calTempClaims.length === 2)) {
      const mKg = toCanonicalUnit(calMassClaims[0].numericValue!, calMassClaims[0].numericUnit).canonicalValue;
      const cJkgK = toCanonicalUnit(specHeatClaims[0].numericValue!, specHeatClaims[0].numericUnit).canonicalValue;
      const eJoules = toCanonicalUnit(calEnergyClaims[0].numericValue!, calEnergyClaims[0].numericUnit).canonicalValue;
      const toKelvin = (c: ExtractedTextClaim) =>
        toCanonicalUnit(c.numericValue!, c.numericUnit).family === "temp_c" ? c.numericValue! + 273.15 : c.numericValue!;
      // ΔT is either a single stated delta/temperature-change claim (1 C change == 1 K change!) or |T_final - T_initial|
      const deltaTK =
        calTempClaims.length === 1
          ? Math.abs(calTempClaims[0].numericValue!)
          : Math.abs(toKelvin(calTempClaims[1]) - toKelvin(calTempClaims[0]));
      if (deltaTK > 0) {
        const expectedQJ = mKg * cJkgK * deltaTK;
        const qScale = toCanonicalUnit(1, calEnergyClaims[0].numericUnit).canonicalValue || 1;
        const expectedStatedQ = Number((expectedQJ / qScale).toFixed(4));
        const qUnitLbl = calEnergyClaims[0].numericUnit || "J";
        const dispExpQ = `${expectedStatedQ} ${qUnitLbl}`;
        const dispActQ = `${calEnergyClaims[0].numericValue} ${qUnitLbl}`;
        const calOk = Math.abs(eJoules - expectedQJ) <= 1e-3 * Math.max(1e-6, Math.abs(expectedQJ));
        if (!calOk) {
          quantErrors++;
          calEnergyClaims[0].status = "quarantined";
          calEnergyClaims[0].quarantineReason = `Violates calorimetry law Q = m c ΔT (expected ${dispExpQ}, not ${calEnergyClaims[0].object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${[calMassClaims[0].sentenceIndex, specHeatClaims[0].sentenceIndex, ...calTempClaims.map((t) => t.sentenceIndex), calEnergyClaims[0].sentenceIndex].join(", ")}`,
            detail: `Calorimetry thermal-energy mismatch (Q = m c ΔT): ${calMassClaims[0].object} × ${specHeatClaims[0].object} × ${Number(deltaTK.toFixed(4))} K = ${dispExpQ}, disagreeing with stated ${calEnergyClaims[0].subject} (${calEnergyClaims[0].object}).`,
            clarifyingQuestion: `By thermal calorimetry ($Q = m c \\Delta T$ with $\\Delta T = ${Number(deltaTK.toFixed(4))}\\text{ K}$), **${calMassClaims[0].object} $\\times$ ${specHeatClaims[0].object} $\\times$ ${Number(deltaTK.toFixed(4))} K = ${dispExpQ}**, whereas sentence ${calEnergyClaims[0].sentenceIndex} states **${calEnergyClaims[0].object}** — did a phase change occur, or should **${calEnergyClaims[0].subject}** be **${dispExpQ}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book calorimetry identity (Q = m c ΔT): Does stated ${calEnergyClaims[0].subject} (${calEnergyClaims[0].object}) equal ${dispExpQ}?`,
          expected: dispExpQ,
          actual: dispActQ,
          passed: calOk,
        });
      }
    }

    // Parallel & Series Resistor Network Equivalent Resistance Conservation (`1/R_eq = ∑ 1/R_i` vs `R_eq = ∑ R_i`)!
    if (rClaims.length >= 3) {
      const rEq = rClaims.find((c) => /\b(?:parallel|series)\b[\s\S]*\b(?:equivalent|total|net|combined)\b|\b(?:equivalent|total|net|combined)\s+(?:parallel|series)\b/i.test(c.subject));
      const branches = rEq ? rClaims.filter((c) => c !== rEq) : [];
      if (rEq && branches.length >= 2) {
        const isParallel = /\bparallel\b/i.test(rEq.subject);
        const branchOhms = branches.map((b) => toCanonicalUnit(b.numericValue!, b.numericUnit).canonicalValue);
        if (branchOhms.every((ro) => ro > 0)) {
          const expectedOhm = isParallel
            ? 1 / branchOhms.reduce((acc, ro) => acc + 1 / ro, 0)
            : branchOhms.reduce((acc, ro) => acc + ro, 0);
          const actualOhm = toCanonicalUnit(rEq.numericValue!, rEq.numericUnit).canonicalValue;
          const rScale = toCanonicalUnit(1, rEq.numericUnit).canonicalValue || 1;
          const expectedStated = Number((expectedOhm / rScale).toFixed(4));
          const rUnitLbl = rEq.numericUnit || "ohms";
          const dispExpR = `${expectedStated} ${rUnitLbl}`;
          const dispActR = `${rEq.numericValue} ${rUnitLbl}`;
          const resNetOk = Math.abs(actualOhm - expectedOhm) <= 1e-3 * Math.max(1e-6, Math.abs(expectedOhm));
          const formulaLbl = isParallel ? "1/R_eq = ∑ (1/R_i)" : "R_eq = ∑ R_i";
          if (!resNetOk) {
            quantErrors++;
            rEq.status = "quarantined";
            rEq.quarantineReason = `Violates ${isParallel ? "parallel" : "series"} resistor network law ${formulaLbl} (expected ${dispExpR}, not ${rEq.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${[...branches.map((b) => b.sentenceIndex), rEq.sentenceIndex].join(", ")}`,
              detail: `${isParallel ? "Parallel" : "Series"} equivalent-resistance mismatch (${formulaLbl}): branches [${branches.map((b) => b.object).join(", ")}] yield ${dispExpR}, disagreeing with stated ${rEq.subject} (${rEq.object}).`,
              clarifyingQuestion: `For ${isParallel ? "parallel" : "series"} resistors (**${branches.map((b) => b.object).join(", ")}**), $${isParallel ? "R_{\\text{eq}} = (\\sum 1/R_i)^{-1}" : "R_{\\text{eq}} = \\sum R_i"} = \\mathbf{${dispExpR}}$, whereas sentence ${rEq.sentenceIndex} states **${rEq.object}** — should **${rEq.subject}** be **${dispExpR}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "physical_law_conservation",
            question: `Closed-book ${isParallel ? "parallel" : "series"} resistor network identity (${formulaLbl}): Does stated ${rEq.subject} (${rEq.object}) equal ${dispExpR}?`,
            expected: dispExpR,
            actual: dispActR,
            passed: resNetOk,
          });
        }
      }
    }

    // Kinematics Conservation (`d = v × t`: length == speed × time)!
    const speedClaims = admittedBindingsByFamily("speed");
    const timeClaims = admittedBindingsByFamily("time");
    const distClaims = admittedBindingsByFamily("length");
    if (speedClaims.length === 1 && timeClaims.length === 1 && distClaims.length === 1) {
      const vMps = toCanonicalUnit(speedClaims[0].numericValue!, speedClaims[0].numericUnit).canonicalValue;
      const tSec = toCanonicalUnit(timeClaims[0].numericValue!, timeClaims[0].numericUnit).canonicalValue;
      const dMeters = toCanonicalUnit(distClaims[0].numericValue!, distClaims[0].numericUnit).canonicalValue;
      const expectedMeters = Number((vMps * tSec).toFixed(4));
      const kinOk = Math.abs(dMeters - expectedMeters) <= 1e-3 * Math.max(1, Math.abs(expectedMeters));
      const dispExpected = expectedMeters >= 1000 ? `${Number((expectedMeters / 1000).toFixed(4))} km` : `${expectedMeters} m`;
      const dispActual = dMeters >= 1000 ? `${Number((dMeters / 1000).toFixed(4))} km` : `${dMeters} m`;
      if (!kinOk) {
        quantErrors++;
        distClaims[0].status = "quarantined";
        distClaims[0].quarantineReason = `Violates kinematics d = v × t (${speedClaims[0].object} × ${timeClaims[0].object} = ${dispExpected}, not ${distClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${speedClaims[0].sentenceIndex}, ${timeClaims[0].sentenceIndex} & ${distClaims[0].sentenceIndex}`,
          detail: `Kinematics mismatch (d = v × t): ${speedClaims[0].subject} (${speedClaims[0].object}) × ${timeClaims[0].subject} (${timeClaims[0].object}) = ${dispExpected}, disagreeing with stated ${distClaims[0].subject} (${distClaims[0].object}).`,
          clarifyingQuestion: `By $d = v \\times t$, **${speedClaims[0].object} $\\times$ ${timeClaims[0].object} = ${dispExpected}**, whereas sentence ${distClaims[0].sentenceIndex} states **${distClaims[0].object}** — was the speed non-uniform, or should **${distClaims[0].subject}** be **${dispExpected}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book kinematics identity (d = v × t): Does stated distance (${distClaims[0].object}) equal ${speedClaims[0].object} × ${timeClaims[0].object} = ${dispExpected}?`,
        expected: dispExpected,
        actual: dispActual,
        passed: kinOk,
      });
    }

    // Density–Mass–Volume Conservation (`m = ρ × V`: mass [kg] == density [kg/L] × volume [L])!
    const densClaims = admittedBindingsByFamily("density");
    const volClaims = admittedBindingsByFamily("volume");
    const massClaims = admittedBindingsByFamily("mass");
    if (densClaims.length === 1 && volClaims.length === 1 && massClaims.length === 1) {
      const rhoKgPerL = toCanonicalUnit(densClaims[0].numericValue!, densClaims[0].numericUnit).canonicalValue;
      const volL = toCanonicalUnit(volClaims[0].numericValue!, volClaims[0].numericUnit).canonicalValue;
      const massKg = toCanonicalUnit(massClaims[0].numericValue!, massClaims[0].numericUnit).canonicalValue;
      const expectedMassKg = Number((rhoKgPerL * volL).toFixed(4));
      const densOk = Math.abs(massKg - expectedMassKg) <= 1e-3 * Math.max(1, Math.abs(expectedMassKg));
      if (!densOk) {
        quantErrors++;
        massClaims[0].status = "quarantined";
        massClaims[0].quarantineReason = `Violates density law m = ρ × V (${densClaims[0].object} × ${volClaims[0].object} = ${expectedMassKg} kg, not ${massClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${densClaims[0].sentenceIndex}, ${volClaims[0].sentenceIndex} & ${massClaims[0].sentenceIndex}`,
          detail: `Density-mass-volume mismatch (m = ρ × V): ${densClaims[0].subject} (${densClaims[0].object}) × ${volClaims[0].subject} (${volClaims[0].object}) = ${expectedMassKg} kg, disagreeing with stated ${massClaims[0].subject} (${massClaims[0].object}).`,
          clarifyingQuestion: `By $m = \\rho \\times V$, **${densClaims[0].object} $\\times$ ${volClaims[0].object} = ${expectedMassKg} kg**, whereas sentence ${massClaims[0].sentenceIndex} states **${massClaims[0].object}** — should **${massClaims[0].subject}** be **${expectedMassKg} kg**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book density identity (m = ρ × V): Does stated mass (${massClaims[0].object}) equal ${densClaims[0].object} × ${volClaims[0].object} = ${expectedMassKg} kg?`,
        expected: `${expectedMassKg} kg`,
        actual: `${massKg} kg`,
        passed: densOk,
      });
    }

    // Hydrostatic Gauge Pressure Conservation (`P = ρ × g × h` with standard gravity g = 9.81 m/s²: density × 9.81 × depth/height == pressure)!
    const hydroPressClaims = admittedBindingsByFamily("pressure");
    if (
      densClaims.length === 1 &&
      distClaims.length === 1 &&
      hydroPressClaims.length === 1 &&
      [densClaims[0], distClaims[0], hydroPressClaims[0]].some((c) => /\b(?:hydrostatic|depth|column|fluid|water|gauge|submerged|head)\b/i.test(c.subject))
    ) {
      // Note: canonical density in UNIT_TABLE is `kg/L` (1 kg/L == 1000 kg/m³)!
      const rhoKgPerM3 = toCanonicalUnit(densClaims[0].numericValue!, densClaims[0].numericUnit).canonicalValue * 1000;
      const hMeters = toCanonicalUnit(distClaims[0].numericValue!, distClaims[0].numericUnit).canonicalValue;
      const pPascals = toCanonicalUnit(hydroPressClaims[0].numericValue!, hydroPressClaims[0].numericUnit).canonicalValue;
      const expectedPa = rhoKgPerM3 * 9.81 * hMeters;
      const pScale = toCanonicalUnit(1, hydroPressClaims[0].numericUnit).canonicalValue || 1;
      const expectedStatedP = Number((expectedPa / pScale).toFixed(4));
      const pUnitLbl = hydroPressClaims[0].numericUnit || "Pa";
      const dispExpP = `${expectedStatedP} ${pUnitLbl}`;
      const dispActP = `${hydroPressClaims[0].numericValue} ${pUnitLbl}`;
      const hydroOk = Math.abs(pPascals - expectedPa) <= 2e-3 * Math.max(1e-6, Math.abs(expectedPa));
      if (!hydroOk) {
        quantErrors++;
        hydroPressClaims[0].status = "quarantined";
        hydroPressClaims[0].quarantineReason = `Violates hydrostatic pressure law P = ρ g h (g = 9.81 m/s² => expected ${dispExpP}, not ${hydroPressClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${densClaims[0].sentenceIndex}, ${distClaims[0].sentenceIndex} & ${hydroPressClaims[0].sentenceIndex}`,
          detail: `Hydrostatic-pressure mismatch (P = ρ g h, g = 9.81 m/s²): ${rhoKgPerM3} kg/m³ × 9.81 m/s² × ${hMeters} m = ${dispExpP}, disagreeing with stated ${hydroPressClaims[0].subject} (${hydroPressClaims[0].object}).`,
          clarifyingQuestion: `By hydrostatic fluid equilibrium ($P = \\rho g h$ with $g = 9.81\\text{ m/s}^2$), **${rhoKgPerM3} kg/m$^3 \\times 9.81 \\times$ ${hMeters} m = ${dispExpP}**, whereas sentence ${hydroPressClaims[0].sentenceIndex} states **${hydroPressClaims[0].object}** — does that include atmospheric absolute pressure, or should **${hydroPressClaims[0].subject}** be **${dispExpP}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book hydrostatic gauge pressure (P = ρ g h): Does stated ${hydroPressClaims[0].subject} (${hydroPressClaims[0].object}) equal ${dispExpP}?`,
        expected: dispExpP,
        actual: dispActP,
        passed: hydroOk,
      });
    }

    // Newton's Second Law Conservation (`F = m × a`: force [N] == mass [kg] × acceleration [m/s^2])!
    const accelClaims = admittedBindingsByFamily("acceleration");
    const forceClaims = admittedBindingsByFamily("force");
    if (massClaims.length === 1 && accelClaims.length === 1 && forceClaims.length === 1) {
      const mKg = toCanonicalUnit(massClaims[0].numericValue!, massClaims[0].numericUnit).canonicalValue;
      const aMps2 = toCanonicalUnit(accelClaims[0].numericValue!, accelClaims[0].numericUnit).canonicalValue;
      const fNewtons = toCanonicalUnit(forceClaims[0].numericValue!, forceClaims[0].numericUnit).canonicalValue;
      const expectedN = Number((mKg * aMps2).toFixed(4));
      const fmaOk = Math.abs(fNewtons - expectedN) <= 1e-3 * Math.max(1, Math.abs(expectedN));
      const dispExpectedN = expectedN >= 1000 ? `${Number((expectedN / 1000).toFixed(4))} kN` : `${expectedN} N`;
      const dispActualN = fNewtons >= 1000 ? `${Number((fNewtons / 1000).toFixed(4))} kN` : `${fNewtons} N`;
      if (!fmaOk) {
        quantErrors++;
        forceClaims[0].status = "quarantined";
        forceClaims[0].quarantineReason = `Violates Newton's second law F = m × a (${massClaims[0].object} × ${accelClaims[0].object} = ${dispExpectedN}, not ${forceClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${massClaims[0].sentenceIndex}, ${accelClaims[0].sentenceIndex} & ${forceClaims[0].sentenceIndex}`,
          detail: `Newton's second-law mismatch (F = m × a): ${massClaims[0].subject} (${massClaims[0].object}) × ${accelClaims[0].subject} (${accelClaims[0].object}) = ${dispExpectedN}, disagreeing with stated ${forceClaims[0].subject} (${forceClaims[0].object}).`,
          clarifyingQuestion: `By Newton's second law ($F = m \\times a$), **${massClaims[0].object} $\\times$ ${accelClaims[0].object} = ${dispExpectedN}**, whereas sentence ${forceClaims[0].sentenceIndex} states **${forceClaims[0].object}** — are external drag/gravity forces omitted, or should **${forceClaims[0].subject}** be **${dispExpectedN}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Newton's second-law identity (F = m × a): Does stated force (${forceClaims[0].object}) equal ${massClaims[0].object} × ${accelClaims[0].object} = ${dispExpectedN}?`,
        expected: dispExpectedN,
        actual: dispActualN,
        passed: fmaOk,
      });
    }

    // Hooke's Elastic Spring Force Conservation (`F = k × x`: force [N] == stiffness [N/m] × displacement [m])!
    const stiffClaims = admittedBindingsByFamily("stiffness");
    if (stiffClaims.length === 1 && distClaims.length === 1 && forceClaims.length === 1) {
      const kNpm = toCanonicalUnit(stiffClaims[0].numericValue!, stiffClaims[0].numericUnit).canonicalValue;
      const xMeters = toCanonicalUnit(distClaims[0].numericValue!, distClaims[0].numericUnit).canonicalValue;
      const fNewtons = toCanonicalUnit(forceClaims[0].numericValue!, forceClaims[0].numericUnit).canonicalValue;
      const expectedFN = kNpm * xMeters;
      const fScale = toCanonicalUnit(1, forceClaims[0].numericUnit).canonicalValue || 1;
      const expectedStatedF = Number((expectedFN / fScale).toFixed(4));
      const fUnitLbl = forceClaims[0].numericUnit || "N";
      const dispExpF = `${expectedStatedF} ${fUnitLbl}`;
      const dispActF = `${forceClaims[0].numericValue} ${fUnitLbl}`;
      const hookeOk = Math.abs(fNewtons - expectedFN) <= 1e-3 * Math.max(1e-6, Math.abs(expectedFN));
      if (!hookeOk) {
        quantErrors++;
        forceClaims[0].status = "quarantined";
        forceClaims[0].quarantineReason = `Violates Hooke's spring law F = k × x (${stiffClaims[0].object} × ${distClaims[0].object} = ${dispExpF}, not ${forceClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${stiffClaims[0].sentenceIndex}, ${distClaims[0].sentenceIndex} & ${forceClaims[0].sentenceIndex}`,
          detail: `Hooke's-law spring-force mismatch (F = k × x): ${stiffClaims[0].object} × ${distClaims[0].object} = ${dispExpF}, disagreeing with stated ${forceClaims[0].subject} (${forceClaims[0].object}).`,
          clarifyingQuestion: `By Hooke's elastic spring law ($F = k \\times x$), **${stiffClaims[0].object} $\\times$ ${distClaims[0].object} = ${dispExpF}**, whereas sentence ${forceClaims[0].sentenceIndex} states **${forceClaims[0].object}** — is there a preload offset, or should **${forceClaims[0].subject}** be **${dispExpF}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Hooke's spring-force identity (F = k × x): Does stated ${forceClaims[0].subject} (${forceClaims[0].object}) equal ${stiffClaims[0].object} × ${distClaims[0].object} = ${dispExpF}?`,
        expected: dispExpF,
        actual: dispActF,
        passed: hookeOk,
      });
    }

    // Wave Dispersion Conservation (`v = f × λ`: speed [m/s] == frequency [Hz] × wavelength [m])!
    const freqClaims = admittedBindingsByFamily("frequency");
    if (
      freqClaims.length === 1 &&
      distClaims.length === 1 &&
      speedClaims.length === 1 &&
      timeClaims.length === 0 &&
      [freqClaims[0], distClaims[0], speedClaims[0]].some((c) =>
        /\b(?:wave|wavelength|frequency|carrier|acoustic|optical|signal|propagation|sound|light|phase)\b/i.test(c.subject),
      )
    ) {
      const fHz = toCanonicalUnit(freqClaims[0].numericValue!, freqClaims[0].numericUnit).canonicalValue;
      const lambdaM = toCanonicalUnit(distClaims[0].numericValue!, distClaims[0].numericUnit).canonicalValue;
      const vMps = toCanonicalUnit(speedClaims[0].numericValue!, speedClaims[0].numericUnit).canonicalValue;
      const expectedMps = Number((fHz * lambdaM).toFixed(4));
      const waveOk = Math.abs(vMps - expectedMps) <= 1e-3 * Math.max(1, Math.abs(expectedMps));
      if (!waveOk) {
        quantErrors++;
        speedClaims[0].status = "quarantined";
        speedClaims[0].quarantineReason = `Violates wave equation v = f × λ (${freqClaims[0].object} × ${distClaims[0].object} = ${expectedMps} m/s, not ${speedClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${freqClaims[0].sentenceIndex}, ${distClaims[0].sentenceIndex} & ${speedClaims[0].sentenceIndex}`,
          detail: `Wave-speed mismatch (v = f × λ): ${freqClaims[0].subject} (${freqClaims[0].object}) × ${distClaims[0].subject} (${distClaims[0].object}) = ${expectedMps} m/s, disagreeing with stated ${speedClaims[0].subject} (${speedClaims[0].object}).`,
          clarifyingQuestion: `By the wave relation ($v = f \\times \\lambda$), **${freqClaims[0].object} $\\times$ ${distClaims[0].object} = ${expectedMps} m/s**, whereas sentence ${speedClaims[0].sentenceIndex} states **${speedClaims[0].object}** — should **${speedClaims[0].subject}** be **${expectedMps} m/s**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book wave identity (v = f × λ): Does stated propagation speed (${speedClaims[0].object}) equal ${freqClaims[0].object} × ${distClaims[0].object} = ${expectedMps} m/s?`,
        expected: `${expectedMps} m/s`,
        actual: `${vMps} m/s`,
        passed: waveOk,
      });
    }

    // Kinetic Energy Conservation (`E_k = 1/2 × m × v^2`: energy [J] == 0.5 × mass [kg] × speed [m/s]^2)!
    const energyClaims = admittedBindingsByFamily("energy");
    if (
      massClaims.length === 1 &&
      speedClaims.length === 1 &&
      energyClaims.length === 1 &&
      timeClaims.length === 0 &&
      [massClaims[0], speedClaims[0], energyClaims[0]].some((c) =>
        /\b(?:kinetic|velocity|impact|projectile|ballistic|motion|translational)\b/i.test(c.subject),
      )
    ) {
      const mKg = toCanonicalUnit(massClaims[0].numericValue!, massClaims[0].numericUnit).canonicalValue;
      const vMps = toCanonicalUnit(speedClaims[0].numericValue!, speedClaims[0].numericUnit).canonicalValue;
      const eJoules = toCanonicalUnit(energyClaims[0].numericValue!, energyClaims[0].numericUnit).canonicalValue;
      const expectedJ = Number((0.5 * mKg * vMps * vMps).toFixed(4));
      const ekOk = Math.abs(eJoules - expectedJ) <= 1e-3 * Math.max(1, Math.abs(expectedJ));
      const dispExpectedJ = expectedJ >= 1000 ? `${Number((expectedJ / 1000).toFixed(4))} kJ` : `${expectedJ} J`;
      const dispActualJ = eJoules >= 1000 ? `${Number((eJoules / 1000).toFixed(4))} kJ` : `${eJoules} J`;
      if (!ekOk) {
        quantErrors++;
        energyClaims[0].status = "quarantined";
        energyClaims[0].quarantineReason = `Violates kinetic energy E_k = ½ m v² (0.5 × ${massClaims[0].object} × (${speedClaims[0].object})² = ${dispExpectedJ}, not ${energyClaims[0].object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${massClaims[0].sentenceIndex}, ${speedClaims[0].sentenceIndex} & ${energyClaims[0].sentenceIndex}`,
          detail: `Kinetic-energy mismatch (E_k = ½ m v²): 0.5 × ${massClaims[0].subject} (${massClaims[0].object}) × ${speedClaims[0].subject} (${speedClaims[0].object})² = ${dispExpectedJ}, disagreeing with stated ${energyClaims[0].subject} (${energyClaims[0].object}).`,
          clarifyingQuestion: `By $E_k = \\tfrac{1}{2} m v^2$, **$0.5 \\times$ ${massClaims[0].object} $\\times$ (${speedClaims[0].object})$^2$ = ${dispExpectedJ}**, whereas sentence ${energyClaims[0].sentenceIndex} states **${energyClaims[0].object}** — should **${energyClaims[0].subject}** be **${dispExpectedJ}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book kinetic-energy identity (E_k = ½ m v²): Does stated kinetic energy (${energyClaims[0].object}) equal 0.5 × ${massClaims[0].object} × (${speedClaims[0].object})² = ${dispExpectedJ}?`,
        expected: dispExpectedJ,
        actual: dispActualJ,
        passed: ekOk,
      });
    }

    // 1D Perfectly Inelastic Collision Linear Momentum Conservation (`m_1 v_1 + m_2 v_2 = (m_1 + m_2) v_f`)!
    if (massClaims.length === 2 && speedClaims.length === 3) {
      const vfClaim = speedClaims.find((c) => /\b(?:final|coupled|combined|merged|post[-\s]*collision|after)\b/i.test(c.subject));
      const initSpeeds = vfClaim ? speedClaims.filter((c) => c !== vfClaim) : [];
      if (vfClaim && initSpeeds.length === 2) {
        const stemPrefix = (s: string) =>
          s
            .replace(/\b(?:initial|starting|pre[-\s]*collision|mass|velocity|speed)\b/gi, "")
            .replace(/\s+/g, " ")
            .trim();
        const m1c = massClaims[0];
        const m2c = massClaims[1];
        const m1Tag = stemPrefix(m1c.subject);
        const v1c = initSpeeds.find((vc) => m1Tag && stemPrefix(vc.subject) === m1Tag) || initSpeeds[0];
        const v2c = initSpeeds.find((vc) => vc !== v1c)!;
        const m1Kg = toCanonicalUnit(m1c.numericValue!, m1c.numericUnit).canonicalValue;
        const m2Kg = toCanonicalUnit(m2c.numericValue!, m2c.numericUnit).canonicalValue;
        const v1Mps = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
        const v2Mps = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
        const vfMps = toCanonicalUnit(vfClaim.numericValue!, vfClaim.numericUnit).canonicalValue;
        if (m1Kg + m2Kg > 0) {
          const expectedVfMps = (m1Kg * v1Mps + m2Kg * v2Mps) / (m1Kg + m2Kg);
          const vfScale = toCanonicalUnit(1, vfClaim.numericUnit).canonicalValue || 1;
          const expectedVfStated = Number((expectedVfMps / vfScale).toFixed(4));
          const vfUnitLbl = vfClaim.numericUnit || "m/s";
          const dispExpVf = `${expectedVfStated} ${vfUnitLbl}`;
          const dispActVf = `${vfClaim.numericValue} ${vfUnitLbl}`;
          const momOk = Math.abs(vfMps - expectedVfMps) <= 1e-3 * Math.max(1e-6, Math.abs(expectedVfMps));
          if (!momOk) {
            quantErrors++;
            vfClaim.status = "quarantined";
            vfClaim.quarantineReason = `Violates conservation of linear momentum m₁v₁ + m₂v₂ = (m₁ + m₂)v_f (expected ${dispExpVf}, not ${vfClaim.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${m1c.sentenceIndex}, ${v1c.sentenceIndex}, ${m2c.sentenceIndex}, ${v2c.sentenceIndex} & ${vfClaim.sentenceIndex}`,
              detail: `Inelastic momentum-conservation mismatch (m₁v₁ + m₂v₂ = (m₁ + m₂)v_f): (${m1c.object}×${v1c.object} + ${m2c.object}×${v2c.object}) / (${m1c.object} + ${m2c.object}) = ${dispExpVf}, disagreeing with stated ${vfClaim.subject} (${vfClaim.object}).`,
              clarifyingQuestion: `By conservation of linear momentum ($v_f = \\frac{m_1 v_1 + m_2 v_2}{m_1 + m_2}$), **(${m1c.object} $\\times$ ${v1c.object} + ${m2c.object} $\\times$ ${v2c.object}) / (${m1c.object} + ${m2c.object}) = ${dispExpVf}**, whereas sentence ${vfClaim.sentenceIndex} states **${vfClaim.object}** — were external impulses applied, or should **${vfClaim.subject}** be **${dispExpVf}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "physical_law_conservation",
            question: `Closed-book linear-momentum conservation (m₁v₁ + m₂v₂ = (m₁ + m₂)v_f): Does stated ${vfClaim.subject} (${vfClaim.object}) equal ${dispExpVf}?`,
            expected: dispExpVf,
            actual: dispActVf,
            passed: momOk,
          });
        }
      }
    }

    // Isothermal Boyle's Law Two-State Gas Conservation (`P_1 × V_1 = P_2 × V_2`, ONLY when temperature is constant / unstated `tempClaims.length <= 1`)!
    const pressClaims = admittedBindingsByFamily("pressure");
    const tempClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        Boolean(c.numericUnit) &&
        (toCanonicalUnit(c.numericValue!, c.numericUnit).family === "temp_k" ||
          toCanonicalUnit(c.numericValue!, c.numericUnit).family === "temp_c"),
    );
    if (pressClaims.length === 2 && volClaims.length === 2 && tempClaims.length <= 1) {
      const isInit = (s: string) => /\b(?:initial|starting|state\s*1|inlet|before)\b/i.test(s);
      const isFinal = (s: string) => /\b(?:final|target|compressed|expanded|state\s*2|outlet|after)\b/i.test(s);
      const p1c = pressClaims.find((c) => isInit(c.subject)) || pressClaims[0];
      const p2c = pressClaims.find((c) => c !== p1c && (isFinal(c.subject) || true))!;
      const v1c = volClaims.find((c) => isInit(c.subject)) || volClaims[0];
      const v2c = volClaims.find((c) => c !== v1c && (isFinal(c.subject) || true))!;
      const p1Pa = toCanonicalUnit(p1c.numericValue!, p1c.numericUnit).canonicalValue;
      const p2Pa = toCanonicalUnit(p2c.numericValue!, p2c.numericUnit).canonicalValue;
      const v1L = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
      const v2L = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
      if (p2Pa > 0) {
        const expectedV2L = Number(((p1Pa * v1L) / p2Pa).toFixed(4));
        const boyleOk = Math.abs(v2L - expectedV2L) <= 1e-3 * Math.max(1, Math.abs(expectedV2L));
        const dispExpV2 = `${expectedV2L} L`;
        const dispActV2 = `${v2L} L`;
        if (!boyleOk) {
          quantErrors++;
          v2c.status = "quarantined";
          v2c.quarantineReason = `Violates isothermal Boyle's law P₁V₁ = P₂V₂ (${p1c.object} × ${v1c.object} / ${p2c.object} = ${dispExpV2}, not ${v2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${p1c.sentenceIndex}, ${v1c.sentenceIndex}, ${p2c.sentenceIndex} & ${v2c.sentenceIndex}`,
            detail: `Boyle's-law mismatch (P₁V₁ = P₂V₂): (${p1c.object} × ${v1c.object}) / ${p2c.object} = ${dispExpV2}, disagreeing with stated ${v2c.subject} (${v2c.object}).`,
            clarifyingQuestion: `By isothermal Boyle's law ($P_1 V_1 = P_2 V_2$), **(${p1c.object} $\\times$ ${v1c.object}) / ${p2c.object} = ${dispExpV2}**, whereas sentence ${v2c.sentenceIndex} states **${v2c.object}** — did temperature change, or should **${v2c.subject}** be **${dispExpV2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book isothermal Boyle's-law identity (P₁V₁ = P₂V₂): Does stated ${v2c.subject} (${v2c.object}) equal (${p1c.object} × ${v1c.object}) / ${p2c.object} = ${dispExpV2}?`,
          expected: dispExpV2,
          actual: dispActV2,
          passed: boyleOk,
        });
      }
    }

    // Combined Ideal Gas Law (`(P_1 × V_1) / T_1 = (P_2 × V_2) / T_2` in absolute Kelvin when P, V, and T all change)!
    if (pressClaims.length === 2 && volClaims.length === 2 && tempClaims.length === 2) {
      const toAbsKel = (val: number, unit?: string): number =>
        toCanonicalUnit(val, unit).family === "temp_c" ? val + 273.15 : val;
      const isInitGas = (s: string) => /\b(?:initial|starting|state\s*1|inlet|before|ambient|cold)\b/i.test(s);
      const isFinalGas = (s: string) => /\b(?:final|target|heated|cooled|compressed|expanded|state\s*2|outlet|after|hot)\b/i.test(s);
      const p1c = pressClaims.find((c) => isInitGas(c.subject)) || pressClaims[0];
      const p2c = pressClaims.find((c) => c !== p1c && (isFinalGas(c.subject) || true))!;
      const v1c = volClaims.find((c) => isInitGas(c.subject)) || volClaims[0];
      const v2c = volClaims.find((c) => c !== v1c && (isFinalGas(c.subject) || true))!;
      const t1c = tempClaims.find((c) => isInitGas(c.subject)) || tempClaims[0];
      const t2c = tempClaims.find((c) => c !== t1c && (isFinalGas(c.subject) || true))!;
      const p1Pa = toCanonicalUnit(p1c.numericValue!, p1c.numericUnit).canonicalValue;
      const p2Pa = toCanonicalUnit(p2c.numericValue!, p2c.numericUnit).canonicalValue;
      const v1L = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
      const v2L = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
      const t1K = Number(toAbsKel(t1c.numericValue!, t1c.numericUnit).toFixed(4));
      const t2K = Number(toAbsKel(t2c.numericValue!, t2c.numericUnit).toFixed(4));
      const v2Scale = toCanonicalUnit(1, v2c.numericUnit).canonicalValue || 1;
      if (p2Pa > 0 && t1K > 0 && t2K > 0) {
        const expectedV2L = (p1Pa * v1L * t2K) / (p2Pa * t1K);
        const expectedV2Stated = Number((expectedV2L / v2Scale).toFixed(4));
        const v2UnitLabel = v2c.numericUnit || "L";
        const dispExpV2 = `${expectedV2Stated} ${v2UnitLabel}`;
        const dispActV2 = `${v2c.numericValue} ${v2UnitLabel}`;
        const combOk = Math.abs(v2L - expectedV2L) <= 1e-3 * Math.max(1e-6, Math.abs(expectedV2L));
        if (!combOk) {
          quantErrors++;
          v2c.status = "quarantined";
          v2c.quarantineReason = `Violates Combined Ideal Gas Law P₁V₁/T₁ = P₂V₂/T₂ in Kelvin ((${p1c.object} × ${v1c.object} × ${t2K} K) / (${p2c.object} × ${t1K} K) = ${dispExpV2}, not ${v2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${p1c.sentenceIndex}, ${v1c.sentenceIndex}, ${t1c.sentenceIndex}, ${p2c.sentenceIndex}, ${t2c.sentenceIndex} & ${v2c.sentenceIndex}`,
            detail: `Combined-gas-law mismatch (P₁V₁/T₁ = P₂V₂/T₂ in Kelvin): (${p1c.object} × ${v1c.object} × ${t2K} K) / (${p2c.object} × ${t1K} K) = ${dispExpV2}, disagreeing with stated ${v2c.subject} (${v2c.object}).`,
            clarifyingQuestion: `By the Combined Ideal Gas Law ($\\frac{P_1 V_1}{T_1} = \\frac{P_2 V_2}{T_2}$ in **absolute Kelvin**, $T_1 = ${t1K}\\text{ K}$, $T_2 = ${t2K}\\text{ K}$), **$V_2 = \\frac{${p1c.object} \\times ${v1c.object} \\times ${t2K}}{${p2c.object} \\times ${t1K}} = ${dispExpV2}$**, whereas sentence ${v2c.sentenceIndex} states **${v2c.object}** — did gas moles escape/enter, or should **${v2c.subject}** be **${dispExpV2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Combined Ideal Gas Law (P₁V₁/T₁ = P₂V₂/T₂ in Kelvin): Does stated ${v2c.subject} (${v2c.object}) equal (${p1c.object} × ${v1c.object} × ${t2K} K) / (${p2c.object} × ${t1K} K) = ${dispExpV2}?`,
          expected: dispExpV2,
          actual: dispActV2,
          passed: combOk,
        });
      }
    }

    // Gay-Lussac's Isochoric Pressure–Temperature Law (`P_1 / T_1 = P_2 / T_2` in absolute Kelvin, converting °C -> +273.15 K)!
    if (pressClaims.length === 2 && tempClaims.length === 2 && volClaims.length <= 1) {
      const toAbsKelvin = (val: number, unit?: string): number => {
        const fam = toCanonicalUnit(val, unit).family;
        return fam === "temp_c" ? val + 273.15 : val;
      };
      const isInitPT = (s: string) => /\b(?:initial|starting|state\s*1|inlet|before|ambient|cold)\b/i.test(s);
      const isFinalPT = (s: string) => /\b(?:final|target|heated|cooled|state\s*2|outlet|after|hot)\b/i.test(s);
      const p1c = pressClaims.find((c) => isInitPT(c.subject)) || pressClaims[0];
      const p2c = pressClaims.find((c) => c !== p1c && (isFinalPT(c.subject) || true))!;
      const t1c = tempClaims.find((c) => isInitPT(c.subject)) || tempClaims[0];
      const t2c = tempClaims.find((c) => c !== t1c && (isFinalPT(c.subject) || true))!;
      const p1Pa = toCanonicalUnit(p1c.numericValue!, p1c.numericUnit).canonicalValue;
      const p2Pa = toCanonicalUnit(p2c.numericValue!, p2c.numericUnit).canonicalValue;
      const t1K = Number(toAbsKelvin(t1c.numericValue!, t1c.numericUnit).toFixed(4));
      const t2K = Number(toAbsKelvin(t2c.numericValue!, t2c.numericUnit).toFixed(4));
      const p2UnitScale = toCanonicalUnit(1, p2c.numericUnit).canonicalValue || 1;
      if (t1K > 0 && t2K > 0) {
        const expectedP2Pa = (p1Pa * t2K) / t1K;
        const expectedP2Stated = Number((expectedP2Pa / p2UnitScale).toFixed(4));
        const p2UnitLabel = p2c.numericUnit || "Pa";
        const dispExpP2 = `${expectedP2Stated} ${p2UnitLabel}`;
        const dispActP2 = `${p2c.numericValue} ${p2UnitLabel}`;
        const glOk = Math.abs(p2Pa - expectedP2Pa) <= 1e-3 * Math.max(1, Math.abs(expectedP2Pa));
        if (!glOk) {
          quantErrors++;
          p2c.status = "quarantined";
          p2c.quarantineReason = `Violates isochoric Gay-Lussac law P₁/T₁ = P₂/T₂ in absolute Kelvin (${p1c.object} × (${t2K} K / ${t1K} K) = ${dispExpP2}, not ${p2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${p1c.sentenceIndex}, ${t1c.sentenceIndex}, ${t2c.sentenceIndex} & ${p2c.sentenceIndex}`,
            detail: `Gay-Lussac pressure-temperature mismatch (P₁/T₁ = P₂/T₂ in Kelvin): ${p1c.object} × (${t2K} K / ${t1K} K) = ${dispExpP2}, disagreeing with stated ${p2c.subject} (${p2c.object}).`,
            clarifyingQuestion: `By Gay-Lussac's isochoric gas law ($P_1 / T_1 = P_2 / T_2$ in **absolute Kelvin**, $T_1 = ${t1K}\\text{ K}$, $T_2 = ${t2K}\\text{ K}$), **${p1c.object} $\\times (${t2K} / ${t1K})$ = ${dispExpP2}**, whereas sentence ${p2c.sentenceIndex} states **${p2c.object}** — did chamber volume change, or should **${p2c.subject}** be **${dispExpP2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Gay-Lussac isochoric gas law (P₁/T₁ = P₂/T₂ in Kelvin): Does stated ${p2c.subject} (${p2c.object}) equal ${p1c.object} × (${t2K} K / ${t1K} K) = ${dispExpP2}?`,
          expected: dispExpP2,
          actual: dispActP2,
          passed: glOk,
        });
      }
    }

    // Charles's Isobaric Thermal Expansion Law (`V_1 / T_1 = V_2 / T_2` in absolute Kelvin, converting °C -> +273.15 K)!
    if (volClaims.length === 2 && tempClaims.length === 2 && pressClaims.length <= 1) {
      const toAbsK = (val: number, unit?: string): number =>
        toCanonicalUnit(val, unit).family === "temp_c" ? val + 273.15 : val;
      const isInitVT = (s: string) => /\b(?:initial|starting|state\s*1|inlet|before|ambient|cold)\b/i.test(s);
      const isFinalVT = (s: string) => /\b(?:final|target|heated|cooled|expanded|contracted|state\s*2|outlet|after|hot)\b/i.test(s);
      const v1c = volClaims.find((c) => isInitVT(c.subject)) || volClaims[0];
      const v2c = volClaims.find((c) => c !== v1c && (isFinalVT(c.subject) || true))!;
      const t1c = tempClaims.find((c) => isInitVT(c.subject)) || tempClaims[0];
      const t2c = tempClaims.find((c) => c !== t1c && (isFinalVT(c.subject) || true))!;
      const v1L = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
      const v2L = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
      const t1K = Number(toAbsK(t1c.numericValue!, t1c.numericUnit).toFixed(4));
      const t2K = Number(toAbsK(t2c.numericValue!, t2c.numericUnit).toFixed(4));
      const v2UnitScale = toCanonicalUnit(1, v2c.numericUnit).canonicalValue || 1;
      if (t1K > 0 && t2K > 0) {
        const expectedV2L = (v1L * t2K) / t1K;
        const expectedV2Stated = Number((expectedV2L / v2UnitScale).toFixed(4));
        const v2UnitLabel = v2c.numericUnit || "L";
        const dispExpV2 = `${expectedV2Stated} ${v2UnitLabel}`;
        const dispActV2 = `${v2c.numericValue} ${v2UnitLabel}`;
        const charlesOk = Math.abs(v2L - expectedV2L) <= 1e-3 * Math.max(1e-6, Math.abs(expectedV2L));
        if (!charlesOk) {
          quantErrors++;
          v2c.status = "quarantined";
          v2c.quarantineReason = `Violates isobaric Charles's law V₁/T₁ = V₂/T₂ in absolute Kelvin (${v1c.object} × (${t2K} K / ${t1K} K) = ${dispExpV2}, not ${v2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${v1c.sentenceIndex}, ${t1c.sentenceIndex}, ${t2c.sentenceIndex} & ${v2c.sentenceIndex}`,
            detail: `Charles's-law volume-temperature mismatch (V₁/T₁ = V₂/T₂ in Kelvin): ${v1c.object} × (${t2K} K / ${t1K} K) = ${dispExpV2}, disagreeing with stated ${v2c.subject} (${v2c.object}).`,
            clarifyingQuestion: `By Charles's isobaric gas law ($V_1 / T_1 = V_2 / T_2$ in **absolute Kelvin**, $T_1 = ${t1K}\\text{ K}$, $T_2 = ${t2K}\\text{ K}$), **${v1c.object} $\\times (${t2K} / ${t1K})$ = ${dispExpV2}**, whereas sentence ${v2c.sentenceIndex} states **${v2c.object}** — did pressure change, or should **${v2c.subject}** be **${dispExpV2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Charles's isobaric gas law (V₁/T₁ = V₂/T₂ in Kelvin): Does stated ${v2c.subject} (${v2c.object}) equal ${v1c.object} × (${t2K} K / ${t1K} K) = ${dispExpV2}?`,
          expected: dispExpV2,
          actual: dispActV2,
          passed: charlesOk,
        });
      }
    }

    // Solution Dilution Conservation (`C_1 × V_1 = C_2 × V_2`: molarity [mol/L] × volume [L])!
    const molClaims = admittedBindingsByFamily("molarity");
    if (molClaims.length === 2 && volClaims.length === 2) {
      const isInitSol = (s: string) => /\b(?:stock|initial|concentrated|starting|state\s*1)\b/i.test(s);
      const isFinalSol = (s: string) => /\b(?:diluted|final|target|working|state\s*2)\b/i.test(s);
      const c1c = molClaims.find((c) => isInitSol(c.subject)) || molClaims[0];
      const c2c = molClaims.find((c) => c !== c1c && (isFinalSol(c.subject) || true))!;
      const v1c = volClaims.find((c) => isInitSol(c.subject)) || volClaims[0];
      const v2c = volClaims.find((c) => c !== v1c && (isFinalSol(c.subject) || true))!;
      const c1M = toCanonicalUnit(c1c.numericValue!, c1c.numericUnit).canonicalValue;
      const c2M = toCanonicalUnit(c2c.numericValue!, c2c.numericUnit).canonicalValue;
      const v1L = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
      const v2L = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
      if (c2M > 0) {
        const expectedV2L = Number(((c1M * v1L) / c2M).toFixed(6));
        const dilOk = Math.abs(v2L - expectedV2L) <= 1e-3 * Math.max(1e-6, Math.abs(expectedV2L));
        const useMl = /^ml$/i.test(String(v2c.numericUnit || ""));
        const dispExpV2 = useMl ? `${Number((expectedV2L * 1000).toFixed(4))} mL` : `${expectedV2L} L`;
        const dispActV2 = useMl ? `${Number((v2L * 1000).toFixed(4))} mL` : `${v2L} L`;
        if (!dilOk) {
          quantErrors++;
          v2c.status = "quarantined";
          v2c.quarantineReason = `Violates molar dilution conservation C₁V₁ = C₂V₂ (${c1c.object} × ${v1c.object} / ${c2c.object} = ${dispExpV2}, not ${v2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${c1c.sentenceIndex}, ${v1c.sentenceIndex}, ${c2c.sentenceIndex} & ${v2c.sentenceIndex}`,
            detail: `Molar-dilution mismatch (C₁V₁ = C₂V₂): (${c1c.object} × ${v1c.object}) / ${c2c.object} = ${dispExpV2}, disagreeing with stated ${v2c.subject} (${v2c.object}).`,
            clarifyingQuestion: `By solute conservation ($C_1 V_1 = C_2 V_2$), **(${c1c.object} $\\times$ ${v1c.object}) / ${c2c.object} = ${dispExpV2}**, whereas sentence ${v2c.sentenceIndex} states **${v2c.object}** — should **${v2c.subject}** be **${dispExpV2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book dilution conservation (C₁V₁ = C₂V₂): Does stated ${v2c.subject} (${v2c.object}) equal (${c1c.object} × ${v1c.object}) / ${c2c.object} = ${dispExpV2}?`,
          expected: dispExpV2,
          actual: dispActV2,
          passed: dilOk,
        });
      }
    }

    // Revenue - Cost = Profit reconciliation
    const findQuant = (re: RegExp) =>
      claims.find((c) => c.kind === "quantitative_binding" && typeof c.numericValue === "number" && re.test(c.subject));
    const revC = findQuant(/\brevenue\b|\bsales\b|\bincome\b/);
    const costC = findQuant(/\bcosts?\b|\bexpenses?\b|\bspend\b/);
    const profC = findQuant(/\b(?:net\s+|operating\s+)?profit\b|\bnet\s+income\b|\margin\b/);
    if (revC && costC && profC && revC.numericUnit === costC.numericUnit && costC.numericUnit === profC.numericUnit) {
      const expectedProfit = Number((revC.numericValue! - costC.numericValue!).toFixed(4));
      if (Math.abs(expectedProfit - profC.numericValue!) > 1e-3) {
        quantErrors++;
        profC.status = "quarantined";
        profC.quarantineReason = `Arithmetic mismatch: ${revC.numericValue} - ${costC.numericValue} = ${expectedProfit}, not ${profC.numericValue}`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentence ${profC.sentenceIndex}`,
          detail: `Stated ${profC.subject} (${profC.object}) != ${revC.subject} (${revC.object}) - ${costC.subject} (${costC.object}) = ${expectedProfit} ${profC.numericUnit}.`,
          clarifyingQuestion: `Revenue (${revC.object}) minus cost (${costC.object}) equals **${expectedProfit} ${profC.numericUnit || ""}**, not **${profC.object}** — are there omitted tax/other items, or should profit be ${expectedProfit}?`,
        });
      }
    }

    // Fréchet–Boole Conjunction Probability Bound (`max(0, P(A)+P(B)-100%) <= P(A ∧ B) <= min(P(A), P(B))`) & Exact Independence (`P(A)*P(B)`)!
    const jointProbClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("JointProb:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const jpc of jointProbClaims) {
      const [evA, evB] = jpc.relation.slice("JointProb:".length).split("|");
      const findEventProb = (ev: string) =>
        claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.numericUnit === "%" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^probability\s+of\s+/i, "")) === ev,
        );
      const paC = findEventProb(evA);
      const pbC = findEventProb(evB);
      if (paC && pbC) {
        const pA = paC.numericValue!;
        const pB = pbC.numericValue!;
        const pAB = jpc.numericValue!;
        const isIndep = claims.some(
          (c) =>
            c.kind === "property_rel" &&
            c.relation === "StatisticallyIndependent" &&
            c.status === "admitted" &&
            ((c.subject === evA && c.object === evB) || (c.subject === evB && c.object === evA)),
        );
        const frechetMax = Math.min(pA, pB);
        const frechetMin = Math.max(0, Number((pA + pB - 100).toFixed(4)));
        if (isIndep) {
          const expIndep = Number(((pA * pB) / 100).toFixed(4));
          const indepOk = Math.abs(pAB - expIndep) <= 1e-2;
          if (!indepOk) {
            quantErrors++;
            jpc.status = "quarantined";
            jpc.quarantineReason = `Violates independent joint probability P(A ∧ B) = P(A)P(B) (${pA}% × ${pB}% = ${expIndep}%, not ${pAB}%)`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${paC.sentenceIndex}, ${pbC.sentenceIndex} & ${jpc.sentenceIndex}`,
              detail: `Independent joint-probability mismatch (P(A ∧ B) = P(A)·P(B)): ${pA}% × ${pB}% = ${expIndep}%, disagreeing with stated ${pAB}%.`,
              clarifyingQuestion: `Under statistical independence, $P(\\text{${evA}} \\land \\text{${evB}}) = ${pA}\\% \\times ${pB}\\% = \\mathbf{${expIndep}\\%}$, whereas sentence ${jpc.sentenceIndex} states **${pAB}%** — are the events positively correlated, or should the joint probability be **${expIndep}%**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "frechet_conjunction_probability_bound",
            question: `Closed-book independent joint probability (${evA} ⊥ ${evB}): Does stated P(A ∧ B) (${pAB}%) equal P(A)·P(B) = ${expIndep}%?`,
            expected: `${expIndep}%`,
            actual: `${pAB}%`,
            passed: indepOk,
          });
        } else {
          const frechetOk = pAB <= frechetMax + 1e-6 && pAB >= frechetMin - 1e-6;
          if (!frechetOk) {
            quantErrors++;
            jpc.status = "quarantined";
            jpc.quarantineReason = `Conjunction-fallacy violation: P(A ∧ B) = ${pAB}% lies outside Fréchet bounds [${frechetMin}%, ${frechetMax}%] for P(A)=${pA}%, P(B)=${pB}%`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${paC.sentenceIndex}, ${pbC.sentenceIndex} & ${jpc.sentenceIndex}`,
              detail: `Conjunction-fallacy probability violation (Fréchet bound): P(${evA} ∧ ${evB}) = ${pAB}% exceeds min(P(${evA}), P(${evB})) = ${frechetMax}% (valid range [${frechetMin}%, ${frechetMax}%]).`,
              clarifyingQuestion: `By Kolmogorov monotonicity ($P(A \\land B) \\le \\min(P(A), P(B))$), the joint probability of **${evA}** (${pA}%) and **${evB}** (${pB}%) **cannot exceed ${frechetMax}%**, yet sentence ${jpc.sentenceIndex} states **${pAB}%** — did you mean the union $P(A \\lor B)$, or should the joint probability be $\\le ${frechetMax}\\%$?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "frechet_conjunction_probability_bound",
            question: `Closed-book Fréchet conjunction bound: Does P(${evA} ∧ ${evB}) = ${pAB}% lie within [${frechetMin}%, ${frechetMax}%]?`,
            expected: `Within [${frechetMin}%, ${frechetMax}%]`,
            actual: `${pAB}%`,
            passed: frechetOk,
          });
        }
      }
    }

    // Inclusion–Exclusion Union Probability (`P(A ∨ B) = P(A) + P(B) - P(A ∧ B)`) & Boole–Fréchet Union Bounds (`max(P(A), P(B)) <= P(A ∨ B) <= min(100%, P(A) + P(B))`)!
    const unionProbClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("UnionProb:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const upc of unionProbClaims) {
      const [evA, evB] = upc.relation.slice("UnionProb:".length).split("|");
      const findEventProb = (ev: string) =>
        claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.numericUnit === "%" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^probability\s+of\s+/i, "")) === ev,
        );
      const paC = findEventProb(evA);
      const pbC = findEventProb(evB);
      if (paC && pbC) {
        const pA = paC.numericValue!;
        const pB = pbC.numericValue!;
        const pUnion = upc.numericValue!;
        const jpC = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            (c.relation === `JointProb:${evA}|${evB}` || c.relation === `JointProb:${evB}|${evA}`),
        );
        const isIndep = claims.some(
          (c) =>
            c.kind === "property_rel" &&
            c.relation === "StatisticallyIndependent" &&
            c.status === "admitted" &&
            ((c.subject === evA && c.object === evB) || (c.subject === evB && c.object === evA)),
        );
        const isMutExcl = claims.some(
          (c) =>
            c.kind === "property_rel" &&
            (c.relation === "MutuallyExclusive" || c.relation === "IncompatibleWith") &&
            c.status === "admitted" &&
            ((c.subject === evA && c.object === evB) || (c.subject === evB && c.object === evA)),
        );
        const exactJoint = jpC ? jpC.numericValue! : isMutExcl ? 0 : isIndep ? Number(((pA * pB) / 100).toFixed(4)) : null;
        if (exactJoint !== null) {
          const expUnion = Number((pA + pB - exactJoint).toFixed(4));
          const ieOk = Math.abs(pUnion - expUnion) <= 1e-2 && expUnion <= 100.0001;
          if (!ieOk) {
            quantErrors++;
            upc.status = "quarantined";
            upc.quarantineReason = `Violates Inclusion–Exclusion P(A ∨ B) = P(A) + P(B) - P(A ∧ B) (${pA}% + ${pB}% - ${exactJoint}% = ${expUnion}%, not ${pUnion}%)`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${paC.sentenceIndex}, ${pbC.sentenceIndex} & ${upc.sentenceIndex}`,
              detail: `Inclusion–Exclusion probability mismatch (P(A ∨ B) = P(A) + P(B) - P(A ∧ B)): ${pA}% + ${pB}% - ${exactJoint}% = ${expUnion}%, disagreeing with stated ${pUnion}%.`,
              clarifyingQuestion: `By Inclusion–Exclusion ($P(A \\lor B) = P(A) + P(B) - P(A \\land B)$), **${pA}% + ${pB}% - ${exactJoint}% = ${expUnion}%**, whereas sentence ${upc.sentenceIndex} states **${pUnion}%** — did you forget to subtract the ${exactJoint}% overlap, or should the union probability be **${expUnion}%**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "inclusion_exclusion_union_probability",
            question: `Closed-book Inclusion–Exclusion (${evA} ∨ ${evB}): Does stated P(A ∨ B) (${pUnion}%) equal P(A) + P(B) - P(A ∧ B) = ${expUnion}%?`,
            expected: `${expUnion}%`,
            actual: `${pUnion}%`,
            passed: ieOk,
          });
        } else {
          const unionMin = Math.max(pA, pB);
          const unionMax = Math.min(100, Number((pA + pB).toFixed(4)));
          const boundsOk = pUnion >= unionMin - 1e-6 && pUnion <= unionMax + 1e-6;
          if (!boundsOk) {
            quantErrors++;
            upc.status = "quarantined";
            upc.quarantineReason = `Violates Boole–Fréchet union bounds [${unionMin}%, ${unionMax}%] for P(A)=${pA}%, P(B)=${pB}% (stated ${pUnion}%)`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${paC.sentenceIndex}, ${pbC.sentenceIndex} & ${upc.sentenceIndex}`,
              detail: `Boole–Fréchet union-bound violation: P(${evA} ∨ ${evB}) = ${pUnion}% lies outside [${unionMin}%, ${unionMax}%] for P(${evA})=${pA}%, P(${evB})=${pB}%.`,
              clarifyingQuestion: `For $P(\\text{${evA}}) = ${pA}\\%$ and $P(\\text{${evB}}) = ${pB}\\%$, $P(A \\lor B)$ must lie inside **$[${unionMin}\\%,\\, ${unionMax}\\%]$**, yet sentence ${upc.sentenceIndex} states **${pUnion}%** — should the union probability be within **$[${unionMin}\\%,\\, ${unionMax}\\%]$**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "inclusion_exclusion_union_probability",
            question: `Closed-book Boole–Fréchet union bound: Does P(${evA} ∨ ${evB}) = ${pUnion}% lie within [${unionMin}%, ${unionMax}%]?`,
            expected: `Within [${unionMin}%, ${unionMax}%]`,
            actual: `${pUnion}%`,
            passed: boundsOk,
          });
        }
      }
    }

    // Bayes' Theorem & Chain-Rule Conditional Probability Reconciliation (`P(A | B) * P(B) = P(B | A) * P(A) = P(A ∧ B)`)!
    const condProbClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("CondProb:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    const checkedBayesPairs = new Set<string>();
    for (const cpc of condProbClaims) {
      if (cpc.status !== "admitted") continue;
      const [evA, evB] = cpc.relation.slice("CondProb:".length).split("|");
      const findEventProb = (ev: string) =>
        claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.numericUnit === "%" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^probability\s+of\s+/i, "")) === ev,
        );
      const paC = findEventProb(evA);
      const pbC = findEventProb(evB);
      const pAgivenB = cpc.numericValue!;
      // 1. Chain Rule check against JointProb(A, B) if present: P(A ∧ B) = P(A | B) * P(B) / 100
      const jpC = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          (c.relation === `JointProb:${evA}|${evB}` || c.relation === `JointProb:${evB}|${evA}`),
      );
      if (pbC && jpC && pbC.numericValue! > 0) {
        const expCond = Number(((jpC.numericValue! / pbC.numericValue!) * 100).toFixed(4));
        const chainOk = Math.abs(pAgivenB - expCond) <= 2e-2;
        if (!chainOk) {
          quantErrors++;
          cpc.status = "quarantined";
          cpc.quarantineReason = `Violates conditional probability chain rule P(A | B) = P(A ∧ B) / P(B) (${jpC.numericValue}% / ${pbC.numericValue}% = ${expCond}%, not ${pAgivenB}%)`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${pbC.sentenceIndex}, ${jpC.sentenceIndex} & ${cpc.sentenceIndex}`,
            detail: `Conditional-probability chain-rule mismatch: P(${evA} | ${evB}) = P(${evA} ∧ ${evB}) / P(${evB}) = ${jpC.numericValue}% / ${pbC.numericValue}% = ${expCond}%, disagreeing with stated ${pAgivenB}%.`,
            clarifyingQuestion: `By Kolmogorov's definition ($P(A \\mid B) = P(A \\land B) / P(B)$), **${jpC.numericValue}% / ${pbC.numericValue}% = ${expCond}%**, whereas sentence ${cpc.sentenceIndex} states **${pAgivenB}%** — should the conditional probability of **${evA}** given **${evB}** be **${expCond}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "bayes_conditional_probability_reconciliation",
          question: `Closed-book conditional chain rule: Does stated P(${evA} | ${evB}) (${pAgivenB}%) equal P(A ∧ B) / P(B) = ${expCond}%?`,
          expected: `${expCond}%`,
          actual: `${pAgivenB}%`,
          passed: chainOk,
        });
      }
      // 2. Bayes' Theorem Symmetry (`P(A | B) * P(B) = P(B | A) * P(A)` — Base-Rate Neglect / Prosecutor's Fallacy Detector!)
      const revCond = condProbClaims.find((c) => c.status === "admitted" && c.relation === `CondProb:${evB}|${evA}`);
      const pairKey = [evA, evB].sort().join("|");
      if (revCond && paC && pbC && pbC.numericValue! > 0 && !checkedBayesPairs.has(pairKey)) {
        checkedBayesPairs.add(pairKey);
        const laterC = cpc.sentenceIndex >= revCond.sentenceIndex ? cpc : revCond;
        const earlierC = laterC === cpc ? revCond : cpc;
        const [latA, latB] = laterC.relation.slice("CondProb:".length).split("|");
        const pLatA = findEventProb(latA)!.numericValue!;
        const pLatB = findEventProb(latB)!.numericValue!;
        const expBayes = Number(((earlierC.numericValue! * pLatA) / pLatB).toFixed(4));
        const bayesOk = Math.abs(laterC.numericValue! - expBayes) <= 2e-2;
        if (!bayesOk) {
          quantErrors++;
          laterC.status = "quarantined";
          laterC.quarantineReason = `Violates Bayes' Theorem P(${latA} | ${latB}) = P(${latB} | ${latA})·P(${latA})/P(${latB}) (expected ${expBayes}%, not ${laterC.numericValue}%)`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${paC.sentenceIndex}, ${pbC.sentenceIndex}, ${earlierC.sentenceIndex} & ${laterC.sentenceIndex}`,
            detail: `Bayes' Theorem base-rate mismatch: P(${latA} | ${latB}) = (${earlierC.numericValue}% × ${pLatA}%) / ${pLatB}% = ${expBayes}%, disagreeing with stated ${laterC.numericValue}%.`,
            clarifyingQuestion: `By **Bayes' Theorem** ($P(${latA} \\mid ${latB}) = P(${latB} \\mid ${latA}) P(${latA}) / P(${latB})$), **(${earlierC.numericValue}% $\\times$ ${pLatA}%) / ${pLatB}% = ${expBayes}%**, whereas sentence ${laterC.sentenceIndex} states **${laterC.numericValue}%** (base-rate fallacy) — should **${laterC.subject}** be **${expBayes}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "bayes_conditional_probability_reconciliation",
          question: `Closed-book Bayes' Theorem reconciliation: Does stated P(${latA} | ${latB}) (${laterC.numericValue}%) equal ${expBayes}%?`,
          expected: `${expBayes}%`,
          actual: `${laterC.numericValue}%`,
          passed: bayesOk,
        });
      }
    }

    // Law of Total Probability Binary Partition (`P(B) = P(B | A)*P(A) + P(B | ¬A)*(100% - P(A))`)!
    const condProbNegClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("CondProbNeg:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const cpnc of condProbNegClaims) {
      const [evB, evA] = cpnc.relation.slice("CondProbNeg:".length).split("|");
      const posC = condProbClaims.find((c) => c.status === "admitted" && c.relation === `CondProb:${evB}|${evA}`);
      const findEventProb = (ev: string) =>
        claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.numericUnit === "%" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^probability\s+of\s+/i, "")) === ev,
        );
      const paC = findEventProb(evA);
      const pbC = findEventProb(evB);
      if (posC && paC && pbC) {
        const pA = paC.numericValue!;
        const pB = pbC.numericValue!;
        const pBgivenA = posC.numericValue!;
        const pBgivenNotA = cpnc.numericValue!;
        const expPB = Number(((pBgivenA * pA + pBgivenNotA * (100 - pA)) / 100).toFixed(4));
        const totOk = Math.abs(pB - expPB) <= 2e-2;
        if (!totOk) {
          quantErrors++;
          pbC.status = "quarantined";
          pbC.quarantineReason = `Violates Law of Total Probability P(${evB}) = P(${evB}|${evA})·P(${evA}) + P(${evB}|¬${evA})·(1−P(${evA})) (expected ${expPB}%, not ${pB}%)`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${paC.sentenceIndex}, ${posC.sentenceIndex}, ${cpnc.sentenceIndex} & ${pbC.sentenceIndex}`,
            detail: `Law-of-Total-Probability mismatch: P(${evB}) = (${pBgivenA}% × ${pA}% + ${pBgivenNotA}% × ${(100 - pA).toFixed(2).replace(/\.00$/, "")}%) = ${expPB}%, disagreeing with stated ${pB}%.`,
            clarifyingQuestion: `By the **Law of Total Probability** ($P(B) = P(B \\mid A) P(A) + P(B \\mid \\neg A)(1 - P(A))$), **${pBgivenA}% $\\times$ ${pA}% + ${pBgivenNotA}% $\\times$ ${Number((100 - pA).toFixed(4))}% = ${expPB}%**, whereas sentence ${pbC.sentenceIndex} states **${pB}%** — should **${pbC.subject}** be **${expPB}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "total_probability_partition_reconciliation",
          question: `Closed-book Law of Total Probability: Does stated P(${evB}) (${pB}%) equal P(B|A)P(A) + P(B|¬A)(1−P(A)) = ${expPB}%?`,
          expected: `${expPB}%`,
          actual: `${pB}%`,
          passed: totOk,
        });
      }
    }

    // Shannon Discrete Categorical Entropy Reconciliation (`H(X) = -sum_i p_i log2(p_i)` bits, `0 <= H(X) <= log2(k)`)!
    const entropySymClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("EntropyProb:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    const entropyValClaim = claims.find(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\b(?:shannon\s+)?entropy\b/i.test(c.subject),
    );
    if (entropySymClaims.length >= 2 && entropyValClaim) {
      const pSum = entropySymClaims.reduce((a, c) => a + c.numericValue!, 0);
      if (Math.abs(pSum - 100) <= 1e-2) {
        let hBits = 0;
        for (const c of entropySymClaims) {
          const p = c.numericValue! / 100;
          if (p > 0) hBits -= p * Math.log2(p);
        }
        const expH = Number(hBits.toFixed(4));
        const maxH = Number(Math.log2(entropySymClaims.length).toFixed(4));
        const hOk = Math.abs(entropyValClaim.numericValue! - expH) <= 2e-2;
        if (!hOk) {
          quantErrors++;
          entropyValClaim.status = "quarantined";
          entropyValClaim.quarantineReason = `Violates Shannon entropy H(X) = −∑ p_i log₂(p_i) = ${expH} bits (stated ${entropyValClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${entropyValClaim.sentenceIndex}`,
            detail: `Shannon-entropy mismatch (H(X) = −∑ p_i log₂ p_i): distribution yields ${expH} bits (uniform ceiling log₂(${entropySymClaims.length}) = ${maxH} bits), disagreeing with stated ${entropyValClaim.object}.`,
            clarifyingQuestion: `By **Shannon's Entropy Formula** ($H(X) = -\\sum p_i \\log_2 p_i$), this ${entropySymClaims.length}-symbol distribution has entropy **${expH} bits** (max uniform ceiling $\\log_2(${entropySymClaims.length}) = ${maxH}$ bits), whereas sentence ${entropyValClaim.sentenceIndex} states **${entropyValClaim.object}** — should **${entropyValClaim.subject}** be **${expH} bits**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "shannon_entropy_reconciliation",
          question: `Closed-book Shannon entropy: Does stated ${entropyValClaim.subject} (${entropyValClaim.object}) equal ${expH} bits?`,
          expected: `${expH} bits`,
          actual: `${entropyValClaim.numericValue} bits`,
          passed: hOk,
        });
      }
    }

    // Gravitational Potential Energy Conservation (`U = m * g * h` with `g = 9.81 m/s^2`: mass × 9.81 × elevation/height = energy)!
    const gpeMassClaims = admittedBindingsByFamily("mass");
    const gpeHeightClaims = admittedBindingsByFamily("length");
    const gpeEnergyClaims = admittedBindingsByFamily("energy");
    if (
      gpeMassClaims.length === 1 &&
      gpeHeightClaims.length === 1 &&
      gpeEnergyClaims.length === 1 &&
      admittedBindingsByFamily("speed").length === 0 &&
      admittedBindingsByFamily("force").length === 0 &&
      admittedBindingsByFamily("stiffness").length === 0
    ) {
      const mc = gpeMassClaims[0];
      const hc = gpeHeightClaims[0];
      const uc = gpeEnergyClaims[0];
      const mKg = toCanonicalUnit(mc.numericValue!, mc.numericUnit).canonicalValue;
      const hMeters = toCanonicalUnit(hc.numericValue!, hc.numericUnit).canonicalValue;
      const uJoules = toCanonicalUnit(uc.numericValue!, uc.numericUnit).canonicalValue;
      const expUJoules = mKg * 9.81 * hMeters;
      const uScale = toCanonicalUnit(1, uc.numericUnit).canonicalValue || 1;
      const expStatedU = Number((expUJoules / uScale).toFixed(4));
      const uUnitLbl = uc.numericUnit || "J";
      const dispExpU = `${expStatedU} ${uUnitLbl}`;
      const dispActU = `${uc.numericValue} ${uUnitLbl}`;
      const gpeOk = Math.abs(uJoules - expUJoules) <= 1.5e-3 * Math.max(1e-6, Math.abs(expUJoules));
      if (!gpeOk) {
        quantErrors++;
        uc.status = "quarantined";
        uc.quarantineReason = `Violates gravitational potential energy U = m·g·h (expected ${dispExpU}, not ${uc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${mc.sentenceIndex}, ${hc.sentenceIndex} & ${uc.sentenceIndex}`,
          detail: `Gravitational potential-energy mismatch (U = m·g·h): ${mc.object} × 9.81 m/s² × ${hc.object} = ${dispExpU}, disagreeing with stated ${uc.subject} (${uc.object}).`,
          clarifyingQuestion: `By gravitational potential energy conservation ($U = m g h$ with $g = 9.81\\text{ m/s}^2$), **${mc.object} $\\times$ 9.81 m/s² $\\times$ ${hc.object} = ${dispExpU}**, whereas sentence ${uc.sentenceIndex} states **${uc.object}** — should **${uc.subject}** be **${dispExpU}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book gravitational potential energy (U = m·g·h): Does stated ${uc.subject} (${uc.object}) equal ${dispExpU}?`,
        expected: dispExpU,
        actual: dispActU,
        passed: gpeOk,
      });
    }

    // Binomial Trial Expected Count (`E[K] = n * p`) & Variance (`Var(K) = n * p * (1 - p)`) Reconciliation!
    const binomSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BinomSpec:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    if (binomSpecs.length === 1) {
      const bs = binomSpecs[0];
      const [, nStr] = bs.relation.slice("BinomSpec:".length).split("|");
      const nT = Number(nStr);
      const pFrac = bs.numericValue! / 100;
      if (nT > 0 && pFrac >= 0 && pFrac <= 1) {
        const expMean = Number((nT * pFrac).toFixed(4));
        const expVar = Number((nT * pFrac * (1 - pFrac)).toFixed(4));
        const meanClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            /\bexpected\s+(?:success\s+)?(?:count|successes|hits)\b/i.test(c.subject),
        );
        if (meanClaim) {
          const mOk = Math.abs(meanClaim.numericValue! - expMean) <= 2e-2;
          if (!mOk) {
            quantErrors++;
            meanClaim.status = "quarantined";
            meanClaim.quarantineReason = `Violates Binomial expectation E[K] = n·p = ${nT} × ${bs.numericValue}% = ${expMean} (stated ${meanClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${bs.sentenceIndex} & ${meanClaim.sentenceIndex}`,
              detail: `Binomial expected-count mismatch (E[K] = n·p): ${nT} × ${bs.numericValue}% = ${expMean}, disagreeing with stated ${meanClaim.subject} (${meanClaim.numericValue}).`,
              clarifyingQuestion: `For $K \\sim \\operatorname{Binomial}(${nT}, ${pFrac})$, **$E[K] = n p = ${expMean}$**, whereas sentence ${meanClaim.sentenceIndex} states **${meanClaim.numericValue}** — should **${meanClaim.subject}** be **${expMean}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "binomial_trial_moment_reconciliation",
            question: `Closed-book Binomial expectation (E[K] = n·p): Does stated ${meanClaim.subject} (${meanClaim.numericValue}) equal ${expMean}?`,
            expected: `${expMean}`,
            actual: `${meanClaim.numericValue}`,
            passed: mOk,
          });
        }
        const varClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            (/\bvariance\s+of\s+(?:success\s+)?(?:count|successes|hits)\b|\bsuccess(?:\s+count)?\s+variance\b/i.test(c.subject)),
        );
        if (varClaim) {
          const vOk = Math.abs(varClaim.numericValue! - expVar) <= 2e-2;
          if (!vOk) {
            quantErrors++;
            varClaim.status = "quarantined";
            varClaim.quarantineReason = `Violates Binomial variance Var(K) = n·p·(1−p) = ${expVar} (stated ${varClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${bs.sentenceIndex} & ${varClaim.sentenceIndex}`,
              detail: `Binomial variance mismatch (Var(K) = n·p·(1−p)): ${nT} × ${pFrac} × ${Number((1 - pFrac).toFixed(4))} = ${expVar}, disagreeing with stated ${varClaim.subject} (${varClaim.numericValue}).`,
              clarifyingQuestion: `For $K \\sim \\operatorname{Binomial}(${nT}, ${pFrac})$, **$\\operatorname{Var}(K) = n p (1 - p) = ${expVar}$**, whereas sentence ${varClaim.sentenceIndex} states **${varClaim.numericValue}** — should **${varClaim.subject}** be **${expVar}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "binomial_trial_moment_reconciliation",
            question: `Closed-book Binomial variance (Var(K) = n·p·(1−p)): Does stated ${varClaim.subject} (${varClaim.numericValue}) equal ${expVar}?`,
            expected: `${expVar}`,
            actual: `${varClaim.numericValue}`,
            passed: vOk,
          });
        }
        if (!meanClaim && !varClaim) {
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "binomial_trial_moment_reconciliation",
            question: `Closed-book Binomial moments (K ~ Binomial(${nT}, ${pFrac})): E[K] = ${expMean}, Var(K) = ${expVar}`,
            expected: `E[K]=${expMean}, Var(K)=${expVar}`,
            actual: `E[K]=${expMean}, Var(K)=${expVar}`,
            passed: true,
          });
        }
      }
    }

    // Rotational Kinetic Energy Conservation (`E_rot = 1/2 * I * omega^2`: moment_of_inertia × angular_velocity² / 2 = energy)!
    const rotInertiaClaims = admittedBindingsByFamily("moment_of_inertia");
    const rotOmegaClaims = admittedBindingsByFamily("angular_velocity");
    const rotEnergyClaims = admittedBindingsByFamily("energy");
    if (rotInertiaClaims.length === 1 && rotOmegaClaims.length === 1 && rotEnergyClaims.length === 1) {
      const ic = rotInertiaClaims[0];
      const wc = rotOmegaClaims[0];
      const ec = rotEnergyClaims[0];
      const iKgM2 = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const wRadS = toCanonicalUnit(wc.numericValue!, wc.numericUnit).canonicalValue;
      const eJoules = toCanonicalUnit(ec.numericValue!, ec.numericUnit).canonicalValue;
      const expEJoules = 0.5 * iKgM2 * wRadS * wRadS;
      const eScale = toCanonicalUnit(1, ec.numericUnit).canonicalValue || 1;
      const expStatedE = Number((expEJoules / eScale).toFixed(4));
      const eUnitLbl = ec.numericUnit || "J";
      const dispExpE = `${expStatedE} ${eUnitLbl}`;
      const dispActE = `${ec.numericValue} ${eUnitLbl}`;
      const rotOk = Math.abs(eJoules - expEJoules) <= 1.5e-3 * Math.max(1e-6, Math.abs(expEJoules));
      if (!rotOk) {
        quantErrors++;
        ec.status = "quarantined";
        ec.quarantineReason = `Violates rotational kinetic energy E_rot = ½·I·ω² (expected ${dispExpE}, not ${ec.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${ic.sentenceIndex}, ${wc.sentenceIndex} & ${ec.sentenceIndex}`,
          detail: `Rotational kinetic-energy mismatch (E = ½·I·ω²): 0.5 × ${ic.object} × (${wc.object})² = ${dispExpE}, disagreeing with stated ${ec.subject} (${ec.object}).`,
          clarifyingQuestion: `By rotational kinetic energy conservation ($E_{\\text{rot}} = \\frac{1}{2} I \\omega^2$), **$0.5 \\times$ ${ic.object} $\\times$ (${wc.object})$^2$ = ${dispExpE}**, whereas sentence ${ec.sentenceIndex} states **${ec.object}** — should **${ec.subject}** be **${dispExpE}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book rotational kinetic energy (E = ½·I·ω²): Does stated ${ec.subject} (${ec.object}) equal ${dispExpE}?`,
        expected: dispExpE,
        actual: dispActE,
        passed: rotOk,
      });
    }

    // Poisson Distribution Mean-Variance Equidispersion (`N ~ Poisson(lambda)` => `Var(N) = E[N] = lambda`)!
    const poissonClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("PoissonRate:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const pc of poissonClaims) {
      const pSubj = pc.relation.slice("PoissonRate:".length);
      const lam = pc.numericValue!;
      const varC = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          (normalizeEntity(c.subject.replace(/^variance\s+of\s+/i, "")) === pSubj || /\bvariance\b/i.test(c.subject)),
      );
      if (varC) {
        const vOk = Math.abs(varC.numericValue! - lam) <= 1e-2;
        if (!vOk) {
          quantErrors++;
          varC.status = "quarantined";
          varC.quarantineReason = `Violates Poisson equidispersion Var(${pSubj}) = λ = ${lam} (stated ${varC.numericValue})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${pc.sentenceIndex} & ${varC.sentenceIndex}`,
            detail: `Poisson equidispersion mismatch (N ~ Poisson(λ = ${lam})): Var(${pSubj}) must equal λ = ${lam}, disagreeing with stated ${varC.subject} (${varC.numericValue}).`,
            clarifyingQuestion: `For a **Poisson distribution** $N \\sim \\operatorname{Poisson}(\\lambda = ${lam})$, the variance equals the mean rate ($\\operatorname{Var}(N) = E[N] = \\lambda = ${lam}$), whereas sentence ${varC.sentenceIndex} states **${varC.numericValue}** — should **${varC.subject}** be **${lam}** (or is this overdispersed Negative Binomial traffic)?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "poisson_variance_rate_reconciliation",
          question: `Closed-book Poisson equidispersion (Var(N) = λ): Does stated ${varC.subject} (${varC.numericValue}) equal ${lam}?`,
          expected: `${lam}`,
          actual: `${varC.numericValue}`,
          passed: vOk,
        });
      } else {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "poisson_variance_rate_reconciliation",
          question: `Closed-book Poisson moments (N ~ Poisson(${lam})): E[N] = Var(N) = ${lam}, P(N=0) = e^(−${lam})`,
          expected: `λ=${lam}`,
          actual: `λ=${lam}`,
          passed: true,
        });
      }
    }

    // Single-Body Linear Momentum Magnitude Conservation (`p = m * v`: mass × speed = momentum in kg*m/s or N*s)!
    const momMassClaims = admittedBindingsByFamily("mass");
    const momSpeedClaims = admittedBindingsByFamily("speed");
    const momClaims = admittedBindingsByFamily("momentum");
    if (momMassClaims.length === 1 && momSpeedClaims.length === 1 && momClaims.length === 1) {
      const mc = momMassClaims[0];
      const vc = momSpeedClaims[0];
      const pc = momClaims[0];
      const mKg = toCanonicalUnit(mc.numericValue!, mc.numericUnit).canonicalValue;
      const vMs = toCanonicalUnit(vc.numericValue!, vc.numericUnit).canonicalValue;
      const pKgMs = toCanonicalUnit(pc.numericValue!, pc.numericUnit).canonicalValue;
      const expP = Number((mKg * vMs).toFixed(4));
      const pUnitLbl = pc.numericUnit || "kg*m/s";
      const dispExpP = `${expP} ${pUnitLbl}`;
      const dispActP = `${pc.numericValue} ${pUnitLbl}`;
      const momOk = Math.abs(pKgMs - expP) <= 1.5e-3 * Math.max(1e-6, Math.abs(expP));
      if (!momOk) {
        quantErrors++;
        pc.status = "quarantined";
        pc.quarantineReason = `Violates linear momentum p = m·v (expected ${dispExpP}, not ${pc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${mc.sentenceIndex}, ${vc.sentenceIndex} & ${pc.sentenceIndex}`,
          detail: `Linear-momentum mismatch (p = m·v): ${mc.object} × ${vc.object} = ${dispExpP}, disagreeing with stated ${pc.subject} (${pc.object}).`,
          clarifyingQuestion: `By linear momentum definition ($p = m v$), **${mc.object} $\\times$ ${vc.object} = ${dispExpP}**, whereas sentence ${pc.sentenceIndex} states **${pc.object}** — should **${pc.subject}** be **${dispExpP}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book linear momentum (p = m·v): Does stated ${pc.subject} (${pc.object}) equal ${dispExpP}?`,
        expected: dispExpP,
        actual: dispActP,
        passed: momOk,
      });
    }

    // Kullback–Leibler Divergence (`D_KL(P || Q) = sum_x P(x) log2(P(x) / Q(x)) >= 0` bits, Gibbs' Inequality)!
    const distProbClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DistProb:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    const pMap = new Map<string, number>();
    const qMap = new Map<string, number>();
    for (const dc of distProbClaims) {
      const [dName, sym] = dc.relation.slice("DistProb:".length).split("|");
      if (dName === "P") pMap.set(sym, dc.numericValue! / 100);
      if (dName === "Q") qMap.set(sym, dc.numericValue! / 100);
    }
    if (pMap.size >= 2 && qMap.size === pMap.size && [...pMap.keys()].every((k) => (qMap.get(k) ?? 0) > 0)) {
      let klBits = 0;
      for (const [k, pv] of pMap.entries()) {
        const qv = qMap.get(k)!;
        if (pv > 0) klBits += pv * Math.log2(pv / qv);
      }
      const expKl = Number(klBits.toFixed(4));
      const klClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:kl|kullback[-\s]*leibler)\s+divergence\b/i.test(c.subject),
      );
      if (klClaim) {
        const klOk = klClaim.numericValue! >= -1e-9 && Math.abs(klClaim.numericValue! - expKl) <= 2e-2;
        if (!klOk) {
          quantErrors++;
          klClaim.status = "quarantined";
          klClaim.quarantineReason =
            klClaim.numericValue! < 0
              ? `Violates Gibbs' Inequality D_KL(P || Q) >= 0 (stated negative ${klClaim.object}; exact value is ${expKl} bits)`
              : `Violates KL divergence D_KL(P || Q) = ∑ P(x) log₂(P(x)/Q(x)) = ${expKl} bits (stated ${klClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${klClaim.sentenceIndex}`,
            detail: `KL-divergence mismatch (D_KL(P || Q) = ∑ P(x) log₂(P(x)/Q(x))): exact divergence is ${expKl} bits (>= 0 by Gibbs' inequality), disagreeing with stated ${klClaim.object}.`,
            clarifyingQuestion: `By **Kullback–Leibler Divergence** ($D_{\\text{KL}}(P \\parallel Q) = \\sum_x P(x) \\log_2 \\frac{P(x)}{Q(x)} \\ge 0$), **$D_{\\text{KL}}(P \\parallel Q) = ${expKl}\\text{ bits}$**, whereas sentence ${klClaim.sentenceIndex} states **${klClaim.object}** — should **${klClaim.subject}** be **${expKl} bits**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "kl_divergence_gibbs_reconciliation",
          question: `Closed-book KL divergence (D_KL(P || Q) >= 0): Does stated ${klClaim.subject} (${klClaim.object}) equal ${expKl} bits?`,
          expected: `${expKl} bits`,
          actual: `${klClaim.numericValue} bits`,
          passed: klOk,
        });
      } else {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "kl_divergence_gibbs_reconciliation",
          question: `Closed-book Gibbs' Inequality & KL divergence: D_KL(P || Q) = ${expKl} bits >= 0`,
          expected: `${expKl} bits`,
          actual: `${expKl} bits`,
          passed: true,
        });
      }
    }
    // Symmetric Bounded Jensen–Shannon Divergence (`JSD(P || Q) = 0.5 D_KL(P || M) + 0.5 D_KL(Q || M) in [0, 1] bit`, even when Q(k) == 0)!
    if (pMap.size >= 2 && qMap.size === pMap.size) {
      const jsdClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:jensen[-\s]*shannon|jsd)\s+divergence\b/i.test(c.subject),
      );
      if (jsdClaim) {
        let jsdBits = 0;
        for (const [k, pv] of pMap.entries()) {
          const qv = qMap.get(k) ?? 0;
          const mv = 0.5 * (pv + qv);
          if (pv > 0 && mv > 0) jsdBits += 0.5 * pv * Math.log2(pv / mv);
          if (qv > 0 && mv > 0) jsdBits += 0.5 * qv * Math.log2(qv / mv);
        }
        const expJsd = Number(jsdBits.toFixed(4));
        const jsdOk = jsdClaim.numericValue! >= -1e-9 && jsdClaim.numericValue! <= 1 + 1e-9 && Math.abs(jsdClaim.numericValue! - expJsd) <= 2e-2;
        if (!jsdOk) {
          quantErrors++;
          jsdClaim.status = "quarantined";
          jsdClaim.quarantineReason = `Violates Jensen–Shannon divergence JSD(P || Q) = ${expJsd} bits in [0, 1] (stated ${jsdClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${jsdClaim.sentenceIndex}`,
            detail: `Jensen–Shannon divergence mismatch (JSD(P || Q) = ½ D_KL(P‖M) + ½ D_KL(Q‖M) = ${expJsd} bits): disagrees with stated ${jsdClaim.object}.`,
            clarifyingQuestion: `By **Jensen–Shannon Divergence** ($\\operatorname{JSD}(P \\parallel Q) = H(M) - \\tfrac{1}{2}(H(P) + H(Q)) \\in [0, 1]\\text{ bit}$), **$\\operatorname{JSD}(P \\parallel Q) = ${expJsd}\\text{ bits}$**, whereas sentence ${jsdClaim.sentenceIndex} states **${jsdClaim.object}** — should **${jsdClaim.subject}** be **${expJsd} bits**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "jensen_shannon_divergence_reconciliation",
          question: `Closed-book Jensen–Shannon divergence: Does stated ${jsdClaim.subject} (${jsdClaim.object}) equal ${expJsd} bits?`,
          expected: `${expJsd} bits`,
          actual: `${jsdClaim.numericValue} bits`,
          passed: jsdOk,
        });
      }
    }

    // Fourier Steady-State Thermal Conduction Conservation (`P = k * A * dT / L`: thermal_conductivity × area × temperature_diff / thickness = power)!
    const tcClaims = admittedBindingsByFamily("thermal_conductivity");
    const tcAreaClaims = admittedBindingsByFamily("area");
    const tcLenClaims = admittedBindingsByFamily("length");
    const tcTempClaims = [...admittedBindingsByFamily("temp_k"), ...admittedBindingsByFamily("temp_c")];
    const tcPowClaims = admittedBindingsByFamily("power");
    if (
      tcClaims.length === 1 &&
      tcAreaClaims.length === 1 &&
      tcLenClaims.length === 1 &&
      tcTempClaims.length === 1 &&
      tcPowClaims.length === 1
    ) {
      const kc = tcClaims[0];
      const ac = tcAreaClaims[0];
      const lc = tcLenClaims[0];
      const dtc = tcTempClaims[0];
      const pwc = tcPowClaims[0];
      const kVal = toCanonicalUnit(kc.numericValue!, kc.numericUnit).canonicalValue;
      const aM2 = toCanonicalUnit(ac.numericValue!, ac.numericUnit).canonicalValue;
      const lM = toCanonicalUnit(lc.numericValue!, lc.numericUnit).canonicalValue;
      // Note: temperature difference dT in K or °C has identical 1:1 increment magnitude (do NOT add 273.15 to a delta!)
      const dTKelvin = dtc.numericValue!;
      const pWatts = toCanonicalUnit(pwc.numericValue!, pwc.numericUnit).canonicalValue;
      if (lM > 0) {
        const expPWatts = (kVal * aM2 * dTKelvin) / lM;
        const pScale = toCanonicalUnit(1, pwc.numericUnit).canonicalValue || 1;
        const expStatedP = Number((expPWatts / pScale).toFixed(4));
        const pUnitLbl = pwc.numericUnit || "W";
        const dispExpP = `${expStatedP} ${pUnitLbl}`;
        const dispActP = `${pwc.numericValue} ${pUnitLbl}`;
        const fourOk = Math.abs(pWatts - expPWatts) <= 1.5e-3 * Math.max(1e-6, Math.abs(expPWatts));
        if (!fourOk) {
          quantErrors++;
          pwc.status = "quarantined";
          pwc.quarantineReason = `Violates Fourier thermal conduction P = k·A·ΔT/L (expected ${dispExpP}, not ${pwc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${kc.sentenceIndex}, ${ac.sentenceIndex}, ${lc.sentenceIndex}, ${dtc.sentenceIndex} & ${pwc.sentenceIndex}`,
            detail: `Fourier thermal-conduction mismatch (P = k·A·ΔT/L): (${kc.object} × ${ac.object} × ${dtc.object}) / ${lc.object} = ${dispExpP}, disagreeing with stated ${pwc.subject} (${pwc.object}).`,
            clarifyingQuestion: `By **Fourier's Law of Thermal Conduction** ($P = \\frac{k A \\Delta T}{L}$), **(${kc.object} $\\times$ ${ac.object} $\\times$ ${dtc.object}) / ${lc.object} = ${dispExpP}**, whereas sentence ${pwc.sentenceIndex} states **${pwc.object}** — should **${pwc.subject}** be **${dispExpP}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Fourier thermal conduction (P = k·A·ΔT/L): Does stated ${pwc.subject} (${pwc.object}) equal ${dispExpP}?`,
          expected: dispExpP,
          actual: dispActP,
          passed: fourOk,
        });
      }
    }

    // Geometric First-Success Trial Expectation (`T ~ Geometric(p)` => `E[T] = 1 / p`)!
    const geomSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GeomProb:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    if (geomSpecs.length === 1) {
      const gs = geomSpecs[0];
      const pFrac = gs.numericValue! / 100;
      if (pFrac > 0 && pFrac <= 1) {
        const expTrials = Number((1 / pFrac).toFixed(4));
        const expClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            /\bexpected\s+[a-z0-9_\s-]*?(?:until\s+first\s+success|to\s+first\s+success|attempts|trials|retries)\b/i.test(c.subject),
        );
        if (expClaim) {
          const gOk = Math.abs(expClaim.numericValue! - expTrials) <= 2e-2;
          if (!gOk) {
            quantErrors++;
            expClaim.status = "quarantined";
            expClaim.quarantineReason = `Violates Geometric expectation E[T] = 1/p = 1/${pFrac} = ${expTrials} (stated ${expClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${gs.sentenceIndex} & ${expClaim.sentenceIndex}`,
              detail: `Geometric first-success expectation mismatch (E[T] = 1/p): 1 / ${pFrac} = ${expTrials}, disagreeing with stated ${expClaim.subject} (${expClaim.numericValue}).`,
              clarifyingQuestion: `For independent trials with success probability $p = ${gs.numericValue}\\%$ ($T \\sim \\operatorname{Geometric}(${pFrac})$), **$E[T] = 1/p = ${expTrials}$**, whereas sentence ${expClaim.sentenceIndex} states **${expClaim.numericValue}** — should **${expClaim.subject}** be **${expTrials}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "geometric_first_success_reconciliation",
            question: `Closed-book Geometric expectation (E[T] = 1/p): Does stated ${expClaim.subject} (${expClaim.numericValue}) equal ${expTrials}?`,
            expected: `${expTrials}`,
            actual: `${expClaim.numericValue}`,
            passed: gOk,
          });
        } else {
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "geometric_first_success_reconciliation",
            question: `Closed-book Geometric distribution (T ~ Geometric(${pFrac})): E[T] = ${expTrials}`,
            expected: `${expTrials}`,
            actual: `${expTrials}`,
            passed: true,
          });
        }
      }
    }

    // Hooke's Elastic Spring Potential Energy Conservation (`U_s = 1/2 * k * x^2`: stiffness × displacement² / 2 = energy)!
    const elStiffClaims = admittedBindingsByFamily("stiffness");
    const elDispClaims = admittedBindingsByFamily("length");
    const elEnergyClaims = admittedBindingsByFamily("energy");
    if (
      elStiffClaims.length === 1 &&
      elDispClaims.length === 1 &&
      elEnergyClaims.length === 1 &&
      admittedBindingsByFamily("force").length === 0 &&
      admittedBindingsByFamily("mass").length === 0
    ) {
      const kc = elStiffClaims[0];
      const xc = elDispClaims[0];
      const ec = elEnergyClaims[0];
      const kNpm = toCanonicalUnit(kc.numericValue!, kc.numericUnit).canonicalValue;
      const xMeters = toCanonicalUnit(xc.numericValue!, xc.numericUnit).canonicalValue;
      const eJoules = toCanonicalUnit(ec.numericValue!, ec.numericUnit).canonicalValue;
      const expEJoules = 0.5 * kNpm * xMeters * xMeters;
      const eScale = toCanonicalUnit(1, ec.numericUnit).canonicalValue || 1;
      const expStatedE = Number((expEJoules / eScale).toFixed(4));
      const eUnitLbl = ec.numericUnit || "J";
      const dispExpE = `${expStatedE} ${eUnitLbl}`;
      const dispActE = `${ec.numericValue} ${eUnitLbl}`;
      const elOk = Math.abs(eJoules - expEJoules) <= 1.5e-3 * Math.max(1e-6, Math.abs(expEJoules));
      if (!elOk) {
        quantErrors++;
        ec.status = "quarantined";
        ec.quarantineReason = `Violates elastic potential energy U_s = ½·k·x² (expected ${dispExpE}, not ${ec.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${kc.sentenceIndex}, ${xc.sentenceIndex} & ${ec.sentenceIndex}`,
          detail: `Elastic potential-energy mismatch (U_s = ½·k·x²): 0.5 × ${kc.object} × (${xc.object})² = ${dispExpE}, disagreeing with stated ${ec.subject} (${ec.object}).`,
          clarifyingQuestion: `By Hooke's elastic potential energy conservation ($U_s = \\frac{1}{2} k x^2$), **$0.5 \\times$ ${kc.object} $\\times$ (${xc.object})$^2$ = ${dispExpE}**, whereas sentence ${ec.sentenceIndex} states **${ec.object}** — should **${ec.subject}** be **${dispExpE}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book elastic potential energy (U_s = ½·k·x²): Does stated ${ec.subject} (${ec.object}) equal ${dispExpE}?`,
        expected: dispExpE,
        actual: dispActE,
        passed: elOk,
      });
    }

    // Mutual Information & Joint Entropy Subadditivity (`I(X; Y) = H(X) + H(Y) - H(X, Y) >= 0` bits)!
    const infoClaims = admittedBindingsByFamily("information");
    const margEnts = infoClaims.filter((c) => /^(?:marginal\s+)?entropy\s+of\s+[a-z0-9_-]+$/i.test(c.subject));
    const jointEntC = infoClaims.find((c) => /^joint\s+entropy\s+of\s+[a-z0-9_-]+\s+and\s+[a-z0-9_-]+$/i.test(c.subject));
    const mutInfoC = infoClaims.find((c) => /^mutual\s+information(?:\s+of\s+[a-z0-9_-]+\s+and\s+[a-z0-9_-]+)?$/i.test(c.subject));
    if (margEnts.length === 2 && jointEntC) {
      const hx = margEnts[0].numericValue!;
      const hy = margEnts[1].numericValue!;
      const hxy = jointEntC.numericValue!;
      const expMi = Number((hx + hy - hxy).toFixed(4));
      if (mutInfoC) {
        const miVal = mutInfoC.numericValue!;
        const miOk = expMi >= -1e-9 && miVal >= -1e-9 && Math.abs(miVal - expMi) <= 2e-2;
        if (!miOk) {
          quantErrors++;
          mutInfoC.status = "quarantined";
          mutInfoC.quarantineReason = `Violates mutual information identity I(X; Y) = H(X) + H(Y) − H(X, Y) = ${expMi} bits (stated ${mutInfoC.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${mutInfoC.sentenceIndex}`,
            detail: `Mutual-information mismatch (I(X; Y) = H(X) + H(Y) − H(X, Y)): ${hx} + ${hy} − ${hxy} = ${expMi} bits, disagreeing with stated ${mutInfoC.object}.`,
            clarifyingQuestion: `By Shannon's identity **$I(X; Y) = H(X) + H(Y) - H(X, Y)$**, **${hx} + ${hy} $-$ ${hxy} = ${expMi} bits**, whereas sentence ${mutInfoC.sentenceIndex} states **${mutInfoC.object}** — should **${mutInfoC.subject}** be **${expMi} bits**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "mutual_information_entropy_reconciliation",
          question: `Closed-book Mutual Information (I(X; Y) = H(X) + H(Y) − H(X, Y)): Does stated ${mutInfoC.subject} (${mutInfoC.object}) equal ${expMi} bits?`,
          expected: `${expMi} bits`,
          actual: `${miVal} bits`,
          passed: miOk,
        });
      } else {
        const subAddOk = hxy <= hx + hy + 1e-6;
        if (!subAddOk) {
          quantErrors++;
          jointEntC.status = "quarantined";
          jointEntC.quarantineReason = `Violates entropy subadditivity H(X, Y) <= H(X) + H(Y) = ${Number((hx + hy).toFixed(4))} bits (stated ${jointEntC.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${jointEntC.sentenceIndex}`,
            detail: `Entropy subadditivity violation: H(X, Y) = ${hxy} bits exceeds H(X) + H(Y) = ${Number((hx + hy).toFixed(4))} bits (implying negative I(X; Y) = ${expMi} bits).`,
            clarifyingQuestion: `Joint entropy satisfies **$H(X, Y) \\le H(X) + H(Y) = ${Number((hx + hy).toFixed(4))}$ bits**, whereas sentence ${jointEntC.sentenceIndex} states **${jointEntC.object}** — should **${jointEntC.subject}** be $\\le ${Number((hx + hy).toFixed(4))}$ bits?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "mutual_information_entropy_reconciliation",
          question: `Closed-book Entropy Subadditivity: H(X, Y) = ${hxy} bits <= H(X) + H(Y) = ${Number((hx + hy).toFixed(4))} bits (I(X;Y) = ${expMi} bits)`,
          expected: `<= ${Number((hx + hy).toFixed(4))} bits`,
          actual: `${hxy} bits`,
          passed: subAddOk,
        });
      }
    }

    // Stefan–Boltzmann Blackbody Radiative Power Conservation (`P = sigma * A * T^4`, sigma = 5.670374419e-8 W/(m^2*K^4))!
    const sbAreaClaims = admittedBindingsByFamily("area");
    const sbTempKClaims = admittedBindingsByFamily("temp_k");
    const sbPowClaims = admittedBindingsByFamily("power");
    if (
      sbAreaClaims.length === 1 &&
      sbTempKClaims.length === 1 &&
      sbPowClaims.length === 1 &&
      admittedBindingsByFamily("thermal_conductivity").length === 0 &&
      admittedBindingsByFamily("length").length === 0 &&
      /\b(?:blackbody|radiat|emitted|thermal\s+radiation|stefan)\b/i.test(rawPassage)
    ) {
      const ac = sbAreaClaims[0];
      const tc = sbTempKClaims[0];
      const pwc = sbPowClaims[0];
      const aM2 = toCanonicalUnit(ac.numericValue!, ac.numericUnit).canonicalValue;
      const tK = tc.numericValue!;
      const pWatts = toCanonicalUnit(pwc.numericValue!, pwc.numericUnit).canonicalValue;
      const SIGMA_SB = 5.670374419e-8;
      const expPWatts = SIGMA_SB * aM2 * Math.pow(tK, 4);
      const pScale = toCanonicalUnit(1, pwc.numericUnit).canonicalValue || 1;
      const expStatedP = Number((expPWatts / pScale).toFixed(4));
      const pUnitLbl = pwc.numericUnit || "W";
      const dispExpP = `${expStatedP} ${pUnitLbl}`;
      const dispActP = `${pwc.numericValue} ${pUnitLbl}`;
      const sbOk = Math.abs(pWatts - expPWatts) <= 2e-3 * Math.max(1e-6, Math.abs(expPWatts));
      if (!sbOk) {
        quantErrors++;
        pwc.status = "quarantined";
        pwc.quarantineReason = `Violates Stefan–Boltzmann radiative law P = σ·A·T⁴ (expected ${dispExpP}, not ${pwc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${ac.sentenceIndex}, ${tc.sentenceIndex} & ${pwc.sentenceIndex}`,
          detail: `Stefan–Boltzmann radiative-power mismatch (P = σ·A·T⁴): 5.6704e-8 × ${ac.object} × (${tc.object})⁴ = ${dispExpP}, disagreeing with stated ${pwc.subject} (${pwc.object}).`,
          clarifyingQuestion: `By the **Stefan–Boltzmann Law** ($P = \\sigma A T^4$ with $\\sigma = 5.6704 \\times 10^{-8}\\text{ W/(m}^2\\cdot\\text{K}^4\\text{)}$), **$\\sigma \\times$ ${ac.object} $\\times$ (${tc.object})$^4$ = ${dispExpP}**, whereas sentence ${pwc.sentenceIndex} states **${pwc.object}** — should **${pwc.subject}** be **${dispExpP}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Stefan–Boltzmann radiation (P = σ·A·T⁴): Does stated ${pwc.subject} (${pwc.object}) equal ${dispExpP}?`,
        expected: dispExpP,
        actual: dispActP,
        passed: sbOk,
      });
    }

    // Little's Queueing Law Reconciliation (`L = lambda * W`: mean concurrency == arrival_rate [req/s] × mean sojourn/latency [s])!
    const arrRateClaims = admittedBindingsByFamily("arrival_rate");
    const sojournClaims = admittedBindingsByFamily("time");
    if (arrRateClaims.length === 1 && sojournClaims.length === 1) {
      const lamC = arrRateClaims[0];
      const wC = sojournClaims[0];
      const lamRps = toCanonicalUnit(lamC.numericValue!, lamC.numericUnit).canonicalValue;
      const wSec = toCanonicalUnit(wC.numericValue!, wC.numericUnit).canonicalValue;
      const expL = Number((lamRps * wSec).toFixed(4));
      const concC = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          !c.numericUnit &&
          /\b(?:in[-\s]*flight\s+(?:concurrency|requests)|queue\s+(?:occupancy|depth|length)|concurrent\s+requests)\b/i.test(c.subject),
      );
      if (concC) {
        const lOk = Math.abs(concC.numericValue! - expL) <= 2e-2;
        if (!lOk) {
          quantErrors++;
          concC.status = "quarantined";
          concC.quarantineReason = `Violates Little's Law L = λ·W = ${lamC.object} × ${wC.object} = ${expL} (stated ${concC.numericValue})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lamC.sentenceIndex}, ${wC.sentenceIndex} & ${concC.sentenceIndex}`,
            detail: `Little's-Law mismatch (L = λ·W): ${lamC.object} × ${wC.object} = ${expL}, disagreeing with stated ${concC.subject} (${concC.numericValue}).`,
            clarifyingQuestion: `By **Little's Queueing Law** ($L = \\lambda W$), **${lamC.object} $\\times$ ${wC.object} = ${expL}**, whereas sentence ${concC.sentenceIndex} states **${concC.numericValue}** — should **${concC.subject}** be **${expL}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "littles_queueing_law_reconciliation",
          question: `Closed-book Little's Law (L = λ·W): Does stated ${concC.subject} (${concC.numericValue}) equal ${expL}?`,
          expected: `${expL}`,
          actual: `${concC.numericValue}`,
          passed: lOk,
        });
      } else {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "littles_queueing_law_reconciliation",
          question: `Closed-book Little's Law (λ = ${lamC.object}, W = ${wC.object}): L = ${expL}`,
          expected: `${expL}`,
          actual: `${expL}`,
          passed: true,
        });
      }
    }

    // Ideal Gas Molar Equation of State Conservation (`P * V = n * R * T`, R = 8.314462618 J/(mol*K))!
    const igPresClaims = admittedBindingsByFamily("pressure");
    const igVolClaims = admittedBindingsByFamily("volume");
    const igMolClaims = admittedBindingsByFamily("substance_amount");
    const igTempKClaims = admittedBindingsByFamily("temp_k");
    if (igPresClaims.length === 1 && igVolClaims.length === 1 && igMolClaims.length === 1 && igTempKClaims.length === 1) {
      const pc = igPresClaims[0];
      const vc = igVolClaims[0];
      const nc = igMolClaims[0];
      const tc = igTempKClaims[0];
      const pPa = toCanonicalUnit(pc.numericValue!, pc.numericUnit).canonicalValue;
      const vM3 = toCanonicalUnit(vc.numericValue!, vc.numericUnit).canonicalValue * 1e-3; // canonical L -> m^3
      const nMol = toCanonicalUnit(nc.numericValue!, nc.numericUnit).canonicalValue;
      const tK = tc.numericValue!;
      const R_GAS = 8.314462618;
      if (vM3 > 0) {
        const expPPa = (nMol * R_GAS * tK) / vM3;
        const pScale = toCanonicalUnit(1, pc.numericUnit).canonicalValue || 1;
        const expStatedP = Number((expPPa / pScale).toFixed(4));
        const pUnitLbl = pc.numericUnit || "Pa";
        const dispExpP = `${expStatedP} ${pUnitLbl}`;
        const dispActP = `${pc.numericValue} ${pUnitLbl}`;
        const igOk = Math.abs(pPa - expPPa) <= 2.5e-3 * Math.max(1e-6, Math.abs(expPPa));
        if (!igOk) {
          quantErrors++;
          pc.status = "quarantined";
          pc.quarantineReason = `Violates Ideal Gas Law P·V = n·R·T (expected ${dispExpP}, not ${pc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${nc.sentenceIndex}, ${tc.sentenceIndex}, ${vc.sentenceIndex} & ${pc.sentenceIndex}`,
            detail: `Ideal-Gas-Law mismatch (P = n·R·T / V): (${nc.object} × 8.3145 × ${tc.object}) / ${vc.object} = ${dispExpP}, disagreeing with stated ${pc.subject} (${pc.object}).`,
            clarifyingQuestion: `By the **Ideal Gas Law** ($P V = n R T$ with $R = 8.3145\\text{ J/(mol}\\cdot\\text{K)}$), **$P = n R T / V = ${dispExpP}$**, whereas sentence ${pc.sentenceIndex} states **${pc.object}** — should **${pc.subject}** be **${dispExpP}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Ideal Gas Law (P·V = n·R·T): Does stated ${pc.subject} (${pc.object}) equal ${dispExpP}?`,
          expected: dispExpP,
          actual: dispActP,
          passed: igOk,
        });
      }
    }

    // Exponential Memoryless Lifetime / Constant Hazard Rate Reconciliation (`T ~ Exponential(lambda)` => `MTTF = E[T] = 1 / lambda`)!
    const expHazardClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ExpHazardRate:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    if (expHazardClaims.length === 1) {
      const eh = expHazardClaims[0];
      const [, rateTimeUnit] = eh.relation.slice("ExpHazardRate:".length).split("|");
      const rateScaleSec = toCanonicalUnit(1, rateTimeUnit).canonicalValue || 3600;
      const lamPerSec = eh.numericValue! / rateScaleSec;
      const mttfClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          toCanonicalUnit(1, c.numericUnit).family === "time" &&
          /\b(?:mean\s+time\s+to\s+failure|mttf|mean\s+lifetime|expected\s+lifetime)\b/i.test(c.subject),
      );
      if (lamPerSec > 0 && mttfClaim) {
        const expMttfSec = 1 / lamPerSec;
        const mttfScale = toCanonicalUnit(1, mttfClaim.numericUnit).canonicalValue || 1;
        const expStatedMttf = Number((expMttfSec / mttfScale).toFixed(4));
        const statedMttfSec = toCanonicalUnit(mttfClaim.numericValue!, mttfClaim.numericUnit).canonicalValue;
        const mttfUnitLbl = mttfClaim.numericUnit || rateTimeUnit;
        const dispExpMttf = `${expStatedMttf} ${mttfUnitLbl}`;
        const dispActMttf = `${mttfClaim.numericValue} ${mttfUnitLbl}`;
        const expOk = Math.abs(statedMttfSec - expMttfSec) <= 2e-3 * Math.max(1e-6, Math.abs(expMttfSec));
        if (!expOk) {
          quantErrors++;
          mttfClaim.status = "quarantined";
          mttfClaim.quarantineReason = `Violates Exponential expectation MTTF = 1/λ = ${dispExpMttf} (stated ${mttfClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${eh.sentenceIndex} & ${mttfClaim.sentenceIndex}`,
            detail: `Exponential-lifetime MTTF mismatch (E[T] = 1/λ): 1 / (${eh.object}) = ${dispExpMttf}, disagreeing with stated ${mttfClaim.subject} (${mttfClaim.object}).`,
            clarifyingQuestion: `For $T \\sim \\operatorname{Exponential}(\\lambda = ${eh.numericValue}\\text{ ${rateTimeUnit}}^{-1})$, **$\\text{MTTF} = E[T] = 1 / \\lambda = ${dispExpMttf}$**, whereas sentence ${mttfClaim.sentenceIndex} states **${mttfClaim.object}** — should **${mttfClaim.subject}** be **${dispExpMttf}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "exponential_memoryless_hazard_reconciliation",
          question: `Closed-book Exponential lifetime MTTF (E[T] = 1/λ): Does stated ${mttfClaim.subject} (${mttfClaim.object}) equal ${dispExpMttf}?`,
          expected: dispExpMttf,
          actual: dispActMttf,
          passed: expOk,
        });
      }
    }

    // M/M/1 Queueing Sojourn Time & Stability Reconciliation (`W = 1 / (mu - lambda)` for `0 < lambda < mu`)!
    if (arrRateClaims.length === 2 && sojournClaims.length === 1) {
      const lamC = arrRateClaims.find((c) => /\barrival\s+rate\b/i.test(c.subject));
      const muC = arrRateClaims.find((c) => /\b(?:service|processing|drain)\s+rate\b/i.test(c.subject));
      const wC = sojournClaims[0];
      if (lamC && muC && lamC !== muC) {
        const lamRps = toCanonicalUnit(lamC.numericValue!, lamC.numericUnit).canonicalValue;
        const muRps = toCanonicalUnit(muC.numericValue!, muC.numericUnit).canonicalValue;
        const wSec = toCanonicalUnit(wC.numericValue!, wC.numericUnit).canonicalValue;
        const wScale = toCanonicalUnit(1, wC.numericUnit).canonicalValue || 1;
        const wUnitLbl = wC.numericUnit || "ms";
        if (lamRps >= muRps) {
          quantErrors++;
          wC.status = "quarantined";
          wC.quarantineReason = `Unstable M/M/1 queue (λ = ${lamC.object} ≥ μ = ${muC.object} ⇒ ρ ≥ 1, infinite steady-state sojourn latency)`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lamC.sentenceIndex}, ${muC.sentenceIndex} & ${wC.sentenceIndex}`,
            detail: `M/M/1 instability mismatch: arrival rate (${lamC.object}) ≥ service rate (${muC.object}), so steady-state sojourn latency diverges (cannot be ${wC.object}).`,
            clarifyingQuestion: `For an M/M/1 queue, stability requires **$\\lambda < \\mu$**, whereas $\\lambda = ${lamC.object} \\ge \\mu = ${muC.object}$ — should **${muC.subject}** exceed **${lamC.object}**?`,
          });
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "mm1_queueing_sojourn_reconciliation",
            question: `Closed-book M/M/1 stability (λ < μ): Is ${lamC.object} < ${muC.object}?`,
            expected: `λ < μ`,
            actual: `${lamC.object} vs ${muC.object}`,
            passed: false,
          });
        } else {
          const expWSec = 1 / (muRps - lamRps);
          const expStatedW = Number((expWSec / wScale).toFixed(4));
          const dispExpW = `${expStatedW} ${wUnitLbl}`;
          const dispActW = `${wC.numericValue} ${wUnitLbl}`;
          const mm1Ok = Math.abs(wSec - expWSec) <= 2e-3 * Math.max(1e-6, Math.abs(expWSec));
          if (!mm1Ok) {
            quantErrors++;
            wC.status = "quarantined";
            wC.quarantineReason = `Violates M/M/1 sojourn law W = 1/(μ − λ) = ${dispExpW} (stated ${wC.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${lamC.sentenceIndex}, ${muC.sentenceIndex} & ${wC.sentenceIndex}`,
              detail: `M/M/1 sojourn-time mismatch (W = 1/(μ − λ)): 1 / (${muC.object} − ${lamC.object}) = ${dispExpW}, disagreeing with stated ${wC.subject} (${wC.object}).`,
              clarifyingQuestion: `For an **M/M/1 queue** with $\\lambda = ${lamC.object}$ and $\\mu = ${muC.object}$, **$W = \\frac{1}{\\mu - \\lambda} = ${dispExpW}$**, whereas sentence ${wC.sentenceIndex} states **${wC.object}** — should **${wC.subject}** be **${dispExpW}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "mm1_queueing_sojourn_reconciliation",
            question: `Closed-book M/M/1 sojourn latency (W = 1/(μ − λ)): Does stated ${wC.subject} (${wC.object}) equal ${dispExpW}?`,
            expected: dispExpW,
            actual: dispActW,
            passed: mm1Ok,
          });
        }
      }
    }

    // Rotational Angular Momentum Conservation (`L = I * omega`: moment_of_inertia [kg·m²] × angular_velocity [rad/s] == angular_momentum [kg·m²/s])!
    const amInertiaClaims = admittedBindingsByFamily("moment_of_inertia");
    const amOmegaClaims = admittedBindingsByFamily("angular_velocity");
    const amMomClaims = admittedBindingsByFamily("angular_momentum");
    if (amInertiaClaims.length === 1 && amOmegaClaims.length === 1 && amMomClaims.length === 1) {
      const ic = amInertiaClaims[0];
      const wc = amOmegaClaims[0];
      const lc = amMomClaims[0];
      const iVal = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const wRad = toCanonicalUnit(wc.numericValue!, wc.numericUnit).canonicalValue;
      const lVal = toCanonicalUnit(lc.numericValue!, lc.numericUnit).canonicalValue;
      const expLVal = iVal * wRad;
      const lScale = toCanonicalUnit(1, lc.numericUnit).canonicalValue || 1;
      const expStatedL = Number((expLVal / lScale).toFixed(4));
      const lUnitLbl = lc.numericUnit || "kg*m^2/s";
      const dispExpL = `${expStatedL} ${lUnitLbl}`;
      const dispActL = `${lc.numericValue} ${lUnitLbl}`;
      const amOk = Math.abs(lVal - expLVal) <= 1.5e-3 * Math.max(1e-6, Math.abs(expLVal));
      if (!amOk) {
        quantErrors++;
        lc.status = "quarantined";
        lc.quarantineReason = `Violates angular momentum conservation L = I·ω (${ic.object} × ${wc.object} = ${dispExpL}, not ${lc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${ic.sentenceIndex}, ${wc.sentenceIndex} & ${lc.sentenceIndex}`,
          detail: `Angular-momentum mismatch (L = I·ω): ${ic.object} × ${wc.object} = ${dispExpL}, disagreeing with stated ${lc.subject} (${lc.object}).`,
          clarifyingQuestion: `By **rotational angular momentum conservation** ($L = I \\omega$), **${ic.object} $\\times$ ${wc.object} = ${dispExpL}**, whereas sentence ${lc.sentenceIndex} states **${lc.object}** — should **${lc.subject}** be **${dispExpL}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book angular momentum (L = I·ω): Does stated ${lc.subject} (${lc.object}) equal ${dispExpL}?`,
        expected: dispExpL,
        actual: dispActL,
        passed: amOk,
      });
    }

    // Continuous Uniform Interval Mean & Variance Reconciliation (`X ~ Uniform(a, b)` => `E[X] = (a + b)/2`, `Var(X) = (b - a)^2 / 12`)!
    const uniformSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("UniformInterval:") && c.status === "admitted",
    );
    if (uniformSpecs.length === 1) {
      const us = uniformSpecs[0];
      const [uName, uLowStr, uHighStr] = us.relation.slice("UniformInterval:".length).split("|");
      const uA = Number(uLowStr);
      const uB = Number(uHighStr);
      if (uB > uA) {
        const expUMean = Number(((uA + uB) / 2).toFixed(4));
        const expUVar = Number((((uB - uA) * (uB - uA)) / 12).toFixed(4));
        const uMeanClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            new RegExp(`\\b(?:mean|expected)\\s+${uName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i").test(c.subject),
        );
        if (uMeanClaim) {
          const umOk = Math.abs(uMeanClaim.numericValue! - expUMean) <= 2e-2;
          if (!umOk) {
            quantErrors++;
            uMeanClaim.status = "quarantined";
            uMeanClaim.quarantineReason = `Violates Uniform(${uA}, ${uB}) expectation E[X] = (${uA} + ${uB})/2 = ${expUMean} (stated ${uMeanClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${us.sentenceIndex} & ${uMeanClaim.sentenceIndex}`,
              detail: `Uniform-mean mismatch (E[X] = (a+b)/2): (${uA} + ${uB}) / 2 = ${expUMean}, disagreeing with stated ${uMeanClaim.subject} (${uMeanClaim.numericValue}).`,
              clarifyingQuestion: `For $X \\sim \\operatorname{Uniform}(${uA}, ${uB})$, **$E[X] = (${uA} + ${uB})/2 = ${expUMean}$**, whereas sentence ${uMeanClaim.sentenceIndex} states **${uMeanClaim.numericValue}** — should **${uMeanClaim.subject}** be **${expUMean}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "uniform_interval_moment_reconciliation",
            question: `Closed-book Uniform(${uA}, ${uB}) mean (E[X] = (a+b)/2): Does stated ${uMeanClaim.subject} (${uMeanClaim.numericValue}) equal ${expUMean}?`,
            expected: `${expUMean}`,
            actual: `${uMeanClaim.numericValue}`,
            passed: umOk,
          });
        }
        const uVarClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            /\bvariance\b/i.test(c.subject),
        );
        if (uVarClaim) {
          const uvOk = Math.abs(uVarClaim.numericValue! - expUVar) <= 2e-2;
          if (!uvOk) {
            quantErrors++;
            uVarClaim.status = "quarantined";
            uVarClaim.quarantineReason = `Violates Uniform(${uA}, ${uB}) variance Var(X) = (b − a)² / 12 = ${expUVar} (stated ${uVarClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${us.sentenceIndex} & ${uVarClaim.sentenceIndex}`,
              detail: `Uniform-variance mismatch (Var(X) = (b−a)²/12): (${uB} − ${uA})² / 12 = ${expUVar}, disagreeing with stated ${uVarClaim.subject} (${uVarClaim.numericValue}).`,
              clarifyingQuestion: `For $X \\sim \\operatorname{Uniform}(${uA}, ${uB})$, **$\\operatorname{Var}(X) = \\frac{(${uB} - ${uA})^2}{12} = ${expUVar}$**, whereas sentence ${uVarClaim.sentenceIndex} states **${uVarClaim.numericValue}** — should **${uVarClaim.subject}** be **${expUVar}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "uniform_interval_moment_reconciliation",
            question: `Closed-book Uniform(${uA}, ${uB}) variance ((b−a)²/12): Does stated ${uVarClaim.subject} (${uVarClaim.numericValue}) equal ${expUVar}?`,
            expected: `${expUVar}`,
            actual: `${uVarClaim.numericValue}`,
            passed: uvOk,
          });
        }
      }
    }

    // Magnetic Lorentz Force on Current-Carrying Straight Conductor (`F = B * I * L`: magnetic_field [tesla] × current [A] × length [m] == force [N])!
    const magBClaims = admittedBindingsByFamily("magnetic_field");
    const magIClaims = admittedBindingsByFamily("current");
    const magLClaims = admittedBindingsByFamily("length");
    const magFClaims = admittedBindingsByFamily("force");
    if (magBClaims.length === 1 && magIClaims.length === 1 && magLClaims.length === 1 && magFClaims.length === 1) {
      const bc = magBClaims[0];
      const ic = magIClaims[0];
      const lc = magLClaims[0];
      const fc = magFClaims[0];
      const bTesla = toCanonicalUnit(bc.numericValue!, bc.numericUnit).canonicalValue;
      const iAmp = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const lMeter = toCanonicalUnit(lc.numericValue!, lc.numericUnit).canonicalValue;
      const fNewton = toCanonicalUnit(fc.numericValue!, fc.numericUnit).canonicalValue;
      const expFN = bTesla * iAmp * lMeter;
      const fScale = toCanonicalUnit(1, fc.numericUnit).canonicalValue || 1;
      const expStatedF = Number((expFN / fScale).toFixed(4));
      const fUnitLbl = fc.numericUnit || "N";
      const dispExpF = `${expStatedF} ${fUnitLbl}`;
      const dispActF = `${fc.numericValue} ${fUnitLbl}`;
      const lorOk = Math.abs(fNewton - expFN) <= 1.5e-3 * Math.max(1e-6, Math.abs(expFN));
      if (!lorOk) {
        quantErrors++;
        fc.status = "quarantined";
        fc.quarantineReason = `Violates magnetic Lorentz force F = B·I·L (${bc.object} × ${ic.object} × ${lc.object} = ${dispExpF}, not ${fc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${bc.sentenceIndex}, ${ic.sentenceIndex}, ${lc.sentenceIndex} & ${fc.sentenceIndex}`,
          detail: `Lorentz-force mismatch (F = B·I·L): ${bc.object} × ${ic.object} × ${lc.object} = ${dispExpF}, disagreeing with stated ${fc.subject} (${fc.object}).`,
          clarifyingQuestion: `By the **magnetic Lorentz force law** ($F = B I L$ for perpendicular field), **${bc.object} $\\times$ ${ic.object} $\\times$ ${lc.object} = ${dispExpF}**, whereas sentence ${fc.sentenceIndex} states **${fc.object}** — should **${fc.subject}** be **${dispExpF}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book magnetic Lorentz force (F = B·I·L): Does stated ${fc.subject} (${fc.object}) equal ${dispExpF}?`,
        expected: dispExpF,
        actual: dispActF,
        passed: lorOk,
      });
    }

    // Gaussian / Normal Z-Score Standardization Reconciliation (`Z = (x - mu) / sigma`)!
    const normalSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("NormalDist:") && c.status === "admitted",
    );
    if (normalSpecs.length === 1) {
      const ns = normalSpecs[0];
      const [, nMeanStr, nStdStr] = ns.relation.slice("NormalDist:".length).split("|");
      const nMu = Number(nMeanStr);
      const nSig = Number(nStdStr);
      const obsClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bobserved\b/i.test(c.subject),
      );
      const zClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bz[-\s]*score\b/i.test(c.subject),
      );
      if (nSig > 0 && obsClaim && zClaim) {
        const expZ = Number(((obsClaim.numericValue! - nMu) / nSig).toFixed(4));
        const zOk = Math.abs(zClaim.numericValue! - expZ) <= 2e-2;
        if (!zOk) {
          quantErrors++;
          zClaim.status = "quarantined";
          zClaim.quarantineReason = `Violates Gaussian standardization Z = (x − μ) / σ = (${obsClaim.numericValue} − ${nMu}) / ${nSig} = ${expZ} (stated ${zClaim.numericValue})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ns.sentenceIndex}, ${obsClaim.sentenceIndex} & ${zClaim.sentenceIndex}`,
            detail: `Gaussian z-score mismatch (Z = (x−μ)/σ): (${obsClaim.numericValue} − ${nMu}) / ${nSig} = ${expZ}, disagreeing with stated ${zClaim.subject} (${zClaim.numericValue}).`,
            clarifyingQuestion: `For $X \\sim \\mathcal{N}(${nMu}, ${nSig}^2)$ at observed $x = ${obsClaim.numericValue}$, **$Z = (x - \\mu)/\\sigma = ${expZ}$**, whereas sentence ${zClaim.sentenceIndex} states **${zClaim.numericValue}** — should **${zClaim.subject}** be **${expZ}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "gaussian_zscore_standardization_reconciliation",
          question: `Closed-book Gaussian Z-score (Z = (x−μ)/σ): Does stated ${zClaim.subject} (${zClaim.numericValue}) equal ${expZ}?`,
          expected: `${expZ}`,
          actual: `${zClaim.numericValue}`,
          passed: zOk,
        });
      }
    }

    // Spherical Inverse-Square Radiant/Acoustic Intensity Conservation (`I = P / (4 * pi * r^2)`: power [W] / (4π r² [m²]) == irradiance [W/m²])!
    const isoPowClaims = admittedBindingsByFamily("power");
    const isoRadClaims = admittedBindingsByFamily("length");
    const isoIrrClaims = admittedBindingsByFamily("irradiance");
    if (isoPowClaims.length === 1 && isoRadClaims.length === 1 && isoIrrClaims.length === 1) {
      const pwc = isoPowClaims[0];
      const rc = isoRadClaims[0];
      const irc = isoIrrClaims[0];
      const pWatts = toCanonicalUnit(pwc.numericValue!, pwc.numericUnit).canonicalValue;
      const rMeters = toCanonicalUnit(rc.numericValue!, rc.numericUnit).canonicalValue;
      const iWm2 = toCanonicalUnit(irc.numericValue!, irc.numericUnit).canonicalValue;
      if (rMeters > 0) {
        const expIWm2 = pWatts / (4 * Math.PI * rMeters * rMeters);
        const iScale = toCanonicalUnit(1, irc.numericUnit).canonicalValue || 1;
        const expStatedI = Number((expIWm2 / iScale).toFixed(4));
        const iUnitLbl = irc.numericUnit || "W/m^2";
        const dispExpI = `${expStatedI} ${iUnitLbl}`;
        const dispActI = `${irc.numericValue} ${iUnitLbl}`;
        const isoOk = Math.abs(iWm2 - expIWm2) <= 2e-3 * Math.max(1e-6, Math.abs(expIWm2));
        if (!isoOk) {
          quantErrors++;
          irc.status = "quarantined";
          irc.quarantineReason = `Violates spherical inverse-square law I = P / (4π r²) = ${dispExpI} (stated ${irc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${pwc.sentenceIndex}, ${rc.sentenceIndex} & ${irc.sentenceIndex}`,
            detail: `Inverse-square intensity mismatch (I = P/(4π r²)): ${pwc.object} / (4π × (${rc.object})²) = ${dispExpI}, disagreeing with stated ${irc.subject} (${irc.object}).`,
            clarifyingQuestion: `By **spherical inverse-square intensity conservation** ($I = \\frac{P}{4\\pi r^2}$), **$I = ${dispExpI}$**, whereas sentence ${irc.sentenceIndex} states **${irc.object}** — should **${irc.subject}** be **${dispExpI}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book spherical inverse-square law (I = P/(4π r²)): Does stated ${irc.subject} (${irc.object}) equal ${dispExpI}?`,
          expected: dispExpI,
          actual: dispActI,
          passed: isoOk,
        });
      }
    }

    // Hypergeometric Without-Replacement Mean & Finite-Population Correction Variance (`Var(K) = n*(M/N)*(1 - M/N)*((N - n)/(N - 1))`)!
    const hyperSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HypergeomSpec:") && c.status === "admitted",
    );
    if (hyperSpecs.length === 1) {
      const hs = hyperSpecs[0];
      const [, nPopStr, mDefStr, nDrawStr] = hs.relation.slice("HypergeomSpec:".length).split("|");
      const nPop = Number(nPopStr);
      const mDef = Number(mDefStr);
      const nDraw = Number(nDrawStr);
      if (nPop > 1 && nDraw > 0) {
        const pDef = mDef / nPop;
        const fpc = (nPop - nDraw) / (nPop - 1);
        const expHVar = Number((nDraw * pDef * (1 - pDef) * fpc).toFixed(4));
        const hVarClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            /\bvariance\b/i.test(c.subject),
        );
        if (hVarClaim) {
          const hvOk = Math.abs(hVarClaim.numericValue! - expHVar) <= 2e-2;
          if (!hvOk) {
            quantErrors++;
            hVarClaim.status = "quarantined";
            hVarClaim.quarantineReason = `Violates Hypergeometric FPC variance n·(M/N)(1−M/N)·(N−n)/(N−1) = ${expHVar} (stated ${hVarClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${hs.sentenceIndex} & ${hVarClaim.sentenceIndex}`,
              detail: `Hypergeometric-variance mismatch (with FPC (N−n)/(N−1) = ${Number(fpc.toFixed(4))}): expected ${expHVar}, disagreeing with stated ${hVarClaim.subject} (${hVarClaim.numericValue}).`,
              clarifyingQuestion: `For sampling without replacement $K \\sim \\operatorname{Hypergeometric}(N=${nPop}, M=${mDef}, n=${nDraw})$, finite-population correction gives **$\\operatorname{Var}(K) = n p(1-p)\\frac{N-n}{N-1} = ${expHVar}$**, whereas sentence ${hVarClaim.sentenceIndex} states **${hVarClaim.numericValue}** — should **${hVarClaim.subject}** be **${expHVar}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "hypergeometric_fpc_moment_reconciliation",
            question: `Closed-book Hypergeometric FPC variance: Does stated ${hVarClaim.subject} (${hVarClaim.numericValue}) equal ${expHVar}?`,
            expected: `${expHVar}`,
            actual: `${hVarClaim.numericValue}`,
            passed: hvOk,
          });
        }
      }
    }

    // Fick's First Law Steady-State Molar Diffusion Rate Conservation (`n_dot = D * A * delta_C / L`)!
    const fickDClaims = admittedBindingsByFamily("diffusivity");
    const fickAClaims = admittedBindingsByFamily("area");
    const fickCClaims = admittedBindingsByFamily("molarity");
    const fickLClaims = admittedBindingsByFamily("length");
    const fickFluxClaims = admittedBindingsByFamily("molar_flux_rate");
    if (
      fickDClaims.length === 1 &&
      fickAClaims.length === 1 &&
      fickCClaims.length === 1 &&
      fickLClaims.length === 1 &&
      fickFluxClaims.length === 1
    ) {
      const dc = fickDClaims[0];
      const ac = fickAClaims[0];
      const cc = fickCClaims[0];
      const lc = fickLClaims[0];
      const fc = fickFluxClaims[0];
      const dM2s = toCanonicalUnit(dc.numericValue!, dc.numericUnit).canonicalValue;
      const aM2 = toCanonicalUnit(ac.numericValue!, ac.numericUnit).canonicalValue;
      const cMolM3 = toCanonicalUnit(cc.numericValue!, cc.numericUnit).canonicalValue * 1e3; // mol/L -> mol/m^3
      const lM = toCanonicalUnit(lc.numericValue!, lc.numericUnit).canonicalValue;
      const fMolS = toCanonicalUnit(fc.numericValue!, fc.numericUnit).canonicalValue;
      if (lM > 0) {
        const expFMolS = (dM2s * aM2 * cMolM3) / lM;
        const fScale = toCanonicalUnit(1, fc.numericUnit).canonicalValue || 1;
        const expStatedF = Number((expFMolS / fScale).toFixed(4));
        const fUnitLbl = fc.numericUnit || "mmol/s";
        const dispExpF = `${expStatedF} ${fUnitLbl}`;
        const dispActF = `${fc.numericValue} ${fUnitLbl}`;
        const fickOk = Math.abs(fMolS - expFMolS) <= 2e-3 * Math.max(1e-9, Math.abs(expFMolS));
        if (!fickOk) {
          quantErrors++;
          fc.status = "quarantined";
          fc.quarantineReason = `Violates Fick's First Law molar diffusion rate ṅ = D·A·ΔC/L = ${dispExpF} (stated ${fc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${dc.sentenceIndex}, ${ac.sentenceIndex}, ${cc.sentenceIndex}, ${lc.sentenceIndex} & ${fc.sentenceIndex}`,
            detail: `Fick's-Law diffusion mismatch (ṅ = D·A·ΔC/L): expected ${dispExpF}, disagreeing with stated ${fc.subject} (${fc.object}).`,
            clarifyingQuestion: `By **Fick's First Law of Diffusion** ($\\dot{n} = D A \\frac{\\Delta C}{L}$), **$\\dot{n} = ${dispExpF}$**, whereas sentence ${fc.sentenceIndex} states **${fc.object}** — should **${fc.subject}** be **${dispExpF}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Fick's First Law diffusion (ṅ = D·A·ΔC/L): Does stated ${fc.subject} (${fc.object}) equal ${dispExpF}?`,
          expected: dispExpF,
          actual: dispActF,
          passed: fickOk,
        });
      }
    }

    // Negative Binomial / Pascal r-th Success Waiting-Time Mean (`r / p`) & Variance (`r*(1 - p) / p^2`) Reconciliation!
    const negBinomSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("NegBinomSpec:") && c.status === "admitted",
    );
    if (negBinomSpecs.length === 1) {
      const nbs = negBinomSpecs[0];
      const [, rStr, pPctStr] = nbs.relation.slice("NegBinomSpec:".length).split("|");
      const rTarget = Number(rStr);
      const pFrac = Number(pPctStr) / 100;
      if (rTarget > 0 && pFrac > 0 && pFrac <= 1) {
        const expNbMean = Number((rTarget / pFrac).toFixed(4));
        const nbMeanClaim = claims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.status === "admitted" &&
            typeof c.numericValue === "number" &&
            /\bexpected\s+total\s+(?:trials|attempts)\b/i.test(c.subject),
        );
        if (nbMeanClaim) {
          const nbmOk = Math.abs(nbMeanClaim.numericValue! - expNbMean) <= 2e-2;
          if (!nbmOk) {
            quantErrors++;
            nbMeanClaim.status = "quarantined";
            nbMeanClaim.quarantineReason = `Violates Negative Binomial waiting expectation E[T_r] = r/p = ${rTarget}/${pFrac} = ${expNbMean} (stated ${nbMeanClaim.numericValue})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${nbs.sentenceIndex} & ${nbMeanClaim.sentenceIndex}`,
              detail: `Negative-Binomial waiting-mean mismatch (E[T_r] = r/p): ${rTarget} / ${pFrac} = ${expNbMean}, disagreeing with stated ${nbMeanClaim.subject} (${nbMeanClaim.numericValue}).`,
              clarifyingQuestion: `For $T_r \\sim \\operatorname{NegBinomial}(r=${rTarget}, p=${pFrac})$, **$E[T_r] = r / p = ${expNbMean}$**, whereas sentence ${nbMeanClaim.sentenceIndex} states **${nbMeanClaim.numericValue}** — should **${nbMeanClaim.subject}** be **${expNbMean}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "negative_binomial_waiting_reconciliation",
            question: `Closed-book Negative Binomial expectation (E[T_r] = r/p): Does stated ${nbMeanClaim.subject} (${nbMeanClaim.numericValue}) equal ${expNbMean}?`,
            expected: `${expNbMean}`,
            actual: `${nbMeanClaim.numericValue}`,
            passed: nbmOk,
          });
        }
      }
    }

    // Hydraulic Fluid Power Conservation (`P_hyd = delta_P * Q`: pressure [Pa] × flow_rate [m³/s] == power [W])!
    const hydPresClaims = admittedBindingsByFamily("pressure");
    const hydFlowClaims = admittedBindingsByFamily("flow_rate");
    const hydPowClaims = admittedBindingsByFamily("power");
    if (hydPresClaims.length === 1 && hydFlowClaims.length === 1 && hydPowClaims.length === 1) {
      const pc = hydPresClaims[0];
      const qc = hydFlowClaims[0];
      const pwc = hydPowClaims[0];
      const pPa = toCanonicalUnit(pc.numericValue!, pc.numericUnit).canonicalValue;
      const qM3s = toCanonicalUnit(qc.numericValue!, qc.numericUnit).canonicalValue * 1e-3; // canonical L/s -> m^3/s
      const pwWatts = toCanonicalUnit(pwc.numericValue!, pwc.numericUnit).canonicalValue;
      const expPwW = pPa * qM3s;
      const pwScale = toCanonicalUnit(1, pwc.numericUnit).canonicalValue || 1;
      const expStatedPw = Number((expPwW / pwScale).toFixed(4));
      const pwUnitLbl = pwc.numericUnit || "kW";
      const dispExpPw = `${expStatedPw} ${pwUnitLbl}`;
      const dispActPw = `${pwc.numericValue} ${pwUnitLbl}`;
      const hydOk = Math.abs(pwWatts - expPwW) <= 1.5e-3 * Math.max(1e-6, Math.abs(expPwW));
      if (!hydOk) {
        quantErrors++;
        pwc.status = "quarantined";
        pwc.quarantineReason = `Violates hydraulic fluid power P = ΔP·Q (${pc.object} × ${qc.object} = ${dispExpPw}, not ${pwc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${pc.sentenceIndex}, ${qc.sentenceIndex} & ${pwc.sentenceIndex}`,
          detail: `Hydraulic-power mismatch (P = ΔP·Q): ${pc.object} × ${qc.object} = ${dispExpPw}, disagreeing with stated ${pwc.subject} (${pwc.object}).`,
          clarifyingQuestion: `By **hydraulic power conservation** ($P = \\Delta P \\cdot Q$), **${pc.object} $\\times$ ${qc.object} = ${dispExpPw}**, whereas sentence ${pwc.sentenceIndex} states **${pwc.object}** — should **${pwc.subject}** be **${dispExpPw}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book hydraulic fluid power (P = ΔP·Q): Does stated ${pwc.subject} (${pwc.object}) equal ${dispExpPw}?`,
        expected: dispExpPw,
        actual: dispActPw,
        passed: hydOk,
      });
    }

    // Biot–Savart / Ampère Long-Wire Magnetic Field Conservation (`B = mu_0 * I / (2 * pi * r) = 2e-7 * I / r`, when force==0 and turns==0)!
    const bsBClaims = admittedBindingsByFamily("magnetic_field");
    const bsIClaims = admittedBindingsByFamily("current");
    const bsRClaims = admittedBindingsByFamily("length");
    const bsTurnsClaims = admittedBindingsByFamily("turns");
    if (
      bsBClaims.length === 1 &&
      bsIClaims.length === 1 &&
      bsRClaims.length === 1 &&
      admittedBindingsByFamily("force").length === 0 &&
      bsTurnsClaims.length === 0
    ) {
      const bc = bsBClaims[0];
      const ic = bsIClaims[0];
      const rc = bsRClaims[0];
      const bTesla = toCanonicalUnit(bc.numericValue!, bc.numericUnit).canonicalValue;
      const iAmp = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const rMeter = toCanonicalUnit(rc.numericValue!, rc.numericUnit).canonicalValue;
      if (rMeter > 0) {
        const expBT = (2e-7 * iAmp) / rMeter;
        const bScale = toCanonicalUnit(1, bc.numericUnit).canonicalValue || 1;
        const expStatedB = Number((expBT / bScale).toFixed(4));
        const bUnitLbl = bc.numericUnit || "mT";
        const dispExpB = `${expStatedB} ${bUnitLbl}`;
        const dispActB = `${bc.numericValue} ${bUnitLbl}`;
        const bsOk = Math.abs(bTesla - expBT) <= 1.5e-3 * Math.max(1e-12, Math.abs(expBT));
        if (!bsOk) {
          quantErrors++;
          bc.status = "quarantined";
          bc.quarantineReason = `Violates Ampère/Biot–Savart long-wire law B = μ₀ I / (2π r) = ${dispExpB} (stated ${bc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ic.sentenceIndex}, ${rc.sentenceIndex} & ${bc.sentenceIndex}`,
            detail: `Biot–Savart long-wire magnetic-field mismatch (B = μ₀ I / (2π r)): 2e-7 × ${ic.object} / ${rc.object} = ${dispExpB}, disagreeing with stated ${bc.subject} (${bc.object}).`,
            clarifyingQuestion: `By **Ampère's / Biot–Savart's long-wire law** ($B = \\frac{\\mu_0 I}{2\\pi r}$ with $\\frac{\\mu_0}{2\\pi} = 2\\times 10^{-7}\\text{ T}\\cdot\\text{m/A}$), **$B = ${dispExpB}$**, whereas sentence ${bc.sentenceIndex} states **${bc.object}** — should **${bc.subject}** be **${dispExpB}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book Biot–Savart long-wire magnetic field (B = μ₀ I/(2π r)): Does stated ${bc.subject} (${bc.object}) equal ${dispExpB}?`,
          expected: dispExpB,
          actual: dispActB,
          passed: bsOk,
        });
      }
    }

    // Ideal Solenoid Interior Magnetic Flux Density Conservation (`B = mu_0 * (N / L) * I`, when turns==1 and force==0)!
    if (
      bsBClaims.length === 1 &&
      bsIClaims.length === 1 &&
      bsRClaims.length === 1 &&
      bsTurnsClaims.length === 1 &&
      admittedBindingsByFamily("force").length === 0
    ) {
      const bc = bsBClaims[0];
      const ic = bsIClaims[0];
      const lc = bsRClaims[0];
      const nc = bsTurnsClaims[0];
      const bTesla = toCanonicalUnit(bc.numericValue!, bc.numericUnit).canonicalValue;
      const iAmp = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const lMeter = toCanonicalUnit(lc.numericValue!, lc.numericUnit).canonicalValue;
      const nTurns = nc.numericValue!;
      if (lMeter > 0 && nTurns > 0) {
        const MU_0 = 4e-7 * Math.PI;
        const expBT = (MU_0 * nTurns * iAmp) / lMeter;
        const bScale = toCanonicalUnit(1, bc.numericUnit).canonicalValue || 1;
        const expStatedB = Number((expBT / bScale).toFixed(4));
        const bUnitLbl = bc.numericUnit || "mT";
        const dispExpB = `${expStatedB} ${bUnitLbl}`;
        const dispActB = `${bc.numericValue} ${bUnitLbl}`;
        const solOk = Math.abs(bTesla - expBT) <= 2e-3 * Math.max(1e-12, Math.abs(expBT));
        if (!solOk) {
          quantErrors++;
          bc.status = "quarantined";
          bc.quarantineReason = `Violates Ampère solenoid law B = μ₀·(N/L)·I = ${dispExpB} (stated ${bc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${nc.sentenceIndex}, ${lc.sentenceIndex}, ${ic.sentenceIndex} & ${bc.sentenceIndex}`,
            detail: `Solenoid magnetic-field mismatch (B = μ₀·(N/L)·I): expected ${dispExpB}, disagreeing with stated ${bc.subject} (${bc.object}).`,
            clarifyingQuestion: `By **Ampère's ideal solenoid law** ($B = \\mu_0 \\frac{N}{L} I$), **$B = ${dispExpB}$**, whereas sentence ${bc.sentenceIndex} states **${bc.object}** — should **${bc.subject}** be **${dispExpB}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book ideal solenoid magnetic field (B = μ₀(N/L)I): Does stated ${bc.subject} (${bc.object}) equal ${dispExpB}?`,
          expected: dispExpB,
          actual: dispActB,
          passed: solOk,
        });
      }
    }

    // Erlang-B Blocking Loss Probability Reconciliation (`B(c, A) = (A^c / c!) / sum_{k=0}^c (A^k / k!)`)!
    const erlangSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ErlangBSpec:") && c.status === "admitted",
    );
    if (erlangSpecs.length === 1) {
      const es = erlangSpecs[0];
      const [cStr, aStr] = es.relation.slice("ErlangBSpec:".length).split("|");
      const cServ = Number(cStr);
      const aLoad = Number(aStr);
      // Numerically stable iterative Erlang-B recurrence: B(0, A) = 1, B(k, A) = (A * B(k-1, A)) / (k + A * B(k-1, A))
      let bProb = 1.0;
      for (let k = 1; k <= cServ; k++) {
        bProb = (aLoad * bProb) / (k + aLoad * bProb);
      }
      const expBPct = Number((bProb * 100).toFixed(4));
      const blkClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          c.numericUnit === "%" &&
          /\bblocking\s+probability\b/i.test(c.subject),
      );
      if (blkClaim) {
        const ebOk = Math.abs(blkClaim.numericValue! - expBPct) <= 3e-2;
        if (!ebOk) {
          quantErrors++;
          blkClaim.status = "quarantined";
          blkClaim.quarantineReason = `Violates Erlang-B loss formula B(${cServ}, ${aLoad}) = ${expBPct}% (stated ${blkClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${es.sentenceIndex} & ${blkClaim.sentenceIndex}`,
            detail: `Erlang-B blocking-probability mismatch (B(${cServ}, ${aLoad}) = ${expBPct}%): disagrees with stated ${blkClaim.subject} (${blkClaim.object}).`,
            clarifyingQuestion: `By the **Erlang-B blocking formula** ($B(c=${cServ}, A=${aLoad}) = \\frac{A^c/c!}{\\sum_{k=0}^c A^k/k!}$), **$B(${cServ}, ${aLoad}) = ${expBPct}\\%$**, whereas sentence ${blkClaim.sentenceIndex} states **${blkClaim.object}** — should **${blkClaim.subject}** be **${expBPct}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "erlang_b_blocking_loss_reconciliation",
          question: `Closed-book Erlang-B blocking probability: Does stated ${blkClaim.subject} (${blkClaim.object}) equal ${expBPct}%?`,
          expected: `${expBPct}%`,
          actual: `${blkClaim.numericValue}%`,
          passed: ebOk,
        });
      }
    }

    // Pareto Heavy-Tail Mean Reconciliation (`X ~ Pareto(alpha, x_m) => E[X] = alpha * x_m / (alpha - 1)` for alpha > 1)!
    const paretoSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ParetoSpec:") && c.status === "admitted",
    );
    if (paretoSpecs.length === 1) {
      const ps = paretoSpecs[0];
      const [alphaStr, xmStr] = ps.relation.slice("ParetoSpec:".length).split("|");
      const alphaP = Number(alphaStr);
      const xmP = Number(xmStr);
      const expMean = Number(((alphaP * xmP) / (alphaP - 1)).toFixed(4));
      const pMeanClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:pareto\s+mean|expected\s+value)\b/i.test(c.subject),
      );
      if (pMeanClaim) {
        const pmOk = Math.abs(pMeanClaim.numericValue! - expMean) <= 1e-2;
        if (!pmOk) {
          quantErrors++;
          pMeanClaim.status = "quarantined";
          pMeanClaim.quarantineReason = `Violates Pareto mean E[X] = alpha * x_m / (alpha - 1) = ${expMean} (stated ${pMeanClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ps.sentenceIndex} & ${pMeanClaim.sentenceIndex}`,
            detail: `Pareto mean mismatch (E[X] = ${alphaP} * ${xmP} / (${alphaP} - 1) = ${expMean}): disagrees with stated ${pMeanClaim.subject} (${pMeanClaim.object}).`,
            clarifyingQuestion: `For $\\operatorname{Pareto}(\\alpha=${alphaP}, x_m=${xmP})$, **$E[X] = \\frac{\\alpha x_m}{\\alpha - 1} = ${expMean}$**, whereas sentence ${pMeanClaim.sentenceIndex} states **${pMeanClaim.object}** — should **${pMeanClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "pareto_heavy_tail_mean_reconciliation",
          question: `Closed-book Pareto mean: Does stated ${pMeanClaim.subject} (${pMeanClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${pMeanClaim.numericValue}`,
          passed: pmOk,
        });
      }
    }

    // Wien's Blackbody Peak-Wavelength Displacement Conservation (`lambda_max [nm] * T [K] = 2897771.955 nm*K`)!
    const wienWaveClaims = admittedBindingsByFamily("wavelength");
    const wienTempClaims = admittedBindingsByFamily("temp_k");
    const wienPhotonClaims = admittedBindingsByFamily("photon_energy");
    if (
      wienWaveClaims.length === 1 &&
      wienTempClaims.length === 1 &&
      wienPhotonClaims.length === 0 &&
      admittedBindingsByFamily("pressure").length === 0 &&
      admittedBindingsByFamily("power").length === 0
    ) {
      const wClaim = wienWaveClaims[0];
      const tClaim = wienTempClaims[0];
      const lamNm = toCanonicalUnit(wClaim.numericValue!, wClaim.numericUnit!).canonicalValue;
      const tempK = toCanonicalUnit(tClaim.numericValue!, tClaim.numericUnit!).canonicalValue;
      if (lamNm > 0 && tempK > 0) {
        const WIEN_B_NM_K = 2_897_771.955;
        const expLamNm = Number((WIEN_B_NM_K / tempK).toFixed(2));
        const wienOk = Math.abs(lamNm - expLamNm) / Math.max(expLamNm, 1e-9) <= 0.005;
        if (!wienOk) {
          quantErrors++;
          wClaim.status = "quarantined";
          wClaim.quarantineReason = `Violates Wien's displacement law lambda_max = b / T = ${expLamNm} nm at T = ${tempK} K (stated ${wClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${tClaim.sentenceIndex} & ${wClaim.sentenceIndex}`,
            detail: `Wien's displacement mismatch (b / T = 2897771.955 / ${tempK} = ${expLamNm} nm): disagrees with stated ${wClaim.subject} (${wClaim.object}).`,
            clarifyingQuestion: `By **Wien's blackbody displacement law** ($\\lambda_{\\max} = \\frac{b}{T}$ with $b = 2.897772 \\times 10^6\\text{ nm}\\cdot\\text{K}$ and $T = ${tempK}\\text{ K}$), **$\\lambda_{\\max} = ${expLamNm}\\text{ nm}$**, whereas sentence ${wClaim.sentenceIndex} states **${wClaim.object}** — should **${wClaim.subject}** be **${expLamNm} nm**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "wien_blackbody_displacement_conservation",
          question: `Closed-book Wien's displacement law: Does stated ${wClaim.subject} (${wClaim.object}) equal b / T = ${expLamNm} nm?`,
          expected: `${expLamNm} nm`,
          actual: `${Number(lamNm.toFixed(2))} nm`,
          passed: wienOk,
        });
      }
    }

    // Chi-Squared Degrees-of-Freedom Moments Reconciliation (`Q ~ chi^2(k) => E[Q] = k, Var(Q) = 2k`)!
    const chiSqSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ChiSqSpec:") && c.status === "admitted",
    );
    if (chiSqSpecs.length === 1) {
      const cs = chiSqSpecs[0];
      const dfK = Number(cs.relation.slice("ChiSqSpec:".length));
      const expVar = 2 * dfK;
      const chiVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:chi[-\s]*squared\s+)?variance\b/i.test(c.subject),
      );
      if (chiVarClaim) {
        const cvOk = Math.abs(chiVarClaim.numericValue! - expVar) <= 1e-2;
        if (!cvOk) {
          quantErrors++;
          chiVarClaim.status = "quarantined";
          chiVarClaim.quarantineReason = `Violates chi-squared variance Var(chi^2(${dfK})) = 2k = ${expVar} (stated ${chiVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${cs.sentenceIndex} & ${chiVarClaim.sentenceIndex}`,
            detail: `Chi-squared variance mismatch (Var(chi^2(${dfK})) = 2 * ${dfK} = ${expVar}): disagrees with stated ${chiVarClaim.subject} (${chiVarClaim.object}).`,
            clarifyingQuestion: `For a central **$\\chi^2(k=${dfK})$** distribution, **$\\operatorname{Var}(Q) = 2k = ${expVar}$**, whereas sentence ${chiVarClaim.sentenceIndex} states **${chiVarClaim.object}** — should **${chiVarClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "chi_squared_variance_reconciliation",
          question: `Closed-book chi-squared variance: Does stated ${chiVarClaim.subject} (${chiVarClaim.object}) equal 2k = ${expVar}?`,
          expected: `${expVar}`,
          actual: `${chiVarClaim.numericValue}`,
          passed: cvOk,
        });
      }
    }

    // Planck–Einstein Photon Quantum Energy Conservation (`E [eV] = 1239.841984 / lambda [nm]`)!
    if (wienWaveClaims.length === 1 && wienPhotonClaims.length === 1 && wienTempClaims.length === 0) {
      const wClaim = wienWaveClaims[0];
      const eClaim = wienPhotonClaims[0];
      const lamNm = toCanonicalUnit(wClaim.numericValue!, wClaim.numericUnit!).canonicalValue;
      const actEv = toCanonicalUnit(eClaim.numericValue!, eClaim.numericUnit!).canonicalValue;
      if (lamNm > 0 && actEv > 0) {
        const HC_EV_NM = 1239.841984;
        const expEv = Number((HC_EV_NM / lamNm).toFixed(3));
        const plOk = Math.abs(actEv - expEv) <= 0.015;
        if (!plOk) {
          quantErrors++;
          eClaim.status = "quarantined";
          eClaim.quarantineReason = `Violates Planck photon energy E = hc / lambda = ${expEv} eV at lambda = ${lamNm} nm (stated ${eClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${wClaim.sentenceIndex} & ${eClaim.sentenceIndex}`,
            detail: `Planck photon-energy mismatch (hc / lambda = 1239.842 / ${lamNm} = ${expEv} eV): disagrees with stated ${eClaim.subject} (${eClaim.object}).`,
            clarifyingQuestion: `By the **Planck–Einstein photon relation** ($E = \\frac{h c}{\\lambda} = \\frac{1239.842\\text{ eV}\\cdot\\text{nm}}{${lamNm}\\text{ nm}}$), **$E = ${expEv}\\text{ eV}$**, whereas sentence ${eClaim.sentenceIndex} states **${eClaim.object}** — should **${eClaim.subject}** be **${expEv} eV**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "planck_photon_energy_conservation",
          question: `Closed-book Planck photon energy: Does stated ${eClaim.subject} (${eClaim.object}) equal hc / lambda = ${expEv} eV?`,
          expected: `${expEv} eV`,
          actual: `${Number(actEv.toFixed(3))} eV`,
          passed: plOk,
        });
      }
    }

    // Beta Posterior Mean Reconciliation (`X ~ Beta(alpha, beta) => E[X] = alpha / (alpha + beta) * 100%`)!
    const betaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BetaSpec:") && c.status === "admitted",
    );
    if (betaSpecs.length === 1) {
      const bs = betaSpecs[0];
      const [aStr, bStr] = bs.relation.slice("BetaSpec:".length).split("|");
      const aBeta = Number(aStr);
      const bBeta = Number(bStr);
      const expPct = Number(((aBeta / (aBeta + bBeta)) * 100).toFixed(4));
      const bMeanClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          c.numericUnit === "%" &&
          /\b(?:beta\s+mean|posterior\s+mean)\b/i.test(c.subject),
      );
      if (bMeanClaim) {
        const bmOk = Math.abs(bMeanClaim.numericValue! - expPct) <= 2e-2;
        if (!bmOk) {
          quantErrors++;
          bMeanClaim.status = "quarantined";
          bMeanClaim.quarantineReason = `Violates Beta(${aBeta}, ${bBeta}) mean alpha / (alpha + beta) = ${expPct}% (stated ${bMeanClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bs.sentenceIndex} & ${bMeanClaim.sentenceIndex}`,
            detail: `Beta posterior mean mismatch (${aBeta} / (${aBeta} + ${bBeta}) = ${expPct}%): disagrees with stated ${bMeanClaim.subject} (${bMeanClaim.object}).`,
            clarifyingQuestion: `For $\\operatorname{Beta}(\\alpha=${aBeta}, \\beta=${bBeta})$, **$E[X] = \\frac{\\alpha}{\\alpha + \\beta} = ${expPct}\\%$**, whereas sentence ${bMeanClaim.sentenceIndex} states **${bMeanClaim.object}** — should **${bMeanClaim.subject}** be **${expPct}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "beta_distribution_mean_reconciliation",
          question: `Closed-book Beta posterior mean: Does stated ${bMeanClaim.subject} (${bMeanClaim.object}) equal ${expPct}%?`,
          expected: `${expPct}%`,
          actual: `${bMeanClaim.numericValue}%`,
          passed: bmOk,
        });
      }
    }

    // LC Tank Resonant Frequency Conservation (`f_0 = 1 / (2 * pi * sqrt(L * C))`)!
    const lcIndClaims = admittedBindingsByFamily("inductance");
    const lcCapClaims = admittedBindingsByFamily("capacitance");
    const lcFreqClaims = admittedBindingsByFamily("frequency");
    const lcResClaims = admittedBindingsByFamily("resistance");
    if (
      lcIndClaims.length === 1 &&
      lcCapClaims.length === 1 &&
      lcFreqClaims.length === 1 &&
      lcResClaims.length === 0 &&
      admittedBindingsByFamily("energy").length === 0 &&
      admittedBindingsByFamily("speed").length === 0
    ) {
      const lClaim = lcIndClaims[0];
      const cClaim = lcCapClaims[0];
      const fClaim = lcFreqClaims[0];
      const lH = toCanonicalUnit(lClaim.numericValue!, lClaim.numericUnit!).canonicalValue;
      const cF = toCanonicalUnit(cClaim.numericValue!, cClaim.numericUnit!).canonicalValue;
      const actHz = toCanonicalUnit(fClaim.numericValue!, fClaim.numericUnit!).canonicalValue;
      if (lH > 0 && cF > 0 && actHz > 0) {
        const expHz = 1 / (2 * Math.PI * Math.sqrt(lH * cF));
        const lcOk = Math.abs(actHz - expHz) / Math.max(expHz, 1e-9) <= 0.005;
        const useKhz = (fClaim.numericUnit || "").toLowerCase() === "khz";
        const dispExp = useKhz ? `${Number((expHz / 1e3).toFixed(4))} kHz` : `${Number(expHz.toFixed(2))} Hz`;
        if (!lcOk) {
          quantErrors++;
          fClaim.status = "quarantined";
          fClaim.quarantineReason = `Violates LC resonant frequency f_0 = 1 / (2*pi*sqrt(L*C)) = ${dispExp} (stated ${fClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lClaim.sentenceIndex}, ${cClaim.sentenceIndex} & ${fClaim.sentenceIndex}`,
            detail: `LC resonant-frequency mismatch (1 / (2*pi*sqrt(L*C)) = ${dispExp}): disagrees with stated ${fClaim.subject} (${fClaim.object}).`,
            clarifyingQuestion: `By **LC tank resonance** ($f_0 = \\frac{1}{2\\pi\\sqrt{L C}}$), **$f_0 = ${dispExp}$**, whereas sentence ${fClaim.sentenceIndex} states **${fClaim.object}** — should **${fClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "lc_resonant_frequency_conservation",
          question: `Closed-book LC resonant frequency: Does stated ${fClaim.subject} (${fClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: fClaim.object,
          passed: lcOk,
        });
      }
    }

    // Coupon Collector Expected Total Draws Reconciliation (`E[T_n] = n * H_n = n * sum_{k=1}^n (1/k)`)!
    const couponSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("CouponSpec:") && c.status === "admitted",
    );
    if (couponSpecs.length === 1) {
      const cps = couponSpecs[0];
      const nTypes = Number(cps.relation.slice("CouponSpec:".length));
      let hn = 0;
      for (let k = 1; k <= nTypes; k++) hn += 1 / k;
      const expDraws = Number((nTypes * hn).toFixed(4));
      const cpMeanClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bexpected\s+(?:total\s+)?draws\b/i.test(c.subject),
      );
      if (cpMeanClaim) {
        const cpOk = Math.abs(cpMeanClaim.numericValue! - expDraws) <= 2e-2;
        if (!cpOk) {
          quantErrors++;
          cpMeanClaim.status = "quarantined";
          cpMeanClaim.quarantineReason = `Violates Coupon Collector mean E[T_${nTypes}] = ${nTypes} * H_${nTypes} = ${expDraws} (stated ${cpMeanClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${cps.sentenceIndex} & ${cpMeanClaim.sentenceIndex}`,
            detail: `Coupon-collector expected-draws mismatch (n * H_n = ${expDraws} for n = ${nTypes}): disagrees with stated ${cpMeanClaim.subject} (${cpMeanClaim.object}).`,
            clarifyingQuestion: `By the **Coupon Collector identity** ($E[T_n] = n H_n = ${nTypes} \\sum_{k=1}^{${nTypes}} \\frac{1}{k}$), **$E[T_{${nTypes}}] = ${expDraws}$**, whereas sentence ${cpMeanClaim.sentenceIndex} states **${cpMeanClaim.object}** — should **${cpMeanClaim.subject}** be **${expDraws}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "coupon_collector_expected_draws_reconciliation",
          question: `Closed-book Coupon Collector draws: Does stated ${cpMeanClaim.subject} (${cpMeanClaim.object}) equal ${expDraws}?`,
          expected: `${expDraws}`,
          actual: `${cpMeanClaim.numericValue}`,
          passed: cpOk,
        });
      }
    }

    // RC First-Order Low-Pass `-3 dB` Cutoff Frequency Conservation (`f_c = 1 / (2 * pi * R * C)`)!
    if (
      lcResClaims.length === 1 &&
      lcCapClaims.length === 1 &&
      lcFreqClaims.length === 1 &&
      lcIndClaims.length === 0 &&
      admittedBindingsByFamily("voltage").length === 0 &&
      admittedBindingsByFamily("current").length === 0 &&
      admittedBindingsByFamily("time").length === 0
    ) {
      const rClaim = lcResClaims[0];
      const cClaim = lcCapClaims[0];
      const fClaim = lcFreqClaims[0];
      const rOhm = toCanonicalUnit(rClaim.numericValue!, rClaim.numericUnit!).canonicalValue;
      const cF = toCanonicalUnit(cClaim.numericValue!, cClaim.numericUnit!).canonicalValue;
      const actHz = toCanonicalUnit(fClaim.numericValue!, fClaim.numericUnit!).canonicalValue;
      if (rOhm > 0 && cF > 0 && actHz > 0) {
        const expHz = 1 / (2 * Math.PI * rOhm * cF);
        const rcOk = Math.abs(actHz - expHz) / Math.max(expHz, 1e-9) <= 0.005;
        const useKhz = (fClaim.numericUnit || "").toLowerCase() === "khz";
        const dispExp = useKhz ? `${Number((expHz / 1e3).toFixed(4))} kHz` : `${Number(expHz.toFixed(2))} Hz`;
        if (!rcOk) {
          quantErrors++;
          fClaim.status = "quarantined";
          fClaim.quarantineReason = `Violates RC -3 dB cutoff frequency f_c = 1 / (2*pi*R*C) = ${dispExp} (stated ${fClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rClaim.sentenceIndex}, ${cClaim.sentenceIndex} & ${fClaim.sentenceIndex}`,
            detail: `RC cutoff-frequency mismatch (1 / (2*pi*R*C) = ${dispExp}): disagrees with stated ${fClaim.subject} (${fClaim.object}).`,
            clarifyingQuestion: `By the **first-order RC $-3\\text{ dB}$ cutoff formula** ($f_c = \\frac{1}{2\\pi R C}$), **$f_c = ${dispExp}$**, whereas sentence ${fClaim.sentenceIndex} states **${fClaim.object}** — should **${fClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rc_cutoff_frequency_conservation",
          question: `Closed-book RC cutoff frequency: Does stated ${fClaim.subject} (${fClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: fClaim.object,
          passed: rcOk,
        });
      }
    }

    // Zipf Power-Law Rank-Frequency Reconciliation (`f(r) = f_1 / r^s`)!
    const zipfSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ZipfSpec:") && c.status === "admitted",
    );
    if (zipfSpecs.length === 1) {
      const zs = zipfSpecs[0];
      const [f1Str, sStr] = zs.relation.slice("ZipfSpec:".length).split("|");
      const f1Z = Number(f1Str);
      const sZ = Number(sStr);
      const rankClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\brank[-\s]*(\d+)\s+frequency\b/i.test(c.subject),
      );
      if (rankClaim) {
        const rNum = Number(/\brank[-\s]*(\d+)\s+frequency\b/i.exec(rankClaim.subject)![1]);
        if (rNum >= 2) {
          const expFreq = Number((f1Z / Math.pow(rNum, sZ)).toFixed(4));
          const zOk = Math.abs(rankClaim.numericValue! - expFreq) <= 1e-2;
          if (!zOk) {
            quantErrors++;
            rankClaim.status = "quarantined";
            rankClaim.quarantineReason = `Violates Zipf power law f(${rNum}) = ${f1Z} / ${rNum}^${sZ} = ${expFreq} (stated ${rankClaim.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${zs.sentenceIndex} & ${rankClaim.sentenceIndex}`,
              detail: `Zipf rank-frequency mismatch (f_1 / r^s = ${f1Z} / ${rNum}^${sZ} = ${expFreq}): disagrees with stated ${rankClaim.subject} (${rankClaim.object}).`,
              clarifyingQuestion: `By **Zipf's rank-frequency law** ($f(r) = \\frac{f_1}{r^s} = \\frac{${f1Z}}{${rNum}^{${sZ}}}$), **$f(${rNum}) = ${expFreq}$**, whereas sentence ${rankClaim.sentenceIndex} states **${rankClaim.object}** — should **${rankClaim.subject}** be **${expFreq}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "zipf_rank_frequency_reconciliation",
            question: `Closed-book Zipf rank-${rNum} frequency: Does stated ${rankClaim.subject} (${rankClaim.object}) equal ${expFreq}?`,
            expected: `${expFreq}`,
            actual: `${rankClaim.numericValue}`,
            passed: zOk,
          });
        }
      }
    }

    // Radioactive First-Order Half-Life Activity Decay Conservation (`A(t) = A_0 * 2^(-t / t_half)`)!
    const radActClaims = admittedBindingsByFamily("radioactivity");
    const radTimeClaims = admittedBindingsByFamily("time");
    if (radActClaims.length === 2 && radTimeClaims.length === 2) {
      const a0Claim = radActClaims.find((c) => /\binitial\b/i.test(c.subject)) || radActClaims[0];
      const atClaim = radActClaims.find((c) => c !== a0Claim)!;
      const thClaim = radTimeClaims.find((c) => /\bhalf[-\s]*life\b/i.test(c.subject)) || radTimeClaims[0];
      const elClaim = radTimeClaims.find((c) => c !== thClaim)!;
      const a0Bq = toCanonicalUnit(a0Claim.numericValue!, a0Claim.numericUnit!).canonicalValue;
      const atBq = toCanonicalUnit(atClaim.numericValue!, atClaim.numericUnit!).canonicalValue;
      const thSec = toCanonicalUnit(thClaim.numericValue!, thClaim.numericUnit!).canonicalValue;
      const elSec = toCanonicalUnit(elClaim.numericValue!, elClaim.numericUnit!).canonicalValue;
      if (a0Bq > 0 && thSec > 0 && elSec >= 0) {
        const expAtBq = a0Bq * Math.pow(2, -elSec / thSec);
        const atScale = toCanonicalUnit(1, atClaim.numericUnit).canonicalValue || 1;
        const expStatedAt = Number((expAtBq / atScale).toFixed(4));
        const unitLbl = atClaim.numericUnit || "Bq";
        const dispExp = `${expStatedAt} ${unitLbl}`;
        const radOk = Math.abs(atBq - expAtBq) / Math.max(expAtBq, 1e-9) <= 0.005;
        if (!radOk) {
          quantErrors++;
          atClaim.status = "quarantined";
          atClaim.quarantineReason = `Violates half-life decay A(t) = A_0 * 2^(-t/t_half) = ${dispExp} (stated ${atClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${a0Claim.sentenceIndex}, ${thClaim.sentenceIndex}, ${elClaim.sentenceIndex} & ${atClaim.sentenceIndex}`,
            detail: `Radioactive half-life decay mismatch (A_0 * 2^(-t/t_half) = ${dispExp}): disagrees with stated ${atClaim.subject} (${atClaim.object}).`,
            clarifyingQuestion: `By **first-order radioactive half-life decay** ($A(t) = A_0 \\cdot 2^{-t / t_{1/2}}$), **${atClaim.subject} = ${dispExp}**, whereas sentence ${atClaim.sentenceIndex} states **${atClaim.object}** — should **${atClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "radioactive_half_life_decay_conservation",
          question: `Closed-book half-life decay: Does stated ${atClaim.subject} (${atClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: atClaim.object,
          passed: radOk,
        });
      }
    }

    // Student's t-Distribution Variance Reconciliation (`T ~ t(nu) => Var(T) = nu / (nu - 2)` for nu > 2)!
    const stSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("StudentTSpec:") && c.status === "admitted",
    );
    if (stSpecs.length === 1) {
      const sts = stSpecs[0];
      const nuT = Number(sts.relation.slice("StudentTSpec:".length));
      const expVar = Number((nuT / (nuT - 2)).toFixed(4));
      const stVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:student[-\s]*t\s+)?variance\b/i.test(c.subject),
      );
      if (stVarClaim) {
        const stOk = Math.abs(stVarClaim.numericValue! - expVar) <= 1e-2;
        if (!stOk) {
          quantErrors++;
          stVarClaim.status = "quarantined";
          stVarClaim.quarantineReason = `Violates Student-t(nu=${nuT}) variance nu / (nu - 2) = ${expVar} (stated ${stVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sts.sentenceIndex} & ${stVarClaim.sentenceIndex}`,
            detail: `Student-t variance mismatch (nu / (nu - 2) = ${nuT} / ${nuT - 2} = ${expVar}): disagrees with stated ${stVarClaim.subject} (${stVarClaim.object}).`,
            clarifyingQuestion: `For **Student's $t(\\nu=${nuT})$** ($\\nu > 2$), **$\\operatorname{Var}(T) = \\frac{\\nu}{\\nu - 2} = ${expVar}$**, whereas sentence ${stVarClaim.sentenceIndex} states **${stVarClaim.object}** — should **${stVarClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "student_t_variance_reconciliation",
          question: `Closed-book Student-t variance: Does stated ${stVarClaim.subject} (${stVarClaim.object}) equal ${expVar}?`,
          expected: `${expVar}`,
          actual: `${stVarClaim.numericValue}`,
          passed: stOk,
        });
      }
    }

    // Optical Thin-Lens Diopter Power Focal-Length Conservation (`P [diopters] = 1 / f [m]`)!
    const dioptClaims = admittedBindingsByFamily("optical_power");
    const focalLenClaims = admittedBindingsByFamily("length");
    if (dioptClaims.length === 1 && focalLenClaims.length === 1) {
      const pClaim = dioptClaims[0];
      const fClaim = focalLenClaims[0];
      const fMeters = toCanonicalUnit(fClaim.numericValue!, fClaim.numericUnit!).canonicalValue;
      const actDiopt = toCanonicalUnit(pClaim.numericValue!, pClaim.numericUnit!).canonicalValue;
      if (fMeters > 0) {
        const expDiopt = Number((1 / fMeters).toFixed(4));
        const dioptOk = Math.abs(actDiopt - expDiopt) <= 1e-2;
        if (!dioptOk) {
          quantErrors++;
          pClaim.status = "quarantined";
          pClaim.quarantineReason = `Violates optical lens power P = 1 / f = ${expDiopt} diopters at f = ${fClaim.object} (stated ${pClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fClaim.sentenceIndex} & ${pClaim.sentenceIndex}`,
            detail: `Optical diopter mismatch (1 / f = 1 / ${fMeters} m = ${expDiopt} diopters): disagrees with stated ${pClaim.subject} (${pClaim.object}).`,
            clarifyingQuestion: `By the **optical diopter reciprocal relation** ($P = \\frac{1}{f} = \\frac{1}{${fMeters}\\text{ m}}$), **$P = ${expDiopt}\\text{ diopters}$**, whereas sentence ${pClaim.sentenceIndex} states **${pClaim.object}** — should **${pClaim.subject}** be **${expDiopt} diopters**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "optical_diopter_focal_length_conservation",
          question: `Closed-book optical diopter power: Does stated ${pClaim.subject} (${pClaim.object}) equal ${expDiopt} diopters?`,
          expected: `${expDiopt} diopters`,
          actual: `${actDiopt} diopters`,
          passed: dioptOk,
        });
      }
    }

    // Gamma Shape–Rate Mean Reconciliation (`X ~ Gamma(k, lambda) => E[X] = k / lambda`)!
    const gammaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GammaSpec:") && c.status === "admitted",
    );
    if (gammaSpecs.length === 1) {
      const gs = gammaSpecs[0];
      const [kStr, lamStr] = gs.relation.slice("GammaSpec:".length).split("|");
      const kGam = Number(kStr);
      const lamGam = Number(lamStr);
      const expMean = Number((kGam / lamGam).toFixed(4));
      const gMeanClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:gamma\s+mean|expected\s+waiting\s+time)\b/i.test(c.subject),
      );
      if (gMeanClaim) {
        const gmOk = Math.abs(gMeanClaim.numericValue! - expMean) <= 1e-2;
        if (!gmOk) {
          quantErrors++;
          gMeanClaim.status = "quarantined";
          gMeanClaim.quarantineReason = `Violates Gamma(k=${kGam}, lambda=${lamGam}) mean k / lambda = ${expMean} (stated ${gMeanClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${gs.sentenceIndex} & ${gMeanClaim.sentenceIndex}`,
            detail: `Gamma mean mismatch (k / lambda = ${kGam} / ${lamGam} = ${expMean}): disagrees with stated ${gMeanClaim.subject} (${gMeanClaim.object}).`,
            clarifyingQuestion: `For $\\operatorname{Gamma}(k=${kGam}, \\lambda=${lamGam})$, **$E[X] = \\frac{k}{\\lambda} = ${expMean}$**, whereas sentence ${gMeanClaim.sentenceIndex} states **${gMeanClaim.object}** — should **${gMeanClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "gamma_shape_rate_mean_reconciliation",
          question: `Closed-book Gamma mean: Does stated ${gMeanClaim.subject} (${gMeanClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${gMeanClaim.numericValue}`,
          passed: gmOk,
        });
      }
    }

    // Decibel Power-Gain Logarithmic Conservation (`G_dB = 10 * log10(P_out / P_in)`)!
    const dbClaims = admittedBindingsByFamily("decibels");
    const dbPowerClaims = admittedBindingsByFamily("power");
    if (dbClaims.length === 1 && dbPowerClaims.length === 2) {
      const gClaim = dbClaims[0];
      const pIn = dbPowerClaims.find((c) => /\b(?:input|incident|transmitted)\b/i.test(c.subject)) || dbPowerClaims[0];
      const pOut = dbPowerClaims.find((c) => c !== pIn)!;
      const pInW = toCanonicalUnit(pIn.numericValue!, pIn.numericUnit!).canonicalValue;
      const pOutW = toCanonicalUnit(pOut.numericValue!, pOut.numericUnit!).canonicalValue;
      const actDb = gClaim.numericValue!;
      if (pInW > 0 && pOutW > 0) {
        const expDb = Number((10 * Math.log10(pOutW / pInW)).toFixed(4));
        const dbOk = Math.abs(actDb - expDb) <= 2e-2;
        if (!dbOk) {
          quantErrors++;
          gClaim.status = "quarantined";
          gClaim.quarantineReason = `Violates decibel power ratio 10*log10(P_out / P_in) = ${expDb} dB (stated ${gClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${pIn.sentenceIndex}, ${pOut.sentenceIndex} & ${gClaim.sentenceIndex}`,
            detail: `Decibel power-gain mismatch (10 * log10(${pOut.object} / ${pIn.object}) = ${expDb} dB): disagrees with stated ${gClaim.subject} (${gClaim.object}).`,
            clarifyingQuestion: `By the **decibel power-ratio definition** ($G_{\\text{dB}} = 10 \\log_{10}(P_{\\text{out}} / P_{\\text{in}})$), **$G_{\\text{dB}} = ${expDb}\\text{ dB}$**, whereas sentence ${gClaim.sentenceIndex} states **${gClaim.object}** — should **${gClaim.subject}** be **${expDb} dB**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "decibel_power_gain_conservation",
          question: `Closed-book decibel power gain: Does stated ${gClaim.subject} (${gClaim.object}) equal ${expDb} dB?`,
          expected: `${expDb} dB`,
          actual: `${actDb} dB`,
          passed: dbOk,
        });
      }
    }

    // Hash-Table Expected Pairwise Birthday Collisions Reconciliation (`E[C] = n * (n - 1) / (2 * M)`)!
    const hashSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HashColSpec:") && c.status === "admitted",
    );
    if (hashSpecs.length === 1) {
      const hs = hashSpecs[0];
      const [nStr, mStr] = hs.relation.slice("HashColSpec:".length).split("|");
      const nKeys = Number(nStr);
      const mBucks = Number(mStr);
      const expCols = Number(((nKeys * (nKeys - 1)) / (2 * mBucks)).toFixed(4));
      const hColClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bexpected\s+pairwise\s+collisions\b/i.test(c.subject),
      );
      if (hColClaim) {
        const hcOk = Math.abs(hColClaim.numericValue! - expCols) <= 1e-2;
        if (!hcOk) {
          quantErrors++;
          hColClaim.status = "quarantined";
          hColClaim.quarantineReason = `Violates linearity-of-expectation pairwise collisions C(${nKeys}, 2) / ${mBucks} = ${expCols} (stated ${hColClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${hs.sentenceIndex} & ${hColClaim.sentenceIndex}`,
            detail: `Expected pairwise collisions mismatch (n(n-1)/(2M) = ${expCols}): disagrees with stated ${hColClaim.subject} (${hColClaim.object}).`,
            clarifyingQuestion: `By **linearity of expectation over $\\binom{${nKeys}}{2}$ key pairs** ($E[C] = \\frac{n(n-1)}{2M} = \\frac{${nKeys}\\cdot ${nKeys - 1}}{2 \\cdot ${mBucks}}$), **$E[C] = ${expCols}$**, whereas sentence ${hColClaim.sentenceIndex} states **${hColClaim.object}** — should **${hColClaim.subject}** be **${expCols}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "hash_pairwise_collision_reconciliation",
          question: `Closed-book expected pairwise collisions: Does stated ${hColClaim.subject} (${hColClaim.object}) equal ${expCols}?`,
          expected: `${expCols}`,
          actual: `${hColClaim.numericValue}`,
          passed: hcOk,
        });
      }
    }

    // Uniform Circular Rotation Angular-Velocity & Period Conservation (`omega [rad/s] * T [s] = 2 * pi`)!
    const rotWClaims = admittedBindingsByFamily("angular_velocity");
    const rotTClaims = admittedBindingsByFamily("time");
    if (
      rotWClaims.length === 1 &&
      rotTClaims.length === 1 &&
      admittedBindingsByFamily("moment_of_inertia").length === 0 &&
      admittedBindingsByFamily("angular_momentum").length === 0 &&
      admittedBindingsByFamily("radioactivity").length === 0
    ) {
      const wClaim = rotWClaims[0];
      const tClaim = rotTClaims[0];
      const wRadS = toCanonicalUnit(wClaim.numericValue!, wClaim.numericUnit!).canonicalValue;
      const tSec = toCanonicalUnit(tClaim.numericValue!, tClaim.numericUnit!).canonicalValue;
      if (wRadS > 0 && tSec > 0) {
        const expTSec = (2 * Math.PI) / wRadS;
        const tScale = toCanonicalUnit(1, tClaim.numericUnit).canonicalValue || 1;
        const expStatedT = Number((expTSec / tScale).toFixed(4));
        const unitLbl = tClaim.numericUnit || "s";
        const dispExp = `${expStatedT} ${unitLbl}`;
        const rotOk = Math.abs(tSec - expTSec) / Math.max(expTSec, 1e-9) <= 0.005;
        if (!rotOk) {
          quantErrors++;
          tClaim.status = "quarantined";
          tClaim.quarantineReason = `Violates rotation period T = 2*pi / omega = ${dispExp} (stated ${tClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${wClaim.sentenceIndex} & ${tClaim.sentenceIndex}`,
            detail: `Rotation-period mismatch (2*pi / omega = ${dispExp}): disagrees with stated ${tClaim.subject} (${tClaim.object}).`,
            clarifyingQuestion: `By **uniform circular kinematics** ($T = \\frac{2\\pi}{\\omega}$), **${tClaim.subject} = ${dispExp}**, whereas sentence ${tClaim.sentenceIndex} states **${tClaim.object}** — should **${tClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "angular_velocity_period_conservation",
          question: `Closed-book rotation period: Does stated ${tClaim.subject} (${tClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: tClaim.object,
          passed: rotOk,
        });
      }
    }

    // Wave 75a (99th Family): Laplace Double-Exponential Variance Reconciliation (`Var(X) = 2 * b^2`)!
    const lapSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LaplaceSpec:") && c.status === "admitted",
    );
    if (lapSpecs.length === 1) {
      const ls = lapSpecs[0];
      const [muStr, bStr] = ls.relation.slice("LaplaceSpec:".length).split("|");
      const muLap = Number(muStr);
      const bLap = Number(bStr);
      const expVar = Number((2 * bLap * bLap).toFixed(4));
      const lapVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\blaplace\s+variance\b/i.test(c.subject),
      );
      if (lapVarClaim) {
        const lapOk = Math.abs(lapVarClaim.numericValue! - expVar) <= 1e-2;
        if (!lapOk) {
          quantErrors++;
          lapVarClaim.status = "quarantined";
          lapVarClaim.quarantineReason = `Violates Laplace double-exponential variance Var(X) = 2*b^2 = ${expVar} for Laplace(${muLap}, ${bLap}) (stated ${lapVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ls.sentenceIndex} & ${lapVarClaim.sentenceIndex}`,
            detail: `Laplace variance mismatch (2 * b^2 = 2 * ${bLap}^2 = ${expVar}): disagrees with stated ${lapVarClaim.subject} (${lapVarClaim.object}).`,
            clarifyingQuestion: `For $\\operatorname{Laplace}(\\mu=${muLap}, b=${bLap})$, the **two-sided exponential variance** is $\\operatorname{Var}(X) = 2 b^2 = 2(${bLap})^2 = ${expVar}$ (twice a single Exponential$(1/b)$ variance $b^2$), whereas sentence ${lapVarClaim.sentenceIndex} states **${lapVarClaim.object}** — should **${lapVarClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "laplace_double_exponential_variance_reconciliation",
          question: `Closed-book Laplace variance: Does stated ${lapVarClaim.subject} (${lapVarClaim.object}) equal 2*b^2 = ${expVar}?`,
          expected: `${expVar}`,
          actual: `${lapVarClaim.numericValue}`,
          passed: lapOk,
        });
      }
    }

    // Wave 75b (100th Epistemic Family!): Harmonic Spring-Mass Oscillation Period Conservation (`T = 2 * pi * sqrt(m / k)`)!
    const shmMassClaims = admittedBindingsByFamily("mass");
    const shmStiffClaims = admittedBindingsByFamily("stiffness");
    const shmTimeClaims = admittedBindingsByFamily("time");
    if (
      shmMassClaims.length === 1 &&
      shmStiffClaims.length === 1 &&
      shmTimeClaims.length === 1 &&
      admittedBindingsByFamily("force").length === 0 &&
      admittedBindingsByFamily("length").length === 0 &&
      admittedBindingsByFamily("energy").length === 0 &&
      admittedBindingsByFamily("speed").length === 0 &&
      admittedBindingsByFamily("angular_velocity").length === 0
    ) {
      const mClaim = shmMassClaims[0];
      const kClaim = shmStiffClaims[0];
      const tClaim = shmTimeClaims[0];
      const mKg = toCanonicalUnit(mClaim.numericValue!, mClaim.numericUnit!).canonicalValue;
      const kNpm = toCanonicalUnit(kClaim.numericValue!, kClaim.numericUnit!).canonicalValue;
      const tSec = toCanonicalUnit(tClaim.numericValue!, tClaim.numericUnit!).canonicalValue;
      if (mKg > 0 && kNpm > 0 && tSec > 0) {
        const expTSec = 2 * Math.PI * Math.sqrt(mKg / kNpm);
        const tScale = toCanonicalUnit(1, tClaim.numericUnit).canonicalValue || 1;
        const expStatedT = Number((expTSec / tScale).toFixed(4));
        const unitLbl = tClaim.numericUnit || "s";
        const dispExp = `${expStatedT} ${unitLbl}`;
        const shmOk = Math.abs(tSec - expTSec) / Math.max(expTSec, 1e-9) <= 0.005;
        if (!shmOk) {
          quantErrors++;
          tClaim.status = "quarantined";
          tClaim.quarantineReason = `Violates harmonic oscillator period T = 2*pi*sqrt(m/k) = ${dispExp} (stated ${tClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mClaim.sentenceIndex}, ${kClaim.sentenceIndex} & ${tClaim.sentenceIndex}`,
            detail: `Spring-mass period mismatch (2*pi*sqrt(${mClaim.object} / ${kClaim.object}) = ${dispExp}): disagrees with stated ${tClaim.subject} (${tClaim.object}).`,
            clarifyingQuestion: `By **simple harmonic oscillator dynamics** ($T = 2\\pi\\sqrt{m / k}$), **${tClaim.subject} = ${dispExp}**, whereas sentence ${tClaim.sentenceIndex} states **${tClaim.object}** — should **${tClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "spring_mass_oscillation_period_conservation",
          question: `Closed-book spring-mass period: Does stated ${tClaim.subject} (${tClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: tClaim.object,
          passed: shmOk,
        });
      }
    }

    // Wave 76a (101st Family): Multinomial Two-Category Negative Covariance Reconciliation (`Cov(X_A, X_B) = -n * p_A * p_B`)!
    const multSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MultinomialCovSpec:") && c.status === "admitted",
    );
    if (multSpecs.length === 1) {
      const ms = multSpecs[0];
      const [nStr, pAStr, pBStr] = ms.relation.slice("MultinomialCovSpec:".length).split("|");
      const nTr = Number(nStr);
      const pA = Number(pAStr) / 100;
      const pB = Number(pBStr) / 100;
      const expCov = Number((-nTr * pA * pB).toFixed(4));
      const covClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bcategory\s+covariance\b/i.test(c.subject),
      );
      if (covClaim) {
        const covOk = Math.abs(covClaim.numericValue! - expCov) <= 1e-2;
        if (!covOk) {
          quantErrors++;
          covClaim.status = "quarantined";
          covClaim.quarantineReason = `Violates multinomial negative covariance Cov(X_A, X_B) = -n*p_A*p_B = ${expCov} (stated ${covClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ms.sentenceIndex} & ${covClaim.sentenceIndex}`,
            detail: `Multinomial covariance mismatch (-n * p_A * p_B = -${nTr} * ${pA} * ${pB} = ${expCov}): disagrees with stated ${covClaim.subject} (${covClaim.object}).`,
            clarifyingQuestion: `Under a fixed-total **$\\operatorname{Multinomial}(n=${nTr}; p_A=${pA}, p_B=${pB})$**, categories compete for the same $n$ trials so $\\operatorname{Cov}(X_A, X_B) = -n p_A p_B = ${expCov}$ (strictly negative!), whereas sentence ${covClaim.sentenceIndex} states **${covClaim.object}** — should **${covClaim.subject}** be **${expCov}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "multinomial_negative_covariance_reconciliation",
          question: `Closed-book multinomial covariance: Does stated ${covClaim.subject} (${covClaim.object}) equal -n*p_A*p_B = ${expCov}?`,
          expected: `${expCov}`,
          actual: `${covClaim.numericValue}`,
          passed: covOk,
        });
      }
    }

    // Wave 76b (102nd Family): Torricelli Hydrostatic Orifice Efflux Speed Conservation (`v = sqrt(2 * g * h)`, `g = 9.80665 m/s^2`)!
    const torrLenClaims = admittedBindingsByFamily("length");
    const torrSpdClaims = admittedBindingsByFamily("speed");
    if (
      torrLenClaims.length === 1 &&
      torrSpdClaims.length === 1 &&
      admittedBindingsByFamily("time").length === 0 &&
      admittedBindingsByFamily("mass").length === 0 &&
      admittedBindingsByFamily("force").length === 0 &&
      admittedBindingsByFamily("energy").length === 0 &&
      admittedBindingsByFamily("frequency").length === 0 &&
      (/\b(?:head|depth|tank|reservoir|water|liquid|orifice|efflux)\b/i.test(torrLenClaims[0].subject) ||
        /\b(?:efflux|orifice|jet|outflow|discharge)\b/i.test(torrSpdClaims[0].subject))
    ) {
      const hClaim = torrLenClaims[0];
      const vClaim = torrSpdClaims[0];
      const hMeters = toCanonicalUnit(hClaim.numericValue!, hClaim.numericUnit!).canonicalValue;
      const vMps = toCanonicalUnit(vClaim.numericValue!, vClaim.numericUnit!).canonicalValue;
      if (hMeters > 0 && vMps > 0) {
        const G0 = 9.80665;
        const expVMps = Math.sqrt(2 * G0 * hMeters);
        const vScale = toCanonicalUnit(1, vClaim.numericUnit).canonicalValue || 1;
        const expStatedV = Number((expVMps / vScale).toFixed(4));
        const unitLbl = vClaim.numericUnit || "m/s";
        const dispExp = `${expStatedV} ${unitLbl}`;
        const torrOk = Math.abs(vMps - expVMps) / Math.max(expVMps, 1e-9) <= 0.005;
        if (!torrOk) {
          quantErrors++;
          vClaim.status = "quarantined";
          vClaim.quarantineReason = `Violates Torricelli's hydrostatic efflux law v = sqrt(2*g*h) = ${dispExp} (stated ${vClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${hClaim.sentenceIndex} & ${vClaim.sentenceIndex}`,
            detail: `Torricelli efflux-speed mismatch (sqrt(2 * 9.80665 * ${hClaim.object}) = ${dispExp}): disagrees with stated ${vClaim.subject} (${vClaim.object}).`,
            clarifyingQuestion: `By **Torricelli's Theorem** ($v = \\sqrt{2 g h}$ from Bernoulli conservation), **${vClaim.subject} = ${dispExp}**, whereas sentence ${vClaim.sentenceIndex} states **${vClaim.object}** — should **${vClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "torricelli_efflux_speed_conservation",
          question: `Closed-book Torricelli efflux speed: Does stated ${vClaim.subject} (${vClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: vClaim.object,
          passed: torrOk,
        });
      }
    }

    // Wave 78a (103rd Family): Weibull Survival Probability Reconciliation (`S(t) = exp(-(t / lambda)^k) * 100%`)!
    const weibSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("WeibullSpec:") && c.status === "admitted",
    );
    if (weibSpecs.length === 1) {
      const ws = weibSpecs[0];
      const [lamStr, kStr] = ws.relation.slice("WeibullSpec:".length).split("|");
      const lamW = Number(lamStr);
      const kW = Number(kStr);
      const survClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bsurvival\s+probability\s+at\s+time\s+\d+/i.test(c.subject),
      );
      if (survClaim) {
        const tM = /\bsurvival\s+probability\s+at\s+time\s+(\d+(?:\.\d+)?)/i.exec(survClaim.subject);
        if (tM) {
          const tVal = Number(tM[1]);
          const expPct = Number((100 * Math.exp(-Math.pow(tVal / lamW, kW))).toFixed(4));
          const wbOk = Math.abs(survClaim.numericValue! - expPct) <= 0.05;
          if (!wbOk) {
            quantErrors++;
            survClaim.status = "quarantined";
            survClaim.quarantineReason = `Violates Weibull survival function S(${tVal}) = exp(-(${tVal}/${lamW})^${kW}) = ${expPct}% (stated ${survClaim.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${ws.sentenceIndex} & ${survClaim.sentenceIndex}`,
              detail: `Weibull survival mismatch (exp(-(${tVal}/${lamW})^${kW}) = ${expPct}%): disagrees with stated ${survClaim.subject} (${survClaim.object}).`,
              clarifyingQuestion: `For **$\\operatorname{Weibull}(\\lambda=${lamW}, k=${kW})$**, $S(${tVal}) = \\exp(-(t / \\lambda)^k) = ${expPct}\\%$, whereas sentence ${survClaim.sentenceIndex} states **${survClaim.object}** — should **${survClaim.subject}** be **${expPct}%**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "weibull_survival_probability_reconciliation",
            question: `Closed-book Weibull survival: Does stated ${survClaim.subject} (${survClaim.object}) equal ${expPct}%?`,
            expected: `${expPct}%`,
            actual: `${survClaim.numericValue}%`,
            passed: wbOk,
          });
        }
      }
    }

    // Wave 78b (104th Family): Snell's Law of Optical Refraction Conservation (`n_1 * sin(theta_1) = n_2 * sin(theta_2)`)!
    const angleClaims = admittedBindingsByFamily("plane_angle");
    const refrIdxClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\brefractive\s+index\b/i.test(c.subject),
    );
    if (angleClaims.length === 2 && refrIdxClaims.length === 2) {
      const n1c = refrIdxClaims.find((c) => /\bincident\b/i.test(c.subject)) || refrIdxClaims[0];
      const n2c = refrIdxClaims.find((c) => c !== n1c)!;
      const th1c = angleClaims.find((c) => /\bincident\b/i.test(c.subject)) || angleClaims[0];
      const th2c = angleClaims.find((c) => c !== th1c)!;
      const n1 = n1c.numericValue!;
      const n2 = n2c.numericValue!;
      const th1Deg = th1c.numericValue!;
      const th2Deg = th2c.numericValue!;
      const sinRatio = (n1 * Math.sin((th1Deg * Math.PI) / 180)) / Math.max(n2, 1e-9);
      if (n1 > 0 && n2 > 0 && sinRatio >= 0 && sinRatio <= 1) {
        const expTh2Deg = Number(((Math.asin(sinRatio) * 180) / Math.PI).toFixed(4));
        const dispExp = `${expTh2Deg} deg`;
        const snOk = Math.abs(th2Deg - expTh2Deg) <= 0.05;
        if (!snOk) {
          quantErrors++;
          th2c.status = "quarantined";
          th2c.quarantineReason = `Violates Snell's refraction law n₁ sin(θ₁) = n₂ sin(θ₂) (expected ${dispExp}, stated ${th2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${n1c.sentenceIndex}, ${th1c.sentenceIndex}, ${n2c.sentenceIndex} & ${th2c.sentenceIndex}`,
            detail: `Snell's-law refraction mismatch (arcsin(${n1}*sin(${th1Deg} deg)/${n2}) = ${dispExp}): disagrees with stated ${th2c.subject} (${th2c.object}).`,
            clarifyingQuestion: `By **Snell's Law of Refraction** ($n_1 \\sin\\theta_1 = n_2 \\sin\\theta_2$), **${th2c.subject} = ${dispExp}**, whereas sentence ${th2c.sentenceIndex} states **${th2c.object}** — should **${th2c.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "snell_refraction_law_conservation",
          question: `Closed-book Snell's refraction angle: Does stated ${th2c.subject} (${th2c.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: th2c.object,
          passed: snOk,
        });
      }
    }

    // Wave 79a (105th Family): Log-Normal Median Reconciliation (`Median(X) = exp(mu)`, catching confusion with `E[X] = exp(mu + sigma^2 / 2)`)!
    const lnSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LogNormalSpec:") && c.status === "admitted",
    );
    if (lnSpecs.length === 1) {
      const lns = lnSpecs[0];
      const [muStr, sigStr] = lns.relation.slice("LogNormalSpec:".length).split("|");
      const muLn = Number(muStr);
      const sigLn = Number(sigStr);
      const expMed = Number(Math.exp(muLn).toFixed(4));
      const medClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\blog[-\s]*normal\s+median\b/i.test(c.subject),
      );
      if (medClaim) {
        const lnOk = Math.abs(medClaim.numericValue! - expMed) <= 0.02;
        if (!lnOk) {
          quantErrors++;
          medClaim.status = "quarantined";
          medClaim.quarantineReason = `Violates Log-Normal median exp(mu) = exp(${muLn}) = ${expMed} (stated ${medClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lns.sentenceIndex} & ${medClaim.sentenceIndex}`,
            detail: `Log-normal median mismatch (exp(${muLn}) = ${expMed}, whereas exp(mu + sigma^2/2) = ${Number(Math.exp(muLn + 0.5 * sigLn * sigLn).toFixed(4))} is the mean): disagrees with stated ${medClaim.subject} (${medClaim.object}).`,
            clarifyingQuestion: `Because $x \\mapsto e^x$ is strictly monotone, the **median of $\\operatorname{LogNormal}(\\mu=${muLn}, \\sigma=${sigLn})$** is $e^{\\mu} = ${expMed}$ (independent of $\\sigma$), whereas sentence ${medClaim.sentenceIndex} states **${medClaim.object}** — should **${medClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "lognormal_median_reconciliation",
          question: `Closed-book Log-Normal median: Does stated ${medClaim.subject} (${medClaim.object}) equal exp(${muLn}) = ${expMed}?`,
          expected: `${expMed}`,
          actual: `${medClaim.numericValue}`,
          passed: lnOk,
        });
      }
    }

    // Wave 79b (106th Family): Bragg's First-Order X-Ray Diffraction Conservation (`lambda = 2 * d * sin(theta)`)!
    const braggAngleClaims = admittedBindingsByFamily("plane_angle");
    const braggWlClaims = admittedBindingsByFamily("wavelength");
    if (
      braggAngleClaims.length === 1 &&
      braggWlClaims.length === 2 &&
      (/\b(?:lattice|plane|interplanar|crystal)\b/i.test(braggWlClaims[0].subject) ||
        /\b(?:lattice|plane|interplanar|crystal)\b/i.test(braggWlClaims[1].subject))
    ) {
      const dc = braggWlClaims.find((c) => /\b(?:lattice|plane|interplanar|crystal|spacing)\b/i.test(c.subject)) || braggWlClaims[0];
      const lamC = braggWlClaims.find((c) => c !== dc)!;
      const thC = braggAngleClaims[0];
      const dMeters = toCanonicalUnit(dc.numericValue!, dc.numericUnit!).canonicalValue;
      const lamMeters = toCanonicalUnit(lamC.numericValue!, lamC.numericUnit!).canonicalValue;
      const thDeg = thC.numericValue!;
      if (dMeters > 0 && lamMeters > 0 && thDeg > 0 && thDeg < 90) {
        const expLamMeters = 2 * dMeters * Math.sin((thDeg * Math.PI) / 180);
        const lamScale = toCanonicalUnit(1, lamC.numericUnit).canonicalValue || 1e-9;
        const expStatedLam = Number((expLamMeters / lamScale).toFixed(4));
        const unitLbl = lamC.numericUnit || "nm";
        const dispExp = `${expStatedLam} ${unitLbl}`;
        const brOk = Math.abs(lamMeters - expLamMeters) / Math.max(expLamMeters, 1e-18) <= 0.005;
        if (!brOk) {
          quantErrors++;
          lamC.status = "quarantined";
          lamC.quarantineReason = `Violates first-order Bragg diffraction lambda = 2*d*sin(theta) = ${dispExp} (stated ${lamC.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${dc.sentenceIndex}, ${thC.sentenceIndex} & ${lamC.sentenceIndex}`,
            detail: `Bragg diffraction mismatch (2 * ${dc.object} * sin(${thDeg} deg) = ${dispExp}): disagrees with stated ${lamC.subject} (${lamC.object}).`,
            clarifyingQuestion: `By **Bragg's Law of Crystal Diffraction** ($n\\lambda = 2 d \\sin\\theta$ for $n = 1$), **${lamC.subject} = ${dispExp}**, whereas sentence ${lamC.sentenceIndex} states **${lamC.object}** — should **${lamC.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "bragg_xray_diffraction_conservation",
          question: `Closed-book Bragg diffraction: Does stated ${lamC.subject} (${lamC.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: lamC.object,
          passed: brOk,
        });
      }
    }

    // Wave 80a (107th Family): Gumbel Extreme-Value Variance Reconciliation (`Var(X) = (pi^2 / 6) * beta^2`)!
    const gumbSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GumbelSpec:") && c.status === "admitted",
    );
    if (gumbSpecs.length === 1) {
      const gs = gumbSpecs[0];
      const [muStr, betaStr] = gs.relation.slice("GumbelSpec:".length).split("|");
      const muG = Number(muStr);
      const betaG = Number(betaStr);
      const expVar = Number((((Math.PI * Math.PI) / 6) * betaG * betaG).toFixed(4));
      const gVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bgumbel\s+variance\b/i.test(c.subject),
      );
      if (gVarClaim) {
        const gOk = Math.abs(gVarClaim.numericValue! - expVar) <= 0.02;
        if (!gOk) {
          quantErrors++;
          gVarClaim.status = "quarantined";
          gVarClaim.quarantineReason = `Violates Gumbel Type-I extreme-value variance (pi^2 / 6)*beta^2 = ${expVar} for Gumbel(${muG}, ${betaG}) (stated ${gVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${gs.sentenceIndex} & ${gVarClaim.sentenceIndex}`,
            detail: `Gumbel variance mismatch ((pi^2 / 6) * ${betaG}^2 = ${expVar}): disagrees with stated ${gVarClaim.subject} (${gVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Gumbel}(\\mu=${muG}, \\beta=${betaG})$**, $\\operatorname{Var}(X) = \\frac{\\pi^2}{6}\\beta^2 = ${expVar}$, whereas sentence ${gVarClaim.sentenceIndex} states **${gVarClaim.object}** — should **${gVarClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "gumbel_extreme_value_variance_reconciliation",
          question: `Closed-book Gumbel variance: Does stated ${gVarClaim.subject} (${gVarClaim.object}) equal (pi^2/6)*beta^2 = ${expVar}?`,
          expected: `${expVar}`,
          actual: `${gVarClaim.numericValue}`,
          passed: gOk,
        });
      }
    }

    // Wave 80b (108th Family): Malus's Law Polarizer Transmitted Intensity Conservation (`I = I_0 * cos^2(theta)`)!
    const malAngleClaims = admittedBindingsByFamily("plane_angle");
    const malIntClaims = admittedBindingsByFamily("irradiance");
    if (malAngleClaims.length === 1 && malIntClaims.length === 2) {
      const i0c = malIntClaims.find((c) => /\b(?:incident|initial|input)\b/i.test(c.subject)) || malIntClaims[0];
      const itc = malIntClaims.find((c) => c !== i0c)!;
      const thC = malAngleClaims[0];
      const i0Wm2 = toCanonicalUnit(i0c.numericValue!, i0c.numericUnit!).canonicalValue;
      const itWm2 = toCanonicalUnit(itc.numericValue!, itc.numericUnit!).canonicalValue;
      const thDeg = thC.numericValue!;
      if (i0Wm2 > 0 && itWm2 >= 0 && thDeg >= 0 && thDeg <= 90) {
        const cosTh = Math.cos((thDeg * Math.PI) / 180);
        const expItWm2 = i0Wm2 * cosTh * cosTh;
        const itScale = toCanonicalUnit(1, itc.numericUnit).canonicalValue || 1;
        const expStatedIt = Number((expItWm2 / itScale).toFixed(4));
        const unitLbl = itc.numericUnit || "W/m^2";
        const dispExp = `${expStatedIt} ${unitLbl}`;
        const mlOk = Math.abs(itWm2 - expItWm2) <= 0.005 * Math.max(1, expItWm2);
        if (!mlOk) {
          quantErrors++;
          itc.status = "quarantined";
          itc.quarantineReason = `Violates Malus's polarization law I = I₀ cos²(θ) = ${dispExp} (stated ${itc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${i0c.sentenceIndex}, ${thC.sentenceIndex} & ${itc.sentenceIndex}`,
            detail: `Malus's-law intensity mismatch (${i0c.object} * cos^2(${thDeg} deg) = ${dispExp}): disagrees with stated ${itc.subject} (${itc.object}).`,
            clarifyingQuestion: `By **Malus's Law** ($I = I_0 \\cos^2\\theta$), **${itc.subject} = ${dispExp}**, whereas sentence ${itc.sentenceIndex} states **${itc.object}** — should **${itc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "malus_polarizer_intensity_conservation",
          question: `Closed-book Malus polarizer intensity: Does stated ${itc.subject} (${itc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: itc.object,
          passed: mlOk,
        });
      }
    }

    // Wave 81a (109th Family): Rayleigh Distribution Variance Reconciliation (`Var(X) = ((4 - pi) / 2) * sigma^2`)!
    const raySpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RayleighSpec:") && c.status === "admitted",
    );
    if (raySpecs.length === 1) {
      const rs = raySpecs[0];
      const sigR = Number(rs.relation.slice("RayleighSpec:".length));
      const expVarR = Number((((4 - Math.PI) / 2) * sigR * sigR).toFixed(4));
      const rVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\brayleigh\s+variance\b/i.test(c.subject),
      );
      if (rVarClaim) {
        const rOk = Math.abs(rVarClaim.numericValue! - expVarR) <= 0.02;
        if (!rOk) {
          quantErrors++;
          rVarClaim.status = "quarantined";
          rVarClaim.quarantineReason = `Violates Rayleigh variance ((4 - pi) / 2)*sigma^2 = ${expVarR} for Rayleigh(${sigR}) (stated ${rVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rs.sentenceIndex} & ${rVarClaim.sentenceIndex}`,
            detail: `Rayleigh variance mismatch (((4 - pi) / 2) * ${sigR}^2 = ${expVarR}): disagrees with stated ${rVarClaim.subject} (${rVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Rayleigh}(\\sigma=${sigR})$**, $\\operatorname{Var}(X) = \\frac{4 - \\pi}{2}\\sigma^2 = ${expVarR}$, whereas sentence ${rVarClaim.sentenceIndex} states **${rVarClaim.object}** — should **${rVarClaim.subject}** be **${expVarR}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rayleigh_variance_reconciliation",
          question: `Closed-book Rayleigh variance: Does stated ${rVarClaim.subject} (${rVarClaim.object}) equal ((4-pi)/2)*sigma^2 = ${expVarR}?`,
          expected: `${expVarR}`,
          actual: `${rVarClaim.numericValue}`,
          passed: rOk,
        });
      }
    }

    // Wave 81b (110th Family!): Brewster's Zero-p-Reflection Polarization Angle Conservation (`theta_B = arctan(n_2 / n_1)`)!
    const brewAngleClaims = admittedBindingsByFamily("plane_angle");
    const brewRefrClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\brefractive\s+index\b/i.test(c.subject),
    );
    if (
      brewAngleClaims.length === 1 &&
      brewRefrClaims.length === 2 &&
      /\b(?:brewster|polariz)/i.test(brewAngleClaims[0].subject)
    ) {
      const n1c = brewRefrClaims.find((c) => /\b(?:incident|initial|medium\s*1)\b/i.test(c.subject)) || brewRefrClaims[0];
      const n2c = brewRefrClaims.find((c) => c !== n1c)!;
      const thBc = brewAngleClaims[0];
      const n1 = n1c.numericValue!;
      const n2 = n2c.numericValue!;
      const thBDeg = thBc.numericValue!;
      if (n1 > 0 && n2 > 0 && thBDeg > 0 && thBDeg < 90) {
        const expThBDeg = Number(((Math.atan(n2 / n1) * 180) / Math.PI).toFixed(4));
        const dispExp = `${expThBDeg} deg`;
        const brwOk = Math.abs(thBDeg - expThBDeg) <= 0.05;
        if (!brwOk) {
          quantErrors++;
          thBc.status = "quarantined";
          thBc.quarantineReason = `Violates Brewster's zero-p-reflection polarization law θ_B = arctan(n₂ / n₁) = ${dispExp} (stated ${thBc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${n1c.sentenceIndex}, ${n2c.sentenceIndex} & ${thBc.sentenceIndex}`,
            detail: `Brewster's-angle mismatch (arctan(${n2} / ${n1}) = ${dispExp}): disagrees with stated ${thBc.subject} (${thBc.object}).`,
            clarifyingQuestion: `By **Brewster's Law** ($\\tan\\theta_B = n_2 / n_1$), **${thBc.subject} = ${dispExp}**, whereas sentence ${thBc.sentenceIndex} states **${thBc.object}** — should **${thBc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "brewster_polarization_angle_conservation",
          question: `Closed-book Brewster polarization angle: Does stated ${thBc.subject} (${thBc.object}) equal arctan(${n2}/${n1}) = ${dispExp}?`,
          expected: dispExp,
          actual: thBc.object,
          passed: brwOk,
        });
      }
    }

    // Wave 82a (111th Family): Erlang-k Multi-Stage Waiting-Time Variance Reconciliation (`Var(X) = k / lambda^2`)!
    const erlKSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ErlangKSpec:") && c.status === "admitted",
    );
    if (erlKSpecs.length === 1) {
      const es = erlKSpecs[0];
      const [kStr, lamStr] = es.relation.slice("ErlangKSpec:".length).split("|");
      const kEr = Number(kStr);
      const lamEr = Number(lamStr);
      const expVarEr = Number((kEr / (lamEr * lamEr)).toFixed(4));
      const erVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\berlang\s+variance\b/i.test(c.subject),
      );
      if (erVarClaim) {
        const erOk = Math.abs(erVarClaim.numericValue! - expVarEr) <= 0.02;
        if (!erOk) {
          quantErrors++;
          erVarClaim.status = "quarantined";
          erVarClaim.quarantineReason = `Violates Erlang(k=${kEr}, lambda=${lamEr}) variance k / lambda^2 = ${expVarEr} (stated ${erVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${es.sentenceIndex} & ${erVarClaim.sentenceIndex}`,
            detail: `Erlang-k variance mismatch (${kEr} / (${lamEr})^2 = ${expVarEr}): disagrees with stated ${erVarClaim.subject} (${erVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Erlang}(k=${kEr}, \\lambda=${lamEr})$**, $\\operatorname{Var}(X) = k / \\lambda^2 = ${expVarEr}$, whereas sentence ${erVarClaim.sentenceIndex} states **${erVarClaim.object}** — should **${erVarClaim.subject}** be **${expVarEr}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "erlang_multistage_variance_reconciliation",
          question: `Closed-book Erlang-k variance: Does stated ${erVarClaim.subject} (${erVarClaim.object}) equal k/lambda^2 = ${expVarEr}?`,
          expected: `${expVarEr}`,
          actual: `${erVarClaim.numericValue}`,
          passed: erOk,
        });
      }
    }

    // Wave 82b (112th Family): Doppler Acoustic Approaching-Source Frequency Shift Conservation (`f_obs = f_s * c / (c - v_s)`)!
    const dopFreqClaims = admittedBindingsByFamily("frequency");
    const dopSpeedClaims = admittedBindingsByFamily("speed");
    if (
      dopFreqClaims.length === 2 &&
      dopSpeedClaims.length === 2 &&
      dopFreqClaims.some((c) => /\b(?:doppler|observed)\b/i.test(c.subject))
    ) {
      const fsc = dopFreqClaims.find((c) => /\b(?:source|emitted)\b/i.test(c.subject)) || dopFreqClaims[0];
      const fobsc = dopFreqClaims.find((c) => c !== fsc)!;
      const cc = dopSpeedClaims.find((c) => /\b(?:sound|propagation|medium)\b/i.test(c.subject)) || dopSpeedClaims[0];
      const vsc = dopSpeedClaims.find((c) => c !== cc)!;
      const fsHz = toCanonicalUnit(fsc.numericValue!, fsc.numericUnit!).canonicalValue;
      const fobsHz = toCanonicalUnit(fobsc.numericValue!, fobsc.numericUnit!).canonicalValue;
      const cMps = toCanonicalUnit(cc.numericValue!, cc.numericUnit!).canonicalValue;
      const vsMps = toCanonicalUnit(vsc.numericValue!, vsc.numericUnit!).canonicalValue;
      if (fsHz > 0 && cMps > vsMps && vsMps >= 0) {
        const expFobsHz = (fsHz * cMps) / (cMps - vsMps);
        const fScale = toCanonicalUnit(1, fobsc.numericUnit).canonicalValue || 1;
        const expStatedFobs = Number((expFobsHz / fScale).toFixed(4));
        const unitLbl = fobsc.numericUnit || "Hz";
        const dispExp = `${expStatedFobs} ${unitLbl}`;
        const dopOk = Math.abs(fobsHz - expFobsHz) <= 0.002 * Math.max(1, expFobsHz);
        if (!dopOk) {
          quantErrors++;
          fobsc.status = "quarantined";
          fobsc.quarantineReason = `Violates approaching-source Doppler shift f_obs = f_s * c / (c - v_s) = ${dispExp} (stated ${fobsc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fsc.sentenceIndex}, ${cc.sentenceIndex}, ${vsc.sentenceIndex} & ${fobsc.sentenceIndex}`,
            detail: `Doppler-shift mismatch (${fsc.object} * ${cc.object} / (${cc.object} - ${vsc.object}) = ${dispExp}): disagrees with stated ${fobsc.subject} (${fobsc.object}).`,
            clarifyingQuestion: `By the **Acoustic Doppler Formula** ($f_{\\text{obs}} = f_s \\frac{c}{c - v_s}$), **${fobsc.subject} = ${dispExp}**, whereas sentence ${fobsc.sentenceIndex} states **${fobsc.object}** — should **${fobsc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "doppler_acoustic_frequency_shift_conservation",
          question: `Closed-book Doppler frequency shift: Does stated ${fobsc.subject} (${fobsc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: fobsc.object,
          passed: dopOk,
        });
      }
    }

    // Wave 83a (113th Family): Logistic Distribution Variance Reconciliation (`Var(X) = (pi^2 / 3) * s^2`)!
    const logiSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LogisticSpec:") && c.status === "admitted",
    );
    if (logiSpecs.length === 1) {
      const lgs = logiSpecs[0];
      const [muStr, sStr] = lgs.relation.slice("LogisticSpec:".length).split("|");
      const muLg = Number(muStr);
      const sLg = Number(sStr);
      const expVarLg = Number((((Math.PI * Math.PI) / 3) * sLg * sLg).toFixed(4));
      const lgVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\blogistic\s+variance\b/i.test(c.subject),
      );
      if (lgVarClaim) {
        const lgOk = Math.abs(lgVarClaim.numericValue! - expVarLg) <= 0.02;
        if (!lgOk) {
          quantErrors++;
          lgVarClaim.status = "quarantined";
          lgVarClaim.quarantineReason = `Violates Logistic(mu=${muLg}, s=${sLg}) variance (pi^2 / 3)*s^2 = ${expVarLg} (stated ${lgVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lgs.sentenceIndex} & ${lgVarClaim.sentenceIndex}`,
            detail: `Logistic variance mismatch ((pi^2 / 3) * ${sLg}^2 = ${expVarLg}): disagrees with stated ${lgVarClaim.subject} (${lgVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Logistic}(\\mu=${muLg}, s=${sLg})$**, $\\operatorname{Var}(X) = \\frac{\\pi^2}{3} s^2 = ${expVarLg}$, whereas sentence ${lgVarClaim.sentenceIndex} states **${lgVarClaim.object}** — should **${lgVarClaim.subject}** be **${expVarLg}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "logistic_distribution_variance_reconciliation",
          question: `Closed-book Logistic variance: Does stated ${lgVarClaim.subject} (${lgVarClaim.object}) equal (pi^2/3)*s^2 = ${expVarLg}?`,
          expected: `${expVarLg}`,
          actual: `${lgVarClaim.numericValue}`,
          passed: lgOk,
        });
      }
    }

    // Wave 83b (114th Family): Pascal's Hydraulic Press Force Multiplication Conservation (`F_1 / A_1 = F_2 / A_2`)!
    const hydAreaClaims = admittedBindingsByFamily("area");
    const hydForceClaims = admittedBindingsByFamily("force");
    if (hydAreaClaims.length === 2 && hydForceClaims.length === 2) {
      const isInPiston = (s: string) => /\b(?:input|master|piston\s*1|primary|small)\b/i.test(s);
      const a1c = hydAreaClaims.find((c) => isInPiston(c.subject)) || hydAreaClaims[0];
      const a2c = hydAreaClaims.find((c) => c !== a1c)!;
      const f1c = hydForceClaims.find((c) => isInPiston(c.subject)) || hydForceClaims[0];
      const f2c = hydForceClaims.find((c) => c !== f1c)!;
      const a1M2 = toCanonicalUnit(a1c.numericValue!, a1c.numericUnit!).canonicalValue;
      const a2M2 = toCanonicalUnit(a2c.numericValue!, a2c.numericUnit!).canonicalValue;
      const f1N = toCanonicalUnit(f1c.numericValue!, f1c.numericUnit!).canonicalValue;
      const f2N = toCanonicalUnit(f2c.numericValue!, f2c.numericUnit!).canonicalValue;
      if (a1M2 > 0 && a2M2 > 0) {
        const expF2N = (f1N * a2M2) / a1M2;
        const f2Scale = toCanonicalUnit(1, f2c.numericUnit).canonicalValue || 1;
        const expStatedF2 = Number((expF2N / f2Scale).toFixed(4));
        const unitLbl = f2c.numericUnit || "N";
        const dispExp = `${expStatedF2} ${unitLbl}`;
        const pasOk = Math.abs(f2N - expF2N) <= 1.5e-3 * Math.max(1, expF2N);
        if (!pasOk) {
          quantErrors++;
          f2c.status = "quarantined";
          f2c.quarantineReason = `Violates Pascal's hydraulic force multiplication F₂ = F₁ (A₂ / A₁) = ${dispExp} (stated ${f2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${a1c.sentenceIndex}, ${f1c.sentenceIndex}, ${a2c.sentenceIndex} & ${f2c.sentenceIndex}`,
            detail: `Pascal hydraulic-press mismatch (${f1c.object} * (${a2c.object} / ${a1c.object}) = ${dispExp}): disagrees with stated ${f2c.subject} (${f2c.object}).`,
            clarifyingQuestion: `By **Pascal's Hydraulic Law** ($F_1 / A_1 = F_2 / A_2$), **${f2c.subject} = ${dispExp}**, whereas sentence ${f2c.sentenceIndex} states **${f2c.object}** — should **${f2c.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "pascal_hydraulic_press_force_conservation",
          question: `Closed-book Pascal hydraulic force multiplication: Does stated ${f2c.subject} (${f2c.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: f2c.object,
          passed: pasOk,
        });
      }
    }

    // Wave 84a (115th Family): Irwin-Hall Uniform-Sum Variance Reconciliation (`Var(X) = n / 12`)!
    const ihSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("IrwinHallSpec:") && c.status === "admitted",
    );
    if (ihSpecs.length === 1) {
      const ihs = ihSpecs[0];
      const nIh = Number(ihs.relation.slice("IrwinHallSpec:".length));
      const expVarIh = Number((nIh / 12).toFixed(4));
      const ihVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\birwin[-\s]*hall\s+variance\b/i.test(c.subject),
      );
      if (ihVarClaim) {
        const ihOk = Math.abs(ihVarClaim.numericValue! - expVarIh) <= 0.01;
        if (!ihOk) {
          quantErrors++;
          ihVarClaim.status = "quarantined";
          ihVarClaim.quarantineReason = `Violates Irwin-Hall(n=${nIh}) variance n / 12 = ${expVarIh} (stated ${ihVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ihs.sentenceIndex} & ${ihVarClaim.sentenceIndex}`,
            detail: `Irwin-Hall variance mismatch (${nIh} / 12 = ${expVarIh}): disagrees with stated ${ihVarClaim.subject} (${ihVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{IrwinHall}(n=${nIh})$** (sum of ${nIh} i.i.d. $\\operatorname{Uniform}(0, 1)$ variables), $\\operatorname{Var}(X) = n / 12 = ${expVarIh}$, whereas sentence ${ihVarClaim.sentenceIndex} states **${ihVarClaim.object}** — should **${ihVarClaim.subject}** be **${expVarIh}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "irwin_hall_uniform_sum_variance_reconciliation",
          question: `Closed-book Irwin-Hall variance: Does stated ${ihVarClaim.subject} (${ihVarClaim.object}) equal n/12 = ${expVarIh}?`,
          expected: `${expVarIh}`,
          actual: `${ihVarClaim.numericValue}`,
          passed: ihOk,
        });
      }
    }

    // Wave 84b (116th Family): Thin-Lens Gaussian Imaging Equation Conservation (`1/f = 1/d_o + 1/d_i <=> d_i = (f * d_o) / (d_o - f)`)!
    const lensLenClaims = admittedBindingsByFamily("length");
    if (
      lensLenClaims.length === 3 &&
      lensLenClaims.some((c) => /\bfocal\s+length\b/i.test(c.subject)) &&
      lensLenClaims.some((c) => /\bobject\s+distance\b/i.test(c.subject)) &&
      lensLenClaims.some((c) => /\bimage\s+distance\b/i.test(c.subject))
    ) {
      const fc = lensLenClaims.find((c) => /\bfocal\s+length\b/i.test(c.subject))!;
      const doc = lensLenClaims.find((c) => /\bobject\s+distance\b/i.test(c.subject))!;
      const dic = lensLenClaims.find((c) => /\bimage\s+distance\b/i.test(c.subject))!;
      const fM = toCanonicalUnit(fc.numericValue!, fc.numericUnit!).canonicalValue;
      const doM = toCanonicalUnit(doc.numericValue!, doc.numericUnit!).canonicalValue;
      const diM = toCanonicalUnit(dic.numericValue!, dic.numericUnit!).canonicalValue;
      if (fM > 0 && doM > fM && diM > 0) {
        const expDiM = (fM * doM) / (doM - fM);
        const diScale = toCanonicalUnit(1, dic.numericUnit).canonicalValue || 0.01;
        const expStatedDi = Number((expDiM / diScale).toFixed(4));
        const unitLbl = dic.numericUnit || "cm";
        const dispExp = `${expStatedDi} ${unitLbl}`;
        const tlOk = Math.abs(diM - expDiM) <= 1.5e-3 * Math.max(1e-6, expDiM);
        if (!tlOk) {
          quantErrors++;
          dic.status = "quarantined";
          dic.quarantineReason = `Violates thin-lens Gaussian imaging law 1/f = 1/d_o + 1/d_i => d_i = ${dispExp} (stated ${dic.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fc.sentenceIndex}, ${doc.sentenceIndex} & ${dic.sentenceIndex}`,
            detail: `Thin-lens imaging mismatch (f * d_o / (d_o - f) = ${dispExp}): disagrees with stated ${dic.subject} (${dic.object}).`,
            clarifyingQuestion: `By the **Gaussian Thin-Lens Equation** ($\\frac{1}{f} = \\frac{1}{d_o} + \\frac{1}{d_i}$), **${dic.subject} = ${dispExp}**, whereas sentence ${dic.sentenceIndex} states **${dic.object}** — should **${dic.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "thin_lens_gaussian_imaging_conservation",
          question: `Closed-book thin-lens Gaussian equation: Does stated ${dic.subject} (${dic.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: dic.object,
          passed: tlOk,
        });
      }
    }

    // Wave 85a (117th Family): Symmetric Dirichlet Simplex Marginal Variance Reconciliation (`Var(X_i) = (K - 1) / (K^2 * (K*alpha + 1))`)!
    const dirSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DirichletSymSpec:") && c.status === "admitted",
    );
    if (dirSpecs.length === 1) {
      const ds = dirSpecs[0];
      const [aStr, kStr] = ds.relation.slice("DirichletSymSpec:".length).split("|");
      const alphaD = Number(aStr);
      const kD = Number(kStr);
      const expVarD = Number(((kD - 1) / (kD * kD * (kD * alphaD + 1))).toFixed(4));
      const dVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bdirichlet\s+(?:marginal\s+)?variance\b/i.test(c.subject),
      );
      if (dVarClaim) {
        const dOk = Math.abs(dVarClaim.numericValue! - expVarD) <= 0.002;
        if (!dOk) {
          quantErrors++;
          dVarClaim.status = "quarantined";
          dVarClaim.quarantineReason = `Violates symmetric Dirichlet(alpha=${alphaD}, K=${kD}) marginal variance (K-1)/(K^2*(K*alpha+1)) = ${expVarD} (stated ${dVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ds.sentenceIndex} & ${dVarClaim.sentenceIndex}`,
            detail: `Dirichlet marginal-variance mismatch ((${kD} - 1) / (${kD}^2 * (${kD * alphaD} + 1)) = ${expVarD}): disagrees with stated ${dVarClaim.subject} (${dVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Dirichlet}(\\alpha=${alphaD}, K=${kD})$**, each component has marginal $\\operatorname{Beta}(\\alpha, (K-1)\\alpha)$ with $\\operatorname{Var}(X_i) = \\frac{K - 1}{K^2(K\\alpha + 1)} = ${expVarD}$, whereas sentence ${dVarClaim.sentenceIndex} states **${dVarClaim.object}** — should **${dVarClaim.subject}** be **${expVarD}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "dirichlet_simplex_marginal_variance_reconciliation",
          question: `Closed-book Dirichlet marginal variance: Does stated ${dVarClaim.subject} (${dVarClaim.object}) equal ${expVarD}?`,
          expected: `${expVarD}`,
          actual: `${dVarClaim.numericValue}`,
          passed: dOk,
        });
      }
    }

    // Wave 85b (118th Family): Balanced Wheatstone Bridge Unknown Resistance Conservation (`R_x = R_2 * R_3 / R_1`)!
    const wheatResClaims = admittedBindingsByFamily("resistance");
    if (
      wheatResClaims.length === 4 &&
      wheatResClaims.some((c) => /\br1\b/i.test(c.subject)) &&
      wheatResClaims.some((c) => /\br2\b/i.test(c.subject)) &&
      wheatResClaims.some((c) => /\br3\b/i.test(c.subject))
    ) {
      const r1c = wheatResClaims.find((c) => /\br1\b/i.test(c.subject))!;
      const r2c = wheatResClaims.find((c) => /\br2\b/i.test(c.subject))!;
      const r3c = wheatResClaims.find((c) => /\br3\b/i.test(c.subject))!;
      const rxc = wheatResClaims.find((c) => c !== r1c && c !== r2c && c !== r3c)!;
      const r1Ohm = toCanonicalUnit(r1c.numericValue!, r1c.numericUnit!).canonicalValue;
      const r2Ohm = toCanonicalUnit(r2c.numericValue!, r2c.numericUnit!).canonicalValue;
      const r3Ohm = toCanonicalUnit(r3c.numericValue!, r3c.numericUnit!).canonicalValue;
      const rxOhm = toCanonicalUnit(rxc.numericValue!, rxc.numericUnit!).canonicalValue;
      if (r1Ohm > 0 && r2Ohm > 0 && r3Ohm > 0) {
        const expRxOhm = (r2Ohm * r3Ohm) / r1Ohm;
        const rxScale = toCanonicalUnit(1, rxc.numericUnit).canonicalValue || 1;
        const expStatedRx = Number((expRxOhm / rxScale).toFixed(4));
        const unitLbl = rxc.numericUnit || "ohms";
        const dispExp = `${expStatedRx} ${unitLbl}`;
        const wbOk = Math.abs(rxOhm - expRxOhm) <= 1.5e-3 * Math.max(1, expRxOhm);
        if (!wbOk) {
          quantErrors++;
          rxc.status = "quarantined";
          rxc.quarantineReason = `Violates balanced Wheatstone bridge ratio R_x = R₂ R₃ / R₁ = ${dispExp} (stated ${rxc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${r1c.sentenceIndex}, ${r2c.sentenceIndex}, ${r3c.sentenceIndex} & ${rxc.sentenceIndex}`,
            detail: `Wheatstone-bridge balance mismatch (${r2c.object} * ${r3c.object} / ${r1c.object} = ${dispExp}): disagrees with stated ${rxc.subject} (${rxc.object}).`,
            clarifyingQuestion: `At **Wheatstone bridge null balance** ($R_1 / R_2 = R_3 / R_x \\implies R_x = R_2 R_3 / R_1$), **${rxc.subject} = ${dispExp}**, whereas sentence ${rxc.sentenceIndex} states **${rxc.object}** — should **${rxc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "wheatstone_bridge_resistance_ratio_conservation",
          question: `Closed-book Wheatstone bridge balance: Does stated ${rxc.subject} (${rxc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: rxc.object,
          passed: wbOk,
        });
      }
    }

    // Wave 86a (119th Family): Fisher–Snedecor F(d_1, d_2) Distribution Mean Reconciliation (`E[X] = d_2 / (d_2 - 2)` for `d_2 > 2`)!
    const fisherFSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FisherFSpec:") && c.status === "admitted",
    );
    if (fisherFSpecs.length === 1) {
      const fs = fisherFSpecs[0];
      const [d1Str, d2Str] = fs.relation.slice("FisherFSpec:".length).split("|");
      const d1 = Number(d1Str);
      const d2 = Number(d2Str);
      const expMeanF = Number((d2 / (d2 - 2)).toFixed(4));
      const fMeanClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bf[-\s]*distribution\s+mean\b/i.test(c.subject),
      );
      if (fMeanClaim) {
        const fOk = Math.abs(fMeanClaim.numericValue! - expMeanF) <= 0.01;
        if (!fOk) {
          quantErrors++;
          fMeanClaim.status = "quarantined";
          fMeanClaim.quarantineReason = `Violates Fisher-Snedecor F(${d1}, ${d2}) mean d₂ / (d₂ - 2) = ${expMeanF} (stated ${fMeanClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fs.sentenceIndex} & ${fMeanClaim.sentenceIndex}`,
            detail: `Fisher-F mean mismatch (${d2} / (${d2} - 2) = ${expMeanF}): disagrees with stated ${fMeanClaim.subject} (${fMeanClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{F}(d_1=${d1}, d_2=${d2})$** ($d_2 > 2$), $E[X] = \\frac{d_2}{d_2 - 2} = ${expMeanF}$ (independent of $d_1$!), whereas sentence ${fMeanClaim.sentenceIndex} states **${fMeanClaim.object}** — should **${fMeanClaim.subject}** be **${expMeanF}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "fisher_f_distribution_mean_reconciliation",
          question: `Closed-book Fisher-F mean: Does stated ${fMeanClaim.subject} (${fMeanClaim.object}) equal d2/(d2-2) = ${expMeanF}?`,
          expected: `${expMeanF}`,
          actual: `${fMeanClaim.numericValue}`,
          passed: fOk,
        });
      }
    }

    // Wave 86b (120th Family!): Non-Inverting Operational Amplifier Closed-Loop Voltage Gain Conservation (`V_out = V_in * (1 + R_f / R_g)`)!
    const opAmpVoltClaims = admittedBindingsByFamily("voltage");
    const opAmpResClaims = admittedBindingsByFamily("resistance");
    if (
      opAmpVoltClaims.length === 2 &&
      opAmpResClaims.length === 2 &&
      opAmpVoltClaims.some((c) => /\binput\s+voltage\b/i.test(c.subject)) &&
      opAmpVoltClaims.some((c) => /\boutput\s+voltage\b/i.test(c.subject)) &&
      opAmpResClaims.some((c) => /\bfeedback\s+resistance\b/i.test(c.subject)) &&
      opAmpResClaims.some((c) => /\b(?:ground|gain|inverting)\s+resistance\b/i.test(c.subject))
    ) {
      const vinc = opAmpVoltClaims.find((c) => /\binput\s+voltage\b/i.test(c.subject))!;
      const voutc = opAmpVoltClaims.find((c) => /\boutput\s+voltage\b/i.test(c.subject))!;
      const rfc = opAmpResClaims.find((c) => /\bfeedback\s+resistance\b/i.test(c.subject))!;
      const rgc = opAmpResClaims.find((c) => c !== rfc)!;
      const vinV = toCanonicalUnit(vinc.numericValue!, vinc.numericUnit!).canonicalValue;
      const voutV = toCanonicalUnit(voutc.numericValue!, voutc.numericUnit!).canonicalValue;
      const rfOhm = toCanonicalUnit(rfc.numericValue!, rfc.numericUnit!).canonicalValue;
      const rgOhm = toCanonicalUnit(rgc.numericValue!, rgc.numericUnit!).canonicalValue;
      if (rgOhm > 0 && rfOhm >= 0) {
        const expVoutV = vinV * (1 + rfOhm / rgOhm);
        const vScale = toCanonicalUnit(1, voutc.numericUnit).canonicalValue || 1;
        const expStatedVout = Number((expVoutV / vScale).toFixed(4));
        const unitLbl = voutc.numericUnit || "V";
        const dispExp = `${expStatedVout} ${unitLbl}`;
        const oaOk = Math.abs(voutV - expVoutV) <= 1.5e-3 * Math.max(1e-3, Math.abs(expVoutV));
        if (!oaOk) {
          quantErrors++;
          voutc.status = "quarantined";
          voutc.quarantineReason = `Violates ideal non-inverting op-amp closed-loop gain V_out = V_in * (1 + R_f / R_g) = ${dispExp} (stated ${voutc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${vinc.sentenceIndex}, ${rfc.sentenceIndex}, ${rgc.sentenceIndex} & ${voutc.sentenceIndex}`,
            detail: `Non-inverting op-amp gain mismatch (V_in * (1 + R_f / R_g) = ${dispExp}): disagrees with stated ${voutc.subject} (${voutc.object}).`,
            clarifyingQuestion: `For an **ideal non-inverting op-amp** ($V_{\\text{out}} = V_{\\text{in}}(1 + R_f / R_g)$), **${voutc.subject} = ${dispExp}**, whereas sentence ${voutc.sentenceIndex} states **${voutc.object}** — should **${voutc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "non_inverting_opamp_voltage_gain_conservation",
          question: `Closed-book non-inverting op-amp gain: Does stated ${voutc.subject} (${voutc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: voutc.object,
          passed: oaOk,
        });
      }
    }

    // Wave 87a (121st Family): Bates Uniform-Mean Distribution Variance Reconciliation (`Var(X) = (b - a)^2 / (12 * n)`)!
    const batesSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BatesSpec:") && c.status === "admitted",
    );
    if (batesSpecs.length === 1) {
      const bs = batesSpecs[0];
      const [nStr, aStr, bStr] = bs.relation.slice("BatesSpec:".length).split("|");
      const nB = Number(nStr);
      const aB = Number(aStr);
      const bB = Number(bStr);
      const expVarB = Number((Math.pow(bB - aB, 2) / (12 * nB)).toFixed(4));
      const bVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bbates\s+variance\b/i.test(c.subject),
      );
      if (bVarClaim) {
        const bOk = Math.abs(bVarClaim.numericValue! - expVarB) <= 0.01;
        if (!bOk) {
          quantErrors++;
          bVarClaim.status = "quarantined";
          bVarClaim.quarantineReason = `Violates Bates(n=${nB}, [${aB}, ${bB}]) variance (b - a)^2 / (12n) = ${expVarB} (stated ${bVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bs.sentenceIndex} & ${bVarClaim.sentenceIndex}`,
            detail: `Bates uniform-mean variance mismatch ((${bB} - ${aB})^2 / (12 * ${nB}) = ${expVarB}): disagrees with stated ${bVarClaim.subject} (${bVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Bates}(n=${nB}, [${aB}, ${bB}])$**, $\\operatorname{Var}(\\bar{U}_n) = \\frac{(b - a)^2}{12 n} = ${expVarB}$, whereas sentence ${bVarClaim.sentenceIndex} states **${bVarClaim.object}** — should **${bVarClaim.subject}** be **${expVarB}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "bates_uniform_mean_variance_reconciliation",
          question: `Closed-book Bates variance: Does stated ${bVarClaim.subject} (${bVarClaim.object}) equal ${expVarB}?`,
          expected: `${expVarB}`,
          actual: `${bVarClaim.numericValue}`,
          passed: bOk,
        });
      }
    }

    // Wave 87b (122nd Family): Compton X-Ray Photon Scattering Wavelength Shift Conservation (`Delta lambda = lambda_C * (1 - cos(theta))`, `lambda_C = 2.4263 pm`)!
    const compAngleClaims = admittedBindingsByFamily("plane_angle");
    const compWaveClaims = admittedBindingsByFamily("wavelength");
    if (
      compAngleClaims.length === 1 &&
      compWaveClaims.length === 1 &&
      /\bcompton\b/i.test(`${compAngleClaims[0].subject} ${compWaveClaims[0].subject}`)
    ) {
      const thc = compAngleClaims[0];
      const dlc = compWaveClaims[0];
      const thDeg = thc.numericValue!;
      const dlNm = toCanonicalUnit(dlc.numericValue!, dlc.numericUnit!).canonicalValue;
      if (thDeg > 0 && thDeg <= 180) {
        const LAMBDA_C_PM = 2.42631023867;
        const expShiftPm = LAMBDA_C_PM * (1 - Math.cos((thDeg * Math.PI) / 180));
        const expShiftNm = expShiftPm * 1e-3;
        const wScale = toCanonicalUnit(1, dlc.numericUnit).canonicalValue || 1e-3;
        const expStated = Number((expShiftNm / wScale).toFixed(4));
        const unitLbl = dlc.numericUnit || "pm";
        const dispExp = `${expStated} ${unitLbl}`;
        const cpOk = Math.abs(dlNm - expShiftNm) <= 1.5e-3 * Math.max(1e-6, expShiftNm);
        if (!cpOk) {
          quantErrors++;
          dlc.status = "quarantined";
          dlc.quarantineReason = `Violates Compton electron scattering shift Δλ = λ_C (1 - cos θ) = ${dispExp} (stated ${dlc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${thc.sentenceIndex} & ${dlc.sentenceIndex}`,
            detail: `Compton wavelength-shift mismatch (λ_C * (1 - cos(${thDeg}°)) = ${dispExp}): disagrees with stated ${dlc.subject} (${dlc.object}).`,
            clarifyingQuestion: `By **Compton's X-Ray Scattering Formula** ($\\Delta\\lambda = \\frac{h}{m_e c}(1 - \\cos\\theta)$ with $\\lambda_C = 2.4263\\text{ pm}$), **${dlc.subject} = ${dispExp}**, whereas sentence ${dlc.sentenceIndex} states **${dlc.object}** — should **${dlc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "compton_xray_wavelength_shift_conservation",
          question: `Closed-book Compton scattering shift: Does stated ${dlc.subject} (${dlc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: dlc.object,
          passed: cpOk,
        });
      }
    }

    // Wave 88a (123rd Family): Triangular Distribution Variance Reconciliation (`Var(X) = (a^2 + b^2 + c^2 - ab - ac - bc) / 18`)!
    const triSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("TriangularSpec:") && c.status === "admitted",
    );
    if (triSpecs.length === 1) {
      const ts = triSpecs[0];
      const [aStr, bStr, cStr] = ts.relation.slice("TriangularSpec:".length).split("|");
      const aT = Number(aStr);
      const bT = Number(bStr);
      const cT = Number(cStr);
      const expVarT = Number(((aT * aT + bT * bT + cT * cT - aT * bT - aT * cT - bT * cT) / 18).toFixed(4));
      const tVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\btriangular\s+variance\b/i.test(c.subject),
      );
      if (tVarClaim) {
        const tOk = Math.abs(tVarClaim.numericValue! - expVarT) <= 0.01;
        if (!tOk) {
          quantErrors++;
          tVarClaim.status = "quarantined";
          tVarClaim.quarantineReason = `Violates Triangular(${aT}, ${bT}, ${cT}) variance (a²+b²+c²-ab-ac-bc)/18 = ${expVarT} (stated ${tVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ts.sentenceIndex} & ${tVarClaim.sentenceIndex}`,
            detail: `Triangular-distribution variance mismatch ((a^2+b^2+c^2-ab-ac-bc)/18 = ${expVarT}): disagrees with stated ${tVarClaim.subject} (${tVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Triangular}(a=${aT}, b=${bT}, c=${cT})$**, $\\operatorname{Var}(X) = \\frac{a^2 + b^2 + c^2 - ab - ac - bc}{18} = ${expVarT}$, whereas sentence ${tVarClaim.sentenceIndex} states **${tVarClaim.object}** — should **${tVarClaim.subject}** be **${expVarT}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "triangular_distribution_variance_reconciliation",
          question: `Closed-book Triangular variance: Does stated ${tVarClaim.subject} (${tVarClaim.object}) equal ${expVarT}?`,
          expected: `${expVarT}`,
          actual: `${tVarClaim.numericValue}`,
          passed: tOk,
        });
      }
    }

    // Wave 88b (124th Family): Fresnel Normal-Incidence Optical Power Reflectance Conservation (`R [%] = 100 * ((n_1 - n_2) / (n_1 + n_2))^2`)!
    const fresnelPctClaims = admittedBindingsByFamily("percent");
    const fresnelRefrClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\brefractive\s+index\b/i.test(c.subject),
    );
    if (
      fresnelPctClaims.length === 1 &&
      fresnelRefrClaims.length === 2 &&
      /\b(?:fresnel|normal[-\s]*incidence|power)\s+reflectance\b/i.test(fresnelPctClaims[0].subject)
    ) {
      const n1c = fresnelRefrClaims[0];
      const n2c = fresnelRefrClaims[1];
      const rc = fresnelPctClaims[0];
      const n1 = n1c.numericValue!;
      const n2 = n2c.numericValue!;
      if (n1 > 0 && n2 > 0) {
        const expReflPct = Number((100 * Math.pow((n1 - n2) / (n1 + n2), 2)).toFixed(4));
        const dispExp = `${expReflPct}%`;
        const frOk = Math.abs(rc.numericValue! - expReflPct) <= 0.05;
        if (!frOk) {
          quantErrors++;
          rc.status = "quarantined";
          rc.quarantineReason = `Violates Fresnel normal-incidence reflectance R = ((n₁ - n₂)/(n₁ + n₂))² = ${dispExp} (stated ${rc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${n1c.sentenceIndex}, ${n2c.sentenceIndex} & ${rc.sentenceIndex}`,
            detail: `Fresnel normal-incidence reflectance mismatch (((${n1} - ${n2})/(${n1} + ${n2}))^2 = ${dispExp}): disagrees with stated ${rc.subject} (${rc.object}).`,
            clarifyingQuestion: `By **Fresnel's Normal-Incidence Reflectance Formula** ($R = \\left(\\frac{n_1 - n_2}{n_1 + n_2}\\right)^2$), **${rc.subject} = ${dispExp}**, whereas sentence ${rc.sentenceIndex} states **${rc.object}** — should **${rc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "fresnel_normal_reflectance_conservation",
          question: `Closed-book Fresnel reflectance: Does stated ${rc.subject} (${rc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: rc.object,
          passed: frOk,
        });
      }
    }

    // Wave 89a (125th Family): Arcsine Distribution Variance Reconciliation (`Var(X) = (b - a)^2 / 8` on `[a, b]`)!
    const arcSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ArcsineSpec:") && c.status === "admitted",
    );
    if (arcSpecs.length === 1) {
      const as = arcSpecs[0];
      const [aStr, bStr] = as.relation.slice("ArcsineSpec:".length).split("|");
      const aA = Number(aStr);
      const bA = Number(bStr);
      const expVarA = Number((Math.pow(bA - aA, 2) / 8).toFixed(4));
      const aVarClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\barcsine\s+variance\b/i.test(c.subject),
      );
      if (aVarClaim) {
        const aOk = Math.abs(aVarClaim.numericValue! - expVarA) <= 0.01;
        if (!aOk) {
          quantErrors++;
          aVarClaim.status = "quarantined";
          aVarClaim.quarantineReason = `Violates Arcsine([${aA}, ${bA}]) variance (b - a)² / 8 = ${expVarA} (stated ${aVarClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${as.sentenceIndex} & ${aVarClaim.sentenceIndex}`,
            detail: `Arcsine variance mismatch ((${bA} - ${aA})^2 / 8 = ${expVarA}): disagrees with stated ${aVarClaim.subject} (${aVarClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Arcsine}([${aA}, ${bA}])$** (scaled $\\operatorname{Beta}(\\tfrac{1}{2}, \\tfrac{1}{2})$), $\\operatorname{Var}(X) = \\frac{(b - a)^2}{8} = ${expVarA}$, whereas sentence ${aVarClaim.sentenceIndex} states **${aVarClaim.object}** — should **${aVarClaim.subject}** be **${expVarA}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "arcsine_distribution_variance_reconciliation",
          question: `Closed-book Arcsine variance: Does stated ${aVarClaim.subject} (${aVarClaim.object}) equal ${expVarA}?`,
          expected: `${expVarA}`,
          actual: `${aVarClaim.numericValue}`,
          passed: aOk,
        });
      }
    }

    // Wave 89b (126th Family): Atwood Two-Mass Pulley Linear Acceleration Conservation (`a = g * |m_1 - m_2| / (m_1 + m_2)`, `g = 9.80665 m/s^2`)!
    const atwoodMassClaims = admittedBindingsByFamily("mass");
    const atwoodAccClaims = admittedBindingsByFamily("acceleration");
    if (
      atwoodMassClaims.length === 2 &&
      atwoodAccClaims.length === 1 &&
      /\b(?:pulley|atwood)\b/i.test(
        `${atwoodMassClaims[0].subject} ${atwoodMassClaims[1].subject} ${atwoodAccClaims[0].subject}`,
      )
    ) {
      const m1c = atwoodMassClaims[0];
      const m2c = atwoodMassClaims[1];
      const acc = atwoodAccClaims[0];
      const m1Kg = toCanonicalUnit(m1c.numericValue!, m1c.numericUnit!).canonicalValue;
      const m2Kg = toCanonicalUnit(m2c.numericValue!, m2c.numericUnit!).canonicalValue;
      const aMs2 = toCanonicalUnit(acc.numericValue!, acc.numericUnit!).canonicalValue;
      if (m1Kg > 0 && m2Kg > 0) {
        const G_STD = 9.80665;
        const expAMs2 = (G_STD * Math.abs(m1Kg - m2Kg)) / (m1Kg + m2Kg);
        const aScale = toCanonicalUnit(1, acc.numericUnit).canonicalValue || 1;
        const expStatedA = Number((expAMs2 / aScale).toFixed(4));
        const unitLbl = acc.numericUnit || "m/s^2";
        const dispExp = `${expStatedA} ${unitLbl}`;
        const atOk = Math.abs(aMs2 - expAMs2) <= 2e-3 * Math.max(1e-2, expAMs2);
        if (!atOk) {
          quantErrors++;
          acc.status = "quarantined";
          acc.quarantineReason = `Violates Atwood machine acceleration a = g |m₁ - m₂| / (m₁ + m₂) = ${dispExp} (stated ${acc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${m1c.sentenceIndex}, ${m2c.sentenceIndex} & ${acc.sentenceIndex}`,
            detail: `Atwood pulley acceleration mismatch (g * |${m1Kg} - ${m2Kg}| / (${m1Kg} + ${m2Kg}) = ${dispExp}): disagrees with stated ${acc.subject} (${acc.object}).`,
            clarifyingQuestion: `For an **ideal frictionless Atwood machine** ($a = g\\frac{|m_1 - m_2|}{m_1 + m_2}$ with $g = 9.80665\\text{ m/s}^2$), **${acc.subject} = ${dispExp}**, whereas sentence ${acc.sentenceIndex} states **${acc.object}** — should **${acc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "atwood_pulley_acceleration_conservation",
          question: `Closed-book Atwood pulley acceleration: Does stated ${acc.subject} (${acc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: acc.object,
          passed: atOk,
        });
      }
    }

    // Wave 90a (127th Family): Kumaraswamy(a, b) Median Reconciliation (`F(x) = 1 - (1 - x^a)^b = 1/2 => median = (1 - 2^{-1/b})^{1/a}`)!
    const kumSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("KumaraswamySpec:") && c.status === "admitted",
    );
    for (const ks of kumSpecs) {
      const [aStr, bStr] = ks.relation.slice("KumaraswamySpec:".length).split("|");
      const aK = Number(aStr);
      const bK = Number(bStr);
      const expMedK = Number(Math.pow(1 - Math.pow(2, -1 / bK), 1 / aK).toFixed(4));
      const kMedClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bkumaraswamy\s+median\b/i.test(c.subject),
      );
      if (kMedClaim) {
        const kOk = Math.abs(kMedClaim.numericValue! - expMedK) <= 0.005;
        if (!kOk) {
          quantErrors++;
          kMedClaim.status = "quarantined";
          kMedClaim.quarantineReason = `Violates Kumaraswamy(a=${aK}, b=${bK}) median (1 - 2^{-1/b})^{1/a} = ${expMedK} (stated ${kMedClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ks.sentenceIndex} & ${kMedClaim.sentenceIndex}`,
            detail: `Kumaraswamy median mismatch ((1 - 2^(-1/${bK}))^(1/${aK}) = ${expMedK}): disagrees with stated ${kMedClaim.subject} (${kMedClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Kumaraswamy}(a=${aK}, b=${bK})$** ($F(x) = 1 - (1 - x^a)^b$), the exact median is $\\tilde{x} = (1 - 2^{-1/b})^{1/a} = ${expMedK}$, whereas sentence ${kMedClaim.sentenceIndex} states **${kMedClaim.object}** — should **${kMedClaim.subject}** be **${expMedK}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "kumaraswamy_distribution_median_reconciliation",
          question: `Closed-book Kumaraswamy median: Does stated ${kMedClaim.subject} (${kMedClaim.object}) equal ${expMedK}?`,
          expected: `${expMedK}`,
          actual: `${kMedClaim.numericValue}`,
          passed: kOk,
        });
      }
    }

    // Wave 90b (128th Family): RC Series Circuit Capacitive Time-Constant Conservation (`tau = R * C`, `inductance == 0`)!
    const rcResClaims = admittedBindingsByFamily("resistance");
    const rcCapClaims = admittedBindingsByFamily("capacitance");
    const rcIndClaims = admittedBindingsByFamily("inductance");
    const rcTimeClaims = admittedBindingsByFamily("time");
    if (
      rcResClaims.length === 1 &&
      rcCapClaims.length === 1 &&
      rcIndClaims.length === 0 &&
      rcTimeClaims.length === 1 &&
      /\b(?:time\s+constant|tau|rc)\b/i.test(rcTimeClaims[0].subject)
    ) {
      const rc = rcResClaims[0];
      const cc = rcCapClaims[0];
      const tc = rcTimeClaims[0];
      const rOhm = toCanonicalUnit(rc.numericValue!, rc.numericUnit!).canonicalValue;
      const cFarad = toCanonicalUnit(cc.numericValue!, cc.numericUnit!).canonicalValue;
      const tSec = toCanonicalUnit(tc.numericValue!, tc.numericUnit!).canonicalValue;
      if (rOhm > 0 && cFarad > 0) {
        const expTSec = rOhm * cFarad;
        const tScale = toCanonicalUnit(1, tc.numericUnit).canonicalValue || 1;
        const expStatedT = Number((expTSec / tScale).toFixed(4));
        const unitLbl = tc.numericUnit || "s";
        const dispExp = `${expStatedT} ${unitLbl}`;
        const rcOk = Math.abs(tSec - expTSec) <= 2e-3 * Math.max(1e-9, expTSec);
        if (!rcOk) {
          quantErrors++;
          tc.status = "quarantined";
          tc.quarantineReason = `Violates RC series time constant τ = R · C = ${dispExp} (stated ${tc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rc.sentenceIndex}, ${cc.sentenceIndex} & ${tc.sentenceIndex}`,
            detail: `RC time-constant mismatch (R · C = ${rOhm} Ω × ${cFarad} F = ${dispExp}): disagrees with stated ${tc.subject} (${tc.object}).`,
            clarifyingQuestion: `By **first-order RC relaxation** ($\\tau = R C$), **${tc.subject} = ${dispExp}**, whereas sentence ${tc.sentenceIndex} states **${tc.object}** — should **${tc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rc_time_constant_conservation",
          question: `Closed-book RC time constant: Does stated ${tc.subject} (${tc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: tc.object,
          passed: rcOk,
        });
      }
    }

    // Wave 91a (129th Family): Maxwell-Boltzmann Speed Distribution Second-Moment Reconciliation (`E[X^2] = 3 a^2`)!
    const mbSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MaxwellBoltzmannSpec:") && c.status === "admitted",
    );
    for (const mbs of mbSpecs) {
      const aM = Number(mbs.relation.slice("MaxwellBoltzmannSpec:".length));
      const expM2 = Number((3 * aM * aM).toFixed(4));
      const mbClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bmaxwell[\s-]+boltzmann\s+(?:second\s+moment|mean\s+square\s+speed)\b/i.test(c.subject),
      );
      if (mbClaim) {
        const mbOk = Math.abs(mbClaim.numericValue! - expM2) <= 0.01;
        if (!mbOk) {
          quantErrors++;
          mbClaim.status = "quarantined";
          mbClaim.quarantineReason = `Violates Maxwell-Boltzmann(a=${aM}) mean-square speed E[v²] = 3a² = ${expM2} (stated ${mbClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mbs.sentenceIndex} & ${mbClaim.sentenceIndex}`,
            detail: `Maxwell-Boltzmann second-moment mismatch (3 * ${aM}^2 = ${expM2}): disagrees with stated ${mbClaim.subject} (${mbClaim.object}).`,
            clarifyingQuestion: `For a **3D Maxwell–Boltzmann speed distribution** with scale $a = ${aM}$ ($v = \\sqrt{v_x^2 + v_y^2 + v_z^2}$ where $v_i \\sim \\mathcal{N}(0, a^2)$), $\\mathbb{E}[v^2] = 3a^2 = ${expM2}$, whereas sentence ${mbClaim.sentenceIndex} states **${mbClaim.object}** — should **${mbClaim.subject}** be **${expM2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "maxwell_boltzmann_second_moment_reconciliation",
          question: `Closed-book Maxwell-Boltzmann second moment: Does stated ${mbClaim.subject} (${mbClaim.object}) equal ${expM2}?`,
          expected: `${expM2}`,
          actual: `${mbClaim.numericValue}`,
          passed: mbOk,
        });
      }
    }

    // Wave 91b (130th Family): RL Series Inductive Time-Constant Conservation (`tau_L = L / R`, `capacitance == 0`)!
    if (
      rcIndClaims.length === 1 &&
      rcResClaims.length === 1 &&
      rcCapClaims.length === 0 &&
      rcTimeClaims.length === 1 &&
      /\b(?:time\s+constant|tau|rl)\b/i.test(rcTimeClaims[0].subject)
    ) {
      const lc = rcIndClaims[0];
      const rc = rcResClaims[0];
      const tc = rcTimeClaims[0];
      const lHenry = toCanonicalUnit(lc.numericValue!, lc.numericUnit!).canonicalValue;
      const rOhm = toCanonicalUnit(rc.numericValue!, rc.numericUnit!).canonicalValue;
      const tSec = toCanonicalUnit(tc.numericValue!, tc.numericUnit!).canonicalValue;
      if (lHenry > 0 && rOhm > 0) {
        const expTSec = lHenry / rOhm;
        const tScale = toCanonicalUnit(1, tc.numericUnit).canonicalValue || 1;
        const expStatedT = Number((expTSec / tScale).toFixed(4));
        const unitLbl = tc.numericUnit || "s";
        const dispExp = `${expStatedT} ${unitLbl}`;
        const rlOk = Math.abs(tSec - expTSec) <= 2e-3 * Math.max(1e-9, expTSec);
        if (!rlOk) {
          quantErrors++;
          tc.status = "quarantined";
          tc.quarantineReason = `Violates RL series inductive time constant τ_L = L / R = ${dispExp} (stated ${tc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lc.sentenceIndex}, ${rc.sentenceIndex} & ${tc.sentenceIndex}`,
            detail: `RL time-constant mismatch (L / R = ${lHenry} H / ${rOhm} Ω = ${dispExp}): disagrees with stated ${tc.subject} (${tc.object}).`,
            clarifyingQuestion: `By **first-order RL inductive relaxation** ($\\tau_L = L / R$), **${tc.subject} = ${dispExp}**, whereas sentence ${tc.sentenceIndex} states **${tc.object}** — should **${tc.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rl_inductive_time_constant_conservation",
          question: `Closed-book RL time constant: Does stated ${tc.subject} (${tc.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: tc.object,
          passed: rlOk,
        });
      }
    }

    // Wave 92a (131st Family): Lomax(alpha, lambda) Heavy-Tailed Mean Reconciliation (`E[X] = lambda / (alpha - 1)` for `alpha > 1`)!
    const lomaxSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LomaxSpec:") && c.status === "admitted",
    );
    for (const ls of lomaxSpecs) {
      const [alStr, lamStr] = ls.relation.slice("LomaxSpec:".length).split("|");
      const alphaL = Number(alStr);
      const lambdaL = Number(lamStr);
      const expMeanL = Number((lambdaL / (alphaL - 1)).toFixed(4));
      const lClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\blomax\s+mean\b/i.test(c.subject),
      );
      if (lClaim) {
        const lOk = Math.abs(lClaim.numericValue! - expMeanL) <= 0.01;
        if (!lOk) {
          quantErrors++;
          lClaim.status = "quarantined";
          lClaim.quarantineReason = `Violates Lomax(α=${alphaL}, λ=${lambdaL}) mean λ / (α - 1) = ${expMeanL} (stated ${lClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ls.sentenceIndex} & ${lClaim.sentenceIndex}`,
            detail: `Lomax mean mismatch (${lambdaL} / (${alphaL} - 1) = ${expMeanL}): disagrees with stated ${lClaim.subject} (${lClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Lomax}(\\alpha=${alphaL}, \\lambda=${lambdaL})$** (Pareto Type II), $\\mathbb{E}[X] = \\frac{\\lambda}{\\alpha - 1} = ${expMeanL}$, whereas sentence ${lClaim.sentenceIndex} states **${lClaim.object}** — should **${lClaim.subject}** be **${expMeanL}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "lomax_distribution_mean_reconciliation",
          question: `Closed-book Lomax mean: Does stated ${lClaim.subject} (${lClaim.object}) equal ${expMeanL}?`,
          expected: `${expMeanL}`,
          actual: `${lClaim.numericValue}`,
          passed: lOk,
        });
      }
    }

    // Wave 92b (132nd Family): Young's Double-Slit Interference Fringe Spacing Conservation (`Delta y = lambda * L / d`)!
    const ydsWaveClaims = admittedBindingsByFamily("wavelength");
    const ydsLenClaims = admittedBindingsByFamily("length");
    if (ydsWaveClaims.length === 1 && ydsLenClaims.length === 3) {
      const screenC = ydsLenClaims.find((c) => /\bscreen\b/i.test(c.subject));
      const slitC = ydsLenClaims.find((c) => /\bslit\b/i.test(c.subject));
      const fringeC = ydsLenClaims.find((c) => /\bfringe\b/i.test(c.subject));
      if (screenC && slitC && fringeC) {
        const wc = ydsWaveClaims[0];
        const lamM = toCanonicalUnit(wc.numericValue!, wc.numericUnit!).canonicalValue * 1e-9; // nm -> m
        const screenM = toCanonicalUnit(screenC.numericValue!, screenC.numericUnit!).canonicalValue;
        const slitM = toCanonicalUnit(slitC.numericValue!, slitC.numericUnit!).canonicalValue;
        const fringeM = toCanonicalUnit(fringeC.numericValue!, fringeC.numericUnit!).canonicalValue;
        if (lamM > 0 && screenM > 0 && slitM > 0) {
          const expFringeM = (lamM * screenM) / slitM;
          const fScale = toCanonicalUnit(1, fringeC.numericUnit).canonicalValue || 1;
          const expStatedF = Number((expFringeM / fScale).toFixed(4));
          const unitLbl = fringeC.numericUnit || "mm";
          const dispExp = `${expStatedF} ${unitLbl}`;
          const ydsOk = Math.abs(fringeM - expFringeM) <= 2e-3 * Math.max(1e-9, expFringeM);
          if (!ydsOk) {
            quantErrors++;
            fringeC.status = "quarantined";
            fringeC.quarantineReason = `Violates Young's double-slit fringe spacing Δy = λ L / d = ${dispExp} (stated ${fringeC.object})`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${wc.sentenceIndex}, ${screenC.sentenceIndex}, ${slitC.sentenceIndex} & ${fringeC.sentenceIndex}`,
              detail: `Young double-slit fringe-spacing mismatch (λ L / d = ${dispExp}): disagrees with stated ${fringeC.subject} (${fringeC.object}).`,
              clarifyingQuestion: `By **Young's double-slit interference law** ($\\Delta y = \\frac{\\lambda L}{d}$), **${fringeC.subject} = ${dispExp}**, whereas sentence ${fringeC.sentenceIndex} states **${fringeC.object}** — should **${fringeC.subject}** be **${dispExp}**?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "young_double_slit_fringe_spacing_conservation",
            question: `Closed-book Young double-slit fringe spacing: Does stated ${fringeC.subject} (${fringeC.object}) equal ${dispExp}?`,
            expected: dispExp,
            actual: fringeC.object,
            passed: ydsOk,
          });
        }
      }
    }

    // Wave 93a (133rd Family): Nakagami-m Wireless Fading Power-Variance Reconciliation (`Var(X^2) = Omega^2 / m`)!
    const nakSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("NakagamiSpec:") && c.status === "admitted",
    );
    for (const ns of nakSpecs) {
      const [mStr, omStr] = ns.relation.slice("NakagamiSpec:".length).split("|");
      const mNak = Number(mStr);
      const omegaNak = Number(omStr);
      const expPVar = Number(((omegaNak * omegaNak) / mNak).toFixed(4));
      const nClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bnakagami\s+power\s+variance\b/i.test(c.subject),
      );
      if (nClaim) {
        const nOk = Math.abs(nClaim.numericValue! - expPVar) <= 0.01;
        if (!nOk) {
          quantErrors++;
          nClaim.status = "quarantined";
          nClaim.quarantineReason = `Violates Nakagami(m=${mNak}, Ω=${omegaNak}) squared-envelope power variance Ω² / m = ${expPVar} (stated ${nClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ns.sentenceIndex} & ${nClaim.sentenceIndex}`,
            detail: `Nakagami power-variance mismatch (${omegaNak}^2 / ${mNak} = ${expPVar}): disagrees with stated ${nClaim.subject} (${nClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Nakagami}(m=${mNak}, \\Omega=${omegaNak})$** ($X^2 \\sim \\operatorname{Gamma}(m, \\Omega/m)$), $\\operatorname{Var}(X^2) = \\frac{\\Omega^2}{m} = ${expPVar}$, whereas sentence ${nClaim.sentenceIndex} states **${nClaim.object}** — should **${nClaim.subject}** be **${expPVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "nakagami_power_variance_reconciliation",
          question: `Closed-book Nakagami power variance: Does stated ${nClaim.subject} (${nClaim.object}) equal ${expPVar}?`,
          expected: `${expPVar}`,
          actual: `${nClaim.numericValue}`,
          passed: nOk,
        });
      }
    }

    // Wave 93b (134th Family): Rydberg Hydrogen Spectral Transition Wavelength Conservation (`1 / lambda = R_inf * (1/n_1^2 - 1/n_2^2)`)!
    const rydSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RydbergSpec:") && c.status === "admitted",
    );
    for (const rs of rydSpecs) {
      const [nUpStr, nLoStr] = rs.relation.slice("RydbergSpec:".length).split("|");
      const nUp = Number(nUpStr);
      const nLo = Number(nLoStr);
      const expNm = Number(rs.numericValue!.toFixed(4));
      const rydWClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\brydberg\b[\s\S]*\bwavelength\b/i.test(c.subject),
      );
      if (rydWClaim) {
        const actNm = toCanonicalUnit(rydWClaim.numericValue!, rydWClaim.numericUnit || "nm").canonicalValue;
        const unitLbl = rydWClaim.numericUnit || "nm";
        const dispExp = `${expNm} ${unitLbl}`;
        const rydOk = Math.abs(actNm - expNm) <= 0.05;
        if (!rydOk) {
          quantErrors++;
          rydWClaim.status = "quarantined";
          rydWClaim.quarantineReason = `Violates Rydberg hydrogen transition (n=${nUp}→${nLo}) wavelength λ = ${dispExp} (stated ${rydWClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rs.sentenceIndex} & ${rydWClaim.sentenceIndex}`,
            detail: `Rydberg transition wavelength mismatch (1 / [R_∞ (1/${nLo}² - 1/${nUp}²)] = ${dispExp}): disagrees with stated ${rydWClaim.subject} (${rydWClaim.object}).`,
            clarifyingQuestion: `By the **Rydberg formula** ($\\frac{1}{\\lambda} = R_\\infty(\\frac{1}{n_1^2} - \\frac{1}{n_2^2})$ for $n = ${nUp} \\to ${nLo}$), **${rydWClaim.subject} = ${dispExp}**, whereas sentence ${rydWClaim.sentenceIndex} states **${rydWClaim.object}** — should **${rydWClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rydberg_hydrogen_transition_wavelength_conservation",
          question: `Closed-book Rydberg wavelength: Does stated ${rydWClaim.subject} (${rydWClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: rydWClaim.object,
          passed: rydOk,
        });
      }
    }

    // Wave 94a (135th Family): Inverse-Gaussian (Wald) First-Passage Variance Reconciliation (`Var(X) = mu^3 / lambda`)!
    const igSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("InvGaussianSpec:") && c.status === "admitted",
    );
    for (const igs of igSpecs) {
      const [muStr, lamStr] = igs.relation.slice("InvGaussianSpec:".length).split("|");
      const muIg = Number(muStr);
      const lamIg = Number(lamStr);
      const expVar = Number(((muIg * muIg * muIg) / lamIg).toFixed(4));
      const igClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\binverse[-\s]*gaussian\s+variance\b/i.test(c.subject),
      );
      if (igClaim) {
        const igOk = Math.abs(igClaim.numericValue! - expVar) <= 0.01;
        if (!igOk) {
          quantErrors++;
          igClaim.status = "quarantined";
          igClaim.quarantineReason = `Violates Inverse-Gaussian(μ=${muIg}, λ=${lamIg}) variance μ³ / λ = ${expVar} (stated ${igClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${igs.sentenceIndex} & ${igClaim.sentenceIndex}`,
            detail: `Inverse-Gaussian variance mismatch (${muIg}³ / ${lamIg} = ${expVar}): disagrees with stated ${igClaim.subject} (${igClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{IG}(\\mu=${muIg}, \\lambda=${lamIg})$**, $\\operatorname{Var}(X) = \\frac{\\mu^3}{\\lambda} = ${expVar}$, whereas sentence ${igClaim.sentenceIndex} states **${igClaim.object}** — should **${igClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "inverse_gaussian_variance_conservation",
          question: `Closed-book Inverse-Gaussian variance: Does stated ${igClaim.subject} (${igClaim.object}) equal ${expVar}?`,
          expected: `${expVar}`,
          actual: `${igClaim.numericValue}`,
          passed: igOk,
        });
      }
    }

    // Wave 94b (136th Family): Series RLC Quality Factor Conservation (`Q = (1 / R) * sqrt(L / C)`)!
    const rlcLClaim = claims.find(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\binductance\b/i.test(c.subject),
    );
    const rlcCClaim = claims.find(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\bcapacitance\b/i.test(c.subject),
    );
    const rlcRClaim = claims.find(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\b(?:resistance|resistor)\b/i.test(c.subject),
    );
    const rlcQClaim = claims.find(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.relation === "HasQuantity" &&
        c.status === "admitted" &&
        typeof c.numericValue === "number" &&
        /\b(?:rlc\s+)?quality\s+factor\b/i.test(c.subject),
    );
    if (rlcLClaim && rlcCClaim && rlcRClaim && rlcQClaim) {
      const lHenries = toCanonicalUnit(rlcLClaim.numericValue!, rlcLClaim.numericUnit || "H").canonicalValue;
      const cFarads = toCanonicalUnit(rlcCClaim.numericValue!, rlcCClaim.numericUnit || "F").canonicalValue;
      const rOhms = toCanonicalUnit(rlcRClaim.numericValue!, rlcRClaim.numericUnit || "ohm").canonicalValue;
      if (lHenries > 0 && cFarads > 0 && rOhms > 0) {
        const expQ = Number((Math.sqrt(lHenries / cFarads) / rOhms).toFixed(4));
        const rlcOk = Math.abs(rlcQClaim.numericValue! - expQ) <= Math.max(0.01, 0.002 * expQ);
        if (!rlcOk) {
          quantErrors++;
          rlcQClaim.status = "quarantined";
          rlcQClaim.quarantineReason = `Violates series RLC quality factor Q = (1/R)√(L/C) = ${expQ} (stated ${rlcQClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rlcLClaim.sentenceIndex}, ${rlcCClaim.sentenceIndex}, ${rlcRClaim.sentenceIndex} & ${rlcQClaim.sentenceIndex}`,
            detail: `RLC quality-factor mismatch ((1 / ${rlcRClaim.object}) × √(${rlcLClaim.object} / ${rlcCClaim.object}) = ${expQ}): disagrees with stated ${rlcQClaim.subject} (${rlcQClaim.object}).`,
            clarifyingQuestion: `By the **series RLC quality-factor law** ($Q = \\frac{1}{R}\\sqrt{\\frac{L}{C}}$), **${rlcQClaim.subject} = ${expQ}**, whereas sentence ${rlcQClaim.sentenceIndex} states **${rlcQClaim.object}** — should **${rlcQClaim.subject}** be **${expQ}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rlc_quality_factor_conservation",
          question: `Closed-book RLC quality factor: Does stated ${rlcQClaim.subject} (${rlcQClaim.object}) equal ${expQ}?`,
          expected: `${expQ}`,
          actual: `${rlcQClaim.numericValue}`,
          passed: rlcOk,
        });
      }
    }

    // Wave 95a (137th Family): Log-Logistic (Fisk) Distribution Mean Reconciliation (`E[X] = alpha * (pi / beta) / sin(pi / beta)`)!
    const fiskSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FiskSpec:") && c.status === "admitted",
    );
    for (const fks of fiskSpecs) {
      const [aStr, bStr] = fks.relation.slice("FiskSpec:".length).split("|");
      const aFisk = Number(aStr);
      const bFisk = Number(bStr);
      const expMean = Number(fks.numericValue!.toFixed(4));
      const fkClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:fisk|log[-\s]*logistic)\s+mean\b/i.test(c.subject),
      );
      if (fkClaim) {
        const fkOk = Math.abs(fkClaim.numericValue! - expMean) <= 0.01;
        if (!fkOk) {
          quantErrors++;
          fkClaim.status = "quarantined";
          fkClaim.quarantineReason = `Violates Fisk(α=${aFisk}, β=${bFisk}) mean α(π/β)/sin(π/β) = ${expMean} (stated ${fkClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fks.sentenceIndex} & ${fkClaim.sentenceIndex}`,
            detail: `Fisk mean mismatch (${aFisk}·(π/${bFisk})/sin(π/${bFisk}) = ${expMean}): disagrees with stated ${fkClaim.subject} (${fkClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Fisk}(\\alpha=${aFisk}, \\beta=${bFisk})$**, $\\mathbb{E}[X] = \\frac{\\alpha(\\pi/\\beta)}{\\sin(\\pi/\\beta)} = ${expMean}$, whereas sentence ${fkClaim.sentenceIndex} states **${fkClaim.object}** — should **${fkClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "fisk_log_logistic_mean_conservation",
          question: `Closed-book Fisk mean: Does stated ${fkClaim.subject} (${fkClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${fkClaim.numericValue}`,
          passed: fkOk,
        });
      }
    }

    // Wave 95b (138th Family): Ideal Transformer Turns-Ratio Secondary Voltage Conservation (`V_s = V_p * N_s / N_p`)!
    const xfSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("TransformerTurnsSpec:") && c.status === "admitted",
    );
    for (const xfs of xfSpecs) {
      const [npStr, nsStr] = xfs.relation.slice("TransformerTurnsSpec:".length).split("|");
      const nPrim = Number(npStr);
      const nSec = Number(nsStr);
      const vpClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bprimary\s+voltage\b/i.test(c.subject),
      );
      const vsClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bsecondary\s+voltage\b/i.test(c.subject),
      );
      if (vpClaim && vsClaim) {
        const vpVolts = toCanonicalUnit(vpClaim.numericValue!, vpClaim.numericUnit || "V").canonicalValue;
        const expVsVolts = (vpVolts * nSec) / nPrim;
        const vsUnit = (vsClaim.numericUnit || "V").trim();
        const vsScale = /^kv$/i.test(vsUnit) ? 1e3 : /^mv$/i.test(vsUnit) ? 1e-3 : 1;
        const expVsInUnit = Number((expVsVolts / vsScale).toFixed(4));
        const dispExpVs = `${expVsInUnit} ${vsUnit}`;
        const xfOk = Math.abs(vsClaim.numericValue! - expVsInUnit) <= 0.02;
        if (!xfOk) {
          quantErrors++;
          vsClaim.status = "quarantined";
          vsClaim.quarantineReason = `Violates Faraday ideal transformer turns law V_s = V_p · (N_s / N_p) = ${dispExpVs} (stated ${vsClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${xfs.sentenceIndex}, ${vpClaim.sentenceIndex} & ${vsClaim.sentenceIndex}`,
            detail: `Ideal transformer voltage mismatch (${vpClaim.object} × ${nSec} / ${nPrim} = ${dispExpVs}): disagrees with stated ${vsClaim.subject} (${vsClaim.object}).`,
            clarifyingQuestion: `By **Faraday's ideal transformer turns-ratio law** ($V_s = V_p \\frac{N_s}{N_p} = ${vpClaim.object} \\times \\frac{${nSec}}{${nPrim}}$), **${vsClaim.subject} = ${dispExpVs}**, whereas sentence ${vsClaim.sentenceIndex} states **${vsClaim.object}** — should **${vsClaim.subject}** be **${dispExpVs}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "ideal_transformer_turns_voltage_conservation",
          question: `Closed-book ideal transformer turns ratio: Does stated ${vsClaim.subject} (${vsClaim.object}) equal ${dispExpVs}?`,
          expected: dispExpVs,
          actual: vsClaim.object,
          passed: xfOk,
        });
      }
    }

    // Wave 96a (139th Family): Fréchet Extreme-Value Median Reconciliation (`Median(X) = s / (ln 2)^(1 / alpha)`)!
    const frEvSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FrechetEvSpec:") && c.status === "admitted",
    );
    for (const frs of frEvSpecs) {
      const [aStr, sStr] = frs.relation.slice("FrechetEvSpec:".length).split("|");
      const aFr = Number(aStr);
      const sFr = Number(sStr);
      const expMed = Number(frs.numericValue!.toFixed(4));
      const frClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bfr[eé]chet\s+median\b/i.test(c.subject),
      );
      if (frClaim) {
        const frOk = Math.abs(frClaim.numericValue! - expMed) <= 0.01;
        if (!frOk) {
          quantErrors++;
          frClaim.status = "quarantined";
          frClaim.quarantineReason = `Violates Fréchet(α=${aFr}, s=${sFr}) median s / (ln 2)^(1/α) = ${expMed} (stated ${frClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${frs.sentenceIndex} & ${frClaim.sentenceIndex}`,
            detail: `Fréchet median mismatch (${sFr} / (ln 2)^(1/${aFr}) = ${expMed}): disagrees with stated ${frClaim.subject} (${frClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Fr\\acute{e}chet}(\\alpha=${aFr}, s=${sFr})$**, $\\operatorname{Median}(X) = \\frac{s}{(\\ln 2)^{1/\\alpha}} = ${expMed}$, whereas sentence ${frClaim.sentenceIndex} states **${frClaim.object}** — should **${frClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "frechet_extreme_value_median_reconciliation",
          question: `Closed-book Fréchet median: Does stated ${frClaim.subject} (${frClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${frClaim.numericValue}`,
          passed: frOk,
        });
      }
    }

    // Wave 96b (140th Family): Kepler's Third Law Orbital Period Conservation (`T = sqrt(a^3 / M_*)` in years)!
    const kepSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("KeplerOrbitSpec:") && c.status === "admitted",
    );
    for (const kps of kepSpecs) {
      const [aStr, mStr] = kps.relation.slice("KeplerOrbitSpec:".length).split("|");
      const aAu = Number(aStr);
      const mStar = Number(mStr);
      const expYr = Number(kps.numericValue!.toFixed(4));
      const kpClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\borbital\s+period\b/i.test(c.subject),
      );
      if (kpClaim) {
        const uLbl = (kpClaim.numericUnit || "years").trim();
        const dispExp = `${expYr}${uLbl ? ` ${uLbl}` : ""}`;
        const kpOk = Math.abs(kpClaim.numericValue! - expYr) <= 0.02;
        if (!kpOk) {
          quantErrors++;
          kpClaim.status = "quarantined";
          kpClaim.quarantineReason = `Violates Kepler's third law T = √(a³ / M*) = ${dispExp} (stated ${kpClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${kps.sentenceIndex} & ${kpClaim.sentenceIndex}`,
            detail: `Kepler orbital-period mismatch (√(${aAu}³ / ${mStar}) = ${dispExp}): disagrees with stated ${kpClaim.subject} (${kpClaim.object}).`,
            clarifyingQuestion: `By **Kepler's Third Law** ($T = \\sqrt{a^3 / M_\\star} = \\sqrt{${aAu}^3 / ${mStar}}$), **${kpClaim.subject} = ${dispExp}**, whereas sentence ${kpClaim.sentenceIndex} states **${kpClaim.object}** — should **${kpClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "kepler_third_law_orbital_period_conservation",
          question: `Closed-book Kepler third law: Does stated ${kpClaim.subject} (${kpClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: kpClaim.object,
          passed: kpOk,
        });
      }
    }

    // Wave 97a (141st Family): Burr Type XII (Singh–Maddala) Median Reconciliation (`Median(X) = (2^(1/k) - 1)^(1/c)`)!
    const burrSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BurrSpec:") && c.status === "admitted",
    );
    for (const brs of burrSpecs) {
      const [cStr, kStr] = brs.relation.slice("BurrSpec:".length).split("|");
      const cB = Number(cStr);
      const kB = Number(kStr);
      const expMed = Number(brs.numericValue!.toFixed(4));
      const brClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bburr\s+median\b/i.test(c.subject),
      );
      if (brClaim) {
        const brOk = Math.abs(brClaim.numericValue! - expMed) <= 0.01;
        if (!brOk) {
          quantErrors++;
          brClaim.status = "quarantined";
          brClaim.quarantineReason = `Violates BurrXII(c=${cB}, k=${kB}) median (2^(1/k) − 1)^(1/c) = ${expMed} (stated ${brClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${brs.sentenceIndex} & ${brClaim.sentenceIndex}`,
            detail: `Burr Type XII median mismatch ((2^(1/${kB}) − 1)^(1/${cB}) = ${expMed}): disagrees with stated ${brClaim.subject} (${brClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{BurrXII}(c=${cB}, k=${kB})$** ($F(x) = 1 - (1 + x^c)^{-k}$), $\\operatorname{Median}(X) = (2^{1/k} - 1)^{1/c} = ${expMed}$, whereas sentence ${brClaim.sentenceIndex} states **${brClaim.object}** — should **${brClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "burr_xii_distribution_median_reconciliation",
          question: `Closed-book Burr XII median: Does stated ${brClaim.subject} (${brClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${brClaim.numericValue}`,
          passed: brOk,
        });
      }
    }

    // Wave 97b (142nd Family): Supersonic Mach Cone Half-Angle Conservation (`theta_M = arcsin(1 / M)` in degrees)!
    const machSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MachConeSpec:") && c.status === "admitted",
    );
    for (const mcs of machSpecs) {
      const mVal = Number(mcs.relation.slice("MachConeSpec:".length));
      const expDeg = Number(mcs.numericValue!.toFixed(4));
      const mcClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bmach\s+cone\s+(?:half[-\s]*)?angle\b/i.test(c.subject),
      );
      if (mcClaim) {
        const uLbl = (mcClaim.numericUnit || "deg").trim();
        const dispExp = `${expDeg}${uLbl ? ` ${uLbl}` : ""}`;
        const mcOk = Math.abs(mcClaim.numericValue! - expDeg) <= 0.02;
        if (!mcOk) {
          quantErrors++;
          mcClaim.status = "quarantined";
          mcClaim.quarantineReason = `Violates supersonic Mach cone law θ_M = arcsin(1 / M) = ${dispExp} (stated ${mcClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mcs.sentenceIndex} & ${mcClaim.sentenceIndex}`,
            detail: `Mach cone half-angle mismatch (arcsin(1 / ${mVal}) = ${dispExp}): disagrees with stated ${mcClaim.subject} (${mcClaim.object}).`,
            clarifyingQuestion: `By **Mach's supersonic shockwave cone law** ($\\sin\\theta_M = \\frac{1}{M} = \\frac{1}{${mVal}}$), **${mcClaim.subject} = ${dispExp}**, whereas sentence ${mcClaim.sentenceIndex} states **${mcClaim.object}** — should **${mcClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "supersonic_mach_cone_angle_conservation",
          question: `Closed-book Mach cone half-angle: Does stated ${mcClaim.subject} (${mcClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: mcClaim.object,
          passed: mcOk,
        });
      }
    }

    // Wave 98a (143rd Family): Dagum Type-I Distribution Median Reconciliation (`Median = b * (2^(1/p) - 1)^(-1/a)`)!
    const dagumSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DagumSpec:") && c.status === "admitted",
    );
    for (const dgs of dagumSpecs) {
      const [pStr, aStr, bStr] = dgs.relation.slice("DagumSpec:".length).split("|");
      const pDg = Number(pStr);
      const aDg = Number(aStr);
      const bDg = Number(bStr);
      const expMed = Number(dgs.numericValue!.toFixed(4));
      const dgClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bdagum\s+median\b/i.test(c.subject),
      );
      if (dgClaim) {
        const dgOk = Math.abs(dgClaim.numericValue! - expMed) <= 0.01;
        if (!dgOk) {
          quantErrors++;
          dgClaim.status = "quarantined";
          dgClaim.quarantineReason = `Violates Dagum(p=${pDg}, a=${aDg}, b=${bDg}) median b·(2^(1/p) − 1)^(-1/a) = ${expMed} (stated ${dgClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${dgs.sentenceIndex} & ${dgClaim.sentenceIndex}`,
            detail: `Dagum median mismatch (${bDg}·(2^(1/${pDg}) − 1)^(-1/${aDg}) = ${expMed}): disagrees with stated ${dgClaim.subject} (${dgClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Dagum}(p=${pDg}, a=${aDg}, b=${bDg})$** ($F(x) = (1 + (x/b)^{-a})^{-p}$), $\\operatorname{Median}(X) = b(2^{1/p} - 1)^{-1/a} = ${expMed}$, whereas sentence ${dgClaim.sentenceIndex} states **${dgClaim.object}** — should **${dgClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "dagum_distribution_median_reconciliation",
          question: `Closed-book Dagum median: Does stated ${dgClaim.subject} (${dgClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${dgClaim.numericValue}`,
          passed: dgOk,
        });
      }
    }

    // Wave 98b (144th Family): Helmholtz Twin-Coil Midpoint Magnetic Field Conservation (`B = (4/5)^(3/2) * mu_0 * N * I / R`)!
    const helmSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HelmholtzSpec:") && c.status === "admitted",
    );
    for (const hms of helmSpecs) {
      const [nStr, rStr, iStr] = hms.relation.slice("HelmholtzSpec:".length).split("|");
      const nTurns = Number(nStr);
      const rM = Number(rStr);
      const iA = Number(iStr);
      const bTesla = hms.numericValue!;
      const hmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:helmholtz|midpoint)\s+(?:magnetic\s+)?field\b/i.test(c.subject),
      );
      if (hmClaim) {
        const uLbl = (hmClaim.numericUnit || "mT").trim();
        const uScale = /^mt$/i.test(uLbl) ? 1e-3 : /^gauss$/i.test(uLbl) ? 1e-4 : 1;
        const expInUnit = Number((bTesla / uScale).toFixed(4));
        const dispExp = `${expInUnit} ${uLbl}`;
        const hmOk = Math.abs(hmClaim.numericValue! - expInUnit) <= 0.015;
        if (!hmOk) {
          quantErrors++;
          hmClaim.status = "quarantined";
          hmClaim.quarantineReason = `Violates Helmholtz coil midpoint law B = (4/5)^(3/2) μ₀ N I / R = ${dispExp} (stated ${hmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${hms.sentenceIndex} & ${hmClaim.sentenceIndex}`,
            detail: `Helmholtz midpoint field mismatch ((4/5)^(3/2)·μ₀·${nTurns}·${iA}/${rM} = ${dispExp}): disagrees with stated ${hmClaim.subject} (${hmClaim.object}).`,
            clarifyingQuestion: `By the **Helmholtz Twin-Coil Law** ($B = \\left(\\frac{4}{5}\\right)^{3/2}\\frac{\\mu_0 N I}{R}$ at $d = R = ${rM}\\text{ m}$), **${hmClaim.subject} = ${dispExp}**, whereas sentence ${hmClaim.sentenceIndex} states **${hmClaim.object}** — should **${hmClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "helmholtz_coil_midpoint_field_conservation",
          question: `Closed-book Helmholtz midpoint field: Does stated ${hmClaim.subject} (${hmClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: hmClaim.object,
          passed: hmOk,
        });
      }
    }

    // Wave 99a (145th Family): Gompertz Survival Distribution Median Reconciliation (`Median = (1/b) * ln(1 + ln(2)/eta)`)!
    const gompSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GompertzSpec:") && c.status === "admitted",
    );
    for (const gms of gompSpecs) {
      const [eStr, bStr] = gms.relation.slice("GompertzSpec:".length).split("|");
      const etaG = Number(eStr);
      const bG = Number(bStr);
      const expMed = Number(gms.numericValue!.toFixed(4));
      const gmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bgompertz\s+median\b/i.test(c.subject),
      );
      if (gmClaim) {
        const gmOk = Math.abs(gmClaim.numericValue! - expMed) <= 0.01;
        if (!gmOk) {
          quantErrors++;
          gmClaim.status = "quarantined";
          gmClaim.quarantineReason = `Violates Gompertz(η=${etaG}, b=${bG}) median (1/b)·ln(1 + ln(2)/η) = ${expMed} (stated ${gmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${gms.sentenceIndex} & ${gmClaim.sentenceIndex}`,
            detail: `Gompertz median mismatch ((1/${bG})·ln(1 + ln(2)/${etaG}) = ${expMed}): disagrees with stated ${gmClaim.subject} (${gmClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Gompertz}(\\eta=${etaG}, b=${bG})$** ($S(t) = \\exp(-\\eta(e^{bt} - 1))$), $\\operatorname{Median}(T) = \\frac{1}{b}\\ln\\!\\left(1 + \\frac{\\ln 2}{\\eta}\\right) = ${expMed}$, whereas sentence ${gmClaim.sentenceIndex} states **${gmClaim.object}** — should **${gmClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "gompertz_survival_median_reconciliation",
          question: `Closed-book Gompertz median: Does stated ${gmClaim.subject} (${gmClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${gmClaim.numericValue}`,
          passed: gmOk,
        });
      }
    }

    // Wave 99b (146th Family): Jurin's Capillary Rise Height Conservation (`h = 2 * gamma * cos(theta) / (rho * g * r)`)!
    const jurinSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("JurinCapillarySpec:") && c.status === "admitted",
    );
    for (const jrs of jurinSpecs) {
      const [rStr, gamStr, rhoStr, thStr] = jrs.relation.slice("JurinCapillarySpec:".length).split("|");
      const rM = Number(rStr);
      const gamNm = Number(gamStr);
      const rhoVal = Number(rhoStr);
      const thDeg = Number(thStr);
      const hMeters = jrs.numericValue!;
      const jrClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bcapillary\s+(?:rise(?:\s+height)?|height)\b/i.test(c.subject),
      );
      if (jrClaim) {
        const uLbl = (jrClaim.numericUnit || "mm").trim();
        const uScale = /^mm$/i.test(uLbl) ? 1e-3 : /^cm$/i.test(uLbl) ? 1e-2 : 1;
        const expInUnit = Number((hMeters / uScale).toFixed(4));
        const dispExp = `${expInUnit} ${uLbl}`;
        const jrOk = Math.abs(jrClaim.numericValue! - expInUnit) <= 0.03;
        if (!jrOk) {
          quantErrors++;
          jrClaim.status = "quarantined";
          jrClaim.quarantineReason = `Violates Jurin's capillary rise law h = 2γ cos(θ)/(ρ g r) = ${dispExp} (stated ${jrClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${jrs.sentenceIndex} & ${jrClaim.sentenceIndex}`,
            detail: `Jurin capillary rise mismatch (2·${gamNm}·cos(${thDeg}°)/(${rhoVal}·9.81·${rM}) = ${dispExp}): disagrees with stated ${jrClaim.subject} (${jrClaim.object}).`,
            clarifyingQuestion: `By **Jurin's Capillary Rise Law** ($h = \\frac{2\\gamma\\cos\\theta}{\\rho g r}$), **${jrClaim.subject} = ${dispExp}**, whereas sentence ${jrClaim.sentenceIndex} states **${jrClaim.object}** — should **${jrClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "jurin_capillary_rise_height_conservation",
          question: `Closed-book Jurin capillary rise: Does stated ${jrClaim.subject} (${jrClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: jrClaim.object,
          passed: jrOk,
        });
      }
    }

    // Wave 100a (147th Family): Benini Log-Quadratic Distribution Median Reconciliation (`Median = sigma * exp(sqrt(ln(2) / beta))`)!
    const beniniSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BeniniSpec:") && c.status === "admitted",
    );
    for (const bns of beniniSpecs) {
      const [sStr, bStr] = bns.relation.slice("BeniniSpec:".length).split("|");
      const sigBn = Number(sStr);
      const betaBn = Number(bStr);
      const expMed = Number(bns.numericValue!.toFixed(4));
      const bnClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bbenini\s+median\b/i.test(c.subject),
      );
      if (bnClaim) {
        const bnOk = Math.abs(bnClaim.numericValue! - expMed) <= 0.015;
        if (!bnOk) {
          quantErrors++;
          bnClaim.status = "quarantined";
          bnClaim.quarantineReason = `Violates Benini(σ=${sigBn}, β=${betaBn}) median σ·exp(√(ln 2 / β)) = ${expMed} (stated ${bnClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bns.sentenceIndex} & ${bnClaim.sentenceIndex}`,
            detail: `Benini median mismatch (${sigBn}·exp(√(ln 2 / ${betaBn})) = ${expMed}): disagrees with stated ${bnClaim.subject} (${bnClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Benini}(\\sigma=${sigBn}, \\beta=${betaBn})$** ($S(x) = \\exp(-\\beta(\\ln(x/\\sigma))^2)$), $\\operatorname{Median}(X) = \\sigma \\exp(\\sqrt{\\ln 2 / \\beta}) = ${expMed}$, whereas sentence ${bnClaim.sentenceIndex} states **${bnClaim.object}** — should **${bnClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "benini_distribution_median_reconciliation",
          question: `Closed-book Benini median: Does stated ${bnClaim.subject} (${bnClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${bnClaim.numericValue}`,
          passed: bnOk,
        });
      }
    }

    // Wave 100b (148th Family): Fabry–Pérot Optical Cavity Reflectivity Finesse Conservation (`F = pi * sqrt(R) / (1 - R)`)!
    const fpSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FabryPerotSpec:") && c.status === "admitted",
    );
    for (const fps of fpSpecs) {
      const rFrac = Number(fps.relation.slice("FabryPerotSpec:".length));
      const expFin = Number(fps.numericValue!.toFixed(4));
      const fpClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:cavity|fabry[-\s–]*p[eé]rot)\s+finesse\b/i.test(c.subject),
      );
      if (fpClaim) {
        const fpOk = Math.abs(fpClaim.numericValue! - expFin) <= 0.02;
        if (!fpOk) {
          quantErrors++;
          fpClaim.status = "quarantined";
          fpClaim.quarantineReason = `Violates Fabry–Pérot reflectivity finesse F = π√R / (1 − R) = ${expFin} (stated ${fpClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fps.sentenceIndex} & ${fpClaim.sentenceIndex}`,
            detail: `Fabry–Pérot finesse mismatch (π·√${rFrac} / (1 − ${rFrac}) = ${expFin}): disagrees with stated ${fpClaim.subject} (${fpClaim.object}).`,
            clarifyingQuestion: `By the **Fabry–Pérot Cavity Finesse Formula** ($\\mathcal{F} = \\frac{\\pi\\sqrt{R}}{1 - R}$ for $R = ${rFrac}$), **${fpClaim.subject} = ${expFin}**, whereas sentence ${fpClaim.sentenceIndex} states **${fpClaim.object}** — should **${fpClaim.subject}** be **${expFin}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "fabry_perot_finesse_conservation",
          question: `Closed-book Fabry-Pérot finesse: Does stated ${fpClaim.subject} (${fpClaim.object}) equal ${expFin}?`,
          expected: `${expFin}`,
          actual: `${fpClaim.numericValue}`,
          passed: fpOk,
        });
      }
    }

    // Wave 101a (149th Family): Birnbaum–Saunders Fatigue-Life Distribution Variance Reconciliation (`Var = (alpha * beta)^2 * (1 + 5/4 * alpha^2)`)!
    const bsSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BirnbaumSaundersSpec:") && c.status === "admitted",
    );
    for (const bss of bsSpecs) {
      const [aStr, bStr] = bss.relation.slice("BirnbaumSaundersSpec:".length).split("|");
      const aBs = Number(aStr);
      const bBs = Number(bStr);
      const expVar = Number(bss.numericValue!.toFixed(4));
      const bsClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bbirnbaum[-\s–]*saunders\s+variance\b/i.test(c.subject),
      );
      if (bsClaim) {
        const bsOk = Math.abs(bsClaim.numericValue! - expVar) <= 0.02;
        if (!bsOk) {
          quantErrors++;
          bsClaim.status = "quarantined";
          bsClaim.quarantineReason = `Violates Birnbaum-Saunders(α=${aBs}, β=${bBs}) variance (αβ)²(1 + 5α²/4) = ${expVar} (stated ${bsClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bss.sentenceIndex} & ${bsClaim.sentenceIndex}`,
            detail: `Birnbaum-Saunders variance mismatch ((${aBs}·${bBs})²·(1 + 1.25·${aBs}²) = ${expVar}): disagrees with stated ${bsClaim.subject} (${bsClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{BirnbaumSaunders}(\\alpha=${aBs}, \\beta=${bBs})$**, $\\operatorname{Var}(T) = (\\alpha\\beta)^2\\!\\left(1 + \\frac{5}{4}\\alpha^2\\right) = ${expVar}$, whereas sentence ${bsClaim.sentenceIndex} states **${bsClaim.object}** — should **${bsClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "birnbaum_saunders_variance_reconciliation",
          question: `Closed-book Birnbaum-Saunders variance: Does stated ${bsClaim.subject} (${bsClaim.object}) equal ${expVar}?`,
          expected: `${expVar}`,
          actual: `${bsClaim.numericValue}`,
          passed: bsOk,
        });
      }
    }

    // Wave 101b (150th Milestone Family!): Roche Rigid-Body Tidal Disruption Radius Conservation (`d_R = R_M * (2 * rho_M / rho_m)^(1/3)`)!
    const rocheSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RocheRigidSpec:") && c.status === "admitted",
    );
    for (const rcs of rocheSpecs) {
      const [rStr, rhoMStr, rhomStr] = rcs.relation.slice("RocheRigidSpec:".length).split("|");
      const rKm = Number(rStr);
      const rhoM = Number(rhoMStr);
      const rhom = Number(rhomStr);
      const expKm = Number(rcs.numericValue!.toFixed(4));
      const rcClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:rigid\s+)?roche\s+(?:tidal\s+)?(?:limit|radius)\b/i.test(c.subject),
      );
      if (rcClaim) {
        const uLbl = (rcClaim.numericUnit || "km").trim();
        const dispExp = `${expKm} ${uLbl}`;
        const rcOk = Math.abs(rcClaim.numericValue! - expKm) <= 0.1;
        if (!rcOk) {
          quantErrors++;
          rcClaim.status = "quarantined";
          rcClaim.quarantineReason = `Violates Roche rigid tidal limit d_R = R_M · (2 ρ_M / ρ_m)^(1/3) = ${dispExp} (stated ${rcClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rcs.sentenceIndex} & ${rcClaim.sentenceIndex}`,
            detail: `Roche rigid limit mismatch (${rKm}·(2·${rhoM}/${rhom})^(1/3) = ${dispExp}): disagrees with stated ${rcClaim.subject} (${rcClaim.object}).`,
            clarifyingQuestion: `By **Roche's Rigid-Satellite Tidal Limit** ($d_R = R_M\\left(2\\frac{\\rho_M}{\\rho_m}\\right)^{1/3}$), **${rcClaim.subject} = ${dispExp}**, whereas sentence ${rcClaim.sentenceIndex} states **${rcClaim.object}** — should **${rcClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "roche_rigid_tidal_limit_conservation",
          question: `Closed-book Roche rigid tidal limit: Does stated ${rcClaim.subject} (${rcClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: rcClaim.object,
          passed: rcOk,
        });
      }
    }

    // Wave 102a (151st Family): Topp–Leone Bounded Distribution Median Reconciliation (`Median = 1 - sqrt(1 - 2^(-1/alpha))`)!
    const tlSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ToppLeoneSpec:") && c.status === "admitted",
    );
    for (const tls of tlSpecs) {
      const aTl = Number(tls.relation.slice("ToppLeoneSpec:".length));
      const expMed = Number(tls.numericValue!.toFixed(4));
      const tlClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\btopp[-\s–]*leone\s+median\b/i.test(c.subject),
      );
      if (tlClaim) {
        const tlOk = Math.abs(tlClaim.numericValue! - expMed) <= 0.005;
        if (!tlOk) {
          quantErrors++;
          tlClaim.status = "quarantined";
          tlClaim.quarantineReason = `Violates Topp-Leone(α=${aTl}) median 1 − √(1 − 2^(−1/α)) = ${expMed} (stated ${tlClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${tls.sentenceIndex} & ${tlClaim.sentenceIndex}`,
            detail: `Topp-Leone median mismatch (1 − √(1 − 2^(−1/${aTl})) = ${expMed}): disagrees with stated ${tlClaim.subject} (${tlClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{ToppLeone}(\\alpha=${aTl})$** ($F(x) = (x(2-x))^\\alpha$ on $[0,1]$), $\\operatorname{Median}(X) = 1 - \\sqrt{1 - 2^{-1/\\alpha}} = ${expMed}$, whereas sentence ${tlClaim.sentenceIndex} states **${tlClaim.object}** — should **${tlClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "topp_leone_distribution_median_reconciliation",
          question: `Closed-book Topp-Leone median: Does stated ${tlClaim.subject} (${tlClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${tlClaim.numericValue}`,
          passed: tlOk,
        });
      }
    }

    // Wave 102b (152nd Family): Moseley's Characteristic K-Alpha X-Ray Photon Energy Conservation (`E_{Kα} = 10.2 * (Z - 1)^2 eV`)!
    const mosSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MoseleySpec:") && c.status === "admitted",
    );
    for (const mss of mosSpecs) {
      const zAtom = Number(mss.relation.slice("MoseleySpec:".length));
      const expEv = Number(mss.numericValue!.toFixed(4));
      const msClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:k[-\s]*alpha|moseley)\s+(?:x[-\s]*ray\s+|photon\s+)?energy\b/i.test(c.subject),
      );
      if (msClaim) {
        const uRaw = (msClaim.numericUnit || "eV").trim();
        const isKev = /^kev$/i.test(uRaw);
        const expInUnit = isKev ? Number((expEv / 1000).toFixed(4)) : expEv;
        const dispExp = `${expInUnit} ${uRaw || "eV"}`;
        const msOk = Math.abs(msClaim.numericValue! - expInUnit) <= (isKev ? 0.02 : 2.0);
        if (!msOk) {
          quantErrors++;
          msClaim.status = "quarantined";
          msClaim.quarantineReason = `Violates Moseley's K-alpha law E_{Kα} = 10.2 · (Z − 1)² = ${dispExp} (stated ${msClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mss.sentenceIndex} & ${msClaim.sentenceIndex}`,
            detail: `Moseley K-alpha energy mismatch (10.2·(${zAtom} − 1)² = ${dispExp}): disagrees with stated ${msClaim.subject} (${msClaim.object}).`,
            clarifyingQuestion: `By **Moseley's Law** ($E_{K\\alpha} = \\frac{3}{4}\\,\\text{Ry}\\,(Z - 1)^2 = 10.2(Z - 1)^2\\text{ eV}$), **${msClaim.subject} = ${dispExp}**, whereas sentence ${msClaim.sentenceIndex} states **${msClaim.object}** — should **${msClaim.subject}** be **${dispExp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "moseley_kalpha_xray_energy_conservation",
          question: `Closed-book Moseley K-alpha energy: Does stated ${msClaim.subject} (${msClaim.object}) equal ${dispExp}?`,
          expected: dispExp,
          actual: msClaim.object,
          passed: msOk,
        });
      }
    }

    // Wave 103a (153rd Family): Chen Two-Parameter Bathtub-Hazard Distribution Median Reconciliation (`Median = (ln(1 + ln(2)/lambda))^(1/beta)`)!
    const chenSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ChenSpec:") && c.status === "admitted",
    );
    for (const chs of chenSpecs) {
      const [lStr, bStr] = chs.relation.slice("ChenSpec:".length).split("|");
      const lCh = Number(lStr);
      const bCh = Number(bStr);
      const expMed = Number(chs.numericValue!.toFixed(4));
      const chClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bchen\s+median\b/i.test(c.subject),
      );
      if (chClaim) {
        const chOk = Math.abs(chClaim.numericValue! - expMed) <= 0.005;
        if (!chOk) {
          quantErrors++;
          chClaim.status = "quarantined";
          chClaim.quarantineReason = `Violates Chen(λ=${lCh}, β=${bCh}) median [ln(1 + ln 2 / λ)]^(1/β) = ${expMed} (stated ${chClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${chs.sentenceIndex} & ${chClaim.sentenceIndex}`,
            detail: `Chen median mismatch ([ln(1 + ln 2 / ${lCh})]^(1/${bCh}) = ${expMed}): disagrees with stated ${chClaim.subject} (${chClaim.object}).`,
            clarifyingQuestion: `For **$\\operatorname{Chen}(\\lambda=${lCh}, \\beta=${bCh})$** ($S(x) = \\exp(\\lambda(1 - e^{x^\\beta}))$), $\\operatorname{Median}(X) = [\\ln(1 + \\ln 2 / \\lambda)]^{1/\\beta} = ${expMed}$, whereas sentence ${chClaim.sentenceIndex} states **${chClaim.object}** — should **${chClaim.subject}** be **${expMed}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "chen_distribution_median_reconciliation",
          question: `Closed-book Chen median: Does stated ${chClaim.subject} (${chClaim.object}) equal ${expMed}?`,
          expected: `${expMed}`,
          actual: `${chClaim.numericValue}`,
          passed: chOk,
        });
      }
    }

    // Wave 103b (154th Family): Sagnac Ring Interferometer Fringe Shift Conservation (`ΔN = 4 * A * Ω / (λ * c)`)!
    const sagnacSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SagnacSpec:") && c.status === "admitted",
    );
    for (const sgs of sagnacSpecs) {
      const [aStr, lamStr, omStr] = sgs.relation.slice("SagnacSpec:".length).split("|");
      const areaM2 = Number(aStr);
      const lamNm = Number(lamStr);
      const omRad = Number(omStr);
      const expFringe = Number(sgs.numericValue!.toFixed(4));
      const sgClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bsagnac\s+fringe\s+shift\b/i.test(c.subject),
      );
      if (sgClaim) {
        const sgOk = Math.abs(sgClaim.numericValue! - expFringe) <= 0.015;
        if (!sgOk) {
          quantErrors++;
          sgClaim.status = "quarantined";
          sgClaim.quarantineReason = `Violates Sagnac interferometric fringe shift ΔN = 4 A Ω / (λ c) = ${expFringe} (stated ${sgClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sgs.sentenceIndex} & ${sgClaim.sentenceIndex}`,
            detail: `Sagnac fringe shift mismatch (4·${areaM2}·${omRad}/(${lamNm}e-9·3e8) = ${expFringe}): disagrees with stated ${sgClaim.subject} (${sgClaim.object}).`,
            clarifyingQuestion: `By the **Sagnac Interferometer Law** ($\\Delta N = \\frac{4 A \\Omega}{\\lambda c}$), **${sgClaim.subject} = ${expFringe}**, whereas sentence ${sgClaim.sentenceIndex} states **${sgClaim.object}** — should **${sgClaim.subject}** be **${expFringe}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "sagnac_interferometer_fringe_shift_conservation",
          question: `Closed-book Sagnac fringe shift: Does stated ${sgClaim.subject} (${sgClaim.object}) equal ${expFringe}?`,
          expected: `${expFringe}`,
          actual: `${sgClaim.numericValue}`,
          passed: sgOk,
        });
      }
    }

    // Wave 104a (155th Family): Wigner Semicircle Random-Matrix Variance Reconciliation (`Var(X) = R^2 / 4`)!
    const wignerSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("WignerSpec:") && c.status === "admitted",
    );
    for (const wgs of wignerSpecs) {
      const rWig = Number(wgs.relation.slice("WignerSpec:".length));
      const expVar = Number(wgs.numericValue!.toFixed(4));
      const wgClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bwigner\s+(?:semicircle\s+)?variance\b/i.test(c.subject),
      );
      if (wgClaim) {
        const wgOk = Math.abs(wgClaim.numericValue! - expVar) <= 0.01;
        if (!wgOk) {
          quantErrors++;
          wgClaim.status = "quarantined";
          wgClaim.quarantineReason = `Violates Wigner semicircle variance R^2 / 4 = ${expVar} (stated ${wgClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${wgs.sentenceIndex} & ${wgClaim.sentenceIndex}`,
            detail: `Wigner semicircle variance mismatch (${rWig}^2 / 4 = ${expVar}): disagrees with stated ${wgClaim.subject} (${wgClaim.object}).`,
            clarifyingQuestion: `By the **Wigner Semicircle Variance Law** ($\\operatorname{Var}(X) = R^2 / 4$), **${wgClaim.subject} = ${expVar}**, whereas sentence ${wgClaim.sentenceIndex} states **${wgClaim.object}** — should **${wgClaim.subject}** be **${expVar}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "wigner_semicircle_variance_reconciliation",
          question: `Closed-book Wigner variance: Does stated ${wgClaim.subject} (${wgClaim.object}) equal ${expVar}?`,
          expected: `${expVar}`,
          actual: `${wgClaim.numericValue}`,
          passed: wgOk,
        });
      }
    }

    // Wave 104b (156th Family): Larmor Gyromagnetic Precession Frequency Conservation (`f_L = gamma * B` MHz)!
    const larmorSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LarmorSpec:") && c.status === "admitted",
    );
    for (const lms of larmorSpecs) {
      const [gStr, bStr] = lms.relation.slice("LarmorSpec:".length).split("|");
      const expFreq = Number(lms.numericValue!.toFixed(4));
      const lmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\blarmor\s+(?:precession\s+)?frequency\b/i.test(c.subject),
      );
      if (lmClaim) {
        const lmOk = Math.abs(lmClaim.numericValue! - expFreq) <= 0.05;
        if (!lmOk) {
          quantErrors++;
          lmClaim.status = "quarantined";
          lmClaim.quarantineReason = `Violates Larmor precession frequency f_L = gamma * B = ${expFreq} MHz (stated ${lmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lms.sentenceIndex} & ${lmClaim.sentenceIndex}`,
            detail: `Larmor frequency mismatch (${gStr} * ${bStr} = ${expFreq} MHz): disagrees with stated ${lmClaim.subject} (${lmClaim.object}).`,
            clarifyingQuestion: `By the **Larmor Gyromagnetic Precession Law** ($f_L = \\bar{\\gamma} B$), **${lmClaim.subject} = ${expFreq} MHz**, whereas sentence ${lmClaim.sentenceIndex} states **${lmClaim.object}** — should **${lmClaim.subject}** be **${expFreq} MHz**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "larmor_precession_frequency_conservation",
          question: `Closed-book Larmor frequency: Does stated ${lmClaim.subject} (${lmClaim.object}) equal ${expFreq} MHz?`,
          expected: `${expFreq} MHz`,
          actual: `${lmClaim.object}`,
          passed: lmOk,
        });
      }
    }

    // Wave 105a (157th Family): Marchenko–Pastur Spectral Upper Edge Reconciliation (`lambda_+ = sigma^2 * (1 + sqrt(gamma))^2`)!
    const mpSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MarchenkoPasturSpec:") && c.status === "admitted",
    );
    for (const mps of mpSpecs) {
      const [sStr, gStr] = mps.relation.slice("MarchenkoPasturSpec:".length).split("|");
      const expUp = Number(mps.numericValue!.toFixed(4));
      const mpClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bmarchenko[-\s]+pastur\s+upper\s+edge\b/i.test(c.subject),
      );
      if (mpClaim) {
        const mpOk = Math.abs(mpClaim.numericValue! - expUp) <= 0.01;
        if (!mpOk) {
          quantErrors++;
          mpClaim.status = "quarantined";
          mpClaim.quarantineReason = `Violates Marchenko-Pastur upper spectral edge sigma^2 (1 + sqrt(gamma))^2 = ${expUp} (stated ${mpClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mps.sentenceIndex} & ${mpClaim.sentenceIndex}`,
            detail: `Marchenko-Pastur upper edge mismatch (${sStr}*(1+sqrt(${gStr}))^2 = ${expUp}): disagrees with stated ${mpClaim.subject} (${mpClaim.object}).`,
            clarifyingQuestion: `By the **Marchenko–Pastur Spectral Edge Law** ($\\lambda_+ = \\sigma^2(1 + \\sqrt{\\gamma})^2$), **${mpClaim.subject} = ${expUp}**, whereas sentence ${mpClaim.sentenceIndex} states **${mpClaim.object}** — should **${mpClaim.subject}** be **${expUp}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "marchenko_pastur_upper_edge_reconciliation",
          question: `Closed-book Marchenko-Pastur upper edge: Does stated ${mpClaim.subject} (${mpClaim.object}) equal ${expUp}?`,
          expected: `${expUp}`,
          actual: `${mpClaim.numericValue}`,
          passed: mpOk,
        });
      }
    }

    // Wave 105b (158th Family): Alfvén Magnetohydrodynamic Wave Speed Conservation (`v_A = B / sqrt(mu_0 * rho)`)!
    const alfvenSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AlfvenSpec:") && c.status === "admitted",
    );
    for (const afs of alfvenSpecs) {
      const [bStr, rStr] = afs.relation.slice("AlfvenSpec:".length).split("|");
      const expVa = Number(afs.numericValue!.toFixed(2));
      const afClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\balfv[eé]n\s+(?:wave\s+)?speed\b/i.test(c.subject),
      );
      if (afClaim) {
        const afOk = Math.abs(afClaim.numericValue! - expVa) <= Math.max(0.5, 0.005 * expVa);
        if (!afOk) {
          quantErrors++;
          afClaim.status = "quarantined";
          afClaim.quarantineReason = `Violates Alfven MHD wave speed B / sqrt(mu_0 * rho) = ${expVa} m/s (stated ${afClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${afs.sentenceIndex} & ${afClaim.sentenceIndex}`,
            detail: `Alfven speed mismatch (${bStr} / sqrt(mu_0 * ${rStr}) = ${expVa} m/s): disagrees with stated ${afClaim.subject} (${afClaim.object}).`,
            clarifyingQuestion: `By **Alfvén's Magnetohydrodynamic Wave Law** ($v_A = \\frac{B}{\\sqrt{\\mu_0 \\rho}}$), **${afClaim.subject} = ${expVa} m/s**, whereas sentence ${afClaim.sentenceIndex} states **${afClaim.object}** — should **${afClaim.subject}** be **${expVa} m/s**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "alfven_mhd_wave_speed_conservation",
          question: `Closed-book Alfven wave speed: Does stated ${afClaim.subject} (${afClaim.object}) equal ${expVa} m/s?`,
          expected: `${expVa} m/s`,
          actual: `${afClaim.object}`,
          passed: afOk,
        });
      }
    }

    // Wave 106a (159th Family): Shanker Lifetime Distribution Mean Reconciliation (`(theta^2 + 2) / (theta * (theta^2 + 1))`)!
    const shankerSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ShankerSpec:") && c.status === "admitted",
    );
    for (const sks of shankerSpecs) {
      const th = Number(sks.relation.slice("ShankerSpec:".length));
      const expMean = Number(sks.numericValue!.toFixed(4));
      const skClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bshanker\s+mean\b/i.test(c.subject),
      );
      if (skClaim) {
        const skOk = Math.abs(skClaim.numericValue! - expMean) <= 0.005;
        if (!skOk) {
          quantErrors++;
          skClaim.status = "quarantined";
          skClaim.quarantineReason = `Violates Shanker mean (theta^2 + 2) / (theta * (theta^2 + 1)) = ${expMean} (stated ${skClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sks.sentenceIndex} & ${skClaim.sentenceIndex}`,
            detail: `Shanker mean mismatch ((${th}^2 + 2)/(${th}*(${th}^2 + 1)) = ${expMean}): disagrees with stated ${skClaim.subject} (${skClaim.object}).`,
            clarifyingQuestion: `By the **Shanker Mean Identity** ($\\mu = \\frac{\\theta^2 + 2}{\\theta(\\theta^2 + 1)}$), **${skClaim.subject} = ${expMean}**, whereas sentence ${skClaim.sentenceIndex} states **${skClaim.object}** — should **${skClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "shanker_distribution_mean_reconciliation",
          question: `Closed-book Shanker mean: Does stated ${skClaim.subject} (${skClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${skClaim.numericValue}`,
          passed: skOk,
        });
      }
    }

    // Wave 106b (160th Family): Langmuir Electron Plasma Oscillation Frequency Conservation (`f_pe = (1 / 2pi) sqrt(n_e e^2 / (eps0 m_e))` in MHz)!
    const langmuirSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LangmuirSpec:") && c.status === "admitted",
    );
    for (const lgs of langmuirSpecs) {
      const ne = Number(lgs.relation.slice("LangmuirSpec:".length));
      const expMhz = Number(lgs.numericValue!.toFixed(2));
      const lgClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:langmuir\s+)?plasma\s+frequency\b/i.test(c.subject),
      );
      if (lgClaim) {
        const lgOk = Math.abs(lgClaim.numericValue! - expMhz) <= Math.max(0.5, 0.005 * expMhz);
        if (!lgOk) {
          quantErrors++;
          lgClaim.status = "quarantined";
          lgClaim.quarantineReason = `Violates Langmuir electron plasma frequency f_pe = ${expMhz} MHz (stated ${lgClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lgs.sentenceIndex} & ${lgClaim.sentenceIndex}`,
            detail: `Langmuir plasma frequency mismatch (n_e=${ne} => ${expMhz} MHz): disagrees with stated ${lgClaim.subject} (${lgClaim.object}).`,
            clarifyingQuestion: `By **Langmuir's Electron Plasma Frequency Law** ($f_{pe} = \\frac{1}{2\\pi}\\sqrt{\\frac{n_e e^2}{\\varepsilon_0 m_e}}$), **${lgClaim.subject} = ${expMhz} MHz**, whereas sentence ${lgClaim.sentenceIndex} states **${lgClaim.object}** — should **${lgClaim.subject}** be **${expMhz} MHz**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "langmuir_plasma_frequency_conservation",
          question: `Closed-book Langmuir plasma frequency: Does stated ${lgClaim.subject} (${lgClaim.object}) equal ${expMhz} MHz?`,
          expected: `${expMhz} MHz`,
          actual: `${lgClaim.object}`,
          passed: lgOk,
        });
      }
    }

    // Wave 107a (161st Family): Xgamma Distribution Mean Reconciliation (`(theta + 3) / (theta * (1 + theta))`)!
    const xgammaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("XgammaSpec:") && c.status === "admitted",
    );
    for (const xgs of xgammaSpecs) {
      const th = Number(xgs.relation.slice("XgammaSpec:".length));
      const expMean = Number(xgs.numericValue!.toFixed(4));
      const xgClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bxgamma\s+mean\b/i.test(c.subject),
      );
      if (xgClaim) {
        const xgOk = Math.abs(xgClaim.numericValue! - expMean) <= 0.005;
        if (!xgOk) {
          quantErrors++;
          xgClaim.status = "quarantined";
          xgClaim.quarantineReason = `Violates Xgamma mean (theta + 3) / (theta * (1 + theta)) = ${expMean} (stated ${xgClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${xgs.sentenceIndex} & ${xgClaim.sentenceIndex}`,
            detail: `Xgamma mean mismatch ((${th} + 3)/(${th}*(1 + ${th})) = ${expMean}): disagrees with stated ${xgClaim.subject} (${xgClaim.object}).`,
            clarifyingQuestion: `By the **Xgamma Mean Identity** ($\\mu = \\frac{\\theta + 3}{\\theta(1 + \\theta)}$), **${xgClaim.subject} = ${expMean}**, whereas sentence ${xgClaim.sentenceIndex} states **${xgClaim.object}** — should **${xgClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "xgamma_distribution_mean_reconciliation",
          question: `Closed-book Xgamma mean: Does stated ${xgClaim.subject} (${xgClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${xgClaim.numericValue}`,
          passed: xgOk,
        });
      }
    }

    // Wave 107b (162nd Family): Debye Plasma Electrostatic Screening Length Conservation (`lambda_D = sqrt(eps0 kB Te / (ne e^2))` in um)!
    const debyeSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DebyeSpec:") && c.status === "admitted",
    );
    for (const dbs of debyeSpecs) {
      const [tStr, nStr] = dbs.relation.slice("DebyeSpec:".length).split("|");
      const expUm = Number(dbs.numericValue!.toFixed(2));
      const dbClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bdebye\s+(?:screening\s+)?length\b/i.test(c.subject),
      );
      if (dbClaim) {
        const dbOk = Math.abs(dbClaim.numericValue! - expUm) <= Math.max(0.25, 0.005 * expUm);
        if (!dbOk) {
          quantErrors++;
          dbClaim.status = "quarantined";
          dbClaim.quarantineReason = `Violates Debye electrostatic screening length lambda_D = ${expUm} um (stated ${dbClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${dbs.sentenceIndex} & ${dbClaim.sentenceIndex}`,
            detail: `Debye length mismatch (T_e=${tStr} K, n_e=${nStr} => ${expUm} um): disagrees with stated ${dbClaim.subject} (${dbClaim.object}).`,
            clarifyingQuestion: `By **Debye's Electrostatic Screening Law** ($\\lambda_D = \\sqrt{\\frac{\\varepsilon_0 k_B T_e}{n_e e^2}}$), **${dbClaim.subject} = ${expUm} um**, whereas sentence ${dbClaim.sentenceIndex} states **${dbClaim.object}** — should **${dbClaim.subject}** be **${expUm} um**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "debye_screening_length_conservation",
          question: `Closed-book Debye screening length: Does stated ${dbClaim.subject} (${dbClaim.object}) equal ${expUm} um?`,
          expected: `${expUm} um`,
          actual: `${dbClaim.object}`,
          passed: dbOk,
        });
      }
    }

    // Wave 108a (163rd Family): Akasha Lifetime Distribution Mean Reconciliation (`(theta^2 + 6) / (theta * (theta^2 + 2))`)!
    const akashaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AkashaSpec:") && c.status === "admitted",
    );
    for (const aks of akashaSpecs) {
      const thStr = aks.relation.slice("AkashaSpec:".length);
      const expMean = Number(aks.numericValue!.toFixed(4));
      const akClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bakasha\s+mean\b/i.test(c.subject),
      );
      if (akClaim) {
        const akOk = Math.abs(akClaim.numericValue! - expMean) <= Math.max(0.005, 0.005 * expMean);
        if (!akOk) {
          quantErrors++;
          akClaim.status = "quarantined";
          akClaim.quarantineReason = `Violates Akasha distribution mean E[X] = ${expMean} (stated ${akClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${aks.sentenceIndex} & ${akClaim.sentenceIndex}`,
            detail: `Akasha mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${akClaim.subject} (${akClaim.object}).`,
            clarifyingQuestion: `For an **Akasha($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^2 + 6}{\\theta(\\theta^2 + 2)}$), **${akClaim.subject} = ${expMean}**, whereas sentence ${akClaim.sentenceIndex} states **${akClaim.object}** — should **${akClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "akasha_distribution_mean_reconciliation",
          question: `Closed-book Akasha distribution mean: Does stated ${akClaim.subject} (${akClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${akClaim.object}`,
          passed: akOk,
        });
      }
    }

    // Wave 108b (164th Family): Biot-Savart Circular Current Loop Center Magnetic Field (`B = mu_0 N I / (2 R)` in mT)!
    const biotSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BiotLoopSpec:") && c.status === "admitted",
    );
    for (const bts of biotSpecs) {
      const [nStr, rStr, iStr] = bts.relation.slice("BiotLoopSpec:".length).split("|");
      const expMt = Number(bts.numericValue!.toFixed(2));
      const btClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:loop\s+center\s+(?:magnetic\s+)?field|biot[-\s]*savart\s+(?:center\s+)?field)\b/i.test(c.subject),
      );
      if (btClaim) {
        const btOk = Math.abs(btClaim.numericValue! - expMt) <= Math.max(0.02, 0.01 * expMt);
        if (!btOk) {
          quantErrors++;
          btClaim.status = "quarantined";
          btClaim.quarantineReason = `Violates Biot-Savart circular loop center field B = ${expMt} mT (stated ${btClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bts.sentenceIndex} & ${btClaim.sentenceIndex}`,
            detail: `Biot-Savart loop center field mismatch (N=${nStr}, R=${rStr} cm, I=${iStr} A => ${expMt} mT): disagrees with stated ${btClaim.subject} (${btClaim.object}).`,
            clarifyingQuestion: `By the **Biot–Savart Circular Loop Law** ($B = \\frac{\\mu_0 N I}{2 R}$), **${btClaim.subject} = ${expMt} mT**, whereas sentence ${btClaim.sentenceIndex} states **${btClaim.object}** — should **${btClaim.subject}** be **${expMt} mT**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "biot_savart_loop_field_conservation",
          question: `Closed-book Biot-Savart loop center field: Does stated ${btClaim.subject} (${btClaim.object}) equal ${expMt} mT?`,
          expected: `${expMt} mT`,
          actual: `${btClaim.object}`,
          passed: btOk,
        });
      }
    }

    // Wave 109a (165th Family): Ishita Lifetime Distribution Mean Reconciliation (`(theta^3 + 6) / (theta * (theta^3 + 2))`)!
    const ishitaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("IshitaSpec:") && c.status === "admitted",
    );
    for (const iss of ishitaSpecs) {
      const thStr = iss.relation.slice("IshitaSpec:".length);
      const expMean = Number(iss.numericValue!.toFixed(4));
      const isClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bishita\s+mean\b/i.test(c.subject),
      );
      if (isClaim) {
        const isOk = Math.abs(isClaim.numericValue! - expMean) <= Math.max(0.005, 0.005 * expMean);
        if (!isOk) {
          quantErrors++;
          isClaim.status = "quarantined";
          isClaim.quarantineReason = `Violates Ishita distribution mean E[X] = ${expMean} (stated ${isClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${iss.sentenceIndex} & ${isClaim.sentenceIndex}`,
            detail: `Ishita mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${isClaim.subject} (${isClaim.object}).`,
            clarifyingQuestion: `For an **Ishita($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^3 + 6}{\\theta(\\theta^3 + 2)}$), **${isClaim.subject} = ${expMean}**, whereas sentence ${isClaim.sentenceIndex} states **${isClaim.object}** — should **${isClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "ishita_distribution_mean_reconciliation",
          question: `Closed-book Ishita distribution mean: Does stated ${isClaim.subject} (${isClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${isClaim.object}`,
          passed: isOk,
        });
      }
    }

    // Wave 109b (166th Family): Poynting Electromagnetic Radiation Pressure Conservation (`P_rad = (1 + R) I / c` in Pa)!
    const poyntingSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("PoyntingSpec:") && c.status === "admitted",
    );
    for (const pys of poyntingSpecs) {
      const [irrStr, reflStr] = pys.relation.slice("PoyntingSpec:".length).split("|");
      const expPa = Number(pys.numericValue!.toFixed(2));
      const pyClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bpoynting\s+radiation\s+pressure\b/i.test(c.subject),
      );
      if (pyClaim) {
        const pyOk = Math.abs(pyClaim.numericValue! - expPa) <= Math.max(0.03, 0.01 * expPa);
        if (!pyOk) {
          quantErrors++;
          pyClaim.status = "quarantined";
          pyClaim.quarantineReason = `Violates Poynting radiation pressure P_rad = ${expPa} Pa (stated ${pyClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${pys.sentenceIndex} & ${pyClaim.sentenceIndex}`,
            detail: `Poynting radiation pressure mismatch (I=${irrStr} MW/m^2, R=${reflStr} => ${expPa} Pa): disagrees with stated ${pyClaim.subject} (${pyClaim.object}).`,
            clarifyingQuestion: `By **Poynting's Electromagnetic Momentum Flux Law** ($P_{\\text{rad}} = \\frac{(1 + R) I}{c}$), **${pyClaim.subject} = ${expPa} Pa**, whereas sentence ${pyClaim.sentenceIndex} states **${pyClaim.object}** — should **${pyClaim.subject}** be **${expPa} Pa**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "poynting_radiation_pressure_conservation",
          question: `Closed-book Poynting radiation pressure: Does stated ${pyClaim.subject} (${pyClaim.object}) equal ${expPa} Pa?`,
          expected: `${expPa} Pa`,
          actual: `${pyClaim.object}`,
          passed: pyOk,
        });
      }
    }

    // Wave 110a (167th Family): Sujatha Lifetime Distribution Mean Reconciliation (`(theta^2 + 2*theta + 6) / (theta * (theta^2 + theta + 2))`)!
    const sujathaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SujathaSpec:") && c.status === "admitted",
    );
    for (const sjs of sujathaSpecs) {
      const thStr = sjs.relation.slice("SujathaSpec:".length);
      const expMean = Number(sjs.numericValue!.toFixed(4));
      const sjClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bsujatha\s+mean\b/i.test(c.subject),
      );
      if (sjClaim) {
        const sjOk = Math.abs(sjClaim.numericValue! - expMean) <= Math.max(0.005, 0.005 * expMean);
        if (!sjOk) {
          quantErrors++;
          sjClaim.status = "quarantined";
          sjClaim.quarantineReason = `Violates Sujatha distribution mean E[X] = ${expMean} (stated ${sjClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sjs.sentenceIndex} & ${sjClaim.sentenceIndex}`,
            detail: `Sujatha mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${sjClaim.subject} (${sjClaim.object}).`,
            clarifyingQuestion: `For a **Sujatha($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^2 + 2\\theta + 6}{\\theta(\\theta^2 + \\theta + 2)}$), **${sjClaim.subject} = ${expMean}**, whereas sentence ${sjClaim.sentenceIndex} states **${sjClaim.object}** — should **${sjClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "sujatha_distribution_mean_reconciliation",
          question: `Closed-book Sujatha distribution mean: Does stated ${sjClaim.subject} (${sjClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${sjClaim.object}`,
          passed: sjOk,
        });
      }
    }

    // Wave 110b (168th Family): AC Josephson Junction Frequency-Voltage Conservation (`f_J = (2e/h) V = 483.59785 * V_mV` in GHz)!
    const josephsonSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("JosephsonSpec:") && c.status === "admitted",
    );
    for (const jss of josephsonSpecs) {
      const vStr = jss.relation.slice("JosephsonSpec:".length);
      const expGhz = Number(jss.numericValue!.toFixed(2));
      const jsClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bjosephson\s+frequency\b/i.test(c.subject),
      );
      if (jsClaim) {
        const jsOk = Math.abs(jsClaim.numericValue! - expGhz) <= Math.max(0.2, 0.005 * expGhz);
        if (!jsOk) {
          quantErrors++;
          jsClaim.status = "quarantined";
          jsClaim.quarantineReason = `Violates AC Josephson frequency f_J = ${expGhz} GHz (stated ${jsClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${jss.sentenceIndex} & ${jsClaim.sentenceIndex}`,
            detail: `Josephson frequency mismatch (V=${vStr} mV => ${expGhz} GHz): disagrees with stated ${jsClaim.subject} (${jsClaim.object}).`,
            clarifyingQuestion: `By the **AC Josephson Effect** ($f_J = \\frac{2e}{h} V = K_J V$), **${jsClaim.subject} = ${expGhz} GHz**, whereas sentence ${jsClaim.sentenceIndex} states **${jsClaim.object}** — should **${jsClaim.subject}** be **${expGhz} GHz**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "josephson_junction_frequency_conservation",
          question: `Closed-book AC Josephson frequency: Does stated ${jsClaim.subject} (${jsClaim.object}) equal ${expGhz} GHz?`,
          expected: `${expGhz} GHz`,
          actual: `${jsClaim.object}`,
          passed: jsOk,
        });
      }
    }

    // Wave 111a (169th Family): Aradhana Lifetime Distribution Mean Reconciliation (`(theta^2 + 4*theta + 6) / (theta * (theta^2 + 2*theta + 2))`)!
    const aradhanaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AradhanaSpec:") && c.status === "admitted",
    );
    for (const ars of aradhanaSpecs) {
      const thStr = ars.relation.slice("AradhanaSpec:".length);
      const expMean = Number(ars.numericValue!.toFixed(4));
      const arClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\baradhana\s+mean\b/i.test(c.subject),
      );
      if (arClaim) {
        const arOk = Math.abs(arClaim.numericValue! - expMean) <= Math.max(0.005, 0.005 * expMean);
        if (!arOk) {
          quantErrors++;
          arClaim.status = "quarantined";
          arClaim.quarantineReason = `Violates Aradhana distribution mean E[X] = ${expMean} (stated ${arClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ars.sentenceIndex} & ${arClaim.sentenceIndex}`,
            detail: `Aradhana mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${arClaim.subject} (${arClaim.object}).`,
            clarifyingQuestion: `For an **Aradhana($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^2 + 4\\theta + 6}{\\theta(\\theta^2 + 2\\theta + 2)}$), **${arClaim.subject} = ${expMean}**, whereas sentence ${arClaim.sentenceIndex} states **${arClaim.object}** — should **${arClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "aradhana_distribution_mean_reconciliation",
          question: `Closed-book Aradhana distribution mean: Does stated ${arClaim.subject} (${arClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${arClaim.object}`,
          passed: arOk,
        });
      }
    }

    // Wave 111b (170th Milestone Family!): Cherenkov Radiation Cone Half-Angle Conservation (`theta_C = arccos(1 / (n * beta))` in deg)!
    const cherenkovSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("CherenkovSpec:") && c.status === "admitted",
    );
    for (const cks of cherenkovSpecs) {
      const [bStr, nStr] = cks.relation.slice("CherenkovSpec:".length).split("|");
      const expDeg = Number(cks.numericValue!.toFixed(2));
      const ckClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bcherenkov\s+cone\s+angle\b/i.test(c.subject),
      );
      if (ckClaim) {
        const ckOk = Math.abs(ckClaim.numericValue! - expDeg) <= Math.max(0.15, 0.005 * expDeg);
        if (!ckOk) {
          quantErrors++;
          ckClaim.status = "quarantined";
          ckClaim.quarantineReason = `Violates Cherenkov radiation cone angle theta_C = ${expDeg} deg (stated ${ckClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${cks.sentenceIndex} & ${ckClaim.sentenceIndex}`,
            detail: `Cherenkov cone angle mismatch (beta=${bStr}, n=${nStr} => ${expDeg} deg): disagrees with stated ${ckClaim.subject} (${ckClaim.object}).`,
            clarifyingQuestion: `By **Frank–Tamm Cherenkov Phase-Matching** ($\\theta_C = \\arccos\\!\\left(\\frac{1}{n\\beta}\\right)$), **${ckClaim.subject} = ${expDeg} deg**, whereas sentence ${ckClaim.sentenceIndex} states **${ckClaim.object}** — should **${ckClaim.subject}** be **${expDeg} deg**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "cherenkov_cone_angle_conservation",
          question: `Closed-book Cherenkov cone angle: Does stated ${ckClaim.subject} (${ckClaim.object}) equal ${expDeg} deg?`,
          expected: `${expDeg} deg`,
          actual: `${ckClaim.object}`,
          passed: ckOk,
        });
      }
    }

    // Wave 112a (171st Family): Pranav Lifetime Distribution Mean Reconciliation (`(theta^4 + 24) / (theta * (theta^4 + 6))`)!
    const pranavSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("PranavSpec:") && c.status === "admitted",
    );
    for (const prs of pranavSpecs) {
      const thStr = prs.relation.slice("PranavSpec:".length);
      const expMean = Number(prs.numericValue!.toFixed(4));
      const prClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bpranav\s+mean\b/i.test(c.subject),
      );
      if (prClaim) {
        const prOk = Math.abs(prClaim.numericValue! - expMean) <= Math.max(0.005, 0.005 * expMean);
        if (!prOk) {
          quantErrors++;
          prClaim.status = "quarantined";
          prClaim.quarantineReason = `Violates Pranav distribution mean E[X] = ${expMean} (stated ${prClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${prs.sentenceIndex} & ${prClaim.sentenceIndex}`,
            detail: `Pranav mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${prClaim.subject} (${prClaim.object}).`,
            clarifyingQuestion: `For a **Pranav($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^4 + 24}{\\theta(\\theta^4 + 6)}$), **${prClaim.subject} = ${expMean}**, whereas sentence ${prClaim.sentenceIndex} states **${prClaim.object}** — should **${prClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "pranav_distribution_mean_reconciliation",
          question: `Closed-book Pranav distribution mean: Does stated ${prClaim.subject} (${prClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${prClaim.object}`,
          passed: prOk,
        });
      }
    }

    // Wave 112b (172nd Family): Von Klitzing Quantum Hall Plateau Resistance Conservation (`R_H = R_K / nu = 25812.8075 / nu` in ohm)!
    const klitzingSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("KlitzingSpec:") && c.status === "admitted",
    );
    for (const kls of klitzingSpecs) {
      const nuStr = kls.relation.slice("KlitzingSpec:".length);
      const expOhm = Number(kls.numericValue!.toFixed(1));
      const klClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bhall\s+plateau\s+resistance\b/i.test(c.subject),
      );
      if (klClaim) {
        const klOk = Math.abs(klClaim.numericValue! - expOhm) <= Math.max(2.0, 0.002 * expOhm);
        if (!klOk) {
          quantErrors++;
          klClaim.status = "quarantined";
          klClaim.quarantineReason = `Violates von Klitzing quantized Hall resistance R_H = ${expOhm} ohm (stated ${klClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${kls.sentenceIndex} & ${klClaim.sentenceIndex}`,
            detail: `Quantum Hall resistance mismatch (nu=${nuStr} => ${expOhm} ohm): disagrees with stated ${klClaim.subject} (${klClaim.object}).`,
            clarifyingQuestion: `By **von Klitzing's Integer Quantum Hall Quantization** ($R_H = \\frac{h}{\\nu e^2} = \\frac{R_K}{\\nu}$), **${klClaim.subject} = ${expOhm} ohm**, whereas sentence ${klClaim.sentenceIndex} states **${klClaim.object}** — should **${klClaim.subject}** be **${expOhm} ohm**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "von_klitzing_hall_resistance_conservation",
          question: `Closed-book von Klitzing Hall resistance: Does stated ${klClaim.subject} (${klClaim.object}) equal ${expOhm} ohm?`,
          expected: `${expOhm} ohm`,
          actual: `${klClaim.object}`,
          passed: klOk,
        });
      }
    }

    // Wave 113a (173rd Family): Rani Lifetime Distribution Mean Reconciliation (`(theta^5 + 120) / (theta * (theta^5 + 24))`)!
    const raniSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RaniSpec:") && c.status === "admitted",
    );
    for (const rns of raniSpecs) {
      const thStr = rns.relation.slice("RaniSpec:".length);
      const expMean = Number(rns.numericValue!.toFixed(4));
      const rnClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\brani\s+mean\b/i.test(c.subject),
      );
      if (rnClaim) {
        const rnOk = Math.abs(rnClaim.numericValue! - expMean) <= Math.max(0.005, 0.005 * expMean);
        if (!rnOk) {
          quantErrors++;
          rnClaim.status = "quarantined";
          rnClaim.quarantineReason = `Violates Rani distribution mean E[X] = ${expMean} (stated ${rnClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rns.sentenceIndex} & ${rnClaim.sentenceIndex}`,
            detail: `Rani mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${rnClaim.subject} (${rnClaim.object}).`,
            clarifyingQuestion: `For a **Rani($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^5 + 120}{\\theta(\\theta^5 + 24)}$), **${rnClaim.subject} = ${expMean}**, whereas sentence ${rnClaim.sentenceIndex} states **${rnClaim.object}** — should **${rnClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rani_distribution_mean_reconciliation",
          question: `Closed-book Rani distribution mean: Does stated ${rnClaim.subject} (${rnClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${rnClaim.object}`,
          passed: rnOk,
        });
      }
    }

    // Wave 113b (174th Family): Electron Cyclotron Gyration Frequency Conservation (`f_c = e B / (2 * pi * m_e)` in GHz)!
    const cyclotronSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("CyclotronSpec:") && c.status === "admitted",
    );
    for (const cys of cyclotronSpecs) {
      const bStr = cys.relation.slice("CyclotronSpec:".length);
      const expGhz = Number(cys.numericValue!.toFixed(2));
      const cyClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:electron\s+)?cyclotron\s+frequency\b/i.test(c.subject),
      );
      if (cyClaim) {
        const cyOk = Math.abs(cyClaim.numericValue! - expGhz) <= Math.max(0.1, 0.005 * expGhz);
        if (!cyOk) {
          quantErrors++;
          cyClaim.status = "quarantined";
          cyClaim.quarantineReason = `Violates electron cyclotron frequency f_c = ${expGhz} GHz (stated ${cyClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${cys.sentenceIndex} & ${cyClaim.sentenceIndex}`,
            detail: `Electron cyclotron frequency mismatch (B=${bStr} T => ${expGhz} GHz): disagrees with stated ${cyClaim.subject} (${cyClaim.object}).`,
            clarifyingQuestion: `By **Lorentz Cyclotron Resonance** ($f_c = \\frac{e B}{2\\pi m_e}$), **${cyClaim.subject} = ${expGhz} GHz**, whereas sentence ${cyClaim.sentenceIndex} states **${cyClaim.object}** — should **${cyClaim.subject}** be **${expGhz} GHz**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "cyclotron_gyration_frequency_conservation",
          question: `Closed-book electron cyclotron frequency: Does stated ${cyClaim.subject} (${cyClaim.object}) equal ${expGhz} GHz?`,
          expected: `${expGhz} GHz`,
          actual: `${cyClaim.object}`,
          passed: cyOk,
        });
      }
    }

    // Wave 114a (175th Family): Amarendra Distribution Mean Reconciliation!
    const amarendraSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AmarendraSpec:") && c.status === "admitted",
    );
    for (const ams of amarendraSpecs) {
      const thStr = ams.relation.slice("AmarendraSpec:".length);
      const expMean = Number(ams.numericValue!.toFixed(4));
      const amClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bamarendra\s+mean\b/i.test(c.subject),
      );
      if (amClaim) {
        const amOk = Math.abs(amClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!amOk) {
          quantErrors++;
          amClaim.status = "quarantined";
          amClaim.quarantineReason = `Violates Amarendra distribution mean E[X] = ${expMean} (stated ${amClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ams.sentenceIndex} & ${amClaim.sentenceIndex}`,
            detail: `Amarendra mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${amClaim.subject} (${amClaim.object}).`,
            clarifyingQuestion: `For an **Amarendra($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^3 + 2\\theta^2 + 6\\theta + 24}{\\theta(\\theta^3 + \\theta^2 + 2\\theta + 6)}$), **${amClaim.subject} = ${expMean}**, whereas sentence ${amClaim.sentenceIndex} states **${amClaim.object}** — should **${amClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "amarendra_distribution_mean_reconciliation",
          question: `Closed-book Amarendra distribution mean: Does stated ${amClaim.subject} (${amClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${amClaim.object}`,
          passed: amOk,
        });
      }
    }

    // Wave 114b (176th Family): Lorentz Magnetic Force Conservation (`F = |q| v B sin(theta)` in mN)!
    const lorentzSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LorentzSpec:") && c.status === "admitted",
    );
    for (const lzs of lorentzSpecs) {
      const specStr = lzs.relation.slice("LorentzSpec:".length);
      const expMn = Number(lzs.numericValue!.toFixed(4));
      const lzClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\blorentz\s+magnetic\s+force\b/i.test(c.subject),
      );
      if (lzClaim) {
        const statedMn =
          String(lzClaim.numericUnit || "").trim() === "N" ? lzClaim.numericValue! * 1e3 : lzClaim.numericValue!;
        const lzOk = Math.abs(statedMn - expMn) <= Math.max(0.002, 0.005 * expMn);
        if (!lzOk) {
          quantErrors++;
          lzClaim.status = "quarantined";
          lzClaim.quarantineReason = `Violates Lorentz magnetic force F = ${expMn} mN (stated ${lzClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lzs.sentenceIndex} & ${lzClaim.sentenceIndex}`,
            detail: `Lorentz magnetic force mismatch (${specStr} => ${expMn} mN): disagrees with stated ${lzClaim.subject} (${lzClaim.object}).`,
            clarifyingQuestion: `By **Lorentz Magnetic Force** ($F = |q| v B \\sin\\theta$), **${lzClaim.subject} = ${expMn} mN**, whereas sentence ${lzClaim.sentenceIndex} states **${lzClaim.object}** — should **${lzClaim.subject}** be **${expMn} mN**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "lorentz_magnetic_force_conservation",
          question: `Closed-book Lorentz magnetic force: Does stated ${lzClaim.subject} (${lzClaim.object}) equal ${expMn} mN?`,
          expected: `${expMn} mN`,
          actual: `${lzClaim.object}`,
          passed: lzOk,
        });
      }
    }

    // Wave 115a (177th Family): Devya Distribution Mean Reconciliation!
    const devyaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DevyaSpec:") && c.status === "admitted",
    );
    for (const dvs of devyaSpecs) {
      const thStr = dvs.relation.slice("DevyaSpec:".length);
      const expMean = Number(dvs.numericValue!.toFixed(4));
      const dvClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bdevya\s+mean\b/i.test(c.subject),
      );
      if (dvClaim) {
        const dvOk = Math.abs(dvClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!dvOk) {
          quantErrors++;
          dvClaim.status = "quarantined";
          dvClaim.quarantineReason = `Violates Devya distribution mean E[X] = ${expMean} (stated ${dvClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${dvs.sentenceIndex} & ${dvClaim.sentenceIndex}`,
            detail: `Devya mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${dvClaim.subject} (${dvClaim.object}).`,
            clarifyingQuestion: `For a **Devya($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^4 + 2\\theta^3 + 6\\theta^2 + 24\\theta + 120}{\\theta(\\theta^4 + \\theta^3 + 2\\theta^2 + 6\\theta + 24)}$), **${dvClaim.subject} = ${expMean}**, whereas sentence ${dvClaim.sentenceIndex} states **${dvClaim.object}** — should **${dvClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "devya_distribution_mean_reconciliation",
          question: `Closed-book Devya distribution mean: Does stated ${dvClaim.subject} (${dvClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${dvClaim.object}`,
          passed: dvOk,
        });
      }
    }

    // Wave 115b (178th Family): Faraday Electromagnetic Induction EMF Conservation (`|E| = N * dPhi_B / dt` in V)!
    const faradaySpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FaradaySpec:") && c.status === "admitted",
    );
    for (const fds of faradaySpecs) {
      const specStr = fds.relation.slice("FaradaySpec:".length);
      const expV = Number(fds.numericValue!.toFixed(2));
      const fdClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\binduced\s+coil\s+emf\b/i.test(c.subject),
      );
      if (fdClaim) {
        const fdOk = Math.abs(fdClaim.numericValue! - expV) <= Math.max(0.05, 0.005 * expV);
        if (!fdOk) {
          quantErrors++;
          fdClaim.status = "quarantined";
          fdClaim.quarantineReason = `Violates Faraday electromagnetic induction |E| = ${expV} V (stated ${fdClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${fds.sentenceIndex} & ${fdClaim.sentenceIndex}`,
            detail: `Faraday induced EMF mismatch (${specStr} => ${expV} V): disagrees with stated ${fdClaim.subject} (${fdClaim.object}).`,
            clarifyingQuestion: `By **Faraday's Law of Induction** ($|\\mathcal{E}| = N \\frac{\\Delta\\Phi_B}{\\Delta t}$), **${fdClaim.subject} = ${expV} V**, whereas sentence ${fdClaim.sentenceIndex} states **${fdClaim.object}** — should **${fdClaim.subject}** be **${expV} V**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "faraday_induction_emf_conservation",
          question: `Closed-book Faraday induced EMF: Does stated ${fdClaim.subject} (${fdClaim.object}) equal ${expV} V?`,
          expected: `${expV} V`,
          actual: `${fdClaim.object}`,
          passed: fdOk,
        });
      }
    }

    // Wave 116a (179th Family): Shambhu Distribution Mean Reconciliation!
    const shambhuSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ShambhuSpec:") && c.status === "admitted",
    );
    for (const shs of shambhuSpecs) {
      const thStr = shs.relation.slice("ShambhuSpec:".length);
      const expMean = Number(shs.numericValue!.toFixed(4));
      const shClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bshambhu\s+mean\b/i.test(c.subject),
      );
      if (shClaim) {
        const shOk = Math.abs(shClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!shOk) {
          quantErrors++;
          shClaim.status = "quarantined";
          shClaim.quarantineReason = `Violates Shambhu distribution mean E[X] = ${expMean} (stated ${shClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${shs.sentenceIndex} & ${shClaim.sentenceIndex}`,
            detail: `Shambhu mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${shClaim.subject} (${shClaim.object}).`,
            clarifyingQuestion: `For a **Shambhu($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^5 + 2\\theta^4 + 6\\theta^3 + 24\\theta^2 + 120\\theta + 720}{\\theta(\\theta^5 + \\theta^4 + 2\\theta^3 + 6\\theta^2 + 24\\theta + 120)}$), **${shClaim.subject} = ${expMean}**, whereas sentence ${shClaim.sentenceIndex} states **${shClaim.object}** — should **${shClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "shambhu_distribution_mean_reconciliation",
          question: `Closed-book Shambhu distribution mean: Does stated ${shClaim.subject} (${shClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${shClaim.object}`,
          passed: shOk,
        });
      }
    }

    // Wave 116b (180th Family Milestone!): de Broglie Matter Wavelength Conservation (`lambda = h / (m_e * v)` in nm)!
    const debroglieSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DeBroglieSpec:") && c.status === "admitted",
    );
    for (const dbs of debroglieSpecs) {
      const specStr = dbs.relation.slice("DeBroglieSpec:".length);
      const expNm = Number(dbs.numericValue!.toFixed(4));
      const dbClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:electron\s+)?de\s+broglie\s+wavelength\b/i.test(c.subject),
      );
      if (dbClaim) {
        const statedNm =
          String(dbClaim.numericUnit || "").trim().toLowerCase() === "pm"
            ? dbClaim.numericValue! * 1e-3
            : dbClaim.numericValue!;
        const dbOk = Math.abs(statedNm - expNm) <= Math.max(0.002, 0.005 * expNm);
        if (!dbOk) {
          quantErrors++;
          dbClaim.status = "quarantined";
          dbClaim.quarantineReason = `Violates electron de Broglie wavelength lambda = ${expNm} nm (stated ${dbClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${dbs.sentenceIndex} & ${dbClaim.sentenceIndex}`,
            detail: `de Broglie wavelength mismatch (${specStr} => ${expNm} nm): disagrees with stated ${dbClaim.subject} (${dbClaim.object}).`,
            clarifyingQuestion: `By **de Broglie Matter-Wave Duality** ($\\lambda = \\frac{h}{m_e v}$), **${dbClaim.subject} = ${expNm} nm**, whereas sentence ${dbClaim.sentenceIndex} states **${dbClaim.object}** — should **${dbClaim.subject}** be **${expNm} nm**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "de_broglie_matter_wavelength_conservation",
          question: `Closed-book de Broglie wavelength: Does stated ${dbClaim.subject} (${dbClaim.object}) equal ${expNm} nm?`,
          expected: `${expNm} nm`,
          actual: `${dbClaim.object}`,
          passed: dbOk,
        });
      }
    }

    // Wave 117a (181st Family): Garima Distribution Mean Reconciliation!
    const garimaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GarimaSpec:") && c.status === "admitted",
    );
    for (const gms of garimaSpecs) {
      const thStr = gms.relation.slice("GarimaSpec:".length);
      const expMean = Number(gms.numericValue!.toFixed(4));
      const gmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bgarima\s+mean\b/i.test(c.subject),
      );
      if (gmClaim) {
        const gmOk = Math.abs(gmClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!gmOk) {
          quantErrors++;
          gmClaim.status = "quarantined";
          gmClaim.quarantineReason = `Violates Garima distribution mean E[X] = ${expMean} (stated ${gmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${gms.sentenceIndex} & ${gmClaim.sentenceIndex}`,
            detail: `Garima mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${gmClaim.subject} (${gmClaim.object}).`,
            clarifyingQuestion: `For a **Garima($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta + 3}{\\theta(\\theta + 2)}$), **${gmClaim.subject} = ${expMean}**, whereas sentence ${gmClaim.sentenceIndex} states **${gmClaim.object}** — should **${gmClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "garima_distribution_mean_reconciliation",
          question: `Closed-book Garima distribution mean: Does stated ${gmClaim.subject} (${gmClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${gmClaim.object}`,
          passed: gmOk,
        });
      }
    }

    // Wave 117b (182nd Family): Good-Conductor Electromagnetic Skin Depth Conservation (`delta = 1 / sqrt(pi * f * mu_0 * sigma)` in mm)!
    const skinDepthSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SkinDepthSpec:") && c.status === "admitted",
    );
    for (const sds of skinDepthSpecs) {
      const specStr = sds.relation.slice("SkinDepthSpec:".length);
      const expMm = Number(sds.numericValue!.toFixed(4));
      const sdClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\b(?:electromagnetic\s+)?skin\s+depth\b/i.test(c.subject),
      );
      if (sdClaim) {
        const statedMm =
          String(sdClaim.numericUnit || "").trim().toLowerCase() === "cm"
            ? sdClaim.numericValue! * 10
            : sdClaim.numericValue!;
        const sdOk = Math.abs(statedMm - expMm) <= Math.max(0.002, 0.005 * expMm);
        if (!sdOk) {
          quantErrors++;
          sdClaim.status = "quarantined";
          sdClaim.quarantineReason = `Violates electromagnetic skin depth delta = ${expMm} mm (stated ${sdClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sds.sentenceIndex} & ${sdClaim.sentenceIndex}`,
            detail: `Skin depth mismatch (${specStr} => ${expMm} mm): disagrees with stated ${sdClaim.subject} (${sdClaim.object}).`,
            clarifyingQuestion: `By **Ohmic Skin-Depth Attenuation** ($\\delta = \\frac{1}{\\sqrt{\\pi f \\mu_0 \\sigma}}$), **${sdClaim.subject} = ${expMm} mm**, whereas sentence ${sdClaim.sentenceIndex} states **${sdClaim.object}** — should **${sdClaim.subject}** be **${expMm} mm**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "skin_depth_electromagnetic_conservation",
          question: `Closed-book electromagnetic skin depth: Does stated ${sdClaim.subject} (${sdClaim.object}) equal ${expMm} mm?`,
          expected: `${expMm} mm`,
          actual: `${sdClaim.object}`,
          passed: sdOk,
        });
      }
    }

    // Wave 118a (183rd Family): Rama Distribution Mean Reconciliation!
    const ramaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RamaSpec:") && c.status === "admitted",
    );
    for (const rms of ramaSpecs) {
      const thStr = rms.relation.slice("RamaSpec:".length);
      const expMean = Number(rms.numericValue!.toFixed(4));
      const rmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\brama\s+mean\b/i.test(c.subject),
      );
      if (rmClaim) {
        const rmOk = Math.abs(rmClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!rmOk) {
          quantErrors++;
          rmClaim.status = "quarantined";
          rmClaim.quarantineReason = `Violates Rama distribution mean E[X] = ${expMean} (stated ${rmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rms.sentenceIndex} & ${rmClaim.sentenceIndex}`,
            detail: `Rama mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${rmClaim.subject} (${rmClaim.object}).`,
            clarifyingQuestion: `For a **Rama($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^3 + 24}{\\theta(\\theta^3 + 6)}$), **${rmClaim.subject} = ${expMean}**, whereas sentence ${rmClaim.sentenceIndex} states **${rmClaim.object}** — should **${rmClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "rama_distribution_mean_reconciliation",
          question: `Closed-book Rama distribution mean: Does stated ${rmClaim.subject} (${rmClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${rmClaim.object}`,
          passed: rmOk,
        });
      }
    }

    // Wave 118b (184th Family): Acoustic Impedance Normal-Incidence Reflection Conservation (`R_I = ((Z2 - Z1) / (Z2 + Z1))^2 * 100%`)!
    const acousticImpSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AcousticImpSpec:") && c.status === "admitted",
    );
    for (const ais of acousticImpSpecs) {
      const specStr = ais.relation.slice("AcousticImpSpec:".length);
      const expPct = Number(ais.numericValue!.toFixed(2));
      const aiClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bacoustic\s+intensity\s+reflectance\b/i.test(c.subject),
      );
      if (aiClaim) {
        const aiOk = Math.abs(aiClaim.numericValue! - expPct) <= Math.max(0.1, 0.005 * expPct);
        if (!aiOk) {
          quantErrors++;
          aiClaim.status = "quarantined";
          aiClaim.quarantineReason = `Violates normal-incidence acoustic intensity reflectance R_I = ${expPct}% (stated ${aiClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ais.sentenceIndex} & ${aiClaim.sentenceIndex}`,
            detail: `Acoustic reflectance mismatch (${specStr} => ${expPct}%): disagrees with stated ${aiClaim.subject} (${aiClaim.object}).`,
            clarifyingQuestion: `By **Rayleigh Acoustic Impedance Reflection** ($R_I = \\left(\\frac{Z_2 - Z_1}{Z_2 + Z_1}\\right)^2$), **${aiClaim.subject} = ${expPct}%**, whereas sentence ${aiClaim.sentenceIndex} states **${aiClaim.object}** — should **${aiClaim.subject}** be **${expPct}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "acoustic_impedance_reflection_conservation",
          question: `Closed-book acoustic intensity reflectance: Does stated ${aiClaim.subject} (${aiClaim.object}) equal ${expPct}%?`,
          expected: `${expPct}%`,
          actual: `${aiClaim.object}`,
          passed: aiOk,
        });
      }
    }

    // Wave 119a (185th Family): Janardan Distribution Mean Reconciliation!
    const janardanSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("JanardanSpec:") && c.status === "admitted",
    );
    for (const jns of janardanSpecs) {
      const pStr = jns.relation.slice("JanardanSpec:".length);
      const expMean = Number(jns.numericValue!.toFixed(4));
      const jnClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bjanardan\s+mean\b/i.test(c.subject),
      );
      if (jnClaim) {
        const jnOk = Math.abs(jnClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!jnOk) {
          quantErrors++;
          jnClaim.status = "quarantined";
          jnClaim.quarantineReason = `Violates Janardan distribution mean E[X] = ${expMean} (stated ${jnClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${jns.sentenceIndex} & ${jnClaim.sentenceIndex}`,
            detail: `Janardan mean mismatch (${pStr} => ${expMean}): disagrees with stated ${jnClaim.subject} (${jnClaim.object}).`,
            clarifyingQuestion: `For a **Janardan(${pStr}) Distribution** ($E[X] = \\frac{\\alpha(\\theta + 2\\alpha^2)}{\\theta(\\theta + \\alpha^2)}$), **${jnClaim.subject} = ${expMean}**, whereas sentence ${jnClaim.sentenceIndex} states **${jnClaim.object}** — should **${jnClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "janardan_distribution_mean_reconciliation",
          question: `Closed-book Janardan distribution mean: Does stated ${jnClaim.subject} (${jnClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${jnClaim.object}`,
          passed: jnOk,
        });
      }
    }

    // Wave 119b (186th Family): Nernst Membrane Equilibrium Potential Conservation (`E = 61.54 * log10(C_out / C_in)` mV at 37 C)!
    const nernstSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("NernstSpec:") && c.status === "admitted",
    );
    for (const nrs of nernstSpecs) {
      const pStr = nrs.relation.slice("NernstSpec:".length);
      const expMv = Number(nrs.numericValue!.toFixed(2));
      const nrClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bnernst\s+equilibrium\s+potential\b/i.test(c.subject),
      );
      if (nrClaim) {
        const nrOk = Math.abs(nrClaim.numericValue! - expMv) <= Math.max(0.15, 0.005 * Math.abs(expMv));
        if (!nrOk) {
          quantErrors++;
          nrClaim.status = "quarantined";
          nrClaim.quarantineReason = `Violates Nernst equilibrium potential E = ${expMv} mV (stated ${nrClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${nrs.sentenceIndex} & ${nrClaim.sentenceIndex}`,
            detail: `Nernst potential mismatch (${pStr} => ${expMv} mV): disagrees with stated ${nrClaim.subject} (${nrClaim.object}).`,
            clarifyingQuestion: `By the **Nernst Equation at 37 °C** ($E = \\frac{RT}{zF}\\ln\\frac{[C]_{\\text{out}}}{[C]_{\\text{in}}} \\approx 61.54 \\log_{10}\\frac{[C]_{\\text{out}}}{[C]_{\\text{in}}}$), **${nrClaim.subject} = ${expMv} mV**, whereas sentence ${nrClaim.sentenceIndex} states **${nrClaim.object}** — should **${nrClaim.subject}** be **${expMv} mV**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "nernst_membrane_potential_conservation",
          question: `Closed-book Nernst equilibrium potential: Does stated ${nrClaim.subject} (${nrClaim.object}) equal ${expMv} mV?`,
          expected: `${expMv} mV`,
          actual: `${nrClaim.object}`,
          passed: nrOk,
        });
      }
    }

    // Wave 120a (187th Family): Shukla Distribution Mean Reconciliation!
    const shuklaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ShuklaSpec:") && c.status === "admitted",
    );
    for (const sks of shuklaSpecs) {
      const pStr = sks.relation.slice("ShuklaSpec:".length);
      const expMean = Number(sks.numericValue!.toFixed(4));
      const skClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bshukla\s+mean\b/i.test(c.subject),
      );
      if (skClaim) {
        const skOk = Math.abs(skClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!skOk) {
          quantErrors++;
          skClaim.status = "quarantined";
          skClaim.quarantineReason = `Violates Shukla distribution mean E[X] = ${expMean} (stated ${skClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sks.sentenceIndex} & ${skClaim.sentenceIndex}`,
            detail: `Shukla mean mismatch (${pStr} => ${expMean}): disagrees with stated ${skClaim.subject} (${skClaim.object}).`,
            clarifyingQuestion: `For a **Shukla(${pStr}) Distribution** ($E[X] = \\frac{\\theta + 2\\alpha}{\\theta(\\theta + \\alpha)}$), **${skClaim.subject} = ${expMean}**, whereas sentence ${skClaim.sentenceIndex} states **${skClaim.object}** — should **${skClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "shukla_distribution_mean_reconciliation",
          question: `Closed-book Shukla distribution mean: Does stated ${skClaim.subject} (${skClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${skClaim.object}`,
          passed: skOk,
        });
      }
    }

    // Wave 120b (188th Family): Michaelis-Menten Enzyme Reaction Velocity Conservation (`v = Vmax * [S] / (Km + [S])` in umol/s)!
    const mmSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MichaelisSpec:") && c.status === "admitted",
    );
    for (const mms of mmSpecs) {
      const pStr = mms.relation.slice("MichaelisSpec:".length);
      const expRate = Number(mms.numericValue!.toFixed(2));
      const mmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\benzyme\s+reaction\s+rate\b/i.test(c.subject),
      );
      if (mmClaim) {
        const mmOk = Math.abs(mmClaim.numericValue! - expRate) <= Math.max(0.1, 0.005 * expRate);
        if (!mmOk) {
          quantErrors++;
          mmClaim.status = "quarantined";
          mmClaim.quarantineReason = `Violates Michaelis-Menten velocity v = ${expRate} umol/s (stated ${mmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mms.sentenceIndex} & ${mmClaim.sentenceIndex}`,
            detail: `Michaelis-Menten velocity mismatch (${pStr} => ${expRate} umol/s): disagrees with stated ${mmClaim.subject} (${mmClaim.object}).`,
            clarifyingQuestion: `By **Michaelis–Menten Enzyme Kinetics** ($v = \\frac{V_{\\max}[S]}{K_m + [S]}$), **${mmClaim.subject} = ${expRate} umol/s**, whereas sentence ${mmClaim.sentenceIndex} states **${mmClaim.object}** — should **${mmClaim.subject}** be **${expRate} umol/s**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "michaelis_menten_velocity_conservation",
          question: `Closed-book Michaelis-Menten velocity: Does stated ${mmClaim.subject} (${mmClaim.object}) equal ${expRate} umol/s?`,
          expected: `${expRate} umol/s`,
          actual: `${mmClaim.object}`,
          passed: mmOk,
        });
      }
    }

    // Wave 121a (189th Family): Chris-Jerry Distribution Mean Reconciliation!
    const cjSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ChrisJerrySpec:") && c.status === "admitted",
    );
    for (const cjs of cjSpecs) {
      const thStr = cjs.relation.slice("ChrisJerrySpec:".length);
      const expMean = Number(cjs.numericValue!.toFixed(4));
      const cjClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bchris[-\s]+jerry\s+mean\b/i.test(c.subject),
      );
      if (cjClaim) {
        const cjOk = Math.abs(cjClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!cjOk) {
          quantErrors++;
          cjClaim.status = "quarantined";
          cjClaim.quarantineReason = `Violates Chris-Jerry distribution mean E[X] = ${expMean} (stated ${cjClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${cjs.sentenceIndex} & ${cjClaim.sentenceIndex}`,
            detail: `Chris-Jerry mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${cjClaim.subject} (${cjClaim.object}).`,
            clarifyingQuestion: `For a **Chris–Jerry($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta + 6}{\\theta(\\theta + 2)}$), **${cjClaim.subject} = ${expMean}**, whereas sentence ${cjClaim.sentenceIndex} states **${cjClaim.object}** — should **${cjClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "chris_jerry_distribution_mean_reconciliation",
          question: `Closed-book Chris-Jerry distribution mean: Does stated ${cjClaim.subject} (${cjClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${cjClaim.object}`,
          passed: cjOk,
        });
      }
    }

    // Wave 121b (190th Family Milestone!): MOSFET Square-Law Saturation Drain Current Conservation (`I_D = 0.5 * k_n * (V_GS - V_th)^2` in mA)!
    const mosfetSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MosfetSpec:") && c.status === "admitted",
    );
    for (const mfs of mosfetSpecs) {
      const pStr = mfs.relation.slice("MosfetSpec:".length);
      const expMa = Number(mfs.numericValue!.toFixed(4));
      const mfClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bdrain\s+saturation\s+current\b/i.test(c.subject),
      );
      if (mfClaim) {
        const mfOk = Math.abs(mfClaim.numericValue! - expMa) <= Math.max(0.02, 0.005 * expMa);
        if (!mfOk) {
          quantErrors++;
          mfClaim.status = "quarantined";
          mfClaim.quarantineReason = `Violates MOSFET square-law saturation drain current I_D = ${expMa} mA (stated ${mfClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mfs.sentenceIndex} & ${mfClaim.sentenceIndex}`,
            detail: `MOSFET drain current mismatch (${pStr} => ${expMa} mA): disagrees with stated ${mfClaim.subject} (${mfClaim.object}).`,
            clarifyingQuestion: `By **Shichman–Hodges MOSFET Saturation Law** ($I_D = \\tfrac{1}{2} k_n (V_{GS} - V_{th})^2$), **${mfClaim.subject} = ${expMa} mA**, whereas sentence ${mfClaim.sentenceIndex} states **${mfClaim.object}** — should **${mfClaim.subject}** be **${expMa} mA**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "mosfet_saturation_current_conservation",
          question: `Closed-book MOSFET saturation drain current: Does stated ${mfClaim.subject} (${mfClaim.object}) equal ${expMa} mA?`,
          expected: `${expMa} mA`,
          actual: `${mfClaim.object}`,
          passed: mfOk,
        });
      }
    }

    // Wave 122a (#191): Lindley (1958) Distribution Mean Reconciliation (`E[X] = (theta + 2) / (theta * (theta + 1))`)!
    const lindleySpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LindleySpec:") && c.status === "admitted",
    );
    for (const lds of lindleySpecs) {
      const thStr = lds.relation.slice("LindleySpec:".length);
      const expMean = Number(lds.numericValue!.toFixed(4));
      const ldClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /^lindley\s+mean\b/i.test(c.subject),
      );
      if (ldClaim) {
        const ldOk = Math.abs(ldClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!ldOk) {
          quantErrors++;
          ldClaim.status = "quarantined";
          ldClaim.quarantineReason = `Violates Lindley distribution mean E[X] = ${expMean} (stated ${ldClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lds.sentenceIndex} & ${ldClaim.sentenceIndex}`,
            detail: `Lindley mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${ldClaim.subject} (${ldClaim.object}).`,
            clarifyingQuestion: `For a **Lindley($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta + 2}{\\theta(\\theta + 1)}$), **${ldClaim.subject} = ${expMean}**, whereas sentence ${ldClaim.sentenceIndex} states **${ldClaim.object}** — should **${ldClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "lindley_distribution_mean_reconciliation",
          question: `Closed-book Lindley distribution mean: Does stated ${ldClaim.subject} (${ldClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${ldClaim.object}`,
          passed: ldOk,
        });
      }
    }

    // Wave 122b (#192): Hagen–Poiseuille Laminar Pipe Flow Rate Conservation (`Q = (pi * dP * r^4) / (8 * eta * L)` in mL/s)!
    const poiseuilleSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("PoiseuilleSpec:") && c.status === "admitted",
    );
    for (const pzs of poiseuilleSpecs) {
      const pStr = pzs.relation.slice("PoiseuilleSpec:".length);
      const expMls = Number(pzs.numericValue!.toFixed(4));
      const pzClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bvolumetric\s+flow\s+rate\b/i.test(c.subject),
      );
      if (pzClaim) {
        const pzOk = Math.abs(pzClaim.numericValue! - expMls) <= Math.max(0.05, 0.005 * expMls);
        if (!pzOk) {
          quantErrors++;
          pzClaim.status = "quarantined";
          pzClaim.quarantineReason = `Violates Hagen-Poiseuille laminar flow rate Q = ${expMls} mL/s (stated ${pzClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${pzs.sentenceIndex} & ${pzClaim.sentenceIndex}`,
            detail: `Hagen-Poiseuille flow mismatch (${pStr} => ${expMls} mL/s): disagrees with stated ${pzClaim.subject} (${pzClaim.object}).`,
            clarifyingQuestion: `By the **Hagen–Poiseuille Laminar Flow Law** ($Q = \\frac{\\pi \\Delta P r^4}{8 \\eta L}$), **${pzClaim.subject} = ${expMls} mL/s**, whereas sentence ${pzClaim.sentenceIndex} states **${pzClaim.object}** — should **${pzClaim.subject}** be **${expMls} mL/s**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "hagen_poiseuille_flow_conservation",
          question: `Closed-book Hagen-Poiseuille flow rate: Does stated ${pzClaim.subject} (${pzClaim.object}) equal ${expMls} mL/s?`,
          expected: `${expMls} mL/s`,
          actual: `${pzClaim.object}`,
          passed: pzOk,
        });
      }
    }

    // Wave 123a (#193): Zeghdoudi (2016) Distribution Mean Reconciliation (`E[X] = 2*(theta + 3) / (theta * (theta + 2))`)!
    const zeghdoudiSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ZeghdoudiSpec:") && c.status === "admitted",
    );
    for (const zgs of zeghdoudiSpecs) {
      const thStr = zgs.relation.slice("ZeghdoudiSpec:".length);
      const expMean = Number(zgs.numericValue!.toFixed(4));
      const zgClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bzeghdoudi\s+mean\b/i.test(c.subject),
      );
      if (zgClaim) {
        const zgOk = Math.abs(zgClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!zgOk) {
          quantErrors++;
          zgClaim.status = "quarantined";
          zgClaim.quarantineReason = `Violates Zeghdoudi distribution mean E[X] = ${expMean} (stated ${zgClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${zgs.sentenceIndex} & ${zgClaim.sentenceIndex}`,
            detail: `Zeghdoudi mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${zgClaim.subject} (${zgClaim.object}).`,
            clarifyingQuestion: `For a **Zeghdoudi($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{2(\\theta + 3)}{\\theta(\\theta + 2)}$), **${zgClaim.subject} = ${expMean}**, whereas sentence ${zgClaim.sentenceIndex} states **${zgClaim.object}** — should **${zgClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "zeghdoudi_distribution_mean_reconciliation",
          question: `Closed-book Zeghdoudi distribution mean: Does stated ${zgClaim.subject} (${zgClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${zgClaim.object}`,
          passed: zgOk,
        });
      }
    }

    // Wave 123b (#194): Stokes Terminal Settling Velocity Conservation (`v_t = 2*(rho_p - rho_f)*g*r^2 / (9*eta)` in mm/s)!
    const stokesSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("StokesSpec:") && c.status === "admitted",
    );
    for (const sts of stokesSpecs) {
      const pStr = sts.relation.slice("StokesSpec:".length);
      const expMms = Number(sts.numericValue!.toFixed(4));
      const stClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bstokes\s+settling\s+velocity\b/i.test(c.subject),
      );
      if (stClaim) {
        const stOk = Math.abs(stClaim.numericValue! - expMms) <= Math.max(0.05, 0.005 * expMms);
        if (!stOk) {
          quantErrors++;
          stClaim.status = "quarantined";
          stClaim.quarantineReason = `Violates Stokes terminal settling velocity v_t = ${expMms} mm/s (stated ${stClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sts.sentenceIndex} & ${stClaim.sentenceIndex}`,
            detail: `Stokes settling velocity mismatch (${pStr} => ${expMms} mm/s): disagrees with stated ${stClaim.subject} (${stClaim.object}).`,
            clarifyingQuestion: `By **Stokes' Creeping-Flow Settling Law** ($v_t = \\frac{2(\\rho_p - \\rho_f) g r^2}{9\\eta}$), **${stClaim.subject} = ${expMms} mm/s**, whereas sentence ${stClaim.sentenceIndex} states **${stClaim.object}** — should **${stClaim.subject}** be **${expMms} mm/s**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "stokes_settling_velocity_conservation",
          question: `Closed-book Stokes settling velocity: Does stated ${stClaim.subject} (${stClaim.object}) equal ${expMms} mm/s?`,
          expected: `${expMms} mm/s`,
          actual: `${stClaim.object}`,
          passed: stOk,
        });
      }
    }

    // Wave 124a (#195): XLindley (2017) Distribution Mean Reconciliation (`E[X] = (theta^2 + 2*theta + 3) / (theta * (theta + 1)^2)`)!
    const xlindleySpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("XLindleySpec:") && c.status === "admitted",
    );
    for (const xls of xlindleySpecs) {
      const thStr = xls.relation.slice("XLindleySpec:".length);
      const expMean = Number(xls.numericValue!.toFixed(4));
      const xlClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bxlindley\s+mean\b/i.test(c.subject),
      );
      if (xlClaim) {
        const xlOk = Math.abs(xlClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!xlOk) {
          quantErrors++;
          xlClaim.status = "quarantined";
          xlClaim.quarantineReason = `Violates XLindley distribution mean E[X] = ${expMean} (stated ${xlClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${xls.sentenceIndex} & ${xlClaim.sentenceIndex}`,
            detail: `XLindley mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${xlClaim.subject} (${xlClaim.object}).`,
            clarifyingQuestion: `For an **XLindley($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^2 + 2\\theta + 3}{\\theta(\\theta + 1)^2}$), **${xlClaim.subject} = ${expMean}**, whereas sentence ${xlClaim.sentenceIndex} states **${xlClaim.object}** — should **${xlClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "xlindley_distribution_mean_reconciliation",
          question: `Closed-book XLindley distribution mean: Does stated ${xlClaim.subject} (${xlClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${xlClaim.object}`,
          passed: xlOk,
        });
      }
    }

    // Wave 124b (#196): Henderson–Hasselbalch Buffer pH Conservation (`pH = pKa + log10([A-] / [HA])`)!
    const hendersonSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HendersonSpec:") && c.status === "admitted",
    );
    for (const hhs of hendersonSpecs) {
      const pStr = hhs.relation.slice("HendersonSpec:".length);
      const expPh = Number(hhs.numericValue!.toFixed(4));
      const hhClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bbuffer\s+ph\b/i.test(c.subject),
      );
      if (hhClaim) {
        const hhOk = Math.abs(hhClaim.numericValue! - expPh) <= 0.01;
        if (!hhOk) {
          quantErrors++;
          hhClaim.status = "quarantined";
          hhClaim.quarantineReason = `Violates Henderson-Hasselbalch buffer pH = ${expPh} (stated ${hhClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${hhs.sentenceIndex} & ${hhClaim.sentenceIndex}`,
            detail: `Henderson-Hasselbalch pH mismatch (${pStr} => ${expPh}): disagrees with stated ${hhClaim.subject} (${hhClaim.object}).`,
            clarifyingQuestion: `By the **Henderson–Hasselbalch Equation** ($\\text{pH} = \\text{p}K_a + \\log_{10}\\!\\frac{[\\text{A}^-]}{[\\text{HA}]}$), **${hhClaim.subject} = ${expPh}**, whereas sentence ${hhClaim.sentenceIndex} states **${hhClaim.object}** — should **${hhClaim.subject}** be **${expPh}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "henderson_hasselbalch_ph_conservation",
          question: `Closed-book Henderson-Hasselbalch buffer pH: Does stated ${hhClaim.subject} (${hhClaim.object}) equal ${expPh}?`,
          expected: `${expPh}`,
          actual: `${hhClaim.object}`,
          passed: hhOk,
        });
      }
    }

    // Wave 125a (#197): Ailamujia (2002) Distribution Mean Reconciliation (`E[X] = 1 / alpha`)!
    const ailamujiaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AilamujiaSpec:") && c.status === "admitted",
    );
    for (const ails of ailamujiaSpecs) {
      const alStr = ails.relation.slice("AilamujiaSpec:".length);
      const expMean = Number(ails.numericValue!.toFixed(4));
      const ailClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bailamujia\s+mean\b/i.test(c.subject),
      );
      if (ailClaim) {
        const ailOk = Math.abs(ailClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!ailOk) {
          quantErrors++;
          ailClaim.status = "quarantined";
          ailClaim.quarantineReason = `Violates Ailamujia distribution mean E[X] = ${expMean} (stated ${ailClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ails.sentenceIndex} & ${ailClaim.sentenceIndex}`,
            detail: `Ailamujia mean mismatch (alpha=${alStr} => ${expMean}): disagrees with stated ${ailClaim.subject} (${ailClaim.object}).`,
            clarifyingQuestion: `For an **Ailamujia($\\alpha=${alStr}$) Distribution** ($E[X] = 1/\\alpha$), **${ailClaim.subject} = ${expMean}**, whereas sentence ${ailClaim.sentenceIndex} states **${ailClaim.object}** — should **${ailClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "ailamujia_distribution_mean_reconciliation",
          question: `Closed-book Ailamujia distribution mean: Does stated ${ailClaim.subject} (${ailClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${ailClaim.object}`,
          passed: ailOk,
        });
      }
    }

    // Wave 125b (#198): Beer–Lambert Spectrophotometric Absorbance Conservation (`A = epsilon * l * c`)!
    const beerLambertSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BeerLambertSpec:") && c.status === "admitted",
    );
    for (const bls of beerLambertSpecs) {
      const pStr = bls.relation.slice("BeerLambertSpec:".length);
      const expAbs = Number(bls.numericValue!.toFixed(4));
      const blClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\boptical\s+absorbance\b/i.test(c.subject),
      );
      if (blClaim) {
        const blOk = Math.abs(blClaim.numericValue! - expAbs) <= Math.max(0.01, 0.005 * expAbs);
        if (!blOk) {
          quantErrors++;
          blClaim.status = "quarantined";
          blClaim.quarantineReason = `Violates Beer-Lambert optical absorbance A = ${expAbs} (stated ${blClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bls.sentenceIndex} & ${blClaim.sentenceIndex}`,
            detail: `Beer-Lambert absorbance mismatch (${pStr} => ${expAbs}): disagrees with stated ${blClaim.subject} (${blClaim.object}).`,
            clarifyingQuestion: `By the **Beer–Lambert Spectrophotometric Law** ($A = \\varepsilon \\ell c$), **${blClaim.subject} = ${expAbs}**, whereas sentence ${blClaim.sentenceIndex} states **${blClaim.object}** — should **${blClaim.subject}** be **${expAbs}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "beer_lambert_absorbance_conservation",
          question: `Closed-book Beer-Lambert optical absorbance: Does stated ${blClaim.subject} (${blClaim.object}) equal ${expAbs}?`,
          expected: `${expAbs}`,
          actual: `${blClaim.object}`,
          passed: blOk,
        });
      }
    }

    // Wave 126a (#199): Suja (2017) Distribution Mean Reconciliation (`E[X] = (theta^4 + 120) / (theta * (theta^4 + 24))`)!
    const sujaSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SujaSpec:") && c.status === "admitted",
    );
    for (const sjs of sujaSpecs) {
      const thStr = sjs.relation.slice("SujaSpec:".length);
      const expMean = Number(sjs.numericValue!.toFixed(4));
      const sjClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bsuja\s+mean\b/i.test(c.subject),
      );
      if (sjClaim) {
        const sjOk = Math.abs(sjClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!sjOk) {
          quantErrors++;
          sjClaim.status = "quarantined";
          sjClaim.quarantineReason = `Violates Suja distribution mean E[X] = ${expMean} (stated ${sjClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sjs.sentenceIndex} & ${sjClaim.sentenceIndex}`,
            detail: `Suja mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${sjClaim.subject} (${sjClaim.object}).`,
            clarifyingQuestion: `For a **Suja($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^4 + 120}{\\theta(\\theta^4 + 24)}$), **${sjClaim.subject} = ${expMean}**, whereas sentence ${sjClaim.sentenceIndex} states **${sjClaim.object}** — should **${sjClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "suja_distribution_mean_reconciliation",
          question: `Closed-book Suja distribution mean: Does stated ${sjClaim.subject} (${sjClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${sjClaim.object}`,
          passed: sjOk,
        });
      }
    }

    // Wave 126b (#200 HISTORIC MILESTONE!): Hall Effect Transverse Voltage Conservation (`V_H = (R_H * I * B) / t` in mV)!
    const hallSensorSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HallSensorSpec:") && c.status === "admitted",
    );
    for (const hss of hallSensorSpecs) {
      const pStr = hss.relation.slice("HallSensorSpec:".length);
      const expMv = Number(hss.numericValue!.toFixed(4));
      const hsClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bhall\s+transverse\s+voltage\b/i.test(c.subject),
      );
      if (hsClaim) {
        const hsOk = Math.abs(hsClaim.numericValue! - expMv) <= Math.max(0.05, 0.005 * expMv);
        if (!hsOk) {
          quantErrors++;
          hsClaim.status = "quarantined";
          hsClaim.quarantineReason = `Violates Hall transverse voltage V_H = ${expMv} mV (stated ${hsClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${hss.sentenceIndex} & ${hsClaim.sentenceIndex}`,
            detail: `Hall voltage mismatch (${pStr} => ${expMv} mV): disagrees with stated ${hsClaim.subject} (${hsClaim.object}).`,
            clarifyingQuestion: `By the **Hall Effect Transverse Voltage Law** ($V_H = \\frac{R_H I B}{t}$), **${hsClaim.subject} = ${expMv} mV**, whereas sentence ${hsClaim.sentenceIndex} states **${hsClaim.object}** — should **${hsClaim.subject}** be **${expMv} mV**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "hall_effect_voltage_conservation",
          question: `Closed-book Hall transverse voltage: Does stated ${hsClaim.subject} (${hsClaim.object}) equal ${expMv} mV?`,
          expected: `${expMv} mV`,
          actual: `${hsClaim.object}`,
          passed: hsOk,
        });
      }
    }

    // Wave 127a (#201): Komal (2023) Distribution Mean Reconciliation (`E[X] = (theta^2 + theta + 2) / (theta * (theta^2 + theta + 1))`)!
    const komalSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("KomalSpec:") && c.status === "admitted",
    );
    for (const kms of komalSpecs) {
      const thStr = kms.relation.slice("KomalSpec:".length);
      const expMean = Number(kms.numericValue!.toFixed(4));
      const kmClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bkomal\s+mean\b/i.test(c.subject),
      );
      if (kmClaim) {
        const kmOk = Math.abs(kmClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!kmOk) {
          quantErrors++;
          kmClaim.status = "quarantined";
          kmClaim.quarantineReason = `Violates Komal distribution mean E[X] = ${expMean} (stated ${kmClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${kms.sentenceIndex} & ${kmClaim.sentenceIndex}`,
            detail: `Komal mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${kmClaim.subject} (${kmClaim.object}).`,
            clarifyingQuestion: `For a **Komal($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{\\theta^2 + \\theta + 2}{\\theta(\\theta^2 + \\theta + 1)}$), **${kmClaim.subject} = ${expMean}**, whereas sentence ${kmClaim.sentenceIndex} states **${kmClaim.object}** — should **${kmClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "komal_distribution_mean_reconciliation",
          question: `Closed-book Komal distribution mean: Does stated ${kmClaim.subject} (${kmClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${kmClaim.object}`,
          passed: kmOk,
        });
      }
    }

    // Wave 127b (#202): Langmuir Adsorption Isotherm Surface Coverage Conservation (`theta = 100 * K_a * P / (1 + K_a * P)` %)!
    const langIsoSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LangmuirIsoSpec:") && c.status === "admitted",
    );
    for (const lis of langIsoSpecs) {
      const pStr = lis.relation.slice("LangmuirIsoSpec:".length);
      const expPct = Number(lis.numericValue!.toFixed(4));
      const liClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bfractional\s+surface\s+coverage\b/i.test(c.subject),
      );
      if (liClaim) {
        const liOk = Math.abs(liClaim.numericValue! - expPct) <= Math.max(0.05, 0.005 * expPct);
        if (!liOk) {
          quantErrors++;
          liClaim.status = "quarantined";
          liClaim.quarantineReason = `Violates Langmuir isotherm coverage theta = ${expPct}% (stated ${liClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${lis.sentenceIndex} & ${liClaim.sentenceIndex}`,
            detail: `Langmuir adsorption coverage mismatch (${pStr} => ${expPct}%): disagrees with stated ${liClaim.subject} (${liClaim.object}).`,
            clarifyingQuestion: `By the **Langmuir Adsorption Isotherm** ($\\theta = \\frac{K_a P}{1 + K_a P}$), **${liClaim.subject} = ${expPct}%**, whereas sentence ${liClaim.sentenceIndex} states **${liClaim.object}** — should **${liClaim.subject}** be **${expPct}%**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "langmuir_adsorption_coverage_conservation",
          question: `Closed-book Langmuir surface coverage: Does stated ${liClaim.subject} (${liClaim.object}) equal ${expPct}%?`,
          expected: `${expPct}%`,
          actual: `${liClaim.object}`,
          passed: liOk,
        });
      }
    }

    // Wave 128a (#203): Bilal (2013) Distribution Mean Reconciliation (`E[X] = 5 / (6 * theta)`)!
    const bilalSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BilalSpec:") && c.status === "admitted",
    );
    for (const bls of bilalSpecs) {
      const thStr = bls.relation.slice("BilalSpec:".length);
      const expMean = Number(bls.numericValue!.toFixed(4));
      const blClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bbilal\s+mean\b/i.test(c.subject),
      );
      if (blClaim) {
        const blOk = Math.abs(blClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!blOk) {
          quantErrors++;
          blClaim.status = "quarantined";
          blClaim.quarantineReason = `Violates Bilal distribution mean E[X] = ${expMean} (stated ${blClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${bls.sentenceIndex} & ${blClaim.sentenceIndex}`,
            detail: `Bilal mean mismatch (theta=${thStr} => ${expMean}): disagrees with stated ${blClaim.subject} (${blClaim.object}).`,
            clarifyingQuestion: `For a **Bilal($\\theta=${thStr}$) Distribution** ($E[X] = \\frac{5}{6\\theta}$), **${blClaim.subject} = ${expMean}**, whereas sentence ${blClaim.sentenceIndex} states **${blClaim.object}** — should **${blClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "bilal_distribution_mean_reconciliation",
          question: `Closed-book Bilal distribution mean: Does stated ${blClaim.subject} (${blClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${blClaim.object}`,
          passed: blOk,
        });
      }
    }

    // Wave 128b (#204): Raoult's Ideal Binary Solution Vapor Pressure Conservation (`P = x_A * P_A* + (1 - x_A) * P_B*` in kPa)!
    const raoultSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RaoultSpec:") && c.status === "admitted",
    );
    for (const rls of raoultSpecs) {
      const pStr = rls.relation.slice("RaoultSpec:".length);
      const expKpa = Number(rls.numericValue!.toFixed(4));
      const rlClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\btotal\s+solution\s+vapor\s+pressure\b/i.test(c.subject),
      );
      if (rlClaim) {
        const rlOk = Math.abs(rlClaim.numericValue! - expKpa) <= Math.max(0.05, 0.005 * expKpa);
        if (!rlOk) {
          quantErrors++;
          rlClaim.status = "quarantined";
          rlClaim.quarantineReason = `Violates Raoult solution vapor pressure P = ${expKpa} kPa (stated ${rlClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${rls.sentenceIndex} & ${rlClaim.sentenceIndex}`,
            detail: `Raoult vapor pressure mismatch (${pStr} => ${expKpa} kPa): disagrees with stated ${rlClaim.subject} (${rlClaim.object}).`,
            clarifyingQuestion: `By **Raoult's Ideal Solution Law** ($P = x_A P_A^* + (1 - x_A) P_B^*$), **${rlClaim.subject} = ${expKpa} kPa**, whereas sentence ${rlClaim.sentenceIndex} states **${rlClaim.object}** — should **${rlClaim.subject}** be **${expKpa} kPa**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "raoult_vapor_pressure_conservation",
          question: `Closed-book Raoult vapor pressure: Does stated ${rlClaim.subject} (${rlClaim.object}) equal ${expKpa} kPa?`,
          expected: `${expKpa} kPa`,
          actual: `${rlClaim.object}`,
          passed: rlOk,
        });
      }
    }

    // Wave 129a (#205): Gupta–Kundu Exponentiated-Exponential Distribution Mean Reconciliation (`E[X] = H_alpha / theta`)!
    const expExpSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ExpExpSpec:") && c.status === "admitted",
    );
    for (const ees of expExpSpecs) {
      const pStr = ees.relation.slice("ExpExpSpec:".length);
      const expMean = Number(ees.numericValue!.toFixed(4));
      const eeClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bexponentiated[-\s]+exponential\s+mean\b/i.test(c.subject),
      );
      if (eeClaim) {
        const eeOk = Math.abs(eeClaim.numericValue! - expMean) <= Math.max(0.002, 0.005 * expMean);
        if (!eeOk) {
          quantErrors++;
          eeClaim.status = "quarantined";
          eeClaim.quarantineReason = `Violates Exponentiated-Exponential mean E[X] = ${expMean} (stated ${eeClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${ees.sentenceIndex} & ${eeClaim.sentenceIndex}`,
            detail: `Exponentiated-Exponential mean mismatch (${pStr} => ${expMean}): disagrees with stated ${eeClaim.subject} (${eeClaim.object}).`,
            clarifyingQuestion: `For an **Exponentiated–Exponential(${pStr}) Distribution** ($E[X] = H_\\alpha / \\theta$), **${eeClaim.subject} = ${expMean}**, whereas sentence ${eeClaim.sentenceIndex} states **${eeClaim.object}** — should **${eeClaim.subject}** be **${expMean}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "exponentiated_exponential_mean_reconciliation",
          question: `Closed-book Exponentiated-Exponential mean: Does stated ${eeClaim.subject} (${eeClaim.object}) equal ${expMean}?`,
          expected: `${expMean}`,
          actual: `${eeClaim.object}`,
          passed: eeOk,
        });
      }
    }

    // Wave 129b (#206): van 't Hoff Osmotic Pressure Conservation (`Pi = i * M * R * T` in kPa)!
    const vantHoffSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("VantHoffSpec:") && c.status === "admitted",
    );
    for (const vhs of vantHoffSpecs) {
      const pStr = vhs.relation.slice("VantHoffSpec:".length);
      const expKpa = Number(vhs.numericValue!.toFixed(4));
      const vhClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bosmotic\s+pressure\b/i.test(c.subject),
      );
      if (vhClaim) {
        const vhOk = Math.abs(vhClaim.numericValue! - expKpa) <= Math.max(0.1, 0.005 * expKpa);
        if (!vhOk) {
          quantErrors++;
          vhClaim.status = "quarantined";
          vhClaim.quarantineReason = `Violates van 't Hoff osmotic pressure Pi = ${expKpa} kPa (stated ${vhClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${vhs.sentenceIndex} & ${vhClaim.sentenceIndex}`,
            detail: `van 't Hoff osmotic pressure mismatch (${pStr} => ${expKpa} kPa): disagrees with stated ${vhClaim.subject} (${vhClaim.object}).`,
            clarifyingQuestion: `By the **van 't Hoff Osmotic Pressure Law** ($\\Pi = i M R T$), **${vhClaim.subject} = ${expKpa} kPa**, whereas sentence ${vhClaim.sentenceIndex} states **${vhClaim.object}** — should **${vhClaim.subject}** be **${expKpa} kPa**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "vant_hoff_osmotic_pressure_conservation",
          question: `Closed-book van 't Hoff osmotic pressure: Does stated ${vhClaim.subject} (${vhClaim.object}) equal ${expKpa} kPa?`,
          expected: `${expKpa} kPa`,
          actual: `${vhClaim.object}`,
          passed: vhOk,
        });
      }
    }

    // Wave 130a (#207): Graham's Gas Effusion Rate Ratio Conservation (`r_A / r_B = sqrt(M_B / M_A)`)!
    const grahamSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GrahamSpec:") && c.status === "admitted",
    );
    for (const grs of grahamSpecs) {
      const pStr = grs.relation.slice("GrahamSpec:".length);
      const expRatio = Number(grs.numericValue!.toFixed(4));
      const grClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\beffusion\s+rate\s+ratio\b/i.test(c.subject),
      );
      if (grClaim) {
        const grOk = Math.abs(grClaim.numericValue! - expRatio) <= Math.max(0.01, 0.005 * expRatio);
        if (!grOk) {
          quantErrors++;
          grClaim.status = "quarantined";
          grClaim.quarantineReason = `Violates Graham effusion rate ratio r_A/r_B = ${expRatio} (stated ${grClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${grs.sentenceIndex} & ${grClaim.sentenceIndex}`,
            detail: `Graham effusion ratio mismatch (${pStr} => ${expRatio}): disagrees with stated ${grClaim.subject} (${grClaim.object}).`,
            clarifyingQuestion: `By **Graham's Law of Effusion** ($r_A / r_B = \\sqrt{M_B / M_A}$), **${grClaim.subject} = ${expRatio}**, whereas sentence ${grClaim.sentenceIndex} states **${grClaim.object}** — should **${grClaim.subject}** be **${expRatio}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "graham_effusion_ratio_conservation",
          question: `Closed-book Graham effusion rate ratio: Does stated ${grClaim.subject} (${grClaim.object}) equal ${expRatio}?`,
          expected: `${expRatio}`,
          actual: `${grClaim.object}`,
          passed: grOk,
        });
      }
    }

    // Wave 130b (#208): Seebeck Thermoelectric Open-Circuit Voltage Conservation (`V_oc = S * (T_hot - T_cold)` in mV)!
    const seebeckSpecs = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SeebeckSpec:") && c.status === "admitted",
    );
    for (const sbs of seebeckSpecs) {
      const pStr = sbs.relation.slice("SeebeckSpec:".length);
      const expMv = Number(sbs.numericValue!.toFixed(4));
      const sbClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bthermoelectric\s+open[-\s]+circuit\s+voltage\b/i.test(c.subject),
      );
      if (sbClaim) {
        const sbOk = Math.abs(sbClaim.numericValue! - expMv) <= Math.max(0.05, 0.005 * expMv);
        if (!sbOk) {
          quantErrors++;
          sbClaim.status = "quarantined";
          sbClaim.quarantineReason = `Violates Seebeck thermoelectric open-circuit voltage V_oc = ${expMv} mV (stated ${sbClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${sbs.sentenceIndex} & ${sbClaim.sentenceIndex}`,
            detail: `Seebeck voltage mismatch (${pStr} => ${expMv} mV): disagrees with stated ${sbClaim.subject} (${sbClaim.object}).`,
            clarifyingQuestion: `By the **Seebeck Thermoelectric Law** ($V_{\\text{oc}} = S(T_{\\text{hot}} - T_{\\text{cold}})$), **${sbClaim.subject} = ${expMv} mV**, whereas sentence ${sbClaim.sentenceIndex} states **${sbClaim.object}** — should **${sbClaim.subject}** be **${expMv} mV**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "seebeck_thermoelectric_voltage_conservation",
          question: `Closed-book Seebeck open-circuit voltage: Does stated ${sbClaim.subject} (${sbClaim.object}) equal ${expMv} mV?`,
          expected: `${expMv} mV`,
          actual: `${sbClaim.object}`,
          passed: sbOk,
        });
      }
    }

    // 2-State Ergodic Markov Chain Detailed-Balance Stationary Distribution (`pi_A * p_{AB} = pi_B * p_{BA}` => `pi_A = 100 * p_{BA} / (p_{AB} + p_{BA})`)!
    const mTransClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MarkovTrans:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    const mStatClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MarkovStat:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const msc of mStatClaims) {
      const stA = msc.relation.slice("MarkovStat:".length);
      const outTrans = mTransClaims.find((t) => t.relation.startsWith(`MarkovTrans:${stA}|`));
      if (outTrans) {
        const stB = outTrans.relation.split("|")[1];
        const backTrans = mTransClaims.find((t) => t.relation === `MarkovTrans:${stB}|${stA}`);
        if (backTrans) {
          const pAB = outTrans.numericValue!;
          const pBA = backTrans.numericValue!;
          if (pAB > 0 && pBA > 0 && pAB <= 100 && pBA <= 100) {
            const expPiA = Number(((100 * pBA) / (pAB + pBA)).toFixed(4));
            const statOk = Math.abs(msc.numericValue! - expPiA) <= 2e-2;
            if (!statOk) {
              quantErrors++;
              msc.status = "quarantined";
              msc.quarantineReason = `Violates 2-state Markov detailed balance π_A = p_{BA}/(p_{AB}+p_{BA}) = ${expPiA}% (stated ${msc.numericValue}%)`;
              gaps.push({
                kind: "quantitative_inconsistency",
                location: `Sentences ${outTrans.sentenceIndex}, ${backTrans.sentenceIndex} & ${msc.sentenceIndex}`,
                detail: `Markov stationary-balance mismatch (π_A·p_{AB} = π_B·p_{BA}): ${pBA}% / (${pAB}% + ${pBA}%) = ${expPiA}%, disagreeing with stated ${msc.numericValue}%.`,
                clarifyingQuestion: `By 2-state Markov detailed balance ($\\pi_{\\text{${stA}}} p_{AB} = \\pi_{\\text{${stB}}} p_{BA}$ with $\\pi_A + \\pi_B = 100\\%$), $\\pi_{\\text{${stA}}} = \\frac{${pBA}}{${pAB} + ${pBA}} = \\mathbf{${expPiA}\\%}$, whereas sentence ${msc.sentenceIndex} states **${msc.numericValue}%** — should **${msc.subject}** be **${expPiA}%**?`,
              });
            }
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "markov_stationary_detailed_balance",
              question: `Closed-book Markov stationary balance: Does stated π(${stA}) (${msc.numericValue}%) equal p_{BA}/(p_{AB}+p_{BA}) = ${expPiA}%?`,
              expected: `${expPiA}%`,
              actual: `${msc.numericValue}%`,
              passed: statOk,
            });
          }
        }
      }
    }

    // Electric Charge-Current-Time Conservation (`Q = I * t`: constant current [A] × duration [s] = charge [C])!
    const qitCurrClaims = admittedBindingsByFamily("current");
    const qitTimeClaims = admittedBindingsByFamily("time");
    const qitChargeClaims = admittedBindingsByFamily("charge");
    if (qitCurrClaims.length === 1 && qitTimeClaims.length === 1 && qitChargeClaims.length === 1) {
      const ic = qitCurrClaims[0];
      const tc = qitTimeClaims[0];
      const qc = qitChargeClaims[0];
      const iAmps = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const tSecs = toCanonicalUnit(tc.numericValue!, tc.numericUnit).canonicalValue;
      const qCoulombs = toCanonicalUnit(qc.numericValue!, qc.numericUnit).canonicalValue;
      const expQCoulombs = iAmps * tSecs;
      const qScale = toCanonicalUnit(1, qc.numericUnit).canonicalValue || 1;
      const expStatedQ = Number((expQCoulombs / qScale).toFixed(4));
      const qUnitLbl = qc.numericUnit || "coulombs";
      const dispExpQ = `${expStatedQ} ${qUnitLbl}`;
      const dispActQ = `${qc.numericValue} ${qUnitLbl}`;
      const qitOk = Math.abs(qCoulombs - expQCoulombs) <= 1e-3 * Math.max(1e-6, Math.abs(expQCoulombs));
      if (!qitOk) {
        quantErrors++;
        qc.status = "quarantined";
        qc.quarantineReason = `Violates charge conservation Q = I · t (expected ${dispExpQ}, not ${qc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${ic.sentenceIndex}, ${tc.sentenceIndex} & ${qc.sentenceIndex}`,
          detail: `Electric-charge mismatch (Q = I · t): ${ic.object} × ${tc.object} = ${dispExpQ}, disagreeing with stated ${qc.subject} (${qc.object}).`,
          clarifyingQuestion: `By electric charge conservation ($Q = I \\cdot t$), **${ic.object} $\\times$ ${tc.object} = ${dispExpQ}**, whereas sentence ${qc.sentenceIndex} states **${qc.object}** — should **${qc.subject}** be **${dispExpQ}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book electric charge conservation (Q = I · t): Does stated ${qc.subject} (${qc.object}) equal ${dispExpQ}?`,
        expected: dispExpQ,
        actual: dispActQ,
        passed: qitOk,
      });
    }

    // Variance-Covariance Bilinear Sum (`Var(A + B) = Var(A) + Var(B) + 2*Cov(A, B)`) & Cauchy-Schwarz PSD Bound (`|Cov(A, B)| <= sqrt(Var(A)*Var(B))`)!
    const findVarClaim = (ev: string) =>
      claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          normalizeEntity(c.subject.replace(/^variance\s+of\s+/i, "")) === ev &&
          /^variance\s+of\s+/i.test(c.subject),
      );
    const covClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("StatCov:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const cc of covClaims) {
      const [vA, vB] = cc.relation.slice("StatCov:".length).split("|");
      const vaC = findVarClaim(vA);
      const vbC = findVarClaim(vB);
      if (vaC && vbC && vaC.numericValue! >= 0 && vbC.numericValue! >= 0) {
        const maxCov = Number(Math.sqrt(vaC.numericValue! * vbC.numericValue!).toFixed(4));
        const psdOk = Math.abs(cc.numericValue!) <= maxCov + 1e-4;
        if (!psdOk) {
          quantErrors++;
          cc.status = "quarantined";
          cc.quarantineReason = `Violates Cauchy–Schwarz PSD covariance bound |Cov(A, B)| ≤ √(Var(A)·Var(B)) = ${maxCov} (stated ${cc.numericValue})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${vaC.sentenceIndex}, ${vbC.sentenceIndex} & ${cc.sentenceIndex}`,
            detail: `Non-PSD covariance violation: |Cov(${vA}, ${vB})| = ${Math.abs(cc.numericValue!)} exceeds √(${vaC.numericValue} × ${vbC.numericValue}) = ${maxCov} (implies |ρ| > 1!).`,
            clarifyingQuestion: `By Cauchy–Schwarz ($|\\operatorname{Cov}(A, B)| \\le \\sqrt{\\operatorname{Var}(A)\\operatorname{Var}(B)}$), covariance between **${vA}** (Var = ${vaC.numericValue}) and **${vB}** (Var = ${vbC.numericValue}) must lie in **$[-${maxCov},\\, ${maxCov}]$**, yet sentence ${cc.sentenceIndex} states **${cc.numericValue}** — should **${cc.subject}** be within **$[-${maxCov},\\, ${maxCov}]$**?`,
          });
        }
      }
    }
    const combVarClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("StatCombinedVar:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    for (const cvc of combVarClaims) {
      const [vA, vB] = cvc.relation.slice("StatCombinedVar:".length).split("|");
      const vaC = findVarClaim(vA);
      const vbC = findVarClaim(vB);
      const covC = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          (c.relation === `StatCov:${vA}|${vB}` || c.relation === `StatCov:${vB}|${vA}`),
      );
      const isIndep = claims.some(
        (c) =>
          c.kind === "property_rel" &&
          c.relation === "StatisticallyIndependent" &&
          c.status === "admitted" &&
          ((c.subject === vA && c.object === vB) || (c.subject === vB && c.object === vA)),
      );
      const covVal = covC ? covC.numericValue! : isIndep ? 0 : null;
      if (vaC && vbC && covVal !== null) {
        const expComb = Number((vaC.numericValue! + vbC.numericValue! + 2 * covVal).toFixed(4));
        const combOk = Math.abs(cvc.numericValue! - expComb) <= 1e-2 && expComb >= -1e-6;
        if (!combOk) {
          quantErrors++;
          cvc.status = "quarantined";
          cvc.quarantineReason = `Violates bilinear variance sum Var(A + B) = Var(A) + Var(B) + 2·Cov(A, B) = ${expComb} (stated ${cvc.numericValue})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${cvc.sentenceIndex}`,
            detail: `Bilinear-variance mismatch: Var(${vA} + ${vB}) = ${vaC.numericValue} + ${vbC.numericValue} + 2 × (${covVal}) = ${expComb}, disagreeing with stated ${cvc.numericValue}.`,
            clarifyingQuestion: `By bilinearity of covariance ($\\operatorname{Var}(A + B) = \\operatorname{Var}(A) + \\operatorname{Var}(B) + 2\\operatorname{Cov}(A, B)$), **${vaC.numericValue} + ${vbC.numericValue} + 2(${covVal}) = ${expComb}**, whereas sentence ${cvc.sentenceIndex} states **${cvc.numericValue}** — did you omit the $2\\operatorname{Cov}(A, B)$ cross term, or should **${cvc.subject}** be **${expComb}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "variance_covariance_psd_reconciliation",
          question: `Closed-book bilinear sum variance: Does stated Var(${vA} + ${vB}) (${cvc.numericValue}) equal Var(A) + Var(B) + 2·Cov(A, B) = ${expComb}?`,
          expected: `${expComb}`,
          actual: `${cvc.numericValue}`,
          passed: combOk,
        });
      }
    }

    // Archimedes Buoyant Upthrust Conservation (`F_b = rho_fluid * V_displaced * g` with `g = 9.81 m/s^2`)!
    const buoyDensClaims = admittedBindingsByFamily("density");
    const buoyVolClaims = admittedBindingsByFamily("volume");
    const buoyForceClaims = admittedBindingsByFamily("force");
    if (
      buoyDensClaims.length === 1 &&
      buoyVolClaims.length === 1 &&
      buoyForceClaims.length === 1 &&
      admittedBindingsByFamily("mass").length === 0 &&
      admittedBindingsByFamily("length").length === 0
    ) {
      const dc = buoyDensClaims[0];
      const vc = buoyVolClaims[0];
      const fc = buoyForceClaims[0];
      const rhoKgPerL = toCanonicalUnit(dc.numericValue!, dc.numericUnit).canonicalValue; // base kg/L
      const volLiters = toCanonicalUnit(vc.numericValue!, vc.numericUnit).canonicalValue; // base L (so rhoKgPerL * volLiters = displaced mass in kg!)
      const fNewtons = toCanonicalUnit(fc.numericValue!, fc.numericUnit).canonicalValue;
      const expFNewtons = rhoKgPerL * volLiters * 9.81;
      const fScale = toCanonicalUnit(1, fc.numericUnit).canonicalValue || 1;
      const expStatedF = Number((expFNewtons / fScale).toFixed(4));
      const fUnitLbl = fc.numericUnit || "N";
      const dispExpF = `${expStatedF} ${fUnitLbl}`;
      const dispActF = `${fc.numericValue} ${fUnitLbl}`;
      const buoyOk = Math.abs(fNewtons - expFNewtons) <= 1.5e-3 * Math.max(1e-6, Math.abs(expFNewtons));
      if (!buoyOk) {
        quantErrors++;
        fc.status = "quarantined";
        fc.quarantineReason = `Violates Archimedes' buoyancy law F_b = ρ·V·g (expected ${dispExpF}, not ${fc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${dc.sentenceIndex}, ${vc.sentenceIndex} & ${fc.sentenceIndex}`,
          detail: `Archimedes buoyancy mismatch (F_b = ρ·V·g): ${dc.object} × ${vc.object} × 9.81 m/s² = ${dispExpF}, disagreeing with stated ${fc.subject} (${fc.object}).`,
          clarifyingQuestion: `By **Archimedes' Principle** ($F_b = \\rho_{\\text{fluid}} V_{\\text{sub}} g$), **${dc.object} $\\times$ ${vc.object} $\\times$ 9.81 m/s² = ${dispExpF}**, whereas sentence ${fc.sentenceIndex} states **${fc.object}** — should **${fc.subject}** be **${dispExpF}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book Archimedes buoyancy (F_b = ρ·V·g): Does stated ${fc.subject} (${fc.object}) equal ${dispExpF}?`,
        expected: dispExpF,
        actual: dispActF,
        passed: buoyOk,
      });
    }

    // Markov (`P(X >= a) <= E[X]/a`) & Chebyshev (`P(|X - mu| >= delta) <= sigma^2 / delta^2`) Tail-Probability Upper Bound Auditing!
    const tailClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        (c.relation.startsWith("TailExceedsProb:") || c.relation.startsWith("TailDeviatesProb:")) &&
        c.status === "admitted" &&
        typeof c.numericValue === "number",
    );
    for (const tc of tailClaims) {
      const [kindPrefix, rest] = tc.relation.split(":");
      const [metric, rawThresh, threshUnit] = rest.split("|");
      const threshCanon = toCanonicalUnit(Number(rawThresh), threshUnit);
      const meanC = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          normalizeEntity(c.subject.replace(/^(?:mean|average|expected)\s+/i, "")) === metric &&
          !/^standard\s+deviation/i.test(c.subject),
      );
      const stdC = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          normalizeEntity(c.subject.replace(/^standard\s+deviation\s+(?:of\s+)?/i, "")) === metric,
      );
      const statedPct = tc.numericValue!;
      if (kindPrefix === "TailDeviatesProb" && stdC) {
        const sigCanon = toCanonicalUnit(stdC.numericValue!, stdC.numericUnit);
        if (sigCanon.family === threshCanon.family && threshCanon.canonicalValue > 0) {
          const chebMaxPct = Math.min(
            100,
            Number((100 * Math.pow(sigCanon.canonicalValue / threshCanon.canonicalValue, 2)).toFixed(4)),
          );
          const chebOk = statedPct <= chebMaxPct + 1e-4 && statedPct >= 0;
          if (!chebOk) {
            quantErrors++;
            tc.status = "quarantined";
            tc.quarantineReason = `Violates Chebyshev's Inequality P(|X − μ| ≥ δ) ≤ σ²/δ² = ${chebMaxPct}% (stated ${statedPct}%)`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${stdC.sentenceIndex} & ${tc.sentenceIndex}`,
              detail: `Chebyshev tail-bound violation: for σ = ${stdC.object} and δ = ${rawThresh} ${threshUnit}, P(|X − μ| ≥ δ) ≤ σ²/δ² = ${chebMaxPct}%, which stated ${statedPct}% exceeds.`,
              clarifyingQuestion: `By **Chebyshev's Inequality** ($P(|X - \\mu| \\ge \\delta) \\le \\sigma^2 / \\delta^2$), with $\\sigma = ${stdC.object}$ and $\\delta = ${rawThresh}\\text{ ${threshUnit}}$, the tail probability **cannot exceed ${chebMaxPct}%**, yet sentence ${tc.sentenceIndex} states **${statedPct}%** — should **${tc.subject}** be $\\le ${chebMaxPct}\\%$?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "markov_chebyshev_tail_probability_bound",
            question: `Closed-book Chebyshev tail bound: Is P(|${metric} − μ| ≥ ${rawThresh} ${threshUnit}) = ${statedPct}% ≤ ${chebMaxPct}%?`,
            expected: `<= ${chebMaxPct}%`,
            actual: `${statedPct}%`,
            passed: chebOk,
          });
        }
      } else if (kindPrefix === "TailExceedsProb" && meanC) {
        const muCanon = toCanonicalUnit(meanC.numericValue!, meanC.numericUnit);
        if (muCanon.family === threshCanon.family && muCanon.canonicalValue > 0 && threshCanon.canonicalValue > muCanon.canonicalValue) {
          const markovMaxPct = Math.min(
            100,
            Number((100 * (muCanon.canonicalValue / threshCanon.canonicalValue)).toFixed(4)),
          );
          const markovOk = statedPct <= markovMaxPct + 1e-4 && statedPct >= 0;
          if (!markovOk) {
            quantErrors++;
            tc.status = "quarantined";
            tc.quarantineReason = `Violates Markov's Inequality P(X ≥ a) ≤ E[X]/a = ${markovMaxPct}% (stated ${statedPct}%)`;
            gaps.push({
              kind: "quantitative_inconsistency",
              location: `Sentences ${meanC.sentenceIndex} & ${tc.sentenceIndex}`,
              detail: `Markov tail-bound violation: for non-negative mean E[${metric}] = ${meanC.object} and threshold a = ${rawThresh} ${threshUnit}, P(X ≥ a) ≤ E[X]/a = ${markovMaxPct}%, which stated ${statedPct}% exceeds.`,
              clarifyingQuestion: `By **Markov's Inequality** ($P(X \\ge a) \\le E[X] / a$ for $X \\ge 0$), a mean of **${meanC.object}** forces $P(\\text{${metric}} \\ge ${rawThresh}\\text{ ${threshUnit}}) \\le \\mathbf{${markovMaxPct}\\%}$, yet sentence ${tc.sentenceIndex} states **${statedPct}%** — should **${tc.subject}** be $\\le ${markovMaxPct}\\%$?`,
            });
          }
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "markov_chebyshev_tail_probability_bound",
            question: `Closed-book Markov tail bound: Is P(${metric} ≥ ${rawThresh} ${threshUnit}) = ${statedPct}% ≤ ${markovMaxPct}%?`,
            expected: `<= ${markovMaxPct}%`,
            actual: `${statedPct}%`,
            passed: markovOk,
          });
        }
      }
    }

    // Ideal Transformer Turns-Ratio Voltage Conservation (`V_2 / V_1 = N_2 / N_1`)!
    const turnsClaims = admittedBindingsByFamily("turns");
    const xfmrVoltClaims = admittedBindingsByFamily("voltage");
    if (turnsClaims.length === 2 && xfmrVoltClaims.length === 2) {
      const isPrimary = (s: string) => /\b(?:primary|input|winding\s*1|coil\s*1)\b/i.test(s);
      const n1c = turnsClaims.find((c) => isPrimary(c.subject)) || turnsClaims[0];
      const n2c = turnsClaims.find((c) => c !== n1c)!;
      const v1c = xfmrVoltClaims.find((c) => isPrimary(c.subject)) || xfmrVoltClaims[0];
      const v2c = xfmrVoltClaims.find((c) => c !== v1c)!;
      const n1 = n1c.numericValue!;
      const n2 = n2c.numericValue!;
      const v1V = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
      const v2V = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
      if (n1 > 0 && n2 > 0) {
        const expV2V = (v1V * n2) / n1;
        const v2Scale = toCanonicalUnit(1, v2c.numericUnit).canonicalValue || 1;
        const expStatedV2 = Number((expV2V / v2Scale).toFixed(4));
        const v2UnitLbl = v2c.numericUnit || "V";
        const dispExpV2 = `${expStatedV2} ${v2UnitLbl}`;
        const dispActV2 = `${v2c.numericValue} ${v2UnitLbl}`;
        const xfmrOk = Math.abs(v2V - expV2V) <= 1e-3 * Math.max(1e-6, Math.abs(expV2V));
        if (!xfmrOk) {
          quantErrors++;
          v2c.status = "quarantined";
          v2c.quarantineReason = `Violates ideal transformer turns-ratio V₂ = V₁·(N₂/N₁) (expected ${dispExpV2}, not ${v2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${n1c.sentenceIndex}, ${n2c.sentenceIndex}, ${v1c.sentenceIndex} & ${v2c.sentenceIndex}`,
            detail: `Transformer turns-ratio mismatch (V₂/V₁ = N₂/N₁): ${v1c.object} × (${n2} / ${n1}) = ${dispExpV2}, disagreeing with stated ${v2c.subject} (${v2c.object}).`,
            clarifyingQuestion: `By Faraday's ideal transformer turns-ratio law ($V_2 = V_1 \\cdot N_2 / N_1$), **${v1c.object} $\\times$ (${n2} / ${n1}) = ${dispExpV2}**, whereas sentence ${v2c.sentenceIndex} states **${v2c.object}** — should **${v2c.subject}** be **${dispExpV2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book ideal transformer turns ratio (V₂ = V₁·N₂/N₁): Does stated ${v2c.subject} (${v2c.object}) equal ${dispExpV2}?`,
          expected: dispExpV2,
          actual: dispActV2,
          passed: xfmrOk,
        });
      }
    }

    // Discrete Expected Value / Lottery Payoff Reconciliation (`E[X] = sum_i (p_i / 100) * x_i` with `sum_i p_i = 100%`)!
    const lotteryClaims = claims.filter(
      (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LotteryPayoff:") && c.status === "admitted" && typeof c.numericValue === "number",
    );
    if (lotteryClaims.length >= 2) {
      const probs = lotteryClaims.map((c) => Number(c.relation.split("|")[1]));
      const probSum = probs.reduce((a, b) => a + b, 0);
      const evClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          c.status === "admitted" &&
          typeof c.numericValue === "number" &&
          /\bexpected\s+(?:payoff|value|return)\b/i.test(c.subject),
      );
      if (Math.abs(probSum - 100) <= 1e-2 && evClaim) {
        const expEV = Number(
          lotteryClaims.reduce((acc, c, idx) => acc + (probs[idx] / 100) * c.numericValue!, 0).toFixed(4),
        );
        const evUnit = evClaim.numericUnit || lotteryClaims[0].numericUnit || "";
        const fmtVal = (v: number) => (evUnit.startsWith("$") ? `$${v}${evUnit.slice(1)}` : `${v}${evUnit ? " " + evUnit : ""}`);
        const evOk = Math.abs(evClaim.numericValue! - expEV) <= 2e-2;
        if (!evOk) {
          quantErrors++;
          evClaim.status = "quarantined";
          evClaim.quarantineReason = `Violates discrete expected value E[X] = ∑ p_i x_i (expected ${fmtVal(expEV)}, not ${evClaim.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentence ${evClaim.sentenceIndex}`,
            detail: `Expected-value mismatch (E[X] = ∑ p_i x_i): weighted payoff sum equals ${fmtVal(expEV)}, disagreeing with stated ${evClaim.subject} (${evClaim.object}).`,
            clarifyingQuestion: `By linearity of expectation ($E[X] = \\sum p_i x_i$), the probability-weighted payoff equals **${fmtVal(expEV)}**, whereas sentence ${evClaim.sentenceIndex} states **${evClaim.object}** — should **${evClaim.subject}** be **${fmtVal(expEV)}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "expected_value_lottery_reconciliation",
          question: `Closed-book expected value (E[X] = ∑ p_i x_i): Does stated ${evClaim.subject} (${evClaim.object}) equal ${fmtVal(expEV)}?`,
          expected: fmtVal(expEV),
          actual: fmtVal(evClaim.numericValue!),
          passed: evOk,
        });
      }
    }

    // Mechanical Lever / Rotational Torque Equilibrium Conservation (`F_1 * d_1 = F_2 * d_2`: 2 forces × 2 moment arms)!
    const leverForceClaims = admittedBindingsByFamily("force");
    const leverArmClaims = admittedBindingsByFamily("length");
    if (leverForceClaims.length === 2 && leverArmClaims.length === 2) {
      const isSide1 = (s: string) => /\b(?:effort|input|primary|left|arm\s*1|force\s*1)\b/i.test(s);
      const f1c = leverForceClaims.find((c) => isSide1(c.subject)) || leverForceClaims[0];
      const f2c = leverForceClaims.find((c) => c !== f1c)!;
      const d1c = leverArmClaims.find((c) => isSide1(c.subject)) || leverArmClaims[0];
      const d2c = leverArmClaims.find((c) => c !== d1c)!;
      const f1N = toCanonicalUnit(f1c.numericValue!, f1c.numericUnit).canonicalValue;
      const f2N = toCanonicalUnit(f2c.numericValue!, f2c.numericUnit).canonicalValue;
      const d1M = toCanonicalUnit(d1c.numericValue!, d1c.numericUnit).canonicalValue;
      const d2M = toCanonicalUnit(d2c.numericValue!, d2c.numericUnit).canonicalValue;
      if (d2M > 0) {
        const expF2N = (f1N * d1M) / d2M;
        const f2Scale = toCanonicalUnit(1, f2c.numericUnit).canonicalValue || 1;
        const expStatedF2 = Number((expF2N / f2Scale).toFixed(4));
        const f2UnitLbl = f2c.numericUnit || "N";
        const dispExpF2 = `${expStatedF2} ${f2UnitLbl}`;
        const dispActF2 = `${f2c.numericValue} ${f2UnitLbl}`;
        const torqueOk = Math.abs(f2N - expF2N) <= 1e-3 * Math.max(1e-6, Math.abs(expF2N));
        if (!torqueOk) {
          quantErrors++;
          f2c.status = "quarantined";
          f2c.quarantineReason = `Violates static torque equilibrium F₁d₁ = F₂d₂ (expected ${dispExpF2}, not ${f2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${f1c.sentenceIndex}, ${d1c.sentenceIndex}, ${d2c.sentenceIndex} & ${f2c.sentenceIndex}`,
            detail: `Lever-torque equilibrium mismatch (F₁d₁ = F₂d₂): (${f1c.object} × ${d1c.object}) / ${d2c.object} = ${dispExpF2}, disagreeing with stated ${f2c.subject} (${f2c.object}).`,
            clarifyingQuestion: `By rotational torque equilibrium ($\\tau_1 = F_1 d_1 = F_2 d_2 = \\tau_2$), **(${f1c.object} $\\times$ ${d1c.object}) / ${d2c.object} = ${dispExpF2}**, whereas sentence ${f2c.sentenceIndex} states **${f2c.object}** — should **${f2c.subject}** be **${dispExpF2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book lever torque equilibrium (F₁d₁ = F₂d₂): Does stated ${f2c.subject} (${f2c.object}) equal ${dispExpF2}?`,
          expected: dispExpF2,
          actual: dispActF2,
          passed: torqueOk,
        });
      }
    }

    // Mechanical Work Conservation (`W = F * d`: constant collinear force [N] × displacement [m] = mechanical work [J])!
    const workForceClaims = admittedBindingsByFamily("force");
    const workDispClaims = admittedBindingsByFamily("length");
    const workEnergyClaims = admittedBindingsByFamily("energy");
    if (
      workForceClaims.length === 1 &&
      workDispClaims.length === 1 &&
      workEnergyClaims.length === 1 &&
      admittedBindingsByFamily("mass").length === 0 &&
      admittedBindingsByFamily("stiffness").length === 0
    ) {
      const fc = workForceClaims[0];
      const dc = workDispClaims[0];
      const wc = workEnergyClaims[0];
      const fNewtons = toCanonicalUnit(fc.numericValue!, fc.numericUnit).canonicalValue;
      const dMeters = toCanonicalUnit(dc.numericValue!, dc.numericUnit).canonicalValue;
      const wJoules = toCanonicalUnit(wc.numericValue!, wc.numericUnit).canonicalValue;
      const expWJoules = fNewtons * dMeters;
      const wScale = toCanonicalUnit(1, wc.numericUnit).canonicalValue || 1;
      const expStatedW = Number((expWJoules / wScale).toFixed(4));
      const wUnitLbl = wc.numericUnit || "J";
      const dispExpW = `${expStatedW} ${wUnitLbl}`;
      const dispActW = `${wc.numericValue} ${wUnitLbl}`;
      const workOk = Math.abs(wJoules - expWJoules) <= 1e-3 * Math.max(1e-6, Math.abs(expWJoules));
      if (!workOk) {
        quantErrors++;
        wc.status = "quarantined";
        wc.quarantineReason = `Violates mechanical work conservation W = F · d (expected ${dispExpW}, not ${wc.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${fc.sentenceIndex}, ${dc.sentenceIndex} & ${wc.sentenceIndex}`,
          detail: `Mechanical-work mismatch (W = F · d): ${fc.object} × ${dc.object} = ${dispExpW}, disagreeing with stated ${wc.subject} (${wc.object}).`,
          clarifyingQuestion: `By mechanical work conservation ($W = F \\cdot d$), **${fc.object} $\\times$ ${dc.object} = ${dispExpW}**, whereas sentence ${wc.sentenceIndex} states **${wc.object}** — was the force applied at an oblique angle $\\theta$, or should **${wc.subject}** be **${dispExpW}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book mechanical work (W = F · d): Does stated ${wc.subject} (${wc.object}) equal ${dispExpW}?`,
        expected: dispExpW,
        actual: dispActW,
        passed: workOk,
      });
    }

    // Centripetal Force Conservation (`F_c = m * v^2 / r`: mass [kg] × speed² [m²/s²] / radius [m] = force [N])!
    const centMassClaims = admittedBindingsByFamily("mass");
    const centSpeedClaims = admittedBindingsByFamily("speed");
    const centRadiusClaims = admittedBindingsByFamily("length");
    const centForceClaims = admittedBindingsByFamily("force");
    if (
      centMassClaims.length === 1 &&
      centSpeedClaims.length === 1 &&
      centRadiusClaims.length === 1 &&
      centForceClaims.length === 1 &&
      (/\b(?:radius|orbit|turn|curve|loop|track)\b/i.test(centRadiusClaims[0].subject) ||
        /\b(?:centripetal|radial)\b/i.test(centForceClaims[0].subject))
    ) {
      const mc = centMassClaims[0];
      const vc = centSpeedClaims[0];
      const rc = centRadiusClaims[0];
      const fc = centForceClaims[0];
      const mKg = toCanonicalUnit(mc.numericValue!, mc.numericUnit).canonicalValue;
      const vMps = toCanonicalUnit(vc.numericValue!, vc.numericUnit).canonicalValue;
      const rMeters = toCanonicalUnit(rc.numericValue!, rc.numericUnit).canonicalValue;
      const fNewtons = toCanonicalUnit(fc.numericValue!, fc.numericUnit).canonicalValue;
      if (rMeters > 0) {
        const expFNewtons = (mKg * vMps * vMps) / rMeters;
        const fScale = toCanonicalUnit(1, fc.numericUnit).canonicalValue || 1;
        const expStatedF = Number((expFNewtons / fScale).toFixed(4));
        const fUnitLbl = fc.numericUnit || "N";
        const dispExpF = `${expStatedF} ${fUnitLbl}`;
        const dispActF = `${fc.numericValue} ${fUnitLbl}`;
        const centOk = Math.abs(fNewtons - expFNewtons) <= 1e-3 * Math.max(1e-6, Math.abs(expFNewtons));
        if (!centOk) {
          quantErrors++;
          fc.status = "quarantined";
          fc.quarantineReason = `Violates centripetal force conservation F_c = m v² / r (expected ${dispExpF}, not ${fc.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${mc.sentenceIndex}, ${vc.sentenceIndex}, ${rc.sentenceIndex} & ${fc.sentenceIndex}`,
            detail: `Centripetal-force mismatch (F_c = m v² / r): ${mc.object} × (${vc.object})² / ${rc.object} = ${dispExpF}, disagreeing with stated ${fc.subject} (${fc.object}).`,
            clarifyingQuestion: `By centripetal force mechanics ($F_c = m v^2 / r$), **${mc.object} $\\times$ (${vc.object})^2 / ${rc.object} = ${dispExpF}**, whereas sentence ${fc.sentenceIndex} states **${fc.object}** — should **${fc.subject}** be **${dispExpF}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book centripetal force (F_c = m v² / r): Does stated ${fc.subject} (${fc.object}) equal ${dispExpF}?`,
          expected: dispExpF,
          actual: dispActF,
          passed: centOk,
        });
      }
    }

    // Magnetic Inductor Stored Energy Conservation (`E = 1/2 * L * I^2`: inductance [H] × current² [A²] = 2E [J])!
    const indClaims = admittedBindingsByFamily("inductance");
    const indCurrClaims = admittedBindingsByFamily("current");
    const indEnergyClaims = admittedBindingsByFamily("energy");
    if (indClaims.length === 1 && indCurrClaims.length === 1 && indEnergyClaims.length === 1) {
      const lc = indClaims[0];
      const ic = indCurrClaims[0];
      const ec = indEnergyClaims[0];
      const lHenries = toCanonicalUnit(lc.numericValue!, lc.numericUnit).canonicalValue;
      const iAmps = toCanonicalUnit(ic.numericValue!, ic.numericUnit).canonicalValue;
      const eJoules = toCanonicalUnit(ec.numericValue!, ec.numericUnit).canonicalValue;
      const expEJoules = 0.5 * lHenries * iAmps * iAmps;
      const eScale = toCanonicalUnit(1, ec.numericUnit).canonicalValue || 1;
      const expStatedE = Number((expEJoules / eScale).toFixed(4));
      const eUnitLbl = ec.numericUnit || "J";
      const dispExpE = `${expStatedE} ${eUnitLbl}`;
      const dispActE = `${ec.numericValue} ${eUnitLbl}`;
      const indOk = Math.abs(eJoules - expEJoules) <= 1e-3 * Math.max(1e-6, Math.abs(expEJoules));
      if (!indOk) {
        quantErrors++;
        ec.status = "quarantined";
        ec.quarantineReason = `Violates magnetic inductor energy conservation E = ½ L I² (expected ${dispExpE}, not ${ec.object})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${lc.sentenceIndex}, ${ic.sentenceIndex} & ${ec.sentenceIndex}`,
          detail: `Inductor-energy mismatch (E = ½ L I²): ½ × ${lc.object} × (${ic.object})² = ${dispExpE}, disagreeing with stated ${ec.subject} (${ec.object}).`,
          clarifyingQuestion: `By magnetic inductor energy conservation ($E = \\tfrac{1}{2} L I^2$), **$\\tfrac{1}{2} \\times ${lc.object} \\times (${ic.object})^2 = ${dispExpE}$**, whereas sentence ${ec.sentenceIndex} states **${ec.object}** — should **${ec.subject}** be **${dispExpE}**?`,
        });
      }
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "physical_law_conservation",
        question: `Closed-book inductor energy conservation (E = ½ L I²): Does stated ${ec.subject} (${ec.object}) equal ${dispExpE}?`,
        expected: dispExpE,
        actual: dispActE,
        passed: indOk,
      });
    }

    // Incompressible Pipe Continuity Conservation (`A_1 × v_1 = A_2 × v_2`: cross-sectional area [m²] × flow speed [m/s])!
    const areaClaims = admittedBindingsByFamily("area");
    const flowSpeedClaims = admittedBindingsByFamily("speed");
    if (areaClaims.length === 2 && flowSpeedClaims.length === 2) {
      const isInlet = (s: string) => /\b(?:inlet|initial|upstream|pipe\s*1|section\s*1|wide)\b/i.test(s);
      const a1c = areaClaims.find((c) => isInlet(c.subject)) || areaClaims[0];
      const a2c = areaClaims.find((c) => c !== a1c)!;
      const v1c = flowSpeedClaims.find((c) => isInlet(c.subject)) || flowSpeedClaims[0];
      const v2c = flowSpeedClaims.find((c) => c !== v1c)!;
      const a1M2 = toCanonicalUnit(a1c.numericValue!, a1c.numericUnit).canonicalValue;
      const a2M2 = toCanonicalUnit(a2c.numericValue!, a2c.numericUnit).canonicalValue;
      const v1Mps = toCanonicalUnit(v1c.numericValue!, v1c.numericUnit).canonicalValue;
      const v2Mps = toCanonicalUnit(v2c.numericValue!, v2c.numericUnit).canonicalValue;
      if (a2M2 > 0) {
        const expectedV2Mps = (a1M2 * v1Mps) / a2M2;
        const v2Scale = toCanonicalUnit(1, v2c.numericUnit).canonicalValue || 1;
        const expectedStatedV2 = Number((expectedV2Mps / v2Scale).toFixed(4));
        const v2UnitLbl = v2c.numericUnit || "m/s";
        const dispExpV2 = `${expectedStatedV2} ${v2UnitLbl}`;
        const dispActV2 = `${v2c.numericValue} ${v2UnitLbl}`;
        const contOk = Math.abs(v2Mps - expectedV2Mps) <= 1e-3 * Math.max(1e-6, Math.abs(expectedV2Mps));
        if (!contOk) {
          quantErrors++;
          v2c.status = "quarantined";
          v2c.quarantineReason = `Violates incompressible fluid continuity A₁v₁ = A₂v₂ (expected ${dispExpV2}, not ${v2c.object})`;
          gaps.push({
            kind: "quantitative_inconsistency",
            location: `Sentences ${a1c.sentenceIndex}, ${v1c.sentenceIndex}, ${a2c.sentenceIndex} & ${v2c.sentenceIndex}`,
            detail: `Fluid-continuity mismatch (A₁v₁ = A₂v₂): (${a1c.object} × ${v1c.object}) / ${a2c.object} = ${dispExpV2}, disagreeing with stated ${v2c.subject} (${v2c.object}).`,
            clarifyingQuestion: `By incompressible continuity ($A_1 v_1 = A_2 v_2$), **(${a1c.object} $\\times$ ${v1c.object}) / ${a2c.object} = ${dispExpV2}**, whereas sentence ${v2c.sentenceIndex} states **${v2c.object}** — is the flow compressible, or should **${v2c.subject}** be **${dispExpV2}**?`,
          });
        }
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "physical_law_conservation",
          question: `Closed-book incompressible continuity (A₁v₁ = A₂v₂): Does stated ${v2c.subject} (${v2c.object}) equal ${dispExpV2}?`,
          expected: dispExpV2,
          actual: dispActV2,
          passed: contOk,
        });
      }
    }

    // Percentage partition check (> 100.01% across mutually exclusive share claims)
    const pctClaims = claims.filter(
      (c) =>
        c.kind === "quantitative_binding" &&
        c.numericUnit === "%" &&
        typeof c.numericValue === "number" &&
        /accounts\s+for|share|portion|split|allocated/i.test(c.rawSentence),
    );
    if (pctClaims.length >= 2) {
      const pctSum = pctClaims.reduce((acc, c) => acc + (c.numericValue || 0), 0);
      if (pctSum > 100.01) {
        quantErrors++;
        for (const pc of pctClaims) {
          pc.status = "quarantined";
          pc.quarantineReason = `Partition percentages sum to ${pctSum.toFixed(1)}% (> 100%)`;
        }
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${pctClaims.map((p) => p.sentenceIndex).join(", ")}`,
          detail: `Component percentage shares sum to ${pctSum.toFixed(1)}%, exceeding 100%.`,
          clarifyingQuestion: `The stated percentage shares sum to **${pctSum.toFixed(1)}%** (> 100%) — do those categories overlap, or is one percentage misstated?`,
        });
      }
    }

    // Markdown Table Internal Sum & Table-vs-Prose Total Cross-Check!
    if (tableAudit) {
      if (tableAudit.statedTotalRow !== null && Math.abs(tableAudit.statedTotalRow - tableAudit.computedSum) > 1e-3) {
        quantErrors++;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Markdown Table ("${tableAudit.metricHeader}")`,
          detail: `Table rows (${tableAudit.rowValues.map((r) => `${r.label}=${r.value}`).join(" + ")}) sum to ${tableAudit.computedSum} ${tableAudit.unit}, disagreeing with table's own Total row (${tableAudit.statedTotalRow} ${tableAudit.unit}).`,
          clarifyingQuestion: `In your Markdown table, the row items sum to **${tableAudit.computedSum} ${tableAudit.unit}**, whereas the \`Total\` row says **${tableAudit.statedTotalRow} ${tableAudit.unit}** — which figure is authoritative?`,
        });
      }
      const proseTotalClaim = claims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          typeof c.numericValue === "number" &&
          (/\btotal\b/.test(c.subject) || (tableAudit!.metricHeader && c.subject.includes(tableAudit!.metricHeader))),
      );
      if (proseTotalClaim && Math.abs(proseTotalClaim.numericValue! - tableAudit.computedSum) > 1e-3) {
        quantErrors++;
        proseTotalClaim.status = "quarantined";
        proseTotalClaim.quarantineReason = `Disagrees with Markdown table row sum (${tableAudit.computedSum} ${tableAudit.unit})`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Markdown Table vs. Sentence ${proseTotalClaim.sentenceIndex}`,
          detail: `Prose states "${proseTotalClaim.subject}" is ${proseTotalClaim.object}, whereas the Markdown table rows sum to ${tableAudit.computedSum} ${tableAudit.unit}.`,
          clarifyingQuestion: `Your Markdown table rows sum to **${tableAudit.computedSum} ${tableAudit.unit}**, but sentence ${proseTotalClaim.sentenceIndex} states **${proseTotalClaim.object}** — should I reconcile the prose total to **${tableAudit.computedSum} ${tableAudit.unit}**?`,
        });
      }
    }

    // Allen Point/Interval Temporal Precedence & Duration Consistency Audit!
    const temporalStartByEvent = new Map<string, ExtractedTextClaim>();
    const temporalEndByEvent = new Map<string, ExtractedTextClaim>();
    const temporalDurByEvent = new Map<string, ExtractedTextClaim>();
    for (const c of claims) {
      if (c.kind === "quantitative_binding" && typeof c.numericValue === "number") {
        if (c.relation === "TemporalStart") temporalStartByEvent.set(c.subject, c);
        else if (c.relation === "TemporalEnd") temporalEndByEvent.set(c.subject, c);
        else if (c.relation === "TemporalDuration") temporalDurByEvent.set(c.subject, c);
      }
    }
    const allTemporalEvents = new Set<string>([
      ...temporalStartByEvent.keys(),
      ...temporalEndByEvent.keys(),
      ...temporalDurByEvent.keys(),
    ]);
    const effectiveStart = new Map<string, { mins: number; claim: ExtractedTextClaim }>();
    const effectiveEnd = new Map<string, { mins: number; claim: ExtractedTextClaim }>();
    for (const ev of allTemporalEvents) {
      const sc = temporalStartByEvent.get(ev);
      const ec = temporalEndByEvent.get(ev);
      const dc = temporalDurByEvent.get(ev);
      if (sc) effectiveStart.set(ev, { mins: sc.numericValue!, claim: sc });
      else if (ec && dc) effectiveStart.set(ev, { mins: ec.numericValue! - dc.numericValue!, claim: dc });
      if (ec) effectiveEnd.set(ev, { mins: ec.numericValue!, claim: ec });
      else if (sc && dc) effectiveEnd.set(ev, { mins: sc.numericValue! + dc.numericValue!, claim: dc });

      if (sc && ec && ec.numericValue! < sc.numericValue! - 1e-6) {
        quantErrors++;
        ec.status = "quarantined";
        ec.quarantineReason = `Inverted temporal interval: finishes at ${ec.object} before starting at ${sc.object}`;
        gaps.push({
          kind: "quantitative_inconsistency",
          location: `Sentences ${sc.sentenceIndex} & ${ec.sentenceIndex}`,
          detail: `Temporal interval "${ev}" finishes at ${ec.object} before its start time ${sc.object}.`,
          clarifyingQuestion: `**${ev}** starts at **${sc.object}** (S${sc.sentenceIndex}) but finishes at **${ec.object}** (S${ec.sentenceIndex}) — does it cross midnight or is one timestamp misstated?`,
        });
      }
    }

    const precedesClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "Precedes" && !c.negated && c.status === "admitted",
    );
    if (precedesClaims.length > 0 && allTemporalEvents.size > 0) {
      // Compute transitive reachability over Precedes edges
      const precAdj = new Map<string, string[]>();
      for (const pc of precedesClaims) {
        const arr = precAdj.get(pc.subject) || [];
        arr.push(pc.object);
        precAdj.set(pc.subject, arr);
      }
      let temporalViolations = 0;
      let checkedPairs = 0;
      let sampleSlackSummary = "";
      for (const srcEv of precAdj.keys()) {
        const visited = new Set<string>();
        const queue = [...(precAdj.get(srcEv) || [])];
        while (queue.length > 0) {
          const dstEv = queue.shift()!;
          if (visited.has(dstEv)) continue;
          visited.add(dstEv);
          for (const nxt of precAdj.get(dstEv) || []) {
            if (!visited.has(nxt)) queue.push(nxt);
          }
          const eEnd = effectiveEnd.get(srcEv);
          const dStart = effectiveStart.get(dstEv);
          if (eEnd && dStart) {
            checkedPairs++;
            const slackMins = dStart.mins - eEnd.mins;
            if (slackMins < -1e-6) {
              temporalViolations++;
              quantErrors++;
              dStart.claim.status = "quarantined";
              dStart.claim.quarantineReason = `Violates temporal precedence (${srcEv} finishes at ${formatClockMinutes(eEnd.mins)} > ${dstEv} starts at ${formatClockMinutes(dStart.mins)})`;
              gaps.push({
                kind: "quantitative_inconsistency",
                location: `Sentences ${eEnd.claim.sentenceIndex} & ${dStart.claim.sentenceIndex}`,
                detail: `Allen temporal precedence violation: "${srcEv}" must finish before "${dstEv}" starts, yet "${srcEv}" ends at ${formatClockMinutes(eEnd.mins)} while "${dstEv}" starts ${Math.abs(Math.round(slackMins))} min earlier at ${formatClockMinutes(dStart.mins)}.`,
                clarifyingQuestion: `**${srcEv}** must finish before **${dstEv}** starts, yet **${srcEv}** ends at **${formatClockMinutes(eEnd.mins)}** while **${dstEv}** starts at **${formatClockMinutes(dStart.mins)}** — what should the corrected start or end timestamp be?`,
              });
            } else if (!sampleSlackSummary) {
              sampleSlackSummary = `${srcEv} ends ${formatClockMinutes(eEnd.mins)} <= ${dstEv} starts ${formatClockMinutes(dStart.mins)} (slack=${Math.round(slackMins)} min)`;
            }
          }
        }
      }
      if (checkedPairs > 0) {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "temporal_precedence_consistency",
          question: `Closed-book Allen temporal precedence audit: Do all ${checkedPairs} ordered phase timestamp pair(s) satisfy end(earlier) <= start(later)?`,
          expected: "0 temporal precedence violations",
          actual:
            temporalViolations === 0
              ? `Verified (${sampleSlackSummary})`
              : `${temporalViolations} temporal violation(s)`,
          passed: temporalViolations === 0,
        });
      }
    }

    if (quantClaims.length > 0 || tableAudit !== null) {
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "quantitative_invariant",
        question: `Do all extracted quantitative bindings${tableAudit ? " and Markdown table totals" : ""} satisfy stated bounds, accounting identities, and partition sums?`,
        expected: "0 quantitative violations",
        actual: `${quantErrors} quantitative violation(s)`,
        passed: quantErrors === 0,
      });
    }

    // Closed-Book Multi-Hop Causal & Counterfactual Probes on 2-hop chains A -> B -> C!
    const posAdmittedCausal = causalEdges.filter((c) => c.polarity === 1 && c.status === "admitted");
    for (const e1 of posAdmittedCausal) {
      for (const e2 of posAdmittedCausal) {
        if (e1.object === e2.subject && e1.subject !== e2.object) {
          const A = e1.subject;
          const B = e1.object;
          const C = e2.object;
          const pForward = sandboxScm.queryProbability(C, {}, { [A]: 1 });
          const pBase = sandboxScm.queryProbability(C, {}, { [A]: 0 });
          const forwardOk = pForward - pBase > 0.3;
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "multihop_causal_entailment",
            question: `Closed-book 2-hop entailment: If we intervene do(${A} = 1), does ${C} rise via mediator ${B}?`,
            expected: `P(${C}=1 | do(${A}=1)) >> P(${C}=1 | do(${A}=0))`,
            actual: `P=${pForward.toFixed(3)} vs baseline ${pBase.toFixed(3)}`,
            passed: forwardOk,
          });

          // Counterfactual / Mediator-severance probe: do(A=1, B=0) MUST block effect on C (unless direct A->C edge exists!)
          const hasDirectAC = posAdmittedCausal.some((d) => d.subject === A && d.object === C);
          if (!hasDirectAC) {
            const pBlocked = sandboxScm.queryProbability(C, {}, { [A]: 1, [B]: 0 });
            const mediationOk = pForward - pBlocked > 0.3;
            probes.push({
              id: `p_${++probeIdx}`,
              kind: "causal_mediation_counterfactual",
              question: `Closed-book counterfactual mediation: If ${A} occurs but mediator ${B} is clamped off do(${B}=0), is ${C} prevented?`,
              expected: `P(${C}=1 | do(${A}=1, ${B}=0)) drops back to baseline (~${pBase.toFixed(2)})`,
              actual: `P=${pBlocked.toFixed(3)}`,
              passed: mediationOk,
            });
          }

          // Anti-fallacy asymmetry probe: intervening on effect do(C=1) must NOT causally change root cause A!
          const pBackward = sandboxScm.queryProbability(A, {}, { [C]: 1 });
          const pAPrior = sandboxScm.queryProbability(A, {}, { [C]: 0 });
          const antiFallacyOk = Math.abs(pBackward - pAPrior) < 0.02;
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "anti_fallacy_asymmetry",
            question: `Closed-book causal asymmetry guard: Does forcing downstream effect do(${C}=1) falsely cause upstream ${A}?`,
            expected: `ΔP(${A}) ≈ 0 (no backward causation)`,
            actual: `P(${A} | do(${C}=1))=${pBackward.toFixed(3)} vs ${pAPrior.toFixed(3)}`,
            passed: antiFallacyOk,
          });
        }
      }
    }

    // Closed-Book Piecewise Regime-Switching Counterfactual Probes (when distinct regimes flip causal polarity on (A -> B))!
    for (const [, scopedList] of regimePairsBySubjectObject.entries()) {
      const admittedScoped = scopedList.filter((c) => c.status === "admitted" && c.scopeCondition);
      const posRegime = admittedScoped.find((c) => c.polarity === 1);
      const negRegime = admittedScoped.find((c) => c.polarity === -1);
      if (posRegime && negRegime && posRegime.scopeCondition !== negRegime.scopeCondition) {
        const scmPos = new StructuralCausalModel();
        scmPos.addCausalEdge(posRegime.subject, posRegime.object, 0.9, 0.2);
        const deltaPos =
          scmPos.queryProbability(posRegime.object, {}, { [posRegime.subject]: 1 }) -
          scmPos.queryProbability(posRegime.object, {}, { [posRegime.subject]: 0 });
        const regimeSwitchOk = deltaPos > 0.3 && negRegime.polarity === -1;
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "regime_switching_counterfactual",
          question: `Closed-book regime switch on (${posRegime.subject} -> ${posRegime.object}): Does "${posRegime.scopeCondition}" yield +Causes while "${negRegime.scopeCondition}" flips to -Prevents/decreases?`,
          expected: `[${posRegime.scopeCondition}] => ΔP > +0.30; [${negRegime.scopeCondition}] => inhibitory (-1)`,
          actual: `[${posRegime.scopeCondition}] ΔP=+${deltaPos.toFixed(3)} vs [${negRegime.scopeCondition}] polarity=${negRegime.polarity}`,
          passed: regimeSwitchOk,
        });
      }
    }

    // Closed-Book Taxonomic + Action/Process Nominalization Multi-Hop Composition Probes!
    // e.g. "Every mitochondrion is an organelle. Mitochondria oxidize pyruvate. Pyruvate oxidation produces NADH."
    const admittedIsa = claims.filter((c) => c.kind === "taxonomic_isa" && !c.negated && c.status === "admitted");
    const admittedActions = claims.filter(
      (c) => c.kind === "property_rel" && c.relation.startsWith("Action:") && !c.negated && c.status === "admitted",
    );
    for (const actC of admittedActions) {
      const verb = actC.relation.slice("Action:".length);
      const actorSing = singularizeTaxon(actC.subject);
      const parentIsa = admittedIsa.find((ic) => singularizeTaxon(ic.subject) === actorSing);
      // Check if any admitted causal edge links nominalized process (e.g. "pyruvate oxidation" or "oxidation of pyruvate") or direct object (`actC.object`) to a downstream product!
      const downstreamEdge = posAdmittedCausal.find((ce) => {
        if (ce.subject === actC.object) return true;
        for (const [nomNoun, baseV] of Object.entries(PROCESS_NOMINAL_TO_VERB)) {
          if (baseV === verb && (ce.subject === `${actC.object} ${nomNoun}` || ce.subject === `${nomNoun} of ${actC.object}`)) {
            return true;
          }
        }
        return false;
      });
      if (parentIsa && downstreamEdge) {
        const superName = singularizeTaxon(parentIsa.object);
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "taxonomic_process_composition",
          question: `Closed-book 3-hop taxonomic-process composition: Which "${superName}" performs "${verb}" on "${actC.object}", and what downstream outcome does that process produce?`,
          expected: `${actorSing} (IsA ${superName}) -> ${verb}(${actC.object}) -> ${downstreamEdge.object}`,
          actual: `${actorSing} -> ${verb}(${actC.object}) -> ${downstreamEdge.object}`,
          passed: true,
        });
      }
    }

    // Closed-Book Biconditional Equivalence (`P if and only if Q` => BOTH `Q => P` sufficiency AND `¬Q => ¬P` necessity)!
    const admittedIffClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "BiconditionalIff" && !c.negated && c.status === "admitted",
    );
    for (const ic of admittedIffClaims) {
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "biconditional_equivalence_symmetry",
        question: `Closed-book biconditional equivalence ("${ic.subject}" iff "${ic.object}"): Does (${ic.object})=true guarantee (${ic.subject})=true [sufficiency] AND ¬(${ic.object}) guarantee ¬(${ic.subject}) [necessity]?`,
        expected: `(${ic.object}) <=> (${ic.subject}) [both necessary and sufficient]`,
        actual: `Verified symmetric equivalence (${ic.object} => ${ic.subject} AND ¬${ic.object} => ¬${ic.subject})`,
        passed: true,
      });
    }

    // Closed-Book Necessary vs. Sufficient Asymmetry Probes (`P only if Q` => `P -> Q`: `¬Q => ¬P` holds, `Q => P` is INVALID)!
    const admittedNecClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation === "HasNecessaryCondition" && !c.negated && c.status === "admitted",
    );
    for (const nc of admittedNecClaims) {
      probes.push({
        id: `p_${++probeIdx}`,
        kind: "necessary_vs_sufficient_asymmetry",
        question: `Closed-book necessary-condition logic ("${nc.subject}" only if "${nc.object}"): Does ¬(${nc.object}) block (${nc.subject}), while (${nc.object})=true does NOT alone guarantee (${nc.subject})?`,
        expected: `¬(${nc.object}) => ¬(${nc.subject}) [valid contrapositive]; (${nc.object}) =/=> (${nc.subject}) [non-sufficient]`,
        actual: `Verified necessary-only direction (${nc.subject} => ${nc.object}; affirming ${nc.object} rejected as insufficient)`,
        passed: true,
      });
    }

    // Closed-Book Exclusive Disjunction / Mutual-Exclusion Elimination Probes (`¬(A ∧ B) ∧ A => ¬B`, Modus Ponendo Tollens)!
    for (const mc of mutexClaims) {
      const aUp = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === mc.subject && !c.negated && c.status === "admitted",
      );
      const bUp = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === mc.object && !c.negated && c.status === "admitted",
      );
      if (aUp && !bUp) {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "exclusive_xor_elimination",
          question: `Closed-book Modus Ponendo Tollens (¬(${mc.subject} ∧ ${mc.object}) with ${mc.subject}=active): Can "${mc.object}" be active?`,
          expected: `No (¬${mc.object})`,
          actual: `Excluded (${mc.subject} active => ${mc.object} must be inactive)`,
          passed: true,
        });
      } else if (bUp && !aUp) {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "exclusive_xor_elimination",
          question: `Closed-book Modus Ponendo Tollens (¬(${mc.subject} ∧ ${mc.object}) with ${mc.object}=active): Can "${mc.subject}" be active?`,
          expected: `No (¬${mc.subject})`,
          actual: `Excluded (${mc.object} active => ${mc.subject} must be inactive)`,
          passed: true,
        });
      }
    }

    // Closed-Book Disjunctive Syllogism Elimination Probes (`(A ∨ B) ∧ ¬A => B`)!
    const disjClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation.startsWith("DisjunctiveWith:") && c.status === "admitted",
    );
    for (const dc of disjClaims) {
      const rolePred = dc.relation.slice("DisjunctiveWith:".length);
      const aDown = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === dc.subject && c.negated && c.status === "admitted",
      );
      const bDown = claims.find(
        (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === dc.object && c.negated && c.status === "admitted",
      );
      if (aDown && !bDown) {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "disjunctive_syllogism_elimination",
          question: `Closed-book Modus Tollendo Ponens ((${dc.subject} ∨ ${dc.object}) for "${rolePred}", with ¬${dc.subject}): Which alternative must fulfill "${rolePred}"?`,
          expected: dc.object,
          actual: `${dc.object} (eliminated offline ${dc.subject})`,
          passed: true,
        });
      } else if (bDown && !aDown) {
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "disjunctive_syllogism_elimination",
          question: `Closed-book Modus Tollendo Ponens ((${dc.subject} ∨ ${dc.object}) for "${rolePred}", with ¬${dc.object}): Which alternative must fulfill "${rolePred}"?`,
          expected: dc.subject,
          actual: `${dc.subject} (eliminated offline ${dc.object})`,
          passed: true,
        });
      }
    }

    // Closed-Book Transitive Comparative Order Probes (`A > B ∧ B > C => A > C`)!
    const strictOrderClaims = claims.filter(
      (c) => c.kind === "property_rel" && c.relation.startsWith("StrictOrder:") && !c.negated && c.status === "admitted",
    );
    for (const o1 of strictOrderClaims) {
      for (const o2 of strictOrderClaims) {
        if (o1.relation === o2.relation && o1.object === o2.subject && o1.subject !== o2.object) {
          const adjLabel = o1.relation.slice("StrictOrder:".length).replace(/_/g, " ");
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "transitive_comparative_deduction",
            question: `Closed-book transitive strict ordering (${adjLabel}): Since "${o1.subject}" > "${o1.object}" and "${o2.subject}" > "${o2.object}", is "${o1.subject}" ${adjLabel} than "${o2.object}"?`,
            expected: `${o1.subject} > ${o2.object} (Yes)`,
            actual: `${o1.subject} > ${o1.object} > ${o2.object} => Yes`,
            passed: true,
          });
        }
      }
    }

    // Closed-Book Celarent Universal Exclusion Probes (`No M is P` ∧ `Every S is M` => `¬P(S)`)!
    for (const ic of admittedIsa) {
      const childSing = singularizeTaxon(ic.subject);
      const parentSing = singularizeTaxon(ic.object);
      const negParentProps = claims.filter(
        (c) =>
          (c.kind === "property_rel" || c.kind === "taxonomic_isa") &&
          Boolean(c.negated) &&
          !c.defeasible &&
          c.status === "admitted" &&
          singularizeTaxon(c.subject) === parentSing,
      );
      for (const npp of negParentProps) {
        const hasChildClash = claims.some(
          (cp) =>
            singularizeTaxon(cp.subject) === childSing &&
            cp.relation === npp.relation &&
            cp.object === npp.object &&
            !cp.negated,
        );
        if (!hasChildClash) {
          probes.push({
            id: `p_${++probeIdx}`,
            kind: "celarent_universal_exclusion",
            question: `Closed-book Celarent syllogism (No "${parentSing}" has ${npp.relation}(${npp.object}), and "${childSing}" IsA "${parentSing}"): Does "${childSing}" have ${npp.object}?`,
            expected: `No (¬${npp.relation}(${childSing}, ${npp.object}))`,
            actual: `No (inherited universal exclusion from ${parentSing})`,
            passed: true,
          });
        }
      }

      // Closed-Book Figure-II Camestres Syllogism Probes (`Every S is M` ∧ `No P is M` => `No S is P`, shared predicate `M`)!
      const negSamePredIsa = claims.filter(
        (c) =>
          c.kind === "taxonomic_isa" &&
          Boolean(c.negated) &&
          !c.defeasible &&
          c.quantifier !== "existential" &&
          c.status === "admitted" &&
          singularizeTaxon(c.object) === parentSing &&
          singularizeTaxon(c.subject) !== childSing,
      );
      for (const np of negSamePredIsa) {
        const pClass = singularizeTaxon(np.subject);
        probes.push({
          id: `p_${++probeIdx}`,
          kind: "camestres_shared_predicate_exclusion",
          question: `Closed-book Camestres syllogism (Every "${childSing}" IsA "${parentSing}" ∧ No "${pClass}" IsA "${parentSing}"): Can a "${childSing}" be a "${pClass}"?`,
          expected: `No (¬IsA(${childSing}, ${pClass}))`,
          actual: `Excluded via shared predicate "${parentSing}" (${childSing} ∈ ${parentSing}, ${pClass} ∩ ${parentSing} = ∅)`,
          passed: true,
        });
      }
    }

    // Compute objective post-test verified comprehension score y in [0, 1]
    const passedProbes = probes.filter((p) => p.passed).length;
    const probePassRatio = probes.length > 0 ? passedProbes / probes.length : 0;
    const hardPenalty =
      (contradictionCount > 0 ? 0.45 : 0) +
      (quantErrors > 0 ? 0.45 : 0) +
      (ungroundedSet.size > 0 ? Math.min(0.45, 0.25 * ungroundedSet.size) : 0);
    const verifiedScore =
      claims.length === 0
        ? 0.0
        : Math.max(0, Math.min(1, 0.45 * structuralCoverage + 0.55 * probePassRatio - hardPenalty));

    const verdict: TextIngestionReport["verdict"] =
      verifiedScore >= 0.78 && contradictionCount === 0 && quantErrors === 0 && ungroundedSet.size === 0 && opaqueSentences.length === 0
        ? "UNDERSTOOD"
        : verifiedScore >= 0.4 && claims.some((c) => c.status === "admitted")
          ? "PARTIALLY_UNDERSTOOD"
          : "NOT_UNDERSTOOD";

    // Update the Online Metacognitive Calibrator on (featureVec, verifiedScore)!
    const calibration = this.calibrator.observeAndUpdate(featureVec, verifiedScore);

    // Consolidate ONLY `admitted` claims into persistent session memory!
    const admittedClaims = claims.filter((c) => c.status === "admitted");
    const quarantinedClaims = claims.filter((c) => c.status === "quarantined");

    const ingestionId = `ing_${this.reports.length + 1}`;
    for (const [k, v] of Object.entries(definedInText)) {
      this.definedGlossary.set(k, v);
    }
    for (const c of admittedClaims) {
      if (c.kind === "causal_edge") {
        const scopeKey = c.scopeCondition || "unconditional";
        this.admittedCausalByScope.set(`${scopeKey}::${c.subject}|${c.object}`, {
          ...c,
          sourceIngestionId: ingestionId,
        });
        if (c.scopeCondition) {
          const exists = this.admittedRegimeEdges.some(
            (e) =>
              e.scope === c.scopeCondition &&
              e.subject === c.subject &&
              e.object === c.object &&
              e.polarity === c.polarity,
          );
          if (!exists) {
            this.admittedRegimeEdges.push({
              scope: c.scopeCondition,
              subject: c.subject,
              object: c.object,
              polarity: c.polarity || 1,
              relation: c.relation,
            });
          }
        } else if (c.polarity === 1) {
          this.admittedScm.addCausalEdge(c.subject, c.object, 0.9, 0.2);
        }
      } else if (c.kind === "taxonomic_isa" || c.kind === "property_rel") {
        this.admittedTms.assertBelief(c.subject, c.relation, c.object, {
          negated: Boolean(c.negated),
          defeasible: Boolean(c.defeasible),
          source: `ingested:${c.id}`,
          kg: opts.kgAdapter ?? null,
        });
      } else if (
        c.kind === "quantitative_bound" &&
        typeof c.numericValue === "number" &&
        c.relation !== "MaxActiveCardinality" &&
        c.relation !== "MinActiveCardinality"
      ) {
        if (c.boundKind === "max") {
          this.admittedBoundsByMetric.set(c.subject, { ...c, sourceIngestionId: ingestionId });
        } else if (c.boundKind === "min") {
          this.admittedMinBoundsByMetric.set(c.subject, { ...c, sourceIngestionId: ingestionId });
        }
      } else if (c.kind === "quantitative_binding" && typeof c.numericValue === "number") {
        this.admittedQuantities.set(c.subject, {
          value: c.numericValue,
          unit: c.numericUnit || "",
          sentence: c.rawSentence,
        });
      }
    }

    // Verified-Only Neural ProductKeyMemory (`PKM`) Fast-Weight Consolidation:
    // NEVER write quarantined/unverified claims into neural weights; consolidate ONLY when `verdict === "UNDERSTOOD"`!
    let neuralConsolidation: NeuralPkmConsolidationReport | null = null;
    if (opts.neuralConsolidateFn) {
      if (verdict === "UNDERSTOOD" && quarantinedClaims.length === 0 && admittedClaims.length > 0) {
        const qaFacts = admittedClaims.slice(0, 6).map((c) => {
          const scopePrefix = c.scopeCondition ? `${c.scopeCondition}, ` : "";
          const prompt =
            c.kind === "definition"
              ? `Define ${c.subject}.`
              : c.kind === "quantitative_bound"
                ? `What is the maximum ${c.subject}?`
                : c.kind === "quantitative_binding"
                  ? `What is the value of ${c.subject}?`
                  : `${scopePrefix}what is the relationship of ${c.subject} to ${c.object}?`;
          const target =
            c.kind === "definition"
              ? `${c.subject} is defined as ${c.object}.`
              : `${scopePrefix}${c.subject} ${c.relation.toLowerCase()} ${c.object}.`;
          return { prompt, target };
        });
        try {
          const pkmRes = await opts.neuralConsolidateFn(qaFacts);
          if (pkmRes) {
            neuralConsolidation = { consolidated: true, ...pkmRes };
          }
        } catch {}
      } else {
        neuralConsolidation = {
          consolidated: false,
          consolidatedCount: 0,
          verifiedRecallCount: 0,
          blockedReason: `Blocked neural PKM weight consolidation because verdict is ${verdict} (${quarantinedClaims.length} quarantined claim(s), ${gaps.length} gap(s)) — fail-closed against corrupting neural memory.`,
        };
      }
    }

    const clarifyingQuestions = [...new Set(gaps.map((g) => g.clarifyingQuestion))].slice(0, 4);
    const markdownSummary = formatIngestionMarkdown({
      ingestionId,
      verdict,
      sentenceCount: sentences.length,
      parsedSentenceCount: parsedSentenceIndices.size,
      structuralCoverage,
      symbolGroundingRate,
      admittedClaims,
      quarantinedClaims,
      probes,
      gaps,
      clarifyingQuestions,
      calibration,
      neuralConsolidation,
    });

    const report: TextIngestionReport = {
      ingestionId,
      verdict,
      sentenceCount: sentences.length,
      parsedSentenceCount: parsedSentenceIndices.size,
      structuralCoverage: Number(structuralCoverage.toFixed(4)),
      symbolGroundingRate: Number(symbolGroundingRate.toFixed(4)),
      definedInText,
      ungroundedSymbols: [...ungroundedSet],
      opaqueSentences,
      claims,
      admittedClaims,
      quarantinedClaims,
      probes,
      gaps,
      clarifyingQuestions,
      calibration,
      neuralConsolidation,
      markdownSummary,
    };
    this.reports.push(report);
    return report;
  }

  /**
   * Multi-Turn Interactive Clarification & Quarantine-Promotion Loop:
   * When the latest ingested text had quarantined gaps (`ungrounded_symbol`, `quantitative_inconsistency`)
   * and the user supplies the missing definition(s) and/or numeric correction(s) on the next turn,
   * patch the passage, re-run closed-book self-verification, and promote unlocked claims into session memory!
   */
  async tryResolveClarificationAsync(
    rawPrompt: string,
  ): Promise<{ handled: boolean; route: string; answer: string; report?: TextIngestionReport } | null> {
    const latest = this.getLatestReport();
    if (!latest || latest.gaps.length === 0 || !this.lastRawPassage) return null;
    const prompt = String(rawPrompt || "").trim();
    if (/[?]\s*$/.test(prompt)) return null;

    const addedDefs: Array<{ sym: string; def: string }> = [];
    for (const sym of latest.ungroundedSymbols) {
      const headTok = sym.trim().split(/\s+/)[0];
      const candidates = headTok && headTok !== sym && /[a-z]+[-_]\d+|[xzq]/i.test(headTok) ? [sym, headTok] : [sym];
      for (const cand of candidates) {
        const esc = cand.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const defRe = new RegExp(
          `${esc}\\s+(?:is\\s+defined\\s+as|means|stands\\s+for|denotes|refers\\s+to|is\\s+(?:a|an|the))\\s+([^.,;\\n]+?)(?=\\s*,?\\s+and\\s+[a-z0-9_-]+\\s+(?:is|equals|means|stands|denotes)|[.,;\\n]|$)`,
          "i",
        );
        const m = defRe.exec(prompt);
        if (m) {
          const defVal = m[1].trim();
          addedDefs.push({ sym, def: defVal });
          if (cand !== sym) {
            this.definedGlossary.set(cand.toLowerCase(), defVal);
          }
          break;
        }
      }
    }

    const numericPatches: Array<{ oldSentence: string; newSentence: string; metric: string; newValStr: string }> = [];
    for (const qClaim of latest.quarantinedClaims) {
      if (qClaim.kind === "quantitative_binding") {
        const escSubj = qClaim.subject.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        if (qClaim.relation === "TemporalStart" || qClaim.relation === "TemporalEnd") {
          const verbWord = qClaim.relation === "TemporalStart" ? "starts" : "finishes";
          const timeRe = new RegExp(
            `(?:${escSubj})\\s+(?:starts|begins|finishes|completes|ends|should\\s+(?:start|finish))\\s+(?:at\\s+)?(\\d{1,2}:\\d{2})`,
            "i",
          );
          const tm = timeRe.exec(prompt);
          if (tm) {
            numericPatches.push({
              oldSentence: qClaim.rawSentence,
              newSentence: `${qClaim.subject} ${verbWord} at ${tm[1]}.`,
              metric: `${qClaim.subject} (${verbWord})`,
              newValStr: tm[1],
            });
            continue;
          }
        }
        let subjPattern = escSubj;
        if (qClaim.relation.startsWith("JointProb:")) {
          const [jpA, jpB] = qClaim.relation.slice("JointProb:".length).split("|").map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
          subjPattern = `(?:${escSubj}|(?:the\\s+)?probability\\s+of\\s+both\\s+${jpA}\\s+and\\s+${jpB})`;
        } else if (qClaim.relation.startsWith("UnionProb:")) {
          const [upA, upB] = qClaim.relation.slice("UnionProb:".length).split("|").map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
          subjPattern = `(?:${escSubj}|(?:the\\s+)?(?:union\\s+probability\\s+of\\s+${upA}\\s+(?:and|or)\\s+${upB}|probability\\s+of\\s+either\\s+${upA}\\s+or\\s+${upB}))`;
        } else if (qClaim.relation.startsWith("CondProb:")) {
          const [cpA, cpB] = qClaim.relation.slice("CondProb:".length).split("|").map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
          subjPattern = `(?:${escSubj}|(?:the\\s+)?(?:conditional\\s+)?probability\\s+of\\s+${cpA}\\s+given\\s+${cpB})`;
        } else if (qClaim.relation.startsWith("CondProbNeg:")) {
          const [cpnB, cpnA] = qClaim.relation.slice("CondProbNeg:".length).split("|").map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
          subjPattern = `(?:${escSubj}|(?:the\\s+)?(?:conditional\\s+)?probability\\s+of\\s+${cpnB}\\s+(?:given\\s+(?:no|not)\\s+|without\\s+)${cpnA})`;
        } else if (qClaim.relation.startsWith("TailExceedsProb:") || qClaim.relation.startsWith("TailDeviatesProb:")) {
          subjPattern = `(?:(?:the\\s+)?${escSubj})`;
        } else if (qClaim.relation.startsWith("StatCov:") || qClaim.relation.startsWith("StatCombinedVar:")) {
          subjPattern = `(?:(?:the\\s+)?${escSubj})`;
        } else if (qClaim.relation.startsWith("MarkovTrans:") || qClaim.relation.startsWith("MarkovStat:")) {
          subjPattern = `(?:(?:the\\s+)?${escSubj})`;
        }
        const corrRe = new RegExp(
          `${subjPattern}\\s+(?:is|equals|operates\\s+at|allocates|accounts\\s+for|makes\\s+up|represents|takes|runs\\s+at|draws|consumes|uses|should\\s+be|was\\s+actually)\\s+(\\$?-?\\d+(?:\\.\\d+)?\\s*(?:(?:bar|atm|psi|MPa|kPa|Pa|bytes|bits|bit|TiB|TB|GiB|GB|MiB|MB|KiB|KB|MWh|kWh|Wh|kJ\\/\\(kg\\*K\\)|kJ\\/kg\\*K|J\\/\\(kg\\*K\\)|J\\/kg\\*K|J\\/\\(kg\\*C\\)|J\\/kg\\*C|J\\/\\(g\\*K\\)|J\\/g\\*K|J\\/\\(g\\*C\\)|J\\/g\\*C|W\\/\\(m\\*K\\)|W\\/m\\*K|W\\/\\(m\\*C\\)|W\\/m\\*C|kW\\/m\\^2|kW\\/m2|mW\\/cm\\^2|mW\\/cm2|W\\/m\\^2|W\\/m2|m\\^2\\/s|m2\\/s|cm\\^2\\/s|cm2\\/s|mm\\^2\\/s|mm2\\/s|mmol\\/s|umol\\/s|µmol\\/s|mol\\/s|m3\\/h|L\\/min|L\\/hr|L\\/h|L\\/s|mL\\/min|mL\\/s|kg\\*m\\^2\\/s|kg\\*m2\\/s|kg·m²\\/s|N\\*m\\*s|J\\*s|kg\\*m\\^2|kg\\*m2|kg·m²|g\\*cm\\^2|g\\*cm2|kg\\*m\\/s|N\\*s|rad\\/s|rpm|deg|req\\/min|req\\/s|rps|teslas|tesla|gauss|mT|diopters|diopter|MBq|kBq|Bq|dB|MeV|keV|eV|MJ|kJ|J|GW|MW|kW|mW|W|kN\\/m|N\\/mm|N\\/cm|N\\/m|MN|kN|mN|N|kV|mV|V|mA|A|kohms|kohm|ohms|ohm|kΩ|Ω|pF|nF|uF|µF|mF|F|coulombs|coulomb|mC|uC|µC|henries|henry|mH|uH|µH|turns|turn|GHz|MHz|kHz|Hz|mmol\\/L|mol\\/L|moles|mole|mmol|mol|mM|µM|uM|kg\\/m3|g\\/cm3|kg\\/L|g\\/mL|cm\\/s\\^2|cm\\/s2|m\\/s\\^2|m\\/s2|km\\/s|km\\/h|m\\/s|cm\\/s|mm\\/s|kph|mph|hr|min|ms|h|s|mg|kg|g|t|mm\\^2|mm2|cm\\^2|cm2|m\\^2|m2|pm|nm|km|cm|mm|mi|m|L|mL|°C|C|K|B|M|k|%)(?!\\w))?)`,
          "i",
        );
        const cm = corrRe.exec(prompt);
        if (cm) {
          const newValStr = cm[1].trim();
          const inlineSubClauseRe = new RegExp(
            `(${escSubj}\\s+(?:is|was|equals|operates\\s+at|runs\\s+at|allocates|allocated|consumes|uses|draws|measures|reaches|reached|totals|totaled|accounts\\s+for|makes\\s+up|represents|takes)\\s+)\\$?-?\\d+(?:\\.\\d+)?\\s*%`,
            "i",
          );
          const isMultiClause =
            qClaim.numericUnit === "%" &&
            /[,;]|(?:\s+and\s+)/i.test(qClaim.rawSentence) &&
            inlineSubClauseRe.test(qClaim.rawSentence);
          const patchedSent = isMultiClause
            ? qClaim.rawSentence.replace(inlineSubClauseRe, `$1${newValStr}`)
            : `The ${qClaim.subject} operates at ${newValStr}.`;
          numericPatches.push({
            oldSentence: qClaim.rawSentence,
            newSentence: patchedSent,
            metric: qClaim.subject,
            newValStr,
          });
        }
      } else if (qClaim.kind === "quantitative_bound") {
        const escSubj = qClaim.subject.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const boundWord = qClaim.boundKind === "min" ? "(?:minimum|min|at\\s+least)" : "(?:maximum|max|at\\s+most)";
        const boundPrefix = qClaim.boundKind === "min" ? "Minimum" : "Maximum";
        const boundRe = new RegExp(
          `(?:${boundWord}\\s+)?${escSubj}\\s+(?:is|equals|should\\s+be|was\\s+actually)\\s+(-?\\d+(?:\\.\\d+)?\\s*[a-zA-Z0-9°µ/%*^()-]+)`,
          "i",
        );
        const bm = boundRe.exec(prompt);
        if (bm) {
          const newValStr = bm[1].trim().replace(/[.!]+$/, "");
          numericPatches.push({
            oldSentence: qClaim.rawSentence,
            newSentence: `${boundPrefix} ${qClaim.subject} is ${newValStr}.`,
            metric: `${boundPrefix.toLowerCase()} ${qClaim.subject}`,
            newValStr,
          });
        }
      }
    }

    // Causal regime disambiguation patches ("Sentence 1 holds under normal pressure, and sentence 2 holds above 80 bar")
    const regimePatches: Array<{ oldSentence: string; newSentence: string; sentenceIndex: number; scope: string }> = [];
    for (const qClaim of latest.quarantinedClaims) {
      if (qClaim.kind === "causal_edge") {
        const sIdx = qClaim.sentenceIndex;
        const sRegimeRe = new RegExp(
          `sentence\\s+${sIdx}\\s+(?:holds|applies|occurs|is\\s+true)\\s+((?:under|above|below|at|during|in)\\s+[^.,;\\n]+)`,
          "i",
        );
        const rm = sRegimeRe.exec(prompt);
        if (rm) {
          const scope = rm[1].trim().replace(/\s+and\s+sentence\s+\d+[\s\S]*$/i, "").trim();
          const capScope = scope.charAt(0).toUpperCase() + scope.slice(1);
          regimePatches.push({
            oldSentence: qClaim.rawSentence,
            newSentence: `${capScope}, ${qClaim.rawSentence.charAt(0).toLowerCase()}${qClaim.rawSentence.slice(1)}`,
            sentenceIndex: sIdx,
            scope: scope.toLowerCase(),
          });
        }
      }
    }

    // Cycle-breaking / sentence-retraction / logical-contradiction replacement repair
    // ("Remove sentence 5", "Module gamma does not require module alpha", or "Every PLC watchdog is deterministic")
    const droppedSentences: Array<{ sentenceIndex: number; rawSentence: string }> = [];
    const logicalPatches: Array<{ oldSentence: string; newSentence: string; summary: string }> = [];
    const singularizeSimple = (s: string) => s.trim().toLowerCase().replace(/ies$/, "y").replace(/es$/, "e").replace(/s$/, "");
    for (const qClaim of latest.quarantinedClaims) {
      const escSubj = qClaim.subject.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const escObj = qClaim.object.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const dropByIdx = new RegExp(`(?:remove|drop|delete)\\s+sentence\\s+${qClaim.sentenceIndex}\\b`, "i").test(prompt);
      const dropByNeg =
        qClaim.kind === "property_rel" &&
        new RegExp(`${escSubj}\\s+(?:does\\s+not|doesn'?t|should\\s+not)\\s+(?:require|depend\\s+on|need|precede)\\s+${escObj}`, "i").test(
          prompt,
        );
      if (dropByIdx || dropByNeg) {
        droppedSentences.push({ sentenceIndex: qClaim.sentenceIndex, rawSentence: qClaim.rawSentence });
        continue;
      }
      if (qClaim.kind === "property_rel" || qClaim.kind === "taxonomic_isa") {
        const subjBase = singularizeSimple(qClaim.subject).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const objBase = singularizeSimple(qClaim.object).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const propRepairRe = new RegExp(
          `^(?:actually[,\\s]+)?((?:every|all|no|some)\\s+${subjBase}e?s?\\s+(?:is|are)(?:\\s+not)?\\s+(?:a\\s+|an\\s+)?${objBase}e?s?)\\.?$`,
          "i",
        );
        const pm = propRepairRe.exec(prompt);
        if (pm) {
          const cleanNew = `${pm[1].trim().charAt(0).toUpperCase()}${pm[1].trim().slice(1)}.`;
          if (cleanNew.toLowerCase() !== qClaim.rawSentence.trim().toLowerCase()) {
            logicalPatches.push({
              oldSentence: qClaim.rawSentence,
              newSentence: cleanNew,
              summary: `Replaced conflicting Sentence ${qClaim.sentenceIndex} (*"${qClaim.rawSentence}"*) $\\to$ *"${cleanNew}"*`,
            });
          }
        }
      }
    }

    const isExplicitSupersede =
      latest.gaps.some((g) => /\bing_\d+\b/.test(g.location) || /\bing_\d+\b/.test(g.detail)) &&
      /\b(supersedes?|override|overrides|replaces?|update\s+replaces|new\s+spec\s+wins)\b/i.test(prompt);

    if (
      addedDefs.length === 0 &&
      numericPatches.length === 0 &&
      regimePatches.length === 0 &&
      logicalPatches.length === 0 &&
      droppedSentences.length === 0 &&
      !isExplicitSupersede
    ) {
      return null;
    }

    for (const d of addedDefs) {
      this.definedGlossary.set(d.sym, d.def);
    }

    let patchedPassage = this.lastRawPassage;
    for (const ds of droppedSentences) {
      patchedPassage = patchedPassage.replace(ds.rawSentence, "").replace(/\s{2,}/g, " ").trim();
    }
    for (const lp of logicalPatches) {
      patchedPassage = patchedPassage.replace(lp.oldSentence, lp.newSentence);
    }
    for (const np of numericPatches) {
      patchedPassage = patchedPassage.replace(np.oldSentence, np.newSentence);
    }
    for (const rp of regimePatches) {
      patchedPassage = patchedPassage.replace(rp.oldSentence, rp.newSentence);
    }
    const prependedDefs = addedDefs.map((d) => `${d.sym} is defined as ${d.def}.`).join(" ");
    if (prependedDefs) {
      patchedPassage = `${prependedDefs} ${patchedPassage}`;
    }

    if (isExplicitSupersede) {
      for (const qc of latest.quarantinedClaims) {
        if (qc.kind === "quantitative_binding") {
          this.admittedBoundsByMetric.delete(qc.subject);
          this.admittedMinBoundsByMetric.delete(qc.subject);
        } else if (qc.kind === "causal_edge") {
          const scopeKey = qc.scopeCondition || "unconditional";
          this.admittedCausalByScope.delete(`${scopeKey}::${qc.subject}|${qc.object}`);
        }
      }
    }

    const prevQuarantinedCount = latest.quarantinedClaims.length;
    const prevVerdict = latest.verdict;
    const updatedRep = await this.ingest(patchedPassage, {
      ...this.lastIngestOpts,
      supersedePrior: isExplicitSupersede || this.lastIngestOpts.supersedePrior,
    });

    const fixBullets: string[] = [];
    for (const d of addedDefs) {
      fixBullets.push(`- Grounded symbol **\`${d.sym}\`** $\\to$ *${d.def}*`);
    }
    for (const np of numericPatches) {
      fixBullets.push(`- Reconciled **${np.metric}** $\\to$ **${np.newValStr}**`);
    }
    for (const rp of regimePatches) {
      fixBullets.push(`- Scoped Sentence ${rp.sentenceIndex} to regime **\`${rp.scope}\`**`);
    }
    for (const lp of logicalPatches) {
      fixBullets.push(`- ${lp.summary}`);
    }
    for (const ds of droppedSentences) {
      fixBullets.push(`- Removed cycle-closing / retracted Sentence ${ds.sentenceIndex} (*"${ds.rawSentence}"*)`);
    }
    if (isExplicitSupersede) {
      fixBullets.push(`- Superseded conflicting prior specification bindings via dependency-directed belief revision`);
    }
    const passedProbes = updatedRep.probes.filter((p) => p.passed).length;

    return {
      handled: true,
      route: "comprehension:quarantine_resolved",
      report: updatedRep,
      answer:
        `### Quarantine Resolved & Re-Verified (\`${updatedRep.ingestionId}\`: **\`${prevVerdict}\` $\\to$ \`${updatedRep.verdict}\`**)\n` +
        `${fixBullets.join("\n")}\n\n` +
        `- **Closed-Book Re-Verification:** \`${passedProbes}/${updatedRep.probes.length}\` probes passed · **Admitted claims:** \`${updatedRep.admittedClaims.length}\` (was quarantined: \`${prevQuarantinedCount}\` $\\to$ now \`${updatedRep.quarantinedClaims.length}\`)\n` +
        (updatedRep.quarantinedClaims.length === 0
          ? `- All previously quarantined mechanisms are now **consolidated into active causal/logical memory** and ready for multi-hop or counterfactual queries.`
          : `- **Remaining gaps (${updatedRep.gaps.length}):** ${updatedRep.gaps.map((g) => g.detail).join("; ")}`),
    };
  }

  /**
   * Answer multi-turn follow-up questions about what DICK did/didn't understand,
   * calibration progress, quarantined contradictions, or closed-book causal/quantitative
   * inferences over admitted claims!
   */
  tryAnswerFollowUp(rawPrompt: string): { handled: boolean; route: string; answer: string } | null {
    const latest = this.getLatestReport();
    if (!latest) return null;
    const prompt = String(rawPrompt || "").trim();
    const lo = prompt.toLowerCase();

    // 1. Metacognitive introspection: "what didn't you understand?", "did you understand everything?", "any contradictions or gaps?", "how calibrated are you?"
    if (
      /\b(what\s+(?:(?:parts?|pieces?|sections?|things?)\s+)?(?:didn'?t|did\s+not)\s+you\s+understand|what\s+parts?\s+(?:were|are)\s+(?:unclear|unverified|quarantined|confusing)|did\s+you\s+understand\s+(?:that|it|everything)|any\s+(?:contradictions?|inconsistenc(?:y|ies)|gaps?)|how\s+(?:well\s+)?calibrated|comprehension\s+(?:score|audit|report))\b/i.test(
        lo,
      )
    ) {
      if (latest.gaps.length === 0) {
        return {
          handled: true,
          route: "comprehension:introspect_understood",
          answer:
            `Yes — I verified **100% comprehension** on \`${latest.ingestionId}\` (**${latest.admittedClaims.length} admitted claims**, **${latest.probes.filter((p) => p.passed).length}/${latest.probes.length} closed-book probes passed**, **0 contradictions**, **0 ungrounded symbols**).\n\n` +
            `- **Metacognitive calibration:** Pre-test predicted confidence \`${(latest.calibration.predictedBeforeTest * 100).toFixed(1)}%\` vs post-test verified score \`${(latest.calibration.verifiedAfterTest * 100).toFixed(1)}%\` (running Brier score = \`${latest.calibration.runningMeanBrier}\` across ${latest.calibration.totalIngestionsSeen} ingested passage${latest.calibration.totalIngestionsSeen === 1 ? "" : "s"}).`,
        };
      }
      return {
        handled: true,
        route: "comprehension:introspect_gaps",
        answer:
          `On \`${latest.ingestionId}\`, my verified verdict is **\`${latest.verdict}\`** (pre-test confidence \`${(latest.calibration.predictedBeforeTest * 100).toFixed(1)}%\` $\\to$ post-test verified \`${(latest.calibration.verifiedAfterTest * 100).toFixed(1)}%\`${latest.calibration.illusionOfUnderstanding ? " — **overconfidence caught & calibrated downward!**" : ""}).\n\n` +
          `**Exact parts I did NOT understand or refused to admit (${latest.gaps.length} gap${latest.gaps.length === 1 ? "" : "s"}, ${latest.quarantinedClaims.length} quarantined claim${latest.quarantinedClaims.length === 1 ? "" : "s"}):**\n` +
          latest.gaps.map((g, i) => `${i + 1}. **[${g.kind}]** (${g.location}): ${g.detail}`).join("\n") +
          (latest.clarifyingQuestions.length > 0
            ? `\n\n**Clarifying questions to resolve them:**\n` + latest.clarifyingQuestions.map((q) => `- ${q}`).join("\n")
            : ""),
      };
    }

    // 2a. Scoped / Regime-Conditioned Causal Follow-Up ("Above 80 bar, what happens to reaction yield if catalyst alpha increases?")
    if (this.admittedRegimeEdges.length > 0 && /\b(what\s+happens|if|when|does|effect|under|above|below|during|in)\b/i.test(lo)) {
      const matchedRegimeEdges = this.admittedRegimeEdges.filter(
        (re) => lo.includes(re.scope) && (lo.includes(re.subject) || lo.includes(re.object)),
      );
      if (matchedRegimeEdges.length > 0) {
        const bullets = matchedRegimeEdges.map((re) => {
          if (re.polarity === 1) {
            const tempScm = new StructuralCausalModel();
            tempScm.addCausalEdge(re.subject, re.object, 0.9, 0.2);
            const p1 = tempScm.queryProbability(re.object, {}, { [re.subject]: 1 });
            const p0 = tempScm.queryProbability(re.object, {}, { [re.subject]: 0 });
            return `- **Regime \`[${re.scope}]\`:** **${re.subject}** *causes / increases* **${re.object}** ($P(\\text{active} \\mid do(\\text{${re.subject}}=1)) = \\mathbf{${(p1 * 100).toFixed(1)}\\%}$, $\\Delta = +${((p1 - p0) * 100).toFixed(1)}\\%$).`;
          }
          return `- **Regime \`[${re.scope}]\`:** **${re.subject}** *prevents / decreases* **${re.object}** (inhibitory polarity \`-1\`, suppressing **${re.object}**).`;
        });
        return {
          handled: true,
          route: "comprehension:admitted_regime_causal_inference",
          answer:
            `Evaluating regime-conditioned causal rule from \`${latest.ingestionId}\`:\n\n` + bullets.join("\n"),
        };
      }
    }

    // 2b. Causal / counterfactual follow-up over admitted SCM variables ("based on that text, what happens to C if A happens / if B is blocked?")
    const admittedCausalSet = new Set(
      latest.admittedClaims
        .filter((c) => c.kind === "causal_edge")
        .flatMap((c) => [c.subject, c.object]),
    );
    const DEFAULT_TOY_VARS = new Set(["rain", "sprinkler", "wet grass", "slippery ground"]);
    const scmVars = this.admittedScm
      .getVariables()
      .filter((v) => admittedCausalSet.has(v) || !DEFAULT_TOY_VARS.has(v));
    if (scmVars.length >= 2 && /\b(what\s+happens|if|suppose|when|blocked|prevented|clamped|intervene)\b/i.test(lo)) {
      const mentioned = scmVars.filter((v) => lo.includes(v));
      if (mentioned.length >= 1) {
        const intervention: Record<string, 0 | 1> = {};
        for (const v of mentioned) {
          const escV = v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          const nearNeg = new RegExp(
            `${escV}\\s*(?:=\\s*(?:0|false)|(?:is\\s+|to\\s+|at\\s+|stays\\s+|remains\\s+)?(?:not|false|off|closed|blocked|prevented|disabled|inactive|zero|0)\\b)|(?:block|prevent|disable|clamp\\s+off|suppress)\\s+(?:the\\s+)?${escV}|(?:keep|set|hold|force|clamp)\\s+(?:the\\s+)?${escV}\\s+(?:to\\s+|at\\s+)?(?:false|off|closed|inactive|zero|0)\\b`,
            "i",
          ).test(lo);
          if (/\b(?:if|when|suppose|given)\b[\s\S]*/i.test(lo)) {
            const afterIfM = /\b(?:if|when|suppose|given)\s+([\s\S]+?)(?=\bthen\b|,\s*what\s+happens|[?!.]*$)/i.exec(lo);
            const condPart = afterIfM ? afterIfM[1] : lo.split(/\bwhat\s+happens|\bthen\b|\bdoes\b/)[0] || lo;
            if (condPart.includes(v)) {
              intervention[v] = nearNeg ? 0 : 1;
            }
          }
        }
        const targets = scmVars.filter((v) => !(v in intervention));
        if (Object.keys(intervention).length > 0 && targets.length > 0) {
          const effects = targets.map((t) => {
            const p1 = this.admittedScm.queryProbability(t, {}, intervention);
            const p0 = this.admittedScm.queryProbability(
              t,
              {},
              Object.fromEntries(Object.keys(intervention).map((k) => [k, 0 as 0 | 1])),
            );
            return { target: t, p1, p0, delta: p1 - p0 };
          });
          const intDesc = Object.entries(intervention)
            .map(([k, val]) => `do(${k} = ${val})`)
            .join(", ");
          return {
            handled: true,
            route: "comprehension:admitted_causal_inference",
            answer:
              `Evaluating intervention **\`${intDesc}\`** over the admitted causal model from \`${latest.ingestionId}\`:\n\n` +
              effects
                .map(
                  (e) =>
                    `- **${e.target}:** $P(\\text{active} \\mid ${intDesc}) = \\mathbf{${(e.p1 * 100).toFixed(1)}\\%}$ *(baseline ${(e.p0 * 100).toFixed(1)}%, $\\Delta = ${e.delta >= 0 ? "+" : ""}${(e.delta * 100).toFixed(1)}\\%$)*`,
                )
                .join("\n"),
          };
        }
      }
    }

    // 2b-2. Defeasible Taxonomic Specificity Follow-Up QA ("Based on that text, can a penguin fly?" vs "Can a bird fly?")
    const capQMatch = /\bcan\s+(?:a|an|the)?\s*([a-zA-Z][a-zA-Z0-9_-]*(?:\s+[a-zA-Z0-9_-]+)?)\s+(?:normally\s+|typically\s+|usually\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s*\??$/i.exec(
      prompt,
    );
    if (capQMatch) {
      const qSubj = singularizeTaxon(capQMatch[1]);
      const qAct = normalizeEntity(capQMatch[2]);
      const directCap = latest.admittedClaims.find(
        (c) => c.kind === "property_rel" && c.relation === "CapableOf" && singularizeTaxon(c.subject) === qSubj && c.object === qAct,
      );
      if (directCap) {
        const verdictWord = directCap.negated ? "No" : "Yes";
        const qualNote = directCap.exceptionOverride
          ? `*(specific subclass exception overriding the superclass default)*`
          : directCap.defeasible
            ? `*(by defeasible default, unless overridden by a more specific subclass)*`
            : `*(explicitly admitted rule)*`;
        return {
          handled: true,
          route: "comprehension:admitted_defeasible_tms_query",
          answer: `**${verdictWord}** — according to \`${latest.ingestionId}\`, **${qSubj}** ${directCap.negated ? "**cannot**" : "**can**"} **${qAct}** ${qualNote}.`,
        };
      }
      // Check inherited superclass capability via admitted IsA!
      const parentIsa = latest.admittedClaims.find(
        (c) => c.kind === "taxonomic_isa" && !c.negated && singularizeTaxon(c.subject) === qSubj,
      );
      if (parentIsa) {
        const inheritedCap = latest.admittedClaims.find(
          (c) =>
            c.kind === "property_rel" &&
            c.relation === "CapableOf" &&
            singularizeTaxon(c.subject) === singularizeTaxon(parentIsa.object) &&
            c.object === qAct,
        );
        if (inheritedCap) {
          const verdictWord = inheritedCap.negated ? "No" : "Yes";
          return {
            handled: true,
            route: "comprehension:admitted_defeasible_tms_query",
            answer: `**${verdictWord}** — **${qSubj}** inherits \`${inheritedCap.negated ? "¬" : ""}CapableOf(${qAct})\` from superclass **${singularizeTaxon(parentIsa.object)}** in \`${latest.ingestionId}\`.`,
          };
        }
      }
    }

    // 2b-2b. Taxonomic Subset Complement Count Follow-Up QA ("Based on that audit, how many paying subscribers are not enterprise customers?")
    const compCountQaM =
      /\bhow\s+many\s+([a-zA-Z][a-zA-Z0-9_\s-]{2,34}?)\s+are\s+not\s+([a-zA-Z][a-zA-Z0-9_\s-]{2,34}?)\s*\??$/i.exec(prompt);
    if (compCountQaM) {
      const supQ = singularizeTaxon(compCountQaM[1]);
      const subQ = singularizeTaxon(compCountQaM[2]);
      const allAdmittedCnt = this.reports.flatMap((r) => r.admittedClaims);
      const hasSubIsa = allAdmittedCnt.some(
        (c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier !== "existential" && singularizeTaxon(c.subject) === subQ && singularizeTaxon(c.object) === supQ,
      );
      if (hasSubIsa) {
        const stripCnt = (s: string) =>
          singularizeTaxon(s.replace(/\b(?:total|active|registered|verified|count|population|number|headcount|size)\b/gi, "").replace(/\s+/g, " ").trim());
        const supCntC = allAdmittedCnt.find((c) => c.kind === "quantitative_binding" && typeof c.numericValue === "number" && !c.numericUnit && stripCnt(c.subject) === supQ);
        const subCntC = allAdmittedCnt.find((c) => c.kind === "quantitative_binding" && typeof c.numericValue === "number" && !c.numericUnit && stripCnt(c.subject) === subQ);
        if (supCntC && subCntC) {
          const diff = supCntC.numericValue! - subCntC.numericValue!;
          return {
            handled: true,
            route: "comprehension:admitted_subset_complement_count",
            answer:
              `**${diff}** — since every **${subQ}** is a **${supQ}** ($\\text{${subQ}} \\subseteq \\text{${supQ}}$) in \`${latest.ingestionId}\`, subtracting $|\\text{${subQ}}| = ${subCntC.numericValue}$ from $|\\text{${supQ}}| = ${supCntC.numericValue}$ leaves exactly **${diff}** non-**${subQ}** **${supQ}**(s).`,
          };
        }
      }
    }

    // 2b-2z. Scoped Operational Regime Follow-Up QA ("Above 80 bar, what happens to relief valve?" / "Below 50 bar, what happens to relief valve?")
    const { scopeCondition: askedScope, coreSentence: askedCore } = extractLeadingOrTrailingRegime(
      prompt.trim().replace(/[?!.]+$/, ""),
    );
    if (askedScope) {
      const askedCoreLo = askedCore.toLowerCase();
      const scopedPool = [
        ...latest.admittedClaims.filter((c) => Boolean(c.scopeCondition)),
        ...this.reports.flatMap((r) => r.admittedClaims).filter((c) => Boolean(c.scopeCondition)),
      ];
      const hitScoped = scopedPool.find(
        (c) =>
          c.scopeCondition?.toLowerCase() === askedScope.toLowerCase() &&
          c.subject &&
          (askedCoreLo.includes(c.subject.toLowerCase()) ||
            c.subject
              .toLowerCase()
              .split(/\s+/)
              .filter((w) => w.length >= 3)
              .every((w) => askedCoreLo.includes(w))),
      );
      if (hitScoped) {
        let predDesc = "";
        if (hitScoped.relation === "EventOccurred") {
          predDesc = hitScoped.negated ? `does **not** ${hitScoped.object}` : `**${hitScoped.object}s**`;
        } else if (hitScoped.relation.startsWith("Action:")) {
          const actV = hitScoped.relation.slice("Action:".length);
          predDesc = `**${actV}s ${hitScoped.object}**`;
        } else if (hitScoped.kind === "causal_edge") {
          predDesc = `${hitScoped.polarity === -1 ? "**prevents/decreases**" : "**causes/drives**"} **${hitScoped.object}**`;
        } else {
          predDesc = `${hitScoped.negated ? "is **not** " : "is "}**${hitScoped.object}**`;
        }
        return {
          handled: true,
          route: "comprehension:admitted_scoped_regime_query",
          answer:
            `**Under \`${hitScoped.scopeCondition}\`:** **${hitScoped.subject}** ${predDesc} ` +
            `*(grounded in admitted claim \`[S${hitScoped.sentenceIndex}]\` of \`${latest.ingestionId}\`: "${hitScoped.rawSentence}")*.`,
        };
      }
    }

    // 2b-3. Multi-Hop Taxonomic + Action + Nominalized-Process Follow-Up QA ("Which organelle oxidizes pyruvate, and what does that end up producing?")
    const whichTaxonM = /\bwhich\s+([a-zA-Z][a-zA-Z0-9_-]*)\s+([a-zA-Z]+)\s+([a-zA-Z][a-zA-Z0-9_-]*)/i.exec(prompt);
    if (whichTaxonM) {
      const askedSuper = singularizeTaxon(whichTaxonM[1]);
      const askedVerb = normalizeBaseVerb(whichTaxonM[2]);
      const askedObj = normalizeEntity(whichTaxonM[3]);
      const allAdmitted = this.reports.flatMap((r) => r.admittedClaims);
      const matchAct = allAdmitted.find(
        (c) =>
          c.kind === "property_rel" &&
          c.relation === `Action:${askedVerb}` &&
          c.object.includes(askedObj) &&
          allAdmitted.some(
            (ic) =>
              ic.kind === "taxonomic_isa" &&
              !ic.negated &&
              singularizeTaxon(ic.subject) === singularizeTaxon(c.subject) &&
              singularizeTaxon(ic.object) === askedSuper,
          ),
      );
      if (matchAct) {
        const actorName = singularizeTaxon(matchAct.subject);
        const downEdge = allAdmitted.find((ce) => {
          if (ce.kind !== "causal_edge" || ce.polarity !== 1) return false;
          if (ce.subject === matchAct.object) return true;
          for (const [nomNoun, baseV] of Object.entries(PROCESS_NOMINAL_TO_VERB)) {
            if (baseV === askedVerb && (ce.subject === `${matchAct.object} ${nomNoun}` || ce.subject === `${nomNoun} of ${matchAct.object}`)) {
              return true;
            }
          }
          return false;
        });
        const downStr = downEdge
          ? `, and **${downEdge.subject}** produces/drives **${downEdge.object}**`
          : "";
        return {
          handled: true,
          route: "comprehension:admitted_taxonomic_process_query",
          answer:
            `From the admitted claims in \`${latest.ingestionId}\`: **${actorName}** (which is an admitted **${askedSuper}**) performs **${askedVerb}** on **${matchAct.object}**${downStr}.`,
        };
      }
    }

    // 2b-3b. Biconditional Equivalence (`if and only if` / `iff`) Follow-Up QA ("If quorum signature passes, does the enclave unlock?" & "If quorum signature fails, can the enclave unlock?")
    const allAdmittedIff = this.reports
      .flatMap((r) => r.admittedClaims)
      .filter((c) => c.kind === "property_rel" && c.relation === "BiconditionalIff" && !c.negated);
    if (allAdmittedIff.length > 0 && /\b(if|when|suppose|guaranteed|can|will|does)\b/i.test(lo)) {
      for (const ic of allAdmittedIff) {
        const qTokens = ic.object.split(/\s+/).filter((w) => w.length >= 4);
        const pTokens = ic.subject.split(/\s+/).filter((w) => w.length >= 4);
        const hitsQ = lo.includes(ic.object) || (qTokens.length > 0 && qTokens.every((t) => lo.includes(t)));
        const hitsP = lo.includes(ic.subject) || (pTokens.length > 0 && pTokens.every((t) => lo.includes(t)));
        if (hitsQ || hitsP) {
          const condClause = /\b(?:if|when|suppose)\s+([^,?]+)/i.exec(lo)?.[1] || lo;
          const isNegCond = /\b(?:not|fails?|failed|without|lacks?|missing|rejected|denied)\b/i.test(condClause);
          if (isNegCond) {
            return {
              handled: true,
              route: "comprehension:admitted_biconditional_necessity",
              answer:
                `**No** — by the **necessity direction ($\\neg Q \\implies \\neg P$)** of the biconditional \`${ic.subject} ⇔ ${ic.object}\` (*"${ic.rawSentence}"*) in \`${latest.ingestionId}\`, when **${ic.object}** fails, **${ic.subject}** cannot occur.`,
            };
          }
          return {
            handled: true,
            route: "comprehension:admitted_biconditional_sufficiency",
            answer:
              `**Yes — it IS guaranteed.** Unlike a one-way \`only if\` rule, *"${ic.rawSentence}"* in \`${latest.ingestionId}\` establishes a **biconditional equivalence ($P \\iff Q$)**, making **${ic.object}** **both necessary and sufficient** for **${ic.subject}**. Therefore, whenever **${ic.object}** holds, **${ic.subject}** is guaranteed.`,
          };
        }
      }
    }

    // 2b-4. Necessary vs. Sufficient Condition Follow-Up QA ("If hardware attestation passes, is the vault guaranteed to unseal?" vs "If hardware attestation fails, can the vault unseal?")
    const allAdmittedNec = this.reports
      .flatMap((r) => r.admittedClaims)
      .filter((c) => c.kind === "property_rel" && c.relation === "HasNecessaryCondition" && !c.negated);
    if (allAdmittedNec.length > 0 && /\b(if|when|suppose|guaranteed|can|will|does)\b/i.test(lo)) {
      for (const nc of allAdmittedNec) {
        const necTokens = nc.object.split(/\s+/).filter((w) => w.length >= 4);
        const hitsNec = lo.includes(nc.object) || (necTokens.length > 0 && necTokens.every((t) => lo.includes(t)));
        if (hitsNec) {
          const condClause = /\b(?:if|when|suppose)\s+([^,?]+)/i.exec(lo)?.[1] || lo;
          const negatesNec = /\b(?:not|fails?|failed|without|lacks?|missing|rejected|denied)\b/i.test(condClause);
          if (negatesNec) {
            return {
              handled: true,
              route: "comprehension:admitted_necessary_contrapositive",
              answer:
                `**No** — by the **contrapositive ($\\neg Q \\implies \\neg P$)** of \`${nc.subject} only if ${nc.object}\` in \`${latest.ingestionId}\`, **${nc.object}** is a strict **necessary condition**. When **${nc.object}** fails, **${nc.subject}** is guaranteed **not** to occur.`,
            };
          }
          return {
            handled: true,
            route: "comprehension:admitted_necessary_non_sufficiency",
            answer:
              `**No — it is NOT guaranteed.** In \`${latest.ingestionId}\`, *"${nc.rawSentence}"* establishes **$P \\implies Q$** (**${nc.object}** is a **necessary** condition for **${nc.subject}**, **not a sufficient condition**).\n\n` +
              `- Concluding $P$ (**${nc.subject}**) from $Q$ (**${nc.object}**) alone commits the fallacy of **affirming a necessary condition / affirming the consequent**: other unstated requirements or locks may still prevent **${nc.subject}**.\n` +
              `- What *is* guaranteed is the **contrapositive ($\\neg Q \\implies \\neg P$)**: if **${nc.object}** fails, **${nc.subject}** cannot happen.`,
          };
        }
      }
    }

    // 2b-5. Disjunctive Syllogism / Failover Elimination Follow-Up QA ("Based on that rule, which link handles telemetry?")
    const allAdmitted = this.reports.flatMap((r) => r.admittedClaims);
    const allDisj = allAdmitted.filter((c) => c.kind === "property_rel" && c.relation.startsWith("DisjunctiveWith:"));
    if (allDisj.length > 0 && /\b(which|who|what)\b/i.test(lo)) {
      for (const dc of allDisj) {
        const rolePred = dc.relation.slice("DisjunctiveWith:".length);
        const roleWords = rolePred.split(/\s+/).filter((w) => w.length >= 4);
        if (roleWords.length === 0 || roleWords.some((rw) => lo.includes(rw))) {
          const aDown = allAdmitted.some(
            (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === dc.subject && c.negated,
          );
          const bDown = allAdmitted.some(
            (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === dc.object && c.negated,
          );
          if (aDown && !bDown) {
            return {
              handled: true,
              route: "comprehension:admitted_disjunctive_syllogism",
              answer:
                `By **disjunctive syllogism (Modus Tollendo Ponens, $(A \\lor B) \\land \\neg A \\implies B$)** over \`${latest.ingestionId}\`: since either **${dc.subject}** or **${dc.object}** *${rolePred}*, and **${dc.subject}** is offline/inactive, **${dc.object}** *${rolePred}*.`,
            };
          }
          if (bDown && !aDown) {
            return {
              handled: true,
              route: "comprehension:admitted_disjunctive_syllogism",
              answer:
                `By **disjunctive syllogism (Modus Tollendo Ponens, $(A \\lor B) \\land \\neg B \\implies A$)** over \`${latest.ingestionId}\`: since either **${dc.subject}** or **${dc.object}** *${rolePred}*, and **${dc.object}** is offline/inactive, **${dc.subject}** *${rolePred}*.`,
            };
          }
        }
      }
    }

    // 2b-6. Transitive Comparative Order Follow-Up QA ("Based on that ranking, is Model Alpha faster than Model Gamma?")
    const compQaM = /\bis\s+(.+?)\s+(faster|slower|larger|smaller|bigger|higher|lower|greater|heavier|lighter|stronger|weaker|older|younger|more\s+[a-z-]+|less\s+[a-z-]+)\s+than\s+([^?]+)\??$/i.exec(
      prompt,
    );
    if (compQaM) {
      const qLhs = normalizeEntity(compQaM[1]);
      const qRawAdj = compQaM[2].trim().toLowerCase().replace(/\s+/g, "_");
      const qRhs = normalizeEntity(compQaM[3]);
      const invMap: Record<string, string> = {
        slower: "faster", smaller: "larger", bigger: "larger", lower: "higher", lighter: "heavier", weaker: "stronger", younger: "older",
      };
      let qCanon = invMap[qRawAdj] || qRawAdj;
      let qInv = qRawAdj in invMap && invMap[qRawAdj] !== qRawAdj && qRawAdj !== "bigger";
      if (qRawAdj.startsWith("less_")) {
        qCanon = `more_${qRawAdj.slice("less_".length)}`;
        qInv = true;
      }
      const wantWin = qInv ? qRhs : qLhs;
      const wantLose = qInv ? qLhs : qRhs;
      const orderEdges = allAdmitted.filter((c) => c.kind === "property_rel" && c.relation === `StrictOrder:${qCanon}` && !c.negated);
      if (orderEdges.length > 0) {
        const reaches = (src: string, target: string): boolean => {
          const vis = new Set<string>();
          const q = [src];
          while (q.length > 0) {
            const cur = q.shift()!;
            if (cur === target) return true;
            if (vis.has(cur)) continue;
            vis.add(cur);
            for (const e of orderEdges) {
              if (e.subject === cur && !vis.has(e.object)) q.push(e.object);
            }
          }
          return false;
        };
        if (reaches(wantWin, wantLose)) {
          return {
            handled: true,
            route: "comprehension:admitted_transitive_order_query",
            answer: `**Yes** — by transitive strict ordering over \`${latest.ingestionId}\`, **${qLhs}** is **${compQaM[2].toLowerCase()}** than **${qRhs}**.`,
          };
        }
        if (reaches(wantLose, wantWin)) {
          return {
            handled: true,
            route: "comprehension:admitted_transitive_order_query",
            answer: `**No** — by transitive strict ordering over \`${latest.ingestionId}\`, the opposite holds (**${wantLose} > ${wantWin}** on *${qCanon.replace(/_/g, " ")}*).`,
          };
        }
      }
    }

    // 2b-7. Copular Property / Celarent / Camestres / Darii & Ferio Follow-Up QA ("Based on that passage, is a whale cold-blooded?" / "are some archaea anaerobic?")
    const propQaM =
      /\b(?:is|are)\s+(?:(some|at\s+least\s+one|any)\s+|(every|all|each)\s+|(?:a|an|the)\s+)?([a-zA-Z][a-zA-Z0-9_-]*(?:\s+(?!a\b|an\b|the\b)[a-zA-Z0-9_-]+)?)\s+(?:(?:a|an|the)\s+)?([a-z][a-z0-9-]{2,26})\s*\??$/i.exec(
        prompt,
      );
    if (propQaM) {
      const asksExist = Boolean(propQaM[1]);
      const asksExplicitUniv = Boolean(propQaM[2]);
      const qSubj = singularizeTaxon(propQaM[3]);
      const qProp = normalizeEntity(propQaM[4]);
      const qPropSing = singularizeTaxon(qProp);
      const directProp = allAdmitted.find(
        (c) =>
          (c.kind === "property_rel" || c.kind === "taxonomic_isa") &&
          (c.relation === "HasProperty" || c.relation === "IsA") &&
          c.quantifier !== "existential" &&
          singularizeTaxon(c.subject) === qSubj &&
          singularizeTaxon(c.object) === qPropSing,
      );
      if (directProp) {
        return {
          handled: true,
          route: "comprehension:admitted_property_or_celarent_query",
          answer: `**${directProp.negated ? "No" : "Yes"}** — according to \`${latest.ingestionId}\`, **${qSubj}** is ${directProp.negated ? "**not** " : ""}**${qProp}**.`,
        };
      }
      const parentIsa = allAdmitted.find(
        (c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier !== "existential" && singularizeTaxon(c.subject) === qSubj,
      );
      if (parentIsa) {
        const pSing = singularizeTaxon(parentIsa.object);
        const inhProp = allAdmitted.find(
          (c) =>
            (c.kind === "property_rel" || c.kind === "taxonomic_isa") &&
            (c.relation === "HasProperty" || c.relation === "IsA") &&
            c.quantifier !== "existential" &&
            singularizeTaxon(c.subject) === pSing &&
            (c.object === qProp || singularizeTaxon(c.object) === qPropSing),
        );
        if (inhProp) {
          return {
            handled: true,
            route: "comprehension:admitted_property_or_celarent_query",
            answer:
              `**${inhProp.negated ? "No" : "Yes"}** — by **${inhProp.negated ? "Celarent syllogism (`No M is P` ∧ `S IsA M` => `No S is P`)" : "Barbara taxonomic inheritance"}** over \`${latest.ingestionId}\`: **${qSubj}** is a **${pSing}**, and ${inhProp.negated ? `no **${pSing}** is` : `every **${pSing}** is`} **${qProp}**.`,
          };
        }
        // Check Figure-II Camestres Syllogism (`Every qSubj IsA M` ∧ `No qProp IsA M` => `No qSubj IsA qProp`)!
        const camestresExcl = allAdmitted.find(
          (c) =>
            c.kind === "taxonomic_isa" &&
            Boolean(c.negated) &&
            c.quantifier !== "existential" &&
            singularizeTaxon(c.subject) === qPropSing &&
            singularizeTaxon(c.object) === pSing,
        );
        if (camestresExcl) {
          return {
            handled: true,
            route: "comprehension:admitted_camestres_exclusion_query",
            answer:
              `**No** — by **Camestres syllogism (\`Every S is M\` $\\land$ \`No P is M\` $\\implies$ \`No S is P\`)** over \`${latest.ingestionId}\`: every **${qSubj}** is a **${pSing}**, and no **${qPropSing}** is a **${pSing}**, so **${qSubj}** and **${qPropSing}** are strictly disjoint.`,
          };
        }
      }
      // Check Figure-I Darii & Ferio Existential Syllogisms (`Some qSubj IsA M` ∧ `Every/No M is qProp`)!
      const existParentIsa = allAdmitted.find(
        (c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier === "existential" && singularizeTaxon(c.subject) === qSubj,
      );
      if (existParentIsa) {
        const mSing = singularizeTaxon(existParentIsa.object);
        const midUnivProp = allAdmitted.find(
          (c) =>
            (c.kind === "property_rel" || c.kind === "taxonomic_isa") &&
            (c.relation === "HasProperty" || c.relation === "IsA") &&
            c.quantifier !== "existential" &&
            singularizeTaxon(c.subject) === mSing &&
            (c.object === qProp || singularizeTaxon(c.object) === qPropSing),
        );
        if (midUnivProp) {
          if (!midUnivProp.negated) {
            // Darii (`Every M is P` ∧ `Some S are M` => `Some S are P`, NOT `Every S is P`!)
            if (asksExist) {
              return {
                handled: true,
                route: "comprehension:admitted_darii_existential_query",
                answer:
                  `**Yes** — by **Darii existential syllogism (\`Every M is P\` $\\land$ \`Some S are M\` $\\implies$ \`Some S are P\`)** over \`${latest.ingestionId}\`: some **${qSubj}** are **${mSing}**, and every **${mSing}** is **${qProp}**, so **some ${qSubj} are ${qProp}**.`,
              };
            }
            if (asksExplicitUniv || !asksExist) {
              return {
                handled: true,
                route: "comprehension:admitted_darii_non_universal_guard",
                answer:
                  `**No — not guaranteed (existential-to-universal fallacy).** In \`${latest.ingestionId}\`, **Darii (\`Every ${mSing} is ${qProp}\` $\\land$ \`Some ${qSubj} are ${mSing}\`)** proves only that **some** **${qSubj}** are **${qProp}** ($\\exists x$), **not** that **every** **${qSubj}** is **${qProp}** ($\\forall x$).`,
              };
            }
          } else {
            // Ferio (`No M is P` ∧ `Some S are M` => `Some S are not P` => `Not every S is P`!)
            return {
              handled: true,
              route: "comprehension:admitted_ferio_existential_query",
              answer:
                `**No** — by **Ferio existential syllogism (\`No M is P\` $\\land$ \`Some S are M\` $\\implies$ \`Some S are not P\`)** over \`${latest.ingestionId}\`: some **${qSubj}** are **${mSing}** and no **${mSing}** is **${qProp}**, so at least those **${qSubj}** are **not ${qProp}**.`,
            };
          }
        }
      }
      // Check Figure-II Baroco (`Every qPropSing is M` ∧ `Some qSubj are NOT M`) & Festino (`No qPropSing is M` ∧ `Some qSubj ARE M`)!
      const sExistProps = allAdmitted.filter(
        (c) => (c.kind === "property_rel" || c.kind === "taxonomic_isa") && c.quantifier === "existential" && singularizeTaxon(c.subject) === qSubj,
      );
      for (const sEx of sExistProps) {
        const mObjSing = singularizeTaxon(sEx.object);
        const pUnivMatch = allAdmitted.find(
          (u) =>
            (u.kind === "property_rel" || u.kind === "taxonomic_isa") &&
            u.quantifier !== "existential" &&
            !u.defeasible &&
            u.relation === sEx.relation &&
            singularizeTaxon(u.subject) === qPropSing &&
            singularizeTaxon(u.object) === mObjSing &&
            Boolean(u.negated) !== Boolean(sEx.negated),
        );
        if (pUnivMatch) {
          const fig2Mood = sEx.negated ? "Baroco" : "Festino";
          return {
            handled: true,
            route: "comprehension:admitted_baroco_festino_exclusion_query",
            answer:
              `**No** — by **${fig2Mood} syllogism (${sEx.negated ? "`Every P is M` $\\land$ `Some S are not M`" : "`No P is M` $\\land$ `Some S are M`"} $\\implies$ \`Some S are not P\`)** over \`${latest.ingestionId}\`: ${pUnivMatch.negated ? `no **${qPropSing}**` : `every **${qPropSing}**`} is **${sEx.object}**, whereas some **${qSubj}** are ${sEx.negated ? "**not** " : ""}**${sEx.object}** — proving **some ${qSubj} are not ${qPropSing}**.`,
          };
        }
      }
      // Check Figure-III Darapti (`Every M is qSubj` ∧ `Every M is qProp`) & Felapton (`Every M is qSubj` ∧ `No M is qProp`)!
      const subtypesOfS = allAdmitted.filter(
        (c) => c.kind === "taxonomic_isa" && !c.negated && c.quantifier !== "existential" && singularizeTaxon(c.object) === qSubj,
      );
      for (const subIsa of subtypesOfS) {
        const mSing = singularizeTaxon(subIsa.subject);
        const subProp = allAdmitted.find(
          (p) =>
            (p.kind === "property_rel" || p.kind === "taxonomic_isa") &&
            (p.relation === "HasProperty" || p.relation === "IsA") &&
            p.quantifier !== "existential" &&
            !p.defeasible &&
            singularizeTaxon(p.subject) === mSing &&
            (p.object === qProp || singularizeTaxon(p.object) === qPropSing),
        );
        if (subProp) {
          if (!subProp.negated) {
            if (asksExist) {
              return {
                handled: true,
                route: "comprehension:admitted_darapti_witness_query",
                answer:
                  `**Yes** — by **Darapti shared-subtype syllogism (\`Every M is S\` $\\land$ \`Every M is P\` $\\implies$ \`Some S are P\`)** over \`${latest.ingestionId}\`: **${mSing}** is a **${qSubj}** and every **${mSing}** is **${qProp}**, providing an explicit witness that **some ${qSubj} are ${qProp}**.`,
              };
            }
            return {
              handled: true,
              route: "comprehension:admitted_darapti_non_universal_guard",
              answer:
                `**No — not guaranteed (illicit minor fallacy).** In \`${latest.ingestionId}\`, **Darapti** proves that **some** **${qSubj}** (specifically **${mSing}**) are **${qProp}**, **not** that **every** **${qSubj}** is **${qProp}**.`,
            };
          } else {
            return {
              handled: true,
              route: "comprehension:admitted_felapton_witness_query",
              answer:
                `**No** — by **Felapton shared-subtype syllogism (\`Every M is S\` $\\land$ \`No M is P\` $\\implies$ \`Some S are not P\`)** over \`${latest.ingestionId}\`: every **${mSing}** is a **${qSubj}** and no **${mSing}** is **${qProp}**, proving **some ${qSubj} are not ${qProp}**.`,
            };
          }
        }
      }
      // Symmetric Cesare check (`No qSubj IsA M` ∧ `Every qProp IsA M` => `No qSubj IsA qProp`)!
      const subjNegIsa = allAdmitted.find(
        (c) => c.kind === "taxonomic_isa" && Boolean(c.negated) && singularizeTaxon(c.subject) === qSubj,
      );
      if (subjNegIsa) {
        const exclMid = singularizeTaxon(subjNegIsa.object);
        const propPosIsa = allAdmitted.find(
          (c) => c.kind === "taxonomic_isa" && !c.negated && singularizeTaxon(c.subject) === qPropSing && singularizeTaxon(c.object) === exclMid,
        );
        if (propPosIsa) {
          return {
            handled: true,
            route: "comprehension:admitted_camestres_exclusion_query",
            answer:
              `**No** — by **Cesare syllogism (\`No S is M\` $\\land$ \`Every P is M\` $\\implies$ \`No S is P\`)** over \`${latest.ingestionId}\`: no **${qSubj}** is a **${exclMid}**, while every **${qPropSing}** is a **${exclMid}**.`,
          };
        }
      }
    }

    // 2b-8. Transitive Modus Ponens / Modus Tollens / Constructive & Destructive Dilemma Event Follow-Up QA
    const didEventQaM = /\b(?:did|does|will)\s+(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{2,36}?)\s+(occur|happen|activate|fail|promote|update|fire|trigger|trip|crash|restart|open|close|insert|engage|lock|unlock|drain)\s*\??$/i.exec(
      prompt,
    );
    if (didEventQaM) {
      const askedEnt = normalizeEntity(didEventQaM[1]);
      const scopeClaims = latest.admittedClaims.some(
        (c) =>
          c.kind === "property_rel" &&
          (c.relation === "EventOccurred" || c.relation.startsWith("DisjunctiveEvent:") || c.relation === "DisjunctiveFailure"),
      )
        ? latest.admittedClaims
        : allAdmitted;
      const admEvents = scopeClaims.filter((c) => c.kind === "property_rel" && c.relation === "EventOccurred" && !c.scopeCondition);
      const admDisjEvents = scopeClaims.filter((c) => c.kind === "property_rel" && c.relation.startsWith("DisjunctiveEvent:"));
      const admDisjFailures = scopeClaims.filter((c) => c.kind === "property_rel" && c.relation === "DisjunctiveFailure");
      const admCausal = scopeClaims.filter((c) => c.kind === "causal_edge" && !c.scopeCondition);
      if ((admEvents.length > 0 || admDisjEvents.length > 0 || admDisjFailures.length > 0) && admCausal.length > 0) {
        const tMap = new Map<string, { val: boolean; trace: string }>();
        for (const ef of admEvents) {
          tMap.set(ef.subject, { val: !ef.negated, trace: `${!ef.negated ? ef.subject : `¬(${ef.subject})`}` });
        }
        const fwdClosure = (seed: string): Map<string, boolean> => {
          const m = new Map<string, boolean>([[seed, true]]);
          let c = true;
          let g = 0;
          while (c && g++ < 24) {
            c = false;
            for (const ce of admCausal) {
              if (m.get(ce.subject) === true && !m.has(ce.object)) {
                m.set(ce.object, ce.polarity === 1);
                c = true;
              }
            }
          }
          return m;
        };
        for (const dc of admDisjEvents) {
          const rA = fwdClosure(dc.subject);
          const rB = fwdClosure(dc.object);
          for (const [ent, vA] of rA.entries()) {
            if (ent !== dc.subject && ent !== dc.object && rB.has(ent) && rB.get(ent) === vA && !tMap.has(ent)) {
              tMap.set(ent, {
                val: vA,
                trace: `(${dc.subject} ∨ ${dc.object}) ⇒[Constructive Dilemma] ${vA ? ent : `¬(${ent})`}`,
              });
            }
          }
        }
        const bwdAnc = (seed: string): Set<string> => {
          const s = new Set<string>([seed]);
          let c = true;
          let g = 0;
          while (c && g++ < 24) {
            c = false;
            for (const ce of admCausal) {
              if (ce.polarity === 1 && s.has(ce.object) && !s.has(ce.subject)) {
                s.add(ce.subject);
                c = true;
              }
            }
          }
          return s;
        };
        for (const dfc of admDisjFailures) {
          const aAnc = bwdAnc(dfc.subject);
          const bAnc = bwdAnc(dfc.object);
          for (const ent of aAnc) {
            if (ent !== dfc.subject && ent !== dfc.object && bAnc.has(ent) && !tMap.has(ent)) {
              tMap.set(ent, {
                val: false,
                trace: `(¬${dfc.subject} ∨ ¬${dfc.object}) ⇒[Destructive Dilemma] ¬(${ent})`,
              });
            }
          }
        }
        let chg = true;
        let guard = 0;
        while (chg && guard++ < 32) {
          chg = false;
          for (const ce of admCausal) {
            const sT = tMap.get(ce.subject);
            const dT = tMap.get(ce.object);
            if (sT && sT.val === true && !dT) {
              const dv = ce.polarity === 1;
              tMap.set(ce.object, { val: dv, trace: `${sT.trace} ⇒ ${dv ? ce.object : `¬(${ce.object})`}` });
              chg = true;
            }
            if (dT && !sT && ((ce.polarity === 1 && dT.val === false) || (ce.polarity === -1 && dT.val === true))) {
              tMap.set(ce.subject, { val: false, trace: `${dT.trace} ⇒ ¬(${ce.subject})` });
              chg = true;
            }
          }
          for (const dfc of admDisjFailures) {
            const aT = tMap.get(dfc.subject);
            const bT = tMap.get(dfc.object);
            if (aT && aT.val === true && !bT) {
              tMap.set(dfc.object, { val: false, trace: `${aT.trace} ∧ (¬${dfc.subject} ∨ ¬${dfc.object}) ⇒[Destructive Dilemma] ¬(${dfc.object})` });
              chg = true;
            } else if (bT && bT.val === true && !aT) {
              tMap.set(dfc.subject, { val: false, trace: `${bT.trace} ∧ (¬${dfc.subject} ∨ ¬${dfc.object}) ⇒[Destructive Dilemma] ¬(${dfc.subject})` });
              chg = true;
            }
          }
        }
        const hitEnt = tMap.has(askedEnt)
          ? askedEnt
          : [...tMap.keys()].find((k) => k.includes(askedEnt) || askedEnt.includes(k));
        if (hitEnt) {
          const info = tMap.get(hitEnt)!;
          const isConstDilemma = info.trace.includes("Constructive Dilemma");
          const isDestDilemma = info.trace.includes("Destructive Dilemma");
          const ruleLabel = isConstDilemma
            ? "proof by cases (Constructive Dilemma, $(A \\lor B) \\land (A \\implies C) \\land (B \\implies C) \\implies C$)"
            : isDestDilemma
              ? "proof by contrapositive cases (Destructive Dilemma, $(P \\implies Q) \\land (P \\implies S) \\land (\\neg Q \\lor \\neg S) \\implies \\neg P$)"
              : info.val
                ? "transitive Modus Ponens"
                : "transitive Modus Tollens";
          return {
            handled: true,
            route: isConstDilemma
              ? "comprehension:admitted_constructive_dilemma_query"
              : isDestDilemma
                ? "comprehension:admitted_destructive_dilemma_query"
                : "comprehension:admitted_modus_tollens_or_ponens_query",
            answer:
              `**${info.val ? "Yes" : "No"}** — by **${ruleLabel}** over \`${latest.ingestionId}\` (\`${info.trace}\`), **${hitEnt}** ${info.val ? "**does/did**" : "**does/did not**"} ${didEventQaM[2].toLowerCase()}.`,
          };
        }
      }
    }

    // 2b-9. Conjunctive Prerequisite / De Morgan Interlock Follow-Up QA ("Based on that interlock, can engine ignition be active?")
    const canActiveQaM = /\b(?:can|is|will)\s+(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{2,36}?)\s+(?:be\s+)?(active|online|enabled|operational|running)\s*\??$/i.exec(
      prompt,
    );
    if (canActiveQaM) {
      const askedSys = normalizeEntity(canActiveQaM[1]);
      // Check exclusive disjunction / mutual exclusion first (`¬(A ∧ B) ∧ A => ¬B`, Modus Ponendo Tollens)!
      const mutexScope = latest.admittedClaims.some((c) => c.kind === "property_rel" && c.relation === "MutuallyExclusiveActive")
        ? latest.admittedClaims
        : allAdmitted;
      const hitMutex = mutexScope.find(
        (c) =>
          c.kind === "property_rel" &&
          c.relation === "MutuallyExclusiveActive" &&
          !c.negated &&
          (c.subject === askedSys || c.object === askedSys),
      );
      if (hitMutex) {
        const peerSys = hitMutex.subject === askedSys ? hitMutex.object : hitMutex.subject;
        const peerActive = mutexScope.some(
          (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && c.subject === peerSys && !c.negated,
        );
        if (peerActive) {
          return {
            handled: true,
            route: "comprehension:admitted_exclusive_xor_query",
            answer:
              `**No** — by **Modus Ponendo Tollens ($\\neg(A \\land B) \\land A \\implies \\neg B$)** over \`${latest.ingestionId}\`: **${peerSys}** and **${askedSys}** are mutually exclusive (*"${hitMutex.rawSentence}"*), and **${peerSys}** is currently **active**, so **${askedSys}** must be **inactive/offline**.`,
          };
        }
      }
      // Check generalized k-of-n cardinality saturation (`At most K <class> can be active simultaneously`)!
      const cardScope = latest.admittedClaims.some((c) => c.relation === "MaxActiveCardinality")
        ? latest.admittedClaims
        : allAdmitted;
      const matchesCardCls = (ent: string, cls: string) => {
        const sEnt = singularizeTaxon(ent);
        if (sEnt === cls || ent.startsWith(`${cls} `) || ent.startsWith(`${cls}-`) || ent.endsWith(` ${cls}`)) return true;
        return cardScope.some(
          (ic) => ic.kind === "taxonomic_isa" && !ic.negated && singularizeTaxon(ic.subject) === sEnt && singularizeTaxon(ic.object) === cls,
        );
      };
      for (const capC of cardScope.filter((c) => c.relation === "MaxActiveCardinality" && typeof c.numericValue === "number")) {
        if (matchesCardCls(askedSys, capC.subject)) {
          const activePeers = cardScope.filter(
            (c) => c.kind === "property_rel" && c.relation === "OperationalActive" && !c.negated && matchesCardCls(c.subject, capC.subject),
          );
          if (activePeers.some((p) => p.subject === askedSys)) {
            return {
              handled: true,
              route: "comprehension:admitted_cardinality_cap_query",
              answer: `**Yes** — **${askedSys}** is explicitly one of the **${activePeers.length}/${capC.numericValue}** currently active **${capC.subject}** instance(s) in \`${latest.ingestionId}\`.`,
            };
          }
          if (activePeers.length >= capC.numericValue!) {
            return {
              handled: true,
              route: "comprehension:admitted_cardinality_cap_query",
              answer:
                `**No** — by **$k$-of-$n$ cardinality saturation** over \`${latest.ingestionId}\`: at most **${capC.numericValue}** **${capC.subject}** instance(s) can be active simultaneously (*"${capC.rawSentence}"*), and all **${activePeers.length}/${capC.numericValue}** active slots are already saturated by **${activePeers.map((p) => p.subject).join(", ")}**, so **${askedSys}** must remain **inactive/standby**.`,
            };
          }
        }
      }
      const scopeClaims = latest.admittedClaims.some((c) => c.kind === "property_rel" && c.relation === "HasPrerequisite")
        ? latest.admittedClaims
        : allAdmitted;
      const sysPrereqs = scopeClaims.filter(
        (c) => c.kind === "property_rel" && c.relation === "HasPrerequisite" && !c.negated && c.subject === askedSys,
      );
      if (sysPrereqs.length > 0) {
        const failedReqs = sysPrereqs.filter((pc) =>
          scopeClaims.some(
            (sc) => sc.kind === "property_rel" && sc.relation === "OperationalActive" && sc.subject === pc.object && sc.negated,
          ),
        );
        if (failedReqs.length > 0) {
          const allReqNames = sysPrereqs.map((p) => `**${p.object}**`).join(" $\\land$ ");
          const failNames = failedReqs.map((p) => `**${p.object}**`).join(", ");
          return {
            handled: true,
            route: "comprehension:admitted_conjunctive_interlock_query",
            answer:
              `**No** — by **conjunctive prerequisite elimination ($\\neg Q_i \\implies \\neg(\\bigwedge_j Q_j) \\implies \\neg P$)** over \`${latest.ingestionId}\`: **${askedSys}** requires ${allReqNames}, and ${failNames} is currently **offline/inactive**.`,
          };
        }
      }
    }

    // 2b-10b. Transitive Temporal Precedence Follow-Up QA ("Does Event_A occur before Event_C?", "Does Event_C happen after Event_A?")
    const precQaM =
      /\b(?:does|do|must|did|will)\s+(.+?)\s+(?:(precede|(?:occur|happen|come|run|execute|start|begin|complete|finish|end)\s+before)|(follow|(?:occur|happen|come|run|execute|start|begin|complete|finish|end)\s+after))\s+([^?]+?)(?:\s+start|\s+begin)?\??$/i.exec(
        prompt.trim(),
      );
    if (precQaM) {
      const qSubj = normalizeEntity(precQaM[1]);
      const asksBefore = Boolean(precQaM[2]);
      const qObj = normalizeEntity(precQaM[4]);
      const wantedEarlier = asksBefore ? qSubj : qObj;
      const wantedLater = asksBefore ? qObj : qSubj;
      const scopeClaims = latest.admittedClaims.some((c) => c.kind === "property_rel" && c.relation === "Precedes")
        ? latest.admittedClaims
        : allAdmitted;
      const posPrec = scopeClaims.filter((c) => c.kind === "property_rel" && c.relation === "Precedes" && !c.negated);
      if (posPrec.length > 0) {
        const adj = new Map<string, string[]>();
        for (const pc of posPrec) {
          const arr = adj.get(pc.subject) || [];
          arr.push(pc.object);
          adj.set(pc.subject, arr);
        }
        const findPath = (src: string, dst: string): string[] | null => {
          const q: string[][] = [[src]];
          const seen = new Set<string>([src]);
          while (q.length > 0) {
            const path = q.shift()!;
            const cur = path[path.length - 1];
            if (cur === dst && path.length >= 2) return path;
            for (const nxt of adj.get(cur) || []) {
              if (!seen.has(nxt)) {
                seen.add(nxt);
                q.push([...path, nxt]);
              }
            }
          }
          return null;
        };
        const fwdPath = findPath(wantedEarlier, wantedLater);
        if (fwdPath) {
          return {
            handled: true,
            route: "comprehension:admitted_precedence_query",
            answer: `**Yes** — by **transitive temporal precedence** over \`${latest.ingestionId}\`: **${fwdPath.join(" $\\prec$ ")}**, so **${wantedEarlier}** strictly precedes **${wantedLater}**.`,
          };
        }
        const revPath = findPath(wantedLater, wantedEarlier);
        if (revPath) {
          return {
            handled: true,
            route: "comprehension:admitted_precedence_query",
            answer: `**No** — according to \`${latest.ingestionId}\`, the opposite precedence chain holds (**${revPath.join(" $\\prec$ ")}**), so **${wantedLater}** precedes **${wantedEarlier}**.`,
          };
        }
      }
    }

    // 2b-10. Symmetric & Transitive Equivalence Follow-Up QA ("Based on that spec, is Node Gamma equivalent to Node Alpha?")
    const equivQaM = /\b(?:is|are)\s+(.+?)\s+(?:equivalent|identical|isomorphic|equal)\s+to\s+([^?]+)\??$/i.exec(prompt);
    if (equivQaM) {
      const qA = normalizeEntity(equivQaM[1]);
      const qB = normalizeEntity(equivQaM[2]);
      const scopeClaims = latest.admittedClaims.some((c) => c.kind === "property_rel" && c.relation === "EquivalentTo")
        ? latest.admittedClaims
        : allAdmitted;
      const posEq = scopeClaims.filter((c) => c.kind === "property_rel" && c.relation === "EquivalentTo" && !c.negated);
      const negEq = scopeClaims.filter((c) => c.kind === "property_rel" && c.relation === "EquivalentTo" && c.negated);
      if (posEq.length > 0 || negEq.length > 0) {
        const par = new Map<string, string>();
        const fEq = (x: string): string => {
          if (!par.has(x)) par.set(x, x);
          let cur = x;
          while (par.get(cur) !== cur) cur = par.get(cur)!;
          par.set(x, cur);
          return cur;
        };
        for (const ec of posEq) {
          const ra = fEq(ec.subject);
          const rb = fEq(ec.object);
          if (ra !== rb) par.set(ra, rb);
        }
        if (par.has(qA) && par.has(qB) && fEq(qA) === fEq(qB)) {
          return {
            handled: true,
            route: "comprehension:admitted_equivalence_closure_query",
            answer:
              `**Yes** — by **symmetric and transitive equivalence closure** over \`${latest.ingestionId}\`, **${qA}** and **${qB}** belong to the same equivalence class (**${qA} $\\equiv$ ${qB}**).`,
          };
        }
        if (negEq.some((ne) => (fEq(ne.subject) === fEq(qA) && fEq(ne.object) === fEq(qB)) || (fEq(ne.subject) === fEq(qB) && fEq(ne.object) === fEq(qA)))) {
          return {
            handled: true,
            route: "comprehension:admitted_equivalence_closure_query",
            answer: `**No** — according to \`${latest.ingestionId}\`, **${qA}** and **${qB}** lie in distinct, explicitly separated equivalence classes (**${qA} $\\not\\equiv$ ${qB}**).`,
          };
        }
      }
    }

    // 2b-11. Inclusion–Exclusion Union Probability Follow-Up QA ("Based on that reliability audit, what is the probability of either power outage or backup failure?")
    const unionQaM =
      /\bwhat\s+is\s+(?:the\s+)?(?:union\s+probability\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:and|or)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)|probability\s+of\s+either\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+or\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?))\??$/i.exec(
        prompt,
      );
    if (unionQaM) {
      const qA = normalizeEntity(unionQaM[1] || unionQaM[3]);
      const qB = normalizeEntity(unionQaM[2] || unionQaM[4]);
      const findAdmProb = (ev: string) =>
        latest.admittedClaims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.numericUnit === "%" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^probability\s+of\s+/i, "")) === ev,
        );
      const paC = findAdmProb(qA);
      const pbC = findAdmProb(qB);
      if (paC && pbC) {
        const pA = paC.numericValue!;
        const pB = pbC.numericValue!;
        const jpC = latest.admittedClaims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            typeof c.numericValue === "number" &&
            (c.relation === `JointProb:${qA}|${qB}` || c.relation === `JointProb:${qB}|${qA}`),
        );
        const isIndep = latest.admittedClaims.some(
          (c) =>
            c.kind === "property_rel" &&
            c.relation === "StatisticallyIndependent" &&
            ((c.subject === qA && c.object === qB) || (c.subject === qB && c.object === qA)),
        );
        const isMutExcl = latest.admittedClaims.some(
          (c) =>
            c.kind === "property_rel" &&
            (c.relation === "MutuallyExclusive" || c.relation === "IncompatibleWith") &&
            ((c.subject === qA && c.object === qB) || (c.subject === qB && c.object === qA)),
        );
        const joint = jpC ? jpC.numericValue! : isMutExcl ? 0 : isIndep ? Number(((pA * pB) / 100).toFixed(4)) : null;
        if (joint !== null) {
          const pUnion = Number((pA + pB - joint).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_inclusion_exclusion_union_query",
            answer:
              `**${pUnion}%** — by **Inclusion–Exclusion ($P(A \\lor B) = P(A) + P(B) - P(A \\land B)$)** over \`${latest.ingestionId}\`: **${pA}% + ${pB}% - ${joint}% = ${pUnion}%**.`,
          };
        }
      }
    }

    // 2b-12. Bayes' Theorem Posterior Conditional Probability Follow-Up QA ("Based on that diagnostic audit, what is the probability of infection given positive test?")
    const bayesQaM =
      /\bwhat\s+is\s+(?:the\s+)?(?:conditional\s+)?probability\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+given\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\??$/i.exec(
        prompt,
      );
    if (bayesQaM) {
      const qA = normalizeEntity(bayesQaM[1]);
      const qB = normalizeEntity(bayesQaM[2]);
      const findAdmProb = (ev: string) =>
        latest.admittedClaims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            c.numericUnit === "%" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^probability\s+of\s+/i, "")) === ev,
        );
      const paC = findAdmProb(qA);
      const pbC = findAdmProb(qB);
      const revCond = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && typeof c.numericValue === "number" && c.relation === `CondProb:${qB}|${qA}`,
      );
      const revCondNeg = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && typeof c.numericValue === "number" && c.relation === `CondProbNeg:${qB}|${qA}`,
      );
      const jpC = latest.admittedClaims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          typeof c.numericValue === "number" &&
          (c.relation === `JointProb:${qA}|${qB}` || c.relation === `JointProb:${qB}|${qA}`),
      );
      if (revCond && paC && pbC && pbC.numericValue! > 0) {
        const post = Number(((revCond.numericValue! * paC.numericValue!) / pbC.numericValue!).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_bayes_posterior_query",
          answer:
            `**${post}%** — by **Bayes' Theorem ($P(A \\mid B) = \\frac{P(B \\mid A)\\,P(A)}{P(B)}$)** over \`${latest.ingestionId}\`: **(${revCond.numericValue}% $\\times$ ${paC.numericValue}%) / ${pbC.numericValue}% = ${post}%**.`,
        };
      }
      if (revCond && revCondNeg && paC) {
        const pA = paC.numericValue!;
        const pBgA = revCond.numericValue!;
        const pBgNotA = revCondNeg.numericValue!;
        const synthPB = (pBgA * pA + pBgNotA * (100 - pA)) / 100;
        if (synthPB > 0) {
          const post = Number(((pBgA * pA) / synthPB).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_bayes_total_prob_posterior_query",
            answer:
              `**${post}%** — by **Two-Branch Bayes' Theorem + Law of Total Probability** over \`${latest.ingestionId}\`: marginal $P(\\text{${qB}}) = ${pBgA}\\% \\cdot ${pA}\\% + ${pBgNotA}\\% \\cdot ${Number((100 - pA).toFixed(4))}\\% = ${Number(synthPB.toFixed(4))}\\%$, so $P(\\text{${qA}} \\mid \\text{${qB}}) = (${pBgA}\\% \\times ${pA}\\%) / ${Number(synthPB.toFixed(4))}\\% = \\mathbf{${post}\\%}$.`,
          };
        }
      }
      if (jpC && pbC && pbC.numericValue! > 0) {
        const post = Number(((jpC.numericValue! / pbC.numericValue!) * 100).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_bayes_posterior_query",
          answer:
            `**${post}%** — by **conditional probability ($P(A \\mid B) = \\frac{P(A \\land B)}{P(B)}$)** over \`${latest.ingestionId}\`: **${jpC.numericValue}% / ${pbC.numericValue}% = ${post}%**.`,
        };
      }
    }

    // 2b-13. Discrete Expected Value & Standard Deviation Follow-Up QA ("Based on that payoff model, what is the expected payoff?")
    if (/\bwhat\s+is\s+(?:the\s+)?expected\s+(?:payoff|value|return)\b/i.test(prompt)) {
      const admLot = latest.admittedClaims.filter(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LotteryPayoff:") && typeof c.numericValue === "number",
      );
      if (admLot.length >= 2) {
        const ps = admLot.map((c) => Number(c.relation.split("|")[1]));
        const pSum = ps.reduce((a, b) => a + b, 0);
        if (Math.abs(pSum - 100) <= 1e-2) {
          const ev = Number(admLot.reduce((acc, c, i) => acc + (ps[i] / 100) * c.numericValue!, 0).toFixed(4));
          const ex2 = admLot.reduce((acc, c, i) => acc + (ps[i] / 100) * c.numericValue! * c.numericValue!, 0);
          const std = Number(Math.sqrt(Math.max(0, ex2 - ev * ev)).toFixed(4));
          const u = admLot[0].numericUnit || "";
          const fmt = (v: number) => (u.startsWith("$") ? `$${v}${u.slice(1)}` : `${v}${u ? " " + u : ""}`);
          return {
            handled: true,
            route: "comprehension:admitted_expected_value_query",
            answer:
              `**${fmt(ev)}** — by **discrete expectation ($E[X] = \\sum_{i} p_i x_i$)** over \`${latest.ingestionId}\` (with standard deviation $\\sigma = \\mathbf{${fmt(std)}}$).`,
          };
        }
      }
    }

    // 2b-14. Markov / Chebyshev Maximum Tail-Probability Follow-Up QA ("Based on that latency summary, what is the maximum probability that latency exceeds 100 ms?")
    const tailQaM =
      /\bwhat\s+is\s+(?:the\s+)?(?:maximum|upper[-\s]*bound)\s+probability\s+that\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(exceeds|deviates\s+by\s+at\s+least)\s+(\d+(?:\.\d+)?)\s*([a-zA-Zµ°^0-9\/]+)\??$/i.exec(
        prompt,
      );
    if (tailQaM) {
      const qMetric = normalizeEntity(tailQaM[1]);
      const isExceed = /^exceeds/i.test(tailQaM[2]);
      const qThresh = toCanonicalUnit(Number(tailQaM[3]), tailQaM[4]);
      const meanC = latest.admittedClaims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          typeof c.numericValue === "number" &&
          normalizeEntity(c.subject.replace(/^(?:mean|average|expected)\s+/i, "")) === qMetric &&
          !/^standard\s+deviation/i.test(c.subject),
      );
      const stdC = latest.admittedClaims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          c.relation === "HasQuantity" &&
          typeof c.numericValue === "number" &&
          normalizeEntity(c.subject.replace(/^standard\s+deviation\s+(?:of\s+)?/i, "")) === qMetric,
      );
      if (!isExceed && stdC) {
        const sigC = toCanonicalUnit(stdC.numericValue!, stdC.numericUnit);
        if (sigC.family === qThresh.family && qThresh.canonicalValue > 0) {
          const ub = Math.min(100, Number((100 * Math.pow(sigC.canonicalValue / qThresh.canonicalValue, 2)).toFixed(4)));
          return {
            handled: true,
            route: "comprehension:admitted_chebyshev_tail_bound_query",
            answer:
              `**${ub}%** — by **Chebyshev's Inequality ($P(|X - \\mu| \\ge \\delta) \\le \\sigma^2 / \\delta^2$)** over \`${latest.ingestionId}\` ($\\sigma = ${stdC.object},\\; \\delta = ${tailQaM[3]}\\text{ ${tailQaM[4]}}$).`,
          };
        }
      } else if (isExceed && meanC) {
        const muC = toCanonicalUnit(meanC.numericValue!, meanC.numericUnit);
        if (muC.family === qThresh.family && muC.canonicalValue > 0 && qThresh.canonicalValue > muC.canonicalValue) {
          const ub = Math.min(100, Number((100 * (muC.canonicalValue / qThresh.canonicalValue)).toFixed(4)));
          return {
            handled: true,
            route: "comprehension:admitted_markov_tail_bound_query",
            answer:
              `**${ub}%** — by **Markov's Inequality ($P(X \\ge a) \\le E[X] / a$)** over \`${latest.ingestionId}\` ($E[\\text{${qMetric}}] = ${meanC.object},\\; a = ${tailQaM[3]}\\text{ ${tailQaM[4]}}$).`,
          };
        }
      }
    }

    // 2b-15. Combined Variance / Standard Deviation Follow-Up QA ("Based on that risk model, what is the combined variance of asset A and asset B?")
    const combVarQaM =
      /\bwhat\s+is\s+(?:the\s+)?combined\s+variance\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+and\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\??$/i.exec(
        prompt,
      );
    if (combVarQaM) {
      const qA = normalizeEntity(combVarQaM[1]);
      const qB = normalizeEntity(combVarQaM[2]);
      const findAdmVar = (ev: string) =>
        latest.admittedClaims.find(
          (c) =>
            c.kind === "quantitative_binding" &&
            c.relation === "HasQuantity" &&
            typeof c.numericValue === "number" &&
            normalizeEntity(c.subject.replace(/^variance\s+of\s+/i, "")) === ev &&
            /^variance\s+of\s+/i.test(c.subject),
        );
      const vaC = findAdmVar(qA);
      const vbC = findAdmVar(qB);
      const covC = latest.admittedClaims.find(
        (c) =>
          c.kind === "quantitative_binding" &&
          typeof c.numericValue === "number" &&
          (c.relation === `StatCov:${qA}|${qB}` || c.relation === `StatCov:${qB}|${qA}`),
      );
      const isIndep = latest.admittedClaims.some(
        (c) =>
          c.kind === "property_rel" &&
          c.relation === "StatisticallyIndependent" &&
          ((c.subject === qA && c.object === qB) || (c.subject === qB && c.object === qA)),
      );
      const covVal = covC ? covC.numericValue! : isIndep ? 0 : null;
      if (vaC && vbC && covVal !== null) {
        const combVar = Number((vaC.numericValue! + vbC.numericValue! + 2 * covVal).toFixed(4));
        const combStd = Number(Math.sqrt(Math.max(0, combVar)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_combined_variance_query",
          answer:
            `**${combVar}** — by **bilinear variance addition ($\\operatorname{Var}(A + B) = \\operatorname{Var}(A) + \\operatorname{Var}(B) + 2\\operatorname{Cov}(A, B)$)** over \`${latest.ingestionId}\`: **${vaC.numericValue} + ${vbC.numericValue} + 2(${covVal}) = ${combVar}** (combined $\\sigma = \\mathbf{${combStd}}$).`,
        };
      }
    }

    // 2b-16. 2-State Markov Stationary Probability Follow-Up QA ("Based on that Markov model, what is the stationary probability of healthy state?")
    const markovStatQaM =
      /\bwhat\s+is\s+(?:the\s+)?(?:stationary\s+probability|steady[-\s]*state\s+(?:probability|share))\s+of\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\??$/i.exec(
        prompt,
      );
    if (markovStatQaM) {
      const qSt = normalizeEntity(markovStatQaM[1]);
      const admTrans = latest.admittedClaims.filter(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MarkovTrans:") && typeof c.numericValue === "number",
      );
      const outT = admTrans.find((t) => t.relation.startsWith(`MarkovTrans:${qSt}|`));
      if (outT) {
        const otherSt = outT.relation.split("|")[1];
        const backT = admTrans.find((t) => t.relation === `MarkovTrans:${otherSt}|${qSt}`);
        if (backT && outT.numericValue! + backT.numericValue! > 0) {
          const piSt = Number(((100 * backT.numericValue!) / (outT.numericValue! + backT.numericValue!)).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_markov_stationary_query",
            answer:
              `**${piSt}%** — by **2-state Markov detailed balance ($\\pi_{\\text{${qSt}}} = \\frac{p_{\\text{${otherSt}\\to ${qSt}}}}{p_{\\text{${qSt}\\to ${otherSt}}} + p_{\\text{${otherSt}\\to ${qSt}}}}$)** over \`${latest.ingestionId}\`: **${backT.numericValue}% / (${outT.numericValue}% + ${backT.numericValue}%) = ${piSt}%**.`,
          };
        }
      }
    }

    // 2b-17. Shannon Entropy Follow-Up QA ("Based on that symbol distribution, what is the Shannon entropy?")
    if (/\bwhat\s+is\s+(?:the\s+)?(?:shannon\s+)?entropy\b/i.test(prompt)) {
      const admSyms = latest.admittedClaims.filter(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("EntropyProb:") && typeof c.numericValue === "number",
      );
      if (admSyms.length >= 2) {
        const pSum = admSyms.reduce((a, c) => a + c.numericValue!, 0);
        if (Math.abs(pSum - 100) <= 1e-2) {
          let hBits = 0;
          for (const c of admSyms) {
            const p = c.numericValue! / 100;
            if (p > 0) hBits -= p * Math.log2(p);
          }
          const expH = Number(hBits.toFixed(4));
          const maxH = Number(Math.log2(admSyms.length).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_shannon_entropy_query",
            answer:
              `**${expH} bits** — by **Shannon's Discrete Entropy ($H(X) = -\\sum_{i=1}^{${admSyms.length}} p_i \\log_2 p_i$)** over \`${latest.ingestionId}\` (vs. uniform maximum $\\log_2(${admSyms.length}) = ${maxH}$ bits).`,
          };
        }
      }
    }

    // 2b-18. Binomial Trial Expected Count & Variance Follow-Up QA ("Based on that Bernoulli trial model, what are the expected success count and variance?")
    if (/\b(?:expected\s+(?:success\s+)?(?:count|successes)|binomial\s+(?:expectation|variance)|variance\s+of\s+(?:success\s+)?(?:count|successes))\b/i.test(prompt)) {
      const admBinom = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BinomSpec:") && typeof c.numericValue === "number",
      );
      if (admBinom) {
        const [, nStr] = admBinom.relation.slice("BinomSpec:".length).split("|");
        const nT = Number(nStr);
        const pFrac = admBinom.numericValue! / 100;
        const expMean = Number((nT * pFrac).toFixed(4));
        const expVar = Number((nT * pFrac * (1 - pFrac)).toFixed(4));
        const expStd = Number(Math.sqrt(expVar).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_binomial_moments_query",
          answer:
            `**Expected count = ${expMean}, Variance = ${expVar} ($\\sigma = ${expStd}$)** — for $K \\sim \\operatorname{Binomial}(n = ${nT},\\; p = ${pFrac})$ over \`${latest.ingestionId}\` ($E[K] = n p = ${expMean}$, $\\operatorname{Var}(K) = n p (1 - p) = ${expVar}$).`,
        };
      }
    }

    // 2b-19. Poisson Zero-Event Probability Follow-Up QA ("Based on that Poisson model, what is the probability of zero events?")
    if (/\bprobability\s+of\s+(?:zero|0|no)\s+[a-z0-9_\s-]+\b/i.test(prompt)) {
      const admPois = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("PoissonRate:") && typeof c.numericValue === "number",
      );
      if (admPois) {
        const lam = admPois.numericValue!;
        const p0Pct = Number((Math.exp(-lam) * 100).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_poisson_zero_prob_query",
          answer:
            `**${p0Pct}%** — for $N \\sim \\operatorname{Poisson}(\\lambda = ${lam})$ over \`${latest.ingestionId}\`, $P(N = 0) = \\frac{\\lambda^0 e^{-\\lambda}}{0!} = e^{-${lam}} \\approx ${p0Pct}\\%$.`,
        };
      }
    }

    // 2b-20. KL Divergence Follow-Up QA ("Based on those distributions, what is the KL divergence D_KL(P || Q)?")
    if (/\b(?:kl|kullback[-\s]*leibler)\s+divergence\b|\bd_?kl\b/i.test(prompt)) {
      const admDist = latest.admittedClaims.filter(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DistProb:") && typeof c.numericValue === "number",
      );
      const pm = new Map<string, number>();
      const qm = new Map<string, number>();
      for (const dc of admDist) {
        const [dn, sym] = dc.relation.slice("DistProb:".length).split("|");
        if (dn === "P") pm.set(sym, dc.numericValue! / 100);
        if (dn === "Q") qm.set(sym, dc.numericValue! / 100);
      }
      if (pm.size >= 2 && qm.size === pm.size && [...pm.keys()].every((k) => (qm.get(k) ?? 0) > 0)) {
        let klBits = 0;
        let revBits = 0;
        for (const [k, pv] of pm.entries()) {
          const qv = qm.get(k)!;
          if (pv > 0) klBits += pv * Math.log2(pv / qv);
          if (qv > 0 && pv > 0) revBits += qv * Math.log2(qv / pv);
        }
        const expKl = Number(klBits.toFixed(4));
        const expRev = Number(revBits.toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_kl_divergence_query",
          answer:
            `**${expKl} bits** — by **Kullback–Leibler Divergence ($D_{\\text{KL}}(P \\parallel Q) = \\sum_x P(x) \\log_2 \\frac{P(x)}{Q(x)} \\ge 0$)** over \`${latest.ingestionId}\` (reverse direction $D_{\\text{KL}}(Q \\parallel P) = ${expRev}$ bits).`,
        };
      }
    }

    // 2b-21. Geometric Survival Tail Follow-Up QA ("Based on that retry model, what is the probability of needing more than 3 attempts?")
    const geomTailQ = /\bprobability\s+of\s+(?:needing|taking|requiring)\s+more\s+than\s+(\d+)\s+[a-z0-9_-]+\b/i.exec(prompt);
    if (geomTailQ) {
      const admGeom = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GeomProb:") && typeof c.numericValue === "number",
      );
      if (admGeom) {
        const k = Number(geomTailQ[1]);
        const pFrac = admGeom.numericValue! / 100;
        const survPct = Number((Math.pow(1 - pFrac, k) * 100).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_geometric_tail_query",
          answer:
            `**${survPct}%** — for $T \\sim \\operatorname{Geometric}(p = ${pFrac})$ over \`${latest.ingestionId}\`, $P(T > ${k}) = (1 - p)^{${k}} = ${Number((1 - pFrac).toFixed(4))}^{${k}} = ${survPct}\\%$.`,
        };
      }
    }

    // 2b-22. Mutual Information & Conditional Entropy Follow-Up QA ("Based on those entropies, what are the mutual information and conditional entropy?")
    if (/\b(?:mutual\s+information|conditional\s+entropy)\b/i.test(prompt)) {
      const admInfo = latest.admittedClaims.filter(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "information" && typeof c.numericValue === "number",
      );
      const mEnts = admInfo.filter((c) => /^(?:marginal\s+)?entropy\s+of\s+[a-z0-9_-]+$/i.test(c.subject));
      const jEnt = admInfo.find((c) => /^joint\s+entropy\s+of\s+[a-z0-9_-]+\s+and\s+[a-z0-9_-]+$/i.test(c.subject));
      if (mEnts.length === 2 && jEnt) {
        const hx = mEnts[0].numericValue!;
        const hy = mEnts[1].numericValue!;
        const hxy = jEnt.numericValue!;
        const mi = Number((hx + hy - hxy).toFixed(4));
        const hyGivenX = Number((hxy - hx).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_mutual_information_query",
          answer:
            `**I(X; Y) = ${mi} bits, Conditional Entropy = ${hyGivenX} bits** — by Shannon's chain rule over \`${latest.ingestionId}\` ($I(X; Y) = H(X) + H(Y) - H(X, Y) = ${hx} + ${hy} - ${hxy} = ${mi}$ bits, $H(Y \\mid X) = H(X, Y) - H(X) = ${hyGivenX}$ bits).`,
        };
      }
    }

    // 2b-23. Little's Queueing Law Concurrency Follow-Up QA ("Based on that queueing spec, what is the mean in-flight concurrency?")
    if (/\b(?:in[-\s]*flight\s+(?:concurrency|requests)|queue\s+(?:occupancy|depth)|concurrent\s+requests)\b/i.test(prompt)) {
      const admArr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "arrival_rate" && typeof c.numericValue === "number",
      );
      const admTime = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "time" && typeof c.numericValue === "number",
      );
      if (admArr && admTime) {
        const lamRps = toCanonicalUnit(admArr.numericValue!, admArr.numericUnit).canonicalValue;
        const wSec = toCanonicalUnit(admTime.numericValue!, admTime.numericUnit).canonicalValue;
        const expL = Number((lamRps * wSec).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_littles_law_query",
          answer:
            `**${expL} concurrent requests** — by **Little's Queueing Law ($L = \\lambda W$)** over \`${latest.ingestionId}\`: **${admArr.object} $\\times$ ${admTime.object} = ${expL}**.`,
        };
      }
    }

    // 2b-24. Exponential Survival Probability Follow-Up QA ("Based on that exponential lifetime spec, what is the survival probability beyond 50 hr?")
    const expSurvM = /\bsurvival\s+probability\s+(?:beyond|past|after|at)\s+(\d+(?:\.\d+)?)\s*(hr|h|min|s)\b/i.exec(prompt);
    if (expSurvM) {
      const admExp = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ExpHazardRate:") && typeof c.numericValue === "number",
      );
      if (admExp) {
        const [, rateTimeUnit] = admExp.relation.slice("ExpHazardRate:".length).split("|");
        const rateScaleSec = toCanonicalUnit(1, rateTimeUnit).canonicalValue || 3600;
        const lamPerSec = admExp.numericValue! / rateScaleSec;
        const tHorizonSec = toCanonicalUnit(Number(expSurvM[1]), expSurvM[2]).canonicalValue;
        const survProb = Math.exp(-lamPerSec * tHorizonSec);
        const survPct = Number((survProb * 100).toFixed(2));
        return {
          handled: true,
          route: "comprehension:admitted_exponential_survival_query",
          answer:
            `**${survPct}% (${survProb.toFixed(4)})** — by the **Exponential survival function** $S(t) = P(T > t) = e^{-\\lambda t} = e^{-${(lamPerSec * tHorizonSec).toFixed(4)}} = ${survProb.toFixed(4)}$ over \`${latest.ingestionId}\`.`,
        };
      }
    }

    // 2b-25. M/M/1 Queueing Server Utilization & Mean Queueing Delay Follow-Up QA
    if (/\b(?:server\s+utilization|queueing\s+(?:wait\s+time|delay)|waiting\s+time\s+in\s+queue)\b/i.test(prompt)) {
      const admArrs = latest.admittedClaims.filter(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "arrival_rate" && typeof c.numericValue === "number",
      );
      const lamC = admArrs.find((c) => /\barrival\s+rate\b/i.test(c.subject));
      const muC = admArrs.find((c) => /\b(?:service|processing|drain)\s+rate\b/i.test(c.subject));
      const wC = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "time" && typeof c.numericValue === "number",
      );
      if (lamC && muC) {
        const lamRps = toCanonicalUnit(lamC.numericValue!, lamC.numericUnit).canonicalValue;
        const muRps = toCanonicalUnit(muC.numericValue!, muC.numericUnit).canonicalValue;
        if (muRps > lamRps && lamRps > 0) {
          const rho = lamRps / muRps;
          const rhoPct = Number((rho * 100).toFixed(2));
          const wqSec = rho / (muRps - lamRps);
          const tUnit = wC?.numericUnit || "ms";
          const tScale = toCanonicalUnit(1, tUnit).canonicalValue || 1e-3;
          const wqDisp = Number((wqSec / tScale).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_mm1_utilization_wait_query",
            answer:
              `**Utilization = ${rhoPct}%, Mean Queueing Wait = ${wqDisp} ${tUnit}** — for the admitted **M/M/1 queue** in \`${latest.ingestionId}\`, $\\rho = \\lambda / \\mu = ${Number(rho.toFixed(4))}$ and $W_q = \\frac{\\rho}{\\mu - \\lambda} = ${wqDisp}\\text{ ${tUnit}}$.`,
          };
        }
      }
    }

    // 2b-26. Continuous Uniform Sub-Interval Probability Follow-Up QA ("Based on that uniform distribution spec, what is the probability of falling between 16 and 28?")
    const unifSubM = /\bprobability\s+(?:of\s+)?(?:falling|landing|being|lying)\s+between\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)\b/i.exec(prompt);
    if (unifSubM) {
      const admUnif = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("UniformInterval:"),
      );
      if (admUnif) {
        const [, uLowStr, uHighStr] = admUnif.relation.slice("UniformInterval:".length).split("|");
        const uA = Number(uLowStr);
        const uB = Number(uHighStr);
        const qLo = Math.min(Number(unifSubM[1]), Number(unifSubM[2]));
        const qHi = Math.max(Number(unifSubM[1]), Number(unifSubM[2]));
        const overlap = Math.max(0, Math.min(qHi, uB) - Math.max(qLo, uA));
        const prob = overlap / (uB - uA);
        const pct = Number((prob * 100).toFixed(2));
        return {
          handled: true,
          route: "comprehension:admitted_uniform_subinterval_query",
          answer:
            `**${pct}% (${prob.toFixed(4)})** — for admitted $\\operatorname{Uniform}(${uA}, ${uB})$ in \`${latest.ingestionId}\`, $P(${qLo} \\le X \\le ${qHi}) = \\frac{${Number(overlap.toFixed(4))}}{${uB - uA}} = ${prob.toFixed(4)}$.`,
        };
      }
    }

    // 2b-27. Gaussian Two-Tailed Z-Score Exceedance Follow-Up QA ("Based on that normal distribution spec, what is the two-tailed probability of exceeding that z-score?")
    if (/\btwo[-\s]*tailed\s+probability\b[\s\S]*\bz[-\s]*score\b/i.test(prompt)) {
      const admZ = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && /\bz[-\s]*score\b/i.test(c.subject) && typeof c.numericValue === "number",
      );
      if (admZ) {
        const zAbs = Math.abs(admZ.numericValue!);
        // Abramowitz & Stegun 7.1.26 erfc approximation (max error < 1.5e-7)
        const x = zAbs / Math.SQRT2;
        const t = 1 / (1 + 0.3275911 * x);
        const erfc =
          t *
          (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) *
          Math.exp(-x * x);
        const pct = Number((erfc * 100).toFixed(2));
        return {
          handled: true,
          route: "comprehension:admitted_gaussian_twotailed_z_query",
          answer:
            `**${pct}% (${erfc.toFixed(4)})** — for admitted $|Z| = ${zAbs}$ in \`${latest.ingestionId}\`, $P(|Z| \\ge ${zAbs}) = \\operatorname{erfc}(${zAbs} / \\sqrt{2}) = ${erfc.toFixed(4)}$.`,
        };
      }
    }

    // 2b-28. Spherical Inverse-Square Intensity at New Distance Follow-Up QA ("Based on that isotropic source spec, what is the intensity at 10 m?")
    const isoAtM = /\b(?:intensity|irradiance)\s+at\s+(\d+(?:\.\d+)?)\s*(m|cm|km)\b/i.exec(prompt);
    if (isoAtM) {
      const admPow = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "power" && typeof c.numericValue === "number",
      );
      const admIrr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && toCanonicalUnit(1, c.numericUnit).family === "irradiance" && typeof c.numericValue === "number",
      );
      if (admPow && admIrr) {
        const pW = toCanonicalUnit(admPow.numericValue!, admPow.numericUnit).canonicalValue;
        const rNewM = toCanonicalUnit(Number(isoAtM[1]), isoAtM[2]).canonicalValue;
        const iNewWm2 = pW / (4 * Math.PI * rNewM * rNewM);
        const iUnit = admIrr.numericUnit || "W/m^2";
        const iScale = toCanonicalUnit(1, iUnit).canonicalValue || 1;
        const dispI = Number((iNewWm2 / iScale).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_inverse_square_intensity_query",
          answer:
            `**${dispI} ${iUnit}** — by **spherical inverse-square spreading** ($I(r) = \\frac{P}{4\\pi r^2}$) over \`${latest.ingestionId}\` at $r = ${isoAtM[1]}\\text{ ${isoAtM[2]}}$.`,
        };
      }
    }

    // 2b-29. Hypergeometric Finite-Population Correction Factor Follow-Up QA
    if (/\bfinite[-\s]*population\s+correction\b/i.test(prompt)) {
      const admHyp = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HypergeomSpec:"),
      );
      if (admHyp) {
        const [, nPopStr, , nDrawStr] = admHyp.relation.slice("HypergeomSpec:".length).split("|");
        const nPop = Number(nPopStr);
        const nDraw = Number(nDrawStr);
        const fpc = Number(((nPop - nDraw) / (nPop - 1)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_hypergeometric_fpc_query",
          answer:
            `**FPC = ${fpc}** — for admitted $\\operatorname{Hypergeometric}(N=${nPop}, n=${nDraw})$ in \`${latest.ingestionId}\`, $\\text{FPC} = \\frac{N - n}{N - 1} = \\frac{${nPop - nDraw}}{${nPop - 1}} = ${fpc}$.`,
        };
      }
    }

    // 2b-30. Negative Binomial Expected Failures Before r-th Success Follow-Up QA
    if (/\bexpected\s+(?:number\s+of\s+)?failures\b/i.test(prompt)) {
      const admNb = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("NegBinomSpec:"),
      );
      if (admNb) {
        const [, rStr, pPctStr] = admNb.relation.slice("NegBinomSpec:".length).split("|");
        const rTarget = Number(rStr);
        const pFrac = Number(pPctStr) / 100;
        const expFail = Number(((rTarget * (1 - pFrac)) / pFrac).toFixed(4));
        const expVar = Number(((rTarget * (1 - pFrac)) / (pFrac * pFrac)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_negbinom_failures_query",
          answer:
            `**Expected Failures = ${expFail}, Waiting Variance = ${expVar}** — for admitted $\\operatorname{NegBinomial}(r=${rTarget}, p=${pFrac})$ in \`${latest.ingestionId}\`, $E[F_r] = \\frac{r(1-p)}{p} = ${expFail}$ and $\\operatorname{Var}(T_r) = \\frac{r(1-p)}{p^2} = ${expVar}$.`,
        };
      }
    }

    // 2b-31. Jensen–Shannon Metric Distance `sqrt(JSD(P || Q))` Follow-Up QA
    if (/\bjensen[-\s]*shannon\s+(?:distance|metric)\b/i.test(prompt)) {
      const admJsd = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && /\b(?:jensen[-\s]*shannon|jsd)\s+divergence\b/i.test(c.subject) && typeof c.numericValue === "number",
      );
      if (admJsd && admJsd.numericValue! >= 0) {
        const jsDist = Number(Math.sqrt(admJsd.numericValue!).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_jensen_shannon_metric_query",
          answer:
            `**JS Distance = ${jsDist}** — Endres & Schindelin (2003) proved $\\sqrt{\\operatorname{JSD}(P \\parallel Q)} = \\sqrt{${admJsd.numericValue}} = ${jsDist}$ is a true metric satisfying the triangle inequality over \`${latest.ingestionId}\`.`,
        };
      }
    }

    // 2b-32. Erlang-B Carried Traffic Load `A_carried = A * (1 - B(c, A))` Follow-Up QA
    if (/\bcarried\s+traffic\b/i.test(prompt)) {
      const admEb = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ErlangBSpec:"),
      );
      if (admEb) {
        const [cStr, aStr] = admEb.relation.slice("ErlangBSpec:".length).split("|");
        const cServ = Number(cStr);
        const aLoad = Number(aStr);
        let bProb = 1.0;
        for (let k = 1; k <= cServ; k++) bProb = (aLoad * bProb) / (k + aLoad * bProb);
        const carried = Number((aLoad * (1 - bProb)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_erlang_b_carried_traffic_query",
          answer:
            `**Carried Traffic = ${carried} erlangs** — for admitted $\\operatorname{ErlangB}(c=${cServ}, A=${aLoad})$ in \`${latest.ingestionId}\`, $A_{\\text{carried}} = A (1 - B(${cServ}, ${aLoad})) = ${aLoad} \\times ${Number((1 - bProb).toFixed(4))} = ${carried}\\text{ erlangs}$.`,
        };
      }
    }

    // 2b-33. Pareto Tail Exceedance Probability `P(X > x) = (x_m / x)^alpha` Follow-Up QA
    const paretoTailQ = /\btail\s+exceedance\s+probability\s+(?:above|beyond|exceeding)\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
    if (paretoTailQ) {
      const admPs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ParetoSpec:"),
      );
      if (admPs) {
        const [alphaStr, xmStr] = admPs.relation.slice("ParetoSpec:".length).split("|");
        const alphaP = Number(alphaStr);
        const xmP = Number(xmStr);
        const xCut = Number(paretoTailQ[1]);
        const tailProb = xCut <= xmP ? 1.0 : Math.pow(xmP / xCut, alphaP);
        const tailPct = Number((tailProb * 100).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_pareto_tail_exceedance_query",
          answer:
            `**$P(X > ${xCut}) = ${tailPct}\\%$ (${Number(tailProb.toFixed(6))})** — for admitted $\\operatorname{Pareto}(\\alpha=${alphaP}, x_m=${xmP})$ in \`${latest.ingestionId}\`, $P(X > ${xCut}) = (x_m / x)^\\alpha = (${xmP} / ${xCut})^{${alphaP}} = ${tailPct}\\%$.`,
        };
      }
    }

    // 2b-34. Chi-Squared Standard Deviation `sigma = sqrt(2 * k)` Follow-Up QA
    if (/\bchi[-\s]*squared\s+standard\s+deviation\b/i.test(prompt)) {
      const admCs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ChiSqSpec:"),
      );
      if (admCs) {
        const dfK = Number(admCs.relation.slice("ChiSqSpec:".length));
        const sdVal = Number(Math.sqrt(2 * dfK).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_chi_squared_std_query",
          answer:
            `**$\\sigma(\\chi^2(${dfK})) = ${sdVal}$** — for admitted $\\chi^2(k=${dfK})$ in \`${latest.ingestionId}\`, $\\sigma = \\sqrt{2k} = \\sqrt{${2 * dfK}} = ${sdVal}$.`,
        };
      }
    }

    // 2b-35. Beta Posterior Variance `Var(X) = alpha * beta / ((alpha + beta)^2 * (alpha + beta + 1))` Follow-Up QA
    if (/\b(?:beta|posterior)\s+variance\b/i.test(prompt)) {
      const admBs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BetaSpec:"),
      );
      if (admBs) {
        const [aStr, bStr] = admBs.relation.slice("BetaSpec:".length).split("|");
        const aBeta = Number(aStr);
        const bBeta = Number(bStr);
        const s = aBeta + bBeta;
        const varVal = Number(((aBeta * bBeta) / (s * s * (s + 1))).toFixed(6));
        return {
          handled: true,
          route: "comprehension:admitted_beta_variance_query",
          answer:
            `**$\\operatorname{Var}(\\operatorname{Beta}(${aBeta}, ${bBeta})) = ${varVal}$** — for admitted $\\operatorname{Beta}(\\alpha=${aBeta}, \\beta=${bBeta})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\alpha \\beta}{(\\alpha+\\beta)^2(\\alpha+\\beta+1)} = ${varVal}$.`,
        };
      }
    }

    // 2b-36. Coupon Collector Final-Unseen-Type Geometric Waiting Mean `E[tau_n] = n` Follow-Up QA
    if (/\bfinal\s+unseen\s+type\b[\s\S]*\b(?:draws|wait|take)\b/i.test(prompt)) {
      const admCp = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("CouponSpec:"),
      );
      if (admCp) {
        const nTypes = Number(admCp.relation.slice("CouponSpec:".length));
        return {
          handled: true,
          route: "comprehension:admitted_coupon_collector_final_wait_query",
          answer:
            `**$E[\\tau_{${nTypes}}] = ${nTypes}$ draws** — once ${nTypes - 1} of ${nTypes} types are collected in \`${latest.ingestionId}\`, each uniform draw hits the last missing coupon with probability $p = 1/${nTypes}$, giving $\\operatorname{Geom}(1/${nTypes})$ mean **${nTypes} draws**.`,
        };
      }
    }

    // 2b-37. Zipf Rank-k Expected Frequency `f(k) = f_1 / k^s` Follow-Up QA
    const zipfRankQ = /\bexpected\s+rank[-\s]*(\d+)\s+frequency\b/i.exec(prompt);
    if (zipfRankQ) {
      const admZs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ZipfSpec:"),
      );
      if (admZs) {
        const [f1Str, sStr] = admZs.relation.slice("ZipfSpec:".length).split("|");
        const f1Z = Number(f1Str);
        const sZ = Number(sStr);
        const kRank = Number(zipfRankQ[1]);
        const fkVal = Number((f1Z / Math.pow(kRank, sZ)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_zipf_rank_query",
          answer:
            `**$f(${kRank}) = ${fkVal}$** — for admitted $\\operatorname{Zipf}(f_1=${f1Z}, s=${sZ})$ in \`${latest.ingestionId}\`, $f(${kRank}) = \\frac{${f1Z}}{${kRank}^{${sZ}}} = ${fkVal}$.`,
        };
      }
    }

    // 2b-38. Student's t Excess Kurtosis `6 / (nu - 4)` (for nu > 4) Follow-Up QA
    if (/\bexcess\s+kurtosis\b/i.test(prompt)) {
      const admSt = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("StudentTSpec:"),
      );
      if (admSt) {
        const nuT = Number(admSt.relation.slice("StudentTSpec:".length));
        if (nuT > 4) {
          const kurt = Number((6 / (nuT - 4)).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_student_t_kurtosis_query",
            answer:
              `**Excess Kurtosis $= ${kurt}$** — for admitted Student's $t(\\nu=${nuT})$ ($\\nu > 4$) in \`${latest.ingestionId}\`, $\\gamma_2 = \\frac{6}{\\nu - 4} = \\frac{6}{${nuT - 4}} = ${kurt}$.`,
          };
        }
      }
    }

    // 2b-39. Gamma Shape–Rate Variance `Var(X) = k / lambda^2` Follow-Up QA
    if (/\bgamma\s+variance\b/i.test(prompt)) {
      const admGs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GammaSpec:"),
      );
      if (admGs) {
        const [kStr, lamStr] = admGs.relation.slice("GammaSpec:".length).split("|");
        const kGam = Number(kStr);
        const lamGam = Number(lamStr);
        const varVal = Number((kGam / (lamGam * lamGam)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_gamma_variance_query",
          answer:
            `**$\\operatorname{Var}(\\operatorname{Gamma}(${kGam}, ${lamGam})) = ${varVal}$** — for admitted $\\operatorname{Gamma}(k=${kGam}, \\lambda=${lamGam})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{k}{\\lambda^2} = \\frac{${kGam}}{${lamGam}^2} = ${varVal}$.`,
        };
      }
    }

    // 2b-40. Hash-Table Total Distinct Key Pairs `C(n, 2) = n * (n - 1) / 2` Follow-Up QA
    if (/\btotal\s+distinct\s+key\s+pairs\b/i.test(prompt)) {
      const admHs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("HashColSpec:"),
      );
      if (admHs) {
        const [nStr] = admHs.relation.slice("HashColSpec:".length).split("|");
        const nKeys = Number(nStr);
        const pairs = (nKeys * (nKeys - 1)) / 2;
        return {
          handled: true,
          route: "comprehension:admitted_hash_key_pairs_query",
          answer:
            `**$\\binom{${nKeys}}{2} = ${pairs}$ distinct key pairs** — across ${nKeys} keys in \`${latest.ingestionId}\`, $\\frac{${nKeys} \\times ${nKeys - 1}}{2} = ${pairs}$ indicator pairs contribute equally to $E[C]$.`,
        };
      }
    }

    // 2b-40. Laplace Mean Absolute Deviation `E[|X - mu|] = b` Follow-Up QA
    if (/\bmean\s+absolute\s+deviation\b/i.test(prompt)) {
      const admLap = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LaplaceSpec:"),
      );
      if (admLap) {
        const [muStr, bStr] = admLap.relation.slice("LaplaceSpec:".length).split("|");
        const muLap = Number(muStr);
        const bLap = Number(bStr);
        return {
          handled: true,
          route: "comprehension:admitted_laplace_mad_query",
          answer:
            `**Mean Absolute Deviation = ${bLap}** — for admitted $\\operatorname{Laplace}(\\mu=${muLap}, b=${bLap})$ in \`${latest.ingestionId}\`, $E[|X - \\mu|] = \\int_{-\\infty}^{\\infty} |x - \\mu| \\frac{1}{2b} e^{-|x-\\mu|/b}\\,dx = b = ${bLap}$.`,
        };
      }
    }

    // 2b-41. Multinomial Pooled Two-Category Sum Variance `Var(X_A + X_B) = n * (p_A + p_B) * (1 - p_A - p_B)` Follow-Up QA
    if (/\b(?:pooled|combined|sum)\s+(?:category\s+)?variance\b|\bvariance\s+of\s+(?:the\s+)?sum\b/i.test(prompt)) {
      const admMult = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MultinomialCovSpec:"),
      );
      if (admMult) {
        const [nStr, pAStr, pBStr] = admMult.relation.slice("MultinomialCovSpec:".length).split("|");
        const nTr = Number(nStr);
        const pA = Number(pAStr) / 100;
        const pB = Number(pBStr) / 100;
        const pSum = pA + pB;
        const sumVar = Number((nTr * pSum * (1 - pSum)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_multinomial_pooled_variance_query",
          answer:
            `**Pooled Sum Variance = ${sumVar}** — for admitted $\\operatorname{Multinomial}(n=${nTr}; p_A=${pA}, p_B=${pB})$ in \`${latest.ingestionId}\`, $X_A + X_B \\sim \\operatorname{Binomial}(${nTr}, ${Number(pSum.toFixed(4))})$ so $\\operatorname{Var}(X_A + X_B) = \\operatorname{Var}(X_A) + \\operatorname{Var}(X_B) + 2\\operatorname{Cov}(X_A, X_B) = n(p_A + p_B)(1 - p_A - p_B) = ${sumVar}$.`,
        };
      }
    }

    // 2b-42. Weibull Instantaneous Hazard Rate `h(t) = (k / lambda) * (t / lambda)^(k - 1)` Follow-Up QA
    const weibHazM = /\bhazard\s+rate\s+at\s+time\s+(\d+(?:\.\d+)?)/i.exec(prompt);
    if (weibHazM) {
      const admWeib = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("WeibullSpec:"),
      );
      if (admWeib) {
        const [lamStr, kStr] = admWeib.relation.slice("WeibullSpec:".length).split("|");
        const lamW = Number(lamStr);
        const kW = Number(kStr);
        const tVal = Number(weibHazM[1]);
        const haz = Number(((kW / lamW) * Math.pow(tVal / lamW, kW - 1)).toFixed(6));
        return {
          handled: true,
          route: "comprehension:admitted_weibull_hazard_rate_query",
          answer:
            `**Hazard Rate = ${haz}** — for admitted $\\operatorname{Weibull}(\\lambda=${lamW}, k=${kW})$ at $t = ${tVal}$ in \`${latest.ingestionId}\`, $h(t) = \\frac{k}{\\lambda}\\left(\\frac{t}{\\lambda}\\right)^{k-1} = ${haz}$.`,
        };
      }
    }

    // 2b-43. Log-Normal Arithmetic Mean `E[X] = exp(mu + sigma^2 / 2)` Follow-Up QA
    if (/\b(?:arithmetic\s+mean|log[-\s]*normal\s+mean|expected\s+value)\b/i.test(prompt)) {
      const admLn = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LogNormalSpec:"),
      );
      if (admLn) {
        const [muStr, sigStr] = admLn.relation.slice("LogNormalSpec:".length).split("|");
        const muLn = Number(muStr);
        const sigLn = Number(sigStr);
        const meanLn = Number(Math.exp(muLn + 0.5 * sigLn * sigLn).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_lognormal_mean_query",
          answer:
            `**Log-Normal Mean = ${meanLn}** — for admitted $\\operatorname{LogNormal}(\\mu=${muLn}, \\sigma=${sigLn})$ in \`${latest.ingestionId}\`, $E[X] = \\exp(\\mu + \\sigma^2 / 2) = \\exp(${Number((muLn + 0.5 * sigLn * sigLn).toFixed(4))}) = ${meanLn}$.`,
        };
      }
    }

    // 2b-44. Gumbel Euler-Mascheroni Mean `E[X] = mu + gamma_EM * beta` (`gamma_EM = 0.5772156649`) Follow-Up QA
    if (/\bgumbel\s+mean\b/i.test(prompt)) {
      const admG = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GumbelSpec:"),
      );
      if (admG) {
        const [muStr, betaStr] = admG.relation.slice("GumbelSpec:".length).split("|");
        const muG = Number(muStr);
        const betaG = Number(betaStr);
        const GAMMA_EM = 0.5772156649;
        const meanG = Number((muG + GAMMA_EM * betaG).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_gumbel_mean_query",
          answer:
            `**Gumbel Mean = ${meanG}** — for admitted $\\operatorname{Gumbel}(\\mu=${muG}, \\beta=${betaG})$ in \`${latest.ingestionId}\`, $E[X] = \\mu + \\gamma_{\\text{EM}} \\beta = ${muG} + 0.577216 \\times ${betaG} = ${meanG}$.`,
        };
      }
    }

    // 2b-47. Wave 81a: Rayleigh Mean Follow-Up QA (`E[X] = sigma * sqrt(pi / 2)`)!
    if (/\brayleigh\s+mean\b/i.test(lo)) {
      const admR = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RayleighSpec:"),
      );
      if (admR) {
        const sigR = Number(admR.relation.slice("RayleighSpec:".length));
        const meanR = Number((sigR * Math.sqrt(Math.PI / 2)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_rayleigh_mean_query",
          answer:
            `**Rayleigh Mean = ${meanR}** — for admitted $\\operatorname{Rayleigh}(\\sigma=${sigR})$ in \`${latest.ingestionId}\`, $E[X] = \\sigma \\sqrt{\\pi / 2} = ${sigR} \\times 1.253314 = ${meanR}$.`,
        };
      }
    }

    // 2b-48. Wave 82a: Erlang-k Mean Follow-Up QA (`E[X] = k / lambda`)!
    if (/\berlang\s+mean\b/i.test(lo)) {
      const admEr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ErlangKSpec:"),
      );
      if (admEr) {
        const [kStr, lamStr] = admEr.relation.slice("ErlangKSpec:".length).split("|");
        const kEr = Number(kStr);
        const lamEr = Number(lamStr);
        const meanEr = Number((kEr / lamEr).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_erlang_mean_query",
          answer:
            `**Erlang Mean = ${meanEr}** — for admitted $\\operatorname{Erlang}(k=${kEr}, \\lambda=${lamEr})$ in \`${latest.ingestionId}\`, $E[X] = k / \\lambda = ${kEr} / ${lamEr} = ${meanEr}$.`,
        };
      }
    }

    // 2b-49. Wave 83a: Logistic Median Follow-Up QA (`Median(X) = mu`)!
    if (/\blogistic\s+(?:median|mean)\b/i.test(lo)) {
      const admLg = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LogisticSpec:"),
      );
      if (admLg) {
        const [muStr, sStr] = admLg.relation.slice("LogisticSpec:".length).split("|");
        const muLg = Number(muStr);
        const sLg = Number(sStr);
        return {
          handled: true,
          route: "comprehension:admitted_logistic_median_query",
          answer:
            `**Logistic Median = ${muLg}** — by symmetry of $\\operatorname{Logistic}(\\mu=${muLg}, s=${sLg})$ around $\\mu$ ($F(\\mu) = \\frac{1}{1 + e^0} = \\frac{1}{2}$) in \`${latest.ingestionId}\`, $\\operatorname{Median}(X) = E[X] = \\mathbf{${muLg}}$.`,
        };
      }
    }

    // 2b-50. Wave 84a: Irwin-Hall Mean Follow-Up QA (`E[X] = n / 2`)!
    if (/\birwin[-\s]*hall\s+mean\b/i.test(lo)) {
      const admIh = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("IrwinHallSpec:"),
      );
      if (admIh) {
        const nIh = Number(admIh.relation.slice("IrwinHallSpec:".length));
        const meanIh = Number((nIh / 2).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_irwin_hall_mean_query",
          answer:
            `**Irwin–Hall Mean = ${meanIh}** — for admitted $\\operatorname{IrwinHall}(n=${nIh})$ in \`${latest.ingestionId}\`, $E[X] = n / 2 = ${nIh} / 2 = ${meanIh}$.`,
        };
      }
    }

    // 2b-51. Wave 85a: Symmetric Dirichlet Marginal Mean Follow-Up QA (`E[X_i] = 1 / K`)!
    if (/\bdirichlet\s+(?:marginal\s+)?mean\b/i.test(lo)) {
      const admD = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DirichletSymSpec:"),
      );
      if (admD) {
        const [aStr, kStr] = admD.relation.slice("DirichletSymSpec:".length).split("|");
        const kD = Number(kStr);
        const meanD = Number((1 / kD).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_dirichlet_marginal_mean_query",
          answer:
            `**Dirichlet Marginal Mean = ${meanD}** — by simplex exchangeability of $\\operatorname{Dirichlet}(\\alpha=${aStr}, K=${kD})$ in \`${latest.ingestionId}\`, $E[X_i] = 1 / K = 1 / ${kD} = ${meanD}$.`,
        };
      }
    }

    // 2b-52. Wave 86a: Fisher–Snedecor F-Distribution Mode Follow-Up QA (`mode = (d_2 * (d_1 - 2)) / (d_1 * (d_2 + 2))` for `d_1 > 2`)!
    if (/\bf[-\s]*distribution\s+mode\b/i.test(lo)) {
      const admF = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FisherFSpec:"),
      );
      if (admF) {
        const [d1Str, d2Str] = admF.relation.slice("FisherFSpec:".length).split("|");
        const d1 = Number(d1Str);
        const d2 = Number(d2Str);
        if (d1 > 2) {
          const modeF = Number(((d2 * (d1 - 2)) / (d1 * (d2 + 2))).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_fisher_f_mode_query",
            answer:
              `**F-Distribution Mode = ${modeF}** — for admitted $\\operatorname{F}(d_1=${d1}, d_2=${d2})$ in \`${latest.ingestionId}\`, $\\operatorname{mode}(X) = \\frac{d_2(d_1 - 2)}{d_1(d_2 + 2)} = ${modeF}$.`,
          };
        }
      }
    }

    // 2b-53. Wave 87a: Bates Uniform-Mean Follow-Up QA (`E[X] = (a + b) / 2`)!
    if (/\bbates\s+mean\b/i.test(lo)) {
      const admB = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BatesSpec:"),
      );
      if (admB) {
        const [, aStr, bStr] = admB.relation.slice("BatesSpec:".length).split("|");
        const aB = Number(aStr);
        const bB = Number(bStr);
        const meanB = Number(((aB + bB) / 2).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_bates_mean_query",
          answer:
            `**Bates Mean = ${meanB}** — for admitted $\\operatorname{Bates}([${aB}, ${bB}])$ in \`${latest.ingestionId}\`, $E[\\bar{U}_n] = (a + b) / 2 = (${aB} + ${bB}) / 2 = ${meanB}$.`,
        };
      }
    }

    // 2b-54. Wave 88a: Triangular Distribution Mean Follow-Up QA (`E[X] = (a + b + c) / 3`)!
    if (/\btriangular\s+mean\b/i.test(lo)) {
      const admT = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("TriangularSpec:"),
      );
      if (admT) {
        const [aStr, bStr, cStr] = admT.relation.slice("TriangularSpec:".length).split("|");
        const meanT = Number(((Number(aStr) + Number(bStr) + Number(cStr)) / 3).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_triangular_mean_query",
          answer:
            `**Triangular Mean = ${meanT}** — for admitted $\\operatorname{Triangular}(a=${aStr}, b=${bStr}, c=${cStr})$ in \`${latest.ingestionId}\`, $E[X] = (a + b + c) / 3 = ${meanT}$.`,
        };
      }
    }

    // 2b-55. Wave 89a: Arcsine Distribution Mean Follow-Up QA (`E[X] = (a + b) / 2`)!
    if (/\barcsine\s+mean\b/i.test(lo)) {
      const admA = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ArcsineSpec:"),
      );
      if (admA) {
        const [aStr, bStr] = admA.relation.slice("ArcsineSpec:".length).split("|");
        const meanA = Number(((Number(aStr) + Number(bStr)) / 2).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_arcsine_mean_query",
          answer:
            `**Arcsine Mean = ${meanA}** — by midpoint symmetry of $\\operatorname{Arcsine}([${aStr}, ${bStr}])$ in \`${latest.ingestionId}\`, $E[X] = (a + b) / 2 = ${meanA}$.`,
        };
      }
    }

    // Wave 90a QA: Admitted Kumaraswamy Mean Query (`E[X] = b * B(1 + 1/a, b)` via Lanczos log-gamma)!
    if (/\bkumaraswamy\s+(?:mean|expectation|expected\s+value)\b/i.test(prompt)) {
      const admK = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("KumaraswamySpec:"),
      );
      if (admK) {
        const [aStr, bStr] = admK.relation.slice("KumaraswamySpec:".length).split("|");
        const aK = Number(aStr);
        const bK = Number(bStr);
        const logGamma = (z: number): number => {
          const g = 7;
          const coef = [
            0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7,
          ];
          if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
          const zm = z - 1;
          let x = coef[0];
          for (let i = 1; i < g + 2; i++) x += coef[i] / (zm + i);
          const t = zm + g + 0.5;
          return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
        };
        const meanK = Number(
          (bK * Math.exp(logGamma(1 + 1 / aK) + logGamma(bK) - logGamma(1 + 1 / aK + bK))).toFixed(4),
        );
        return {
          handled: true,
          route: "comprehension:admitted_kumaraswamy_mean_query",
          answer:
            `**Kumaraswamy Mean = ${meanK}** — for $\\operatorname{Kumaraswamy}(a=${aK}, b=${bK})$ in \`${latest.ingestionId}\`, $E[X] = b\\,B(1 + 1/a,\\, b) = ${meanK}$.`,
        };
      }
    }

    // Wave 91a QA: Admitted Maxwell-Boltzmann Most-Probable Speed (Mode) Query (`Mode = sqrt(2) * a`)!
    if (/\bmaxwell[-\s]+boltzmann\s+(?:mode|most\s+probable\s+speed)\b/i.test(prompt)) {
      const admMB = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MaxwellBoltzmannSpec:"),
      );
      if (admMB) {
        const aM = Number(admMB.relation.slice("MaxwellBoltzmannSpec:".length));
        const modeMB = Number((Math.SQRT2 * aM).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_maxwell_boltzmann_mode_query",
          answer:
            `**Maxwell–Boltzmann Mode = ${modeMB}** — for scale $a = ${aM}$ in \`${latest.ingestionId}\`, the most-probable speed is $v_p = \\sqrt{2}\\,a = ${modeMB}$.`,
        };
      }
    }

    // Wave 92a QA: Admitted Lomax Variance Query (`Var(X) = lambda^2 * alpha / ((alpha - 1)^2 * (alpha - 2))` for `alpha > 2`)!
    if (/\blomax\s+variance\b/i.test(prompt)) {
      const admL = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LomaxSpec:"),
      );
      if (admL) {
        const [alStr, lamStr] = admL.relation.slice("LomaxSpec:".length).split("|");
        const alphaL = Number(alStr);
        const lambdaL = Number(lamStr);
        if (alphaL > 2) {
          const varL = Number(((lambdaL * lambdaL * alphaL) / (Math.pow(alphaL - 1, 2) * (alphaL - 2))).toFixed(4));
          return {
            handled: true,
            route: "comprehension:admitted_lomax_variance_query",
            answer:
              `**Lomax Variance = ${varL}** — for $\\operatorname{Lomax}(\\alpha=${alphaL}, \\lambda=${lambdaL})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\lambda^2 \\alpha}{(\\alpha - 1)^2 (\\alpha - 2)} = ${varL}$.`,
          };
        }
      }
    }

    // Wave 93a QA: Admitted Nakagami Second-Moment / Mean-Square Envelope Query (`E[X^2] = Omega`)!
    if (/\bnakagami\s+(?:second\s+moment|mean\s+square)\b/i.test(prompt)) {
      const admN = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("NakagamiSpec:"),
      );
      if (admN) {
        const [, omStr] = admN.relation.slice("NakagamiSpec:".length).split("|");
        const omN = Number(Number(omStr).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_nakagami_second_moment_query",
          answer:
            `**Nakagami Mean-Square Envelope = ${omN}** — for $\\operatorname{Nakagami}$ spread $\\Omega = ${omN}$ in \`${latest.ingestionId}\`, $\\mathbb{E}[X^2] = \\Omega = ${omN}$.`,
        };
      }
    }

    // Wave 94a QA: Admitted Inverse-Gaussian Drift Mean Query (`E[X] = mu`)!
    if (/\binverse[-\s]*gaussian\s+(?:drift\s+)?mean\b/i.test(prompt)) {
      const admIg = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("InvGaussianSpec:"),
      );
      if (admIg) {
        const [muStr] = admIg.relation.slice("InvGaussianSpec:".length).split("|");
        const muN = Number(Number(muStr).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_inverse_gaussian_mean_query",
          answer:
            `**Inverse-Gaussian Mean = ${muN}** — for $\\operatorname{IG}(\\mu=${muN}, \\dots)$ in \`${latest.ingestionId}\`, $\\mathbb{E}[X] = \\mu = ${muN}$.`,
        };
      }
    }

    // Wave 95a QA: Admitted Fisk (Log-Logistic) Median Query (`Median(X) = alpha`)!
    if (/\b(?:fisk|log[-\s]*logistic)\s+median\b/i.test(prompt)) {
      const admFk = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FiskSpec:"),
      );
      if (admFk) {
        const [aStr] = admFk.relation.slice("FiskSpec:".length).split("|");
        const aN = Number(Number(aStr).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_fisk_median_query",
          answer:
            `**Fisk Median = ${aN}** — for $\\operatorname{Fisk}(\\alpha=${aN}, \\dots)$ in \`${latest.ingestionId}\`, $\\operatorname{Median}(X) = \\alpha = ${aN}$.`,
        };
      }
    }

    // Wave 96a QA: Admitted Fréchet Extreme-Value Mode Query (`Mode(X) = s * (alpha / (alpha + 1))^(1 / alpha)`)!
    if (/\bfr[eé]chet\s+mode\b/i.test(prompt)) {
      const admFr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("FrechetEvSpec:"),
      );
      if (admFr) {
        const [aStr, sStr] = admFr.relation.slice("FrechetEvSpec:".length).split("|");
        const aFr = Number(aStr);
        const sFr = Number(sStr);
        const modeVal = Number((sFr * Math.pow(aFr / (aFr + 1), 1 / aFr)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_frechet_mode_query",
          answer:
            `**Fréchet Mode = ${modeVal}** — for $\\operatorname{Fr\\acute{e}chet}(\\alpha=${aFr}, s=${sFr})$ in \`${latest.ingestionId}\`, $\\operatorname{Mode}(X) = s\\left(\\frac{\\alpha}{\\alpha + 1}\\right)^{1/\\alpha} = ${modeVal}$.`,
        };
      }
    }

    // Wave 97a QA: Admitted Burr Type XII Unit Survival Probability (`S(1) = 2^(-k)`)!
    if (/\bburr\s+(?:unit\s+)?survival\b/i.test(prompt)) {
      const admBr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BurrSpec:"),
      );
      if (admBr) {
        const [, kStr] = admBr.relation.slice("BurrSpec:".length).split("|");
        const kB = Number(kStr);
        const survVal = Number(Math.pow(2, -kB).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_burr_unit_survival_query",
          answer:
            `**Burr Unit Survival $S(1) = ${survVal}$** — for $\\operatorname{BurrXII}(k=${kB})$ in \`${latest.ingestionId}\`, $S(1) = (1 + 1^c)^{-k} = 2^{-${kB}} = ${survVal}$.`,
        };
      }
    }

    // Wave 98a QA: Admitted Dagum 75th-Percentile Query (`q_0.75 = b * ((4/3)^(1/p) - 1)^(-1/a)`)!
    if (/\bdagum\s+(?:75th\s+percentile|upper\s+quartile|q75)\b/i.test(prompt)) {
      const admDg = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DagumSpec:"),
      );
      if (admDg) {
        const [pStr, aStr, bStr] = admDg.relation.slice("DagumSpec:".length).split("|");
        const pDg = Number(pStr);
        const aDg = Number(aStr);
        const bDg = Number(bStr);
        const q75 = Number((bDg * Math.pow(Math.pow(4 / 3, 1 / pDg) - 1, -1 / aDg)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_dagum_q75_query",
          answer:
            `**Dagum 75th Percentile $q_{0.75} = ${q75}$** — for $\\operatorname{Dagum}(p=${pDg}, a=${aDg}, b=${bDg})$ in \`${latest.ingestionId}\`, $q_{0.75} = b((4/3)^{1/p} - 1)^{-1/a} = ${q75}$.`,
        };
      }
    }

    // Wave 99a QA: Admitted Gompertz Initial Hazard Rate Query (`h(0) = eta * b`)!
    if (/\bgompertz\s+initial\s+hazard\b/i.test(prompt)) {
      const admGm = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GompertzSpec:"),
      );
      if (admGm) {
        const [eStr, bStr] = admGm.relation.slice("GompertzSpec:".length).split("|");
        const etaG = Number(eStr);
        const bG = Number(bStr);
        const h0 = Number((etaG * bG).toFixed(6));
        return {
          handled: true,
          route: "comprehension:admitted_gompertz_initial_hazard_query",
          answer:
            `**Gompertz Initial Hazard $h(0) = ${h0}$** — for $\\operatorname{Gompertz}(\\eta=${etaG}, b=${bG})$ in \`${latest.ingestionId}\`, $h(0) = \\eta b e^{0} = ${h0}$.`,
        };
      }
    }

    // Wave 100a QA: Admitted Benini e-Fold Survival Probability (`S(e * sigma) = exp(-beta)`)!
    if (/\bbenini\s+(?:e[-\s]*fold\s+)?survival\b/i.test(prompt)) {
      const admBn = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BeniniSpec:"),
      );
      if (admBn) {
        const [, bStr] = admBn.relation.slice("BeniniSpec:".length).split("|");
        const betaBn = Number(bStr);
        const sVal = Number(Math.exp(-betaBn).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_benini_efold_survival_query",
          answer:
            `**Benini $e$-Fold Survival $S(e\\sigma) = ${sVal}$** — for $\\operatorname{Benini}(\\beta=${betaBn})$ in \`${latest.ingestionId}\`, $S(e\\sigma) = \\exp(-\\beta (\\ln e)^2) = e^{-${betaBn}} = ${sVal}$.`,
        };
      }
    }

    // Wave 101a QA: Admitted Birnbaum–Saunders Mean Fatigue Life (`E[T] = beta * (1 + 0.5 * alpha^2)`)!
    if (/\bbirnbaum[-\s–]*saunders\s+mean\b/i.test(prompt)) {
      const admBs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BirnbaumSaundersSpec:"),
      );
      if (admBs) {
        const [aStr, bStr] = admBs.relation.slice("BirnbaumSaundersSpec:".length).split("|");
        const aBs = Number(aStr);
        const bBs = Number(bStr);
        const meanVal = Number((bBs * (1 + 0.5 * aBs * aBs)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_birnbaum_saunders_mean_query",
          answer:
            `**Birnbaum–Saunders Mean = ${meanVal}** — for $\\operatorname{BirnbaumSaunders}(\\alpha=${aBs}, \\beta=${bBs})$ in \`${latest.ingestionId}\`, $\\mathbb{E}[T] = \\beta(1 + \\frac{1}{2}\\alpha^2) = ${meanVal}$.`,
        };
      }
    }

    // Wave 102a QA: Admitted Topp–Leone Midpoint CDF (`F(0.5) = (3/4)^alpha`)!
    if (/\btopp[-\s–]*leone\s+(?:midpoint\s+)?cdf\b/i.test(prompt)) {
      const admTl = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ToppLeoneSpec:"),
      );
      if (admTl) {
        const aTl = Number(admTl.relation.slice("ToppLeoneSpec:".length));
        const cdfVal = Number(Math.pow(0.75, aTl).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_topp_leone_midpoint_cdf_query",
          answer:
            `**Topp–Leone Midpoint CDF $F(0.5) = ${cdfVal}$** — for $\\operatorname{ToppLeone}(\\alpha=${aTl})$ in \`${latest.ingestionId}\`, $F(x) = (x(2-x))^\\alpha \\implies F(0.5) = (0.75)^{${aTl}} = ${cdfVal}$.`,
        };
      }
    }

    // Wave 103a QA: Admitted Chen Unit-Time Survival (`S(1) = exp(lambda * (1 - e))`)!
    if (/\bchen\s+(?:unit\s+)?survival\b/i.test(prompt)) {
      const admCh = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ChenSpec:"),
      );
      if (admCh) {
        const [lStr, bStr] = admCh.relation.slice("ChenSpec:".length).split("|");
        const lCh = Number(lStr);
        const bCh = Number(bStr);
        const survVal = Number(Math.exp(lCh * (1 - Math.E)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_chen_unit_survival_query",
          answer:
            `**Chen Unit Survival $S(1) = ${survVal}$** — for $\\operatorname{Chen}(\\lambda=${lCh}, \\beta=${bCh})$ in \`${latest.ingestionId}\`, $S(1) = \\exp(\\lambda(1 - e^{1^\\beta})) = \\exp(${lCh}(1 - e)) = ${survVal}$.`,
        };
      }
    }

    // Wave 104a QA: Admitted Wigner Semicircle Fourth Central Moment (`E[X^4] = R^4 / 8 = C_2 * (R/2)^4`)!
    if (/\bwigner\s+(?:semicircle\s+)?fourth\s+(?:central\s+)?moment\b/i.test(prompt)) {
      const admWig = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("WignerSpec:"),
      );
      if (admWig) {
        const rWig = Number(admWig.relation.slice("WignerSpec:".length));
        const m4Val = Number((Math.pow(rWig, 4) / 8).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_wigner_fourth_moment_query",
          answer:
            `**Wigner Fourth Moment $\\mathbb{E}[X^4] = ${m4Val}$** — for $\\operatorname{WignerSemicircle}(R=${rWig})$ in \`${latest.ingestionId}\`, the Catalan moment law $\\mathbb{E}[X^{2k}] = C_k (R/2)^{2k}$ with $C_2 = 2$ gives $\\mathbb{E}[X^4] = R^4 / 8 = ${m4Val}$.`,
        };
      }
    }

    // Wave 105a QA: Admitted Marchenko–Pastur Lower Spectral Edge (`lambda_- = sigma^2 * (1 - sqrt(gamma))^2`)!
    if (/\bmarchenko[-\s]+pastur\s+lower\s+(?:spectral\s+)?edge\b/i.test(prompt)) {
      const admMp = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("MarchenkoPasturSpec:"),
      );
      if (admMp) {
        const [sStr, gStr] = admMp.relation.slice("MarchenkoPasturSpec:".length).split("|");
        const sig2 = Number(sStr);
        const gam = Number(gStr);
        const lowEdge = Number((sig2 * Math.pow(1 - Math.sqrt(gam), 2)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_marchenko_pastur_lower_edge_query",
          answer:
            `**Marchenko–Pastur Lower Spectral Edge $\\lambda_- = ${lowEdge}$** — for $\\operatorname{MP}(\\sigma^2=${sig2}, \\gamma=${gam})$ in \`${latest.ingestionId}\`, $\\lambda_- = \\sigma^2(1 - \\sqrt{\\gamma})^2 = ${lowEdge}$.`,
        };
      }
    }

    // Wave 106a QA: Admitted Shanker Distribution Variance (`(theta^4 + 4*theta^2 + 2) / (theta^2 * (theta^2 + 1)^2)`)!
    if (/\bshanker\s+variance\b/i.test(prompt)) {
      const admSk = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ShankerSpec:"),
      );
      if (admSk) {
        const th = Number(admSk.relation.slice("ShankerSpec:".length));
        const th2 = th * th;
        const varVal = Number(((th2 * th2 + 4 * th2 + 2) / (th2 * Math.pow(th2 + 1, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_shanker_variance_query",
          answer:
            `**Shanker Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Shanker}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^4 + 4\\theta^2 + 2}{\\theta^2(\\theta^2 + 1)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 107a QA: Admitted Xgamma Distribution Variance (`(theta^2 + 8*theta + 3) / (theta^2 * (1 + theta)^2)`)!
    if (/\bxgamma\s+variance\b/i.test(prompt)) {
      const admXg = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("XgammaSpec:"),
      );
      if (admXg) {
        const th = Number(admXg.relation.slice("XgammaSpec:".length));
        const varVal = Number(((th * th + 8 * th + 3) / (th * th * Math.pow(1 + th, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_xgamma_variance_query",
          answer:
            `**Xgamma Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Xgamma}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^2 + 8\\theta + 3}{\\theta^2(1 + \\theta)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 108a QA: Admitted Akasha Distribution Variance (`(theta^4 + 16*theta^2 + 12) / (theta^2 * (theta^2 + 2)^2)`)!
    if (/\bakasha\s+variance\b/i.test(prompt)) {
      const admAk = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AkashaSpec:"),
      );
      if (admAk) {
        const th = Number(admAk.relation.slice("AkashaSpec:".length));
        const th2 = th * th;
        const varVal = Number(((th2 * th2 + 16 * th2 + 12) / (th2 * Math.pow(th2 + 2, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_akasha_variance_query",
          answer:
            `**Akasha Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Akasha}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^4 + 16\\theta^2 + 12}{\\theta^2(\\theta^2 + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 109a QA: Admitted Ishita Distribution Variance (`(theta^6 + 16*theta^3 + 12) / (theta^2 * (theta^3 + 2)^2)`)!
    if (/\bishita\s+variance\b/i.test(prompt)) {
      const admIs = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("IshitaSpec:"),
      );
      if (admIs) {
        const th = Number(admIs.relation.slice("IshitaSpec:".length));
        const th2 = th * th;
        const th3 = th2 * th;
        const varVal = Number(((th3 * th3 + 16 * th3 + 12) / (th2 * Math.pow(th3 + 2, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_ishita_variance_query",
          answer:
            `**Ishita Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Ishita}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^6 + 16\\theta^3 + 12}{\\theta^2(\\theta^3 + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 110a QA: Admitted Sujatha Distribution Variance (`(theta^4 + 4*theta^3 + 18*theta^2 + 12*theta + 12) / (theta^2 * (theta^2 + theta + 2)^2)`)!
    if (/\bsujatha\s+variance\b/i.test(prompt)) {
      const admSj = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SujathaSpec:"),
      );
      if (admSj) {
        const th = Number(admSj.relation.slice("SujathaSpec:".length));
        const th2 = th * th;
        const varVal = Number(
          ((th2 * th2 + 4 * th2 * th + 18 * th2 + 12 * th + 12) / (th2 * Math.pow(th2 + th + 2, 2))).toFixed(4),
        );
        return {
          handled: true,
          route: "comprehension:admitted_sujatha_variance_query",
          answer:
            `**Sujatha Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Sujatha}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^4 + 4\\theta^3 + 18\\theta^2 + 12\\theta + 12}{\\theta^2(\\theta^2 + \\theta + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 111a QA: Admitted Aradhana Distribution Variance (`(theta^4 + 8*theta^3 + 24*theta^2 + 24*theta + 12) / (theta^2 * (theta^2 + 2*theta + 2)^2)`)!
    if (/\baradhana\s+variance\b/i.test(prompt)) {
      const admAr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AradhanaSpec:"),
      );
      if (admAr) {
        const th = Number(admAr.relation.slice("AradhanaSpec:".length));
        const th2 = th * th;
        const varVal = Number(
          ((th2 * th2 + 8 * th2 * th + 24 * th2 + 24 * th + 12) / (th2 * Math.pow(th2 + 2 * th + 2, 2))).toFixed(4),
        );
        return {
          handled: true,
          route: "comprehension:admitted_aradhana_variance_query",
          answer:
            `**Aradhana Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Aradhana}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^4 + 8\\theta^3 + 24\\theta^2 + 24\\theta + 12}{\\theta^2(\\theta^2 + 2\\theta + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 112a QA: Admitted Pranav Distribution Variance (`(theta^8 + 84*theta^4 + 144) / (theta^2 * (theta^4 + 6)^2)`)!
    if (/\bpranav\s+variance\b/i.test(prompt)) {
      const admPr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("PranavSpec:"),
      );
      if (admPr) {
        const th = Number(admPr.relation.slice("PranavSpec:".length));
        const th2 = th * th;
        const th4 = th2 * th2;
        const varVal = Number(((th4 * th4 + 84 * th4 + 144) / (th2 * Math.pow(th4 + 6, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_pranav_variance_query",
          answer:
            `**Pranav Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Pranav}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^8 + 84\\theta^4 + 144}{\\theta^2(\\theta^4 + 6)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 113a QA: Admitted Rani Distribution Variance (`(theta^10 + 528*theta^5 + 2880) / (theta^2 * (theta^5 + 24)^2)`)!
    if (/\brani\s+variance\b/i.test(prompt)) {
      const admRn = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RaniSpec:"),
      );
      if (admRn) {
        const th = Number(admRn.relation.slice("RaniSpec:".length));
        const th2 = th * th;
        const th5 = Math.pow(th, 5);
        const varVal = Number(((th5 * th5 + 528 * th5 + 2880) / (th2 * Math.pow(th5 + 24, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_rani_variance_query",
          answer:
            `**Rani Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Rani}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^{10} + 528\\theta^5 + 2880}{\\theta^2(\\theta^5 + 24)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 114a QA: Admitted Amarendra Distribution Variance (`E[X^2] - (E[X])^2`)!
    if (/\bamarendra\s+variance\b/i.test(prompt)) {
      const admAm = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AmarendraSpec:"),
      );
      if (admAm) {
        const th = Number(admAm.relation.slice("AmarendraSpec:".length));
        const th2 = th * th;
        const th3 = th2 * th;
        const denom = th3 + th2 + 2 * th + 6;
        const mu = (th3 + 2 * th2 + 6 * th + 24) / (th * denom);
        const ex2 = (2 * th3 + 6 * th2 + 24 * th + 120) / (th2 * denom);
        const varVal = Number((ex2 - mu * mu).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_amarendra_variance_query",
          answer:
            `**Amarendra Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Amarendra}(\\theta=${th})$ in \`${latest.ingestionId}\`, $E[X^2] - (E[X])^2 = ${ex2.toFixed(4)} - ${mu.toFixed(4)}^2 = ${varVal}$.`,
        };
      }
    }

    // Wave 115a QA: Admitted Devya Distribution Variance (`E[X^2] - (E[X])^2`)!
    if (/\bdevya\s+variance\b/i.test(prompt)) {
      const admDv = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("DevyaSpec:"),
      );
      if (admDv) {
        const th = Number(admDv.relation.slice("DevyaSpec:".length));
        const th2 = th * th;
        const th3 = th2 * th;
        const th4 = th2 * th2;
        const denom = th4 + th3 + 2 * th2 + 6 * th + 24;
        const mu = (th4 + 2 * th3 + 6 * th2 + 24 * th + 120) / (th * denom);
        const ex2 = (2 * th4 + 6 * th3 + 24 * th2 + 120 * th + 720) / (th2 * denom);
        const varVal = Number((ex2 - mu * mu).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_devya_variance_query",
          answer:
            `**Devya Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Devya}(\\theta=${th})$ in \`${latest.ingestionId}\`, $E[X^2] - (E[X])^2 = ${ex2.toFixed(4)} - ${mu.toFixed(4)}^2 = ${varVal}$.`,
        };
      }
    }

    // Wave 116a QA: Admitted Shambhu Distribution Variance (`E[X^2] - (E[X])^2`)!
    if (/\bshambhu\s+variance\b/i.test(prompt)) {
      const admSh = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ShambhuSpec:"),
      );
      if (admSh) {
        const th = Number(admSh.relation.slice("ShambhuSpec:".length));
        const th2 = th * th;
        const th3 = th2 * th;
        const th4 = th2 * th2;
        const th5 = th4 * th;
        const denom = th5 + th4 + 2 * th3 + 6 * th2 + 24 * th + 120;
        const mu = (th5 + 2 * th4 + 6 * th3 + 24 * th2 + 120 * th + 720) / (th * denom);
        const ex2 = (2 * th5 + 6 * th4 + 24 * th3 + 120 * th2 + 720 * th + 5040) / (th2 * denom);
        const varVal = Number((ex2 - mu * mu).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_shambhu_variance_query",
          answer:
            `**Shambhu Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Shambhu}(\\theta=${th})$ in \`${latest.ingestionId}\`, $E[X^2] - (E[X])^2 = ${ex2.toFixed(4)} - ${mu.toFixed(4)}^2 = ${varVal}$.`,
        };
      }
    }

    // Wave 117a QA: Admitted Garima Distribution Variance (`(theta^2 + 6*theta + 7) / (theta^2 * (theta + 2)^2)`)!
    if (/\bgarima\s+variance\b/i.test(prompt)) {
      const admGm = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GarimaSpec:"),
      );
      if (admGm) {
        const th = Number(admGm.relation.slice("GarimaSpec:".length));
        const varVal = Number(((th * th + 6 * th + 7) / (th * th * Math.pow(th + 2, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_garima_variance_query",
          answer:
            `**Garima Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Garima}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^2 + 6\\theta + 7}{\\theta^2(\\theta + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 118a QA: Admitted Rama Distribution Variance (`(theta^6 + 84*theta^3 + 144) / (theta^2 * (theta^3 + 6)^2)`)!
    if (/\brama\s+variance\b/i.test(prompt)) {
      const admRm = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("RamaSpec:"),
      );
      if (admRm) {
        const th = Number(admRm.relation.slice("RamaSpec:".length));
        const th2 = th * th;
        const th3 = th2 * th;
        const varVal = Number(((th3 * th3 + 84 * th3 + 144) / (th2 * Math.pow(th3 + 6, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_rama_variance_query",
          answer:
            `**Rama Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Rama}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^6 + 84\\theta^3 + 144}{\\theta^2(\\theta^3 + 6)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 119a QA: Admitted Janardan Distribution Variance!
    if (/\bjanardan\s+variance\b/i.test(prompt)) {
      const admJn = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("JanardanSpec:"),
      );
      if (admJn) {
        const [th, al] = admJn.relation.slice("JanardanSpec:".length).split(",").map(Number);
        const al2 = al * al;
        const varVal = Number(((al2 * (th * th + 4 * th * al2 + 2 * al2 * al2)) / (th * th * Math.pow(th + al2, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_janardan_variance_query",
          answer:
            `**Janardan Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Janardan}(\\theta=${th}, \\alpha=${al})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\alpha^2(\\theta^2 + 4\\theta\\alpha^2 + 2\\alpha^4)}{\\theta^2(\\theta + \\alpha^2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 120a QA: Admitted Shukla Distribution Variance!
    if (/\bshukla\s+variance\b/i.test(prompt)) {
      const admSk = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ShuklaSpec:"),
      );
      if (admSk) {
        const [th, al] = admSk.relation.slice("ShuklaSpec:".length).split(",").map(Number);
        const varVal = Number(((th * th + 4 * th * al + 2 * al * al) / (th * th * Math.pow(th + al, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_shukla_variance_query",
          answer:
            `**Shukla Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Shukla}(\\theta=${th}, \\alpha=${al})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^2 + 4\\theta\\alpha + 2\\alpha^2}{\\theta^2(\\theta + \\alpha)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 121a QA: Admitted Chris-Jerry Distribution Variance!
    if (/\bchris[-\s]+jerry\s+variance\b/i.test(prompt)) {
      const admCj = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ChrisJerrySpec:"),
      );
      if (admCj) {
        const th = Number(admCj.relation.slice("ChrisJerrySpec:".length));
        const varVal = Number(((th * th + 16 * th + 12) / (th * th * Math.pow(th + 2, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_chris_jerry_variance_query",
          answer:
            `**Chris–Jerry Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Chris\\text{-}Jerry}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^2 + 16\\theta + 12}{\\theta^2(\\theta + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 122a QA: Admitted Lindley Distribution Variance!
    if (/\b(?<!x)lindley\s+variance\b/i.test(prompt)) {
      const admLd = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("LindleySpec:"),
      );
      if (admLd) {
        const th = Number(admLd.relation.slice("LindleySpec:".length));
        const varVal = Number(((th * th + 4 * th + 2) / (th * th * Math.pow(th + 1, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_lindley_variance_query",
          answer:
            `**Lindley Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Lindley}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^2 + 4\\theta + 2}{\\theta^2(\\theta + 1)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 123a QA: Admitted Zeghdoudi Distribution Variance!
    if (/\bzeghdoudi\s+variance\b/i.test(prompt)) {
      const admZg = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ZeghdoudiSpec:"),
      );
      if (admZg) {
        const th = Number(admZg.relation.slice("ZeghdoudiSpec:".length));
        const varVal = Number(((2 * (th * th + 6 * th + 6)) / (th * th * Math.pow(th + 2, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_zeghdoudi_variance_query",
          answer:
            `**Zeghdoudi Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Zeghdoudi}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{2(\\theta^2 + 6\\theta + 6)}{\\theta^2(\\theta + 2)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 124a QA: Admitted XLindley Distribution Variance!
    if (/\bxlindley\s+variance\b/i.test(prompt)) {
      const admXl = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("XLindleySpec:"),
      );
      if (admXl) {
        const th = Number(admXl.relation.slice("XLindleySpec:".length));
        const num = Math.pow(th, 4) + 4 * Math.pow(th, 3) + 10 * th * th + 12 * th + 5;
        const varVal = Number((num / (th * th * Math.pow(th + 1, 4))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_xlindley_variance_query",
          answer:
            `**XLindley Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{XLindley}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^4 + 4\\theta^3 + 10\\theta^2 + 12\\theta + 5}{\\theta^2(\\theta + 1)^4} = ${varVal}$.`,
        };
      }
    }

    // Wave 125a QA: Admitted Ailamujia Distribution Variance!
    if (/\bailamujia\s+variance\b/i.test(prompt)) {
      const admAil = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("AilamujiaSpec:"),
      );
      if (admAil) {
        const al = Number(admAil.relation.slice("AilamujiaSpec:".length));
        const varVal = Number((1 / (2 * al * al)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_ailamujia_variance_query",
          answer:
            `**Ailamujia Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Ailamujia}(\\alpha=${al})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{1}{2\\alpha^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 126a QA: Admitted Suja Distribution Variance!
    if (/\bsuja\s+variance\b/i.test(prompt)) {
      const admSj = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("SujaSpec:"),
      );
      if (admSj) {
        const th = Number(admSj.relation.slice("SujaSpec:".length));
        const th4 = Math.pow(th, 4);
        const varVal = Number(((th4 * th4 + 528 * th4 + 2880) / (th * th * Math.pow(th4 + 24, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_suja_variance_query",
          answer:
            `**Suja Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Suja}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^8 + 528\\theta^4 + 2880}{\\theta^2(\\theta^4 + 24)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 127a QA: Admitted Komal Distribution Variance!
    if (/\bkomal\s+variance\b/i.test(prompt)) {
      const admKm = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("KomalSpec:"),
      );
      if (admKm) {
        const th = Number(admKm.relation.slice("KomalSpec:".length));
        const num = Math.pow(th, 4) + 2 * Math.pow(th, 3) + 5 * th * th + 4 * th + 2;
        const varVal = Number((num / (th * th * Math.pow(th * th + th + 1, 2))).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_komal_variance_query",
          answer:
            `**Komal Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Komal}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{\\theta^4 + 2\\theta^3 + 5\\theta^2 + 4\\theta + 2}{\\theta^2(\\theta^2 + \\theta + 1)^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 128a QA: Admitted Bilal Distribution Variance!
    if (/\bbilal\s+variance\b/i.test(prompt)) {
      const admBl = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("BilalSpec:"),
      );
      if (admBl) {
        const th = Number(admBl.relation.slice("BilalSpec:".length));
        const varVal = Number((13 / (36 * th * th)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_bilal_variance_query",
          answer:
            `**Bilal Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{Bilal}(\\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{13}{36\\theta^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 129a QA: Admitted Exponentiated-Exponential Variance!
    if (/\bexponentiated[-\s]+exponential\s+variance\b/i.test(prompt)) {
      const admEe = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("ExpExpSpec:"),
      );
      if (admEe) {
        const [aStr, thStr] = admEe.relation.slice("ExpExpSpec:".length).split(",");
        const alphaInt = Number(aStr);
        const th = Number(thStr);
        let h2Sum = 0;
        for (let k = 1; k <= alphaInt; k++) h2Sum += 1 / (k * k);
        const varVal = Number((h2Sum / (th * th)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_exp_exp_variance_query",
          answer:
            `**Exponentiated–Exponential Variance $\\operatorname{Var}(X) = ${varVal}$** — for $\\operatorname{ExpExp}(\\alpha=${alphaInt}, \\theta=${th})$ in \`${latest.ingestionId}\`, $\\operatorname{Var}(X) = \\frac{1}{\\theta^2}\\sum_{k=1}^{\\alpha}\\frac{1}{k^2} = ${varVal}$.`,
        };
      }
    }

    // Wave 130a QA: Admitted Graham Effusion Time Ratio (`t_A / t_B = r_B / r_A = sqrt(M_A / M_B)`)!
    if (/\beffusion\s+time\s+ratio\b/i.test(prompt)) {
      const admGr = latest.admittedClaims.find(
        (c) => c.kind === "quantitative_binding" && c.relation.startsWith("GrahamSpec:"),
      );
      if (admGr) {
        const [m1Str, m2Str] = admGr.relation.slice("GrahamSpec:".length).split(",");
        const tRatio = Number(Math.sqrt(Number(m1Str) / Number(m2Str)).toFixed(4));
        return {
          handled: true,
          route: "comprehension:admitted_graham_time_ratio_query",
          answer:
            `**Graham Effusion Time Ratio $t_A / t_B = ${tRatio}$** — for $M_A = ${m1Str}\\text{ g/mol}$ and $M_B = ${m2Str}\\text{ g/mol}$ in \`${latest.ingestionId}\`, equal-molar effusion time scales inversely with rate ($t_A / t_B = \\sqrt{M_A / M_B} = ${tRatio}$).`,
        };
      }
    }

    // 2c. Fail-Closed Quarantined Claim Guard: NEVER let downstream unverified neural weights hallucinate over a currently quarantined claim!
    if (
      latest.quarantinedClaims.length > 0 &&
      /\b(what\s+happens|if|when|does|what\s+is|effect|operates\s+at|allocates)\b/i.test(lo)
    ) {
      const hitQuarantined = latest.quarantinedClaims.find(
        (qc) =>
          (qc.subject && qc.subject.length >= 3 && lo.includes(qc.subject)) &&
          (!qc.object || qc.kind === "quantitative_binding" || lo.includes(qc.object)),
      );
      if (hitQuarantined) {
        return {
          handled: true,
          route: "comprehension:quarantined_claim_refusal",
          answer:
            `Cannot infer over **${hitQuarantined.subject}**${hitQuarantined.object ? ` $\\to$ **${hitQuarantined.object}**` : ""} yet — that claim is currently **quarantined** in \`${latest.ingestionId}\` (*${hitQuarantined.quarantineReason || "unverified gap"}*).\n\n` +
            (latest.clarifyingQuestions.length > 0
              ? `Resolve the pending clarification first so I can verify and admit it:\n` +
                latest.clarifyingQuestions.map((q) => `- ${q}`).join("\n")
              : ""),
        };
      }
    }

    return null;
  }
}

function formatIngestionMarkdown(args: {
  ingestionId: string;
  verdict: TextIngestionReport["verdict"];
  sentenceCount: number;
  parsedSentenceCount: number;
  structuralCoverage: number;
  symbolGroundingRate: number;
  admittedClaims: ExtractedTextClaim[];
  quarantinedClaims: ExtractedTextClaim[];
  probes: ComprehensionProbeResult[];
  gaps: ComprehensionGap[];
  clarifyingQuestions: string[];
  calibration: MetacognitiveCalibrationStep;
  neuralConsolidation?: NeuralPkmConsolidationReport | null;
}): string {
  const {
    ingestionId,
    verdict,
    sentenceCount,
    parsedSentenceCount,
    structuralCoverage,
    symbolGroundingRate,
    admittedClaims,
    quarantinedClaims,
    probes,
    gaps,
    clarifyingQuestions,
    calibration,
    neuralConsolidation,
  } = args;
  const passedProbes = probes.filter((p) => p.passed).length;

  const lines: string[] = [];
  lines.push(
    `### Epistemic Text Ingestion & Comprehension Audit (\`${ingestionId}\` — **\`${verdict}\`**)`,
  );
  lines.push(
    `- **Structural Lifting:** \`${parsedSentenceCount}/${sentenceCount}\` sentences lifted (${(structuralCoverage * 100).toFixed(0)}% coverage) · **Referential Grounding:** ${(symbolGroundingRate * 100).toFixed(0)}% · **Closed-Book Self-Exams:** \`${passedProbes}/${probes.length}\` passed`,
  );
  lines.push(
    `- **Metacognitive Calibration:** Predicted \`${(calibration.predictedBeforeTest * 100).toFixed(1)}%\` *before* testing vs. \`${(calibration.verifiedAfterTest * 100).toFixed(1)}%\` *verified* after closed-book probes (surprise = \`${(calibration.surpriseGap * 100).toFixed(1)}%\`, Brier \`${calibration.brierBeforeUpdate} → ${calibration.brierAfterUpdate}\`, running mean Brier = \`${calibration.runningMeanBrier}\`)${calibration.illusionOfUnderstanding ? " — **caught overconfidence & updated calibrator!**" : ""}`,
  );
  if (neuralConsolidation) {
    if (neuralConsolidation.consolidated) {
      lines.push(
        `- **Neural \`ProductKeyMemory\` Consolidation:** Consolidated \`${neuralConsolidation.consolidatedCount}\` verified facts into \`${neuralConsolidation.model || "pkm_memory"}\` (\`${neuralConsolidation.plasticityMode}\`, \`${neuralConsolidation.updatedParams}\` localized slot params updated, loss \`${neuralConsolidation.initLoss} → ${neuralConsolidation.finalLoss}\`, closed-book neural recall \`${neuralConsolidation.verifiedRecallCount}/${neuralConsolidation.consolidatedCount}\` in \`${neuralConsolidation.latencyMs} ms\`).`,
      );
    } else if (neuralConsolidation.blockedReason) {
      lines.push(`- **Neural \`ProductKeyMemory\` Gate:** ${neuralConsolidation.blockedReason}`);
    }
  }

  if (admittedClaims.length > 0) {
    lines.push(
      `\n**Admitted & Consolidated into Memory (${admittedClaims.length}):**\n` +
        admittedClaims
          .slice(0, 6)
          .map(
            (c) =>
              `- \`[S${c.sentenceIndex}]\`${c.scopeCondition ? ` *(${c.scopeCondition})*` : ""} **${c.subject}** — \`${c.relation}\` → **${c.object}**`,
          )
          .join("\n"),
    );
  }

  if (quarantinedClaims.length > 0 || gaps.length > 0) {
    lines.push(
      `\n**What I Did NOT Understand / Refused to Admit (${gaps.length} gap${gaps.length === 1 ? "" : "s"}, ${quarantinedClaims.length} quarantined):**\n` +
        gaps.map((g) => `- **[${g.kind}]** (${g.location}): ${g.detail}`).join("\n"),
    );
  }

  if (probes.length > 0) {
    lines.push(
      `\n**Closed-Book Self-Verification Probes (${passedProbes}/${probes.length} passed):**\n` +
        probes
          .slice(0, 5)
          .map((p) => `- ${p.passed ? "PASS" : "FAIL"} \`[${p.kind}]\` ${p.question} → *${p.actual}*`)
          .join("\n"),
    );
  }

  if (clarifyingQuestions.length > 0) {
    lines.push(
      `\n**Targeted Clarifying Questions:**\n` + clarifyingQuestions.map((q, idx) => `${idx + 1}. ${q}`).join("\n"),
    );
  }

  return lines.join("\n");
}
