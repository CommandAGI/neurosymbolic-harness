/**
 * Ontological Affordance & Dimensional Role Grounder + Multi-Turn Counterfactual
 * Perturbation & Symbolic Parameter-Invariance Engine (`ts/src/structural/role-grounder.ts`).
 *
 * Bridges messy human physical/engineering phrasing (e.g. "hang a 2kg sensor pod from a
 * 1.8m cable on a crane and the wind gusts it out to like 50 degrees, how slow is it swinging?"
 * -> "what if we shorten the cable to 90 cm?" -> "wait does the 2kg mass change the period or nah?")
 * into typed operator port bindings, counterfactual re-executions, and invariance proofs.
 */
import { extractReactionEquationFromPrompt } from "./science-and-code-packs.js";
import { DIM_ACCELERATION, DIM_CAPACITANCE, DIM_LENGTH, DIM_MASS, DIM_RESISTANCE, DIM_STIFFNESS, DIM_SUBSTANCE, DIM_TEMPERATURE, DIM_TIME, DIM_VELOCITY, DIM_VOLTAGE, DIM_VOLUME, dimsEqual, emptyCostBreakdown, parseQuantity, } from "./types-and-units.js";
const QUANTITY_SCAN_RE = /(?:^|[^a-zA-Z0-9_])([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(m\/s\^2|m\/s2|m\/s|km\/h|N\/m|kg\/s|g\/mol|kg\/mol|kOhm|MOhm|Ohm|ohm|Ω|uF|µF|nF|pF|mF|kPa|MPa|Pa|atm|bar|kHz|MHz|Hz|degC|°C|degrees|degree|deg|°|radians|radian|rad|meters|meter|centimeters|centimeter|millimeters|millimeter|cm|mm|km|in|ft|m|kilograms|kilogram|grams|gram|kg|mg|g|lb|mmol|mol|liters|liter|m\^3|mL|L|seconds|second|sec|minutes|minute|min|hours|hour|hr|ms|s|K|V|mV|A|mA|F)(?=$|[^a-zA-Z0-9_])/gi;
export function scanQuantitiesInPrompt(prompt) {
    const out = [];
    let m;
    QUANTITY_SCAN_RE.lastIndex = 0;
    while ((m = QUANTITY_SCAN_RE.exec(prompt)) !== null) {
        const numStr = m[1];
        const unitStr = m[2];
        const rawToken = `${numStr} ${unitStr}`;
        try {
            const q = parseQuantity(rawToken);
            const start = Math.max(0, m.index - 28);
            const end = Math.min(prompt.length, m.index + m[0].length + 28);
            const isAngle = /^(?:deg|degree|degrees|°|rad|radian|radians)$/i.test(unitStr);
            out.push({
                rawToken,
                value: Number(numStr),
                unit: unitStr,
                quantity: q,
                isAngle,
                contextWindow: prompt.slice(start, end).toLowerCase(),
            });
        }
        catch {
            // Ignore unparseable token
        }
    }
    return out;
}
/**
 * Ontological Affordance Grounding:
 * Maps natural physical descriptions (cables, cranes, pods, gusts, ice in hot oil, carry in addition,
 * multi-startup triage) to typed operator bindings without requiring literal variable names!
 */
export function groundAffordancesAndRoles(prompt, baseBindings) {
    const bindings = { ...baseBindings };
    const unboundQuantities = {};
    const signals = [];
    const lo = prompt.toLowerCase();
    const mentions = scanQuantitiesInPrompt(prompt);
    const hasExplicitWrongUnitOnLength = /\b(?:length|\bL)\s*(?:is|=|:|of)\s*[+-]?\d+(?:\.\d+)?\s*(?:kg|g|mg|lb|s|Hz|N|K|mol)\b/i.test(prompt);
    // 1. Suspended / Swinging / Tethered Gravitational Oscillator Affordance (-> Pendulum!)
    const hasSuspensionLink = /\b(pendulum|cable|rope|chain|wire|tether|string|cord|rod|crane|chandelier|wrecking\s+ball|swing|swinging|sway|swaying)\b/i.test(lo);
    const hasOscillationOrHangCue = /\b(pendulum|hang|hanging|hung|suspend|suspended|dangle|dangling|swing|swinging|sway|swaying|oscillat|period|gusts?|pulled\s+back|displaced|released)\b/i.test(lo);
    if (hasSuspensionLink && hasOscillationOrHangCue) {
        signals.push("pendulum", "physics.mechanics");
        if (!hasExplicitWrongUnitOnLength && bindings.length === undefined) {
            const lenMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_LENGTH));
            if (lenMention)
                bindings.length = lenMention.rawToken;
        }
        if (bindings.amplitude === undefined) {
            const angMention = mentions.find((q) => q.isAngle);
            if (angMention)
                bindings.amplitude = angMention.rawToken;
        }
        if (bindings.gravity === undefined) {
            const gravMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_ACCELERATION));
            if (gravMention)
                bindings.gravity = gravMention.rawToken;
        }
        const massMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_MASS));
        if (massMention) {
            unboundQuantities.mass = massMention.rawToken;
        }
    }
    // 2. Elastic Mass-Spring Affordance (exclude fluid surface-tension / Weber / capillary regimes where N/m is γ, not Hookean stiffness k, and density kg/m3 is not lumped mass)
    const stiffMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_STIFFNESS));
    const massMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_MASS));
    if (stiffMention &&
        massMention &&
        !/\b(?:surface\s+tension|interfacial\s+tension|marangoni|thermocapillary|eotvos|eötvös|morton|weber\s+number|bond\s+number|capillary|ohnesorge\s+number|droplets?|jurin|kg\/m\^?3)\b/i.test(lo)) {
        signals.push("spring", "physics.mechanics");
        if (bindings.stiffness === undefined)
            bindings.stiffness = stiffMention.rawToken;
        if (bindings.mass === undefined)
            bindings.mass = massMention.rawToken;
    }
    // 3. Lumped RC Circuit Affordance (including optional step supply voltage `v_supply` and transient evaluation time `time`!)
    const resMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_RESISTANCE));
    const capMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_CAPACITANCE));
    if (resMention && capMention) {
        signals.push("rc", "physics.electronics");
        if (bindings.resistance === undefined)
            bindings.resistance = resMention.rawToken;
        if (bindings.capacitance === undefined)
            bindings.capacitance = capMention.rawToken;
        const voltMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_VOLTAGE));
        if (bindings.v_supply === undefined && voltMention)
            bindings.v_supply = voltMention.rawToken;
        const rcTimeMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_TIME));
        if (bindings.time === undefined && rcTimeMention)
            bindings.time = rcTimeMention.rawToken;
    }
    // 4. Ideal Gas Stoichiometry Affordance (exclude real-gas / van der Waals / covolume equations of state where PV = nRT assumption fails)
    const molMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_SUBSTANCE));
    const tempMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_TEMPERATURE));
    const volMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_VOLUME));
    if (molMention &&
        tempMention &&
        volMention &&
        !/\b(oil|fry|ice\s+cube|van\s+der\s+waals|covolume|real[-\s]+gas|peng[-\s]*robinson|redlich[-\s]*kwong|virial)\b/i.test(lo)) {
        signals.push("ideal_gas", "chemistry.stoichiometry");
        if (bindings.moles === undefined)
            bindings.moles = molMention.rawToken;
        if (bindings.temperature === undefined)
            bindings.temperature = tempMention.rawToken;
        if (bindings.volume === undefined)
            bindings.volume = volMention.rawToken;
    }
    // 5. Acoustic Pipe / Tube Affordance
    if (/\b(pipe|tube|resonator|flute|organ)\b/i.test(lo) && /\b(acoustic|resonance|fundamental|sound|hz|frequency)\b/i.test(lo)) {
        signals.push("acoustics", "acoustics.modal");
        const lenMentions = mentions.filter((q) => dimsEqual(q.quantity.dims, DIM_LENGTH));
        if (bindings.tube_length === undefined && lenMentions[0]) {
            bindings.tube_length = lenMentions[0].rawToken;
        }
        if (bindings.tube_radius === undefined && lenMentions[1]) {
            bindings.tube_radius = lenMentions[1].rawToken;
        }
        const velMention = mentions.find((q) => dimsEqual(q.quantity.dims, DIM_VELOCITY));
        if (bindings.sound_speed === undefined && velMention) {
            bindings.sound_speed = velMention.rawToken;
        }
    }
    // 6. Thermal Immersion / Phase-Transition / Flash-Boiling Affordance ("drop an ice cube into hot olive oil")
    const hasImmersionVerb = /\b(drop|dropping|put|putting|pour|pouring|toss|plunge|immerse|submerge|throw|add|mix)\b/i.test(lo);
    const hasPhaseSubstance = /\b(ice\s*cubes?|ice|water|droplets?|dry\s+ice|liquid\s+nitrogen|molten)\b/i.test(lo);
    const hasThermalBath = /\b(hot\s+(?:olive\s+|cooking\s+|vegetable\s+|frying\s+)?oil|(?:olive|frying|cooking)\s+oil|deep\s+fryer|boiling\s+oil|hot\s+grease|skillet\s+of\s+hot\s+oil|boiling\s+water|warm\s+water)\b/i.test(lo);
    if ((hasImmersionVerb || /\bwhat\s+happens\s+if\b/i.test(lo)) && hasPhaseSubstance && hasThermalBath) {
        signals.push("thermodynamics.phase");
        bindings.added_substance = /\bdry\s+ice\b/i.test(lo)
            ? "dry_ice_co2"
            : /\bliquid\s+nitrogen\b/i.test(lo)
                ? "liquid_nitrogen"
                : /\bice\b/i.test(lo)
                    ? "water_ice"
                    : "liquid_water";
        bindings.bath_substance = /\boil|fryer|grease\b/i.test(lo)
            ? "hot_cooking_oil"
            : "hot_water";
        bindings.bath_temp_c = tempMention
            ? tempMention.quantity.siValue - 273.15
            : /\boil|fryer|grease\b/i.test(lo)
                ? 190
                : 95;
    }
    // 7. Computational Complexity / Arithmetic Carry / Fixed-Depth Transformer Circuit Analysis
    if (/\b(carry(?:\s+(?:bits?|chains?|propagation|lookahead)|\s+in\s+(?:long\s+|binary\s+|multi[-\s]*digit\s+)?addition)|carrying(?:\s+in\s+(?:long\s+|binary\s+|multi[-\s]*digit\s+)?addition)?|ripple[\s-]*carry|long\s+addition|multi[\s-]*digit\s+(?:addition|arithmetic|multiplication)|(?:bit|boolean|binary|xor|circuit|ac\^?0|tc\^?0)\s+parity|parity\s+(?:bits?|functions?|checks?|circuits?|problem))\b/i.test(lo) &&
        !/\bcarry\s+(?:out|over\s+context|payload|traffic|passengers)\b/i.test(lo) &&
        /\b(neural\s+nets?|neural\s+networks?|transformers?|attention|llms?|models?|layers?|circuit|wire\s+capacity)\b/i.test(lo)) {
        signals.push("cs.complexity");
        bindings.operation_family = /multiplication/i.test(lo)
            ? "multi_digit_multiplication"
            : /parity/i.test(lo)
                ? "bit_parity"
                : "ripple_carry_addition";
    }
    // 8. Multi-Criteria Venture / Project Triage ("triage between a robotics sim company and a bci wearable")
    const isThirdPersonMechanismQuestion = /^\s*(?:how|why|when)\s+(?:does|do)\s+(?!i\b|we\b|you\b|one\b|a\s+(?:founder|team|startup|company|engineer)\b|founders?\b|teams?\b|startups?\b)/i.test(prompt);
    const triageBetweenM = !isThirdPersonMechanismQuestion
        ? /\b(?:triage|choose|choosing|decide|deciding|prioritize|pick|torn|focus)\b[\s\S]{0,35}?\bbetween\s+([^,.?!;]+?)\s+(?:and|vs\.?|versus|or)\s+([^,.?!;]+?)(?:[,.?!;]|$)/i.exec(prompt)
        : null;
    if (triageBetweenM) {
        signals.push("decision.triage");
        bindings.option_a = triageBetweenM[1].replace(/^(?:a|an|the|my|our)\s+/i, "").trim();
        bindings.option_b = triageBetweenM[2].replace(/^(?:a|an|the|my|our)\s+/i, "").trim();
    }
    // 9. Battery Runtime & Power Budget ("draws 185 mA at 3.7 V from a 1200 mAh LiPo battery")
    const mahM = /\b(\d[\d,]*(?:\.\d+)?)\s*mAh\b/i.exec(prompt);
    const maDrawM = /\b(\d[\d,]*(?:\.\d+)?)\s*mA\b(?!h)/i.exec(prompt);
    const ahM = !mahM ? /\b(\d+(?:\.\d+)?)\s*Ah\b/i.exec(prompt) : null;
    if ((mahM || ahM) && maDrawM) {
        signals.push("engineering.power");
        bindings.capacity_mah = mahM ? Number(mahM[1].replace(/,/g, "")) : Number(ahM[1]) * 1000;
        bindings.current_ma = Number(maDrawM[1].replace(/,/g, ""));
        const voltM = /\b(\d+(?:\.\d+)?)\s*V\b/i.exec(prompt);
        if (voltM)
            bindings.voltage_v = Number(voltM[1]);
    }
    // 10. Multi-Channel ADC / Sensor / Neural Bandwidth & Storage ("64 channels of 24-bit EEG sampled at 2000 Hz")
    const chM = /\b(\d[\d,]*)\s*(?:channels?|ch)\b/i.exec(prompt);
    const bitM = /\b(\d+)[\s-]*bits?\b/i.exec(prompt);
    const hzM = /\b(\d[\d,]*(?:\.\d+)?)\s*(kHz|MHz|Hz)\b/i.exec(prompt);
    if (chM && bitM && hzM) {
        signals.push("engineering.signal");
        bindings.channels = Number(chM[1].replace(/,/g, ""));
        bindings.bit_depth = Number(bitM[1]);
        const rawF = Number(hzM[1].replace(/,/g, ""));
        const uF = hzM[2].toLowerCase();
        bindings.sample_rate_hz = uF === "khz" ? rawF * 1e3 : uF === "mhz" ? rawF * 1e6 : rawF;
        const compM = /\bcompress(?:ed|ion)?\s*(?:by|at|of)?\s*(\d+(?:\.\d+)?)\s*x\b/i.exec(prompt);
        if (compM)
            bindings.compression_ratio = Number(compM[1]);
    }
    // 11. Conversational Cohort Unit-Economics ("costs $420 to manufacture and sell it for $1,150, plus $29/month subscription with 80% attach, per 1,000 units")
    const costM = /\b(?:costs?|cogs(?:\s+is|\s+of)?|manufacture\s+for)\s+\$([\d,]+(?:\.\d+)?)/i.exec(prompt);
    const priceM = /\b(?:sell(?:\s+it)?\s+for|priced?\s+at|asp(?:\s+is|\s+of)?|retail(?:\s+for|\s+at)?)\s+\$([\d,]+(?:\.\d+)?)/i.exec(prompt);
    if (costM && priceM) {
        signals.push("finance.unit_economics");
        bindings.unit_cost_usd = Number(costM[1].replace(/,/g, ""));
        bindings.unit_price_usd = Number(priceM[1].replace(/,/g, ""));
        const subM = /\$([\d,]+(?:\.\d+)?)\s*(?:\/|\s*per\s*)(?:mo|month)\b/i.exec(prompt);
        if (subM)
            bindings.monthly_sub_usd = Number(subM[1].replace(/,/g, ""));
        const attM = /\b(\d+(?:\.\d+)?)\s*%\s*attach/i.exec(prompt);
        if (attM)
            bindings.attach_rate = Number(attM[1]) / 100;
        const unitsM = /\b(?:per|for|across|on)\s+([\d,]+)\s+units?\b/i.exec(prompt);
        if (unitsM)
            bindings.units_count = Number(unitsM[1].replace(/,/g, ""));
    }
    // 12. Inline Code Bug & IEEE-754 Doctor
    if (/def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\([^)]*=\s*(?:\[\s*\]|\{\s*\})/.test(prompt) || /\bmutable\s+default\s+arguments?\b/i.test(lo)) {
        signals.push("software.debug");
        bindings.bug_family = "python_mutable_default_arg";
    }
    else if (/for\s+\w+\s+in\s+range\s*\(\s*len\s*\([^)]+\)\s*\)[\s\S]*?\.(?:pop|remove)\s*\(/.test(prompt)) {
        signals.push("software.debug");
        bindings.bug_family = "mutate_list_during_iteration";
    }
    else if (/0\.1\s*\+\s*0\.2\s*(?:==|!=|\s+equal)?\s*0\.3/.test(prompt)) {
        signals.push("software.debug");
        bindings.bug_family = "ieee754_float_precision";
    }
    // 13. Physical & Algebraic False-Premise / Paradox Guards
    if (/\bsound\b[\s\S]{0,40}\bin\s+(?:a\s+|outer\s+)?(?:vacuum|empty\s+space)\b/i.test(lo) && /\b(fast|speed|travel|propagate)\b/i.test(lo)) {
        signals.push("physics.paradox");
        bindings.paradox_kind = "sound_in_vacuum";
    }
    else if (/\b(?:kilogram|kg|pound|lb|ton)\s+of\s+(?:lead|steel|iron|gold|bricks?)\b[\s\S]{0,45}\b(?:kilogram|kg|pound|lb|ton)\s+of\s+feathers\b/i.test(lo) ||
        /\b(?:kilogram|kg|pound|lb|ton)\s+of\s+feathers\b[\s\S]{0,45}\b(?:kilogram|kg|pound|lb|ton)\s+of\s+(?:lead|steel|iron|gold|bricks?)\b/i.test(lo)) {
        signals.push("physics.paradox");
        bindings.paradox_kind = "equal_mass_buoyancy";
    }
    else {
        const negQuadM = /\bsolve\s+x\^2\s*\+\s*(\d+(?:\.\d+)?)\s*=\s*0\s+(?:over|in)\s+(?:the\s+)?real\b/i.exec(prompt);
        if (negQuadM && Number(negQuadM[1]) > 0) {
            signals.push("physics.paradox");
            bindings.paradox_kind = "negative_discriminant_reals";
            bindings.constant_c = Number(negQuadM[1]);
        }
    }
    // 14. Chemical Reaction Balancing & Atom/Charge Conservation ("balance FeS2 + O2 -> Fe2O3 + SO2", "balance combustion of C8H18")
    if (/\b(balance|stoichiometr|combustion\s+of|reaction|transmut)\b/i.test(lo) || /[A-Z][A-Za-z0-9()]*\s*\+\s*[A-Z][A-Za-z0-9()]*\s*(?:->|→|=>)/.test(prompt)) {
        const eq = extractReactionEquationFromPrompt(prompt);
        if (eq) {
            signals.push("chemistry.reaction");
            bindings.reaction_equation = eq;
        }
    }
    // 15. Biochemical Enzyme Kinetics & SIR Epidemiological Compartment Dynamics
    // Guard: never match metric distance unit "180 km" (kilometers) as Michaelis constant K_m,
    // and do NOT hijack purely qualitative/conceptual comparison questions (e.g. "how do competitive vs non-competitive inhibition affect V_max and K_m?") with default simulation numbers!
    if (/\b(michaelis[\s-]*menten|vmax|k_m\b|km\s*(?:=|:)|enzyme\s+kinetics|competitive\s+inhibit|noncompetitive\s+inhibit)\b/i.test(lo)) {
        const vmM = /\bv_?max\s*(?:=|:|is|of)?\s*(\d+(?:\.\d+)?)(?:\s*(umol\/s|μmol\/s|mmol\/s|nmol\/s|uM\/s|μM\/s|mM\/s|nM\/s|M\/s))?/i.exec(prompt);
        const kmM = /\bk_?m\s*(?:=|:|is|of)?\s*(\d+(?:\.\d+)?)(?:\s*(mM|uM|μM|nM|M)\b)?/i.exec(prompt);
        const sM = /(?:\[s\]_?0?|substrate(?:\s+concentration)?)\s*(?:=|:|is|at|of)?\s*(\d+(?:\.\d+)?)(?:\s*(mM|uM|μM|nM|M)\b)?/i.exec(prompt);
        const iM = /(?:\[i\]|inhibitor(?:\s+concentration)?)\s*(?:=|:|is|at|of)?\s*(\d+(?:\.\d+)?)(?:\s*(mM|uM|μM|nM|M)\b)?/i.exec(prompt);
        const kiM = /\bk_?i\s*(?:=|:|is|of)?\s*(\d+(?:\.\d+)?)(?:\s*(mM|uM|μM|nM|M)\b)?/i.exec(prompt);
        const concScaleToUM = (u) => {
            if (!u)
                return 1;
            if (u === "M")
                return 1e6;
            if (u === "mM")
                return 1e3;
            if (u === "nM")
                return 1e-3;
            return 1;
        };
        const hasNumericKineticInput = Boolean(vmM || kmM || sM || iM || kiM);
        const asksNumericSim = /\b(?:simulate|calculate|compute|integrate|rk4|trajectory|velocity\s+at|rate\s+at)\b/i.test(lo);
        if (hasNumericKineticInput || asksNumericSim) {
            signals.push("biology.kinetics");
            bindings.kinetics_mode = "michaelis_menten";
            const baseConcUnit = kmM?.[2] ?? sM?.[2] ?? iM?.[2] ?? kiM?.[2] ?? "uM";
            const baseScale = concScaleToUM(baseConcUnit);
            bindings.conc_unit = baseConcUnit;
            if (vmM?.[2])
                bindings.rate_unit = vmM[2];
            if (vmM)
                bindings.vmax = Number(vmM[1]);
            if (kmM)
                bindings.km = (Number(kmM[1]) * concScaleToUM(kmM[2])) / baseScale;
            if (sM)
                bindings.substrate_s = (Number(sM[1]) * concScaleToUM(sM[2])) / baseScale;
            if (iM)
                bindings.inhibitor_i = (Number(iM[1]) * concScaleToUM(iM[2])) / baseScale;
            if (kiM)
                bindings.ki = (Number(kiM[1]) * concScaleToUM(kiM[2])) / baseScale;
            if (/\bnon[\s-]*competitive\b/i.test(lo))
                bindings.inhibition_type = "noncompetitive";
            else if (/\bcompetitive\b/i.test(lo))
                bindings.inhibition_type = "competitive";
        }
    }
    else if (/\b(\bsir\b\s+(?:model|epidemic|compartment|outbreak)|epidemic\s+sir|reproduction\s+number.*beta.*gamma|beta\s*=\s*\d.*gamma\s*=\s*\d)\b/i.test(lo)) {
        signals.push("biology.kinetics");
        bindings.kinetics_mode = "sir_epidemic";
        const nM = /\b(?:population|\bN)\s*(?:=|:|is|of)?\s*([\d,]+)/i.exec(prompt);
        const bM = /\bbeta\s*(?:=|:|is|of)?\s*(\d+(?:\.\d+)?)/i.exec(prompt);
        const gM = /\bgamma\s*(?:=|:|is|of)?\s*(\d+(?:\.\d+)?)/i.exec(prompt);
        const i0M = /\b(?:initial\s+infected|i_?0)\s*(?:=|:|is|of)?\s*(\d+)/i.exec(prompt);
        if (nM)
            bindings.population_n = Number(nM[1].replace(/,/g, ""));
        if (bM)
            bindings.beta_rate = Number(bM[1]);
        if (gM)
            bindings.gamma_rate = Number(gM[1]);
        if (i0M)
            bindings.initial_infected = Number(i0M[1]);
    }
    // 16. Differential Software Patching & Hidden-Test Verification (binary search bug, zero-init max_subarray, recursion base case, SQL injection)
    if ((/\b(fix|patch|repair|debug|why\s+does.*fail|find\s+the\s+bug|vulnerability)\b/i.test(lo) || /def\s+[a-zA-Z_]/.test(prompt)) &&
        (/def\s+binary_search\b/.test(prompt) ||
            (/def\s+(?:factorial|fact)\s*\(/.test(prompt) && !/n\s*<=\s*1|n\s*==\s*0/.test(prompt)) ||
            /def\s+(?:max_subarray|find_max|max_element)\s*\(/.test(prompt) ||
            (/SELECT\s+.+\s+FROM\s+/i.test(prompt) && (/f["']SELECT/i.test(prompt) || /\+\s*\w+/.test(prompt))))) {
        signals.push("software.patch");
        bindings.buggy_snippet = prompt;
    }
    // 17. Bayesian Discriminating Experiment Design
    if (/\b(discriminating\s+experiment|design\s+an?\s+experiment|which\s+(?:experiment|intervention)|distinguish(?:\s+between)?|expected\s+information\s+gain|markov[\s-]*equivalent)\b/i.test(lo)) {
        if ((/\b(linear|stokes)\b/i.test(lo) && /\b(quadratic|newton|v\^2)\b/i.test(lo) && /\bdrag\b/i.test(lo)) ||
            /\b(linear\s+vs\.?\s+quadratic\s+drag|stokes.*newton|drag\s+law|v\s+vs\.?\s+v\^2)\b/i.test(lo)) {
            signals.push("science.experiment");
            bindings.hypothesis_family = "linear_vs_quadratic_drag";
        }
        else if ((/\bcompetitive\b/i.test(lo) && /\bnon[\s-]*competitive\b/i.test(lo)) ||
            /\benzyme\s+inhibition\b/i.test(lo)) {
            signals.push("science.experiment");
            bindings.hypothesis_family = "enzyme_inhibition_mechanism";
        }
        else if (/\b(causal|confounder|common[\s-]*cause|chain|fork|a\s*(?:->|<-)\s*b|markov)\b/i.test(lo)) {
            signals.push("science.experiment");
            bindings.hypothesis_family = "causal_markov_equivalence";
        }
    }
    // 18. Propositional Boolean SAT / DPLL & Minimal Unsatisfiable Core (MUS)
    const hasParentheticalExample = /\(\s*(?:like|such\s+as|e\.g\.|i\.e\.|for\s+example|including)\b/i.test(prompt);
    const hasSymbolicCnf = /\([^)]*(?:\s->\s|\s*=>\s*|\||∨)[^)]*\)\s*(?:&|&&|∧|;|\band\b\s*(?:\(|[~!¬]))/i.test(prompt) ||
        (!hasParentheticalExample && /\([^)]*\bor\b[^)]*\)\s*(?:&|&&|∧|\band\b\s*\()/i.test(prompt)) ||
        /\b(?:satisfiability|satisfiable|unsatisfiable|unsat\s+core|cnf|dpll)\b/i.test(lo);
    const hasNlConstraints = /\b(?:is\s+this\s+(?:consistent|satisfiable|possible)|are\s+these\s+(?:rules|constraints)\s+(?:consistent|satisfiable))\b/i.test(lo) &&
        /\bif\s+.+\s+then\s+/i.test(lo);
    if ((hasSymbolicCnf || hasNlConstraints) && !signals.includes("science.experiment") && !signals.includes("chemistry.reaction")) {
        signals.push("logic.sat");
        bindings.constraint_spec = prompt;
    }
    // 19. Exact Bayesian Base-Rate Diagnostics & Posterior Updating
    if (/\b(sensitivity|specificity|false[\s-]*positive\s+rate|prevalence|base[\s-]*rate|tested\s+positive|tests?\s+positive|bayes(?:'s|ian)?\s+(?:posterior|update|diagnostic))\b/i.test(lo) &&
        !signals.includes("science.experiment")) {
        // Prior / prevalence: "1 in 1,000", "0.1% prevalence", "prior = 0.01", "affects 2% of"
        let prior;
        const oneInM = /\b(\d+(?:\.\d+)?)\s+(?:in|out\s+of)\s+([\d,]+)\b/i.exec(prompt);
        const prevPctM = /\b(?:prevalence|prior|base[\s-]*rate|affects)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt) ??
            /\b(\d+(?:\.\d+)?)\s*%\s*(?:prevalence|prior|base[\s-]*rate)\b/i.exec(prompt);
        const prevDecM = /\b(?:prevalence|prior)\s*(?:of|is|=|:)\s*(0\.\d+)\b/i.exec(prompt);
        if (oneInM) {
            prior = Number(oneInM[1]) / Math.max(1, Number(oneInM[2].replace(/,/g, "")));
        }
        else if (prevPctM) {
            prior = Number(prevPctM[1]) / 100.0;
        }
        else if (prevDecM) {
            prior = Number(prevDecM[1]);
        }
        const sensPctM = /\bsensitivity\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt) ??
            /\b(\d+(?:\.\d+)?)\s*%\s*(?:sensitivity|sensitive|true[\s-]*positive)/i.exec(prompt);
        const specPctM = /\bspecificity\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt) ??
            /\b(\d+(?:\.\d+)?)\s*%\s*(?:specificity|specific|true[\s-]*negative)/i.exec(prompt);
        const fprPctM = /\bfalse[\s-]*positive\s+rate\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt) ??
            /\b(\d+(?:\.\d+)?)\s*%\s*false[\s-]*positive/i.exec(prompt);
        if (prior !== undefined && sensPctM && (specPctM || fprPctM)) {
            signals.push("probability.bayes");
            bindings.prior_prob = prior;
            bindings.sensitivity_tpr = Number(sensPctM[1]) / 100.0;
            if (specPctM)
                bindings.specificity_tnr = Number(specPctM[1]) / 100.0;
            if (fprPctM)
                bindings.false_positive_fpr = Number(fprPctM[1]) / 100.0;
            if (/\btested\s+negative|tests?\s+negative\b/i.test(lo))
                bindings.test_outcome = "negative";
            if (/\b(?:two|2)\s+(?:independent\s+)?positive\s+tests?\b/i.test(lo))
                bindings.positive_test_count = 2;
        }
    }
    // 20. 2-DOF Planar Robotic Arm Inverse Kinematics
    if (/\b(inverse\s+kinematics|planar\s+(?:arm|manipulator|robot)|joint\s+angles?\s+theta|2[\s-]*dof\s+arm|two[\s-]*link\s+arm)\b/i.test(lo)) {
        const l1M = /\bL_?1\s*(?:=|is|:)?\s*(\d+(?:\.\d+)?)\s*m?\b/i.exec(prompt);
        const l2M = /\bL_?2\s*(?:=|is|:)?\s*(\d+(?:\.\d+)?)\s*m?\b/i.exec(prompt);
        const xyPairM = /\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)/i.exec(prompt);
        const txM = /\bx\s*(?:=|is|:)\s*(-?\d+(?:\.\d+)?)/i.exec(prompt);
        const tyM = /\by\s*(?:=|is|:)\s*(-?\d+(?:\.\d+)?)/i.exec(prompt);
        if (l1M && l2M && (xyPairM || (txM && tyM))) {
            signals.push("robotics.kinematics");
            bindings.link1_m = Number(l1M[1]);
            bindings.link2_m = Number(l2M[1]);
            bindings.target_x_m = xyPairM ? Number(xyPairM[1]) : Number(txM[1]);
            bindings.target_y_m = xyPairM ? Number(xyPairM[2]) : Number(tyM[1]);
        }
    }
    // 21. Routh-Hurwitz LTI Closed-Loop Control Stability
    if (/\b(routh[\s-]*hurwitz|hurwitz\s+stable|characteristic\s+polynomial|closed[\s-]*loop\s+stability|asymptotically\s+stable)\b/i.test(lo)) {
        // Explicit bracketed polynomial coefficients `[1, 3, 2, 5]` OR plant `1 / (s*(s+a)*(s+b))` with gain `Kp = ...` OR cubic/quartic polynomial `s^3 + 3s^2 + 2s + 5`
        const arrM = /\[\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){2,})\s*\]/.exec(prompt);
        const plant3M = /1\s*\/\s*\(\s*s\s*\*?\s*\(\s*s\s*\+\s*(\d+(?:\.\d+)?)\s*\)\s*\*?\s*\(\s*s\s*\+\s*(\d+(?:\.\d+)?)\s*\)\s*\)/i.exec(prompt);
        const kpM = /\bK_?p?\s*(?:=|is|:)\s*(-?\d+(?:\.\d+)?)/i.exec(prompt);
        const cubicM = /\bs\^3\s*\+\s*(\d+(?:\.\d+)?)\s*\*?\s*s\^2\s*\+\s*(\d+(?:\.\d+)?)\s*\*?\s*s\s*\+\s*(-?\d+(?:\.\d+)?)/i.exec(prompt);
        if (arrM) {
            signals.push("control.lti");
            bindings.char_poly_coeffs = arrM[1].split(",").map((s) => Number(s.trim()));
        }
        else if (plant3M && kpM) {
            const a = Number(plant3M[1]);
            const b = Number(plant3M[2]);
            const kp = Number(kpM[1]);
            const a2 = a + b;
            const a1 = a * b;
            const kCrit = a2 * a1;
            signals.push("control.lti");
            bindings.char_poly_coeffs = [1, a2, a1, kp];
            bindings.critical_gain_note = `For $G(s) = \\frac{1}{s(s+${a})(s+${b})}$, Routh–Hurwitz stability requires $0 < K_p < ${kCrit}$ ($K_{\\text{crit}} = (a+b)ab = ${kCrit}$).`;
        }
        else if (cubicM) {
            const a2 = Number(cubicM[1]);
            const a1 = Number(cubicM[2]);
            const a0 = Number(cubicM[3]);
            signals.push("control.lti");
            bindings.char_poly_coeffs = [1, a2, a1, a0];
            bindings.critical_gain_note = `Cubic Hurwitz condition ($a_2 a_1 > a_0$): $${a2} \\times ${a1} = ${(a2 * a1).toFixed(2)} ${a2 * a1 > a0 ? ">" : "\\le"} ${a0}$.`;
        }
    }
    return { bindings, unboundQuantities, inferredDomainSignals: signals };
}
// ============================================================================
// Multi-Turn Counterfactual Perturbation & Symbolic Parameter-Invariance Engine
// ============================================================================
const PORT_DIMENSION_MAP = {
    "Quantity[Length]": DIM_LENGTH,
    "Quantity[Mass]": DIM_MASS,
    "Quantity[Time]": DIM_TIME,
    "Quantity[Acceleration]": DIM_ACCELERATION,
    "Quantity[Velocity]": DIM_VELOCITY,
    "Quantity[Stiffness]": DIM_STIFFNESS,
    "Quantity[Resistance]": DIM_RESISTANCE,
    "Quantity[Capacitance]": DIM_CAPACITANCE,
    "Quantity[Substance]": DIM_SUBSTANCE,
    "Quantity[Temperature]": DIM_TEMPERATURE,
    "Quantity[Volume]": DIM_VOLUME,
};
export function tryResolvePhysicsTaskFrameFollowUp(params) {
    const frame = params.beliefGraph.getActiveTaskFrame();
    if (!frame || frame.domain === "finance.modeling")
        return null;
    const lo = params.prompt.toLowerCase().trim();
    const targetId = frame.targetOperatorId;
    const bridge = params.definitionGraph.getBridge(targetId);
    const op = bridge
        ? params.definitionGraph.getOperator(bridge.contract.source_model.id) ??
            params.definitionGraph.getOperator(bridge.contract.target_model.id)
        : params.definitionGraph.getOperator(targetId);
    if (!op)
        return null;
    // Reconstruct previous bound inputs from frame slots
    const priorInputs = {};
    for (const [k, slot] of Object.entries(frame.slots)) {
        if (slot.provenance !== "missing" && slot.value !== undefined) {
            priorInputs[k] = slot.value;
        }
    }
    // Case A: Symbolic Invariance & Sensitivity Query
    // ("wait does the 2kg mass change the period or nah?", "does mass matter?", "does the angle change it?")
    const asksSensitivity = /\b(?:does|do|would|will|can)\b[\s\S]{0,45}?\b(?:change|affect|alter|matter|impact|shift|influence|depend)\b/i.test(lo) || /\b(?:depend(?:s)?\s+on|independent\s+of|sensitive\s+to)\b/i.test(lo);
    if (asksSensitivity) {
        let queriedConcept = null;
        if (/\b(mass|weight|kg|heavier|lighter|pod|bob)\b/i.test(lo))
            queriedConcept = "mass";
        else if (/\b(length|cable|rope|rod|tether|shorter|longer)\b/i.test(lo))
            queriedConcept = "length";
        else if (/\b(angle|amplitude|degrees?|gust|wider)\b/i.test(lo))
            queriedConcept = "amplitude";
        else if (/\b(gravity|planet|moon|mars)\b/i.test(lo))
            queriedConcept = "gravity";
        else if (/\b(stiffness|spring\s+constant)\b/i.test(lo))
            queriedConcept = "stiffness";
        else if (/\b(resistance|resistor)\b/i.test(lo))
            queriedConcept = "resistance";
        else if (/\b(capacitance|capacitor)\b/i.test(lo))
            queriedConcept = "capacitance";
        if (queriedConcept) {
            const matchingPort = op.contract.input.find((p) => p.name === queriedConcept);
            if (!matchingPort) {
                // Structurally INVARIANT under the admitted model!
                const mentionedMass = params.beliefGraph.getBelief("last_unbound_mass") || "the suspended mass";
                const isPendulum = targetId.includes("pendulum");
                const explanation = isPendulum && queriedConcept === "mass"
                    ? `**No — under ideal gravitational pendulum dynamics, ${mentionedMass} does not change the period at all ($\\partial T / \\partial m = 0$).**\n\n` +
                        `- **Why it cancels out:** Both rotational inertia ($m L^2 \\ddot{\\theta}$) and gravitational restoring torque ($-m g L \\sin\\theta$) scale linearly with mass $m$, leaving $\\ddot{\\theta} + \\frac{g}{L}\\sin\\theta = 0$ completely independent of $m$ — even at large nonlinear angles like $50^\\circ$!\n` +
                        `- **Real-world crane boundary condition:** Where the **${mentionedMass}** *does* matter is **aerodynamic wind drag**: air-drag deceleration scales as $\\gamma = c_{\\text{drag}} / m$, so a heavier pod damps out *more slowly* and resists wind gusts better, while a very light pod loses amplitude faster (and if the cable mass itself is comparable to the pod, the center of percussion shifts $L_{\\text{eff}}$ slightly).`
                    : `**No — \`${queriedConcept}\` is not an active parameter of \`${op.contract.ref.id}\` ($\\partial y / \\partial \\text{${queriedConcept}} = 0$)** under its scoped assumptions (${op.contract.scope.assumptions.join("; ")}).`;
                const out = {
                    status: "ok",
                    value: {
                        queried_parameter: queriedConcept,
                        is_invariant: true,
                        partial_derivative: 0,
                        scoped_assumptions: op.contract.scope.assumptions,
                    },
                    summary: explanation,
                    epistemic_kind: "conditional_model",
                    provenance_mode: "executable_reasoning",
                    confidence: 0.99,
                    evidence: [
                        {
                            kind: "proof",
                            locator: `invariance_audit:${op.contract.ref.id}#${queriedConcept}`,
                            status: "checked",
                            checker: "port_signature_invariance_auditor",
                            notes: `Parameter '${queriedConcept}' absent from operator input signature [${op.contract.input.map((p) => p.name).join(", ")}]`,
                        },
                    ],
                    verified: true,
                    verifier_name: "port_signature_invariance_auditor",
                    cost: emptyCostBreakdown(),
                };
                return {
                    handled: true,
                    responseText: explanation,
                    outcome: out,
                    selectedPlan: [targetId],
                };
            }
            // Queried concept IS an active input port -> execute live counterfactual perturbation!
            const baseExec = params.executionGraph.executeSingle(targetId, priorInputs, params.beliefGraph);
            if (baseExec.finalOutcome.status === "ok" && baseExec.finalOutcome.value) {
                const curRaw = priorInputs[queriedConcept];
                if (curRaw !== undefined && matchingPort.unit) {
                    const curQ = parseQuantity(curRaw, matchingPort.unit);
                    const pertInputs = {
                        ...priorInputs,
                        [queriedConcept]: `${(curQ.siValue * 1.2).toPrecision(6)} ${matchingPort.unit}`,
                    };
                    const pertExec = params.executionGraph.executeSingle(targetId, pertInputs, params.beliefGraph);
                    const outKey = Object.keys(baseExec.finalOutcome.value).find((k) => typeof baseExec.finalOutcome.value[k] === "number");
                    const y0 = Number(baseExec.finalOutcome.value[outKey]);
                    const y1 = Number(pertExec.finalOutcome.value?.[outKey] ?? y0);
                    const pctDelta = ((y1 - y0) / Math.max(1e-12, Math.abs(y0))) * 100;
                    const msg = `**Yes — \`${queriedConcept}\` directly changes \`${outKey}\`:**\n\n` +
                        `- At current \`${queriedConcept} = ${String(curRaw)}\`: **\`${outKey} = ${y0.toFixed(5)}\`**\n` +
                        `- With a ` + "`+20%`" + ` perturbation in \`${queriedConcept}\`: **\`${outKey} = ${y1.toFixed(5)}\`** (**${pctDelta >= 0 ? "+" : ""}${pctDelta.toFixed(2)}%** shift).`;
                    return {
                        handled: true,
                        responseText: msg,
                        outcome: {
                            ...pertExec.finalOutcome,
                            summary: msg,
                        },
                        selectedPlan: [targetId],
                    };
                }
            }
        }
    }
    // Case B0: Engineering Power / ADC Compression / Unit-Economics Tariff Follow-Ups!
    if (targetId === "engineering.power.battery_runtime") {
        const newMa = /\b(\d[\d,]*(?:\.\d+)?)\s*mA\b(?!h)/i.exec(params.prompt);
        const newMah = /\b(\d[\d,]*(?:\.\d+)?)\s*mAh\b/i.exec(params.prompt);
        if (newMa || newMah) {
            const upd = {
                ...priorInputs,
                ...(newMa ? { current_ma: Number(newMa[1].replace(/,/g, "")) } : {}),
                ...(newMah ? { capacity_mah: Number(newMah[1].replace(/,/g, "")) } : {}),
            };
            const prevHrs = Number(frame.slots.__last_primary_output?.value ?? 0);
            const ex = params.executionGraph.executeSingle(targetId, upd, params.beliefGraph);
            if (ex.finalOutcome.status === "ok" && ex.finalOutcome.value) {
                const nextHrs = Number(ex.finalOutcome.value.usable_85pct_hours);
                const factor = prevHrs > 0 ? `\n\n- **Comparison vs. prior draw:** Usable runtime increased **${(nextHrs / prevHrs).toFixed(2)}×** (${prevHrs.toFixed(2)} h → **${nextHrs.toFixed(2)} h**).` : "";
                const msg = `${ex.finalOutcome.summary}${factor}`;
                return { handled: true, responseText: msg, outcome: { ...ex.finalOutcome, summary: msg }, selectedPlan: [targetId] };
            }
        }
    }
    if (targetId === "engineering.signal.adc_bandwidth_storage") {
        const compM = /\b(\d+(?:\.\d+)?)\s*x\b/i.exec(params.prompt);
        const hzM = /\b(\d[\d,]*(?:\.\d+)?)\s*(kHz|Hz)\b/i.exec(params.prompt);
        if (compM || hzM) {
            const upd = {
                ...priorInputs,
                ...(compM ? { compression_ratio: Number(compM[1]) } : {}),
                ...(hzM ? { sample_rate_hz: hzM[2].toLowerCase() === "khz" ? Number(hzM[1].replace(/,/g, "")) * 1000 : Number(hzM[1].replace(/,/g, "")) } : {}),
            };
            const prevGb = Number(frame.slots.__last_primary_output?.value ?? 0);
            const ex = params.executionGraph.executeSingle(targetId, upd, params.beliefGraph);
            if (ex.finalOutcome.status === "ok" && ex.finalOutcome.value) {
                const nextGb = Number(ex.finalOutcome.value.gb_per_hour);
                const delta = prevGb > 0 ? `\n\n- **Comparison vs. uncompressed/prior rate:** Storage dropped from **${prevGb.toFixed(3)} GB/hr → ${nextGb.toFixed(3)} GB/hr**.` : "";
                const msg = `${ex.finalOutcome.summary}${delta}`;
                return { handled: true, responseText: msg, outcome: { ...ex.finalOutcome, summary: msg }, selectedPlan: [targetId] };
            }
        }
    }
    if (targetId === "finance.unit_economics.cohort_margin") {
        const pctAddM = /\b(?:add|adds|increase|increases|up\s+by|tariff[s]?\s+(?:of|at|add[s]?))\s*(\d+(?:\.\d+)?)\s*%/i.exec(params.prompt);
        const newCogsM = /\b(?:cogs|cost[s]?)\s*(?:to|is|at|=)?\s*\$([\d,]+(?:\.\d+)?)/i.exec(params.prompt);
        if (pctAddM || newCogsM) {
            const oldCogs = Number(priorInputs.unit_cost_usd ?? 0);
            const nextCogs = newCogsM
                ? Number(newCogsM[1].replace(/,/g, ""))
                : Number((oldCogs * (1 + Number(pctAddM[1]) / 100)).toFixed(2));
            const prevGm = Number(frame.slots.__last_primary_output?.value ?? 0);
            const ex = params.executionGraph.executeSingle(targetId, { ...priorInputs, unit_cost_usd: nextCogs }, params.beliefGraph);
            if (ex.finalOutcome.status === "ok" && ex.finalOutcome.value) {
                const nextGm = Number(ex.finalOutcome.value.blended_gross_margin_pct);
                const diffPts = nextGm - prevGm;
                const msg = `${ex.finalOutcome.summary}\n\n- **Tariff / COGS Impact:** Hardware COGS rose **$${oldCogs.toLocaleString()} → $${nextCogs.toLocaleString()}**, shifting blended Year-1 gross margin by **${diffPts >= 0 ? "+" : ""}${diffPts.toFixed(2)} percentage points** (${prevGm.toFixed(2)}% → **${nextGm.toFixed(2)}%**).`;
                return { handled: true, responseText: msg, outcome: { ...ex.finalOutcome, summary: msg }, selectedPlan: [targetId] };
            }
        }
    }
    if (targetId === "biology.kinetics.enzyme_and_compartment_dynamics") {
        const mode = String(priorInputs.kinetics_mode ?? "michaelis_menten");
        if (mode === "michaelis_menten") {
            const sM = /(?:\[s\]_?0?|substrate(?:\s+concentration)?|\bto)\s*(?:=|:|is|at|of)?\s*(\d+(?:\.\d+)?)/i.exec(params.prompt);
            const iM = /(?:\[i\]|inhibitor(?:\s+concentration)?)\s*(?:=|:|is|at|of)?\s*(\d+(?:\.\d+)?)/i.exec(params.prompt);
            const kiM = /\bk_?i\s*(?:=|:|is|of)?\s*(\d+(?:\.\d+)?)/i.exec(params.prompt);
            const wantsNonComp = /\bnon[\s-]*competitive\b/i.test(lo);
            const wantsComp = !wantsNonComp && /\bcompetitive\b/i.test(lo);
            const wantsDoubleS = /\bdouble\s+(?:the\s+)?substrate\b/i.test(lo);
            if (sM || iM || kiM || wantsNonComp || wantsComp || wantsDoubleS) {
                const prevV0 = Number(frame.slots.__last_primary_output?.value ?? 0);
                const upd = {
                    ...priorInputs,
                    ...(wantsDoubleS ? { substrate_s: Number(priorInputs.substrate_s ?? 50) * 2 } : sM && !iM ? { substrate_s: Number(sM[1]) } : {}),
                    ...(iM ? { inhibitor_i: Number(iM[1]) } : {}),
                    ...(kiM ? { ki: Number(kiM[1]) } : {}),
                    ...(wantsNonComp ? { inhibition_type: "noncompetitive" } : wantsComp ? { inhibition_type: "competitive" } : {}),
                };
                const ex = params.executionGraph.executeSingle(targetId, upd, params.beliefGraph);
                if (ex.finalOutcome.status === "ok" && ex.finalOutcome.value) {
                    const nextV0 = Number(ex.finalOutcome.value.initial_velocity_v0);
                    const pct = prevV0 > 0 ? ((nextV0 - prevV0) / prevV0) * 100 : 0;
                    const msg = `${ex.finalOutcome.summary}\n\n- **Comparison vs. prior kinetic state:** Initial velocity $v_0$ shifted **${prevV0.toFixed(3)} → ${nextV0.toFixed(3)} $\\mu\\text{M/s}$** (**${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%**).`;
                    return { handled: true, responseText: msg, outcome: { ...ex.finalOutcome, summary: msg }, selectedPlan: [targetId] };
                }
            }
        }
        else if (mode === "sir_epidemic") {
            const bM = /\bbeta\s*(?:=|:|is|to|down\s+to|of)?\s*(\d+(?:\.\d+)?)/i.exec(params.prompt);
            const gM = /\bgamma\s*(?:=|:|is|to|up\s+to|of)?\s*(\d+(?:\.\d+)?)/i.exec(params.prompt);
            if (bM || gM) {
                const prevPeak = Number(frame.slots.__last_primary_output?.value ?? 0);
                const upd = {
                    ...priorInputs,
                    ...(bM ? { beta_rate: Number(bM[1]) } : {}),
                    ...(gM ? { gamma_rate: Number(gM[1]) } : {}),
                };
                const ex = params.executionGraph.executeSingle(targetId, upd, params.beliefGraph);
                if (ex.finalOutcome.status === "ok" && ex.finalOutcome.value) {
                    const nextPeak = Number(ex.finalOutcome.value.peak_infected);
                    const pct = prevPeak > 0 ? ((nextPeak - prevPeak) / prevPeak) * 100 : 0;
                    const msg = `${ex.finalOutcome.summary}\n\n- **Intervention Impact vs. Baseline Outbreak:** Peak active infections shifted **${Math.round(prevPeak).toLocaleString()} → ${Math.round(nextPeak).toLocaleString()}** (**${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%**).`;
                    return { handled: true, responseText: msg, outcome: { ...ex.finalOutcome, summary: msg }, selectedPlan: [targetId] };
                }
            }
        }
    }
    if (targetId === "probability.bayes.diagnostic_and_updating") {
        const secondPos = /\b(second|another|2nd|repeat|again)\b[\s\S]{0,40}\bpositive\b/i.test(lo);
        const newSpecM = /\bspecificity\b[\s\S]{0,25}?(\d+(?:\.\d+)?)\s*%/i.exec(params.prompt);
        const newSensM = /\bsensitivity\b[\s\S]{0,25}?(\d+(?:\.\d+)?)\s*%/i.exec(params.prompt);
        if (secondPos || newSpecM || newSensM) {
            const prevPost = Number(frame.slots.__last_primary_output?.value ?? 0);
            const prevCount = Number(priorInputs.positive_test_count ?? 1);
            const upd = {
                ...priorInputs,
                ...(secondPos ? { positive_test_count: prevCount + 1 } : {}),
                ...(newSpecM ? { specificity_tnr: Number(newSpecM[1]) / 100.0, false_positive_fpr: 1.0 - Number(newSpecM[1]) / 100.0 } : {}),
                ...(newSensM ? { sensitivity_tpr: Number(newSensM[1]) / 100.0 } : {}),
            };
            const ex = params.executionGraph.executeSingle(targetId, upd, params.beliefGraph);
            if (ex.finalOutcome.status === "ok" && ex.finalOutcome.value) {
                const nextPost = Number(ex.finalOutcome.value.posterior_prob);
                const msg = `${ex.finalOutcome.summary}\n\n- **Sequential Belief Shift:** Posterior probability updated **${(prevPost * 100).toFixed(2)}% → ${(nextPost * 100).toFixed(2)}%**.`;
                return { handled: true, responseText: msg, outcome: { ...ex.finalOutcome, summary: msg }, selectedPlan: [targetId] };
            }
        }
    }
    // Case B: Counterfactual Parameter Update Follow-Up
    // ("what if we shorten the cable to 90 cm?", "what if the angle is 15 degrees?", "double the length")
    const mentions = scanQuantitiesInPrompt(params.prompt);
    const isWhatIfOrAdjust = /\b(what\s+if|shorten|lengthen|change|instead|make\s+it|at\s+\d|to\s+\d|increase|decrease|reduce|double|halve)\b/i.test(lo);
    if (isWhatIfOrAdjust && (mentions.length > 0 || /\b(double|halve)\b/i.test(lo))) {
        const updatedInputs = { ...priorInputs };
        let changedPort = null;
        if (mentions.length > 0) {
            for (const men of mentions) {
                for (const port of op.contract.input) {
                    if (port.type === "Quantity[Angle]" && men.isAngle) {
                        updatedInputs[port.name] = men.rawToken;
                        changedPort = port.name;
                        break;
                    }
                    const pDim = PORT_DIMENSION_MAP[port.type];
                    if (pDim && !men.isAngle && dimsEqual(men.quantity.dims, pDim)) {
                        updatedInputs[port.name] = men.rawToken;
                        changedPort = port.name;
                        break;
                    }
                }
            }
        }
        else if (/\b(double|halve)\b/i.test(lo) && priorInputs.length !== undefined) {
            const qL = parseQuantity(priorInputs.length, "m");
            const factor = /\bdouble\b/i.test(lo) ? 2.0 : 0.5;
            updatedInputs.length = `${(qL.siValue * factor).toFixed(4)} m`;
            changedPort = "length";
        }
        if (changedPort) {
            const prevPeriod = frame.slots.__last_primary_output?.value;
            const execRes = params.executionGraph.executeSingle(targetId, updatedInputs, params.beliefGraph);
            if (execRes.finalOutcome.status === "ok" && execRes.finalOutcome.value) {
                const newSlots = { ...frame.slots };
                newSlots[changedPort] = {
                    name: changedPort,
                    value: updatedInputs[changedPort],
                    provenance: "user_explicit",
                    confidence: 0.99,
                };
                const newPrimary = typeof execRes.finalOutcome.value.period_s === "number"
                    ? execRes.finalOutcome.value.period_s
                    : undefined;
                if (newPrimary !== undefined) {
                    newSlots.__last_primary_output = {
                        name: "__last_primary_output",
                        value: newPrimary,
                        unit: "s",
                        provenance: "user_explicit",
                        confidence: 1.0,
                    };
                }
                params.beliefGraph.setActiveTaskFrame({
                    ...frame,
                    updatedAtTurn: params.beliefGraph.turnIndex,
                    slots: newSlots,
                });
                let deltaNote = "";
                if (typeof prevPeriod === "number" && typeof newPrimary === "number" && prevPeriod > 0) {
                    const ratio = newPrimary / prevPeriod;
                    const pct = (ratio - 1) * 100;
                    deltaNote = `\n\n- **Comparison vs. previous setup:** Period shifted from **${prevPeriod.toFixed(4)} s → ${newPrimary.toFixed(4)} s** (**${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%**, scaling factor \`${ratio.toFixed(4)}×\`, frequency **${(1 / newPrimary).toFixed(3)} Hz**).`;
                }
                const msg = `${execRes.finalOutcome.summary}${deltaNote}`;
                return {
                    handled: true,
                    responseText: msg,
                    outcome: { ...execRes.finalOutcome, summary: msg },
                    selectedPlan: [targetId],
                };
            }
        }
    }
    return null;
}
//# sourceMappingURL=role-grounder.js.map